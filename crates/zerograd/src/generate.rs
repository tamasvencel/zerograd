//! Generating answers with llama-server.
//!
//! Every answer is one streamed request, so it can be cut off early. Finished
//! answers are written at once, one JSON line each, so a stopped run can go on
//! later where it left off.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, ensure, Context as _};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use crate::context::Context;
use crate::fingerprint::Fingerprint;
use crate::gguf::Format;
use crate::loops::{Detector, Rule};
use crate::run::RunRecord;
use crate::server::Server;

/// The longest text the model supports, question included.
pub const MAX_CONTEXT: u32 = 262_144;

/// Stands for a token whose id llama-server didn't tell us (see `fill_gap`).
/// Reading an answer back refuses it, so it can't be mistaken for a real token.
pub const UNKNOWN_TOKEN: i32 = -1;

/// One line of a problems file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Problem {
    pub id: String,
    pub question: String,
}

/// Reads a problems file: one `{"id": .., "question": ..}` per line.
pub fn parse_problems(content: &str) -> anyhow::Result<Vec<Problem>> {
    let mut problems = Vec::new();
    let mut ids = BTreeSet::new();
    for (i, raw) in content.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let line = i + 1;
        let p: Problem = serde_json::from_str(raw).with_context(|| format!("line {line}"))?;
        ensure!(!p.question.trim().is_empty(), "line {line}: the question is empty");
        ensure!(ids.insert(p.id.clone()), "line {line}: id {:?} is used twice", p.id);
        problems.push(p);
    }
    ensure!(!problems.is_empty(), "the file has no problems");
    Ok(problems)
}

/// The question in the model's own chat format, with thinking turned on.
pub fn render(question: &str) -> String {
    format!("<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n")
}

/// The seed of an answer. It depends only on the problem and the sample number.
pub fn seed(problem_id: &str, sample: u32) -> u32 {
    let hash = Sha256::digest(format!("{problem_id}\n{sample}"));
    match u32::from_le_bytes([hash[0], hash[1], hash[2], hash[3]]) {
        u32::MAX => 0, // llama.cpp reads it as "pick one at random"
        seed => seed,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: u32,
    pub presence_penalty: f64,
    pub max_tokens: u32,
    /// How far the presence penalty looks back. `plan` sets it to the space each
    /// answer has, question included, so it always sees the whole text.
    pub window: u32,
    /// Answers per problem.
    pub samples: u32,
    /// Cuts an answer off once it repeats itself in this way.
    pub stop_loops: Option<Rule>,
    /// Off: the model answers at once, by the switch in its own chat format.
    pub thinking: bool,
}

impl Default for Settings {
    /// MIT's settings.
    fn default() -> Settings {
        Settings {
            temperature: 0.6,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: 1.5,
            max_tokens: 32_768,
            window: MAX_CONTEXT,
            samples: 1,
            stop_loops: None,
            thinking: true,
        }
    }
}

impl Settings {
    /// What the model gets for a question.
    pub fn prompt(&self, question: &str) -> String {
        render(question) + if self.thinking { "" } else { "\n</think>\n\n" }
    }

    /// What watches one answer.
    pub fn watch(&self) -> Box<dyn Watch> {
        match self.stop_loops {
            Some(rule) => Box::new(Detector::new(rule)),
            None => Box::new(NeverCut),
        }
    }
}

/// Everything that is sent for one answer. llama.cpp's own defaults differ in
/// several places (min_p, penalty window, order), so nothing is left to them.
pub fn request_body(prompt: &str, s: &Settings, seed: u32) -> serde_json::Value {
    json!({
        "prompt": prompt,
        "seed": seed,
        "temperature": s.temperature,
        "top_p": s.top_p,
        "top_k": s.top_k,
        "presence_penalty": s.presence_penalty,
        "n_predict": s.max_tokens,
        "min_p": 0.0,
        "repeat_penalty": 1.0,
        // This llama.cpp version refuses -1 ("all"). A window larger than the
        // text changes nothing but makes generating slower.
        "repeat_last_n": s.window,
        "samplers": ["penalties", "temperature", "top_k", "top_p"],
        // Picks the next token on the GPU. The same seed gives the same tokens as
        // on the processor, which is several times slower with many answers at once.
        "backend_sampling": true,
        "cache_prompt": false,
        "return_tokens": true,
        "stream": true,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Stop {
    /// The model ended the answer itself.
    Finished,
    /// It reached the token limit.
    Limit,
    /// The `Watch` cut it off.
    Cut,
}

impl Stop {
    pub fn name(self) -> &'static str {
        match self {
            Stop::Finished => "finished",
            Stop::Limit => "limit",
            Stop::Cut => "cut",
        }
    }
}

/// One line of `answers.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Answer {
    pub id: String,
    pub sample: u32,
    pub seed: u32,
    /// Every generated token, the end token included.
    pub tokens: Vec<i32>,
    pub text: String,
    pub stop: Stop,
    pub seconds: f64,
}

/// Sees every token as it is generated, and can cut the answer off.
pub trait Watch: Send {
    /// Returns `true` to stop the answer after this token.
    fn token(&mut self, id: i32) -> bool;
}

pub struct NeverCut;

impl Watch for NeverCut {
    fn token(&mut self, _: i32) -> bool {
        false
    }
}

/// One answer still to be generated.
#[derive(Debug, Clone)]
struct Task {
    id: String,
    sample: u32,
    prompt: String,
}

/// A piece of llama-server's stream.
#[derive(Deserialize)]
struct Chunk {
    #[serde(default)]
    content: String,
    #[serde(default)]
    tokens: Vec<i32>,
    /// Tokens generated so far, this piece included.
    #[serde(default)]
    tokens_predicted: usize,
    #[serde(default)]
    stop: bool,
    #[serde(default)]
    stop_type: String,
    #[serde(default)]
    truncated: bool,
    error: Option<serde_json::Value>,
}

/// While a character is still incomplete (an emoji can take several tokens),
/// llama-server sends nothing, and then only the last token's id with the whole
/// text. This splits that text into tokens again to find the ids in between. If
/// the result doesn't fit what was sent, they are `UNKNOWN_TOKEN`.
fn fill_gap(agent: &ureq::Agent, url: &str, chunk: &Chunk, missing: usize) -> Vec<i32> {
    let ask = || -> anyhow::Result<Vec<i32>> {
        let body = json!({"content": chunk.content, "add_special": false, "parse_special": false});
        let text = agent.post(&format!("{url}/tokenize")).send_string(&body.to_string())?.into_string()?;
        Ok(serde_json::from_value(serde_json::from_str::<serde_json::Value>(&text)?["tokens"].clone())?)
    };
    match ask() {
        Ok(ids) if ids.len() == missing + chunk.tokens.len() && ids.ends_with(&chunk.tokens) => ids[..missing].to_vec(),
        _ => vec![UNKNOWN_TOKEN; missing],
    }
}

fn past(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|d| Instant::now() >= d)
}

/// Generates one answer. `None` means the time was up before it finished.
fn answer(
    agent: &ureq::Agent,
    url: &str,
    task: &Task,
    settings: &Settings,
    watch: &mut dyn Watch,
    deadline: Option<Instant>,
    written: &AtomicUsize,
) -> anyhow::Result<Option<Answer>> {
    let started = Instant::now();
    let seed = seed(&task.id, task.sample);
    let body = request_body(&task.prompt, settings, seed).to_string();
    let response = match agent.post(&format!("{url}/completion")).set("Content-Type", "application/json").send_string(&body) {
        Ok(r) => r,
        Err(ureq::Error::Status(code, r)) => {
            bail!("llama-server refused the request ({code}): {}", r.into_string().unwrap_or_default())
        }
        Err(e) => return Err(e).context("asking llama-server"),
    };
    let (mut tokens, mut text) = (Vec::new(), String::new());
    let done = |tokens, text, stop| {
        let seconds = (started.elapsed().as_secs_f64() * 100.0).round() / 100.0;
        Ok(Some(Answer { id: task.id.clone(), sample: task.sample, seed, tokens, text, stop, seconds }))
    };
    // Returning early drops the connection, and llama-server then stops generating.
    for line in BufReader::new(response.into_reader()).lines() {
        if past(deadline) {
            return Ok(None);
        }
        let line = line.context("the connection to llama-server was lost")?;
        let Some(data) = line.strip_prefix("data: ") else { continue };
        let mut chunk: Chunk = serde_json::from_str(data).context("llama-server sent something unexpected")?;
        if let Some(e) = chunk.error {
            bail!("llama-server: {e}");
        }
        let missing = chunk
            .tokens_predicted
            .checked_sub(tokens.len() + chunk.tokens.len())
            .context("llama-server's token count doesn't fit the tokens it sent")?;
        let mut new = match missing {
            0 => Vec::new(),
            n if chunk.stop => vec![UNKNOWN_TOKEN; n], // ended in the middle of a character
            n => fill_gap(agent, url, &chunk, n),
        };
        new.append(&mut chunk.tokens);
        text += &chunk.content;
        written.fetch_add(new.len(), Ordering::Relaxed);
        for id in new {
            tokens.push(id);
            if watch.token(id) && !chunk.stop {
                return done(tokens, text, Stop::Cut);
            }
        }
        if chunk.stop {
            ensure!(!chunk.truncated, "the answer didn't fit in the context");
            let stop = match chunk.stop_type.as_str() {
                "eos" => Stop::Finished,
                "limit" => Stop::Limit,
                other => bail!("llama-server stopped for an unknown reason: {other:?}"),
            };
            return done(tokens, text, stop);
        }
    }
    bail!("the connection to llama-server was lost")
}

/// Reads an answers file. A half-written last line is removed from the file.
fn load_answers(path: &Path) -> anyhow::Result<Vec<Answer>> {
    let bytes = match std::fs::read(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        other => other?,
    };
    let whole = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    if whole < bytes.len() {
        cut_to(path, whole as u64)?;
    }
    std::str::from_utf8(&bytes[..whole])?
        .lines()
        .enumerate()
        .map(|(i, l)| serde_json::from_str(l).with_context(|| format!("{} line {}", path.display(), i + 1)))
        .collect()
}

/// Shortens a file. It needs a handle of its own: Windows doesn't allow this
/// through one that only appends.
pub fn cut_to(path: &Path, length: u64) -> std::io::Result<()> {
    std::fs::OpenOptions::new().write(true).open(path)?.set_len(length)
}

/// What `generate_all` did.
#[derive(Debug)]
pub struct Outcome {
    /// All answers in the file, those of earlier sessions included.
    pub answers: Vec<Answer>,
    pub missing: usize,
    /// Tokens generated now, those of dropped answers included, and how long it took.
    pub new_tokens: usize,
    pub seconds: f64,
    /// Requests that failed. Their answers are among the missing.
    pub errors: Vec<String>,
}

/// Generates every answer that isn't in `path` yet, with `parallel` requests at
/// a time to each server. When a request fails, its thread stops, because the
/// server is probably gone; the others go on.
pub fn generate_all(
    urls: &[String],
    parallel: u32,
    problems: &[Problem],
    settings: &Settings,
    path: &Path,
    deadline: Option<Instant>,
    new_watch: &(dyn Fn() -> Box<dyn Watch> + Sync),
) -> anyhow::Result<Outcome> {
    let mut wanted: BTreeSet<(String, u32)> =
        problems.iter().flat_map(|p| (0..settings.samples).map(|s| (p.id.clone(), s))).collect();
    let answers = load_answers(path)?;
    for a in &answers {
        ensure!(wanted.remove(&(a.id.clone(), a.sample)), "unexpected answer: {} sample {}", a.id, a.sample);
    }
    // All first samples, then all second ones: a run that is stopped early covers every problem.
    let queue: VecDeque<Task> = (0..settings.samples)
        .flat_map(|sample| problems.iter().map(move |p| (p, sample)))
        .filter(|(p, sample)| wanted.contains(&(p.id.clone(), *sample)))
        .map(|(p, sample)| Task { id: p.id.clone(), sample, prompt: settings.prompt(&p.question) })
        .collect();

    let total = wanted.len() + answers.len();
    let file = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    let (queue, results) = (Mutex::new(queue), Mutex::new((file, answers, false)));
    let errors = Mutex::new(Vec::new());
    let written = AtomicUsize::new(0);
    let started = Instant::now();
    // The first bytes only come after the question has been read, which can take
    // minutes on a CPU. After that llama-server sends a sign of life every 30 s.
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(600))
        .build();
    let work = |url: &str| -> anyhow::Result<()> {
        while !past(deadline) {
            let Some(task) = queue.lock().unwrap().pop_front() else { break };
            let name = format!("{} sample {}", task.id, task.sample);
            let mut watch = new_watch();
            let Some(a) = answer(&agent, url, &task, settings, watch.as_mut(), deadline, &written).context(name)? else { break };
            let line = serde_json::to_string(&a)? + "\n";
            let mut results = results.lock().unwrap();
            ensure!(!results.2, "an earlier answer couldn't be saved");
            // A full disk can cut a line short. The next answer would then be glued to it.
            let before = results.0.metadata()?.len();
            if let Err(e) = results.0.write_all(line.as_bytes()).and_then(|()| results.0.flush()) {
                results.2 = cut_to(path, before).is_err();
                return Err(e).context("saving an answer");
            }
            results.1.push(a);
            crate::log::progress(format_args!("{} of {total} answers", results.1.len()));
        }
        Ok(())
    };
    std::thread::scope(|scope| {
        for url in urls {
            for _ in 0..parallel {
                scope.spawn(|| {
                    if let Err(e) = work(url) {
                        errors.lock().unwrap().push(format!("{e:#}"));
                    }
                });
            }
        }
    });
    let (_, answers, _) = results.into_inner().unwrap();
    Ok(Outcome {
        missing: total - answers.len(),
        new_tokens: written.into_inner(),
        seconds: started.elapsed().as_secs_f64(),
        errors: errors.into_inner().unwrap(),
        answers,
    })
}

/// Everything that decides what a run's answers will be.
pub struct Job {
    pub release: Fingerprint,
    pub format: Format,
    pub settings: Settings,
    pub parallel: u32,
    /// Fingerprint of the problems file.
    pub problems: Fingerprint,
    /// How many problems it has. Recorded, so an incomplete run can be noticed later.
    pub questions: usize,
}

impl Job {
    /// What the run record says about the settings: everything that is sent,
    /// except the prompt and the seed, which differ per answer.
    pub fn recorded_settings(&self) -> serde_json::Value {
        let mut all = request_body("", &self.settings, 0);
        let map = all.as_object_mut().unwrap();
        map.remove("prompt");
        map.remove("seed");
        map.insert("questions".into(), self.questions.into());
        map.insert("samples".into(), self.settings.samples.into());
        map.insert("parallel".into(), self.parallel.into());
        map.insert("stop_loops".into(), json!(self.settings.stop_loops.map(|r| (r.ngram, r.window, r.share))));
        if !self.settings.thinking {
            // Older runs don't have this setting. Without it, they can still be resumed and compared.
            map.insert("thinking".into(), false.into());
        }
        all
    }
}

/// Makes a new run, or reopens run `resume` if it was started with exactly the same job.
pub fn open_run(ctx: &Context, job: &Job, resume: Option<&str>) -> anyhow::Result<(RunRecord, PathBuf)> {
    let settings = job.recorded_settings();
    let inputs = BTreeMap::from([("problems".to_string(), job.problems.clone())]);
    let Some(id) = resume else {
        return crate::run::create(ctx, "generate", &job.release, job.format, settings, inputs);
    };
    let (record, dir) = crate::run::find_same(ctx, id, "generate", &job.release, job.format, &settings, &inputs)?;
    Ok((crate::run::reopen(&dir, record)?, dir))
}

pub struct Options {
    pub problems_file: PathBuf,
    pub settings: Settings,
    pub parallel: u32,
    pub format: Format,
    /// One server per GPU; empty means one on the CPU.
    pub gpus: Vec<u32>,
    pub max_time: Option<Duration>,
    pub resume: Option<String>,
}

/// A checked request, before anything has run.
pub struct Plan {
    pub problems: Vec<Problem>,
    /// The problems file's text.
    pub content: String,
    pub job: Job,
    /// Tokens to set aside per answer, question included.
    pub context: u32,
}

/// Checks everything that can be checked without running the model.
pub fn plan(ctx: &Context, id: &str, o: &Options) -> anyhow::Result<Plan> {
    let s = &o.settings;
    ensure!(s.samples > 0 && s.max_tokens > 0 && o.parallel > 0, "samples, max-tokens and parallel must be at least 1");
    ensure!(s.temperature >= 0.0 && s.temperature.is_finite(), "bad temperature {}", s.temperature);
    let file = o.problems_file.display().to_string();
    let content = std::fs::read_to_string(&o.problems_file).with_context(|| format!("reading {file}"))?;
    let problems = parse_problems(&content).context(file)?;
    // A token is at least one byte, so this always leaves room for the full answer, also
    // for the two tokens that turn thinking off.
    let longest = problems.iter().map(|p| render(&p.question).len()).max().unwrap_or(0) as u32;
    let context = (longest + s.max_tokens.min(MAX_CONTEXT) + 1).next_multiple_of(256);
    ensure!(context <= MAX_CONTEXT, "question and answer together can be at most {MAX_CONTEXT} tokens");
    let job = Job {
        release: crate::release::full_id(ctx, id)?,
        format: o.format,
        settings: Settings { window: context, ..s.clone() },
        parallel: o.parallel,
        problems: Fingerprint::of_bytes(content.as_bytes()),
        questions: problems.len(),
    };
    Ok(Plan { problems, content, job, context })
}

/// The whole `generate` command. `reserve` gets the run and the number of answers
/// to generate, just before the first request.
pub fn generate(
    ctx: &Context,
    id: &str,
    o: &Options,
    reserve: &mut dyn FnMut(&str, usize) -> anyhow::Result<()>,
) -> anyhow::Result<(RunRecord, Outcome)> {
    let begun = Instant::now();
    let Plan { problems, content, job, context } = plan(ctx, id, o)?;
    let total = problems.len() * o.settings.samples as usize;
    // A resume is checked before anything starts, so a refused one costs nothing.
    let mut complete = false;
    let earlier = match &o.resume {
        Some(run) => {
            let inputs = BTreeMap::from([("problems".to_string(), job.problems.clone())]);
            let (record, dir) =
                crate::run::find_same(ctx, run, "generate", &job.release, job.format, &job.recorded_settings(), &inputs)?;
            let answers = std::fs::read(dir.join("answers.jsonl")).unwrap_or_default();
            complete = answers.iter().filter(|&&b| b == b'\n').count() >= total;
            ensure!(!complete || record.finished.is_none(), "nothing is missing from {run}: it has all {total} answers");
            Some((record, dir))
        }
        None => None,
    };

    // A run that was stopped right after its last answer only needs its record finished.
    let mut servers = Vec::new();
    if !complete {
        let program = crate::server::program(&ctx.root)?;
        let gguf = crate::gguf::ensure(ctx, id, o.format)?;
        let gpus = if o.gpus.is_empty() { vec![None] } else { o.gpus.iter().copied().map(Some).collect() };
        for gpu in gpus {
            servers.push(Server::start(&program, &gguf, o.parallel, context, gpu)?);
        }
    }
    let urls: Vec<String> = servers.iter().map(|s| s.url().to_string()).collect();

    let (record, dir) = match earlier {
        Some((record, dir)) => {
            reserve(&record.id, total)?;
            // Only now, so that a refused resume leaves a finished run as it is.
            (crate::run::reopen(&dir, record)?, dir)
        }
        None => crate::run::pay(open_run(ctx, &job, None)?, &mut |id| reserve(id, total))?,
    };
    // Kept with the answers, so they can be read together later.
    std::fs::write(dir.join("problems.jsonl"), content)?;
    let deadline = o.max_time.map(|t| begun + t);
    let path = dir.join("answers.jsonl");
    let outcome = generate_all(&urls, o.parallel, &problems, &job.settings, &path, deadline, &|| job.settings.watch())
        .map_err(|e| anyhow!("run {}: {e:#}", record.id))?;
    Ok((crate::run::finish(&dir, record)?, outcome))
}
