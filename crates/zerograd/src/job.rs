//! Runs on Kaggle. The run folder is made here, by `job make`, and Kaggle fills
//! it in, so a run looks the same wherever it was made.
//!
//! `runs/<run-id>/job/` holds everything Kaggle needs: `spec.json`, the inputs,
//! the release with all its parents, and the run's record. kaggle/job.py sends
//! it, and kaggle/run/run.py is what runs there, or kaggle/train/run.py for training.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, ensure, Context as _};
use serde::{Deserialize, Serialize};

use crate::context::Context;
use crate::fingerprint::Fingerprint;
use crate::gguf::Format;
use crate::run::RunRecord;
use crate::{generate, record, train};

/// Kaggle stops long sessions. Sources say after 12 hours, or 9; this stays an
/// hour below the lower one. Longer work is a second job with --resume.
pub const MAX_MINUTES: u32 = 480;

/// The files of a job travel inside the job's script, which can't be big.
/// Beyond this many bytes, the largest go into a private Kaggle dataset.
pub const MAX_BYTES: usize = 700_000;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobSpec {
    pub run_id: String,
    /// When the job was made. It tells two jobs for the same run apart.
    #[serde(default)]
    pub made: String,
    pub release: Fingerprint,
    /// Folder names of the release and all its parents, oldest first. Empty for the base.
    pub releases: Vec<String>,
    /// Arguments for `zerograd` on Kaggle. After `train`, those for train.py.
    pub command: Vec<String>,
    pub inputs: BTreeMap<String, Fingerprint>,
    /// The files that are too large for the script and travel as a dataset.
    #[serde(default)]
    pub big: BTreeMap<String, Fingerprint>,
    /// The source code that Kaggle's programs must be built from. Training doesn't use them.
    pub source: Fingerprint,
    pub max_minutes: u32,
}

/// Fingerprint of the source code: one line per file, `<path> <fingerprint>`,
/// sorted. Line endings count as the same on Windows and Linux.
/// kaggle/job.py computes the same value.
pub fn source_fingerprint(root: &Path) -> anyhow::Result<Fingerprint> {
    fn walk(dir: &Path, name: &str, out: &mut BTreeMap<String, PathBuf>) -> anyhow::Result<()> {
        for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
            let entry = entry?;
            let name = format!("{name}/{}", entry.file_name().to_string_lossy());
            if entry.file_type()?.is_dir() {
                walk(&entry.path(), &name, out)?;
            } else {
                out.insert(name, entry.path());
            }
        }
        Ok(())
    }
    let mut files = BTreeMap::new();
    for name in ["Cargo.toml", "Cargo.lock"] {
        files.insert(name.to_string(), root.join(name));
    }
    for name in ["crates", "vendor"] {
        walk(&root.join(name), name, &mut files)?;
    }
    let mut lines = String::new();
    for (name, path) in files {
        let raw = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        let mut data = Vec::with_capacity(raw.len());
        for (i, &b) in raw.iter().enumerate() {
            if !(b == b'\r' && raw.get(i + 1) == Some(&b'\n')) {
                data.push(b);
            }
        }
        lines += &format!("{name} {}\n", Fingerprint::of_bytes(&data));
    }
    Ok(Fingerprint::of_bytes(lines.as_bytes()))
}

/// What a job runs.
pub enum Work {
    Generate(generate::Options),
    Record {
        options: record::Options,
        /// As typed on the command line.
        layers: String,
        points: String,
    },
    Train(train::Options),
}

/// The release and its parents, oldest first.
fn release_chain(ctx: &Context, release: &Fingerprint) -> anyhow::Result<Vec<String>> {
    crate::release::chain(ctx, release)?; // checks every patch, and that it ends at the base
    let (mut names, mut current) = (Vec::new(), release.clone());
    while current != ctx.base.id {
        names.push(current.short().to_string());
        current = crate::release::load_release(ctx, current.as_str())?.0.parent;
    }
    names.reverse();
    Ok(names)
}

/// Makes a run and its job folder. `reserve` gets the run, and the number of answers and of
/// texts of the whole run, once everything has been checked.
pub fn make(
    ctx: &Context,
    id: &str,
    work: Work,
    max_minutes: u32,
    reserve: &mut dyn FnMut(&str, usize, usize) -> anyhow::Result<()>,
) -> anyhow::Result<JobSpec> {
    ensure!((1..=MAX_MINUTES).contains(&max_minutes), "--max-minutes can be 1 to {MAX_MINUTES} on Kaggle");
    let source = source_fingerprint(&ctx.root)?;

    // The rest of the command follows below, once the run has a name.
    let (kind, format, settings, resume, total, mut command);
    let release;
    // The input files by name, and their fingerprints as the run's record has them.
    let (files, inputs);
    let one = |input: &str, content: String| {
        let inputs = BTreeMap::from([(input.to_string(), Fingerprint::of_bytes(content.as_bytes()))]);
        (BTreeMap::from([(format!("{input}.jsonl"), content.into_bytes())]), inputs)
    };
    let mut names = Vec::new(); // of trainings
    let text = |s: &str| s.to_string();
    match work {
        Work::Generate(o) => {
            ensure!(o.max_time.is_none(), "for a job, --max-minutes goes before the word generate");
            let plan = generate::plan(ctx, id, &o)?;
            let s = &o.settings;
            let gpus = if o.gpus.is_empty() { vec![0, 1] } else { o.gpus.clone() };
            let gpus: Vec<String> = gpus.iter().map(u32::to_string).collect();
            command = vec![
                text("--problems"), text("job/problems.jsonl"),
                text("--samples"), s.samples.to_string(),
                text("--max-tokens"), s.max_tokens.to_string(),
                text("--temperature"), s.temperature.to_string(),
                text("--parallel"), o.parallel.to_string(),
                text("--format"), o.format.to_string(),
                text("--gpus"), gpus.join(","),
                text("--max-minutes"), max_minutes.to_string(),
            ];
            if s.stop_loops.is_some() {
                command.push(text("--stop-loops"));
            }
            if !s.thinking {
                command.push(text("--no-thinking"));
            }
            command.push(text("--resume"));
            total = plan.problems.len() * s.samples as usize;
            settings = plan.job.recorded_settings();
            (files, inputs) = one("problems", plan.content);
            (kind, format, release, resume) = ("generate", o.format, plan.job.release, o.resume);
        }
        Work::Record { options: o, layers, points } => {
            ensure!(o.run.is_none(), "--run is only for Kaggle's side");
            let plan = record::plan(ctx, id, &o)?;
            command = vec![
                text("--texts"), text("job/texts.jsonl"),
                text("--layers"), layers,
                text("--points"), points,
                text("--sample"), o.sample.to_string(),
                text("--seed"), o.seed.to_string(),
                text("--run"),
            ];
            total = plan.texts.len();
            (files, inputs) = one("texts", plan.content);
            (kind, format, settings, release, resume) = ("record", Format::F32, plan.settings, plan.release, None);
        }
        Work::Train(o) => {
            release = crate::release::full_id(ctx, id)?;
            ensure!(release == ctx.base.id, "training starts from the base");
            let plan = train::plan(ctx, &o)?;
            command = Vec::new();
            if let Some(n) = o.limit_steps {
                command.extend([text("--limit-steps"), n.to_string()]);
            }
            total = plan.names.len();
            (files, inputs) = (plan.files.clone(), train::fingerprints(&plan.files));
            (kind, format, settings, resume, names) = ("train", Format::F32, plan.settings, o.resume, plan.names);
        }
    }
    let releases = release_chain(ctx, &release)?;

    // A resumed run brings along the answers or trainings it already has.
    let earlier = match &resume {
        None => None,
        Some(run) => {
            let (record, dir) = crate::run::find_same(ctx, run, kind, &release, format, &settings, &inputs)?;
            ensure!(
                record.finished.is_some() || !dir.join("job/spec.json").exists(),
                "{run} already has a job whose results weren't fetched yet"
            );
            Some((record, dir))
        }
    };
    let input_files: Vec<String> = files.keys().cloned().collect();
    let mut files = files;
    let mut done = 0;
    if let Some((_, dir)) = &earlier {
        if kind == "train" {
            let found;
            (found, done) = train::earlier(dir, &names)?;
            files.extend(found.into_iter().map(|(name, data)| (format!("earlier/{name}"), data)));
        } else {
            let answers = std::fs::read(dir.join("answers.jsonl")).unwrap_or_default();
            done = answers.iter().filter(|&&b| b == b'\n').count();
            if !answers.is_empty() {
                files.insert("answers.jsonl".to_string(), answers);
            }
        }
    }
    ensure!(done < total, "nothing is missing from this run");
    let mut pay = |id: &str| match kind {
        "generate" => reserve(id, total, 0),
        "record" => reserve(id, 0, total),
        _ => Ok(()), // the author can't train
    };

    let (record, dir) = match earlier {
        Some((record, dir)) => {
            pay(&record.id)?;
            (crate::run::reopen(&dir, record)?, dir)
        }
        None => crate::run::pay(crate::run::create(ctx, kind, &release, format, settings, inputs)?, &mut pay)?,
    };
    let model = if releases.is_empty() { "base" } else { release.as_str() };
    if kind == "train" {
        command.insert(0, text(kind));
    } else {
        command.splice(0..0, [text(kind), text(model)]);
        command.push(record.id.clone());
    }
    let mut by_size: Vec<_> = files.iter().collect();
    by_size.sort_by_key(|(_, data)| std::cmp::Reverse(data.len()));
    let mut in_script: usize = files.values().map(Vec::len).sum();
    let mut big = BTreeMap::new();
    for (name, data) in by_size {
        if in_script > MAX_BYTES {
            big.insert(name.to_string(), Fingerprint::of_bytes(data));
            in_script -= data.len();
        }
    }
    let spec = JobSpec {
        run_id: record.id,
        made: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Nanos, true),
        release,
        releases,
        command,
        inputs: input_files.into_iter().map(|name| (name.clone(), Fingerprint::of_bytes(&files[&name]))).collect(),
        big,
        source,
        max_minutes,
    };

    // spec.json goes in last: without it, a folder is not a job.
    let job = dir.join("job");
    if job.exists() {
        std::fs::remove_dir_all(&job)?; // of an earlier job, already fetched
    }
    std::fs::create_dir(&job)?;
    for (name, data) in &files {
        let to = job.join(name);
        std::fs::create_dir_all(to.parent().unwrap())?;
        std::fs::write(to, data)?;
    }
    std::fs::copy(dir.join("run.json"), job.join("run.json"))?;
    std::fs::copy(ctx.root.join("models/base.json"), job.join("base.json"))?;
    for name in &spec.releases {
        let to = job.join("releases").join(name);
        std::fs::create_dir_all(&to)?;
        for entry in std::fs::read_dir(ctx.releases_dir().join(name))? {
            let entry = entry?;
            std::fs::copy(entry.path(), to.join(entry.file_name()))?;
        }
    }
    std::fs::write(job.join("spec.json"), serde_json::to_string_pretty(&spec)? + "\n")?;
    Ok(spec)
}

/// Runs `kaggle/job.py <command> run <run-id> ...` and returns what it printed.
fn job_py(ctx: &Context, command: &str, run_id: &str, more: &[&Path]) -> anyhow::Result<String> {
    let (_, dir) = crate::run::load(ctx, run_id)?;
    ensure!(dir.join("job/spec.json").is_file(), "{run_id} has no job; make one with: zerograd job make");
    let r = Command::new(crate::gguf::python(&ctx.root))
        .args(["-X", "utf8"])
        .arg(ctx.root.join("kaggle/job.py"))
        .args([command, "run", run_id])
        .args(more)
        .output()
        .context("running kaggle/job.py")?;
    let (out, err) = (String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr));
    ensure!(r.status.success(), "kaggle/job.py {command}: {}{}", out, err.trim());
    Ok(out.trim().to_string())
}

pub fn push(ctx: &Context, run_id: &str) -> anyhow::Result<String> {
    ensure!(crate::run::load(ctx, run_id)?.0.finished.is_none(), "{run_id} is already finished");
    job_py(ctx, "push", run_id, &[])
}

pub fn status(ctx: &Context, run_id: &str) -> anyhow::Result<String> {
    job_py(ctx, "status", run_id, &[])
}

/// What run.py says about its work. The job can end before the last two are there.
#[derive(Deserialize)]
struct Results {
    /// `job_id` of the job that this is the output of.
    job: Option<Fingerprint>,
    exit: Option<i32>,
    report: Option<String>,
}

/// Says which job a folder holds. Two jobs for the same run differ in it. kaggle/run/run.py computes the same.
pub fn job_id(job: &Path) -> anyhow::Result<Fingerprint> {
    let mut text = String::new();
    for name in ["spec.json", "answers.jsonl"] {
        let path = job.join(name);
        let found = if path.exists() { Fingerprint::of_file(&path)?.as_str()["sha256:".len()..].to_string() } else { "none".into() };
        text += &format!("{name} {found}\n");
    }
    Ok(Fingerprint::of_bytes(text.as_bytes()))
}

/// Downloads a finished job's results into its run folder. Returns what the
/// command printed on Kaggle. With `unfinished`, takes the answers of a job that
/// was stopped, and leaves the run open for --resume.
pub fn fetch(ctx: &Context, run_id: &str, unfinished: bool) -> anyhow::Result<String> {
    let (record, dir) = crate::run::load(ctx, run_id)?;
    ensure!(record.finished.is_none(), "{run_id} was already fetched");
    let tmp = tempfile::Builder::new().prefix(".fetch-").tempdir_in(ctx.runs_dir())?;
    let tmp_path = std::path::absolute(tmp.path())?;
    job_py(ctx, "fetch", run_id, &[&tmp_path])?;
    let text = std::fs::read_to_string(tmp_path.join("results.json"))
        .context("the job has no results; see its log: python kaggle/job.py log run <run-id>")?;
    let results: Results = serde_json::from_str(&text).context("bad results.json")?;
    check_job(&results, &dir)?;
    if unfinished && record.kind == "train" {
        let (done, begun) = salvage_trainings(ctx, run_id, &tmp_path.join("run"))?;
        return Ok(format!("{done} trainings are done and {begun} have begun; go on with: zerograd job make train ... --resume {run_id}\n"));
    }
    if unfinished {
        let (new, all) = salvage(ctx, run_id, &tmp_path.join("run"))?;
        return Ok(format!("{new} new answers, {all} in all; go on with: zerograd job make ... --resume {run_id}\n"));
    }
    let (Some(exit), Some(report)) = (results.exit, results.report) else {
        bail!("the job stopped early; see its log. To keep what it has: zerograd job fetch {run_id} --unfinished");
    };
    accept(ctx, run_id, &tmp_path.join("run")).with_context(|| format!("Kaggle's command ended with code {exit}:\n{report}"))?;
    std::fs::write(dir.join("job/report.txt"), &report)?;
    Ok(report)
}

/// Kaggle keeps the output of the job before, until the next one has some.
fn check_job(results: &Results, dir: &Path) -> anyhow::Result<()> {
    let ours = job_id(&dir.join("job"))?;
    ensure!(
        results.job.as_ref() == Some(&ours),
        "Kaggle's output is from another job for this run, probably the one before; has this one been pushed, and has it ended?"
    );
    Ok(())
}

/// Checks that a folder holds this run, not finished.
fn unfinished_run(ctx: &Context, run_id: &str, folder: &Path) -> anyhow::Result<(RunRecord, PathBuf)> {
    let (ours, dir) = crate::run::load(ctx, run_id)?;
    let text = std::fs::read_to_string(folder.join("run.json")).context("the results have no run.json")?;
    let theirs: RunRecord = serde_json::from_str(&text).context("bad run.json in the results")?;
    ensure!(theirs.finished.is_none(), "this job did finish: fetch it without --unfinished");
    ensure!(theirs == ours, "the results belong to another run");
    Ok((ours, dir))
}

/// The same as `salvage` for a training job. Returns how many trainings of the
/// run are done now, and how many others have a saved state.
pub fn salvage_trainings(ctx: &Context, run_id: &str, folder: &Path) -> anyhow::Result<(usize, usize)> {
    let (ours, dir) = unfinished_run(ctx, run_id, folder)?;
    let names = train::names(&ours)?;
    for name in names.iter().filter(|n| !train::is_done(&dir, n)) {
        let files = if train::is_done(folder, name) { train::results(name).to_vec() } else { vec![train::state(name)] };
        for file in files.iter().filter(|f| folder.join(f).exists()) {
            let partial = dir.join(format!("{file}.partial"));
            std::fs::copy(folder.join(file), &partial)?;
            std::fs::rename(&partial, dir.join(file))?;
        }
    }
    train::drop_old_states(&dir, &names)?;
    if dir.join("job").exists() {
        std::fs::remove_dir_all(dir.join("job"))?; // so that the next job can be made
    }
    let done = names.iter().filter(|n| train::is_done(&dir, n)).count();
    let begun = names.iter().filter(|n| dir.join(train::state(n)).exists()).count();
    Ok((done, begun))
}

/// Takes the answers of a job that was stopped before it could finish the run.
/// Returns how many are new, and how many there are now.
pub fn salvage(ctx: &Context, run_id: &str, folder: &Path) -> anyhow::Result<(usize, usize)> {
    const FILE: &str = "answers.jsonl";
    let (ours, dir) = unfinished_run(ctx, run_id, folder)?;
    ensure!(ours.kind == "generate", "only answers and trainings can be kept from an unfinished job");
    let read = |path: PathBuf| if path.exists() { std::fs::read(path) } else { Ok(Vec::new()) };
    let (old, mut new) = (read(dir.join(FILE))?, read(folder.join(FILE))?);
    new.truncate(new.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1)); // a half-written line
    ensure!(new.starts_with(&old), "{FILE} is already there with other contents");
    let lines = |bytes: &[u8]| bytes.iter().filter(|&&b| b == b'\n').count();
    let partial = dir.join(format!("{FILE}.partial"));
    std::fs::write(&partial, &new)?;
    std::fs::rename(&partial, dir.join(FILE))?;
    std::fs::remove_dir_all(dir.join("job"))?; // so that the next job can be made
    Ok((lines(&new) - lines(&old), lines(&new)))
}

/// Checks a downloaded run folder and moves it into `runs/<run-id>/`. If
/// anything is wrong, the run stays as it was.
pub fn accept(ctx: &Context, run_id: &str, folder: &Path) -> anyhow::Result<()> {
    let (ours, dir) = crate::run::load(ctx, run_id)?;
    ensure!(ours.finished.is_none(), "{run_id} was already fetched");
    let text = std::fs::read_to_string(folder.join("run.json")).context("the results have no run.json")?;
    let theirs: RunRecord = serde_json::from_str(&text).context("bad run.json in the results")?;
    ensure!(theirs.finished.is_some(), "the run didn't finish");
    let as_ours = RunRecord { outputs: BTreeMap::new(), finished: None, ..theirs.clone() };
    ensure!(as_ours == ours, "the results belong to another run");
    ensure!(!theirs.outputs.is_empty(), "the run has no results. To free it for another job: zerograd job fetch {run_id} --unfinished");
    let trainings = if ours.kind == "train" { train::names(&ours)? } else { Vec::new() };
    // A training goes on from its state, so a later state replaces the one before.
    let states: Vec<String> = trainings.iter().map(|n| train::state(n)).collect();
    if ours.kind == "train" {
        let known = |file: &String| states.contains(file) || trainings.iter().any(|n| train::results(n).contains(file));
        for name in theirs.outputs.keys() {
            ensure!(known(name), "{name} doesn't belong to any training of this run");
        }
    }

    for entry in std::fs::read_dir(folder)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        ensure!(name == "run.json" || theirs.outputs.contains_key(&name), "{name} isn't listed in run.json");
    }
    for (name, expected) in &theirs.outputs {
        ensure!(crate::measured::valid_part(name), "bad file name {name:?}");
        let new = folder.join(name);
        ensure!(new.is_file(), "{name} is missing from the results");
        ensure!(Fingerprint::of_file(&new)? == *expected, "{name} doesn't match run.json: it was changed or cut short");
        // Only a resumed run already has a file here, and it may only have grown.
        let old = dir.join(name);
        if old.exists() && !states.contains(name) && !std::fs::read(&new)?.starts_with(&std::fs::read(&old)?) {
            bail!("{name} is already there with other contents");
        }
    }
    // run.json goes last: it is what marks the run as finished.
    for name in theirs.outputs.keys().map(String::as_str).chain(["run.json"]) {
        let partial = dir.join(format!("{name}.partial"));
        std::fs::copy(folder.join(name), &partial)?;
        std::fs::rename(&partial, dir.join(name))?;
    }
    train::drop_old_states(&dir, &trainings)
}
