//! Runs on Kaggle. The run folder is made here, by `job make`, and Kaggle fills
//! it in, so a run looks the same wherever it was made.
//!
//! `runs/<run-id>/job/` holds everything Kaggle needs: `spec.json`, the inputs,
//! the release with all its parents, and the run's record. kaggle/job.py sends
//! it, and kaggle/run/run.py is what runs there.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, ensure, Context as _};
use serde::{Deserialize, Serialize};

use crate::context::Context;
use crate::fingerprint::Fingerprint;
use crate::gguf::Format;
use crate::run::RunRecord;
use crate::{generate, record};

/// Kaggle stops long sessions. Sources say after 12 hours, or 9; this stays an
/// hour below the lower one. Longer work is a second job with --resume.
pub const MAX_MINUTES: u32 = 480;

/// The files of a job travel inside the job's script, which can't be big.
/// Beyond this many bytes, the largest go into a private Kaggle dataset.
pub const MAX_BYTES: usize = 700_000;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JobSpec {
    pub run_id: String,
    pub release: Fingerprint,
    /// Folder names of the release and all its parents, oldest first. Empty for the base.
    pub releases: Vec<String>,
    /// Arguments for `zerograd` on Kaggle.
    pub command: Vec<String>,
    pub inputs: BTreeMap<String, Fingerprint>,
    /// The files that are too large for the script and travel as a dataset.
    #[serde(default)]
    pub big: BTreeMap<String, Fingerprint>,
    /// The source code that Kaggle's programs must be built from.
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

/// Makes a run and its job folder. `reserve` gets the number of answers and of
/// texts, once everything has been checked.
pub fn make(
    ctx: &Context,
    id: &str,
    work: Work,
    max_minutes: u32,
    reserve: &mut dyn FnMut(usize, usize) -> anyhow::Result<()>,
) -> anyhow::Result<JobSpec> {
    ensure!((1..=MAX_MINUTES).contains(&max_minutes), "--max-minutes can be 1 to {MAX_MINUTES} on Kaggle");
    let source = source_fingerprint(&ctx.root)?;

    // The rest of the command follows below, once the run has a name.
    let (kind, input, content, format, settings, resume, total, mut command);
    let release;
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
            command.push(text("--resume"));
            total = plan.problems.len() * s.samples as usize;
            settings = plan.job.recorded_settings();
            (kind, input, content, format, release, resume) =
                ("generate", "problems", plan.content, o.format, plan.job.release, o.resume);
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
            (kind, input, content, format, settings, release, resume) =
                ("record", "texts", plan.content, Format::F32, plan.settings, plan.release, None);
        }
    }
    let releases = release_chain(ctx, &release)?;
    let input_fp = Fingerprint::of_bytes(content.as_bytes());
    let inputs = BTreeMap::from([(input.to_string(), input_fp.clone())]);

    // A resumed run brings along the answers it already has.
    let earlier = match &resume {
        None => None,
        Some(run) => {
            let (record, dir) = crate::run::find_same(ctx, run, kind, &release, format, &settings, &inputs)?;
            ensure!(
                record.finished.is_some() || !dir.join("job").exists(),
                "{run} already has a job whose results weren't fetched yet"
            );
            Some((record, dir))
        }
    };
    let answers = match &earlier {
        Some((_, dir)) => std::fs::read(dir.join("answers.jsonl")).unwrap_or_default(),
        None => Vec::new(),
    };
    let done = answers.iter().filter(|&&b| b == b'\n').count();
    ensure!(done < total, "nothing is missing from this run");
    if kind == "generate" {
        reserve(total - done, 0)?;
    } else {
        reserve(0, total)?;
    }

    let (record, dir) = match earlier {
        Some((record, dir)) => (crate::run::reopen(&dir, record)?, dir),
        None => crate::run::create(ctx, kind, &release, format, settings, inputs)?,
    };
    let model = if releases.is_empty() { "base" } else { release.as_str() };
    command.splice(0..0, [text(kind), text(model)]);
    command.push(record.id.clone());
    let file = format!("{input}.jsonl");
    let mut files = [(file.as_str(), content.as_bytes()), ("answers.jsonl", &answers[..])];
    files.sort_by_key(|(_, data)| std::cmp::Reverse(data.len()));
    let mut in_script: usize = files.iter().map(|(_, data)| data.len()).sum();
    let mut big = BTreeMap::new();
    for (name, data) in files {
        if in_script > MAX_BYTES {
            big.insert(name.to_string(), Fingerprint::of_bytes(data));
            in_script -= data.len();
        }
    }
    let spec = JobSpec {
        run_id: record.id,
        release,
        releases,
        command,
        inputs: BTreeMap::from([(file.clone(), input_fp)]),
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
    std::fs::write(job.join(file), &content)?;
    std::fs::copy(dir.join("run.json"), job.join("run.json"))?;
    std::fs::copy(ctx.root.join("models/base.json"), job.join("base.json"))?;
    if !answers.is_empty() {
        std::fs::write(job.join("answers.jsonl"), &answers)?;
    }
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

/// What run.py says about its work.
#[derive(Deserialize)]
struct Results {
    exit: i32,
    report: String,
}

/// Downloads a finished job's results into its run folder. Returns what the
/// command printed on Kaggle.
pub fn fetch(ctx: &Context, run_id: &str) -> anyhow::Result<String> {
    let (record, dir) = crate::run::load(ctx, run_id)?;
    ensure!(record.finished.is_none(), "{run_id} was already fetched");
    let tmp = tempfile::Builder::new().prefix(".fetch-").tempdir_in(ctx.runs_dir())?;
    let tmp_path = std::path::absolute(tmp.path())?;
    job_py(ctx, "fetch", run_id, &[&tmp_path])?;
    let text = std::fs::read_to_string(tmp_path.join("results.json"))
        .context("the job has no results; see its log: python kaggle/job.py log run <run-id>")?;
    let results: Results = serde_json::from_str(&text).context("the job stopped early; see its log")?;
    accept(ctx, run_id, &tmp_path.join("run"))
        .with_context(|| format!("Kaggle's command ended with code {}:\n{}", results.exit, results.report))?;
    std::fs::write(dir.join("job/report.txt"), &results.report)?;
    Ok(results.report)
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
    ensure!(!theirs.outputs.is_empty(), "the run has no outputs");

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
        if old.exists() && !std::fs::read(&new)?.starts_with(&std::fs::read(&old)?) {
            bail!("{name} is already there with other contents");
        }
    }
    // run.json goes last: it is what marks the run as finished.
    for name in theirs.outputs.keys().map(String::as_str).chain(["run.json"]) {
        let partial = dir.join(format!("{name}.partial"));
        std::fs::copy(folder.join(name), &partial)?;
        std::fs::rename(&partial, dir.join(name))?;
    }
    Ok(())
}
