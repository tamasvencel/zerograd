//! Run folders: every time the model is used, the run gets its own folder,
//! `runs/<run-id>/`, with a `run.json` saying which model, which settings and
//! which files went in and came out.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context as _};
use serde::{Deserialize, Serialize};

use crate::context::Context;
use crate::fingerprint::Fingerprint;
use crate::gguf::{Format, LLAMA_COMMIT};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    /// `<YYYYMMDD-HHMMSS>-<kind>-<release short or "base">`, in UTC.
    pub id: String,
    /// What was done, for example `generate` or `record`.
    pub kind: String,
    /// The model that ran: a release id, or the base id for the unedited model.
    pub release: Fingerprint,
    /// The llama.cpp commit.
    pub llama_cpp: String,
    pub format: Format,
    pub settings: serde_json::Value,
    pub inputs: BTreeMap<String, Fingerprint>,
    /// The files the run made. Filled in by `finish`.
    pub outputs: BTreeMap<String, Fingerprint>,
    pub started: String,
    /// None while the run is going, or if it was interrupted.
    pub finished: Option<String>,
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

/// Writes `run.json` under a temporary name first, so it is never half-written.
fn write_record(dir: &Path, record: &RunRecord) -> anyhow::Result<()> {
    let partial = dir.join("run.json.partial");
    std::fs::write(&partial, serde_json::to_string_pretty(record)? + "\n")?;
    std::fs::rename(&partial, dir.join("run.json"))?;
    Ok(())
}

/// Makes a new run folder and its record.
pub fn create(
    ctx: &Context,
    kind: &str,
    release: &Fingerprint,
    format: Format,
    settings: serde_json::Value,
    inputs: BTreeMap<String, Fingerprint>,
) -> anyhow::Result<(RunRecord, PathBuf)> {
    let model = if *release == ctx.base.id { "base" } else { release.short() };
    let name = format!("{}-{kind}-{model}", chrono::Utc::now().format("%Y%m%d-%H%M%S"));
    std::fs::create_dir_all(ctx.runs_dir())?;
    // Creating the folder is what claims the name, so two runs can't share one.
    let mut id = name.clone();
    let mut next = 2;
    let dir = loop {
        let dir = ctx.runs_dir().join(&id);
        match std::fs::create_dir(&dir) {
            Ok(()) => break dir,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                id = format!("{name}-{next}");
                next += 1;
            }
            Err(e) => return Err(e).with_context(|| format!("creating {}", dir.display())),
        }
    };
    let record = RunRecord {
        id,
        kind: kind.to_string(),
        release: release.clone(),
        llama_cpp: LLAMA_COMMIT.to_string(),
        format,
        settings,
        inputs,
        outputs: BTreeMap::new(),
        started: now(),
        finished: None,
    };
    write_record(&dir, &record)?;
    Ok((record, dir))
}

/// Pays for a run that was just made. If that is refused, the run disappears again.
pub fn pay(
    made: (RunRecord, PathBuf),
    pay: &mut dyn FnMut(&str) -> anyhow::Result<()>,
) -> anyhow::Result<(RunRecord, PathBuf)> {
    if let Err(e) = pay(&made.0.id) {
        std::fs::remove_dir_all(&made.1)?;
        return Err(e);
    }
    Ok(made)
}

/// Fingerprints every file directly in the run folder and marks the run as
/// finished. `texts.jsonl`, `scores.jsonl` and `examples.jsonl` are left out:
/// `label`, `score` and `examples` make them later, from the results.
pub fn finish(dir: &Path, mut record: RunRecord) -> anyhow::Result<RunRecord> {
    if record.finished.is_some() {
        bail!("run {} is already finished", record.id);
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if entry.file_type()?.is_file() && !["run.json", "texts.jsonl", "scores.jsonl", "examples.jsonl"].contains(&name.as_str()) {
            record.outputs.insert(name, Fingerprint::of_file(&entry.path())?);
        }
    }
    record.finished = Some(now());
    write_record(dir, &record)?;
    Ok(record)
}

/// Loads run `id`, and refuses it unless it was started with exactly these settings.
pub fn find_same(
    ctx: &Context,
    id: &str,
    kind: &str,
    release: &Fingerprint,
    format: Format,
    settings: &serde_json::Value,
    inputs: &BTreeMap<String, Fingerprint>,
) -> anyhow::Result<(RunRecord, PathBuf)> {
    let (r, dir) = load(ctx, id)?;
    ensure!(r.kind == kind, "{id} is a {} run", r.kind);
    ensure!(r.release == *release, "{id} ran another model: {}", r.release.short());
    ensure!(r.format == format, "{id} used format {}", r.format);
    ensure!(r.llama_cpp == LLAMA_COMMIT, "{id} used another llama.cpp version");
    let other: Vec<&str> = inputs.iter().filter(|(name, fp)| r.inputs.get(*name) != Some(fp)).map(|(name, _)| name.as_str()).collect();
    ensure!(r.inputs == *inputs, "{id} used another input file: {}", other.join(", "));
    ensure!(r.settings == *settings, "{id} has other settings: {}", r.settings);
    for (name, expected) in &r.outputs {
        ensure!(Fingerprint::of_file(&dir.join(name))? == *expected, "{id}: {name} was changed");
    }
    Ok((r, dir))
}

/// Marks a finished run as running again, so more can be added to it.
pub fn reopen(dir: &Path, mut record: RunRecord) -> anyhow::Result<RunRecord> {
    record.finished = None;
    record.outputs.clear();
    write_record(dir, &record)?;
    Ok(record)
}

/// Reads a run's record.
pub fn load(ctx: &Context, id: &str) -> anyhow::Result<(RunRecord, PathBuf)> {
    // The same rule as for measured vectors: a run id can't point outside runs/.
    crate::measured::check_reference(&format!("{id}/x")).with_context(|| format!("{id:?} is not a run id"))?;
    let dir = ctx.runs_dir().join(id);
    let text = std::fs::read_to_string(dir.join("run.json")).with_context(|| format!("no run {id}"))?;
    let record: RunRecord = serde_json::from_str(&text).with_context(|| format!("run {id}: bad run.json"))?;
    if record.id != id {
        bail!("run {id}: its run.json belongs to run {}", record.id);
    }
    Ok((record, dir))
}
