//! The question files under `data/`, as listed in `data/manifest.json`. The
//! files themselves aren't in git; `tools/data/prepare.py` makes them.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context as _};
use serde::Deserialize;

use crate::fingerprint::Fingerprint;
use crate::run::RunRecord;
use crate::stats::SplitMix;

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    /// By path inside `data/`, for example `sealed/math500.jsonl`.
    pub files: BTreeMap<String, FileInfo>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FileInfo {
    /// Questions, or answers in a `.key.jsonl` file.
    pub count: usize,
    pub fingerprint: Fingerprint,
    /// Test data: nobody may see it before the final test.
    pub sealed: bool,
}

impl Manifest {
    pub fn load(root: &Path) -> anyhow::Result<Manifest> {
        let text = std::fs::read_to_string(root.join("data/manifest.json"))
            .context("reading data/manifest.json (make it with tools/data/prepare.py)")?;
        serde_json::from_str(&text).context("data/manifest.json")
    }

    /// Whether a file with this fingerprint is test data, whatever it is called
    /// and wherever it lies.
    pub fn is_sealed(&self, file: &Fingerprint) -> bool {
        self.files.values().any(|f| f.sealed && f.fingerprint == *file)
    }
}

/// Whether a file with this fingerprint is test data. Without a manifest (on
/// Kaggle, for example) nothing is known to be.
pub fn is_sealed(root: &Path, file: &Fingerprint) -> anyhow::Result<bool> {
    Ok(root.join("data/manifest.json").exists() && Manifest::load(root)?.is_sealed(file))
}

/// Whether a run used test data. It keeps the fingerprint of its questions, so
/// this also holds after a trip to Kaggle, where files get other names.
pub fn sealed_run(root: &Path, run: &RunRecord) -> anyhow::Result<bool> {
    for file in run.inputs.values() {
        if is_sealed(root, file)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// `count` random questions of the practice pool, ready for `generate`. The
/// same seed always picks the same ones. `from` is gsm8k or math; None is both.
/// Questions that are in one of the files `without` are left out.
pub fn pick(root: &Path, count: usize, seed: u64, from: Option<&str>, without: &[PathBuf]) -> anyhow::Result<String> {
    const FILE: &str = "practice/pool.jsonl";
    let manifest = Manifest::load(root)?;
    let info = manifest.files.get(FILE).with_context(|| format!("data/manifest.json has no {FILE}"))?;
    let text = std::fs::read_to_string(root.join("data").join(FILE))
        .with_context(|| format!("reading data/{FILE} (make it with tools/data/prepare.py)"))?;
    ensure!(Fingerprint::of_bytes(text.as_bytes()) == info.fingerprint, "data/{FILE} was changed");

    let mut used = BTreeSet::new();
    for file in without {
        let text = std::fs::read_to_string(root.join(file)).with_context(|| format!("reading {}", file.display()))?;
        let questions = crate::generate::parse_problems(&text).with_context(|| file.display().to_string())?;
        used.extend(questions.into_iter().map(|p| p.id));
    }
    // Every id starts with its source: gsm8k-train-17, math-train-algebra-5.
    let mut lines = Vec::new();
    for (problem, line) in crate::generate::parse_problems(&text)?.iter().zip(text.lines()) {
        if from.is_none_or(|f| problem.id.split('-').next() == Some(f)) && !used.contains(&problem.id) {
            lines.push(line);
        }
    }
    ensure!(count > 0 && count <= lines.len(), "there are {} questions to pick from", lines.len());
    let mut random = SplitMix::new(seed);
    for i in 0..count {
        let j = i + random.below((lines.len() - i) as u64) as usize;
        lines.swap(i, j);
    }
    Ok(lines[..count].join("\n") + "\n")
}
