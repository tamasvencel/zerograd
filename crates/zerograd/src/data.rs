//! The question files under `data/`, as listed in `data/manifest.json`. The
//! files themselves aren't in git; `tools/data/prepare.py` makes them.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Context as _;
use serde::Deserialize;

use crate::fingerprint::Fingerprint;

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
