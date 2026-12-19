//! The base model record: which files make up the original, unedited model,
//! and the fingerprint of each one. Saved as `models/base.json`.
//!
//! Every release later says "I am base X plus these changes", so the base must be
//! pinned exactly: if one byte of the model differs, the base id differs.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context};
use serde::{Deserialize, Serialize};

use crate::fingerprint::Fingerprint;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaseModel {
    /// The model folder, relative to the project root (e.g. `models/base`).
    pub dir: PathBuf,
    /// File name -> fingerprint. A BTreeMap keeps the names sorted, so the
    /// JSON and the id come out the same on every machine.
    pub files: BTreeMap<String, Fingerprint>,
    /// One fingerprint for the whole model, computed from `files`.
    pub id: Fingerprint,
}

/// Where the record is saved.
fn record_path(root: &Path) -> PathBuf {
    root.join("models").join("base.json")
}

/// The base id: the fingerprint of the lines "<name> <fingerprint>\n", sorted by name.
fn base_id(files: &BTreeMap<String, Fingerprint>) -> Fingerprint {
    let mut text = String::new();
    for (name, fp) in files {
        text.push_str(&format!("{name} {fp}\n"));
    }
    Fingerprint::of_bytes(text.as_bytes())
}

/// Fingerprints every regular file directly inside `dir`. Subfolders are skipped,
/// so the downloader's `.cache/` folder doesn't count as part of the model.
fn fingerprint_dir(dir: &Path) -> anyhow::Result<BTreeMap<String, Fingerprint>> {
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(dir).with_context(|| format!("reading folder {}", dir.display()))? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry
            .file_name()
            .into_string()
            .map_err(|n| anyhow::anyhow!("file name is not valid UTF-8: {n:?}"))?;
        files.insert(name, Fingerprint::of_file(&entry.path())?);
    }
    if files.is_empty() {
        bail!("no files in {}", dir.display());
    }
    Ok(files)
}

/// Records the model in `dir` as the base and saves `root/models/base.json`.
pub fn init_base(root: &Path, dir: &Path) -> anyhow::Result<BaseModel> {
    // Store the folder relative to the root, so the record works on any machine.
    let rel = dir.strip_prefix(root).unwrap_or(dir).to_path_buf();
    let files = fingerprint_dir(&root.join(&rel))?;
    let base = BaseModel { id: base_id(&files), dir: rel, files };

    let path = record_path(root);
    fs::create_dir_all(path.parent().unwrap())?;
    fs::write(&path, serde_json::to_string_pretty(&base)? + "\n")
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(base)
}

/// Reads `root/models/base.json`.
pub fn load_base(root: &Path) -> anyhow::Result<BaseModel> {
    let path = record_path(root);
    let text = fs::read_to_string(&path)
        .with_context(|| format!("reading {} (run `zerograd base init` first?)", path.display()))?;
    let base: BaseModel = serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    // Guard against a hand-edited record: the id must match the file list.
    if base_id(&base.files) != base.id {
        bail!("{}: id does not match its file list", path.display());
    }
    Ok(base)
}

/// Re-hashes every recorded file. The error names each file that changed or is missing.
pub fn verify_base(root: &Path, base: &BaseModel) -> anyhow::Result<()> {
    let dir = root.join(&base.dir);
    let mut problems = Vec::new();
    for (name, expected) in &base.files {
        let path = dir.join(name);
        if !path.is_file() {
            problems.push(format!("{name}: missing"));
        } else if &Fingerprint::of_file(&path)? != expected {
            problems.push(format!("{name}: changed"));
        }
    }
    if !problems.is_empty() {
        bail!("base model in {} does not match the record:\n  {}", dir.display(), problems.join("\n  "));
    }
    Ok(())
}
