//! Measured vectors: numbers zerograd computed from the model's activations
//! (for example "the average difference at layer 15 between looping and normal
//! text"), saved once and then pinned in edit files by their fingerprint.
//!
//! Stored at `runs/<run>/vectors/<name>.safetensors` as one F32 tensor named
//! `vector` with shape `[n]`. Files are never overwritten: a fingerprint in an edit
//! must keep meaning the same numbers forever.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context as _};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

use crate::fingerprint::Fingerprint;

/// `"<run>/<name>"` -> `runs/<run>/vectors/<name>.safetensors`.
pub fn measured_path(runs_dir: &Path, reference: &str) -> PathBuf {
    let (run, name) = reference.split_once('/').unwrap_or((reference, ""));
    runs_dir.join(run).join("vectors").join(format!("{name}.safetensors"))
}

/// A run or vector name: letters, digits, `_`, `-` and `.`, not starting with `.`.
/// This keeps a reference like `"../../x"` from pointing outside `runs/`.
pub(crate) fn valid_part(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('.')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

/// Checks that a reference has the form `<run>/<name>` with safe parts.
pub fn check_reference(reference: &str) -> anyhow::Result<()> {
    match reference.split_once('/') {
        Some((run, name)) if valid_part(run) && valid_part(name) => Ok(()),
        _ => bail!("measured reference {reference:?} must look like \"<run>/<name>\" (letters, digits, _ - .)"),
    }
}

/// Saves a measured vector and returns its file's fingerprint. Refuses to overwrite.
pub fn save_measured(runs_dir: &Path, run: &str, name: &str, values: &[f32]) -> anyhow::Result<Fingerprint> {
    let reference = format!("{run}/{name}");
    check_reference(&reference)?;
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        bail!("measured vector {reference} must be non-empty and finite");
    }
    let path = measured_path(runs_dir, &reference);
    std::fs::create_dir_all(path.parent().unwrap())?;

    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let view = TensorView::new(Dtype::F32, vec![values.len()], &raw)?;
    let bytes = safetensors::serialize([("vector", view)], None)?;

    // create_new fails if the file exists, so two runs can't race to overwrite it.
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .with_context(|| format!("{} already exists or can't be created; measured vectors are never overwritten", path.display()))?;
    f.write_all(&bytes)?;
    drop(f);
    Fingerprint::of_file(&path)
}

/// Loads a measured vector, refusing it if the file's fingerprint isn't `expected`.
pub fn load_measured(runs_dir: &Path, reference: &str, expected: &Fingerprint) -> anyhow::Result<Vec<f32>> {
    check_reference(reference)?;
    let path = measured_path(runs_dir, reference);
    if !path.is_file() {
        bail!("measured vector {reference:?} not found at {}", path.display());
    }
    let actual = Fingerprint::of_file(&path)?;
    if &actual != expected {
        bail!("measured vector {reference:?}: fingerprint does not match (file has {actual}, edit says {expected})");
    }
    let bytes = std::fs::read(&path)?;
    let st = SafeTensors::deserialize(&bytes).map_err(|e| anyhow::anyhow!("{}: {e:?}", path.display()))?;
    let t = st.tensor("vector").map_err(|_| anyhow::anyhow!("{}: no tensor named `vector`", path.display()))?;
    if t.dtype() != Dtype::F32 || t.shape().len() != 1 {
        bail!("{}: `vector` must be F32 with one dimension", path.display());
    }
    Ok(t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}
