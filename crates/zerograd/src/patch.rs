//! A patch: every weight an edit changed, with its old and new BF16 bits.
//!
//! Applying a patch to its parent gives a bit-identical model on any machine, and
//! applying it reversed (old and new swapped) restores the parent exactly. Only
//! the bits are stored, never re-computed, so nothing depends on floating-point
//! details of the machine that applies it.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Context as _};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

use crate::fingerprint::Fingerprint;

/// The changed elements of one tensor. `idx` is strictly ascending; `old` and `new`
/// are BF16 bit patterns at those flat indices.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorPatch {
    pub idx: Vec<u64>,
    pub old: Vec<u16>,
    pub new: Vec<u16>,
}

/// All changed tensors, keyed by full tensor name.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Patch {
    pub tensors: BTreeMap<String, TensorPatch>,
}

impl Patch {
    pub fn changed_weights(&self) -> u64 {
        self.tensors.values().map(|t| t.idx.len() as u64).sum()
    }

    /// The patch that undoes this one.
    pub fn reversed(&self) -> Patch {
        let tensors = self
            .tensors
            .iter()
            .map(|(name, t)| (name.clone(), TensorPatch { idx: t.idx.clone(), old: t.new.clone(), new: t.old.clone() }))
            .collect();
        Patch { tensors }
    }

    /// Saves as safetensors: `<name>/idx` (U64), `<name>/old` and `<name>/new` (BF16).
    /// No `__metadata__`, so the same patch always gives the same bytes and fingerprint.
    pub fn save(&self, path: &Path) -> anyhow::Result<Fingerprint> {
        let bytes = self.to_bytes()?;
        std::fs::write(path, &bytes).with_context(|| format!("writing {}", path.display()))?;
        Ok(Fingerprint::of_bytes(&bytes))
    }

    /// The exact bytes `save` writes. Their fingerprint is the patch fingerprint.
    pub fn to_bytes(&self) -> anyhow::Result<Vec<u8>> {
        let mut buffers: Vec<(String, Dtype, usize, Vec<u8>)> = Vec::new();
        for (name, t) in &self.tensors {
            let n = t.idx.len();
            buffers.push((format!("{name}/idx"), Dtype::U64, n, t.idx.iter().flat_map(|x| x.to_le_bytes()).collect()));
            buffers.push((format!("{name}/old"), Dtype::BF16, n, t.old.iter().flat_map(|x| x.to_le_bytes()).collect()));
            buffers.push((format!("{name}/new"), Dtype::BF16, n, t.new.iter().flat_map(|x| x.to_le_bytes()).collect()));
        }
        let views = buffers
            .iter()
            .map(|(name, dtype, n, raw)| Ok((name.clone(), TensorView::new(*dtype, vec![*n], raw)?)))
            .collect::<Result<Vec<_>, safetensors::SafeTensorError>>()?;
        Ok(safetensors::serialize(views, None)?)
    }

    pub fn load(path: &Path) -> anyhow::Result<Patch> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let st = SafeTensors::deserialize(&bytes).map_err(|e| anyhow::anyhow!("{}: {e:?}", path.display()))?;
        let mut tensors = BTreeMap::new();
        for name in st.names() {
            let Some(base) = name.strip_suffix("/idx") else { continue };
            let get = |part: &str, dtype: Dtype| -> anyhow::Result<Vec<u8>> {
                let t = st.tensor(&format!("{base}/{part}")).map_err(|_| anyhow::anyhow!("patch is missing {base}/{part}"))?;
                if t.dtype() != dtype || t.shape().len() != 1 {
                    bail!("{base}/{part} must be a 1-D {dtype:?} tensor");
                }
                Ok(t.data().to_vec())
            };
            let idx: Vec<u64> = get("idx", Dtype::U64)?
                .chunks_exact(8)
                .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
                .collect();
            let bits = |raw: Vec<u8>| -> Vec<u16> { raw.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect() };
            let old = bits(get("old", Dtype::BF16)?);
            let new = bits(get("new", Dtype::BF16)?);
            if old.len() != idx.len() || new.len() != idx.len() {
                bail!("{base}: idx, old and new have different lengths");
            }
            if idx.windows(2).any(|w| w[0] >= w[1]) {
                bail!("{base}: idx is not strictly ascending");
            }
            tensors.insert(base.to_string(), TensorPatch { idx, old, new });
        }
        let parts = st.names().len();
        if parts != 3 * tensors.len() {
            bail!("{}: unexpected tensors in the patch file", path.display());
        }
        Ok(Patch { tensors })
    }
}
