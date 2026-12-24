//! The model's tensors: which ones exist (the inventory) and reading their values.
//!
//! A safetensors file is: 8 bytes (header length n, little-endian), n bytes of JSON
//! header (name -> dtype, shape, byte range), then the raw tensor data. We never
//! parse the JSON ourselves; the `safetensors` crate does that.
//!
//! Files are memory-mapped: the OS pages in only the bytes we touch, so reading one
//! column of a 1.75 GB model costs a few KB of RAM, not 1.75 GB.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context as _};
use half::bf16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};

use crate::context::Context;

/// Prefix of the text model's tensors (the part we edit).
pub const TEXT_PREFIX: &str = "model.language_model.";
/// Prefix of the vision encoder's tensors (listed, never editable).
pub const VISION_PREFIX: &str = "model.visual.";
/// Prefix of the multi-token-prediction head (listed, never editable).
pub const MTP_PREFIX: &str = "mtp.";

/// One tensor in the model files.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorEntry {
    /// The name in the file, e.g. `model.language_model.layers.15.mlp.down_proj.weight`.
    pub full_name: String,
    /// The name used in edits, e.g. `layers.15.mlp.down_proj`. `None` if not editable.
    pub short_name: Option<String>,
    /// Shape as stored: `[out, in]` for matrices.
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    /// Plain-words description of what the tensor does.
    pub role: String,
    pub editable: bool,
    /// File name inside the model folder.
    pub file: String,
    /// Absolute byte offset of the first element in `file`.
    pub data_start: u64,
}

impl TensorEntry {
    pub fn numel(&self) -> u64 {
        self.shape.iter().map(|&d| d as u64).product()
    }

    /// The name to show: short if there is one, else full.
    pub fn display_name(&self) -> &str {
        self.short_name.as_deref().unwrap_or(&self.full_name)
    }
}

/// Short name: full name minus TEXT_PREFIX and minus a trailing `.weight`.
/// Only text tensors have one.
fn short_name(full: &str) -> Option<String> {
    let rest = full.strip_prefix(TEXT_PREFIX)?;
    Some(rest.strip_suffix(".weight").unwrap_or(rest).to_string())
}

/// What a tensor does, from its name. Written from the real names in Qwen3.5-0.8B.
/// "(1 + w)": these RMSNorm gains are stored centred on 0 and applied as 1 + w
/// (the stored values average about 0.24 and include negatives); Task 3's
/// reference check confirms it.
fn role(full: &str) -> String {
    if full.starts_with(VISION_PREFIX) {
        return "vision encoder (not editable)".into();
    }
    if full.starts_with(MTP_PREFIX) {
        return "multi-token prediction head (not editable)".into();
    }
    let Some(s) = short_name(full) else { return "other".into() };
    // Drop "layers.N." so one table covers every layer.
    let part = match s.strip_prefix("layers.") {
        Some(rest) => rest.split_once('.').map_or(rest, |(_, p)| p),
        None => s.as_str(),
    };
    let r = match part {
        "embed_tokens" => "token embeddings; tied, so also the output matrix (row t = token t)",
        "norm" => "final RMSNorm gain, before the output matrix (1 + w)",
        "input_layernorm" => "RMSNorm gain before the attention/DeltaNet block (1 + w)",
        "post_attention_layernorm" => "RMSNorm gain before the MLP (1 + w)",
        "mlp.gate_proj" => "MLP gate: row j = what neuron j reads (through SiLU)",
        "mlp.up_proj" => "MLP up: row j = what neuron j reads",
        "mlp.down_proj" => "MLP down: column j = what neuron j writes",
        "self_attn.q_proj" => "gated attention: row j = what is read for head j / 512: the first 256 rows of a head are its query, the next 256 its output gate",
        "self_attn.k_proj" => "gated attention: keys (2 KV heads x 256)",
        "self_attn.v_proj" => "gated attention: values (2 KV heads x 256)",
        "self_attn.q_norm" => "gated attention: per-head RMSNorm on queries (1 + w)",
        "self_attn.k_norm" => "gated attention: per-head RMSNorm on keys (1 + w)",
        "self_attn.o_proj" => "gated attention: output; column = what one value dimension writes",
        "linear_attn.in_proj_qkv" => "Gated DeltaNet: row j = what is read: rows 0:2048 queries, 2048:4096 keys, 4096:6144 values",
        "linear_attn.in_proj_z" => "Gated DeltaNet: output gate",
        "linear_attn.in_proj_a" => "Gated DeltaNet: decay input, one row per head",
        "linear_attn.in_proj_b" => "Gated DeltaNet: write strength (beta), one row per head",
        "linear_attn.conv1d" => "Gated DeltaNet: short causal convolution over q, k, v",
        "linear_attn.A_log" => "Gated DeltaNet: decay rate per head (log); F32",
        "linear_attn.dt_bias" => "Gated DeltaNet: decay time-step bias per head",
        "linear_attn.norm" => "Gated DeltaNet: gated RMSNorm gain on the output (w); F32",
        "linear_attn.out_proj" => "Gated DeltaNet: output; column = what one value dimension writes",
        _ => "other",
    };
    r.into()
}

/// Every tensor in the model folder, sorted by full name.
#[derive(Debug, Clone)]
pub struct Inventory {
    entries: Vec<TensorEntry>,
    /// Both full and short names -> index into `entries`.
    index: HashMap<String, usize>,
}

impl Inventory {
    /// Reads the header of every `*.safetensors` file in `dir`.
    pub fn from_dir(dir: &Path) -> anyhow::Result<Inventory> {
        let mut entries = Vec::new();
        for file in safetensors_files(dir)? {
            let path = dir.join(&file);
            let map = map_file(&path)?;
            let (header_len, meta) = SafeTensors::read_metadata(&map)
                .map_err(|e| anyhow::anyhow!("{}: not a valid safetensors file: {e:?}", path.display()))?;
            for (name, info) in meta.tensors() {
                let full_name = name.to_string();
                let short = short_name(&full_name);
                // Editable = a text tensor stored as BF16. The F32 ones (A_log,
                // linear_attn.norm) are listed but wait for a later plan, because
                // edits round to BF16 and patches store BF16 bits.
                let editable = short.is_some() && info.dtype == Dtype::BF16;
                entries.push(TensorEntry {
                    role: role(&full_name),
                    short_name: short,
                    full_name,
                    shape: info.shape.clone(),
                    dtype: info.dtype,
                    editable,
                    file: file.clone(),
                    data_start: 8 + header_len as u64 + info.data_offsets.0 as u64,
                });
            }
        }
        entries.sort_by(|a, b| a.full_name.cmp(&b.full_name));

        let mut index = HashMap::new();
        for (i, e) in entries.iter().enumerate() {
            if index.insert(e.full_name.clone(), i).is_some() {
                bail!("tensor {} appears in more than one file", e.full_name);
            }
        }
        for (i, e) in entries.iter().enumerate() {
            if let Some(s) = &e.short_name {
                if let Some(j) = index.insert(s.clone(), i) {
                    bail!("short name {s} is ambiguous: {} and {}", entries[j].full_name, e.full_name);
                }
            }
        }
        Ok(Inventory { entries, index })
    }

    pub fn entries(&self) -> &[TensorEntry] {
        &self.entries
    }

    /// Finds a tensor by short or full name.
    pub fn resolve(&self, name: &str) -> Option<&TensorEntry> {
        self.index.get(name).map(|&i| &self.entries[i])
    }
}

/// The `*.safetensors` file names directly inside `dir`, sorted.
fn safetensors_files(dir: &Path) -> anyhow::Result<Vec<String>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading folder {}", dir.display()))? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if entry.file_type()?.is_file() && name.ends_with(".safetensors") {
            files.push(name);
        }
    }
    files.sort();
    if files.is_empty() {
        bail!("no .safetensors files in {}", dir.display());
    }
    Ok(files)
}

fn map_file(path: &Path) -> anyhow::Result<Mmap> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: the map is read-only. If another program changed the file while it is
    // mapped we could read torn values; fingerprints catch that for anything we save.
    unsafe { Mmap::map(&file) }.with_context(|| format!("memory-mapping {}", path.display()))
}

/// Read access to the values of a model folder, memory-mapped.
pub struct ModelBytes {
    dir: PathBuf,
    maps: HashMap<String, Mmap>,
}

impl ModelBytes {
    /// Maps every file that `inv` refers to, inside `dir`.
    pub fn open(dir: &Path, inv: &Inventory) -> anyhow::Result<ModelBytes> {
        let mut maps = HashMap::new();
        for e in inv.entries() {
            if !maps.contains_key(&e.file) {
                maps.insert(e.file.clone(), map_file(&dir.join(&e.file))?);
            }
        }
        Ok(ModelBytes { dir: dir.to_path_buf(), maps })
    }

    /// Maps the base model of the project.
    pub fn open_base(ctx: &Context) -> anyhow::Result<ModelBytes> {
        ModelBytes::open(&ctx.root.join(&ctx.base.dir), &ctx.inventory)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The raw bytes of element `flat`. Panics if `flat` is out of range: that is
    /// a bug in the caller, never a user error (edits are checked before this).
    fn element_bytes(&self, e: &TensorEntry, flat: u64, size: u64) -> &[u8] {
        assert!(flat < e.numel(), "{}: element {flat} out of range ({} elements)", e.full_name, e.numel());
        let map = &self.maps[&e.file];
        let at = (e.data_start + flat * size) as usize;
        &map[at..at + size as usize]
    }

    /// All raw bytes of a tensor (little-endian elements), straight from the map.
    pub fn tensor_bytes(&self, e: &TensorEntry) -> &[u8] {
        let size = (e.dtype.bitsize() / 8) as u64;
        let start = e.data_start as usize;
        &self.maps[&e.file][start..start + (e.numel() * size) as usize]
    }

    /// The BF16 bit pattern of element `flat`. Only for BF16 tensors.
    pub fn get_bits(&self, e: &TensorEntry, flat: u64) -> u16 {
        assert_eq!(e.dtype, Dtype::BF16, "{}: get_bits needs a BF16 tensor", e.full_name);
        let b = self.element_bytes(e, flat, 2);
        u16::from_le_bytes([b[0], b[1]])
    }

    /// Element `flat` as f32 (exact for BF16 and F32).
    pub fn get_f32(&self, e: &TensorEntry, flat: u64) -> f32 {
        match e.dtype {
            Dtype::BF16 => bf16::from_bits(self.get_bits(e, flat)).to_f32(),
            Dtype::F32 => {
                let b = self.element_bytes(e, flat, 4);
                f32::from_le_bytes([b[0], b[1], b[2], b[3]])
            }
            other => panic!("{}: dtype {other:?} is not supported", e.full_name),
        }
    }

    /// Calls `f` with every row of a tensor, in order, as f32. Much faster than
    /// `get_f32` for whole tensors, and it never holds more than one row. A
    /// tensor with one dimension is a single row.
    pub fn for_rows(&self, e: &TensorEntry, mut f: impl FnMut(usize, &[f32])) {
        let width = *e.shape.last().expect("a tensor with dimensions");
        let size = e.dtype.bitsize() / 8;
        let mut row = vec![0.0; width];
        for (i, raw) in self.tensor_bytes(e).chunks_exact(width * size).enumerate() {
            let cells = row.iter_mut().zip(raw.chunks_exact(size));
            match e.dtype {
                Dtype::BF16 => cells.for_each(|(x, b)| *x = bf16::from_le_bytes([b[0], b[1]]).to_f32()),
                Dtype::F32 => cells.for_each(|(x, b)| *x = f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
                other => panic!("{}: dtype {other:?} is not supported", e.full_name),
            }
            f(i, &row);
        }
    }

    /// Row `i` of a 2-D tensor `[rows, cols]`. For `up_proj` and `gate_proj`
    /// that is what neuron i reads from the residual stream.
    pub fn row(&self, e: &TensorEntry, i: usize) -> Vec<f32> {
        assert_eq!(e.shape.len(), 2, "{}: row needs a 2-D tensor", e.full_name);
        let (rows, cols) = (e.shape[0], e.shape[1]);
        assert!(i < rows, "{}: row {i} out of range ({rows} rows)", e.full_name);
        (0..cols).map(|c| self.get_f32(e, (i * cols + c) as u64)).collect()
    }

    /// Column `j` of a 2-D tensor `[rows, cols]`: element (r, j) for every r.
    /// For `down_proj` that is what neuron j writes into the residual stream.
    pub fn column(&self, e: &TensorEntry, j: usize) -> Vec<f32> {
        assert_eq!(e.shape.len(), 2, "{}: column needs a 2-D tensor", e.full_name);
        let (rows, cols) = (e.shape[0], e.shape[1]);
        assert!(j < cols, "{}: column {j} out of range ({cols} columns)", e.full_name);
        (0..rows).map(|r| self.get_f32(e, (r * cols + j) as u64)).collect()
    }
}
