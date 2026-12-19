//! Shared test fixture: a tiny fake "model" with six BF16 tensors, laid out like
//! the real one (text, vision and MTP prefixes), small enough to check by hand.
//! Element k of every tensor is bf16(0.01 * (k + 1)).

#![allow(dead_code)] // each test file uses a different part of this

use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use half::bf16;
use safetensors::tensor::TensorView;
use safetensors::Dtype;
use tempfile::TempDir;
use zerograd::context::Context;
use zerograd::model::{TensorEntry, MTP_PREFIX, TEXT_PREFIX, VISION_PREFIX};

pub struct Tiny {
    _tmp: TempDir, // deleted when the test ends
    pub ctx: Context,
}

/// `TEXT_PREFIX + short + ".weight"`.
pub fn full(short: &str) -> String {
    format!("{TEXT_PREFIX}{short}.weight")
}

/// The six fixture tensors: (full name, shape, values).
pub fn fixture_tensors() -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let shapes: [(String, Vec<usize>); 6] = [
        (full("embed_tokens"), vec![8, 4]),
        (full("layers.0.input_layernorm"), vec![4]),
        (full("layers.0.mlp.up_proj"), vec![6, 4]),
        (full("layers.0.mlp.down_proj"), vec![4, 6]),
        (format!("{VISION_PREFIX}blocks.0.attn.qkv.weight"), vec![3, 3]),
        (format!("{MTP_PREFIX}layers.0.mlp.down_proj.weight"), vec![4, 6]),
    ];
    shapes
        .into_iter()
        .map(|(name, shape)| {
            let n: usize = shape.iter().product();
            let values = (0..n).map(|k| 0.01 * (k + 1) as f32).collect();
            (name, shape, values)
        })
        .collect()
}

/// Writes the tensors as one BF16 safetensors file.
pub fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) {
    let bytes: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(name, shape, values)| {
            let raw = values.iter().flat_map(|v| bf16::from_f32(*v).to_bits().to_le_bytes()).collect();
            (name.clone(), shape.clone(), raw)
        })
        .collect();
    let views: Vec<(String, TensorView)> = bytes
        .iter()
        .map(|(name, shape, raw)| (name.clone(), TensorView::new(Dtype::BF16, shape.clone(), raw).unwrap()))
        .collect();
    std::fs::write(path, safetensors::serialize(views, None).unwrap()).unwrap();
}

/// A fresh project in a temporary folder, with the tiny model as its base.
pub fn tiny() -> Tiny {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let base = root.join("models/base");
    std::fs::create_dir_all(&base).unwrap();
    std::fs::write(base.join("config.json"), br#"{"fixture": true}"#).unwrap();
    std::fs::write(base.join("tokenizer.json"), b"{}").unwrap();
    write_safetensors(&base.join("model.safetensors"), &fixture_tensors());
    zerograd::base::init_base(root, &base).unwrap();
    let ctx = Context::open(root).unwrap();
    Tiny { _tmp: tmp, ctx }
}

/// Writes `root/edits/<name>.zg` and returns its path.
pub fn write_edit(t: &Tiny, name: &str, text: &str) -> PathBuf {
    let dir = t.ctx.root.join("edits");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.zg"));
    std::fs::write(&path, text).unwrap();
    path
}

/// Overwrites one BF16 element of `e` in `file`, in place.
pub fn poke_bf16(file: &Path, e: &TensorEntry, flat: u64, value: f32) {
    let mut f = std::fs::OpenOptions::new().write(true).open(file).unwrap();
    f.seek(SeekFrom::Start(e.data_start + 2 * flat)).unwrap();
    f.write_all(&bf16::from_f32(value).to_bits().to_le_bytes()).unwrap();
}

/// Copies every file of the project's base model folder into `to`.
pub fn copy_base(t: &Tiny, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    let from = t.ctx.root.join(&t.ctx.base.dir);
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), to.join(entry.file_name())).unwrap();
        }
    }
}
