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
use zerograd::engine::Point;
use zerograd::fingerprint::Fingerprint;
use zerograd::generate::{open_run, Answer, Job, Settings, Stop};
use zerograd::model::{TensorEntry, MTP_PREFIX, TEXT_PREFIX, VISION_PREFIX};
use zerograd::record::Recorder;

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
    project(&fixture_tensors())
}

/// A project whose base model has these tensors.
pub fn project(tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Tiny {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let base = root.join("models/base");
    std::fs::create_dir_all(&base).unwrap();
    std::fs::write(base.join("config.json"), br#"{"fixture": true}"#).unwrap();
    std::fs::write(base.join("tokenizer.json"), b"{}").unwrap();
    write_safetensors(&base.join("model.safetensors"), tensors);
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

/// Runs one command line and returns its exit code and output.
pub fn cli(t: &Tiny, args: &[&str]) -> (i32, String) {
    let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
    let mut out = Vec::new();
    let code = zerograd::cli::run(&t.ctx.root, &args, &mut out);
    (code, String::from_utf8(out).unwrap())
}

/// Residual rows whose every number is `value(position)`.
pub fn rows(positions: std::ops::Range<usize>, value: impl Fn(usize) -> f32) -> Vec<f32> {
    positions.flat_map(|p| vec![value(p); 1024]).collect()
}

/// Records the texts at the residual stream of the given layers. Each position
/// has a label and a value, which fills its whole row.
pub fn recorded_at(layers: &[u32], texts: &[&[(&str, f32)]]) -> Recorder {
    let mut rec = Recorder::new(layers.iter().map(|&l| (Point::Residual, l)).collect(), 0, 1);
    for text in texts {
        rec.begin(text.iter().map(|(l, _)| l.to_string()).collect(), None);
        for &layer in layers {
            rec.rows(Point::Residual, layer, 0, &rows(0..text.len(), |p| text[p].1)).unwrap();
        }
    }
    rec
}

pub fn recorded(texts: &[&[(&str, f32)]]) -> Recorder {
    recorded_at(&[0], texts)
}

/// Saves `save`'s output as a run, finished or not, and returns its id.
pub fn saved_run(t: &Tiny, kind: &str, finished: bool, save: impl Fn(&Path)) -> String {
    saved_run_of(t, &t.ctx.base.id, kind, finished, save)
}

/// The same for a run of any model.
pub fn saved_run_of(t: &Tiny, model: &Fingerprint, kind: &str, finished: bool, save: impl Fn(&Path)) -> String {
    let format = zerograd::gguf::Format::F32;
    let (record, dir) =
        zerograd::run::create(&t.ctx, kind, model, format, serde_json::json!({}), Default::default()).unwrap();
    save(&dir.join("record.safetensors"));
    let id = record.id.clone();
    if finished {
        zerograd::run::finish(&dir, record).unwrap();
    }
    id
}

/// A made-up answer. Its text must never show up in a command's output.
pub fn answer(id: &str, tokens: Vec<i32>, stop: Stop) -> Answer {
    Answer { id: id.into(), sample: 0, seed: 1, tokens, text: "canary".into(), stop, seconds: 1.0 }
}

/// Saves a finished generation run with these answers to `problems` (a problems
/// file's text), and returns its id.
pub fn answered(t: &Tiny, answers: &[Answer], settings: Settings, questions: usize, problems: &str) -> String {
    let job = Job {
        release: t.ctx.base.id.clone(),
        format: zerograd::gguf::Format::F32,
        settings,
        parallel: 2,
        problems: Fingerprint::of_bytes(problems.as_bytes()),
        questions,
    };
    let (record, dir) = open_run(&t.ctx, &job, None).unwrap();
    let lines: String = answers.iter().map(|a| serde_json::to_string(a).unwrap() + "\n").collect();
    std::fs::write(dir.join("answers.jsonl"), lines).unwrap();
    std::fs::write(dir.join("problems.jsonl"), problems).unwrap();
    zerograd::run::finish(&dir, record).unwrap().id
}

/// Writes data/manifest.json, listing files as (name, content, sealed), and the files.
pub fn write_data(t: &Tiny, files: &[(&str, &str, bool)]) {
    let data = t.ctx.root.join("data");
    let mut listed = serde_json::Map::new();
    for (name, content, sealed) in files {
        std::fs::create_dir_all(data.join(name).parent().unwrap()).unwrap();
        std::fs::write(data.join(name), content).unwrap();
        let info = serde_json::json!({
            "count": content.lines().count(), "fingerprint": Fingerprint::of_bytes(content.as_bytes()), "sealed": sealed,
        });
        listed.insert(name.to_string(), info);
    }
    std::fs::write(data.join("manifest.json"), serde_json::json!({ "files": listed }).to_string()).unwrap();
}
