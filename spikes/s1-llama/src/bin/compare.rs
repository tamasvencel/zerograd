//! Spike S3b: how close is llama.cpp to the official Qwen3.5 code?
//!
//! Usage: compare <model.gguf> <reference folder>
//!   e.g. compare models/gguf/base-bf16.gguf reference/base
//!
//! The reference folder comes from tools/reference/dump_reference.py:
//! ref.safetensors holds, per prompt p, `p<p>/ids`, `p<p>/logits` (last
//! position) and `p<p>/h3`, `h15`, `h19` (decoder layer outputs, [n, 1024]).
//! ref.json holds the prompt texts.
//!
//! For each prompt:
//!   1. tokenizer check: llama.cpp's tokens for the text vs the reference ids;
//!   2. values: the reference ids go straight into llama.cpp (so the
//!      tokenizers can't interfere), with l_out-3, l_out-15 and l_out-19
//!      captured, and the last position's logits read.
//!
//! Reported per prompt: top-1 token match, the largest |Δlogit|, and per layer
//! the lowest cosine over positions and ‖Δ‖/‖ref‖ over the whole [n, 1024].
//! Environment: S1_THREADS (default: all logical cores).

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, ensure, Context};
use llama_cpp_4::context::tensor_transaction::{
    CapturedTensorData, TensorAccess, TensorSelector, TensorTransactions,
};
use llama_cpp_4::prelude::*;
use safetensors::{Dtype, SafeTensors};

const LAYERS: [u32; 3] = [3, 15, 19];
/// Longest prompt we accept (the longest reference prompt has 291 tokens).
const MAX_ROWS: usize = 512;

fn f32s(st: &SafeTensors, name: &str) -> anyhow::Result<(Vec<usize>, Vec<f32>)> {
    let t = st.tensor(name).with_context(|| format!("reference has no {name}"))?;
    ensure!(t.dtype() == Dtype::F32, "{name} is {:?}, expected F32", t.dtype());
    let v = t.data().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    Ok((t.shape().to_vec(), v))
}

fn ids(st: &SafeTensors, name: &str) -> anyhow::Result<Vec<i64>> {
    let t = st.tensor(name).with_context(|| format!("reference has no {name}"))?;
    ensure!(t.dtype() == Dtype::I64, "{name} is {:?}, expected I64", t.dtype());
    Ok(t.data().chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect())
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// Lowest cosine over rows, and ‖a − b‖ / ‖b‖ over the whole matrix (b = reference).
fn layer_stats(a: &[f32], b: &[f32], width: usize) -> (f64, f64) {
    let mut min_cos = f64::INFINITY;
    let (mut diff2, mut ref2) = (0f64, 0f64);
    for (ra, rb) in a.chunks_exact(width).zip(b.chunks_exact(width)) {
        let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
        for (&x, &y) in ra.iter().zip(rb) {
            let (x, y) = (x as f64, y as f64);
            dot += x * y;
            na += x * x;
            nb += y * y;
            diff2 += (x - y) * (x - y);
        }
        ref2 += nb;
        min_cos = min_cos.min(dot / (na.sqrt() * nb.sqrt()));
    }
    (min_cos, (diff2 / ref2).sqrt())
}

struct Row {
    kind: String,
    n: usize,
    tok_ok: bool,
    top_ref: usize,
    top_ours: usize,
    max_dlogit: f64,
    max_abs_logit: f64,
    layers: Vec<(f64, f64)>,
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(args.len() == 3, "usage: compare <model.gguf> <reference folder>");
    let (gguf, refdir) = (&args[1], Path::new(&args[2]));
    let threads = std::env::var("S1_THREADS").ok().and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get() as i32).unwrap_or(4));

    let bytes = std::fs::read(refdir.join("ref.safetensors")).context("reading ref.safetensors")?;
    let st = SafeTensors::deserialize(&bytes)?;
    let meta: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(refdir.join("ref.json")).context("reading ref.json")?)?;
    let prompts = meta["prompts"].as_array().context("ref.json has no prompts")?;

    let backend = LlamaBackend::init()?;
    let model = LlamaModel::load_from_file(&backend, gguf, &LlamaModelParams::default())?;
    let width = model.n_embd() as usize;
    let n_vocab = model.n_vocab() as usize;
    println!("model: {gguf}\nreference: {}\nprompts: {}, threads: {threads}\n", refdir.display(), prompts.len());

    let started = Instant::now();
    let mut rows = Vec::new();
    for (p, prompt) in prompts.iter().enumerate() {
        let text = prompt["text"].as_str().context("prompt without text")?;
        let ref_ids = ids(&st, &format!("p{p}/ids"))?;
        let n = ref_ids.len();
        ensure!(n <= MAX_ROWS, "prompt {p} has {n} tokens, more than {MAX_ROWS}");

        // 1. Tokenizer check.
        let ours: Vec<i64> = model
            .str_to_token_with_special(text, AddBos::Never, Special::Tokenize)?
            .iter()
            .map(|t| t.0 as i64)
            .collect();
        let tok_ok = ours == ref_ids;
        if !tok_ok {
            let first = ours.iter().zip(&ref_ids).position(|(a, b)| a != b).unwrap_or(ours.len().min(n));
            println!("p{p}: tokenizer mismatch: {} tokens vs reference {n}, first difference at {first}", ours.len());
        }

        // 2. Values: feed the reference ids, capture the three layers.
        let mut selectors = LAYERS
            .iter()
            .map(|&l| TensorSelector::layer_output(l, width, MAX_ROWS, TensorAccess::ReadOnly, true))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        // The crate wants selectors sorted by name as text ("l_out-15" < "l_out-3").
        selectors.sort_by(|a, b| a.name().cmp(b.name()));
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(MAX_ROWS as u32))
            .with_n_batch(MAX_ROWS as u32)
            .with_n_ubatch(MAX_ROWS as u32)
            .with_n_threads(threads)
            .with_n_threads_batch(threads)
            .with_tensor_transactions(TensorTransactions::capture(selectors)?);
        let mut ctx = model.new_context(&backend, params)?;
        let mut batch = LlamaBatch::new(n, 1);
        for (i, &t) in ref_ids.iter().enumerate() {
            batch.add(LlamaToken(t as i32), i as i32, &[0], i == n - 1)?;
        }
        ctx.decode(&mut batch)?;
        let logits = ctx.get_logits_ith((n - 1) as i32).to_vec();
        ensure!(logits.len() == n_vocab, "logits have {} entries, vocab is {n_vocab}", logits.len());

        // Gather the captures per layer, in order (one per micro-batch).
        let mut captured: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        for cap in ctx.tensor_transactions_mut().context("no transactions on context")?.take_captures() {
            let CapturedTensorData::F32(data) = cap.data else { bail!("{} is not f32", cap.name) };
            ensure!(cap.shape.row_elements == width, "{} rows have {} elements", cap.name, cap.shape.row_elements);
            captured.entry(cap.name).or_default().extend(data);
        }
        drop(ctx);

        let (lshape, ref_logits) = f32s(&st, &format!("p{p}/logits"))?;
        ensure!(lshape == [n_vocab], "reference logits shape {lshape:?}, vocab is {n_vocab}");
        let max_dlogit = logits.iter().zip(&ref_logits).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max);
        let max_abs_logit = ref_logits.iter().map(|x| x.abs() as f64).fold(0.0, f64::max);

        let mut layers = Vec::new();
        for l in LAYERS {
            let ours = captured.get(&format!("l_out-{l}")).with_context(|| format!("l_out-{l} not captured"))?;
            let (shape, reference) = f32s(&st, &format!("p{p}/h{l}"))?;
            ensure!(shape == [n, width], "reference h{l} shape {shape:?}");
            ensure!(ours.len() == n * width, "l_out-{l}: {} values, expected {}", ours.len(), n * width);
            layers.push(layer_stats(ours, &reference, width));
        }

        let row = Row {
            kind: prompt["kind"].as_str().unwrap_or("?").to_string(),
            n,
            tok_ok,
            top_ref: argmax(&ref_logits),
            top_ours: argmax(&logits),
            max_dlogit,
            max_abs_logit,
            layers,
        };
        eprintln!("p{p} done ({n} tokens)");
        rows.push(row);
    }
    let secs = started.elapsed().as_secs_f64();

    // Markdown table, ready for RESULT.md.
    println!(
        "| p | kind | n | tokens match | top-1 match | max abs dlogit | max abs logit (ref) | h3 min cos | h3 rel | h15 min cos | h15 rel | h19 min cos | h19 rel |"
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for (p, r) in rows.iter().enumerate() {
        let top = if r.top_ours == r.top_ref { "yes".to_string() } else { format!("no ({} vs {})", r.top_ours, r.top_ref) };
        print!(
            "| {p} | {} | {} | {} | {top} | {:.4} | {:.2} |",
            r.kind, r.n, if r.tok_ok { "yes" } else { "**no**" }, r.max_dlogit, r.max_abs_logit
        );
        for (c, rel) in &r.layers {
            print!(" {c:.6} | {rel:.2e} |");
        }
        println!();
    }

    let worst = |f: &dyn Fn(&Row) -> f64, lowest: bool| {
        rows.iter().map(f).fold(if lowest { f64::INFINITY } else { 0.0 }, |a, b| if lowest { a.min(b) } else { a.max(b) })
    };
    println!("\nsummary over {} prompts ({secs:.1}s):", rows.len());
    println!("  tokenizer matches: {}/{}", rows.iter().filter(|r| r.tok_ok).count(), rows.len());
    println!("  top-1 matches:     {}/{}", rows.iter().filter(|r| r.top_ours == r.top_ref).count(), rows.len());
    println!("  largest |dlogit|:  {:.4}", worst(&|r| r.max_dlogit, false));
    for (i, l) in LAYERS.iter().enumerate() {
        println!(
            "  layer {l:>2}: lowest cosine {:.6}, largest rel. error {:.2e}",
            worst(&|r| r.layers[i].0, true),
            worst(&|r| r.layers[i].1, false)
        );
    }
    Ok(())
}
