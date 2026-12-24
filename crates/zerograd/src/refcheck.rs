//! The reference check: does our llama.cpp setup compute the same numbers as
//! the official Qwen code? The official numbers come from
//! tools/reference/dump_reference.py.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, ensure, Context as _};
use safetensors::{Dtype, SafeTensors};

use crate::context::Context;
use crate::fingerprint::Fingerprint;

// Frozen on 2026-12-21 from the first measurements, for F32 on laptop CPU and
// Kaggle T4. The worst values measured were 0.0072, 0.999998 and 5.8e-4; the
// wrong model (1,025 weights changed) gives 0.21, 0.9972 and 2.3e-2.
/// Largest allowed difference of any logit at the last position.
pub const MAX_DLOGIT: f64 = 0.02;
/// Lowest allowed cosine similarity at any position of a compared layer.
pub const MIN_COS: f64 = 0.99999;
/// Largest allowed relative error of a compared layer: ‖ours − official‖ / ‖official‖.
pub const MAX_REL: f64 = 2e-3;

/// How one prompt compares.
#[derive(Debug, Clone)]
pub struct PromptCheck {
    pub tokens_match: bool,
    pub top1_match: bool,
    pub max_dlogit: f64,
    /// (layer, lowest cosine, relative error)
    pub layers: Vec<(u32, f64, f64)>,
}

/// Compares every prompt with the tolerances. The error lists each failure.
pub fn verdict(checks: &[PromptCheck]) -> Result<(), Vec<String>> {
    let mut failures = Vec::new();
    if checks.is_empty() {
        failures.push("nothing was compared".to_string());
    }
    for (p, c) in checks.iter().enumerate() {
        let mut fail = |what: String| failures.push(format!("prompt {p}: {what}"));
        if !c.tokens_match {
            fail("the text splits into different tokens".into());
        }
        if !c.top1_match {
            fail("a different token is most likely".into());
        }
        // Written as "not within" so that NaN fails too.
        if !(c.max_dlogit <= MAX_DLOGIT) {
            fail(format!("logit difference {:.4}, allowed {MAX_DLOGIT}", c.max_dlogit));
        }
        if c.layers.is_empty() {
            fail("no layer was compared".into());
        }
        for &(layer, cos, rel) in &c.layers {
            if !(cos >= MIN_COS) {
                fail(format!("layer {layer}: cosine {cos:.6}, needs {MIN_COS}"));
            }
            if !(rel <= MAX_REL) {
                fail(format!("layer {layer}: relative error {rel:.1e}, allowed {MAX_REL:.0e}"));
            }
        }
    }
    if failures.is_empty() { Ok(()) } else { Err(failures) }
}

/// The lowest cosine over rows, and ‖ours − official‖ / ‖official‖ over all of them.
pub fn compare_rows(ours: &[f32], official: &[f32], width: usize) -> (f64, f64) {
    let (mut min_cos, mut diff2, mut official2) = (f64::INFINITY, 0.0, 0.0);
    for (a, b) in ours.chunks_exact(width).zip(official.chunks_exact(width)) {
        let (mut dot, mut aa, mut bb) = (0.0, 0.0, 0.0);
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (x as f64, y as f64);
            dot += x * y;
            aa += x * x;
            bb += y * y;
            diff2 += (x - y) * (x - y);
        }
        official2 += bb;
        let cos = dot / (aa * bb).sqrt();
        // f64::min would drop a NaN; keep it, so the check fails.
        min_cos = if cos.is_nan() || cos < min_cos { cos } else { min_cos };
    }
    (min_cos, (diff2 / official2).sqrt())
}

/// One prompt's official numbers.
pub struct OfficialPrompt {
    pub text: String,
    pub ids: Vec<i32>,
    pub logits: Vec<f32>,
    /// Layer -> residual stream after it, one row of 1,024 per token.
    pub layers: BTreeMap<u32, Vec<f32>>,
}

/// Reads a reference folder, after checking that it was made from this very model.
pub fn load_reference(ctx: &Context, id: &str, folder: &Path) -> anyhow::Result<Vec<OfficialPrompt>> {
    let text = std::fs::read_to_string(folder.join("ref.json"))
        .with_context(|| format!("no reference in {}", folder.display()))?;
    let meta: serde_json::Value = serde_json::from_str(&text)?;
    check_model(ctx, id, &meta).with_context(|| format!("{} doesn't belong to {id}", folder.display()))?;

    let bytes = std::fs::read(folder.join("ref.safetensors"))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let data = |name: &str, dtype: Dtype| -> anyhow::Result<&[u8]> {
        let t = tensors.tensor(name).with_context(|| format!("the reference has no {name}"))?;
        ensure!(t.dtype() == dtype, "{name} is {:?}, expected {dtype:?}", t.dtype());
        Ok(t.data())
    };
    let floats = |name: &str| -> anyhow::Result<Vec<f32>> {
        Ok(data(name, Dtype::F32)?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    };
    let layers: Vec<u32> = serde_json::from_value(meta["layers"].clone()).context("ref.json: layers")?;
    let mut out = Vec::new();
    for (p, prompt) in meta["prompts"].as_array().context("ref.json: prompts")?.iter().enumerate() {
        let ids = data(&format!("p{p}/ids"), Dtype::I64)?
            .chunks_exact(8)
            .map(|b| i32::try_from(i64::from_le_bytes(b.try_into().unwrap())))
            .collect::<Result<Vec<_>, _>>()?;
        out.push(OfficialPrompt {
            text: prompt["text"].as_str().context("ref.json: a prompt without text")?.to_string(),
            ids,
            logits: floats(&format!("p{p}/logits"))?,
            layers: layers.iter().map(|&l| Ok((l, floats(&format!("p{p}/h{l}"))?))).collect::<anyhow::Result<_>>()?,
        });
    }
    Ok(out)
}

/// The reference lists the fingerprints of the model files it was made from.
/// They must be the release's weights and the base's other files.
fn check_model(ctx: &Context, id: &str, meta: &serde_json::Value) -> anyhow::Result<()> {
    let theirs: BTreeMap<String, Fingerprint> =
        serde_json::from_value(meta["model_files"].clone()).context("ref.json: model_files")?;
    let mut ours = ctx.base.files.clone();
    if id != "base" {
        ours.extend(crate::release::load_release(ctx, id)?.0.model_files);
    }
    for (name, fp) in &theirs {
        if ours.get(name) != Some(fp) {
            bail!("its model files differ: {name}");
        }
    }
    if let Some(name) = ours.keys().find(|n| n.ends_with(".safetensors") && !theirs.contains_key(*n)) {
        bail!("its model files don't include {name}");
    }
    Ok(())
}

/// Runs the model on every reference prompt and compares.
#[cfg(feature = "engine")]
pub fn check(ctx: &Context, id: &str, folder: &Path) -> anyhow::Result<Vec<PromptCheck>> {
    use crate::engine::{Engine, Point};

    let prompts = load_reference(ctx, id, folder)?;
    let engine = Engine::load(&crate::gguf::ensure(ctx, id, crate::gguf::Format::F32)?)?;
    let top = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i);
    let mut checks = Vec::new();
    for (p, official) in prompts.iter().enumerate() {
        let capture: Vec<_> = official.layers.keys().map(|&l| (Point::Residual, l)).collect();
        let mut ours: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        // The official tokens go in, so a tokenizer difference can't hide others.
        let logits = engine.read(&official.ids, &capture, &mut |_, layer, _, rows| {
            ours.entry(layer).or_default().extend_from_slice(rows);
            Ok(())
        })?;
        ensure!(logits.len() == official.logits.len(), "prompt {p}: the vocabularies differ in size");
        let mut layers = Vec::new();
        for (&layer, rows) in &official.layers {
            ensure!(ours[&layer].len() == rows.len(), "prompt {p}, layer {layer}: the sizes differ");
            let (cos, rel) = compare_rows(&ours[&layer], rows, Point::Residual.width());
            layers.push((layer, cos, rel));
        }
        let differences = logits.iter().zip(&official.logits).map(|(a, b)| (a - b).abs() as f64);
        checks.push(PromptCheck {
            tokens_match: engine.tokenize(&official.text)? == official.ids,
            top1_match: top(&logits) == top(&official.logits),
            max_dlogit: differences.fold(0.0, |a, b| if b.is_nan() || b > a { b } else { a }),
            layers,
        });
        crate::log::progress(format_args!("compared {} of {} prompts", p + 1, prompts.len()));
    }
    Ok(checks)
}
