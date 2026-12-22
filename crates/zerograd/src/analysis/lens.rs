//! `lens`: which words a vector makes more or less likely, if it is added to the
//! residual stream just before the model picks the next word.
//!
//! There the model divides by the stream's overall size, multiplies by the final
//! norm's gain (1 + w), and compares the result with every word's row in
//! `embed_tokens`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{ensure, Context as _};
use serde::Deserialize;

use crate::model::{Inventory, ModelBytes, TensorEntry};
use crate::vector::{dot, norm};

fn tensor<'a>(inv: &'a Inventory, name: &str) -> anyhow::Result<&'a TensorEntry> {
    inv.resolve(name).with_context(|| format!("no tensor `{name}`"))
}

/// Every word's row of `embed_tokens` times `x` times the final norm's gain.
fn through_output(m: &ModelBytes, inv: &Inventory, x: &[f64]) -> anyhow::Result<Vec<f32>> {
    let (embedding, gain) = (tensor(inv, "embed_tokens")?, tensor(inv, "norm")?);
    let width = embedding.shape[1];
    ensure!(x.len() == width, "the vector has {} numbers, but the residual stream has {width}", x.len());
    let mut scaled = Vec::new();
    m.for_rows(gain, |_, w| scaled = x.iter().zip(w).map(|(x, &w)| x * (1.0 + w as f64)).collect());
    let mut out = Vec::with_capacity(embedding.shape[0]);
    m.for_rows(embedding, |_, row| out.push(row.iter().zip(&scaled).map(|(&e, s)| e as f64 * s).sum::<f64>() as f32));
    Ok(out)
}

/// One score per row of `embed_tokens`, for `v` scaled to length 1. Only the
/// differences between scores mean something: the real size of the effect
/// depends on the text.
pub fn scores(m: &ModelBytes, inv: &Inventory, v: &[f32]) -> anyhow::Result<Vec<f32>> {
    let size = norm(v);
    ensure!(size > 0.0, "a vector of zeros has no direction");
    through_output(m, inv, &v.iter().map(|&x| x as f64 / size).collect::<Vec<_>>())
}

/// The model's own final step, for a whole residual row `h`. A test compares it
/// with llama.cpp, which proves that the formula in `scores` is right.
pub fn final_logits(m: &ModelBytes, inv: &Inventory, h: &[f32], eps: f64) -> anyhow::Result<Vec<f32>> {
    let size = (dot(h, h) / h.len() as f64 + eps).sqrt();
    through_output(m, inv, &h.iter().map(|&x| x as f64 / size).collect::<Vec<_>>())
}

/// The text of every token.
pub struct Vocab {
    texts: HashMap<u32, String>,
}

#[derive(Deserialize)]
struct Tokenizer {
    #[serde(default)]
    added_tokens: Vec<AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    id: u32,
    content: String,
}

/// vocab.json writes every byte as one printable character. Most printable
/// bytes stand for themselves; the others are numbered from U+0100 on. This is
/// GPT-2's table, which Qwen uses too.
fn byte_table() -> HashMap<char, u8> {
    let mut next = 0x100;
    (0..=255u8)
        .map(|b| match b {
            b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => (b as char, b),
            _ => {
                next += 1;
                (char::from_u32(next - 1).unwrap(), b)
            }
        })
        .collect()
}

impl Vocab {
    /// Reads `vocab.json` and the special tokens in `tokenizer.json`.
    pub fn load(base_dir: &Path) -> anyhow::Result<Vocab> {
        let read = |name: &str| std::fs::read_to_string(base_dir.join(name)).with_context(|| format!("reading {name}"));
        let words: HashMap<String, u32> = serde_json::from_str(&read("vocab.json")?).context("vocab.json")?;
        let special: Tokenizer = serde_json::from_str(&read("tokenizer.json")?).context("tokenizer.json")?;
        let table = byte_table();
        let mut texts = HashMap::with_capacity(words.len());
        for (word, id) in words {
            let bytes: Option<Vec<u8>> = word.chars().map(|c| table.get(&c).copied()).collect();
            let bytes = bytes.with_context(|| format!("vocab.json: {word:?} is not in the byte-level encoding"))?;
            // A token can hold part of a character; those bytes are shown as \xC3.
            let mut text = String::new();
            for chunk in bytes.utf8_chunks() {
                text += chunk.valid();
                chunk.invalid().iter().for_each(|b| text += &format!("\\x{b:02X}"));
            }
            texts.insert(id, text);
        }
        texts.extend(special.added_tokens.into_iter().map(|t| (t.id, t.content)));
        Ok(Vocab { texts })
    }

    /// None for a row of `embed_tokens` that no token uses.
    pub fn text(&self, id: u32) -> Option<String> {
        self.texts.get(&id).cloned()
    }
}

/// A token's text in quotes, with line breaks and other invisible characters written out.
pub fn quoted(text: &str) -> String {
    let shown = text.chars().map(|c| match c {
        '\\' | '\'' => c.to_string(),
        _ => c.escape_debug().to_string(),
    });
    format!("\"{}\"", shown.collect::<String>())
}

/// Every token with a text as (id, score), the highest first. Scores are in
/// standard deviations from the average token.
pub fn ranked(scores: &[f32], vocab: &Vocab) -> Vec<(u32, f64)> {
    let known = scores.iter().enumerate().map(|(i, &s)| (i as u32, s as f64)).filter(|(i, _)| vocab.texts.contains_key(i));
    let mut all: Vec<(u32, f64)> = known.collect();
    let n = all.len() as f64;
    let mean = all.iter().map(|t| t.1).sum::<f64>() / n;
    let spread = (all.iter().map(|t| (t.1 - mean).powi(2)).sum::<f64>() / n).sqrt();
    all.iter_mut().for_each(|t| t.1 = (t.1 - mean) / spread);
    all.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
    all
}
