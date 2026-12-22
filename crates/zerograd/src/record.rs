//! Recording the model's internal values: per label, the sum and the sum of
//! squares of every recorded value (from which the mean and spread follow), and
//! a small sample of whole residual rows.
//!
//! Texts come from a file with one JSON object per line:
//! `{"id": "a", "text": "..." or "ids": [..], "label": "finished",
//!   "spans": [{"start": 3, "end": 9, "label": "loop"}]}`.
//! A position gets its span's label if a span covers it, otherwise the text's.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context as _};
use safetensors::tensor::TensorView;
use safetensors::Dtype;
use serde::Deserialize;

use crate::context::Context;
use crate::engine::Point;
use crate::fingerprint::Fingerprint;

/// Running totals for one label, point and layer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sums {
    pub count: u64,
    pub sum: Vec<f64>,
    pub sum_sq: Vec<f64>,
}

impl Sums {
    pub fn add(&mut self, row: &[f32]) {
        if self.sum.is_empty() {
            self.sum = vec![0.0; row.len()];
            self.sum_sq = vec![0.0; row.len()];
        }
        assert_eq!(row.len(), self.sum.len(), "rows of different widths");
        for ((s, q), &x) in self.sum.iter_mut().zip(&mut self.sum_sq).zip(row) {
            let x = x as f64;
            *s += x;
            *q += x * x;
        }
        self.count += 1;
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Line {
    id: String,
    text: Option<String>,
    ids: Option<Vec<i64>>,
    label: String,
    #[serde(default)]
    spans: Vec<Span>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Span {
    pub start: usize,
    /// Not included.
    pub end: usize,
    pub label: String,
}

#[derive(Debug, Clone)]
pub enum Content {
    Text(String),
    Ids(Vec<i32>),
}

/// One line of a texts file.
#[derive(Debug, Clone)]
pub struct TextInput {
    /// Counted from 1, for error messages.
    pub line: usize,
    pub id: String,
    pub content: Content,
    pub label: String,
    pub spans: Vec<Span>,
}

impl TextInput {
    /// One label per position, for a text of `n` tokens.
    pub fn labels(&self, n: usize) -> anyhow::Result<Vec<String>> {
        let line = self.line;
        ensure!(n > 0, "line {line}: the text is empty");
        let mut labels = vec![self.label.clone(); n];
        let mut spans: Vec<&Span> = self.spans.iter().collect();
        spans.sort_by_key(|s| s.start);
        let mut covered = 0;
        for s in spans {
            ensure!(s.start < s.end, "line {line}: span {}..{} is empty", s.start, s.end);
            ensure!(s.end <= n, "line {line}: span {}..{} goes past the end ({n} tokens)", s.start, s.end);
            ensure!(s.start >= covered, "line {line}: span {}..{} overlaps another span", s.start, s.end);
            labels[s.start..s.end].fill(s.label.clone());
            covered = s.end;
        }
        Ok(labels)
    }
}

/// Reads a texts file and checks everything that can be checked without the
/// model. Spans of `text` lines are checked again after tokenizing.
pub fn parse_texts(content: &str) -> anyhow::Result<Vec<TextInput>> {
    let mut texts = Vec::new();
    let mut ids = BTreeSet::new();
    for (i, raw) in content.lines().enumerate() {
        let line = i + 1;
        if raw.trim().is_empty() {
            continue;
        }
        let l: Line = serde_json::from_str(raw).with_context(|| format!("line {line}"))?;
        for label in std::iter::once(&l.label).chain(l.spans.iter().map(|s| &s.label)) {
            ensure!(
                crate::measured::valid_part(label),
                "line {line}: label {label:?} may only use letters, digits, _, - and ."
            );
        }
        ensure!(ids.insert(l.id.clone()), "line {line}: id {:?} is used twice", l.id);
        let content = match (l.text, l.ids) {
            (Some(text), None) => Content::Text(text),
            (None, Some(ids)) => Content::Ids(
                ids.into_iter()
                    .map(|t| i32::try_from(t).with_context(|| format!("line {line}: bad token id {t}")))
                    .collect::<anyhow::Result<_>>()?,
            ),
            _ => bail!("line {line}: give exactly one of \"text\" and \"ids\""),
        };
        let input = TextInput { line, id: l.id, content, label: l.label, spans: l.spans };
        match &input.content {
            Content::Ids(ids) => drop(input.labels(ids.len())?),
            Content::Text(text) => ensure!(!text.is_empty(), "line {line}: the text is empty"),
        }
        texts.push(input);
    }
    ensure!(!texts.is_empty(), "the file has no texts");
    Ok(texts)
}

/// Layers as `0-23`, `3,15,19` or a mix such as `0-5,15`.
pub fn parse_layers(s: &str) -> anyhow::Result<Vec<u32>> {
    let mut layers = BTreeSet::new();
    for part in s.split(',') {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        let (a, b): (u32, u32) = (a.trim().parse()?, b.trim().parse()?);
        ensure!(a <= b && b < crate::engine::LAYERS, "bad layers {part:?}: use 0 to {}", crate::engine::LAYERS - 1);
        layers.extend(a..=b);
    }
    Ok(layers.into_iter().collect())
}

/// Collects sums and the sample while the model reads texts.
pub struct Recorder {
    points: BTreeSet<(Point, u32)>,
    k: usize,
    rng: u64,
    sums: BTreeMap<(String, Point, u32), Sums>,
    counts: BTreeMap<String, u64>,
    /// Residual rows of sampled positions, `slot * 1024` onwards.
    samples: BTreeMap<(String, u32), Vec<f32>>,
    /// (text number, position) per slot.
    sample_pos: BTreeMap<String, Vec<(i64, i64)>>,
    text: i64,
    labels: Vec<String>,
    slots: Vec<Option<usize>>,
}

impl Recorder {
    /// Records `points`, and keeps up to `sample_per_label` residual rows per label.
    pub fn new(points: Vec<(Point, u32)>, sample_per_label: usize, seed: u64) -> Recorder {
        Recorder {
            points: points.into_iter().collect(),
            k: sample_per_label,
            rng: seed,
            sums: BTreeMap::new(),
            counts: BTreeMap::new(),
            samples: BTreeMap::new(),
            sample_pos: BTreeMap::new(),
            text: -1,
            labels: Vec::new(),
            slots: Vec::new(),
        }
    }

    /// splitmix64: small, and the same on every machine.
    fn below(&mut self, n: u64) -> u64 {
        self.rng = self.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z as u128 * n as u128) >> 64) as u64
    }

    /// Starts the next text, with one label per position. Which positions are
    /// sampled is decided here, so every layer samples the same ones.
    pub fn begin(&mut self, labels: Vec<String>) {
        self.text += 1;
        self.slots = Vec::with_capacity(labels.len());
        for (pos, label) in labels.iter().enumerate() {
            let seen = self.counts.entry(label.clone()).or_default();
            *seen += 1;
            let seen = *seen;
            let len = self.sample_pos.get(label).map_or(0, Vec::len);
            // Reservoir sampling: each position so far is kept with the same chance.
            let slot = if len < self.k {
                Some(len)
            } else if self.k > 0 {
                Some(self.below(seen) as usize).filter(|&j| j < self.k)
            } else {
                None
            };
            if let Some(s) = slot {
                let place = self.sample_pos.entry(label.clone()).or_default();
                if s == place.len() {
                    place.push((self.text, pos as i64));
                } else {
                    place[s] = (self.text, pos as i64);
                }
            }
            self.slots.push(slot);
        }
        self.labels = labels;
    }

    /// Adds rows of the current text, starting at position `first`.
    pub fn rows(&mut self, point: Point, layer: u32, first: usize, rows: &[f32]) -> anyhow::Result<()> {
        ensure!(self.points.contains(&(point, layer)), "{point:?} at layer {layer} is not being recorded");
        let w = point.width();
        ensure!(rows.len() % w == 0, "{point:?}: {} numbers is not a whole number of rows", rows.len());
        let n = rows.len() / w;
        ensure!(first + n <= self.labels.len(), "rows {first}..{} are past the end of the text", first + n);
        for (i, row) in rows.chunks_exact(w).enumerate() {
            let pos = first + i;
            let label = &self.labels[pos];
            self.sums.entry((label.clone(), point, layer)).or_default().add(row);
            if let (Point::Residual, Some(s)) = (point, self.slots[pos]) {
                let buf = self.samples.entry((label.clone(), layer)).or_default();
                if buf.len() < (s + 1) * w {
                    buf.resize((s + 1) * w, 0.0);
                }
                buf[s * w..(s + 1) * w].copy_from_slice(row);
            }
        }
        Ok(())
    }

    pub fn sums(&self, label: &str, point: Point, layer: u32) -> Option<&Sums> {
        self.sums.get(&(label.to_string(), point, layer))
    }

    /// Positions per label.
    pub fn counts(&self) -> &BTreeMap<String, u64> {
        &self.counts
    }

    /// The sampled residual rows of a label at a layer, 1,024 numbers each.
    pub fn sample(&self, label: &str, layer: u32) -> Option<&[f32]> {
        self.samples.get(&(label.to_string(), layer)).map(Vec::as_slice)
    }

    /// (text number, position) of each sampled row.
    pub fn sample_positions(&self, label: &str) -> &[(i64, i64)] {
        self.sample_pos.get(label).map_or(&[], Vec::as_slice)
    }

    /// Writes everything as safetensors:
    /// - `<label>/<point>/<layer>/sum` and `.../sum_sq`: F64, `[width]`
    /// - `<label>/count`: U64, `[1]`
    /// - `<label>/sample/<layer>`: F32, `[k, 1024]`, residual rows
    /// - `<label>/sample_pos`: I64, `[k, 2]`, text number and position (both from 0)
    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        let bytes = |v: &mut dyn Iterator<Item = [u8; 8]>| v.flatten().collect::<Vec<u8>>();
        let mut data: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
        for ((label, point, layer), s) in &self.sums {
            let base = format!("{label}/{}/{layer}", point.name());
            data.push((format!("{base}/sum"), Dtype::F64, vec![s.sum.len()], bytes(&mut s.sum.iter().map(|x| x.to_le_bytes()))));
            data.push((format!("{base}/sum_sq"), Dtype::F64, vec![s.sum.len()], bytes(&mut s.sum_sq.iter().map(|x| x.to_le_bytes()))));
        }
        for (label, count) in &self.counts {
            data.push((format!("{label}/count"), Dtype::U64, vec![1], count.to_le_bytes().to_vec()));
        }
        for ((label, layer), rows) in &self.samples {
            let raw = rows.iter().flat_map(|x| x.to_le_bytes()).collect();
            data.push((format!("{label}/sample/{layer}"), Dtype::F32, vec![rows.len() / 1024, 1024], raw));
        }
        for (label, pos) in &self.sample_pos {
            if self.samples.keys().any(|(l, _)| l == label) {
                let raw = bytes(&mut pos.iter().flat_map(|&(t, p)| [t.to_le_bytes(), p.to_le_bytes()]));
                data.push((format!("{label}/sample_pos"), Dtype::I64, vec![pos.len(), 2], raw));
            }
        }
        let views = data
            .iter()
            .map(|(name, dtype, shape, raw)| Ok((name.clone(), TensorView::new(*dtype, shape.clone(), raw)?)))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let partial = path.with_extension("partial");
        safetensors::serialize_to_file(views, None, &partial)?;
        std::fs::rename(&partial, path)?;
        Ok(())
    }
}

pub struct Options {
    pub texts_file: PathBuf,
    pub points: Vec<(Point, u32)>,
    pub sample: usize,
    pub seed: u64,
    /// Fill this run, made by `job make`, instead of making a new one.
    pub run: Option<String>,
}

/// A checked request, before anything has run.
pub struct Plan {
    pub texts: Vec<TextInput>,
    /// The texts file's text.
    pub content: String,
    pub release: Fingerprint,
    /// What the run record says.
    pub settings: serde_json::Value,
}

/// Checks everything that can be checked without the model.
pub fn plan(ctx: &Context, id: &str, o: &Options) -> anyhow::Result<Plan> {
    ensure!(!o.points.is_empty(), "nothing to record");
    let file = o.texts_file.display().to_string();
    let content = std::fs::read_to_string(&o.texts_file).with_context(|| format!("reading {file}"))?;
    let texts = parse_texts(&content).context(file)?;
    let layers: BTreeSet<u32> = o.points.iter().map(|p| p.1).collect();
    let names: BTreeSet<&str> = o.points.iter().map(|p| p.0.name()).collect();
    let settings = serde_json::json!({
        "layers": layers, "points": names, "sample": o.sample, "seed": o.seed, "texts": texts.len(),
    });
    Ok(Plan { texts, content, release: crate::release::full_id(ctx, id)?, settings })
}

#[cfg(feature = "engine")]
pub use with_engine::*;

#[cfg(feature = "engine")]
mod with_engine {
    use std::collections::BTreeMap;

    use anyhow::{ensure, Context as _};

    use super::{plan, Content, Options, Recorder, TextInput};
    use crate::context::Context;
    use crate::engine::{Engine, Point};
    use crate::fingerprint::Fingerprint;
    use crate::gguf::Format;
    use crate::run::RunRecord;

    /// A text ready to read: its tokens and one label per token.
    pub struct Tokenized {
        pub ids: Vec<i32>,
        pub labels: Vec<String>,
    }

    /// Tokenizes every text and checks all of them, before anything is recorded.
    pub fn prepare(engine: &Engine, texts: &[TextInput]) -> anyhow::Result<Vec<Tokenized>> {
        texts
            .iter()
            .map(|t| {
                let ids = match &t.content {
                    Content::Text(text) => engine.tokenize(text)?,
                    Content::Ids(ids) => ids.clone(),
                };
                let vocab = engine.vocab_size();
                if let Some(bad) = ids.iter().find(|&&i| i < 0 || i >= vocab) {
                    anyhow::bail!("line {}: token id {bad} is outside the vocabulary of {vocab}", t.line);
                }
                Ok(Tokenized { labels: t.labels(ids.len())?, ids })
            })
            .collect()
    }

    /// Reads every text through the model, recording into `rec`.
    pub fn read_all(engine: &Engine, texts: &[Tokenized], rec: &mut Recorder) -> anyhow::Result<()> {
        let points: Vec<(Point, u32)> = rec.points.iter().copied().collect();
        for (n, t) in texts.iter().enumerate() {
            rec.begin(t.labels.clone());
            engine.read(&t.ids, &points, &mut |p, l, first, rows| rec.rows(p, l, first, rows))?;
            if (n + 1) % 10 == 0 || n + 1 == texts.len() {
                eprintln!("read {} of {} texts", n + 1, texts.len());
            }
        }
        Ok(())
    }

    pub struct Recording {
        pub run: RunRecord,
        pub texts: usize,
        pub tokens: usize,
        pub counts: BTreeMap<String, u64>,
    }

    /// The whole `record` command. `reserve` is called with the number of texts
    /// once they have all been checked, before the model reads anything.
    pub fn record(
        ctx: &Context,
        id: &str,
        o: &Options,
        reserve: &mut dyn FnMut(usize) -> anyhow::Result<()>,
    ) -> anyhow::Result<Recording> {
        let plan = plan(ctx, id, o)?;
        let files = BTreeMap::from([("texts".to_string(), Fingerprint::of_bytes(plan.content.as_bytes()))]);
        let made = match &o.run {
            None => None,
            Some(run) => {
                let made = crate::run::find_same(ctx, run, "record", &plan.release, Format::F32, &plan.settings, &files)?;
                ensure!(made.0.finished.is_none(), "{run} is already finished");
                Some(made)
            }
        };
        let engine = Engine::load(&crate::gguf::ensure(ctx, id, Format::F32)?)?;
        let texts = prepare(&engine, &plan.texts).with_context(|| o.texts_file.display().to_string())?;
        reserve(texts.len())?;
        let (run, dir) = match made {
            Some(made) => made,
            None => crate::run::create(ctx, "record", &plan.release, Format::F32, plan.settings, files)?,
        };

        let mut rec = Recorder::new(o.points.clone(), o.sample, o.seed);
        read_all(&engine, &texts, &mut rec)?;
        rec.save(&dir.join("record.safetensors"))?;
        Ok(Recording {
            run: crate::run::finish(&dir, run)?,
            texts: texts.len(),
            tokens: texts.iter().map(|t| t.ids.len()).sum(),
            counts: rec.counts().clone(),
        })
    }
}
