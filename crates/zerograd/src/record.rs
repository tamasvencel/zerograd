//! Recording the model's internal values: per label, the sum and the sum of
//! squares of every recorded value (from which the mean and spread follow), the
//! sum over half of the texts (to check that a result isn't a coincidence), and
//! a small sample of whole residual rows. `Recording` reads it all back.
//!
//! Texts come from a file with one JSON object per line:
//! `{"id": "a", "text": "..." or "ids": [..], "label": "finished",
//!   "spans": [{"start": 3, "end": 9, "label": "loop"}]}`.
//! A position gets its span's label if a span covers it, otherwise the text's.
//! An optional `"prompt"` is read before the rest and labelled `prompt`; spans
//! count from after it.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context as _};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

use crate::context::Context;
use crate::engine::Point;
use crate::fingerprint::Fingerprint;
use crate::run::RunRecord;
use crate::stats::SplitMix;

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
    group: Option<String>,
    prompt: Option<String>,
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
    /// Texts of one group (answers to the same question) stay in the same half.
    pub group: Option<String>,
    /// Text that comes before the content.
    pub prompt: Option<String>,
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
        ensure!(l.prompt.as_deref() != Some(""), "line {line}: the prompt is empty");
        let input = TextInput { line, id: l.id, group: l.group, prompt: l.prompt, content, label: l.label, spans: l.spans };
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
        let last = crate::engine::LAYERS - 1;
        match (a.trim().parse::<u32>(), b.trim().parse::<u32>()) {
            (Ok(a), Ok(b)) if a <= b && b <= last => layers.extend(a..=b),
            _ => bail!("bad layers {part:?}: use numbers from 0 to {last}, such as 0-{last} or 3,15"),
        }
    }
    Ok(layers.into_iter().collect())
}

/// Collects sums and the sample while the model reads texts.
pub struct Recorder {
    points: BTreeSet<(Point, u32)>,
    k: usize,
    rng: SplitMix,
    sums: BTreeMap<(String, Point, u32), Sums>,
    counts: BTreeMap<String, u64>,
    /// Texts in which each label occurs.
    texts: BTreeMap<String, u64>,
    /// Each label's longest text, in positions, and the sum of its positions'
    /// places in their texts (counted from 0).
    longest: BTreeMap<String, u64>,
    places: BTreeMap<String, u64>,
    /// Sums over the first half of the texts. A whole text goes to one half (see
    /// `split_halves`). Otherwise it could be in one half as A and in the other as B.
    half_sums: BTreeMap<(String, Point, u32), Vec<f64>>,
    half_counts: BTreeMap<String, u64>,
    /// Per label: texts in the first half minus texts in the second.
    balance: BTreeMap<String, i64>,
    /// Whether the current text is in the first half.
    first_half: bool,
    /// Residual rows of sampled positions, `slot * 1024` onwards.
    samples: BTreeMap<(String, u32), Vec<f32>>,
    /// (text number, position) per slot.
    sample_pos: BTreeMap<String, Vec<(i64, i64)>>,
    text: i64,
    labels: Vec<String>,
    slots: Vec<Option<usize>>,
}

/// Which texts go into the first half. All texts of a group stay together, and
/// every label gets about as many texts in one half as in the other. The groups
/// that matter most to a label are placed first, the others then even it out.
pub fn split_halves(texts: &[(BTreeSet<&str>, Option<&str>)]) -> Vec<bool> {
    let mut totals = BTreeMap::<&str, f64>::new();
    let mut groups: Vec<(Vec<usize>, BTreeMap<&str, f64>)> = Vec::new();
    let mut known = BTreeMap::new();
    for (i, (labels, group)) in texts.iter().enumerate() {
        let g = match group {
            Some(name) => *known.entry(*name).or_insert(groups.len()),
            None => groups.len(),
        };
        if g == groups.len() {
            groups.push(Default::default());
        }
        groups[g].0.push(i);
        for label in labels {
            *totals.entry(label).or_default() += 1.0;
            *groups[g].1.entry(label).or_default() += 1.0;
        }
    }
    let largest = |counts: &BTreeMap<&str, f64>| counts.iter().map(|(l, n)| n / totals[l]).fold(0.0, f64::max);
    groups.sort_by(|a, b| largest(&b.1).total_cmp(&largest(&a.1))); // keeps the order of equals
    let mut halves = vec![true; texts.len()];
    let mut ahead = BTreeMap::<&str, f64>::new(); // texts in the first half minus texts in the second
    for (members, counts) in groups {
        let uneven = |sign: f64| -> f64 {
            counts.iter().map(|(l, n)| ((ahead.get(l).unwrap_or(&0.0) + sign * n) / totals[l]).powi(2)).sum()
        };
        let first = uneven(1.0) <= uneven(-1.0);
        for (label, n) in counts {
            *ahead.entry(label).or_default() += if first { n } else { -n };
        }
        members.into_iter().for_each(|i| halves[i] = first);
    }
    halves
}

impl Recorder {
    /// Records `points`, and keeps up to `sample_per_label` residual rows per label.
    pub fn new(points: Vec<(Point, u32)>, sample_per_label: usize, seed: u64) -> Recorder {
        Recorder {
            points: points.into_iter().collect(),
            k: sample_per_label,
            rng: SplitMix::new(seed),
            sums: BTreeMap::new(),
            counts: BTreeMap::new(),
            texts: BTreeMap::new(),
            half_sums: BTreeMap::new(),
            half_counts: BTreeMap::new(),
            longest: BTreeMap::new(),
            places: BTreeMap::new(),
            balance: BTreeMap::new(),
            first_half: false,
            samples: BTreeMap::new(),
            sample_pos: BTreeMap::new(),
            text: -1,
            labels: Vec::new(),
            slots: Vec::new(),
        }
    }

    /// Starts the next text, with one label per position. Which positions are
    /// sampled is decided here, so every layer samples the same ones.
    /// Without `first_half`, the text goes where its labels have fewer texts so far.
    pub fn begin(&mut self, labels: Vec<String>, first_half: Option<bool>) {
        self.text += 1;
        let mut here = BTreeMap::<&String, u64>::new();
        for (place, label) in labels.iter().enumerate() {
            *here.entry(label).or_default() += 1;
            *self.places.entry(label.clone()).or_default() += place as u64;
        }
        let ahead: i64 = here.keys().map(|l| self.balance.get(*l).copied().unwrap_or(0)).sum();
        self.first_half = first_half.unwrap_or(ahead <= 0);
        for (label, n) in here {
            *self.texts.entry(label.clone()).or_default() += 1;
            *self.balance.entry(label.clone()).or_default() += if self.first_half { 1 } else { -1 };
            let longest = self.longest.entry(label.clone()).or_default();
            *longest = n.max(*longest);
        }
        self.slots = Vec::with_capacity(labels.len());
        for (pos, label) in labels.iter().enumerate() {
            let seen = self.counts.entry(label.clone()).or_default();
            *seen += 1;
            let seen = *seen;
            if self.first_half {
                *self.half_counts.entry(label.clone()).or_default() += 1;
            }
            let len = self.sample_pos.get(label).map_or(0, Vec::len);
            // Reservoir sampling: each position so far is kept with the same chance.
            let slot = if len < self.k {
                Some(len)
            } else if self.k > 0 {
                Some(self.rng.below(seen) as usize).filter(|&j| j < self.k)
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
            if self.first_half {
                let half = self.half_sums.entry((label.clone(), point, layer)).or_insert_with(|| vec![0.0; w]);
                half.iter_mut().zip(row).for_each(|(s, &x)| *s += x as f64);
            }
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
    /// - `<label>/<point>/<layer>/half_sum`: F64, `[width]`, the first half's sum
    /// - `<label>/count`, `<label>/half_count`: U64, `[1]`, positions
    /// - `<label>/texts`: U64, `[1]`, texts in which the label occurs
    /// - `<label>/longest`: U64, `[1]`, its positions in the text that has the most
    /// - `<label>/places`: U64, `[1]`, the sum of its positions' places in their texts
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
        for ((label, point, layer), sum) in &self.half_sums {
            let name = format!("{label}/{}/{layer}/half_sum", point.name());
            data.push((name, Dtype::F64, vec![sum.len()], bytes(&mut sum.iter().map(|x| x.to_le_bytes()))));
        }
        for (name, counts) in [
            ("count", &self.counts),
            ("half_count", &self.half_counts),
            ("texts", &self.texts),
            ("longest", &self.longest),
            ("places", &self.places),
        ] {
            for (label, n) in counts {
                data.push((format!("{label}/{name}"), Dtype::U64, vec![1], n.to_le_bytes().to_vec()));
            }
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

/// What a finished recording says about one label at one place.
#[derive(Debug, Clone, PartialEq)]
pub struct Stats {
    /// Positions.
    pub count: u64,
    pub mean: Vec<f64>,
    pub var: Vec<f64>,
    /// The means of the two halves of the texts. None if all of the label's texts
    /// are in one half (one text, or answers to one question), or if the recording is from before halves were stored.
    pub halves: Option<[Vec<f64>; 2]>,
}

/// A finished recording, read back from its run folder.
pub struct Recording {
    run: RunRecord,
    bytes: Vec<u8>,
}

impl Recording {
    /// Opens run `run`, and refuses it if it isn't a finished recording or if
    /// its file was changed.
    pub fn open(ctx: &Context, run: &str) -> anyhow::Result<Recording> {
        const FILE: &str = "record.safetensors";
        crate::author::check_own(&ctx.root, run)?;
        let (record, dir) = crate::run::load(ctx, run)?;
        ensure!(record.kind == "record", "{run} is a {} run, not a recording", record.kind);
        ensure!(record.finished.is_some(), "{run} is not finished: if it is a Kaggle job, it has to be fetched first");
        let expected = record.outputs.get(FILE).with_context(|| format!("{run} has no {FILE}"))?;
        let bytes = std::fs::read(dir.join(FILE)).with_context(|| format!("{run}: reading {FILE}"))?;
        ensure!(Fingerprint::of_bytes(&bytes) == *expected, "{run}: {FILE} was changed");
        SafeTensors::deserialize(&bytes).with_context(|| format!("{run}: {FILE}"))?;
        Ok(Recording { run: record, bytes })
    }

    pub fn run(&self) -> &RunRecord {
        &self.run
    }

    fn file(&self) -> SafeTensors<'_> {
        SafeTensors::deserialize(&self.bytes).expect("checked in open")
    }

    /// The numbers of a tensor of 8-byte values, or None if it isn't there.
    fn read<T>(&self, name: &str, from: fn([u8; 8]) -> T) -> Option<Vec<T>> {
        let file = self.file();
        let data = file.tensor(name).ok()?.data();
        Some(data.chunks_exact(8).map(|b| from(b.try_into().unwrap())).collect())
    }

    fn number(&self, name: &str) -> Option<u64> {
        self.read(name, u64::from_le_bytes)?.first().copied()
    }

    pub fn labels(&self) -> Vec<String> {
        let file = self.file();
        let labels: BTreeSet<_> = file.names().into_iter().filter_map(|n| n.strip_suffix("/count")).collect();
        labels.into_iter().map(String::from).collect()
    }

    /// The layers recorded at `point`.
    pub fn layers(&self, point: Point) -> Vec<u32> {
        let file = self.file();
        let layers: BTreeSet<u32> = file
            .names()
            .into_iter()
            .filter_map(|n| match n.split('/').collect::<Vec<_>>()[..] {
                [_, p, layer, "sum"] if p == point.name() => layer.parse().ok(),
                _ => None,
            })
            .collect();
        layers.into_iter().collect()
    }

    /// Positions with this label.
    pub fn count(&self, label: &str) -> anyhow::Result<u64> {
        self.number(&format!("{label}/count"))
            .with_context(|| format!("{} has no label {label:?}, only {}", self.run.id, self.labels().join(", ")))
    }

    /// Texts in which the label occurs. None for recordings from before this was stored.
    pub fn texts(&self, label: &str) -> Option<u64> {
        self.number(&format!("{label}/texts"))
    }

    /// The share of the label's positions that its longest text has, and the
    /// average place in the text. None for recordings from before this was stored.
    pub fn spread(&self, label: &str) -> Option<(f64, f64)> {
        let n = self.count(label).ok()? as f64;
        let number = |name: &str| self.number(&format!("{label}/{name}")).map(|x| x as f64 / n);
        number("longest").zip(number("places"))
    }

    pub fn stats(&self, label: &str, point: Point, layer: u32) -> anyhow::Result<Stats> {
        let count = self.count(label)?;
        let base = format!("{label}/{}/{layer}", point.name());
        let get = |name: &str| self.read(&format!("{base}/{name}"), f64::from_le_bytes);
        let (Some(sum), Some(sum_sq)) = (get("sum"), get("sum_sq")) else {
            bail!("{} has no {} at layer {layer}, only at layers {:?}", self.run.id, point.name(), self.layers(point));
        };
        let n = count as f64;
        let mean: Vec<f64> = sum.iter().map(|s| s / n).collect();
        // Rounding can push a zero variance slightly below zero.
        let var = sum_sq.iter().zip(&mean).map(|(q, m)| (q / n - m * m).max(0.0)).collect();
        let halves = match (get("half_sum"), self.number(&format!("{label}/half_count"))) {
            (Some(half), Some(k)) if 0 < k && k < count => {
                let rest = sum.iter().zip(&half).map(|(s, h)| (s - h) / (count - k) as f64).collect();
                Some([half.iter().map(|h| h / k as f64).collect(), rest])
            }
            _ => None,
        };
        Ok(Stats { count, mean, var, halves })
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
    ensure!(!crate::data::is_sealed(&ctx.root, &Fingerprint::of_bytes(content.as_bytes()))?, "{file} is sealed test data");
    let texts = parse_texts(&content).context(file)?;
    let layers: BTreeSet<u32> = o.points.iter().map(|p| p.1).collect();
    let names: BTreeSet<&str> = o.points.iter().map(|p| p.0.name()).collect();
    let settings = serde_json::json!({
        "layers": layers, "points": names, "sample": o.sample, "seed": o.seed, "texts": texts.len(),
    });
    Ok(Plan { texts, content, release: crate::release::full_id(ctx, id)?, settings })
}

/// A text ready to read: its tokens and one label per token.
pub struct Tokenized {
    pub ids: Vec<i32>,
    pub labels: Vec<String>,
    pub group: Option<String>,
}

/// Tokenizes every text and checks all of them, before anything is recorded.
pub fn prepare(
    texts: &[TextInput],
    vocab: i32,
    tokenize: &dyn Fn(&str) -> anyhow::Result<Vec<i32>>,
) -> anyhow::Result<Vec<Tokenized>> {
    texts
        .iter()
        .map(|t| {
            let mut ids = t.prompt.as_deref().map_or(Ok(Vec::new()), tokenize)?;
            let mut labels = vec!["prompt".to_string(); ids.len()];
            let content = match &t.content {
                Content::Text(text) => tokenize(text)?,
                Content::Ids(ids) => ids.clone(),
            };
            labels.extend(t.labels(content.len())?);
            ids.extend(content);
            if let Some(bad) = ids.iter().find(|&&i| i < 0 || i >= vocab) {
                bail!("line {}: token id {bad} is outside the vocabulary of {vocab}", t.line);
            }
            Ok(Tokenized { ids, labels, group: t.group.clone() })
        })
        .collect()
}

#[cfg(feature = "engine")]
pub use with_engine::*;

#[cfg(feature = "engine")]
mod with_engine {
    use std::collections::BTreeMap;

    use anyhow::{ensure, Context as _};

    use super::{plan, prepare, split_halves, Options, Recorder, Tokenized};
    use crate::context::Context;
    use crate::engine::{Engine, Point};
    use crate::fingerprint::Fingerprint;
    use crate::gguf::Format;
    use crate::run::RunRecord;

    /// Reads every text through the model, recording into `rec`.
    pub fn read_all(engine: &Engine, texts: &[Tokenized], rec: &mut Recorder) -> anyhow::Result<()> {
        let points: Vec<(Point, u32)> = rec.points.iter().copied().collect();
        let known: Vec<_> = texts.iter().map(|t| (t.labels.iter().map(String::as_str).collect(), t.group.as_deref())).collect();
        let halves = split_halves(&known);
        for (n, t) in texts.iter().enumerate() {
            rec.begin(t.labels.clone(), Some(halves[n]));
            engine.read(&t.ids, &points, &mut |p, l, first, rows| rec.rows(p, l, first, rows))?;
            if (n + 1) % 10 == 0 || n + 1 == texts.len() {
                crate::log::progress(format_args!("read {} of {} texts", n + 1, texts.len()));
            }
        }
        Ok(())
    }

    /// What `record` reports when it is done.
    pub struct Recorded {
        pub run: RunRecord,
        pub texts: usize,
        pub tokens: usize,
        pub counts: BTreeMap<String, u64>,
    }

    /// The whole `record` command. `reserve` is called with the run and the number of texts
    /// once they have all been checked, before the model reads anything.
    pub fn record(
        ctx: &Context,
        id: &str,
        o: &Options,
        reserve: &mut dyn FnMut(&str, usize) -> anyhow::Result<()>,
    ) -> anyhow::Result<Recorded> {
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
        let texts = prepare(&plan.texts, engine.vocab_size(), &|text| engine.tokenize(text)).with_context(|| o.texts_file.display().to_string())?;
        let (run, dir) = match made {
            Some(made) => {
                reserve(&made.0.id, texts.len())?;
                made
            }
            None => {
                let made = crate::run::create(ctx, "record", &plan.release, Format::F32, plan.settings, files)?;
                crate::run::pay(made, &mut |id| reserve(id, texts.len()))?
            }
        };

        let mut rec = Recorder::new(o.points.clone(), o.sample, o.seed);
        read_all(&engine, &texts, &mut rec)?;
        rec.save(&dir.join("record.safetensors"))?;
        Ok(Recorded {
            run: crate::run::finish(&dir, run)?,
            texts: texts.len(),
            tokens: texts.iter().map(|t| t.ids.len()).sum(),
            counts: rec.counts().clone(),
        })
    }
}
