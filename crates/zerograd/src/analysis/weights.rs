//! Looking at the weights themselves (`inspect`, `align`), and at which layers
//! and neurons write along a direction (`contrib`).

use anyhow::{bail, ensure, Context as _};

use crate::engine::Point;
use crate::model::{Inventory, ModelBytes, TensorEntry};
use crate::record::Recording;
use crate::vector::{dot, norm};

/// What `inspect` says about a tensor's values.
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    pub spread: f64,
    /// The shortest, the middle and the longest column. Only for matrices.
    pub columns: Option<[f64; 3]>,
}

pub fn summarise(m: &ModelBytes, e: &TensorEntry) -> Summary {
    let (mut min, mut max, mut sum, mut sum_sq) = (f32::INFINITY, f32::NEG_INFINITY, 0.0, 0.0);
    let mut columns = vec![0.0; if e.shape.len() == 2 { e.shape[1] } else { 0 }];
    m.for_rows(e, |_, row| {
        for &x in row {
            (min, max) = (min.min(x), max.max(x));
            sum += x as f64;
            sum_sq += x as f64 * x as f64;
        }
        columns.iter_mut().zip(row).for_each(|(c, &x)| *c += x as f64 * x as f64);
    });
    let n = e.numel() as f64;
    let mean = sum / n;
    columns.iter_mut().for_each(|c| *c = c.sqrt());
    columns.sort_by(f64::total_cmp);
    let columns = (!columns.is_empty()).then(|| [columns[0], columns[columns.len() / 2], columns[columns.len() - 1]]);
    Summary { min, max, mean, spread: (sum_sq / n - mean * mean).max(0.0).sqrt(), columns }
}

/// `a:b` (b not included) or a single number.
pub fn parse_range(s: &str) -> anyhow::Result<(usize, usize)> {
    let number = |s: &str| s.parse::<usize>().with_context(|| format!("bad range {s:?}: use a:b or one number"));
    let (a, b) = match s.split_once(':') {
        Some((a, b)) => (number(a)?, number(b)?),
        None => (number(s)?, number(s)?.saturating_add(1)),
    };
    ensure!(a < b, "the range {s} is empty");
    Ok((a, b))
}

/// The dot product of `v`, scaled to length 1, with every column (or row), and
/// that column's length.
fn project(m: &ModelBytes, e: &TensorEntry, v: &[f32], rows: bool) -> anyhow::Result<Vec<(f64, f64)>> {
    ensure!(e.shape.len() == 2, "`{}` has shape {:?}: it has no columns and rows", e.display_name(), e.shape);
    let (in_column, in_row) = (e.shape[0], e.shape[1]);
    let (what, len) = if rows { ("row", in_row) } else { ("column", in_column) };
    let hint = if rows { format!("leave out --rows to compare with its columns ({in_column})") } else { format!("--rows compares with its rows ({in_row})") };
    ensure!(v.len() == len, "the vector has {} numbers, but a {what} of `{}` has {len}; {hint}", v.len(), e.display_name());
    let size = norm(v);
    ensure!(size > 0.0, "a vector of zeros has no direction");
    let unit: Vec<f64> = v.iter().map(|&x| x as f64 / size).collect();
    let mut found = vec![(0.0, 0.0); if rows { in_column } else { in_row }];
    // The file holds the matrix row by row, so it is read that way in both cases.
    m.for_rows(e, |r, row| {
        if rows {
            found[r] = (row.iter().zip(&unit).map(|(&x, u)| x as f64 * u).sum(), norm(row));
        } else {
            for (f, &x) in found.iter_mut().zip(row) {
                f.0 += x as f64 * unit[r];
                f.1 += x as f64 * x as f64;
            }
        }
    });
    if !rows {
        found.iter_mut().for_each(|f| f.1 = f.1.sqrt());
    }
    Ok(found)
}

/// Every column (or row) as (number, cosine with `v`, length), the most aligned
/// first, in either direction. A column of zeros counts as cosine 0.
pub fn align(m: &ModelBytes, e: &TensorEntry, v: &[f32], rows: bool) -> anyhow::Result<Vec<(usize, f64, f64)>> {
    let mut found: Vec<_> = project(m, e, v, rows)?
        .into_iter()
        .enumerate()
        .map(|(i, (d, len))| (i, if len > 0.0 { d / len } else { 0.0 }, len))
        .collect();
    found.sort_by(|x, y| y.1.abs().total_cmp(&x.1.abs()).then(x.0.cmp(&y.0)));
    Ok(found)
}

/// The largest cosine, in either direction, to expect among `n` random vectors
/// of `d` numbers (the usual formula for the largest of 2n normal numbers).
pub fn best_by_chance(n: usize, d: usize) -> f64 {
    let x = (2.0 * (2.0 * n as f64).ln()).sqrt();
    let largest = x - ((2.0 * n as f64).ln().ln() + (4.0 * std::f64::consts::PI).ln() - 2.0 * 0.5772) / (2.0 * x);
    (largest.max(1.0) / (d as f64).sqrt()).min(1.0)
}

/// What each neuron adds along a direction under labels A and B, as (neuron, A,
/// B), the largest differences first. `along[j]` is what neuron j adds per unit
/// of activation.
pub fn contributions(mean_a: &[f64], mean_b: &[f64], along: &[f64]) -> Vec<(usize, f64, f64)> {
    let mut all: Vec<_> =
        mean_a.iter().zip(mean_b).zip(along).enumerate().map(|(j, ((a, b), w))| (j, a * w, b * w)).collect();
    all.sort_by(|x, y| (y.1 - y.2).abs().total_cmp(&(x.1 - x.2).abs()).then(x.0.cmp(&y.0)));
    all
}

/// The largest allowed error of a sum over all neurons, as a share of the MLP's output.
pub const MAX_ERROR: f64 = 1e-3;

/// One layer, neuron by neuron.
#[derive(Debug, Clone)]
pub struct Contrib {
    /// See `contributions`.
    pub neurons: Vec<(usize, f64, f64)>,
    /// The sums over all neurons, for A and B.
    pub total: [f64; 2],
    /// How far these sums are from the recorded output of the MLP. None if
    /// `mlp_out` wasn't recorded.
    pub error: Option<f64>,
}

/// `model` must be the model that was recorded; the sums are checked, so a
/// wrong one is noticed.
pub fn contrib(
    r: &Recording,
    model: &ModelBytes,
    inv: &Inventory,
    v: &[f32],
    a: &str,
    b: &str,
    layer: u32,
) -> anyhow::Result<Contrib> {
    ensure!(a != b, "both sides have the same label, {a:?}");
    let name = format!("layers.{layer}.mlp.down_proj");
    let weights = inv.resolve(&name).with_context(|| format!("no tensor `{name}`"))?;
    let means = [r.stats(a, Point::Neurons, layer)?.mean, r.stats(b, Point::Neurons, layer)?.mean];
    ensure!(weights.shape.get(1) == Some(&means[0].len()), "`{name}` doesn't have one column per recorded neuron");
    // Checked here too, because the hint in `project` is about `align`.
    ensure!(v.len() == weights.shape[0], "the vector has {} numbers, but the neurons write {}", v.len(), weights.shape[0]);
    let along: Vec<f64> = project(model, weights, v, false)?.into_iter().map(|(d, _)| d).collect();
    let neurons = contributions(&means[0], &means[1], &along);
    let total = [&means[0], &means[1]].map(|mean| dot(mean, &along));

    let mut error = None;
    if r.layers(Point::MlpOut).contains(&layer) {
        for (label, total) in [(a, total[0]), (b, total[1])] {
            let out = r.stats(label, Point::MlpOut, layer)?.mean;
            let (difference, size) = ((total - along_unit(&out, v)).abs(), norm(&out));
            if difference > MAX_ERROR * size {
                bail!(
                    "layer {layer}, {label}: the neurons don't add up to the MLP's recorded output ({total:.4} against \
                     {:.4}), so these numbers can't be trusted",
                    along_unit(&out, v)
                );
            }
            if size > 0.0 {
                error = Some(f64::max(error.unwrap_or(0.0), difference / size));
            }
        }
    }
    Ok(Contrib { neurons, total, error })
}

/// How far `x` goes along the direction of `v`.
fn along_unit(x: &[f64], v: &[f32]) -> f64 {
    x.iter().zip(v).map(|(x, &v)| x * v as f64).sum::<f64>() / norm(v)
}

/// A minus B along a direction, for one layer. None where it wasn't recorded.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerShare {
    pub layer: u32,
    /// In the residual stream after the layer: everything written so far.
    pub residual: Option<f64>,
    /// Added by the layer's attention or DeltaNet block. It isn't recorded
    /// itself, so it is what remains of the layer's change without the MLP.
    pub mixer: Option<f64>,
    /// Added by the layer's MLP.
    pub mlp: Option<f64>,
}

/// Which layers write along a direction. Where neurons were recorded too, their
/// sums are checked as in `contrib`.
pub fn overview(
    r: &Recording,
    model: &ModelBytes,
    inv: &Inventory,
    v: &[f32],
    a: &str,
    b: &str,
    layers: &[u32],
) -> anyhow::Result<Vec<LayerShare>> {
    ensure!(a != b, "both sides have the same label, {a:?}");
    ensure!(v.len() == Point::Residual.width(), "the vector has {} numbers, not {}", v.len(), Point::Residual.width());
    ensure!(norm(v) > 0.0, "a vector of zeros has no direction");
    let (residuals, mlps, neurons) = (r.layers(Point::Residual), r.layers(Point::MlpOut), r.layers(Point::Neurons));
    let along = |point: Point, layer: u32, there: &[u32]| -> anyhow::Result<Option<f64>> {
        if !there.contains(&layer) {
            return Ok(None);
        }
        let (a, b) = (r.stats(a, point, layer)?.mean, r.stats(b, point, layer)?.mean);
        Ok(Some(along_unit(&a, v) - along_unit(&b, v)))
    };
    layers
        .iter()
        .map(|&layer| {
            if neurons.contains(&layer) {
                contrib(r, model, inv, v, a, b, layer)?;
            }
            let residual = along(Point::Residual, layer, &residuals)?;
            let mlp = along(Point::MlpOut, layer, &mlps)?;
            let before = match layer {
                0 => None, // the word embedding, which isn't recorded
                _ => along(Point::Residual, layer - 1, &residuals)?,
            };
            let mixer = residual.zip(before).zip(mlp).map(|((after, before), mlp)| after - before - mlp);
            Ok(LayerShare { layer, residual, mixer, mlp })
        })
        .collect()
}
