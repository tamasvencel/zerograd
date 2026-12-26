//! Compares two releases weight by weight: where each one differs from the base,
//! by how much, and how alike the changes are.

use std::collections::BTreeSet;

use anyhow::{Context as _, ensure};
use half::bf16;

use crate::context::Context;
use crate::fingerprint::Fingerprint;
use crate::model::TensorEntry;
use crate::patch::TensorPatch;
use crate::places::sides;
use crate::stats::SplitMix;
use crate::vector::{cosine, dot, norm};

/// What one release changed in one tensor.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Change {
    pub weights: usize,
    /// The length of the change, as a share of the length of the same weights in the base.
    pub size: f64,
}

/// One tensor that at least one of the two changed.
#[derive(Debug, Clone)]
pub struct Row {
    pub tensor: String,
    pub a: Change,
    pub b: Change,
    /// Weights that both changed.
    pub both: usize,
    /// How far the two changes point the same way, over all their weights. None if
    /// only one changed this tensor.
    pub cosine: Option<f64>,
}

/// The one direction that explains most of a change: among its columns in tensors that
/// write into the residual stream, among its rows in all others, which read from it.
#[derive(Debug, Clone)]
pub struct Direction {
    pub tensor: String,
    /// How much of the change (its squared length) lies along the direction. 1: all
    /// columns (or rows) changed along one direction, like removing a direction does.
    pub share: f64,
    pub vector: Vec<f64>,
}

pub struct Comparison {
    pub rows: Vec<Row>,
    /// Over all tensors together. None if one of the two is the same as the base.
    pub cosine: Option<f64>,
    pub a: Vec<Direction>,
    pub b: Vec<Direction>,
}

fn deltas(t: &TensorPatch) -> Vec<f64> {
    t.old.iter().zip(&t.new).map(|(&old, &new)| bf16::from_bits(new).to_f64() - bf16::from_bits(old).to_f64()).collect()
}

fn change(t: Option<&TensorPatch>) -> Change {
    let Some(t) = t else { return Change::default() };
    let old: Vec<f64> = t.old.iter().map(|&w| bf16::from_bits(w).to_f64()).collect();
    Change { weights: t.idx.len(), size: norm(&deltas(t)) / norm(&old) }
}

/// The sum of the products of two changes, and the number of weights in both.
fn overlap(a: &TensorPatch, b: &TensorPatch) -> (f64, usize) {
    let (da, db) = (deltas(a), deltas(b));
    let pairs = a.idx.iter().enumerate().filter_map(|(k, i)| b.idx.binary_search(i).ok().map(|m| da[k] * db[m]));
    pairs.fold((0.0, 0), |(sum, n), product| (sum + product, n + 1))
}

/// The main direction of a change: the first left singular vector of the matrix of
/// changes, or the right one for tensors that read. Found by multiplying a vector by
/// the matrix again and again.
fn main_direction(e: &TensorEntry, t: &TensorPatch) -> Direction {
    let (rows, cols) = sides(e);
    let d = deltas(t);
    let at = |i: u64| ((i / cols) as usize, (i % cols) as usize);
    // Start from a sum of all columns times random numbers, so that every direction has a
    // part in it. From a single column, a direction at a right angle to it isn't found.
    // Random signs alone aren't enough: in a small edit the sum can be exactly zero.
    let mut random = SplitMix::new(1);
    let factors: Vec<f64> = (0..cols).map(|_| random.below(1 << 40) as f64 - (1u64 << 39) as f64).collect();
    let mut u = vec![0.0; rows as usize];
    t.idx.iter().zip(&d).for_each(|(&i, x)| u[at(i).0] += x * factors[at(i).1]);
    let total = dot(&d, &d);
    let mut share = 0.0;
    let mut along = vec![0.0; cols as usize];
    for _ in 0..1000 {
        let length = norm(&u);
        if length == 0.0 {
            break;
        }
        u.iter_mut().for_each(|x| *x /= length);
        along.fill(0.0);
        t.idx.iter().zip(&d).for_each(|(&i, x)| along[at(i).1] += x * u[at(i).0]);
        let now = dot(&along, &along) / total;
        let done = (now - share).abs() < 1e-12;
        share = now;
        if done {
            break;
        }
        u.fill(0.0);
        t.idx.iter().zip(&d).for_each(|(&i, x)| u[at(i).0] += x * along[at(i).1]);
    }
    let tensor = e.display_name().to_string();
    // `u` is a list of rows and `along` one of columns. A single column has no rows to compare.
    let vector = if cols == 1 || writes(&tensor) { u } else { along };
    Direction { tensor, share, vector }
}

/// Whether the columns of this tensor are written into the residual stream. Their
/// directions can be compared across layers.
fn writes(tensor: &str) -> bool {
    tensor.starts_with("layers.") && ["mlp.down_proj", "self_attn.o_proj", "linear_attn.out_proj"].iter().any(|k| tensor.ends_with(k))
}

/// Whether the rows of this tensor are read from the residual stream.
fn reads(tensor: &str) -> bool {
    let kinds = ["mlp.up_proj", "mlp.gate_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"];
    tensor.starts_with("layers.") && (kinds.iter().any(|k| tensor.ends_with(k)) || tensor.contains(".linear_attn.in_proj_"))
}

/// The direction among `others` closest to `d`, and its cosine: in the same tensor, or
/// in any that writes to the same place, or reads from it. The sign says nothing, so it is left out.
pub fn closest<'a>(d: &Direction, others: &'a [Direction]) -> Option<(&'a str, f64)> {
    others
        .iter()
        .filter(|o| o.tensor == d.tensor || (writes(&o.tensor) && writes(&d.tensor)) || (reads(&o.tensor) && reads(&d.tensor)))
        .filter_map(|o| Some((o.tensor.as_str(), cosine(&d.vector, &o.vector).ok()?.abs())))
        .max_by(|x, y| x.1.total_cmp(&y.1))
}

pub fn compare_edits(ctx: &Context, a: &Fingerprint, b: &Fingerprint) -> anyhow::Result<Comparison> {
    ensure!(a != b, "both are the same release");
    let (pa, pb) = (crate::release::net_patch(ctx, a)?, crate::release::net_patch(ctx, b)?);
    let entry = |name: &str| {
        ctx.inventory.entries().iter().find(|e| e.full_name == name).with_context(|| format!("{name}: not in the base model"))
    };
    let names: BTreeSet<&String> = pa.tensors.keys().chain(pb.tensors.keys()).collect();
    let (mut rows, mut all) = (Vec::new(), [0.0; 3]);
    for name in names {
        let (ta, tb) = (pa.tensors.get(name), pb.tensors.get(name));
        let squares = [ta, tb].map(|t| t.map_or(0.0, |t| dot(&deltas(t), &deltas(t))));
        let (product, both) = ta.zip(tb).map_or((0.0, 0), |(ta, tb)| overlap(ta, tb));
        for (sum, x) in all.iter_mut().zip([product, squares[0], squares[1]]) {
            *sum += x;
        }
        let cosine = (ta.is_some() && tb.is_some()).then(|| product / (squares[0] * squares[1]).sqrt());
        rows.push(Row { tensor: entry(name)?.display_name().to_string(), a: change(ta), b: change(tb), both, cosine });
    }
    let directions = |p: &crate::patch::Patch| -> anyhow::Result<Vec<Direction>> {
        p.tensors.iter().map(|(name, t)| Ok(main_direction(entry(name)?, t))).collect()
    };
    let cosine = (all[1] > 0.0 && all[2] > 0.0).then(|| all[0] / (all[1] * all[2]).sqrt());
    Ok(Comparison { rows, cosine, a: directions(&pa)?, b: directions(&pb)? })
}
