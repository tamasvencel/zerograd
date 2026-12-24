//! Places: the list of weights that a training may change.
//!
//! Saved as safetensors with `<full tensor name>/idx` (U64): the same positions,
//! in the same form, as in a patch.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::Path;

use anyhow::{Context as _, bail, ensure};
use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

use crate::context::Context;
use crate::fingerprint::Fingerprint;
use crate::model::TensorEntry;
use crate::patch::Patch;
use crate::stats::SplitMix;

/// Per full tensor name, the positions in ascending order.
#[derive(Debug, Clone, PartialEq)]
pub struct Places {
    pub tensors: BTreeMap<String, Vec<u64>>,
}

impl Places {
    /// Every weight in which a release differs from the base, over its whole history.
    pub fn of_release(ctx: &Context, id: &Fingerprint) -> anyhow::Result<Places> {
        let patch = crate::release::net_patch(ctx, id)?;
        ensure!(patch.changed_weights() > 0, "{} is the same as the base, so there are no places", id.short());
        Ok(Places { tensors: patch.tensors.into_iter().map(|(name, t)| (name, t.idx)).collect() })
    }

    pub fn count(&self) -> u64 {
        self.tensors.values().map(|idx| idx.len() as u64).sum()
    }

    /// Refuses a list that names weights the base model doesn't have.
    pub fn exist(&self, ctx: &Context) -> anyhow::Result<()> {
        ensure!(self.count() > 0, "the list of places is empty");
        for (name, idx) in &self.tensors {
            let e = ctx.inventory.entries().iter().find(|e| e.full_name == *name && e.dtype == Dtype::BF16);
            let e = e.with_context(|| format!("{name}: the base model has no BF16 tensor of this name"))?;
            ensure!(idx.last().is_none_or(|&i| i < e.numel()), "{name}: has only {} weights", e.numel());
        }
        Ok(())
    }

    /// Refuses a patch that changes a weight outside the list.
    pub fn check(&self, patch: &Patch) -> anyhow::Result<()> {
        for (name, t) in &patch.tensors {
            let allowed = self.tensors.get(name).map_or(&[][..], Vec::as_slice);
            let outside: Vec<u64> = t.idx.iter().copied().filter(|i| allowed.binary_search(i).is_err()).collect();
            if let [first, ..] = outside[..] {
                bail!("{name}: {} changed weights are not in the list of places, the first at position {first}", outside.len());
            }
        }
        Ok(())
    }

    /// The same with every edited column complete. An edit leaves some weights of a
    /// column as they were, because they round to the old value. Training a direction
    /// needs the whole column.
    pub fn whole_columns(&self, ctx: &Context) -> anyhow::Result<Places> {
        let mut tensors = BTreeMap::new();
        for (name, idx) in &self.tensors {
            let e = ctx.inventory.resolve(name).with_context(|| format!("{name}: not in the base model"))?;
            let (rows, cols) = sides(e);
            let mut all: BTreeSet<u64> = idx.iter().copied().collect();
            for (column, part) in split(e, idx) {
                if let Part::Column(_) = part {
                    all.extend((0..rows).map(|r| r * cols + column));
                }
            }
            tensors.insert(name.clone(), all.into_iter().collect());
        }
        Ok(Places { tensors })
    }

    /// Whether the list has every weight of these columns.
    pub fn has_columns(&self, ctx: &Context, tensor: &str, columns: &[u64]) -> bool {
        let (Some(idx), Some(e)) = (self.tensors.get(tensor), ctx.inventory.resolve(tensor)) else { return false };
        let (rows, cols) = sides(e);
        columns.iter().all(|c| *c < cols && (0..rows).all(|r| idx.binary_search(&(r * cols + c)).is_ok()))
    }

    /// As many weights of the same shape somewhere else: for each matrix one of the
    /// same kind, drawn from all layers, with as many columns, none of them edited.
    /// Rows and single weights are drawn the same way.
    pub fn random(&self, ctx: &Context, seed: u64) -> anyhow::Result<Places> {
        let mut random = SplitMix::new(seed);
        let mut tensors = BTreeMap::new();
        // The largest first: fewer matrices have room for them.
        let mut edited: Vec<_> = self.tensors.iter().collect();
        edited.sort_by_key(|(_, idx)| std::cmp::Reverse(idx.len()));
        for (name, idx) in edited {
            let e = ctx.inventory.resolve(name).with_context(|| format!("{name}: not in the base model"))?;
            let parts = split(e, idx);
            let mut others: Vec<&TensorEntry> = ctx
                .inventory
                .entries()
                .iter()
                .filter(|o| kind(&o.full_name) == kind(name) && o.shape == e.shape && o.dtype == e.dtype)
                .filter(|o| !tensors.contains_key(&o.full_name))
                .collect();
            let drawn = loop {
                ensure!(!others.is_empty(), "{name}: no matrix of this kind has room for as many other places");
                let other = others.swap_remove(random.below(others.len() as u64) as usize);
                let avoid = self.tensors.get(&other.full_name).map_or(&[][..], Vec::as_slice);
                if let Some(idx) = draw(&parts, other, avoid, &mut random) {
                    break (other.full_name.clone(), idx);
                }
            };
            tensors.insert(drawn.0, drawn.1);
        }
        Ok(Places { tensors })
    }

    /// The same places always give the same bytes and fingerprint.
    pub fn save(&self, path: &Path) -> anyhow::Result<Fingerprint> {
        let raw: Vec<(String, Vec<u8>)> =
            self.tensors.iter().map(|(name, idx)| (format!("{name}/idx"), idx.iter().flat_map(|i| i.to_le_bytes()).collect())).collect();
        let views = raw
            .iter()
            .map(|(name, raw)| Ok((name.clone(), TensorView::new(Dtype::U64, vec![raw.len() / 8], raw)?)))
            .collect::<Result<Vec<_>, safetensors::SafeTensorError>>()?;
        let bytes = safetensors::serialize(views, None)?;
        std::fs::write(path, &bytes).with_context(|| format!("writing {}", path.display()))?;
        Ok(Fingerprint::of_bytes(&bytes))
    }

    pub fn load(path: &Path) -> anyhow::Result<Places> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let st = SafeTensors::deserialize(&bytes).map_err(|e| anyhow::anyhow!("{}: {e:?}", path.display()))?;
        let mut tensors = BTreeMap::new();
        for (name, t) in st.tensors() {
            let Some(tensor) = name.strip_suffix("/idx").filter(|_| t.dtype() == Dtype::U64 && t.shape().len() == 1) else {
                bail!("{}: {name} doesn't belong in a list of places", path.display());
            };
            let idx: Vec<u64> = t.data().chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect();
            ensure!(idx.is_sorted_by(|a, b| a < b), "{name} is not strictly ascending");
            tensors.insert(tensor.to_string(), idx);
        }
        Ok(Places { tensors })
    }
}

/// The tensor's name without its layer number: the same for all matrices of a kind.
fn kind(name: &str) -> String {
    let parts: Vec<&str> = name.split('.').map(|p| if p.parse::<u32>().is_ok() { "*" } else { p }).collect();
    parts.join(".")
}

/// Rows and columns. A tensor with one dimension is a single column.
pub(crate) fn sides(e: &TensorEntry) -> (u64, u64) {
    let rows = e.shape[0] as u64;
    (rows, e.numel() / rows)
}

/// A piece of an edit, without saying which column or row it is in.
enum Part {
    /// The rows it has in one column. A column can have weights that kept their value.
    Column(Vec<u64>),
    /// The columns it has in one row.
    Row(Vec<u64>),
    Single,
}

/// Takes the places of one matrix apart: (column, row or position, part).
fn split(e: &TensorEntry, idx: &[u64]) -> Vec<(u64, Part)> {
    let (rows, cols) = sides(e);
    let mut left = idx.to_vec();
    let mut parts = Vec::new();
    // Edited rows also touch every column. The direction that is filled better comes first.
    let count = |line: &dyn Fn(u64) -> u64| idx.iter().map(|&i| line(i)).collect::<HashSet<u64>>().len() as u64;
    let columns_first = count(&|i| i % cols) * rows <= count(&|i| i / cols) * cols;
    for by_column in [columns_first, !columns_first] {
        let mut lines = BTreeMap::<u64, Vec<u64>>::new();
        for i in std::mem::take(&mut left) {
            let (line, at) = if by_column { (i % cols, i / cols) } else { (i / cols, i % cols) };
            lines.entry(line).or_default().push(at);
        }
        for (line, at) in lines {
            // With a quarter or less of its weights, it isn't an edit of the whole line.
            if 4 * at.len() as u64 > if by_column { rows } else { cols } {
                parts.push((line, if by_column { Part::Column(at) } else { Part::Row(at) }));
            } else {
                left.extend(at.iter().map(|at| if by_column { at * cols + line } else { line * cols + at }));
            }
        }
    }
    left.sort();
    parts.extend(left.into_iter().map(|i| (i, Part::Single)));
    parts
}

/// Draws the same parts at other places of matrix `e`, away from the edited ones
/// (`avoid`). None if there is no room.
fn draw(parts: &[(u64, Part)], e: &TensorEntry, avoid: &[u64], random: &mut SplitMix) -> Option<Vec<u64>> {
    let (rows, cols) = sides(e);
    let mut taken: HashSet<u64> = avoid.iter().copied().collect();
    // Columns and rows that were edited as a whole, or that hold an edited single weight.
    let (mut edited_cols, mut edited_rows) = (HashSet::new(), HashSet::new());
    // The same without the single weights.
    let (mut whole_cols, mut whole_rows) = (HashSet::new(), HashSet::new());
    for (at, part) in split(e, avoid) {
        match part {
            Part::Column(_) => _ = (edited_cols.insert(at), whole_cols.insert(at)),
            Part::Row(_) => _ = (edited_rows.insert(at), whole_rows.insert(at)),
            Part::Single => _ = (edited_cols.insert(at % cols), edited_rows.insert(at / cols)),
        }
    }
    let mut free_cols: Vec<u64> = (0..cols).filter(|c| !edited_cols.contains(c)).collect();
    let mut free_rows: Vec<u64> = (0..rows).filter(|r| !edited_rows.contains(r)).collect();
    let mut drawn = BTreeSet::new();
    for (_, part) in parts {
        let found = match part {
            Part::Column(at) => draw_line(&mut free_cols, random, &taken, |c| at.iter().map(|r| r * cols + c).collect()),
            Part::Row(at) => draw_line(&mut free_rows, random, &taken, |r| at.iter().map(|c| r * cols + c).collect()),
            // Almost every weight is free, so this many tries only fail if there is no room.
            Part::Single => (0..10_000)
                .map(|_| random.below(rows * cols))
                .find(|i| !taken.contains(i) && !whole_cols.contains(&(i % cols)) && !whole_rows.contains(&(i / cols)))
                .map(|i| vec![i]),
        }?;
        taken.extend(&found);
        drawn.extend(found);
    }
    Some(drawn.into_iter().collect())
}

/// Draws one of the free columns or rows whose places aren't taken yet, and uses it up.
fn draw_line(free: &mut Vec<u64>, random: &mut SplitMix, taken: &HashSet<u64>, places: impl Fn(u64) -> Vec<u64>) -> Option<Vec<u64>> {
    while !free.is_empty() {
        let found = places(free.swap_remove(random.below(free.len() as u64) as usize));
        if found.iter().all(|i| !taken.contains(i)) {
            return Some(found);
        }
    }
    None
}
