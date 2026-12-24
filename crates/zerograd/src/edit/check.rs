//! Checks a parsed edit against the model before anything is applied: names exist
//! and are editable, indices are in range, sizes match, vectors are usable.
//! Returns every problem at once, sorted by line.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::ast::*;
use super::parse::parse_edit;
use crate::context::Context;
use crate::fingerprint::Fingerprint;
use crate::measured::load_measured;
use crate::model::TensorEntry;

/// Where a release's numbers came from.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Label {
    /// Every number was typed by the author.
    Typed,
    /// Uses at least one vector zerograd measured from the model's activations.
    Measured,
    /// An outside checkpoint, imported (e.g. MIT's edited model).
    External,
    /// A fine-tuned model, imported as a baseline.
    Trained,
}

/// An edit that passed every check, with everything later steps need.
#[derive(Debug, Clone)]
pub struct CheckedEdit {
    pub file: EditFile,
    /// The file's text (BOM and line endings as written).
    pub text: String,
    /// Fingerprint of the file's bytes exactly as written.
    pub edit_fingerprint: Fingerprint,
    pub parent_id: Fingerprint,
    pub label: Label,
    /// Distinct (tensor, element) pairs touched by any statement.
    pub targeted_weights: u64,
    /// Vector name -> its numbers (typed, or loaded and fingerprint-checked).
    pub vectors: BTreeMap<String, Vec<f32>>,
}

/// A block of elements of one tensor: for each dimension, `[start, end)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub shape: Vec<usize>,
    pub ranges: Vec<(usize, usize)>,
}

impl Selection {
    pub fn count(&self) -> u64 {
        self.ranges.iter().map(|(a, b)| (b - a) as u64).product()
    }

    /// Calls `f` with the flat index of every element, in row-major order
    /// (the last index changes fastest), which is also the order of a `set` list.
    pub fn for_each(&self, mut f: impl FnMut(u64)) {
        if self.count() == 0 {
            return;
        }
        let n = self.shape.len();
        let mut strides = vec![1u64; n];
        for d in (0..n.saturating_sub(1)).rev() {
            strides[d] = strides[d + 1] * self.shape[d + 1] as u64;
        }
        let mut pos: Vec<usize> = self.ranges.iter().map(|r| r.0).collect();
        let (last_a, last_b) = self.ranges[n - 1];
        loop {
            // The last dimension is contiguous: walk it directly.
            let base: u64 = (0..n - 1).map(|d| pos[d] as u64 * strides[d]).sum();
            for k in last_a..last_b {
                f(base + k as u64);
            }
            // Advance the other dimensions like an odometer.
            let mut d = n - 1;
            loop {
                if d == 0 {
                    return;
                }
                d -= 1;
                pos[d] += 1;
                if pos[d] < self.ranges[d].1 {
                    break;
                }
                pos[d] = self.ranges[d].0;
            }
        }
    }
}

/// Turns an index like `[0:2, :]` into a selection, checking rank and ranges.
pub fn select(e: &TensorEntry, index: &[IndexPart]) -> Result<Selection, String> {
    if index.len() != e.shape.len() {
        return Err(format!("it has {} dimensions {:?}, but the index has {}", e.shape.len(), e.shape, index.len()));
    }
    let mut ranges = Vec::new();
    for (d, (part, &size)) in index.iter().zip(&e.shape).enumerate() {
        let (a, b) = match *part {
            IndexPart::At(i) => (i, i + 1),
            IndexPart::Range(a, b) => (a, b),
            IndexPart::All => (0, size),
        };
        if a >= b {
            return Err(format!("dimension {d}: range {a}:{b} is empty"));
        }
        if b > size {
            let what = if b == a + 1 { format!("index {a}") } else { format!("range {a}:{b}") };
            return Err(format!("dimension {d}: {what} is out of range (size {size}, so 0..{})", size - 1));
        }
        ranges.push((a, b));
    }
    Ok(Selection { shape: e.shape.clone(), ranges })
}

/// Finds an editable tensor by short or full name.
fn editable<'a>(ctx: &'a Context, name: &str) -> Result<&'a TensorEntry, String> {
    let e = ctx.inventory.resolve(name).ok_or_else(|| format!("unknown tensor `{name}` (see `zerograd inventory`)"))?;
    if !e.editable {
        return Err(format!("`{name}` can't be edited: {} ({:?})", e.role, e.dtype));
    }
    Ok(e)
}

/// Which elements are touched, one bitmap per tensor (1 bit per weight), so even a
/// fill over the 254M-weight embedding costs ~32 MB, not gigabytes.
#[derive(Default)]
struct Touched(HashMap<String, Vec<u64>>);

impl Touched {
    fn mark(&mut self, e: &TensorEntry, flat: u64) {
        let bits = self.0.entry(e.full_name.clone()).or_insert_with(|| vec![0; e.numel().div_ceil(64) as usize]);
        bits[(flat / 64) as usize] |= 1 << (flat % 64);
    }
    fn count(&self) -> u64 {
        self.0.values().flatten().map(|w| w.count_ones() as u64).sum()
    }
}

/// Reads, parses and checks an edit file against the project's model.
pub fn check(path: &Path, ctx: &Context) -> Result<CheckedEdit, Vec<EditError>> {
    check_for(path, ctx, true)
}

/// The same for the edit file kept with a release. Nothing new can be learned
/// from it, so its vectors may come from runs that the author can't look into.
pub fn check_stored(path: &Path, ctx: &Context) -> Result<CheckedEdit, Vec<EditError>> {
    check_for(path, ctx, false)
}

fn check_for(path: &Path, ctx: &Context, only_own: bool) -> Result<CheckedEdit, Vec<EditError>> {
    let whole = |message: String| vec![EditError { line: 0, message }];
    let bytes = std::fs::read(path).map_err(|e| whole(format!("can't read {}: {e}", path.display())))?;
    let edit_fingerprint = Fingerprint::of_bytes(&bytes);
    let text = String::from_utf8(bytes).map_err(|_| whole("the file is not valid UTF-8".into()))?;
    let file = parse_edit(&text)?;

    let mut errors = Vec::new();
    let mut err = |line: usize, message: String| errors.push(EditError { line, message });

    let parent_id = match &file.parent {
        ParentRef::Base => ctx.base.id.clone(),
        ParentRef::Release(id) => match crate::release::load_release(ctx, id) {
            Ok((r, _)) => r.id,
            Err(e) => {
                err(file.parent_line, format!("parent: {e:#}"));
                ctx.base.id.clone()
            }
        },
    };

    // ---- vectors ----
    // Conservative label: declaring a measured vector at all makes the edit
    // "measured", because the author has looked at measured numbers.
    let label = if file.vectors.iter().any(|v| matches!(v.source, VectorSource::Measured { .. })) {
        Label::Measured
    } else {
        Label::Typed
    };
    let mut vectors: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut declared_at: HashMap<&str, usize> = HashMap::new();
    for v in &file.vectors {
        if declared_at.insert(&v.name, v.line).is_some() {
            err(v.line, format!("vector `{}` is declared twice", v.name));
            continue;
        }
        let values = match &v.source {
            VectorSource::Typed(values) => values.clone(),
            VectorSource::Measured { reference, fingerprint } => {
                let run = reference.split('/').next().unwrap_or(reference);
                let own = if only_own { crate::author::check_own(&ctx.root, run) } else { Ok(()) };
                match own.and_then(|()| load_measured(&ctx.runs_dir(), reference, fingerprint)) {
                    Ok(values) => values,
                    Err(e) => {
                        err(v.line, format!("{e:#}"));
                        continue;
                    }
                }
            }
        };
        if values.iter().all(|x| *x == 0.0) {
            err(v.line, format!("vector `{}` is all zeros, so it has no direction", v.name));
            continue;
        }
        vectors.insert(v.name.clone(), values);
    }

    // ---- statements ----
    let mut touched = Touched::default();
    for st in &file.statements {
        let line = st.line;
        match &st.op {
            Op::Set { target, .. } | Op::Fill { target, .. } | Op::Scale { target, .. } => {
                let e = match editable(ctx, &target.tensor) {
                    Ok(e) => e,
                    Err(m) => {
                        err(line, m);
                        continue;
                    }
                };
                let sel = match select(e, &target.index) {
                    Ok(s) => s,
                    Err(m) => {
                        err(line, format!("{}: {m}", e.display_name()));
                        continue;
                    }
                };
                if let Op::Set { value, .. } = &st.op {
                    match value {
                        Value::Scalar(_) if sel.count() != 1 => {
                            err(line, format!("`set` with one number must target one weight, but this targets {}; use `fill` for a slice", sel.count()));
                            continue;
                        }
                        Value::List(list) if list.len() as u64 != sel.count() => {
                            err(line, format!("the list has {} numbers but the target has {} weights", list.len(), sel.count()));
                            continue;
                        }
                        _ => {}
                    }
                }
                sel.for_each(|flat| touched.mark(e, flat));
            }
            Op::Remove { vector, tensor, columns, .. } | Op::Add { vector, tensor, columns, .. } => {
                let e = match editable(ctx, tensor) {
                    Ok(e) => e,
                    Err(m) => {
                        err(line, m);
                        continue;
                    }
                };
                if e.shape.len() != 2 {
                    err(line, format!("{} has shape {:?}; remove/add need a 2-D tensor", e.display_name(), e.shape));
                    continue;
                }
                let (rows, cols) = (e.shape[0], e.shape[1]);
                let mut seen = HashSet::new();
                let mut ok = true;
                for &c in columns {
                    if c >= cols {
                        err(line, format!("column {c} is out of range ({} has {cols} columns, so 0..{})", e.display_name(), cols - 1));
                        ok = false;
                    } else if !seen.insert(c) {
                        err(line, format!("column {c} is listed twice"));
                        ok = false;
                    }
                }
                match (declared_at.get(vector.as_str()), vectors.get(vector)) {
                    (None, _) => {
                        err(line, format!("vector `{vector}` is not declared"));
                        ok = false;
                    }
                    (Some(&decl), _) if decl > line => {
                        err(line, format!("vector `{vector}` is used before its declaration on line {decl}"));
                        ok = false;
                    }
                    (Some(_), None) => ok = false, // the vector itself had an error, already reported
                    (Some(_), Some(v)) if v.len() != rows => {
                        err(line, format!("vector `{vector}` has {} numbers, but each column of {} has {rows}", v.len(), e.display_name()));
                        ok = false;
                    }
                    _ => {}
                }
                if ok {
                    for &c in columns {
                        for r in 0..rows {
                            touched.mark(e, (r * cols + c) as u64);
                        }
                    }
                }
            }
        }
    }

    if !errors.is_empty() {
        errors.sort_by_key(|e| e.line);
        return Err(errors);
    }
    Ok(CheckedEdit {
        file,
        text,
        edit_fingerprint,
        parent_id,
        label,
        targeted_weights: touched.count(),
        vectors,
    })
}
