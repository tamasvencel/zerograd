//! Computes the patch of a checked edit: the exact BF16 bits each statement leaves
//! behind. The arithmetic is fixed (Plan 1, Task 8), because Kaggle must reproduce
//! it bit for bit:
//!
//! - working values start from the parent's BF16 values, converted to f32 exactly;
//! - `set`/`fill` assign the f32 value; `scale` does `w * s` in f32;
//! - `remove`/`add` work in f64 with the unit vector v̂ = v / ‖v‖, dot products
//!   summed with i ascending, and the result cast back to f32;
//! - at the end each value is rounded to BF16 (nearest, ties to even) and kept only
//!   if its bits differ from the parent's.

use std::collections::BTreeMap;

use half::bf16;

use super::ast::*;
use super::check::{select, CheckedEdit};
use crate::model::{Inventory, ModelBytes, TensorEntry};
use crate::patch::{Patch, TensorPatch};

/// Above this many touched weights the per-weight working map would need gigabytes
/// of RAM on the laptop. MIT's edit touches 131,072; this is 16,777,216.
pub const MAX_TARGETED_WEIGHTS: u64 = 1 << 24;

/// One working value and the last statement line that wrote it.
#[derive(Clone, Copy)]
struct Work {
    w: f32,
    line: usize,
}

/// What one statement did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Effect {
    pub line: usize,
    /// Weights it wrote to.
    pub targeted: u64,
    /// Those whose stored BF16 value it changed, compared with just before it.
    pub changed: u64,
}

pub fn compute_patch(edit: &CheckedEdit, parent: &ModelBytes, inv: &Inventory) -> Result<Patch, Vec<EditError>> {
    Ok(patch_and_effects(edit, parent, inv)?.0)
}

/// The patch, and what each statement did, in order.
pub fn patch_and_effects(edit: &CheckedEdit, parent: &ModelBytes, inv: &Inventory) -> Result<(Patch, Vec<Effect>), Vec<EditError>> {
    if edit.targeted_weights > MAX_TARGETED_WEIGHTS {
        return Err(vec![EditError {
            line: 0,
            message: format!(
                "this edit touches {} weights; the limit is {MAX_TARGETED_WEIGHTS} (raise it only with a less memory-hungry patch builder)",
                edit.targeted_weights
            ),
        }]);
    }
    let mut errors = Vec::new();
    let mut effects = Vec::new();
    // Full tensor name -> (flat index -> working value).
    let mut work: BTreeMap<String, BTreeMap<u64, Work>> = BTreeMap::new();

    // The working value of one element, starting from the parent's exact value.
    fn slot<'a>(work: &'a mut BTreeMap<String, BTreeMap<u64, Work>>, parent: &ModelBytes, e: &TensorEntry, flat: u64) -> &'a mut Work {
        work.entry(e.full_name.clone())
            .or_default()
            .entry(flat)
            .or_insert_with(|| Work { w: parent.get_f32(e, flat), line: 0 })
    }

    for st in &edit.file.statements {
        let line = st.line;
        let mut bad = false; // a non-finite value appeared in this statement
        let mut effect = Effect { line, targeted: 0, changed: 0 };
        let mut write = |s: &mut Work, w: f32| {
            effect.targeted += 1;
            effect.changed += u64::from(bf16::from_f32(w).to_bits() != bf16::from_f32(s.w).to_bits());
            s.w = w;
            s.line = line;
            bad |= !w.is_finite();
        };
        // `check` already validated every name and index, so these lookups succeed.
        match &st.op {
            Op::Set { target, value } => {
                let e = inv.resolve(&target.tensor).unwrap();
                let sel = select(e, &target.index).unwrap();
                let values: Vec<f32> = match value {
                    Value::Scalar(x) => vec![*x],
                    Value::List(xs) => xs.clone(),
                };
                let mut k = 0;
                sel.for_each(|flat| {
                    write(slot(&mut work, parent, e, flat), values[k]);
                    k += 1;
                });
            }
            Op::Fill { target, value } => {
                let e = inv.resolve(&target.tensor).unwrap();
                select(e, &target.index).unwrap().for_each(|flat| write(slot(&mut work, parent, e, flat), *value));
            }
            Op::Scale { target, factor } => {
                let e = inv.resolve(&target.tensor).unwrap();
                select(e, &target.index).unwrap().for_each(|flat| {
                    let s = slot(&mut work, parent, e, flat);
                    let w = s.w * factor;
                    write(s, w);
                });
            }
            Op::Remove { vector, tensor, columns, strength } | Op::Add { vector, tensor, columns, strength } => {
                let is_remove = matches!(st.op, Op::Remove { .. });
                let e = inv.resolve(tensor).unwrap();
                let (rows, cols) = (e.shape[0], e.shape[1]);
                let v = &edit.vectors[vector];
                let n = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                let vh: Vec<f64> = v.iter().map(|&x| x as f64 / n).collect();
                let s = *strength as f64;
                for &c in columns {
                    let flats: Vec<u64> = (0..rows).map(|r| (r * cols + c) as u64).collect();
                    let current: Vec<f64> = flats.iter().map(|&f| slot(&mut work, parent, e, f).w as f64).collect();
                    let dot: f64 = vh.iter().zip(&current).map(|(a, b)| a * b).sum();
                    for (i, &f) in flats.iter().enumerate() {
                        let w = if is_remove { current[i] - s * dot * vh[i] } else { current[i] + s * vh[i] };
                        write(slot(&mut work, parent, e, f), w as f32);
                    }
                }
            }
        }
        effects.push(effect);
        if bad {
            errors.push(EditError { line, message: "this statement produces a value that is not finite (too large for f32)".into() });
        }
    }
    if !errors.is_empty() {
        return Err(errors);
    }

    // Round to BF16 and keep only real changes.
    let mut patch = Patch::default();
    for (name, elems) in work {
        let e = inv.resolve(&name).unwrap();
        let mut tp = TensorPatch { idx: Vec::new(), old: Vec::new(), new: Vec::new() };
        for (flat, s) in elems {
            let new = bf16::from_f32(s.w);
            if !new.is_finite() {
                errors.push(EditError { line: s.line, message: format!("{}: a value rounds to a non-finite BF16 (too large)", e.display_name()) });
                continue;
            }
            let old = parent.get_bits(e, flat);
            if new.to_bits() != old {
                tp.idx.push(flat);
                tp.old.push(old);
                tp.new.push(new.to_bits());
            }
        }
        if !tp.idx.is_empty() {
            patch.tensors.insert(name, tp);
        }
    }
    if !errors.is_empty() {
        errors.sort_by_key(|e| e.line);
        errors.dedup();
        return Err(errors);
    }
    Ok((patch, effects))
}
