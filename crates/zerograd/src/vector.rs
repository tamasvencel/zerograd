//! Vectors the analysis commands can work with, and the arithmetic on them.
//!
//! A vector is named in one of three ways:
//! - `<run>/<name>`: one that zerograd measured (see `measured.rs`)
//! - `<tensor>/col/<j>`: a column of a weight matrix. For `down_proj` this is
//!   what neuron j writes
//! - `<tensor>/row/<i>`: a row. For `up_proj` and `gate_proj` this is what
//!   neuron i reads

use anyhow::{bail, ensure, Context as _};

use crate::context::Context;
use crate::model::ModelBytes;

#[derive(Debug, Clone, PartialEq)]
pub enum VectorRef {
    Measured(String),
    Column { tensor: String, index: usize },
    Row { tensor: String, index: usize },
}

impl VectorRef {
    pub fn parse(s: &str) -> anyhow::Result<VectorRef> {
        let help = || format!("{s:?} is not a vector: use <run>/<name>, <tensor>/col/<number> or <tensor>/row/<number>");
        match s.split('/').collect::<Vec<_>>()[..] {
            [_, _] => {
                crate::measured::check_reference(s)?;
                Ok(VectorRef::Measured(s.to_string()))
            }
            [tensor, kind @ ("col" | "row"), index] => {
                ensure!(!index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()), help());
                let (tensor, index) = (tensor.to_string(), index.parse().with_context(help)?);
                Ok(if kind == "col" { VectorRef::Column { tensor, index } } else { VectorRef::Row { tensor, index } })
            }
            _ => bail!(help()),
        }
    }

    /// The vector's numbers. Columns and rows are taken from `model`.
    pub fn load(&self, ctx: &Context, model: &ModelBytes) -> anyhow::Result<Vec<f32>> {
        let (tensor, index, is_column) = match self {
            VectorRef::Measured(reference) => {
                crate::author::check_own(&ctx.root, reference.split('/').next().unwrap_or(reference))?;
                return Ok(crate::measured::open_measured(&ctx.runs_dir(), reference)?.0);
            }
            VectorRef::Column { tensor, index } => (tensor, *index, true),
            VectorRef::Row { tensor, index } => (tensor, *index, false),
        };
        let e = ctx.inventory.resolve(tensor).with_context(|| format!("unknown tensor `{tensor}` (see `zerograd inventory`)"))?;
        ensure!(e.shape.len() == 2, "`{tensor}` has shape {:?}: only a matrix with two dimensions has columns and rows", e.shape);
        let (what, size) = if is_column { ("column", e.shape[1]) } else { ("row", e.shape[0]) };
        ensure!(index < size, "`{tensor}` has no {what} {index}, only 0 to {}", size - 1);
        Ok(if is_column { model.column(e, index) } else { model.row(e, index) })
    }
}

/// Sum of the products, computed in f64.
pub fn dot<T: Copy + Into<f64>>(a: &[T], b: &[T]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x.into() * y.into()).sum()
}

/// A vector's length in space.
pub fn norm<T: Copy + Into<f64>>(a: &[T]) -> f64 {
    dot(a, a).sqrt()
}

/// How far two vectors point the same way: 1 is the same direction, 0 is
/// unrelated, -1 is opposite.
pub fn cosine<T: Copy + Into<f64>>(a: &[T], b: &[T]) -> anyhow::Result<f64> {
    ensure!(a.len() == b.len(), "the vectors have different lengths: {} and {} numbers", a.len(), b.len());
    let size = norm(a) * norm(b);
    ensure!(size > 0.0, "a vector of zeros has no direction");
    Ok(dot(a, b) / size)
}
