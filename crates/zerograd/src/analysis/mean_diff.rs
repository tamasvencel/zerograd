//! `mean-diff`: the average of the model's internal values over one kind of
//! text, minus the average over another kind.

use anyhow::ensure;

use crate::engine::Point;
use crate::record::Recording;
use crate::vector::{cosine, norm};

#[derive(Debug, Clone, PartialEq)]
pub struct MeanDiff {
    /// mean(A) - mean(B), not scaled. Averaged over positions, so long texts count more.
    pub vector: Vec<f32>,
    /// The vector's length.
    pub size: f64,
    /// `size` next to how much the values vary anyway within A and within B.
    pub vs_spread: f64,
    /// The same difference measured on each half of the texts: the cosine
    /// between the two. None if all texts of a
    /// label are in one half: only one text, or only answers to one question.
    pub halves: Option<f64>,
}

pub fn mean_diff(r: &Recording, a: &str, b: &str, point: Point, layer: u32) -> anyhow::Result<MeanDiff> {
    ensure!(a != b, "both sides have the same label, {a:?}");
    let (a, b) = (r.stats(a, point, layer)?, r.stats(b, point, layer)?);
    let minus = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(x, y)| x - y).collect::<Vec<f64>>();
    let vector: Vec<f32> = minus(&a.mean, &b.mean).into_iter().map(|x| x as f32).collect();
    let size = norm(&vector);
    let spread = a.var.iter().zip(&b.var).map(|(x, y)| (x + y) / 2.0).sum::<f64>().sqrt();
    let halves = match (&a.halves, &b.halves) {
        // An error here means that a half shows no difference at all.
        (Some(a), Some(b)) => cosine(&minus(&a[0], &b[0]), &minus(&a[1], &b[1])).ok(),
        _ => None,
    };
    Ok(MeanDiff { vector, size, vs_spread: size / spread, halves })
}

/// The name a difference is saved under.
pub fn file_name(a: &str, b: &str, point: Point, layer: u32) -> String {
    format!("{a}_minus_{b}.{}.L{layer}", point.name())
}

/// A name for the vector that the edit format accepts: letters, digits and _,
/// not starting with a digit.
pub fn edit_name(a: &str, b: &str, point: Point, layer: u32) -> String {
    let name = format!("{a}_minus_{b}_{}_L{layer}", point.name()).replace(|c: char| !c.is_ascii_alphanumeric(), "_");
    if name.starts_with(|c: char| c.is_ascii_digit()) { format!("_{name}") } else { name }
}
