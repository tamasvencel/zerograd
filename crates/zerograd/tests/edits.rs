mod common;

use common::{full, Tiny};
use zerograd::analysis::edits::{closest, compare_edits};
use zerograd::release::{Release, apply_edit};

const ROWS: usize = 16;
const COLS: usize = 12;

/// Three layers whose down_proj columns all point different ways.
fn layers() -> Tiny {
    let values: Vec<f32> = (0..ROWS * COLS).map(|k| (((k * 37) % 101) as f32 - 50.5) / 64.0).collect();
    let tensors: Vec<_> = (0..3).map(|l| (full(&format!("layers.{l}.mlp.down_proj")), vec![ROWS, COLS], values.clone())).collect();
    common::project(&tensors)
}

fn apply(t: &Tiny, name: &str, statements: &[&str]) -> Release {
    let text: String = statements.iter().map(|s| format!("\n{s}\nwhy: x\n")).collect();
    apply_edit(&t.ctx, &common::write_edit(t, name, &format!("parent: base\nauthor: test, effort none\n{text}"))).unwrap()
}

#[test]
fn counts_sizes_and_cosines() {
    let t = layers();
    // Halving and doubling column 2 are opposite changes; only A changes column 3.
    let a = apply(&t, "a", &["scale layers.0.mlp.down_proj[:, 2:4] by 0.5"]);
    let b = apply(&t, "b", &["scale layers.0.mlp.down_proj[:, 2] by 2", "scale layers.1.mlp.down_proj[:, 5] by 2"]);
    let c = compare_edits(&t.ctx, &a.id, &b.id).unwrap();
    let [first, second] = &c.rows[..] else { panic!("{:?}", c.rows) };
    assert_eq!((first.tensor.as_str(), first.a.weights, first.b.weights, first.both), ("layers.0.mlp.down_proj", 32, 16, 16));
    assert!((first.a.size - 0.5).abs() < 1e-9 && (first.b.size - 1.0).abs() < 1e-9);
    let cosine = first.cosine.unwrap();
    assert!(cosine < -0.4 && cosine > -1.0, "{cosine}");
    assert_eq!((second.a.weights, second.b.weights, second.both, second.cosine), (0, 16, 0, None));
    // Together, B's second change makes them less alike.
    assert!(c.cosine.unwrap().abs() < cosine.abs());
}

#[test]
fn main_directions_are_found_across_layers() {
    let t = layers();
    // One column in each: the change has exactly the column's direction, whatever its size.
    let a = apply(&t, "a", &["scale layers.0.mlp.down_proj[:, 2] by 0.5"]);
    let b = apply(&t, "b", &["scale layers.1.mlp.down_proj[:, 7] by 2", "scale layers.2.mlp.down_proj[:, 2] by 3"]);
    let c = compare_edits(&t.ctx, &a.id, &b.id).unwrap();
    assert!((c.a[0].share - 1.0).abs() < 1e-9);
    let (tensor, cosine) = closest(&c.a[0], &c.b).unwrap();
    assert!(tensor == "layers.2.mlp.down_proj" && (cosine - 1.0).abs() < 1e-9, "{tensor} {cosine}");
    // Two columns that point different ways don't fit in one direction.
    let two = apply(&t, "two", &["scale layers.0.mlp.down_proj[:, 2:4] by 0.5"]);
    let share = compare_edits(&t.ctx, &two.id, &b.id).unwrap().a[0].share;
    assert!(share > 0.5 && share < 0.999, "{share}");
}

#[test]
fn the_command_shows_both_sides() {
    let t = layers();
    let a = apply(&t, "a", &["scale layers.0.mlp.down_proj[:, 2] by 0.5"]);
    let b = apply(&t, "b", &["scale layers.0.mlp.down_proj[:, 2] by 0.25"]);
    let (code, out) = common::cli(&t, &["compare-edits", a.id.short(), b.id.short()]);
    assert!(code == 0 && out.contains("in both: 16") && out.contains("cosine of all changes together: 1.000"), "{out}");
    assert_eq!(common::cli(&t, &["compare-edits", a.id.short(), a.id.short()]).0, 1);
    // Next to the base, it shows one edit alone.
    assert_eq!(common::cli(&t, &["compare-edits", a.id.short(), "base"]).0, 0);
}

#[test]
fn the_largest_column_can_be_beside_the_main_direction() {
    // Column 0 changes most, along row 0. Columns 1 to 8 change less, but together more, along row 1.
    let values: Vec<f32> = (0..ROWS * COLS).map(|k| if k == 0 { 3.0 } else if (COLS + 1..COLS + 9).contains(&k) { 2.0 } else { 0.0 }).collect();
    let t = common::project(&[(full("layers.0.mlp.down_proj"), vec![ROWS, COLS], values)]);
    let a = apply(&t, "a", &["scale layers.0.mlp.down_proj[:, 0:9] by 2"]);
    let d = &compare_edits(&t.ctx, &a.id, &t.ctx.base.id).unwrap().a[0];
    assert!((d.share - 32.0 / 41.0).abs() < 1e-9 && (d.vector[1].abs() - 1.0).abs() < 1e-6, "{} {:?}", d.share, d.vector);
}

#[test]
fn tensors_that_read_are_compared_by_what_they_read() {
    // Every row of both tensors is the same direction, so scaling any row changes it along that one.
    let values: Vec<f32> = (0..ROWS * COLS).map(|k| (k % COLS) as f32 - 4.0).collect();
    let tensors: Vec<_> = [0, 1].map(|l| (full(&format!("layers.{l}.mlp.up_proj")), vec![ROWS, COLS], values.clone())).into();
    let t = common::project(&tensors);
    let a = apply(&t, "a", &["scale layers.0.mlp.up_proj[2, :] by 0.5"]);
    let b = apply(&t, "b", &["scale layers.1.mlp.up_proj[7, :] by 2"]);
    let c = compare_edits(&t.ctx, &a.id, &b.id).unwrap();
    assert_eq!(c.a[0].vector.len(), COLS);
    let (tensor, cosine) = closest(&c.a[0], &c.b).unwrap();
    assert!(tensor == "layers.1.mlp.up_proj" && (cosine - 1.0).abs() < 1e-9, "{tensor} {cosine}");
}
