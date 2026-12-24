mod common;
use std::collections::{BTreeMap, BTreeSet};

use common::{full, Tiny};
use zerograd::{places::Places, release::{apply_edit, Release}};

const ROWS: u64 = 16;
const COLS: u64 = 12;

/// Six layers with a down_proj each, and one tensor of another kind and one of
/// the same kind outside the text model.
fn layers() -> Tiny {
    let values = |n: u64| (0..n).map(|k| 0.01 * (k + 1) as f32).collect::<Vec<_>>();
    let mut tensors: Vec<_> = (0..6)
        .map(|l| (full(&format!("layers.{l}.mlp.down_proj")), vec![ROWS as usize, COLS as usize], values(ROWS * COLS)))
        .collect();
    tensors.push((full("layers.0.mlp.up_proj"), vec![ROWS as usize, COLS as usize], values(ROWS * COLS)));
    tensors.push((full("norm"), vec![16], values(16)));
    tensors.push(("mtp.layers.0.mlp.down_proj.weight".into(), vec![ROWS as usize, COLS as usize], values(ROWS * COLS)));
    common::project(&tensors)
}

/// Applies an edit made of these statements.
fn apply(t: &Tiny, name: &str, parent: &str, statements: &[&str]) -> Release {
    let text: String = statements.iter().map(|s| format!("\n{s}\nwhy: x\n")).collect();
    let text = format!("parent: {parent}\nauthor: test, effort none\n{text}");
    apply_edit(&t.ctx, &common::write_edit(t, name, &text)).unwrap()
}

/// The columns of a list of positions, each with its rows.
fn columns(idx: &[u64]) -> BTreeMap<u64, Vec<u64>> {
    let mut found = BTreeMap::<u64, Vec<u64>>::new();
    idx.iter().for_each(|i| found.entry(i % COLS).or_default().push(i / COLS));
    found
}

#[test]
fn places_cover_the_whole_history() {
    let t = common::tiny();
    let a = apply(&t, "a", "base", &["scale layers.0.mlp.down_proj[0, 0:3] by -1"]);
    // The second step takes back weight 1 (its value in the base is 0.02) and adds one.
    let b = apply(&t, "b", a.id.as_str(), &[
        "set layers.0.mlp.down_proj[0, 1] = 0.02",
        "set layers.0.mlp.up_proj[1, 1] = 0.5",
    ]);
    let places = Places::of_release(&t.ctx, &b.id).unwrap();
    let expected = [(full("layers.0.mlp.down_proj"), vec![0, 2]), (full("layers.0.mlp.up_proj"), vec![5])];
    assert_eq!(places.tensors, BTreeMap::from(expected));
    assert_eq!(places.count(), zerograd::release::net_changed(&t.ctx, &b.id).unwrap());

    let (code, out) = common::cli(&t, &["places", b.id.short()]);
    assert_eq!(code, 0, "{out}");
    let file = t.ctx.root.join(format!("training/places/{}.safetensors", b.id.short()));
    assert_eq!(Places::load(&file).unwrap(), places);
}

#[test]
fn a_release_that_changes_nothing_has_no_places() {
    let t = common::tiny();
    let r = apply(&t, "empty", "base", &[]);
    assert!(Places::of_release(&t.ctx, &r.id).is_err());
    assert_eq!(common::cli(&t, &["places", "base"]).0, 1);
}

#[test]
fn whole_columns_fill_what_an_edit_left() {
    let t = layers();
    // Column 2 without one weight, and a single weight of column 7.
    let r = apply(&t, "a", "base", &["scale layers.1.mlp.down_proj[0:15, 2] by 0.5", "scale layers.1.mlp.down_proj[3, 7] by 0.5"]);
    let places = Places::of_release(&t.ctx, &r.id).unwrap();
    let whole = places.whole_columns(&t.ctx).unwrap();
    let name = full("layers.1.mlp.down_proj");
    let found = columns(&whole.tensors[&name]);
    assert_eq!((places.count(), whole.count()), (16, 17));
    assert_eq!((found[&2].len(), &found[&7]), (16, &vec![3]));
    assert!(whole.has_columns(&t.ctx, &name, &[2]) && !places.has_columns(&t.ctx, &name, &[2]) && !whole.has_columns(&t.ctx, &name, &[7]));
    let (code, out) = common::cli(&t, &["places", r.id.short(), "--whole-columns"]);
    assert!(code == 0 && out.contains("-columns.safetensors") && out.contains("weights: 17"), "{out}");
}

#[test]
fn random_places_have_the_same_shape_and_avoid_the_edit() {
    let t = layers();
    let r = apply(&t, "a", "base", &[
        "scale layers.1.mlp.down_proj[:, 2:5] by 0.5",
        "scale layers.4.mlp.down_proj[:, 7] by 0.5",
    ]);
    let hand = Places::of_release(&t.ctx, &r.id).unwrap();
    let mut layers_seen = BTreeSet::new();
    for seed in 0..50 {
        let random = hand.random(&t.ctx, seed).unwrap();
        assert_eq!(random.count(), hand.count());
        let mut widths = Vec::new();
        for (name, idx) in &random.tensors {
            assert!(name.starts_with("model.language_model.layers.") && name.ends_with("mlp.down_proj.weight"), "{name}");
            assert!(idx.is_sorted_by(|a, b| a < b));
            let drawn = columns(idx);
            assert!(drawn.values().all(|rows| rows.len() as u64 == ROWS));
            let edited = hand.tensors.get(name).map(|idx| columns(idx)).unwrap_or_default();
            assert!(drawn.keys().all(|c| !edited.contains_key(c)), "seed {seed}: {name}");
            widths.push(drawn.len());
            layers_seen.insert(name.clone());
        }
        widths.sort();
        assert_eq!(widths, [1, 3]);
    }
    assert_eq!(layers_seen.len(), 6); // drawn over all layers, also the edited ones
}

#[test]
fn columns_with_unchanged_weights_keep_their_rows() {
    // An edit often leaves a few weights of a column as they were.
    let t = layers();
    let r = apply(&t, "a", "base", &["scale layers.1.mlp.down_proj[0:10, 2] by 0.5"]);
    let random = Places::of_release(&t.ctx, &r.id).unwrap().random(&t.ctx, 1).unwrap();
    let drawn = columns(random.tensors.values().next().unwrap());
    assert_eq!(drawn.into_values().collect::<Vec<_>>(), [(0..10).collect::<Vec<u64>>()]);
}

#[test]
fn rows_and_single_weights_are_drawn_as_such() {
    let t = layers();
    let rows = apply(&t, "rows", "base", &["scale layers.1.mlp.down_proj[3:5, :] by 0.5"]);
    let hand = Places::of_release(&t.ctx, &rows.id).unwrap();
    for seed in 0..20 {
        let random = hand.random(&t.ctx, seed).unwrap();
        let (name, idx) = random.tensors.first_key_value().unwrap();
        let drawn: BTreeSet<u64> = idx.iter().map(|i| i / COLS).collect();
        assert_eq!((idx.len() as u64, drawn.len()), (2 * COLS, 2));
        assert!(!name.contains("layers.1.") || !drawn.contains(&3) && !drawn.contains(&4));
    }
    // There is only one `norm`, so other weights of the same one are drawn.
    let single = apply(&t, "single", "base", &["set layers.2.mlp.down_proj[3, 5] = 9", "set norm[4] = 9"]);
    let hand = Places::of_release(&t.ctx, &single.id).unwrap();
    for seed in 0..20 {
        let random = hand.random(&t.ctx, seed).unwrap();
        assert_eq!(random.tensors.values().map(Vec::len).collect::<Vec<_>>(), [1, 1]);
        assert_ne!(random.tensors[&full("norm")], [4]);
        assert_ne!(random.tensors.get(&full("layers.2.mlp.down_proj")), Some(&vec![3 * COLS + 5]));
    }
}

#[test]
fn random_places_need_room() {
    let t = layers();
    let r = apply(&t, "a", "base", &["scale norm[:] by 0.5"]);
    let err = Places::of_release(&t.ctx, &r.id).unwrap().random(&t.ctx, 1).unwrap_err().to_string();
    assert!(err.contains("norm"), "{err}");
}

#[test]
fn the_same_seed_draws_the_same_places() {
    let t = layers();
    let r = apply(&t, "a", "base", &["scale layers.1.mlp.down_proj[:, 2:5] by 0.5"]);
    let hand = Places::of_release(&t.ctx, &r.id).unwrap();
    assert_eq!(hand.random(&t.ctx, 7).unwrap(), hand.random(&t.ctx, 7).unwrap());
    assert_ne!(hand.random(&t.ctx, 7).unwrap(), hand.random(&t.ctx, 8).unwrap());

    let file = t.ctx.root.join(format!("training/places/{}-random-7.safetensors", r.id.short()));
    assert_eq!(common::cli(&t, &["places", r.id.short(), "--random", "7"]).0, 0);
    let first = std::fs::read(&file).unwrap();
    assert_eq!(common::cli(&t, &["places", r.id.short(), "--random", "7"]).0, 0);
    assert_eq!(std::fs::read(&file).unwrap(), first);
}
