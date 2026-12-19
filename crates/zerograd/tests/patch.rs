mod common;
use half::bf16;
use zerograd::{edit::*, model::ModelBytes, patch::*};

fn edit(body: &str) -> String { format!("parent: base\nauthor: test, effort none\n\n{body}") }
fn compute(t: &common::Tiny, text: &str) -> Result<Patch, Vec<EditError>> {
    let c = check(&common::write_edit(t, "e", &edit(text)), &t.ctx)?;
    compute_patch(&c, &ModelBytes::open_base(&t.ctx).unwrap(), &t.ctx.inventory)
}
fn v(k: u64) -> f32 { bf16::from_f32(0.01 * (k + 1) as f32).to_f32() }   // fixture values
fn b(x: f32) -> u16 { bf16::from_f32(x).to_bits() }

#[test]
fn set_fill_scale_touch_exact_elements() {
    let t = common::tiny();
    let p = compute(&t, "\
set layers.0.mlp.down_proj[0, 0] = 0.5
why: a

fill layers.0.mlp.down_proj[1, 0:3] = 0.0
why: b

scale layers.0.mlp.down_proj[2, :] by 2.0
why: c
").unwrap();
    let tp = &p.tensors[&common::full("layers.0.mlp.down_proj")];
    assert_eq!(tp.idx, vec![0, 6, 7, 8, 12, 13, 14, 15, 16, 17]);
    assert_eq!((tp.old[0], tp.new[0]), (b(v(0)), b(0.5)));
    assert_eq!(tp.new[1], b(0.0));
    assert_eq!(tp.new[4], b(2.0 * v(12)));
}

#[test]
fn remove_leaves_almost_nothing_along_v() {
    let t = common::tiny();
    let p = compute(&t, "vector v = typed [1.0, 2.0, 0.0, -1.0]\nwhy: x\n\nremove v from layers.0.mlp.down_proj columns [1, 4] strength 1.0\nwhy: y\n").unwrap();
    let tp = &p.tensors[&common::full("layers.0.mlp.down_proj")];
    let n = (1.0f64 + 4.0 + 1.0).sqrt();
    let vh = [1.0 / n, 2.0 / n, 0.0, -1.0 / n];
    for col in [1u64, 4] {
        let w: Vec<f64> = (0..4).map(|r| {
            let k = r * 6 + col;
            // Unchanged weights (here row 2, where v̂ is 0) are not in the patch: use the parent's value.
            match tp.idx.iter().position(|&x| x == k) {
                Some(i) => bf16::from_bits(tp.new[i]).to_f32() as f64,
                None => v(k) as f64,
            }
        }).collect();
        let dot: f64 = w.iter().zip(vh).map(|(a, b)| a * b).sum();
        let norm = w.iter().map(|a| a * a).sum::<f64>().sqrt();
        assert!(dot.abs() <= 0.01 * norm, "column {col}: {dot}");
    }
    assert!(tp.idx.iter().all(|k| k % 6 == 1 || k % 6 == 4));   // other columns untouched
}

#[test]
fn add_adds_the_scaled_unit_vector() {
    let t = common::tiny();
    let p = compute(&t, "vector v = typed [0.0, 3.0, 0.0, 4.0]\nwhy: x\n\nadd v to layers.0.mlp.down_proj columns [0] strength 0.5\nwhy: y\n").unwrap();
    let tp = &p.tensors[&common::full("layers.0.mlp.down_proj")];
    assert_eq!(tp.idx, vec![6, 18]);                             // rows 1 and 3 of column 0
    assert_eq!(tp.new, vec![b(v(6) + 0.3), b(v(18) + 0.4)]);
}

#[test]
fn same_weight_twice_keeps_the_parent_value_as_old() {
    let t = common::tiny();
    let p = compute(&t, "set layers.0.mlp.down_proj[0, 0] = 0.5\nwhy: a\n\nset layers.0.mlp.down_proj[0, 0] = 0.25\nwhy: b\n").unwrap();
    let tp = &p.tensors[&common::full("layers.0.mlp.down_proj")];
    assert_eq!((tp.idx.clone(), tp.old[0], tp.new[0]), (vec![0], b(v(0)), b(0.25)));
    assert_eq!(p.reversed().reversed(), p);
}

#[test]
fn writing_the_parent_value_changes_nothing() {
    let t = common::tiny();
    let p = compute(&t, &format!("set layers.0.mlp.down_proj[0, 1] = {}\nwhy: same\n", v(1))).unwrap();
    assert_eq!(p.changed_weights(), 0);
}

#[test]
fn non_finite_results_are_refused() {
    let t = common::tiny();
    let errs = compute(&t, "fill layers.0.mlp.down_proj[0, 0] = 3.0e38\nwhy: a\n\nscale layers.0.mlp.down_proj[0, 0] by 10.0\nwhy: b\n").unwrap_err();
    assert_eq!(errs[0].line, 7);
}

#[test]
fn patch_files_are_deterministic_and_round_trip() {
    let t = common::tiny();
    let p = compute(&t, "fill layers.0.mlp.down_proj[1, :] = 0.0\nwhy: a\n").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let f1 = p.save(&dir.path().join("a.safetensors")).unwrap();
    let f2 = p.save(&dir.path().join("b.safetensors")).unwrap();
    assert_eq!(f1, f2);
    assert_eq!(Patch::load(&dir.path().join("a.safetensors")).unwrap(), p);
}

// ---- Extra tests (not in the plan) ----

#[test]
fn empty_patch_saves_and_loads() {
    let dir = tempfile::tempdir().unwrap();
    let p = Patch::default();
    p.save(&dir.path().join("e.safetensors")).unwrap();
    assert_eq!(Patch::load(&dir.path().join("e.safetensors")).unwrap(), p);
}

#[test]
fn damaged_patch_is_refused() {
    let t = common::tiny();
    let mut p = compute(&t, "fill layers.0.mlp.down_proj[1, :] = 0.0\nwhy: a\n").unwrap();
    let tp = p.tensors.values_mut().next().unwrap();
    tp.idx.swap(0, 1); // no longer ascending
    let dir = tempfile::tempdir().unwrap();
    p.save(&dir.path().join("d.safetensors")).unwrap();
    assert!(Patch::load(&dir.path().join("d.safetensors")).unwrap_err().to_string().contains("ascending"));
}

#[test]
fn strength_scales_the_removal() {
    // Half strength removes half of the component along v̂: v̂ = e0, so row 0 halves.
    let t = common::tiny();
    let p = compute(&t, "vector v = typed [2.0, 0.0, 0.0, 0.0]\nwhy: x\n\nremove v from layers.0.mlp.down_proj columns [3] strength 0.5\nwhy: y\n").unwrap();
    let tp = &p.tensors[&common::full("layers.0.mlp.down_proj")];
    assert_eq!((tp.idx.clone(), tp.new.clone()), (vec![3], vec![b(0.5 * v(3))]));
}

#[test]
#[ignore] // needs models/base; run with: cargo test -p zerograd --test patch -- --ignored
fn real_model_remove_at_mit_scale() {
    let root = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    let ctx = zerograd::context::Context::open(root).unwrap();
    let mb = ModelBytes::open_base(&ctx).unwrap();
    // A fixed, dense, irregular direction (no randomness, so the test is repeatable).
    let vals: Vec<String> = (0..1024).map(|i| format!("{:.6}", ((i as f64 * 0.731).sin() + 0.1))).collect();
    let cols: Vec<String> = (0..64).map(|j| (j * 53 % 3584).to_string()).collect();
    let text = format!(
        "parent: base\nauthor: test, effort none\n\nvector v = typed [{}]\nwhy: x\n\nremove v from layers.15.mlp.down_proj columns [{}] strength 1.0\nwhy: y\n",
        vals.join(", "), cols.join(", "));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mit.zg");
    std::fs::write(&path, text).unwrap();
    let c = check(&path, &ctx).unwrap();
    assert_eq!(c.targeted_weights, 64 * 1024);
    let p = compute_patch(&c, &mb, &ctx.inventory).unwrap();
    let e = ctx.inventory.resolve("layers.15.mlp.down_proj").unwrap();
    let tp = &p.tensors[&e.full_name];
    let v: Vec<f64> = vals.iter().map(|s| s.parse::<f32>().unwrap() as f64).collect();
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut worst: f64 = 0.0;
    let mut worst_before: f64 = 0.0;
    for j in (0..64).map(|j| j * 53 % 3584) {
        let w: Vec<f64> = (0..1024u64).map(|r| {
            let k = r * 3584 + j as u64;
            match tp.idx.binary_search(&k) {
                Ok(i) => bf16::from_bits(tp.new[i]).to_f32() as f64,
                Err(_) => mb.get_f32(e, k) as f64,
            }
        }).collect();
        let before: f64 = (0..1024u64).map(|r| mb.get_f32(e, r * 3584 + j as u64) as f64 * v[r as usize] / n).sum();
        let after: f64 = w.iter().zip(&v).map(|(a, b)| a * b / n).sum();
        let norm = w.iter().map(|a| a * a).sum::<f64>().sqrt();
        worst = worst.max(after.abs() / norm);
        worst_before = worst_before.max(before.abs() / norm);
        // The plan's criterion: what's left along v̂ is BF16 rounding noise, under 1% of ‖w‖.
        assert!(after.abs() <= 0.01 * norm, "column {j}: before {before}, after {after}, norm {norm}");
    }
    println!("changed weights: {} of {}", p.changed_weights(), 64 * 1024);
    println!("largest |v̂·w|/‖w‖ before: {worst_before:.2e}, after: {worst:.2e}");
}
