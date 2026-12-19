mod common;
use zerograd::{edit::*, measured::*, model::VISION_PREFIX};

fn edit(body: &str) -> String { format!("parent: base\nauthor: test, effort none\n\n{body}") }

#[test]
fn typed_edit_is_labelled_typed_and_counts_targets() {
    let t = common::tiny();
    let p = common::write_edit(&t, "a", &edit("fill layers.0.mlp.down_proj[0:2, :] = 0.0\nwhy: x\n"));
    let c = check(&p, &t.ctx).unwrap();
    assert_eq!((c.label, c.targeted_weights), (Label::Typed, 12));
    assert_eq!(c.parent_id, t.ctx.base.id);
}

#[test]
fn measured_vector_makes_the_edit_measured() {
    let t = common::tiny();
    let fp = save_measured(&t.ctx.runs_dir(), "r0001", "v", &[0.0, 1.0, 0.0, 0.0]).unwrap();
    let p = common::write_edit(&t, "m", &edit(&format!(
        "vector v = measured \"r0001/v\" {fp}\nwhy: x\n\nremove v from layers.0.mlp.down_proj columns [2] strength 1.0\nwhy: y\n")));
    let c = check(&p, &t.ctx).unwrap();
    assert_eq!((c.label, c.targeted_weights), (Label::Measured, 4));
}

#[test]
fn bad_references_report_their_lines() {
    let t = common::tiny();
    let body = format!("\
set layers.0.mlp.down_projj[0, 0] = 1.0
why: unknown tensor

set layers.0.mlp.down_proj[4, 0] = 1.0
why: row 4 is out of range

set layers.0.mlp.down_proj[0:2, 0] = [1.0]
why: list too short

fill {VISION_PREFIX}blocks.0.attn.qkv.weight[0, 0] = 0.0
why: vision is not editable
");
    let errs = check(&common::write_edit(&t, "bad", &edit(&body)), &t.ctx).unwrap_err();
    assert_eq!(errs.iter().map(|e| e.line).collect::<Vec<_>>(), vec![4, 7, 10, 13]);
}

#[test]
fn vector_length_must_match_column_length() {
    let t = common::tiny();
    let body = "vector v = typed [1.0, 0.0, 0.0]\nwhy: x\n\nremove v from layers.0.mlp.down_proj columns [0] strength 1.0\nwhy: y\n";
    let errs = check(&common::write_edit(&t, "len", &edit(body)), &t.ctx).unwrap_err();
    assert_eq!(errs[0].line, 7);
}

#[test]
fn zero_vector_is_refused() {
    let t = common::tiny();
    let body = "vector v = typed [0.0, 0.0, 0.0, 0.0]\nwhy: x\n\nremove v from layers.0.mlp.down_proj columns [0] strength 1.0\nwhy: y\n";
    let errs = check(&common::write_edit(&t, "zero", &edit(body)), &t.ctx).unwrap_err();
    assert!(errs[0].message.contains("zero"));
}

#[test]
fn duplicate_columns_are_refused() {
    let t = common::tiny();
    let body = "vector v = typed [1.0, 0.0, 0.0, 0.0]\nwhy: x\n\nadd v to layers.0.mlp.down_proj columns [3, 3] strength 1.0\nwhy: y\n";
    assert!(check(&common::write_edit(&t, "dup", &edit(body)), &t.ctx).is_err());
}

#[test]
fn changed_measured_vector_is_refused() {
    let t = common::tiny();
    let fp = save_measured(&t.ctx.runs_dir(), "r0001", "v", &[0.0, 1.0, 0.0, 0.0]).unwrap();
    std::fs::write(measured_path(&t.ctx.runs_dir(), "r0001/v"), b"tampered").unwrap();
    let body = format!("vector v = measured \"r0001/v\" {fp}\nwhy: x\n\nremove v from layers.0.mlp.down_proj columns [2] strength 1.0\nwhy: y\n");
    let errs = check(&common::write_edit(&t, "t", &edit(&body)), &t.ctx).unwrap_err();
    assert!(errs[0].message.contains("fingerprint"));
}

#[test]
fn save_measured_refuses_overwrite() {
    let t = common::tiny();
    save_measured(&t.ctx.runs_dir(), "r0001", "v", &[1.0]).unwrap();
    assert!(save_measured(&t.ctx.runs_dir(), "r0001", "v", &[2.0]).is_err());
}

// ---- Extra tests (not in the plan) ----

#[test]
fn selection_walks_row_major_with_last_index_fastest() {
    let t = common::tiny();
    let e = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap(); // [4, 6]
    let sel = select(e, &[IndexPart::Range(1, 3), IndexPart::Range(2, 4)]).unwrap();
    let mut flats = Vec::new();
    sel.for_each(|f| flats.push(f));
    assert_eq!(flats, vec![8, 9, 14, 15]); // (1,2) (1,3) (2,2) (2,3)
    assert_eq!(sel.count(), 4);
}

#[test]
fn more_reference_errors() {
    let t = common::tiny();
    let body = "\
remove w from layers.0.mlp.down_proj columns [0] strength 1.0
why: w is declared later

vector w = typed [1.0, 0.0, 0.0, 0.0]
why: x

fill layers.0.mlp.down_proj[0] = 1.0
why: one index for a 2-D tensor

set layers.0.mlp.down_proj[0:2, 0] = 1.0
why: one number for two weights

vector m = measured \"../x\" sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
why: unsafe reference
";
    let errs = check(&common::write_edit(&t, "more", &edit(body)), &t.ctx).unwrap_err();
    for e in &errs {
        println!("{e}");
    }
    assert_eq!(errs.iter().map(|e| e.line).collect::<Vec<_>>(), vec![4, 10, 13, 16]);
}

#[test]
fn overlapping_statements_count_each_weight_once() {
    let t = common::tiny();
    let body = "fill layers.0.mlp.down_proj[0, :] = 0.0\nwhy: x\n\nscale layers.0.mlp.down_proj[0:2, 0] by 2.0\nwhy: y\n";
    let c = check(&common::write_edit(&t, "overlap", &edit(body)), &t.ctx).unwrap();
    assert_eq!(c.targeted_weights, 7); // row 0 (6 weights) + (1, 0)
}
