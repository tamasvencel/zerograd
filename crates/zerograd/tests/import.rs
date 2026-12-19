mod common;
use zerograd::{edit::Label, import::import_checkpoint};

#[test]
fn import_finds_changed_elements() {
    let t = common::tiny();
    let ext = tempfile::tempdir().unwrap();
    common::copy_base(&t, ext.path());
    let e = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap().clone();
    for k in [0u64, 5, 23] { common::poke_bf16(&ext.path().join("model.safetensors"), &e, k, -1.0); }
    let r = import_checkpoint(&t.ctx, ext.path(), Label::External, "test checkpoint").unwrap();
    assert_eq!((r.label, r.changed_weights), (Label::External, 3));
    assert_eq!(r.parent, t.ctx.base.id);
    assert_eq!(r.source.as_deref(), Some("test checkpoint"));
    assert_eq!(r.model_files["model.safetensors"],
               zerograd::fingerprint::Fingerprint::of_file(&ext.path().join("model.safetensors")).unwrap());
}

#[test]
fn import_reads_sharded_folders() {
    let t = common::tiny();
    let ext = tempfile::tempdir().unwrap();
    let down = common::full("layers.0.mlp.down_proj");
    let mut tensors = common::fixture_tensors();
    tensors.iter_mut().find(|(n, _, _)| *n == down).unwrap().2[5] = -1.0;
    let (a, b) = tensors.split_at(3);
    common::write_safetensors(&ext.path().join("model-00001-of-00002.safetensors"), a);
    common::write_safetensors(&ext.path().join("model-00002-of-00002.safetensors"), b);
    let r = import_checkpoint(&t.ctx, ext.path(), Label::External, "sharded").unwrap();
    assert_eq!(r.changed_weights, 1);
}

#[test]
fn import_refuses_mismatched_or_missing_tensors() {
    let t = common::tiny();
    let down = common::full("layers.0.mlp.down_proj");
    let wrong = tempfile::tempdir().unwrap();
    let mut tensors = common::fixture_tensors();
    tensors.iter_mut().find(|(n, _, _)| *n == down).unwrap().1 = vec![6, 4];
    common::write_safetensors(&wrong.path().join("model.safetensors"), &tensors);
    let err = import_checkpoint(&t.ctx, wrong.path(), Label::External, "x").unwrap_err().to_string();
    assert!(err.contains("down_proj"));
    let missing = tempfile::tempdir().unwrap();
    let kept: Vec<_> = common::fixture_tensors().into_iter().filter(|(n, _, _)| *n != down).collect();
    common::write_safetensors(&missing.path().join("model.safetensors"), &kept);
    let err = import_checkpoint(&t.ctx, missing.path(), Label::External, "x").unwrap_err().to_string();
    assert!(err.contains("down_proj"));
}

#[test]
fn import_refuses_edit_labels() {
    let t = common::tiny();
    assert!(import_checkpoint(&t.ctx, &t.ctx.root.join("models/base"), Label::Typed, "x").is_err());
}

// ---- Extra tests (not in the plan) ----

#[test]
fn importing_an_exact_copy_changes_nothing() {
    let t = common::tiny();
    let ext = tempfile::tempdir().unwrap();
    common::copy_base(&t, ext.path());
    let r = import_checkpoint(&t.ctx, ext.path(), Label::External, "copy").unwrap();
    assert_eq!(r.changed_weights, 0);
    assert_eq!(r.model_files["model.safetensors"], t.ctx.base.files["model.safetensors"]);
}

#[test]
fn extra_tensors_are_refused() {
    let t = common::tiny();
    let ext = tempfile::tempdir().unwrap();
    let mut tensors = common::fixture_tensors();
    tensors.push((common::full("layers.0.mlp.extra"), vec![2], vec![1.0, 2.0]));
    common::write_safetensors(&ext.path().join("model.safetensors"), &tensors);
    let err = import_checkpoint(&t.ctx, ext.path(), Label::External, "x").unwrap_err().to_string();
    assert!(err.contains("layers.0.mlp.extra") && err.contains("not in the base"), "{err}");
}

#[test]
fn importing_an_edits_build_gives_the_edits_release() {
    // apply and import must agree byte for byte: the same model, the same id.
    let t = common::tiny();
    let text = "parent: base\nauthor: test, effort none\n\nscale layers.0.mlp.down_proj[1:3, :] by -0.5\nwhy: x\n";
    let edited = zerograd::release::apply_edit(&t.ctx, &common::write_edit(&t, "e", text)).unwrap();
    let built = t.ctx.built_dir().join(edited.id.short());
    let imported = import_checkpoint(&t.ctx, &built, Label::External, "the same model").unwrap();
    assert_eq!(imported.id, edited.id);
}
