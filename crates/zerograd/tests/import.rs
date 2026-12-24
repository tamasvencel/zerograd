mod common;
use std::collections::BTreeMap;
use std::path::PathBuf;

use zerograd::{edit::Label, fingerprint::Fingerprint, import::{import_checkpoint, import_trained, other_files}};
use zerograd::{patch::{Patch, TensorPatch}, places::Places, release::load_release};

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

#[test]
fn import_says_which_settings_differ() {
    let t = common::tiny();
    let ext = tempfile::tempdir().unwrap();
    common::copy_base(&t, ext.path());
    std::fs::write(t.ctx.root.join(&t.ctx.base.dir).join("config.json"), "{\"a\": 1, \"b\": 2}").unwrap();
    std::fs::write(ext.path().join("config.json"), "{\"b\":2,\"a\":1}").unwrap(); // the same
    std::fs::write(ext.path().join("chat_template.jinja"), "hello").unwrap();
    let found = other_files(&t.ctx, ext.path()).unwrap();
    assert_eq!(found, ["chat_template.jinja: only in the checkpoint"]);
    std::fs::write(ext.path().join("config.json"), "{\"b\":3,\"a\":1}").unwrap();
    assert!(other_files(&t.ctx, ext.path()).unwrap().contains(&"config.json: differs in b".to_string()));
}

// ---- Trained models ----

/// Saves a list with these positions of down_proj.
fn places(t: &common::Tiny, idx: &[u64]) -> PathBuf {
    let path = t.ctx.root.join("places.safetensors");
    let tensors = BTreeMap::from([(common::full("layers.0.mlp.down_proj"), idx.to_vec())]);
    Places { tensors }.save(&path).unwrap();
    path
}

/// Saves a patch of one tensor: (position, new value). The old values are the base's.
fn trained(t: &common::Tiny, short: &str, changes: &[(u64, f32)]) -> PathBuf {
    let path = t.ctx.root.join("trained.safetensors");
    let bits = |v: f32| half::bf16::from_f32(v).to_bits();
    let patch = TensorPatch {
        idx: changes.iter().map(|c| c.0).collect(),
        old: changes.iter().map(|c| bits(0.01 * (c.0 + 1) as f32)).collect(),
        new: changes.iter().map(|c| bits(c.1)).collect(),
    };
    Patch { tensors: [(common::full(short), patch)].into() }.save(&path).unwrap();
    path
}

#[test]
fn a_trained_model_needs_its_places() {
    let t = common::tiny();
    let base = t.ctx.root.join("models/base");
    let err = import_checkpoint(&t.ctx, &base, Label::Trained, "x").unwrap_err().to_string();
    assert!(err.contains("--only"), "{err}");
    let (code, out) = common::cli(&t, &["import", "models/base", "--label", "trained", "--source", "x"]);
    assert!(code == 1 && out.contains("--only"), "{out}");
    // An outside model has no such list.
    places(&t, &[0]);
    let args = ["import", "models/base", "--label", "external", "--source", "x", "--only", "places.safetensors"];
    assert_eq!(common::cli(&t, &args).0, 1);
}

#[test]
fn a_weight_outside_the_list_is_refused() {
    let t = common::tiny();
    let only = places(&t, &[0, 5]);
    let refused = |from: &std::path::Path| {
        let err = import_trained(&t.ctx, from, &only, "x").unwrap_err().to_string();
        assert!(err.contains("not in the list"), "{err}");
    };
    refused(&trained(&t, "layers.0.mlp.down_proj", &[(0, 1.0), (6, 1.0)]));
    refused(&trained(&t, "layers.0.mlp.up_proj", &[(0, 1.0)])); // a tensor that isn't listed at all
    let folder = tempfile::tempdir().unwrap();
    common::copy_base(&t, folder.path());
    let e = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap().clone();
    common::poke_bf16(&folder.path().join("model.safetensors"), &e, 6, 1.0);
    refused(folder.path());
    assert!(!t.ctx.releases_dir().exists());
}

#[test]
fn a_patch_for_another_base_is_refused() {
    let t = common::tiny();
    let only = places(&t, &[0, 5]);
    let from = trained(&t, "layers.0.mlp.down_proj", &[(0, 1.0), (5, 1.0)]);
    let good = Patch::load(&from).unwrap();
    let refused = |change: &dyn Fn(&mut Patch)| {
        let mut patch = good.clone();
        change(&mut patch);
        patch.save(&from).unwrap();
        import_trained(&t.ctx, &from, &only, "x").unwrap_err().to_string()
    };
    let down = common::full("layers.0.mlp.down_proj");
    let err = refused(&|p| p.tensors.get_mut(&down).unwrap().old[1] ^= 1);
    assert!(err.contains("another model"), "{err}");
    let err = refused(&|p| p.tensors.get_mut(&down).unwrap().idx[1] = 24); // it has 24 weights
    assert!(err.contains("another model"), "{err}");
    let err = refused(&|p| {
        let tensor = p.tensors.remove(&down).unwrap();
        p.tensors.insert("other".into(), tensor);
    });
    assert!(err.contains("other"), "{err}");
}

#[test]
fn a_training_that_blew_up_is_refused() {
    let t = common::tiny();
    let only = places(&t, &[0, 5]);
    for broken in [f32::NAN, f32::INFINITY] {
        let from = trained(&t, "layers.0.mlp.down_proj", &[(0, 1.0), (5, broken)]);
        let err = import_trained(&t.ctx, &from, &only, "x").unwrap_err().to_string();
        assert!(err.contains("blew up"), "{err}");
    }
}

#[test]
fn folder_and_patch_give_the_same_release() {
    let only = [0, 5, 7];
    let from_patch = {
        let t = common::tiny();
        // Weight 7 kept its value (0.08), so it doesn't count as changed.
        let from = trained(&t, "layers.0.mlp.down_proj", &[(0, 1.0), (5, -1.0), (7, 0.08)]);
        import_trained(&t.ctx, &from, &places(&t, &only), "x").unwrap()
    };
    let t = common::tiny();
    let folder = tempfile::tempdir().unwrap();
    common::copy_base(&t, folder.path());
    let e = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap().clone();
    let file = folder.path().join("model.safetensors");
    common::poke_bf16(&file, &e, 0, 1.0);
    common::poke_bf16(&file, &e, 5, -1.0);
    let list = places(&t, &only);
    let from_folder = import_trained(&t.ctx, folder.path(), &list, "x").unwrap();

    assert_eq!((from_folder.label, from_folder.changed_weights), (Label::Trained, 2));
    assert_eq!(from_folder.places, Some(Fingerprint::of_file(&list).unwrap()));
    assert_eq!(from_folder.model_files["model.safetensors"], Fingerprint::of_file(&file).unwrap());
    assert_eq!(from_patch.id, from_folder.id);
    assert_eq!(from_patch.model_files, from_folder.model_files);
    assert_eq!(from_patch.places, from_folder.places);
}

#[test]
fn a_patch_can_be_imported_from_the_command_line() {
    let t = common::tiny();
    places(&t, &[0, 5]);
    trained(&t, "layers.0.mlp.down_proj", &[(5, 1.0)]);
    let args = |only| ["import", "trained.safetensors", "--label", "trained", "--source", "x", "--only", only];
    let (code, out) = common::cli(&t, &args("places.safetensors"));
    assert!(code == 0 && out.contains("Trained") && !out.contains("note:"), "{out}");
    // The same weights again, with another list: the old record stays, and it says so.
    std::fs::rename(t.ctx.root.join("places.safetensors"), t.ctx.root.join("old.safetensors")).unwrap();
    places(&t, &[5]);
    let (code, out) = common::cli(&t, &args("places.safetensors"));
    assert!(code == 0 && out.contains("note:"), "{out}");
}

#[test]
fn older_releases_still_load() {
    let t = common::tiny();
    let from = trained(&t, "layers.0.mlp.down_proj", &[(5, 1.0)]);
    let r = import_trained(&t.ctx, &from, &places(&t, &[5]), "x").unwrap();
    // A record from before places were remembered.
    let file = t.ctx.releases_dir().join(r.id.short()).join("release.json");
    let mut record: serde_json::Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    assert!(record.as_object_mut().unwrap().remove("places").is_some());
    std::fs::write(&file, record.to_string()).unwrap();
    let old = load_release(&t.ctx, r.id.short()).unwrap().0;
    assert_eq!(old.places, None);
    zerograd::release::verify_release(&t.ctx, r.id.short()).unwrap();
    // Without places, a record looks as it always did.
    assert!(serde_json::to_value(&old).unwrap().get("places").is_none());
}
