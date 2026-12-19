mod common;
use zerograd::{edit::*, fingerprint::Fingerprint, release::*};

const SET2: &str = "parent: base\nauthor: test, effort none\n\nset layers.0.mlp.down_proj[0, 0] = 0.5\nwhy: a\n\nset layers.0.mlp.down_proj[0, 1] = 0.25\nwhy: b\n";

#[test]
fn empty_edit_gives_a_file_identical_to_the_base() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "empty", "parent: base\nauthor: test, effort none\n")).unwrap();
    assert_eq!(r.changed_weights, 0);
    assert_eq!(r.model_files["model.safetensors"], t.ctx.base.files["model.safetensors"]);
}

#[test]
fn apply_then_reverse_gives_the_base() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    let (_, patch) = load_release(&t.ctx, r.id.short()).unwrap();
    let out = tempfile::tempdir().unwrap();
    let fps = build_model(&t.ctx, &[patch.clone(), patch.reversed()], out.path()).unwrap();
    assert_eq!(fps["model.safetensors"], t.ctx.base.files["model.safetensors"]);
}

#[test]
fn release_id_is_parent_plus_patch() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    assert_eq!(r.id, release_id(&t.ctx.base.id, &r.patch));
    assert_eq!(r.id, Fingerprint::of_bytes(format!("{}\n{}", t.ctx.base.id, r.patch).as_bytes()));
}

#[test]
fn applying_the_same_edit_twice_gives_the_same_release() {
    let t = common::tiny();
    let p = common::write_edit(&t, "a", SET2);
    let (r1, r2) = (apply_edit(&t.ctx, &p).unwrap(), apply_edit(&t.ctx, &p).unwrap());
    assert_eq!(r1, r2);
}

#[test]
fn release_records_label_author_and_count() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    assert_eq!((r.label, r.changed_weights), (Label::Typed, 2));
    assert_eq!(r.author.as_ref().unwrap().model, "test");
    assert_eq!(load_release(&t.ctx, r.id.short()).unwrap().0, r);
}

#[test]
fn edits_can_build_on_a_release() {
    let t = common::tiny();
    let a = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    let b_text = format!("parent: {}\nauthor: test, effort none\n\nset layers.0.mlp.down_proj[0, 2] = 0.125\nwhy: c\n", a.id);
    let b = apply_edit(&t.ctx, &common::write_edit(&t, "b", &b_text)).unwrap();
    assert_eq!(b.parent, a.id);
    assert_eq!(chain(&t.ctx, &b.id).unwrap().len(), 2);
    verify_release(&t.ctx, b.id.short()).unwrap();
}

#[test]
fn verify_detects_a_tampered_patch() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    let f = t.ctx.releases_dir().join(r.id.short()).join("patch.safetensors");
    let mut bytes = std::fs::read(&f).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(&f, bytes).unwrap();
    assert!(verify_release(&t.ctx, r.id.short()).unwrap_err().to_string().contains("patch"));
}

#[test]
#[ignore] // needs models/base
fn real_model_empty_edit_is_identical() {
    let ctx = zerograd::context::Context::open(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))).unwrap();
    std::fs::create_dir_all(ctx.root.join("edits")).unwrap();
    let p = ctx.root.join("edits/empty.zg");
    std::fs::write(&p, "parent: base\nauthor: owner, effort none\n").unwrap();
    let r = apply_edit(&ctx, &p).unwrap();
    // The real Qwen3.5-0.8B shard has this name (revision 2fc06364715b967f1860aea9cf38778875588b17).
    let f = "model.safetensors-00001-of-00001.safetensors";
    assert_eq!(r.model_files[f], ctx.base.files[f]);
}

// ---- Extra tests (not in the plan) ----

#[test]
fn patch_on_the_wrong_parent_is_refused() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    let (_, patch) = load_release(&t.ctx, r.id.short()).unwrap();
    let out = tempfile::tempdir().unwrap();
    // Applying the patch twice: the second time the bytes are already `new`, not `old`.
    let err = build_model(&t.ctx, &[patch.clone(), patch], out.path()).unwrap_err();
    assert!(err.to_string().contains("expects"), "{err}");
}

#[test]
fn unknown_parent_release_is_an_edit_error() {
    let t = common::tiny();
    let text = "parent: sha256:0123456789ab\nauthor: test, effort none\n";
    let errs = apply_edit(&t.ctx, &common::write_edit(&t, "orphan", text)).unwrap_err();
    assert_eq!(errs[0].line, 1);
    assert!(errs[0].message.contains("no release"), "{}", errs[0].message);
}

#[test]
fn tampered_record_is_refused() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    let f = t.ctx.releases_dir().join(r.id.short()).join("release.json");
    // Pointing the record at another parent breaks the id = parent + patch check.
    let text = std::fs::read_to_string(&f).unwrap().replace(&format!("\"parent\": \"{}\"", t.ctx.base.id), &format!("\"parent\": \"sha256:{}\"", "b".repeat(64)));
    std::fs::write(&f, text).unwrap();
    assert!(load_release(&t.ctx, r.id.short()).unwrap_err().to_string().contains("does not match"));
}

#[test]
fn release_folder_has_record_patch_and_edit() {
    let t = common::tiny();
    let p = common::write_edit(&t, "a", SET2);
    let r = apply_edit(&t.ctx, &p).unwrap();
    let dir = t.ctx.releases_dir().join(r.id.short());
    assert_eq!(std::fs::read(dir.join("edit.zg")).unwrap(), std::fs::read(&p).unwrap());
    assert_eq!(r.edit, Some(Fingerprint::of_file(&p).unwrap()));
    // Nothing half-written is left next to it.
    let leftovers = std::fs::read_dir(t.ctx.releases_dir()).unwrap().filter(|e| e.as_ref().unwrap().file_name().to_string_lossy().starts_with('.')).count();
    assert_eq!(leftovers, 0);
}
