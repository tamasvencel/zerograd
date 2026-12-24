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

fn cli_text(t: &common::Tiny, args: &[&str]) -> String {
    let (code, out) = common::cli(t, args);
    assert_eq!(code, 0, "{out}");
    out
}

#[test]
fn check_says_what_each_statement_does() {
    let t = common::tiny();
    let w = "layers.0.mlp.down_proj";
    // The second one is far too small for BF16, and the third undoes the first.
    let text = format!("parent: base\nauthor: test, effort none\n\nscale {w}[:, 0] by 2.0\nwhy: a\n\nscale {w}[:, 1] by 1.00001\nwhy: b\n\nscale {w}[:, 0] by 0.5\nwhy: c\n");
    common::write_edit(&t, "e", &text);
    let out = cli_text(&t, &["check", "edits/e.zg"]);
    for line in ["line 4: changes 4 of 4", "line 7: changes 0 of 4", "line 10: changes 4 of 4", "changes nothing"] {
        assert!(out.contains(line), "{line}: {out}");
    }
}

#[test]
fn apply_says_when_the_weights_were_already_there() {
    let t = common::tiny();
    common::write_edit(&t, "a", SET2);
    common::write_edit(&t, "b", &SET2.replace("why: a", "why: other words"));
    assert!(!cli_text(&t, &["apply", "edits/a.zg"]).contains("note"));
    assert!(!cli_text(&t, &["apply", "edits/a.zg"]).contains("note"));
    assert!(cli_text(&t, &["apply", "edits/b.zg"]).contains("earlier edit"));
}

#[test]
fn a_chain_shows_its_net_change() {
    let t = common::tiny();
    let a = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    let base = zerograd::model::ModelBytes::open_base(&t.ctx).unwrap();
    let e = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap();
    let first = base.get_f32(e, 0); // the base's value, put back
    let text = format!("parent: {}\nauthor: test, effort none\n\nset layers.0.mlp.down_proj[0, 0] = {first}\nwhy: back\n\nset layers.0.mlp.down_proj[0, 2] = 0.125\nwhy: c\n", a.id);
    common::write_edit(&t, "b", &text);
    let out = cli_text(&t, &["apply", "edits/b.zg"]);
    assert!(out.contains("changed weights: 2") && out.contains("against the base: 2 changed weights, in 2 steps: Typed, Typed"), "{out}");
}

#[test]
fn verify_notices_changes_outside_the_patch() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    let dir = t.ctx.releases_dir().join(r.id.short());
    let fails = |says: &str| {
        let e = format!("{:#}", verify_release(&t.ctx, r.id.short()).unwrap_err());
        assert!(e.contains(says), "{e}");
    };
    verify_release(&t.ctx, r.id.short()).unwrap();

    std::fs::write(dir.join("edit.zg"), SET2.replace("0.25", "0.75")).unwrap();
    fails("edit.zg was changed");
    // With a matching fingerprint, the edit still has to give the patch.
    let record = std::fs::read_to_string(dir.join("release.json")).unwrap();
    let other = Fingerprint::of_file(&dir.join("edit.zg")).unwrap().to_string();
    std::fs::write(dir.join("release.json"), record.replace(&r.edit.as_ref().unwrap().to_string(), &other)).unwrap();
    fails("another patch");
    std::fs::write(dir.join("edit.zg"), SET2).unwrap();
    std::fs::write(dir.join("release.json"), record.replace("\"changed_weights\": 2", "\"changed_weights\": 3")).unwrap();
    fails("changed weights");
    std::fs::write(dir.join("release.json"), &record).unwrap();

    // A changed settings file in the built model is noticed, and built again.
    let name = t.ctx.base.files.keys().find(|n| !n.ends_with(".safetensors")).expect("the tiny model has a settings file");
    let built = t.ctx.built_dir().join(r.id.short()).join(name);
    let before = std::fs::read(&built).unwrap();
    std::fs::write(&built, "{}").unwrap();
    build_release(&t.ctx, r.id.short(), None).unwrap();
    assert_eq!(std::fs::read(&built).unwrap(), before);
}

#[test]
fn verify_base_points_to_the_right_command() {
    let t = common::tiny();
    let e = format!("{:#}", verify_release(&t.ctx, "base").unwrap_err());
    assert!(e.contains("zerograd base verify"), "{e}");
}

#[test]
fn verify_needs_every_model_file_in_the_record() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    let path = t.ctx.releases_dir().join(r.id.short()).join("release.json");
    let mut record: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    record["model_files"] = serde_json::json!({});
    std::fs::write(&path, record.to_string()).unwrap();
    let e = format!("{:#}", verify_release(&t.ctx, r.id.short()).unwrap_err());
    assert!(e.contains("missing from the record"), "{e}");
}

#[test]
fn a_built_folder_is_exactly_the_model() {
    let t = common::tiny();
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", SET2)).unwrap();
    let built = t.ctx.built_dir().join(r.id.short());
    std::fs::write(built.join("chat_template.jinja"), "x").unwrap();
    build_release(&t.ctx, r.id.short(), None).unwrap();
    assert!(!built.join("chat_template.jinja").exists());
    // Applying again builds a folder that is gone.
    std::fs::remove_dir_all(&built).unwrap();
    cli_text(&t, &["apply", "edits/a.zg"]);
    assert!(built.join("model.safetensors").exists());
}

#[test]
fn an_edit_after_the_same_import_says_so() {
    let t = common::tiny();
    let ext = tempfile::tempdir().unwrap();
    common::copy_base(&t, ext.path());
    let e = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap();
    common::poke_bf16(&ext.path().join("model.safetensors"), e, 0, 0.5);
    zerograd::import::import_checkpoint(&t.ctx, ext.path(), Label::External, "x").unwrap();
    common::write_edit(&t, "a", "parent: base\nauthor: test, effort none\n\nset layers.0.mlp.down_proj[0, 0] = 0.5\nwhy: a\n");
    let out = cli_text(&t, &["apply", "edits/a.zg"]);
    assert!(out.contains("an import already gave") && out.contains("External"), "{out}");
}

#[test]
fn a_long_edit_lists_only_what_does_nothing() {
    let t = common::tiny();
    let mut text = String::from("parent: base\nauthor: test, effort none\n");
    for i in 0..41 {
        text += &format!("\nset layers.0.mlp.down_proj[0, 0] = {}\nwhy: a\n", if i == 40 { 39 } else { i } + 1);
    }
    common::write_edit(&t, "long", &text);
    let out = cli_text(&t, &["check", "edits/long.zg"]);
    assert_eq!(out.matches("changes ").count(), 1, "{out}"); // the last one repeats the one before
    assert!(out.contains("the other 40 statements"), "{out}");
}

#[test]
fn author_can_verify_a_release_with_the_owners_vector() {
    let t = common::tiny();
    let fp = zerograd::measured::save_measured(&t.ctx.runs_dir(), "r1", "v", &[1.0, 2.0, 3.0, 4.0]).unwrap();
    let text = format!("parent: base\nauthor: test, effort none\n\nvector v = measured \"r1/v\" {fp}\nwhy: a\n\nadd v to layers.0.mlp.down_proj columns [0] strength 1.0\nwhy: b\n");
    let r = apply_edit(&t.ctx, &common::write_edit(&t, "a", &text)).unwrap();
    std::fs::write(t.ctx.root.join("p.md"), "nothing").unwrap();
    zerograd::author::turn_on(&t.ctx.root, Some(&t.ctx.root.join("p.md"))).unwrap();
    cli_text(&t, &["verify", r.id.short()]);
    assert_eq!(common::cli(&t, &["check", "edits/a.zg"]).0, 1);
}
