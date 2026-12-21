//! Run folders and GGUF files, with a fake converter.

mod common;

use std::cell::Cell;
use std::collections::BTreeMap;
use std::path::Path;

use common::{tiny, write_edit, Tiny};
use zerograd::fingerprint::Fingerprint;
use zerograd::gguf::{ensure_with, Format};
use zerograd::run;

const EDIT: &str = "parent: base\nauthor: test, effort none\n\nset layers.0.mlp.down_proj[0, 0] = 0.5\nwhy: test\n";

/// Applies the edit and returns the release's short id.
fn release(t: &Tiny) -> String {
    let edit = write_edit(t, "a", EDIT);
    zerograd::release::apply_edit(&t.ctx, &edit).unwrap().id.short().to_string()
}

/// "Converts" by copying the model file, and counts how often it is called.
fn convert(t: &Tiny, id: &str, format: Format, calls: &Cell<u32>) -> anyhow::Result<std::path::PathBuf> {
    ensure_with(&t.ctx, id, format, &|model: &Path, out: &Path, _| {
        calls.set(calls.get() + 1);
        std::fs::copy(model.join("model.safetensors"), out)?;
        Ok(())
    })
}

fn new_run(t: &Tiny) -> (run::RunRecord, std::path::PathBuf) {
    let settings = serde_json::json!({"temperature": 0.6});
    run::create(&t.ctx, "generate", &t.ctx.base.id, Format::F32, settings, BTreeMap::new()).unwrap()
}

#[test]
fn run_id_is_a_valid_measured_reference() {
    let t = tiny();
    let ids: Vec<String> = (0..3).map(|_| new_run(&t).0.id).collect();
    for id in &ids {
        assert!(id.contains("-generate-base"), "{id}");
        zerograd::measured::check_reference(&format!("{id}/v")).unwrap();
    }
    assert!(ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2]);
}

#[test]
fn finish_fingerprints_outputs() {
    let t = tiny();
    let (record, dir) = new_run(&t);
    assert_eq!(run::load(&t.ctx, &record.id).unwrap().0, record);
    std::fs::write(dir.join("a.jsonl"), "{}\n").unwrap();
    let done = run::finish(&dir, record).unwrap();
    let (loaded, _) = run::load(&t.ctx, &done.id).unwrap();
    assert_eq!(loaded, done);
    assert!(loaded.finished.is_some());
    assert_eq!(loaded.outputs, BTreeMap::from([("a.jsonl".into(), Fingerprint::of_file(&dir.join("a.jsonl")).unwrap())]));
    assert!(run::finish(&dir, done).is_err(), "a finished run must stay as it is");
}

#[test]
fn run_id_cannot_point_outside_runs() {
    let t = tiny();
    for id in ["..", "../models", "a/b", ""] {
        assert!(run::load(&t.ctx, id).is_err(), "{id:?}");
    }
}

#[test]
fn gguf_is_converted_once() {
    let t = tiny();
    let id = release(&t);
    let calls = Cell::new(0);
    let first = convert(&t, &id, Format::F32, &calls).unwrap();
    assert!(first.ends_with(format!("{id}-f32.gguf")));
    assert_eq!(convert(&t, &id, Format::F32, &calls).unwrap(), first);
    assert_eq!(calls.get(), 1);
    // Another format and the base are files of their own.
    assert_ne!(convert(&t, &id, Format::F16, &calls).unwrap(), first);
    assert!(convert(&t, "base", Format::F32, &calls).unwrap().ends_with("base-f32.gguf"));
    assert_eq!(calls.get(), 3);
}

#[test]
fn missing_build_is_built_first_and_a_changed_one_is_refused() {
    let t = tiny();
    let id = release(&t);
    let built = t.ctx.built_dir().join(&id);
    std::fs::remove_dir_all(&built).unwrap();
    let calls = Cell::new(0);
    convert(&t, &id, Format::F32, &calls).unwrap();
    assert!(built.join("model.safetensors").is_file());

    // The base's weights in the edited model's folder must not become its GGUF.
    std::fs::copy(t.ctx.root.join("models/base/model.safetensors"), built.join("model.safetensors")).unwrap();
    let e = format!("{:#}", convert(&t, &id, Format::F16, &calls).unwrap_err());
    assert!(e.contains("doesn't match its release"), "{e}");
    assert_eq!(calls.get(), 1);
}

#[test]
fn stale_gguf_is_refused() {
    let t = tiny();
    let id = release(&t);
    let calls = Cell::new(0);
    let gguf = convert(&t, &id, Format::F32, &calls).unwrap();
    let base = convert(&t, "base", Format::F32, &calls).unwrap();
    let sidecar = |p: &Path| p.with_extension("gguf.json");
    let (good, record) = (std::fs::read(&gguf).unwrap(), std::fs::read(sidecar(&gguf)).unwrap());
    let refused = |what: &str| {
        let e = format!("{:#}", convert(&t, &id, Format::F32, &calls).unwrap_err());
        assert!(e.contains(&format!("{id}-f32.gguf")), "{what}: {e}");
        assert_eq!(calls.get(), 2, "{what}: converted again");
    };

    let mut bad = good.clone();
    *bad.last_mut().unwrap() ^= 1;
    std::fs::write(&gguf, &bad).unwrap();
    refused("changed byte");

    // Another model's GGUF together with its own, valid record.
    std::fs::copy(&base, &gguf).unwrap();
    std::fs::copy(sidecar(&base), sidecar(&gguf)).unwrap();
    refused("other release");

    std::fs::write(&gguf, &good).unwrap();
    std::fs::remove_file(sidecar(&gguf)).unwrap();
    refused("no record");

    std::fs::write(sidecar(&gguf), &record).unwrap();
    convert(&t, &id, Format::F32, &calls).unwrap();
}

#[test]
fn failed_conversion_leaves_nothing_behind() {
    let t = tiny();
    let id = release(&t);
    let result = ensure_with(&t.ctx, &id, Format::F32, &|_, out, _| {
        std::fs::write(out, "half a file")?;
        anyhow::bail!("out of memory")
    });
    assert!(format!("{:#}", result.unwrap_err()).contains("out of memory"));
    assert_eq!(std::fs::read_dir(t.ctx.root.join("models/gguf")).unwrap().count(), 0);
}

#[test]
fn commands_work_and_show_no_contents() {
    let t = tiny();
    let (record, dir) = new_run(&t);
    std::fs::write(dir.join("answers.jsonl"), "SECRET ANSWER\n").unwrap();
    run::finish(&dir, record.clone()).unwrap();
    let mut out = Vec::new();
    let args = ["run", "show", &record.id].map(String::from);
    assert_eq!(zerograd::cli::run(&t.ctx.root, &args, &mut out), 0);
    let shown = String::from_utf8(out).unwrap();
    assert!(shown.contains("answers.jsonl") && shown.contains("temperature"), "{shown}");
    assert!(!shown.contains("SECRET"), "{shown}");
}
