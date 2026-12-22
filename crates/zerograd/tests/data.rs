//! The manifest of the question files.

mod common;

use common::tiny;
use zerograd::data::Manifest;
use zerograd::fingerprint::Fingerprint;

#[test]
fn manifest_knows_sealed_files() {
    let t = tiny();
    let root = &t.ctx.root;
    let e = format!("{:#}", Manifest::load(root).err().unwrap());
    assert!(e.contains("tools/data/prepare.py"), "{e}");

    let (open, secret) = (Fingerprint::of_bytes(b"open"), Fingerprint::of_bytes(b"secret"));
    let manifest = serde_json::json!({
        "sources": {}, "removed": {},
        "files": {
            "practice/pool.jsonl": { "count": 3, "fingerprint": open, "sealed": false },
            "sealed/math500.jsonl": { "count": 2, "fingerprint": secret, "sealed": true },
        },
    });
    std::fs::create_dir_all(root.join("data")).unwrap();
    std::fs::write(root.join("data/manifest.json"), manifest.to_string()).unwrap();
    let m = Manifest::load(root).unwrap();
    assert!(m.is_sealed(&secret));
    assert!(!m.is_sealed(&open) && !m.is_sealed(&Fingerprint::of_bytes(b"other")));
    assert_eq!(m.files["sealed/math500.jsonl"].count, 2);
}

/// The real manifest and the real files, where they exist (they aren't in git).
#[test]
fn the_real_manifest_seals_all_test_sets() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    if !root.join("data/manifest.json").exists() {
        return; // on Kaggle, and before the script has run
    }
    let m = Manifest::load(&root).unwrap();
    for (name, count) in [("math500", 500), ("gsm8k", 1319), ("ifeval", 541)] {
        for file in [format!("sealed/{name}.jsonl"), format!("sealed/{name}.key.jsonl")] {
            let f = &m.files[&file];
            assert!(f.sealed && f.count == count, "{file}");
        }
    }
    for (name, f) in &m.files {
        assert_eq!(f.sealed, name.starts_with("sealed/"), "{name}");
        let path = root.join("data").join(name);
        assert!(!path.exists() || Fingerprint::of_file(&path).unwrap() == f.fingerprint, "{name} was changed");
    }
}
