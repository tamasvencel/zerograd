use zerograd::{base::*, fingerprint::Fingerprint};

fn setup() -> (tempfile::TempDir, std::path::PathBuf, BaseModel) {
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("models/base");
    std::fs::create_dir_all(dir.join(".cache")).unwrap();
    std::fs::write(dir.join("a.txt"), b"one").unwrap();
    std::fs::write(dir.join("b.txt"), b"two").unwrap();
    let base = init_base(root.path(), &dir).unwrap();
    (root, dir, base)
}

#[test]
fn base_init_records_every_file_and_a_stable_id() {
    let (root, _dir, base) = setup();
    assert_eq!(base.files.len(), 2);
    assert_eq!(base.files["a.txt"], Fingerprint::of_bytes(b"one"));
    assert_eq!(load_base(root.path()).unwrap().id, base.id);
}

#[test]
fn base_verify_detects_changed_file() {
    let (root, dir, base) = setup();
    std::fs::write(dir.join("b.txt"), b"twO").unwrap();
    assert!(verify_base(root.path(), &base).unwrap_err().to_string().contains("b.txt"));
}

#[test]
fn no_training_crates_in_lockfile() {
    let lock = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/../../Cargo.lock")).unwrap();
    for name in ["tch", "burn-autodiff", "burn-train", "dfdx", "candle-optimisers"] {
        assert!(!lock.contains(&format!("name = \"{name}\"")), "{name} must not be a dependency");
    }
}
