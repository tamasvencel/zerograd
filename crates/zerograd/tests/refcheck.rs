//! The reference check's rules, without running the model.

mod common;

use common::{tiny, write_edit};
use zerograd::refcheck::{compare_rows, load_reference, verdict, PromptCheck};

fn check(max_dlogit: f64, cos: f64, rel: f64) -> PromptCheck {
    PromptCheck { tokens_match: true, top1_match: true, max_dlogit, layers: vec![(15, cos, rel)] }
}

#[test]
fn verdict_accepts_the_measured_t4_numbers() {
    verdict(&[check(0.0072, 0.999998, 5.75e-4)]).unwrap();
}

#[test]
fn verdict_rejects_the_wrong_model() {
    let failures = verdict(&[check(0.0, 1.0, 0.0), check(0.207, 0.997171, 2.3e-2)]).unwrap_err();
    assert_eq!(failures.len(), 3, "{failures:?}");
    assert!(failures.iter().all(|f| f.starts_with("prompt 1:")), "{failures:?}");
}

#[test]
fn verdict_rejects_nan() {
    for c in [check(f64::NAN, 1.0, 0.0), check(0.0, f64::NAN, 0.0), check(0.0, 1.0, f64::NAN)] {
        assert_eq!(verdict(&[c]).unwrap_err().len(), 1);
    }
}

#[test]
fn verdict_rejects_a_token_mismatch() {
    let good = check(0.0, 1.0, 0.0);
    assert!(verdict(&[PromptCheck { tokens_match: false, ..good.clone() }]).is_err());
    assert!(verdict(&[PromptCheck { top1_match: false, ..good }]).is_err());
}

#[test]
fn verdict_rejects_an_empty_comparison() {
    assert!(verdict(&[]).is_err());
    assert!(verdict(&[PromptCheck { layers: vec![], ..check(0.0, 1.0, 0.0) }]).is_err());
}

#[test]
fn compare_rows_matches_hand_values() {
    // Row 1 is identical; row 2 is turned by 90 degrees. ‖Δ‖² = 2, ‖official‖² = 26.
    let (cos, rel) = compare_rows(&[3.0, 4.0, 0.0, 1.0], &[3.0, 4.0, 1.0, 0.0], 2);
    assert_eq!(cos, 0.0);
    assert!((rel - (2.0f64 / 26.0).sqrt()).abs() < 1e-12);
    assert!(compare_rows(&[f32::NAN, 1.0, 1.0, 1.0], &[1.0; 4], 2).0.is_nan());
}

#[test]
fn reference_of_another_model_is_refused() {
    let t = tiny();
    let edit = "parent: base\nauthor: test, effort none\n\nset layers.0.mlp.down_proj[0, 0] = 0.5\nwhy: test\n";
    let release = zerograd::release::apply_edit(&t.ctx, &write_edit(&t, "a", edit)).unwrap();
    let dir = t.ctx.root.join("reference");
    std::fs::create_dir_all(&dir).unwrap();
    let write = |files: serde_json::Value| {
        let meta = serde_json::json!({"model_files": files, "layers": [], "prompts": []});
        std::fs::write(dir.join("ref.json"), meta.to_string()).unwrap();
        let none: [(&str, safetensors::tensor::TensorView); 0] = [];
        std::fs::write(dir.join("ref.safetensors"), safetensors::serialize(none, None).unwrap()).unwrap();
    };
    let refused = |id: &str| format!("{:#}", load_reference(&t.ctx, id, &dir).err().unwrap()).contains("model files");

    write(serde_json::json!(t.ctx.base.files));
    load_reference(&t.ctx, "base", &dir).unwrap();
    assert!(refused(release.id.as_str()));

    write(serde_json::json!(release.model_files));
    load_reference(&t.ctx, release.id.as_str(), &dir).unwrap();
    assert!(refused("base"));

    write(serde_json::json!({"config.json": t.ctx.base.files["config.json"]})); // no weights listed
    assert!(refused("base"));
}

#[cfg(not(feature = "engine"))]
#[test]
fn without_the_engine_the_command_says_so() {
    let mut out = Vec::new();
    let args = ["refcheck", "base", "--reference", "reference/base"].map(String::from);
    assert_eq!(zerograd::cli::run(&tiny().ctx.root, &args, &mut out), 1);
    assert!(String::from_utf8(out).unwrap().contains("build-engine.cmd"));
}
