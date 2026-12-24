//! Tests on the real model. They need the `engine` feature, the model files and
//! reference/: run them with `build-engine.cmd test`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use zerograd::context::Context;
use zerograd::engine::{Engine, Point, LAYERS};
use zerograd::gguf::{ensure, Format};
use zerograd::refcheck::{check, verdict};

const EDITED: &str = "16fe4690ef1b"; // edits/s4-roundtrip.zg

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
#[ignore = "needs the real model"]
fn base_and_edited_model_pass_refcheck() {
    let ctx = Context::open(&root()).unwrap();
    for (id, reference) in [("base", "reference/base"), (EDITED, "reference/s4")] {
        let checks = check(&ctx, id, &root().join(reference)).unwrap();
        assert_eq!(checks.len(), 20);
        verdict(&checks).unwrap_or_else(|f| panic!("{id}: {f:#?}"));
    }
}

#[test]
#[ignore = "needs the real model"]
fn wrong_reference_is_refused() {
    let ctx = Context::open(&root()).unwrap();
    let e = format!("{:#}", check(&ctx, EDITED, &root().join("reference/base")).unwrap_err());
    assert!(e.contains("model files"), "{e}");
}

#[test]
#[ignore = "needs the real model"]
fn every_layer_and_point_can_be_captured() {
    let ctx = Context::open(&root()).unwrap();
    let engine = Engine::load(&ensure(&ctx, "base", Format::F32).unwrap()).unwrap();
    let ids = engine.tokenize("The lighthouse keeper wrote in his log every single morning.").unwrap();
    assert!(ids.len() >= 10);
    let points = [Point::Residual, Point::MlpOut, Point::Neurons];
    let capture: Vec<_> = (0..LAYERS).flat_map(|l| points.map(|p| (p, l))).collect();
    let mut got: BTreeMap<(Point, u32), Vec<f32>> = BTreeMap::new();
    engine
        .read(&ids, &capture, &mut |p, l, first, rows| {
            let all = got.entry((p, l)).or_default();
            assert_eq!(all.len(), first * p.width());
            all.extend_from_slice(rows);
            Ok(())
        })
        .unwrap();
    assert_eq!(got.len(), 72);
    for ((p, l), rows) in &got {
        assert_eq!(rows.len(), ids.len() * p.width(), "{p:?} {l}");
        assert!(rows.iter().all(|x| x.is_finite()) && rows.iter().any(|x| *x != 0.0), "{p:?} {l}");
    }
    // The MLP's output must be down_proj times its neurons: proof that the names mean what we think.
    let bytes = zerograd::model::ModelBytes::open_base(&ctx).unwrap();
    for l in [0, 3, 15, 23] {
        let weights = ctx.inventory.resolve(&format!("layers.{l}.mlp.down_proj")).unwrap();
        let neurons = &got[&(Point::Neurons, l)][..3584];
        let official: Vec<f32> = (0..1024u64)
            .map(|r| (0..3584u64).map(|c| bytes.get_f32(weights, r * 3584 + c) as f64 * neurons[c as usize] as f64).sum::<f64>() as f32)
            .collect();
        let (cos, rel) = zerograd::refcheck::compare_rows(&got[&(Point::MlpOut, l)][..1024], &official, 1024);
        assert!(cos > 0.99999 && rel < 2e-3, "layer {l}: {cos} {rel}");
    }
    assert!(engine.read(&[], &[], &mut |_, _, _, _| Ok(())).is_err());
    assert!(engine.read(&[-1], &[], &mut |_, _, _, _| Ok(())).is_err());
}

#[test]
#[ignore = "needs the real model"]
fn reading_in_chunks_changes_nothing() {
    let ctx = Context::open(&root()).unwrap();
    let engine = Engine::load(&ensure(&ctx, "base", Format::F32).unwrap()).unwrap();
    let ids = engine.tokenize(&"The lighthouse keeper wrote in his log, then counted 17 ships. ".repeat(20)).unwrap();
    assert!((250..=512).contains(&ids.len()), "{}", ids.len());
    // Capturing everything allows only 124 tokens at a time; one value allows them all.
    let everything: Vec<_> =
        (0..LAYERS).flat_map(|l| [Point::Residual, Point::MlpOut, Point::Neurons].map(|p| (p, l))).collect();
    let read = |capture: &[(Point, u32)]| {
        let (mut rows15, mut calls) = (Vec::new(), 0);
        let logits = engine
            .read(&ids, capture, &mut |p, l, first, rows| {
                if (p, l) == (Point::Residual, 15) {
                    assert_eq!(rows15.len(), first * 1024);
                    rows15.extend_from_slice(rows);
                    calls += 1;
                }
                Ok(())
            })
            .unwrap();
        (logits, rows15, calls)
    };
    let (whole, chunked) = (read(&[(Point::Residual, 15)]), read(&everything));
    assert_eq!(whole.2, 1);
    assert!(chunked.2 >= 3);
    let (cos, rel) = zerograd::refcheck::compare_rows(&chunked.1, &whole.1, 1024);
    let dlogit = whole.0.iter().zip(&chunked.0).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    println!("chunked against whole: cosine {cos:.7}, relative error {rel:.1e}, logits {dlogit:.4}");
    assert!(cos >= 0.99999 && rel <= 2e-3 && dlogit <= 0.02, "{cos} {rel} {dlogit}");
}

#[test]
#[ignore = "needs the real model"]
fn recorded_mean_matches_the_official_code() {
    use zerograd::record::{read_all, Recorder, Tokenized};
    let ctx = Context::open(&root()).unwrap();
    let official = zerograd::refcheck::load_reference(&ctx, "base", &root().join("reference/base")).unwrap();
    let engine = Engine::load(&ensure(&ctx, "base", Format::F32).unwrap()).unwrap();
    let texts: Vec<_> = official
        .iter()
        .map(|p| Tokenized { ids: p.ids.clone(), labels: vec!["all".to_string(); p.ids.len()], group: None })
        .collect();
    let tokens: usize = texts.iter().map(|t| t.ids.len()).sum();
    let mut rec = Recorder::new([3, 15, 19].map(|l| (Point::Residual, l)).to_vec(), 0, 1);
    read_all(&engine, &texts, &mut rec).unwrap();
    for l in [3, 15, 19] {
        let s = rec.sums("all", Point::Residual, l).unwrap();
        assert_eq!(s.count as usize, tokens);
        let ours: Vec<f32> = s.sum.iter().map(|x| (x / tokens as f64) as f32).collect();
        let mut sum = vec![0.0f64; 1024];
        for row in official.iter().flat_map(|p| p.layers[&l].chunks_exact(1024)) {
            sum.iter_mut().zip(row).for_each(|(s, &x)| *s += x as f64);
        }
        let theirs: Vec<f32> = sum.iter().map(|x| (x / tokens as f64) as f32).collect();
        let (cos, rel) = zerograd::refcheck::compare_rows(&ours, &theirs, 1024);
        println!("layer {l}: mean over {tokens} positions, cosine {cos:.7}, relative error {rel:.1e}");
        assert!(rel <= 2e-3, "layer {l}: {rel}");
    }
}

#[test]
#[ignore = "needs the real model"]
fn neuron_contributions_add_up() {
    use zerograd::analysis::weights::{contrib, overview};
    use zerograd::model::ModelBytes;
    use zerograd::record::{read_all, Recorder, Recording, Tokenized};
    let real = Context::open(&root()).unwrap();
    let engine = Engine::load(&ensure(&real, "base", Format::F32).unwrap()).unwrap();
    let model = ModelBytes::open_base(&real).unwrap();
    // The run goes into a temporary project, so the real one stays clean.
    let tmp = tempfile::tempdir().unwrap();
    let mut ctx = Context::open(&root()).unwrap();
    ctx.root = tmp.path().to_path_buf();

    let all = [14, 15].into_iter().flat_map(|l| [Point::Residual, Point::MlpOut, Point::Neurons].map(|p| (p, l)));
    let mut rec = Recorder::new(all.collect(), 0, 1);
    let texts = [("english", "The bread is on the table next to the window."), ("french", "Le pain est sur la table près de la fenêtre.")];
    let texts = texts.map(|(label, text)| {
        let ids = engine.tokenize(text).unwrap();
        Tokenized { labels: vec![label.to_string(); ids.len()], ids, group: None }
    });
    read_all(&engine, &texts, &mut rec).unwrap();
    let id = &ctx.base.id;
    let (run, dir) =
        zerograd::run::create(&ctx, "record", id, Format::F32, serde_json::json!({}), Default::default()).unwrap();
    rec.save(&dir.join("record.safetensors")).unwrap();
    let run = zerograd::run::finish(&dir, run).unwrap();

    let r = Recording::open(&ctx, &run.id).unwrap();
    let v = zerograd::analysis::mean_diff::mean_diff(&r, "french", "english", Point::Residual, 15).unwrap().vector;
    let c = contrib(&r, &model, &ctx.inventory, &v, "french", "english", 15).unwrap();
    println!("largest error of a sum: {:.1e} of the MLP's output", c.error.unwrap());
    assert!(c.error.unwrap() <= 1e-3);
    let o = overview(&r, &model, &ctx.inventory, &v, "french", "english", &[14, 15]).unwrap();
    let total = o[0].residual.unwrap() + o[1].mixer.unwrap() + o[1].mlp.unwrap();
    assert!((total - o[1].residual.unwrap()).abs() < 1e-6);
    assert!((o[1].residual.unwrap() - zerograd::vector::norm(&v)).abs() < 1e-3);
}

#[test]
#[ignore = "needs the real model"]
fn lens_formula_gives_the_real_logits() {
    use zerograd::analysis::lens::final_logits;
    let ctx = Context::open(&root()).unwrap();
    let engine = Engine::load(&ensure(&ctx, "base", Format::F32).unwrap()).unwrap();
    let model = zerograd::model::ModelBytes::open_base(&ctx).unwrap();
    let ids = engine.tokenize("The lighthouse keeper wrote in his log every single").unwrap();
    let mut last = Vec::new();
    let logits = engine
        .read(&ids, &[(Point::Residual, LAYERS - 1)], &mut |_, _, _, rows| {
            last = rows[rows.len() - 1024..].to_vec();
            Ok(())
        })
        .unwrap();
    let ours = final_logits(&model, &ctx.inventory, &last, 1e-6).unwrap();
    assert_eq!(ours.len(), logits.len());
    let error = ours.iter().zip(&logits).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    println!("largest logit difference: {error:.6} over {} tokens", ours.len());
    assert!(error <= 0.02);
}
