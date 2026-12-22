//! The analysis commands, on hand-made recordings and the tiny model.

mod common;

use common::{cli, recorded, recorded_at, saved_run, tiny, Tiny};
use zerograd::analysis::mean_diff::{mean_diff, MeanDiff};
use zerograd::edit::{parse_edit, VectorSource};
use zerograd::engine::Point;
use zerograd::measured::{load_measured, save_or_same};
use zerograd::model::ModelBytes;
use zerograd::record::Recording;
use zerograd::vector::{cosine, VectorRef};

type Texts<'a> = &'a [&'a [(&'a str, f32)]];

fn recording(t: &Tiny, texts: Texts) -> String {
    let rec = recorded(texts);
    saved_run(t, "record", true, |p| rec.save(p).unwrap())
}

fn diff(t: &Tiny, texts: Texts) -> MeanDiff {
    let r = Recording::open(&t.ctx, &recording(t, texts)).unwrap();
    mean_diff(&r, "a", "b", Point::Residual, 0).unwrap()
}

/// Two texts per label; a - b is 3 everywhere.
const PLAIN: Texts = &[&[("a", 3.0)], &[("b", 1.0)], &[("a", 5.0)], &[("b", 1.0)]];

#[test]
fn mean_diff_is_a_minus_b() {
    let d = diff(&tiny(), PLAIN);
    assert_eq!(d.vector, vec![3.0; 1024]);
    assert!((d.size - 96.0).abs() < 1e-9, "{}", d.size); // 3 * sqrt(1024)
    assert!((d.vs_spread - 3.0 / 0.5f64.sqrt()).abs() < 1e-9, "{}", d.vs_spread);
}

#[test]
fn halves_agree_or_disagree() {
    let t = tiny();
    assert!((diff(&t, PLAIN).halves.unwrap() - 1.0).abs() < 1e-9);
    // First halves: 5 - 1 = 4. Second halves: 1 - 3 = -2.
    let d = diff(&t, &[&[("a", 5.0)], &[("b", 1.0)], &[("a", 1.0)], &[("b", 3.0)]]);
    assert!((d.halves.unwrap() + 1.0).abs() < 1e-9);
}

#[test]
fn one_text_gives_no_consistency() {
    let t = tiny();
    let texts: Texts = &[&[("a", 1.0), ("a", 3.0)], &[("b", 0.0)], &[("b", 0.0)]];
    assert_eq!(diff(&t, texts).halves, None);
    let run = recording(&t, texts);
    let (code, out) = cli(&t, &["mean-diff", &run, "a", "b", "--at", "residual", "--layer", "0"]);
    assert_eq!(code, 0, "{out}");
    let row = out.lines().find(|l| l.trim_start().starts_with("0 ")).unwrap();
    assert!(row.ends_with(" -"), "{out}");
}

#[test]
fn printed_vector_line_works_in_an_edit() {
    let t = tiny();
    let rec = recorded(&[&[("a.x-1", 3.0)], &[("9b", 1.0)]]);
    let run = saved_run(&t, "record", true, |p| rec.save(p).unwrap());
    for (a, b) in [("a.x-1", "9b"), ("9b", "a.x-1")] {
        let (code, out) = cli(&t, &["mean-diff", &run, a, b, "--at", "residual", "--layer", "0"]);
        assert_eq!(code, 0, "{out}");
        let line = out.lines().last().unwrap();
        let edit = parse_edit(&format!("parent: base\nauthor: test, effort none\n\n{line}\nwhy: test\n")).unwrap();
        let VectorSource::Measured { reference, fingerprint } = &edit.vectors[0].source else { panic!("{line}") };
        assert_eq!(*reference, format!("{run}/{a}_minus_{b}.residual.L0"));
        let sign = if a == "9b" { -2.0 } else { 2.0 };
        assert_eq!(load_measured(&t.ctx.runs_dir(), reference, fingerprint).unwrap(), vec![sign; 1024]);
    }
}

#[test]
fn running_mean_diff_twice_is_fine() {
    let t = tiny();
    let run = recording(&t, PLAIN);
    let args = ["mean-diff", &run, "a", "b", "--at", "residual", "--layer", "0"];
    let (first, second) = (cli(&t, &args), cli(&t, &args));
    assert_eq!((first.0, &first.1), (0, &second.1));

    let name = "a_minus_b.residual.L0";
    let e = save_or_same(&t.ctx.runs_dir(), &run, name, &[1.0; 1024]).unwrap_err();
    assert!(format!("{e:#}").contains("other numbers"), "{e:#}");
}

#[test]
fn a_range_of_layers_saves_nothing() {
    let t = tiny();
    let rec = recorded_at(&[0, 1, 2], PLAIN);
    let run = saved_run(&t, "record", true, |p| rec.save(p).unwrap());
    let (code, out) = cli(&t, &["mean-diff", &run, "a", "b", "--at", "residual", "--layer", "0-2"]);
    assert_eq!(code, 0, "{out}");
    for layer in ["0", "1", "2"] {
        assert!(out.lines().any(|l| l.split_whitespace().next() == Some(layer) && l.contains("96.0")), "{out}");
    }
    assert!(!out.contains("measured"), "{out}");
    assert!(!t.ctx.runs_dir().join(&run).join("vectors").exists());

    let (code, out) = cli(&t, &["mean-diff", &run, "a", "b", "--at", "residual", "--layer", "0-3"]);
    assert!(code == 1 && out.contains("layer 3"), "{out}");
}

#[test]
fn useless_differences_are_refused() {
    let t = tiny();
    let run = recording(&t, &[&[("a", 2.0)], &[("b", 2.0)]]);
    let (code, out) = cli(&t, &["mean-diff", &run, "a", "b", "--at", "residual", "--layer", "0"]);
    assert!(code == 1 && out.contains("no difference"), "{out}");
    let (code, out) = cli(&t, &["mean-diff", &run, "a", "a", "--at", "residual", "--layer", "0"]);
    assert!(code == 1 && out.contains("same label"), "{out}");
}

#[test]
fn vector_names_parse() {
    assert_eq!(VectorRef::parse("run-1/x.L15").unwrap(), VectorRef::Measured("run-1/x.L15".into()));
    let tensor = "layers.0.mlp.down_proj".to_string();
    let (col, row) = (format!("{tensor}/col/3"), format!("{tensor}/row/2"));
    assert_eq!(VectorRef::parse(&col).unwrap(), VectorRef::Column { tensor: tensor.clone(), index: 3 });
    assert_eq!(VectorRef::parse(&row).unwrap(), VectorRef::Row { tensor, index: 2 });
    for bad in ["a/b/c", "x/col/-1", "x/col/+1", "../a/b", "a", "", "a/b/col/1"] {
        assert!(VectorRef::parse(bad).is_err(), "{bad}");
    }

    let t = tiny();
    let model = ModelBytes::open_base(&t.ctx).unwrap();
    let load = |s: &str| VectorRef::parse(s).unwrap().load(&t.ctx, &model);
    let near = |v: Vec<f32>, hand: &[f32]| v.len() == hand.len() && v.iter().zip(hand).all(|(a, b)| (a - b).abs() < 1e-3);
    // down_proj is 4 x 6 and element k is 0.01 * (k + 1).
    assert!(near(load(&col).unwrap(), &[0.04, 0.10, 0.16, 0.22]));
    assert!(near(load(&row).unwrap(), &[0.13, 0.14, 0.15, 0.16, 0.17, 0.18]));
    for (bad, says) in [
        ("layers.0.mlp.down_proj/col/6", "0 to 5"),
        ("layers.0.input_layernorm/row/0", "two dimensions"),
        ("nothing/row/0", "unknown tensor"),
    ] {
        let e = format!("{:#}", load(bad).unwrap_err());
        assert!(e.contains(says), "{e}");
    }
}

#[test]
fn similar_checks_lengths() {
    assert!((cosine(&[3.0, 4.0], &[3.0, 4.0]).unwrap() - 1.0).abs() < 1e-9);
    assert!((cosine(&[1.0, 0.0], &[-2.0, 0.0]).unwrap() + 1.0).abs() < 1e-9);
    let e = cosine(&[1.0; 1024], &[1.0; 3584]).unwrap_err().to_string();
    assert!(e.contains("1024") && e.contains("3584"), "{e}");
    assert!(cosine(&[0.0; 4], &[1.0; 4]).is_err());

    let t = tiny();
    let (code, out) = cli(&t, &["similar", "layers.0.mlp.down_proj/col/3", "layers.0.mlp.down_proj/col/3"]);
    assert!(code == 0 && out.contains("1.0000") && out.contains("0.5000"), "{out}"); // chance for 4 numbers
    let (code, out) = cli(&t, &["similar", "layers.0.mlp.down_proj/col/3", "layers.0.mlp.down_proj/row/0"]);
    assert!(code == 1 && out.contains('4') && out.contains('6'), "{out}");
}
