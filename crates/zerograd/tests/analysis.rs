//! The analysis commands, on hand-made recordings and the tiny model.

mod common;

use common::{cli, full, project, recorded, recorded_at, saved_run, saved_run_of, tiny, write_edit, Tiny};
use zerograd::analysis::compare::{compare, loop_rates, read_answers, AnswerInfo};
use zerograd::analysis::lens::{scores, Vocab};
use zerograd::analysis::mean_diff::{mean_diff, MeanDiff};
use zerograd::analysis::weights::{align, contributions};
use zerograd::edit::{parse_edit, VectorSource};
use zerograd::engine::Point;
use zerograd::fingerprint::Fingerprint;
use zerograd::generate::{open_run, Job, Settings, Stop};
use zerograd::measured::{load_measured, save_measured, save_or_same};
use zerograd::model::ModelBytes;
use zerograd::record::{Recorder, Recording};
use zerograd::stats::bootstrap;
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
        assert!(edit.vectors[0].name.ends_with("_residual_L0"), "{line}");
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

#[test]
fn align_finds_the_matching_column() {
    let t = tiny();
    let model = ModelBytes::open_base(&t.ctx).unwrap();
    let e = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap();
    let column = model.column(e, 3);
    let opposite: Vec<f32> = column.iter().map(|x| -x).collect();
    for (v, sign) in [(column, 1.0), (opposite, -1.0)] {
        let found = align(&model, e, &v, false).unwrap();
        assert_eq!((found.len(), found[0].0), (6, 3));
        assert!((found[0].1 - sign).abs() < 1e-6, "{found:?}");
        assert!((found[0].2 - zerograd::vector::norm(&v)).abs() < 1e-9, "{found:?}");
        assert!(found.windows(2).all(|w| w[0].1.abs() >= w[1].1.abs()));
    }
    let row = model.row(e, 2);
    assert_eq!(align(&model, e, &row, true).unwrap()[0].0, 2);
}

#[test]
fn align_refuses_a_wrong_length() {
    let t = tiny();
    let (code, out) = cli(&t, &["align", "layers.0.mlp.down_proj/row/0", "layers.0.mlp.down_proj"]);
    assert!(code == 1 && out.contains('6') && out.contains('4') && out.contains("--rows"), "{out}");
    let (code, out) = cli(&t, &["align", "layers.0.mlp.down_proj/row/0", "layers.0.mlp.down_proj", "--rows"]);
    assert!(code == 0 && out.contains("1.0000"), "{out}");
}

#[test]
fn contributions_are_activation_times_column() {
    let got = contributions(&[2.0, 1.0], &[0.0, 1.0], &[0.5, -3.0]);
    assert_eq!(got, [(0, 1.0, 0.0), (1, -3.0, -3.0)]);
    // Sorted by how much A and B differ, then by number.
    let order: Vec<usize> = contributions(&[1.0, 0.0, 3.0, 1.0], &[0.0; 4], &[1.0, 1.0, -1.0, 1.0]).iter().map(|c| c.0).collect();
    assert_eq!(order, [2, 0, 3, 1]);
}

const DOWN: &str = "layers.0.mlp.down_proj";

/// A model whose real-sized down_proj has two neurons that write: neuron 0
/// writes 1 everywhere, neuron 1 writes 0.5.
fn wide() -> Tiny {
    let mut down = vec![0.0; 1024 * 3584];
    for row in down.chunks_exact_mut(3584) {
        row[..2].copy_from_slice(&[1.0, 0.5]);
    }
    project(&[(full(DOWN), vec![1024, 3584], down)])
}

/// Label `a` has activations 2 and 4 in neurons 0 and 1, label `b` none. The
/// MLP writes `mlp_out` everywhere under `a`. Also saves a vector of ones, `ones`.
fn neuron_run(t: &Tiny, model: &Fingerprint, layers: u32, mlp_out: f32) -> String {
    let all = (0..layers).flat_map(|l| [Point::Residual, Point::MlpOut, Point::Neurons].map(|p| (p, l)));
    let mut rec = Recorder::new(all.collect(), 0, 1);
    for (label, on) in [("a", 1.0), ("b", 0.0)] {
        rec.begin(vec![label.into()], None);
        let mut neurons = vec![0.0; 3584];
        neurons[..2].copy_from_slice(&[2.0 * on, 4.0 * on]);
        for l in 0..layers {
            // Each layer adds 5 to the residual stream, `mlp_out` of it by its MLP.
            rec.rows(Point::Residual, l, 0, &[on * 5.0 * (l + 1) as f32; 1024]).unwrap();
            rec.rows(Point::MlpOut, l, 0, &[on * mlp_out; 1024]).unwrap();
            rec.rows(Point::Neurons, l, 0, &neurons).unwrap();
        }
    }
    let run = saved_run_of(t, model, "record", true, |p| rec.save(p).unwrap());
    save_measured(&t.ctx.runs_dir(), &run, "ones", &[1.0; 1024]).unwrap();
    run
}

fn contrib(t: &Tiny, run: &str, extra: &[&str]) -> (i32, String) {
    cli(t, &[&["contrib", run, &format!("{run}/ones"), "a", "b"], extra].concat())
}

/// The cells of the table row that starts with `first`.
fn cells<'a>(out: &'a str, first: &str) -> Vec<&'a str> {
    let row = out.lines().map(|l| l.split_whitespace().collect::<Vec<_>>()).find(|c| c.first() == Some(&first));
    row.unwrap_or_else(|| panic!("no row {first} in\n{out}"))
}

#[test]
fn contrib_uses_the_recorded_model() {
    let t = wide();
    // Along ones / 32, a column of ones counts 32: neuron 0 adds 2 * 32, neuron 1 adds 4 * 16.
    let run = neuron_run(&t, &t.ctx.base.id, 1, 4.0);
    let (code, out) = contrib(&t, &run, &["--layer", "0"]);
    assert_eq!(code, 0, "{out}");
    assert_eq!(cells(&out, "0"), ["0", "64.0000", "0.0000", "64.0000"]);
    assert_eq!(cells(&out, "1"), ["1", "64.0000", "0.0000", "64.0000"]);

    let text = format!("parent: base\nauthor: test, effort none\n\nfill {DOWN}[:, 0] = 0.0\nwhy: test\n");
    let release = zerograd::release::apply_edit(&t.ctx, &write_edit(&t, "zero", &text)).unwrap();
    let run = neuron_run(&t, &release.id, 1, 2.0);
    let (code, out) = contrib(&t, &run, &["--layer", "0"]);
    assert_eq!(code, 0, "{out}");
    assert_eq!(cells(&out, "0"), ["0", "0.0000", "0.0000", "0.0000"]);
    assert_eq!(cells(&out, "1"), ["1", "64.0000", "0.0000", "64.0000"]);
    assert!(out.contains("100.0 %"), "{out}");
}

#[test]
fn contrib_notices_when_the_sum_is_wrong() {
    let t = wide();
    let run = neuron_run(&t, &t.ctx.base.id, 1, 3.9); // the weights say 4
    let (code, out) = contrib(&t, &run, &["--layer", "0"]);
    assert!(code == 1 && out.contains("don't add up"), "{out}");
    // A vector that doesn't fit gets no hint about `align`'s --rows.
    let (code, out) = cli(&t, &["contrib", &run, &format!("{DOWN}/row/0"), "a", "b", "--layer", "0"]);
    assert!(code == 1 && out.contains("3584") && out.contains("1024") && !out.contains("--rows"), "{out}");
    let (code, out) = contrib(&t, &run, &["--layer", "0", "--top", "257"]);
    assert!(code == 2 && out.contains("256"), "{out}");
}

#[test]
fn inspect_prints_exact_values() {
    let t = tiny();
    let (code, out) = cli(&t, &["inspect", DOWN, "--rows", "0:2", "--cols", "0:3"]);
    assert_eq!(code, 0, "{out}");
    let value = |k: u32| half::bf16::from_f32(0.01 * k as f32).to_f32().to_string();
    assert_eq!(cells(&out, "0"), ["0".into(), value(1), value(2), value(3)]);
    assert_eq!(cells(&out, "1"), ["1".into(), value(7), value(8), value(9)]);
    let (code, out) = cli(&t, &["inspect", DOWN]);
    assert!(code == 0 && out.contains("[4, 6]") && out.contains("0.0100") && out.contains("0.2402"), "{out}");
    let (code, out) = cli(&t, &["inspect", "layers.0.input_layernorm", "--rows", "1"]);
    assert_eq!((code, cells(&out, "1")), (0, vec!["1", value(2).as_str()]));

    let w = wide();
    for (args, says) in [
        (["--rows", "0:1", "--cols", "0:65"], "64"),
        (["--rows", "0:41", "--cols", "0:1"], "40"),
        (["--rows", "0:1", "--cols", "3584:3585"], "out of range"),
        (["--rows", "2:1", "--cols", "0:1"], "empty"),
    ] {
        let (code, out) = cli(&w, &[&["inspect", DOWN][..], &args].concat());
        assert!(code == 1 && out.contains(says), "{out}");
    }
}

#[test]
fn tables_stay_under_60_lines() {
    let layers: Vec<_> = (0..24).map(|l| (full(&format!("layers.{l}.mlp.down_proj")), vec![4, 6], vec![0.1; 24])).collect();
    let many = project(&layers);
    let run = {
        // Without neurons, the overview needs no real-sized weights.
        let all = (0..24).flat_map(|l| [Point::Residual, Point::MlpOut].map(|p| (p, l)));
        let mut rec = Recorder::new(all.collect(), 0, 1);
        for (label, on) in [("a", 1.0), ("b", 0.0)] {
            rec.begin(vec![label.into()], None);
            for l in 0..24 {
                rec.rows(Point::Residual, l, 0, &[on * 5.0 * (l + 1) as f32; 1024]).unwrap();
                rec.rows(Point::MlpOut, l, 0, &[on * 4.0; 1024]).unwrap();
            }
        }
        let run = saved_run(&many, "record", true, |p| rec.save(p).unwrap());
        save_measured(&many.ctx.runs_dir(), &run, "ones", &[1.0; 1024]).unwrap();
        run
    };
    let (code, overview) = contrib(&many, &run, &["--layer", "0-23"]);
    assert_eq!(code, 0, "{overview}");
    // residual, mixer and MLP: 5 per layer in total, 4 by the MLP, times 32.
    assert_eq!(cells(&overview, "0"), ["0", "160.000", "-", "128.000"]);
    assert_eq!(cells(&overview, "3"), ["3", "640.000", "32.000", "128.000"]);

    let w = wide();
    let run = neuron_run(&w, &w.ctx.base.id, 1, 4.0);
    let ones = format!("{run}/ones");
    let outputs = [
        (0, overview),
        contrib(&w, &run, &["--layer", "0", "--top", "256"]),
        cli(&w, &["align", &ones, DOWN, "--top", "40"]),
        cli(&w, &["inspect", DOWN, "--rows", "0:40", "--cols", "0:1"]),
        cli(&w, &["mean-diff", &run, "a", "b", "--at", "residual", "--layer", "0"]),
    ];
    for (code, out) in outputs {
        assert_eq!(code, 0, "{out}");
        assert!(out.lines().count() <= 60, "{} lines:\n{out}", out.lines().count());
    }
}

/// Three words of two numbers each, a final norm, and a matrix to take vectors from.
fn words() -> Tiny {
    let t = project(&[
        (full("embed_tokens"), vec![4, 2], vec![1.0, 0.0, 0.0, 1.0, -1.0, -2.0, 100.0, 100.0]),
        (full("norm"), vec![2], vec![1.0, 3.0]),
        (full(DOWN), vec![2, 1], vec![3.0, 4.0]),
    ]);
    let base = t.ctx.root.join(&t.ctx.base.dir);
    std::fs::write(base.join("vocab.json"), r#"{"Ġcat": 0, "Ċ": 1}"#).unwrap();
    std::fs::write(base.join("tokenizer.json"), r#"{"added_tokens": [{"id": 2, "content": "<|end|>"}]}"#).unwrap();
    t
}

#[test]
fn lens_multiplies_by_norm_and_embedding() {
    let t = words();
    let model = ModelBytes::open_base(&t.ctx).unwrap();
    // [3, 4] has length 5, and the norm multiplies by 1 + [1, 3]: [0.6 * 2, 0.8 * 4] = [1.2, 3.2].
    let got = scores(&model, &t.ctx.inventory, &[3.0, 4.0]).unwrap();
    for (a, b) in got.iter().zip([1.2, 3.2, -7.6, 440.0]) {
        assert!((a - b).abs() < 1e-4, "{got:?}");
    }
    assert_eq!(got.len(), 4);
    let e = format!("{:#}", scores(&model, &t.ctx.inventory, &[1.0; 3]).unwrap_err());
    assert!(e.contains('3') && e.contains('2'), "{e}");
    assert!(scores(&model, &t.ctx.inventory, &[0.0; 2]).is_err());
}

#[test]
fn lens_lists_words_but_not_empty_rows() {
    let t = words();
    let (code, out) = cli(&t, &["lens", &format!("{DOWN}/col/0"), "--top", "3"]);
    assert_eq!(code, 0, "{out}");
    let rows: Vec<&str> = out.lines().filter(|l| l.starts_with('"')).collect();
    // Row 3 has the highest score but no word. Mean -1.0667 and spread 4.6950 are over the other three.
    assert_eq!(rows.len(), 3, "{out}");
    assert!(rows[0].starts_with(r#""\n""#) && rows[0].contains("0.91") && rows[0].contains(r#""<|end|>""#), "{out}");
    assert!(rows[0].contains("-1.39") && rows[1].starts_with(r#"" cat""#), "{out}");
}

#[test]
fn tokens_decode() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("vocab.json"), r#"{"Ġcat": 0, "Ċ": 1, "Ã©": 2, "Ã": 3, "a": 4}"#).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), r#"{"added_tokens": [{"id": 6, "content": "<é>"}]}"#).unwrap();
    let v = Vocab::load(dir.path()).unwrap();
    let text = |id| v.text(id);
    assert_eq!(text(0).as_deref(), Some(" cat"));
    assert_eq!(text(1).as_deref(), Some("\n"));
    assert_eq!(text(2).as_deref(), Some("é"));
    assert_eq!(text(3).as_deref(), Some("\\xC3")); // half a character
    assert_eq!(text(4).as_deref(), Some("a"));
    assert_eq!(text(6).as_deref(), Some("<é>"));
    assert_eq!((text(5), text(7)), (None, None));
}

#[test]
fn bootstrap_is_repeatable_and_sensible() {
    let values: Vec<f64> = (0..100).map(|i| f64::from(i % 2)).collect();
    let run = |seed| bootstrap(100, seed, &mut |pick| pick.iter().map(|&i| values[i]).sum::<f64>() / 100.0);
    let (low, high) = run(1);
    assert_eq!((low, high), run(1));
    assert!(low < 0.5 && 0.5 < high && (0.17..=0.22).contains(&(high - low)), "{low} {high}");
}

fn info(id: &str, sample: u32, stop: Stop) -> AnswerInfo {
    AnswerInfo { id: id.into(), sample, stop, tokens: 10 }
}

#[test]
fn loop_rate_averages_within_problems() {
    let answers =
        [info("1", 0, Stop::Limit), info("2", 0, Stop::Cut), info("1", 1, Stop::Finished), info("2", 1, Stop::Limit)];
    assert_eq!(loop_rates(&answers), [0.5, 1.0]); // 0.75 on average
}

/// A finished generation run: one answer per entry of `stops`, all problems
/// different. `questions` is how many it was asked.
fn answer_run(t: &Tiny, stops: &[&str], questions: usize, max_tokens: u32, problems: &str) -> String {
    // Through the real code, so the settings have the names that real runs use.
    let job = Job {
        release: t.ctx.base.id.clone(),
        format: zerograd::gguf::Format::F32,
        settings: Settings { max_tokens, samples: 1, ..Settings::default() },
        parallel: 2,
        problems: Fingerprint::of_bytes(problems.as_bytes()),
        questions,
    };
    let (record, dir) = open_run(&t.ctx, &job, None).unwrap();
    let lines = stops.iter().enumerate().map(|(i, stop)| {
        let tokens = vec![7; if *stop == "finished" { 100 } else { 300 }];
        let answer = serde_json::json!({
            "id": format!("p{i}"), "sample": 0, "seed": 1, "tokens": tokens, "text": "canary", "stop": stop, "seconds": 1.5,
        });
        format!("{answer}\n")
    });
    std::fs::write(dir.join("answers.jsonl"), lines.collect::<String>()).unwrap();
    zerograd::run::finish(&dir, record).unwrap().id
}

#[test]
fn compare_is_paired() {
    let t = tiny();
    let a = answer_run(&t, &["limit"; 4], 4, 300, "x");
    let b = answer_run(&t, &["limit", "finished", "cut", "limit"], 4, 300, "x");
    let c = compare(&t.ctx, &a, &b).unwrap();
    assert_eq!((c.a.rate.value, c.b.rate.value, c.difference.value), (1.0, 0.75, -0.25));
    assert!(c.difference.low <= -0.25 && c.difference.high >= -0.25);
    assert_eq!((c.a.finished, c.a.finished_length, c.b.finished, c.b.finished_length), (0, None, 1, Some(100.0)));

    let again = answer_run(&t, &["limit", "finished", "cut", "limit"], 4, 300, "x");
    let same = compare(&t.ctx, &b, &again).unwrap().difference;
    assert_eq!((same.value, same.low, same.high), (0.0, 0.0, 0.0));
    let e = compare(&t.ctx, &b, &b).err().unwrap().to_string();
    assert!(e.contains("two different"), "{e}");

    let (code, out) = cli(&t, &["compare", &a, &b]);
    assert!(code == 0 && out.contains("-25.0 %") && out.contains("100.0 %"), "{out}");
    assert!(out.contains("no answer of A finished") && !out.contains("answer of B finished,"), "{out}");
    assert!(!out.contains("canary"), "{out}");
}

#[test]
fn compare_refuses_different_settings() {
    let t = tiny();
    let a = answer_run(&t, &["limit"; 4], 4, 300, "x");
    let error = |other: &str| format!("{:#}", compare(&t.ctx, &a, other).err().unwrap());
    let e = error(&answer_run(&t, &["limit"; 4], 4, 500, "x"));
    assert!(e.contains("max-tokens") && e.contains("300") && e.contains("500"), "{e}");
    let e = error(&answer_run(&t, &["limit"; 4], 4, 300, "y"));
    assert!(e.contains("problems"), "{e}");
    let rec = recorded(PLAIN);
    let e = error(&saved_run(&t, "record", true, |p| rec.save(p).unwrap()));
    assert!(e.contains("record"), "{e}");
}

#[test]
fn compare_refuses_incomplete_or_changed_runs() {
    let t = tiny();
    let a = answer_run(&t, &["finished", "limit", "limit", "limit"], 4, 300, "x");
    // The slow answers are the ones that go missing, so the rate would look too good.
    let part = answer_run(&t, &["finished"], 4, 300, "x");
    assert_eq!(read_answers::<AnswerInfo>(&t.ctx, &part).unwrap().missing, 3);
    let e = format!("{:#}", compare(&t.ctx, &a, &part).err().unwrap());
    assert!(e.contains("3 of 4") && e.contains("--resume"), "{e}");
    std::fs::write(t.ctx.runs_dir().join(&a).join("answers.jsonl"), "").unwrap();
    assert!(format!("{:#}", read_answers::<AnswerInfo>(&t.ctx, &a).err().unwrap()).contains("changed"));
}

#[test]
fn brief_survives_empty_and_broken_projects() {
    let t = tiny();
    let (code, out) = cli(&t, &["brief"]);
    assert!(code == 0 && out.contains("0 of 50 used") && out.contains("none"), "{out}");

    let good = answer_run(&t, &["limit", "finished"], 2, 300, "x");
    let part = answer_run(&t, &["finished"], 4, 300, "x");
    let going = saved_run(&t, "record", false, |_| {});
    std::fs::create_dir_all(t.ctx.runs_dir().join("20990101-broken")).unwrap();
    std::fs::write(t.ctx.runs_dir().join("20990101-broken/run.json"), "{").unwrap();
    std::fs::create_dir_all(t.ctx.releases_dir().join("0123456789ab")).unwrap();
    std::fs::create_dir_all(t.ctx.root.join("logs")).unwrap();
    std::fs::write(t.ctx.root.join("logs/exposure.jsonl"), "damaged\n").unwrap();
    let (code, out) = cli(&t, &["brief"]);
    assert_eq!(code, 0, "{out}");
    let line = |name: &str| out.lines().find(|l| l.contains(&format!("{name}: "))).unwrap_or_else(|| panic!("{name}:\n{out}"));
    assert!(line(&good).contains("50.0 %") && line(&good).contains("limit 300 tokens"), "{out}");
    assert!(line(&part).contains("3 of 4 answers missing") && !line(&part).contains('%'), "{out}");
    assert!(line(&going).contains("not finished"), "{out}");
    assert!(line("20990101-broken").contains("run.json"), "{out}");
    assert!(line("0123456789ab").contains("release.json"), "{out}");
    assert!(line("practice runs").contains("line 1"), "{out}");
}

#[test]
fn brief_is_short_and_shows_no_answers() {
    let t = tiny();
    let runs: Vec<String> = (0..100).map(|_| answer_run(&t, &["limit", "finished"], 2, 300, "x")).collect();
    let mut last = None;
    for (i, run) in runs.iter().enumerate() {
        last = Some(save_measured(&t.ctx.runs_dir(), run, &format!("v{i}"), &[1.0 + i as f32; 4]).unwrap());
        let text = format!("parent: base\nauthor: test, effort none\n\nset {DOWN}[{}, {}] = {}\nwhy: test\n", i % 4, i % 6, i + 1);
        zerograd::release::apply_edit(&t.ctx, &write_edit(&t, "e", &text)).unwrap();
    }
    let (code, out) = cli(&t, &["brief"]);
    assert_eq!(code, 0, "{out}");
    assert!(out.lines().count() <= 60, "{} lines", out.lines().count());
    assert!(!out.contains("canary") && out.matches("and 92 older").count() == 3, "{out}");
    assert!(out.contains(last.unwrap().as_str()), "the newest vector, with its full fingerprint:\n{out}");
}

#[test]
fn author_sees_only_own_recordings() {
    let t = tiny();
    let run = recording(&t, PLAIN);
    let diff = ["mean-diff", &run, "a", "b", "--at", "residual", "--layer", "0"];
    let vector = format!("{run}/a_minus_b.residual.L0");
    let line = cli(&t, &diff).1.lines().last().unwrap().to_string();
    let file = t.ctx.root.join("p.md");
    std::fs::write(&file, "nothing").unwrap();
    zerograd::author::turn_on(&t.ctx.root, Some(&file)).unwrap();
    let target = "layers.0.mlp.down_proj/col/0";
    write_edit(&t, "own", &format!("parent: base\nauthor: test, effort none\n\n{line}\nwhy: test\n\nset {DOWN}[0, 0] = 1.0\nwhy: test\n"));
    let commands = [diff.as_slice(), &["similar", &vector, target], &["lens", &vector], &["check", "edits/own.zg"]];
    for command in commands {
        let (code, out) = cli(&t, command);
        assert!(code == 1 && out.contains("owner"), "{command:?}: {out}");
    }
    assert!(!cli(&t, &["brief"]).1.contains("a_minus_b"));
    zerograd::author::reserve(&t.ctx.root, &run, 0, 4, &["record".into()]).unwrap();
    assert_eq!(cli(&t, &diff).0, 0);
    assert!(cli(&t, &["brief"]).1.contains("a_minus_b"));
    let out = cli(&t, &["check", "edits/own.zg"]).1;
    assert!(!out.contains("owner"), "{out}");
}

#[test]
fn the_best_of_many_by_chance() {
    use zerograd::analysis::weights::best_by_chance;
    // The largest of 3,584 normal numbers, in either direction, is 3.8 on average.
    let x = best_by_chance(3584, 1024) * 32.0;
    assert!((3.6..4.0).contains(&x), "{x}");
    assert!(best_by_chance(1, 4) <= 1.0);
}
