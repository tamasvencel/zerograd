//! The recorder, without a model: rows are made up by hand.

mod common;

use common::{recorded, rows, saved_run, tiny};
use zerograd::engine::Point;
use zerograd::record::{parse_layers, parse_texts, prepare, Recorder, Recording, Sums};

#[test]
fn sums_match_hand_values() {
    let mut s = Sums::default();
    s.add(&[1.0, 2.0]);
    s.add(&[3.0, 4.0]);
    assert_eq!(s, Sums { count: 2, sum: vec![4.0, 6.0], sum_sq: vec![10.0, 20.0] });
}

#[test]
fn span_label_replaces_text_label() {
    let line = r#"{"id":"a","ids":[1,2,3,4,5],"label":"finished","spans":[{"start":1,"end":3,"label":"loop"}]}"#;
    let text = &parse_texts(line).unwrap()[0];
    let labels = text.labels(5).unwrap();
    assert_eq!(labels, ["finished", "loop", "loop", "finished", "finished"]);

    let mut rec = Recorder::new(vec![(Point::Residual, 15)], 0, 1);
    rec.begin(labels, None);
    rec.rows(Point::Residual, 15, 0, &rows(0..5, |p| p as f32)).unwrap();
    assert_eq!(rec.counts()["finished"], 3);
    assert_eq!(rec.counts()["loop"], 2);
    let (f, l) = (rec.sums("finished", Point::Residual, 15).unwrap(), rec.sums("loop", Point::Residual, 15).unwrap());
    assert_eq!((f.count, f.sum[0], f.sum_sq[0]), (3, 7.0, 25.0)); // positions 0, 3, 4
    assert_eq!((l.count, l.sum[1023], l.sum_sq[1023]), (2, 3.0, 5.0)); // positions 1, 2
    assert!(rec.sums("loop", Point::Residual, 3).is_none());
}

#[test]
fn rows_can_arrive_in_chunks() {
    let value = |p: usize| 0.1 * p as f32 - 0.17;
    let mut whole = Recorder::new(vec![(Point::Residual, 0)], 0, 1);
    whole.begin(vec!["a".into(); 5], None);
    whole.rows(Point::Residual, 0, 0, &rows(0..5, value)).unwrap();
    let mut parts = Recorder::new(vec![(Point::Residual, 0)], 0, 1);
    parts.begin(vec!["a".into(); 5], None);
    parts.rows(Point::Residual, 0, 0, &rows(0..2, value)).unwrap();
    parts.rows(Point::Residual, 0, 2, &rows(2..5, value)).unwrap();
    assert_eq!(whole.sums("a", Point::Residual, 0), parts.sums("a", Point::Residual, 0));
    // Rows past the end, of an unrecorded point, or of the wrong width are refused.
    assert!(parts.rows(Point::Residual, 0, 4, &rows(0..2, value)).is_err());
    assert!(parts.rows(Point::MlpOut, 0, 0, &rows(0..1, value)).is_err());
    assert!(parts.rows(Point::Residual, 0, 0, &[1.0; 100]).is_err());
}

#[test]
fn sample_is_repeatable_uniform_and_aligned() {
    let positions = |seed: u64| {
        let mut rec = Recorder::new(vec![(Point::Residual, 0)], 100, seed);
        rec.begin(vec!["a".into(); 600], None);
        rec.begin(vec!["a".into(); 400], None); // two texts, 1,000 positions
        rec.sample_positions("a").iter().map(|&(t, p)| (t * 600 + p) as usize).collect::<Vec<_>>()
    };
    assert_eq!(positions(7), positions(7));
    assert_ne!(positions(7), positions(8));
    let mut picked = vec![0; 1000];
    for seed in 0..200 {
        let p = positions(seed);
        assert_eq!(p.len(), 100);
        for i in p {
            picked[i] += 1;
        }
    }
    // Expected 20 each; 4 and 45 are far outside chance.
    let (lo, hi) = (picked.iter().min().unwrap(), picked.iter().max().unwrap());
    assert!(*lo >= 4 && *hi <= 45, "picked between {lo} and {hi} times");

    // Both layers keep the rows of exactly the sampled positions.
    let mut rec = Recorder::new(vec![(Point::Residual, 0), (Point::Residual, 1)], 100, 3);
    rec.begin(vec!["a".into(); 1000], None);
    for layer in [0, 1] {
        rec.rows(Point::Residual, layer, 0, &rows(0..1000, |p| p as f32)).unwrap();
    }
    let (s0, s1) = (rec.sample("a", 0).unwrap(), rec.sample("a", 1).unwrap());
    assert_eq!(s0, s1);
    for (row, &(_, pos)) in s0.chunks_exact(1024).zip(rec.sample_positions("a")) {
        assert_eq!(row[0], pos as f32);
    }
}

#[test]
fn bad_texts_are_refused_with_their_line() {
    let good = r#"{"id":"a","ids":[1,2,3],"label":"x"}"#;
    for bad in [
        r#"{"id":"b","ids":[1,2,3,4],"label":"x","spans":[{"start":0,"end":2,"label":"y"},{"start":1,"end":3,"label":"z"}]}"#,
        r#"{"id":"b","ids":[1,2,3],"label":"x","spans":[{"start":2,"end":5,"label":"y"}]}"#,
        r#"{"id":"b","ids":[1],"text":"hi","label":"x"}"#,
        r#"{"id":"b","ids":[1],"label":"../x"}"#,
        r#"{"id":"b","ids":[],"label":"x"}"#,
        r#"{"id":"b","text":"","label":"x"}"#,
        r#"{"id":"a","ids":[1],"label":"x"}"#,
        r#"{"id":"b","ids":[1],"label":"x","colour":"red"}"#,
    ] {
        let e = format!("{:#}", parse_texts(&format!("{good}\n{bad}\n")).unwrap_err());
        assert!(e.contains("line 2"), "{bad}: {e}");
    }
    assert!(parse_texts("\n").is_err());
}

#[test]
fn prompt_is_read_first() {
    let line = r#"{"id":"a","prompt":"why?","ids":[1,2,3],"label":"before_loop","spans":[{"start":1,"end":3,"label":"loop"}]}"#;
    // A made-up tokenizer: one token per character.
    let tokenize = |text: &str| Ok(text.bytes().map(i32::from).collect());
    let texts = prepare(&parse_texts(line).unwrap(), 200, &tokenize).unwrap();
    assert_eq!(texts[0].ids, [b'w' as i32, b'h' as i32, b'y' as i32, b'?' as i32, 1, 2, 3]);
    assert_eq!(texts[0].labels, ["prompt", "prompt", "prompt", "prompt", "before_loop", "loop", "loop"]);
    assert!(prepare(&parse_texts(line).unwrap(), 100, &tokenize).is_err()); // "w" is 119
    assert!(parse_texts(r#"{"id":"a","prompt":"","ids":[1],"label":"x"}"#).is_err());
}

#[test]
fn layers_are_parsed() {
    assert_eq!(parse_layers("0-23").unwrap().len(), 24);
    assert_eq!(parse_layers("19,3-4,15,3").unwrap(), [3, 4, 15, 19]);
    for bad in ["24", "5-2", "x", "", "3-5x"] {
        let e = parse_layers(bad).unwrap_err().to_string();
        assert!(e.contains(&format!("bad layers {bad:?}")) && e.contains("0 to 23"), "{e}");
    }
}

#[test]
fn saved_file_has_the_promised_names() {
    let dir = tempfile::tempdir().unwrap();
    let mut rec = Recorder::new(vec![(Point::Residual, 3), (Point::Neurons, 3)], 2, 1);
    rec.begin(vec!["a".into(); 3], None);
    rec.rows(Point::Residual, 3, 0, &rows(0..3, |p| p as f32)).unwrap();
    rec.rows(Point::Neurons, 3, 0, &vec![1.0; 3 * 3584]).unwrap();
    let path = dir.path().join("record.safetensors");
    rec.save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let mut names: Vec<_> = st.names().into_iter().map(String::from).collect();
    names.sort();
    let expected = [
        "a/count", "a/half_count", "a/longest", "a/neurons/3/half_sum", "a/neurons/3/sum", "a/neurons/3/sum_sq",
        "a/places", "a/residual/3/half_sum", "a/residual/3/sum", "a/residual/3/sum_sq", "a/sample/3", "a/sample_pos", "a/texts",
    ];
    assert_eq!(names, expected);
    assert_eq!(st.tensor("a/sample/3").unwrap().shape(), [2, 1024]);
    assert_eq!(st.tensor("a/neurons/3/sum").unwrap().shape(), [3584]);
}

#[test]
fn halves_are_split_within_each_label() {
    let t = tiny();
    let rec = recorded(&[&[("a", 1.0)], &[("b", 10.0)], &[("a", 3.0)], &[("b", 30.0)]]);
    let run = saved_run(&t, "record", true, |p| rec.save(p).unwrap());
    let r = Recording::open(&t.ctx, &run).unwrap();
    for (label, first, second) in [("a", 1.0, 3.0), ("b", 10.0, 30.0)] {
        let halves = r.stats(label, Point::Residual, 0).unwrap().halves.unwrap();
        assert_eq!((halves[0][0], halves[1][1023]), (first, second), "{label}");
        assert_eq!(r.texts(label), Some(2));
    }
}

#[test]
fn a_text_is_never_in_both_halves() {
    let t = tiny();
    // The first text has no x. Counted per label, a and x would go out of step.
    let rec = recorded(&[&[("a", 1.0)], &[("a", 2.0), ("x", 2.0)], &[("a", 3.0), ("x", 3.0)], &[("a", 4.0), ("x", 4.0)]]);
    let run = saved_run(&t, "record", true, |p| rec.save(p).unwrap());
    let r = Recording::open(&t.ctx, &run).unwrap();
    let halves = |label| r.stats(label, Point::Residual, 0).unwrap().halves.unwrap().map(|h| h[0]);
    assert_eq!(halves("a"), [2.0, 3.0]); // 1 and 3, 2 and 4
    assert_eq!(halves("x"), [3.0, 3.0]); // 3, 2 and 4
    assert_eq!(r.spread("x"), Some((1.0 / 3.0, 1.0)));

}

#[test]
fn answers_to_one_question_share_a_half() {
    use zerograd::record::split_halves;
    // All first answers finish; four questions loop in their second answer, and
    // those would all be in one half if only the first answers were looked at.
    let names: Vec<String> = (0..8).map(|q| format!("q{q}")).collect();
    let text = |label: &'static str, q: usize| (std::collections::BTreeSet::from([label]), Some(names[q].as_str()));
    let mut texts: Vec<_> = (0..8).map(|q| text("finished", q)).collect();
    texts.extend((0..8).map(|q| text(if q % 2 == 0 { "loop" } else { "finished" }, q)));
    let halves = split_halves(&texts);
    assert_eq!(halves[..8], halves[8..]);
    for (label, each) in [("loop", 2), ("finished", 6)] {
        let first = texts.iter().zip(&halves).filter(|(t, h)| t.0.contains(label) && **h).count();
        assert_eq!(first, each, "{label}: {halves:?}");
    }
    // Without groups, both labels are split evenly too.
    let alone: Vec<_> = (0..12).map(|i| (std::collections::BTreeSet::from([if i < 4 { "loop" } else { "finished" }]), None)).collect();
    let halves = split_halves(&alone);
    assert_eq!((halves[..4].iter().filter(|h| **h).count(), halves[4..].iter().filter(|h| **h).count()), (2, 4));
}

#[test]
fn a_label_from_spans_counts_its_own_texts() {
    let t = tiny();
    let rec = recorded(&[&[("a", 0.0), ("x", 1.0), ("x", 3.0)], &[("x", 5.0), ("a", 0.0)], &[("a", 0.0)]]);
    let run = saved_run(&t, "record", true, |p| rec.save(p).unwrap());
    let r = Recording::open(&t.ctx, &run).unwrap();
    assert_eq!((r.texts("x"), r.count("x").unwrap()), (Some(2), 3));
    assert_eq!((r.texts("a"), r.count("a").unwrap()), (Some(3), 3));
    let halves = r.stats("x", Point::Residual, 0).unwrap().halves.unwrap();
    assert_eq!((halves[0][0], halves[1][0]), (2.0, 5.0));
}

#[test]
fn saved_recording_reads_back() {
    let t = tiny();
    let rec = recorded(&[&[("a", 1.0), ("b", 7.0), ("a", 3.0)]]);
    let run = saved_run(&t, "record", true, |p| rec.save(p).unwrap());
    let r = Recording::open(&t.ctx, &run).unwrap();
    assert_eq!(r.run().id, run);
    assert_eq!(r.labels(), ["a", "b"]);
    assert_eq!(r.layers(Point::Residual), [0]);
    assert!(r.layers(Point::Neurons).is_empty());
    let s = r.stats("a", Point::Residual, 0).unwrap();
    assert_eq!((s.count, s.mean.len(), s.mean[5], s.var[5]), (2, 1024, 2.0, 1.0));
    assert!(s.halves.is_none()); // only one text
    let e = format!("{:#}", r.stats("c", Point::Residual, 0).unwrap_err());
    assert!(e.contains("a, b"), "{e}");
    let e = format!("{:#}", r.stats("a", Point::Residual, 9).unwrap_err());
    assert!(e.contains("residual") && e.contains("0"), "{e}");
}

#[test]
fn old_recording_has_no_halves() {
    let t = tiny();
    let rec = recorded(&[&[("a", 1.0)], &[("a", 3.0)]]);
    let run = saved_run(&t, "record", true, |path| {
        rec.save(path).unwrap();
        let bytes = std::fs::read(path).unwrap();
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let old = st.tensors().into_iter().filter(|(n, _)| !n.contains("half") && !n.ends_with("texts"));
        std::fs::write(path, safetensors::serialize(old.collect::<Vec<_>>(), None).unwrap()).unwrap();
    });
    let r = Recording::open(&t.ctx, &run).unwrap();
    let s = r.stats("a", Point::Residual, 0).unwrap();
    assert_eq!((r.texts("a"), s.halves, s.mean[0]), (None, None, 2.0));
}

#[test]
fn changed_or_unfinished_recording_is_refused() {
    let t = tiny();
    let rec = recorded(&[&[("a", 1.0)]]);
    let error = |run: &str| format!("{:#}", Recording::open(&t.ctx, run).err().unwrap());

    let run = saved_run(&t, "record", false, |p| rec.save(p).unwrap());
    assert!(error(&run).contains("not finished"));
    let run = saved_run(&t, "generate", true, |p| rec.save(p).unwrap());
    assert!(error(&run).contains("generate"));

    let run = saved_run(&t, "record", true, |p| rec.save(p).unwrap());
    let path = t.ctx.runs_dir().join(&run).join("record.safetensors");
    let mut bytes = std::fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(&path, bytes).unwrap();
    assert!(error(&run).contains("record.safetensors"));
}
