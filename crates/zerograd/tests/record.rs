//! The recorder, without a model: rows are made up by hand.

use zerograd::engine::Point;
use zerograd::record::{parse_layers, parse_texts, Recorder, Sums};

/// Residual rows whose every number is `value(position)`.
fn rows(positions: std::ops::Range<usize>, value: impl Fn(usize) -> f32) -> Vec<f32> {
    positions.flat_map(|p| vec![value(p); 1024]).collect()
}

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
    rec.begin(labels);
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
    whole.begin(vec!["a".into(); 5]);
    whole.rows(Point::Residual, 0, 0, &rows(0..5, value)).unwrap();
    let mut parts = Recorder::new(vec![(Point::Residual, 0)], 0, 1);
    parts.begin(vec!["a".into(); 5]);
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
        rec.begin(vec!["a".into(); 600]);
        rec.begin(vec!["a".into(); 400]); // two texts, 1,000 positions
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
    rec.begin(vec!["a".into(); 1000]);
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
fn layers_are_parsed() {
    assert_eq!(parse_layers("0-23").unwrap().len(), 24);
    assert_eq!(parse_layers("19,3-4,15,3").unwrap(), [3, 4, 15, 19]);
    for bad in ["24", "5-2", "x", ""] {
        assert!(parse_layers(bad).is_err(), "{bad}");
    }
}

#[test]
fn saved_file_has_the_promised_names() {
    let dir = tempfile::tempdir().unwrap();
    let mut rec = Recorder::new(vec![(Point::Residual, 3), (Point::Neurons, 3)], 2, 1);
    rec.begin(vec!["a".into(); 3]);
    rec.rows(Point::Residual, 3, 0, &rows(0..3, |p| p as f32)).unwrap();
    rec.rows(Point::Neurons, 3, 0, &vec![1.0; 3 * 3584]).unwrap();
    let path = dir.path().join("record.safetensors");
    rec.save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
    let mut names: Vec<_> = st.names().into_iter().map(String::from).collect();
    names.sort();
    let expected = [
        "a/count", "a/neurons/3/sum", "a/neurons/3/sum_sq", "a/residual/3/sum", "a/residual/3/sum_sq", "a/sample/3",
        "a/sample_pos",
    ];
    assert_eq!(names, expected);
    assert_eq!(st.tensor("a/sample/3").unwrap().shape(), [2, 1024]);
    assert_eq!(st.tensor("a/neurons/3/sum").unwrap().shape(), [3584]);
}
