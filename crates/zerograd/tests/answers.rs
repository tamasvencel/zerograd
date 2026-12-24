//! Picking practice questions, reading answers, and labelling loops.

mod common;

use std::collections::BTreeSet;

use common::{answer, answered, cli, tiny, write_data, Tiny};
use zerograd::author;
use zerograd::generate::{parse_problems, Settings, Stop, UNKNOWN_TOKEN};
use zerograd::loops::{find, RULES};
use zerograd::record::{parse_texts, Content};

/// 1,000 different tokens, then a block of 300 again and again.
fn looping(length: i32) -> Vec<i32> {
    (0..length).map(|i| if i < 1000 { i } else { 1000 + (i - 1000) % 300 }).collect()
}

fn pool() -> String {
    let line = |id: String| format!("{}\n", serde_json::json!({ "id": id, "question": "canary?" }));
    (0..60).map(|i| line(format!("gsm8k-train-{i}"))).chain((0..40).map(|i| line(format!("math-train-algebra-{i}")))).collect()
}

fn author_mode(t: &Tiny) {
    let file = t.ctx.root.join("p.md");
    std::fs::write(&file, "nothing").unwrap();
    author::turn_on(&t.ctx.root, Some(&file)).unwrap();
}

#[test]
fn pick_is_repeatable_and_only_practice() {
    let t = tiny();
    let pool = pool();
    write_data(&t, &[("practice/pool.jsonl", &pool, false)]);
    let ids = |args: &[&str], file: &str| {
        let (code, out) = cli(&t, &[&["pick", "--out", file], args].concat());
        assert!(code == 0 && !out.contains("canary"), "{out}");
        let text = std::fs::read_to_string(t.ctx.root.join(file)).unwrap();
        parse_problems(&text).unwrap().into_iter().map(|p| p.id).collect::<Vec<_>>()
    };
    let a = ids(&["--count", "20", "--seed", "1"], "edits/a.jsonl");
    assert_eq!(a, ids(&["--count", "20", "--seed", "1"], "edits/b.jsonl"));
    assert_ne!(a, ids(&["--count", "20", "--seed", "2"], "edits/c.jsonl"));
    assert_eq!(a.iter().collect::<BTreeSet<_>>().len(), 20);
    let all: BTreeSet<String> = parse_problems(&pool).unwrap().into_iter().map(|p| p.id).collect();
    assert!(a.iter().all(|id| all.contains(id)));
    let math = ids(&["--count", "40", "--seed", "1", "--from", "math"], "edits/d.jsonl");
    assert!(math.len() == 40 && math.iter().all(|id| id.starts_with("math-")));

    let refused = |args: &[&str], why: &str| {
        let (code, out) = cli(&t, args);
        assert!(code == 1 && out.contains(why), "{args:?}: {out}");
    };
    refused(&["pick", "--count", "101", "--seed", "1", "--out", "edits/e.jsonl"], "100");
    refused(&["pick", "--count", "5", "--seed", "1", "--out", "edits/a.jsonl"], "already exists");
    for out in ["logs/e.jsonl", "edits/../e.jsonl", "edits/e.zg", "e.jsonl"] {
        refused(&["pick", "--count", "5", "--seed", "1", "--out", out], "edits/<name>.jsonl");
    }
    std::fs::write(t.ctx.root.join("data/practice/pool.jsonl"), pool.replace('?', "!")).unwrap();
    refused(&["pick", "--count", "5", "--seed", "1", "--out", "edits/e.jsonl"], "changed");
}

#[test]
fn picked_questions_are_new() {
    let t = tiny();
    write_data(&t, &[("practice/pool.jsonl", &pool(), false), ("sealed/x.jsonl", "{\"id\":\"s\",\"question\":\"canary\"}\n", true)]);
    let pick = |args: &[&str]| cli(&t, &[&["pick", "--seed", "1"], args].concat());
    let ids = |file: &str| {
        let text = std::fs::read_to_string(t.ctx.root.join(file)).unwrap();
        parse_problems(&text).unwrap().into_iter().map(|p| p.id).collect::<BTreeSet<_>>()
    };
    assert_eq!(pick(&["--count", "60", "--out", "edits/a.jsonl"]).0, 0);
    assert_eq!(pick(&["--count", "30", "--out", "edits/b.jsonl", "--without", "edits/a.jsonl"]).0, 0);
    assert!(ids("edits/a.jsonl").is_disjoint(&ids("edits/b.jsonl")));
    // Several files: only 10 of the 100 questions are left.
    let both = ["--without", "edits/a.jsonl", "--without", "edits/b.jsonl"];
    let (code, out) = pick(&[&["--count", "11", "--out", "edits/c.jsonl"], &both[..]].concat());
    assert!(code == 1 && out.contains("there are 10 questions"), "{out}");
    assert_eq!(pick(&[&["--count", "10", "--out", "edits/c.jsonl"], &both[..]].concat()).0, 0);
    let (code, _) = pick(&["--count", "5", "--out", "edits/d.jsonl", "--without", "edits/missing.jsonl"]);
    assert_eq!(code, 1);
    std::fs::create_dir_all(t.ctx.root.join("logs")).unwrap();
    std::fs::write(t.ctx.root.join("logs/author-mode"), "").unwrap();
    let (code, out) = pick(&["--count", "5", "--out", "edits/d.jsonl", "--without", "data/sealed/x.jsonl"]);
    assert!(code == 1 && out.contains("sealed") && !out.contains("canary"), "{out}");
}

#[test]
fn answers_lists_without_text() {
    let t = tiny();
    let three = [
        answer("b", vec![1, 2], Stop::Finished),
        answer("a", looping(8000), Stop::Limit),
        answer("c", vec![5; 9], Stop::Limit),
    ];
    let run = answered(&t, &three, Settings::default(), 3, "x");
    let (code, out) = cli(&t, &["answers", &run]);
    assert!(code == 0 && !out.contains("canary"), "{out}");
    let row = |id: &str| out.lines().find(|l| l.starts_with(id)).unwrap().split_whitespace().collect::<Vec<_>>();
    let start = find(&looping(8000), RULES[0]).unwrap().start.to_string();
    assert_eq!(row("a "), ["a", "0", "limit", "8000", &start]);
    assert_eq!(row("b "), ["b", "0", "finished", "2", "-"]);
    assert!(out.contains("1 finished, 2 hit the limit, 0 cut, 1 with a loop"), "{out}");
    let (_, out) = cli(&t, &["answers", &run, "--stop", "finished"]);
    assert!(out.contains("\nb ") && !out.contains("\na "), "{out}");

    let many: Vec<_> = (0..1000).map(|i| answer(&format!("p{i}"), vec![1], Stop::Finished)).collect();
    let run = answered(&t, &many, Settings::default(), 1000, "x");
    let (code, out) = cli(&t, &["answers", &run]);
    assert!(code == 0 && out.lines().count() <= 60 && out.contains("40 of 1000"), "{out}");
}

#[test]
fn answers_shows_the_asked_part() {
    let t = tiny();
    // "é" is two bytes, C3 and A9, here in two tokens.
    let vocab = r#"{"zero":0,"Ġone":1,"Ã":2,"©":3,"Ċ":4,"five":5}"#;
    std::fs::write(t.ctx.root.join("models/base/vocab.json"), vocab).unwrap();
    let problems = "{\"id\":\"q\",\"question\":\"Why is that?\"}\n";
    let run = answered(&t, &[answer("q", vec![0, 1, 2, 3, UNKNOWN_TOKEN, 5], Stop::Finished)], Settings::default(), 1, problems);
    let (code, out) = cli(&t, &["answers", &run, "q", "--from", "1", "--tokens", "4"]);
    assert!(code == 0 && out.contains("Why is that?") && out.contains("tokens 1 to 5 of 6"), "{out}");
    assert!(out.contains("\n oneé[?]\n") && !out.contains("zero") && !out.contains("five"), "{out}");

    for (args, why) in [
        (&["answers", &run, "other"][..], "no answer"),
        (&["answers", &run, "q", "--sample", "1"], "no answer"),
        (&["answers", &run, "q", "--from", "6"], "6 tokens"),
    ] {
        let (code, out) = cli(&t, args);
        assert!(code == 1 && out.contains(why), "{out}");
    }
    assert_ne!(cli(&t, &["answers", &run, "q", "--tokens", "1001"]).0, 0);
}

#[test]
fn sealed_runs_show_nothing() {
    let t = tiny();
    let sealed = "{\"id\":\"s\",\"question\":\"canary?\"}\n";
    write_data(&t, &[("sealed/test.jsonl", sealed, true)]);
    let run = answered(&t, &[answer("s", vec![1, 2], Stop::Finished)], Settings::default(), 1, sealed);
    let other = answered(&t, &[answer("s", vec![1, 2], Stop::Finished)], Settings::default(), 1, sealed);
    let renamed = "edits/harmless.jsonl";
    std::fs::create_dir_all(t.ctx.root.join("edits")).unwrap();
    std::fs::write(t.ctx.root.join(renamed), sealed).unwrap();

    let refused = |args: &[&str]| {
        let (code, out) = cli(&t, args);
        assert!(code == 1 && out.contains("sealed") && !out.contains("canary"), "{args:?}: {out}");
        assert!(!out.contains('%') && !out.contains("finished"), "{args:?}: {out}");
    };
    // The owner may see how a sealed run went, but nobody its answers.
    for author in [false, true] {
        if author {
            author_mode(&t);
            refused(&["compare", &run, &other]);
            refused(&["generate", "base", "--problems", renamed]);
            refused(&["job", "make", "generate", "base", "--problems", renamed]);
            let (code, out) = cli(&t, &["brief"]);
            let line = out.lines().find(|l| l.contains(&run)).unwrap();
            assert!(code == 0 && line.contains("sealed") && !line.contains('%'), "{line}");
        } else {
            assert_eq!(cli(&t, &["compare", &run, &other]).0, 0);
            assert!(cli(&t, &["brief"]).1.contains("0.0 %"));
        }
        refused(&["answers", &run]);
        refused(&["answers", &run, "s"]);
        refused(&["label", &run]);
    }
    let options = zerograd::record::Options {
        texts_file: t.ctx.root.join(renamed),
        points: vec![(zerograd::engine::Point::Residual, 0)],
        sample: 0,
        seed: 1,
        run: None,
    };
    let e = format!("{:#}", zerograd::record::plan(&t.ctx, "base", &options).err().unwrap());
    assert!(e.contains("sealed") && !e.contains("canary"), "{e}");
}

#[test]
fn author_reads_only_answers_that_were_paid_for() {
    use zerograd::log::{Kind, Log};
    let t = tiny();
    let run = answered(&t, &[answer("q", vec![1, 2], Stop::Finished)], Settings::default(), 1, "{\"id\":\"q\",\"question\":\"Why?\"}\n");
    assert_eq!(cli(&t, &["answers", &run]).0, 0);
    author_mode(&t);
    // Showing or continuing the owner's run doesn't make it the author's, and
    // neither does a command that printed its name.
    Log::locked(&t.ctx.root, |log| log.append(Kind::Command, &["pick".into()], Default::default(), &format!("run:  {run}\n"), 0, 0)).unwrap();
    assert!(author::reserve(&t.ctx.root, &run, 1, 0, &["generate".into(), "--resume".into(), run.clone()]).is_err());
    for command in ["answers", "label"] {
        let (code, out) = cli(&t, &[command, &run]);
        assert!(code == 1 && out.contains("practice"), "{out}");
    }
    author::reserve(&t.ctx.root, &run, 1, 0, &["generate".into()]).unwrap();
    assert_eq!(cli(&t, &["answers", &run]).0, 0);
    assert_eq!(cli(&t, &["label", &run]).0, 0);
}

#[test]
fn labels_follow_the_loop() {
    let t = tiny();
    let gap = [vec![1, UNKNOWN_TOKEN], vec![2; 50]].concat();
    let answers = [
        answer("loop", looping(8000), Stop::Limit),
        answer("short", vec![1, 2, 3], Stop::Finished),
        answer("gap", gap, Stop::Finished),
        answer("long", (0..9000).collect(), Stop::Limit),
    ];
    let ids = ["loop", "short", "gap", "long"];
    let problems: String = ids.iter().map(|id| format!("{{\"id\":\"{id}\",\"question\":\"Why {id}?\"}}\n")).collect();
    let run = answered(&t, &answers, Settings::default(), 4, &problems);
    let (code, out) = cli(&t, &["label", &run]);
    assert!(code == 0 && !out.contains("canary") && !out.contains("Why"), "{out}");

    let file = format!("runs/{run}/texts.jsonl");
    let content = std::fs::read_to_string(t.ctx.root.join(&file)).unwrap();
    let texts = parse_texts(&content).unwrap();
    let start = find(&looping(8000), RULES[0]).unwrap().start;
    let count = |i: usize, label: &str| {
        let Content::Ids(ids) = &texts[i].content else { panic!() };
        texts[i].labels(ids.len()).unwrap().iter().filter(|l| *l == label).count()
    };
    assert_eq!(texts.iter().map(|t| t.id.as_str()).collect::<Vec<_>>(), ["loop-0", "short-0", "long-0"]);
    assert_eq!((count(0, "before_loop"), count(0, "loop")), (start, 1024));
    assert_eq!((count(1, "finished"), count(2, "limit")), (3, 8192));
    assert_eq!(texts[0].prompt.as_deref(), Some(zerograd::generate::render("Why loop?").as_str()));
    assert!(out.contains(&format!("before_loop: {start} positions")) && out.contains("left out: 1"), "{out}");
    assert!(out.contains(&file), "{out}");

    // A resumed run must not take the labelled texts for one of its results.
    let (record, dir) = zerograd::run::load(&t.ctx, &run).unwrap();
    let record = zerograd::run::reopen(&dir, record).unwrap();
    assert!(!zerograd::run::finish(&dir, record).unwrap().outputs.contains_key("texts.jsonl"));

    let (code, out) = cli(&t, &["label", &run, "--after-loop", "10", "--max-tokens", "100"]);
    assert!(code == 0 && out.contains("before_loop: 100 positions") && !out.contains("\nloop:"), "{out}");
}

#[test]
fn a_changed_questions_file_is_refused() {
    let t = tiny();
    let run = answered(&t, &[answer("q", vec![1], Stop::Finished)], Settings::default(), 1, "{\"id\":\"q\",\"question\":\"a\"}\n");
    std::fs::write(t.ctx.runs_dir().join(&run).join("problems.jsonl"), "{\"id\":\"q\",\"question\":\"b\"}\n").unwrap();
    let (code, out) = cli(&t, &["label", &run]);
    assert!(code == 1 && out.contains("problems.jsonl"), "{out}");
}
