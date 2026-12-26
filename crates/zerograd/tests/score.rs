//! Accuracy from scored answers. The checkers themselves are tested in tools/score.

mod common;

use common::{answer, answered, cli, tiny, write_data, Tiny};
use zerograd::fingerprint::Fingerprint;
use zerograd::generate::{Answer, Settings, Stop};
use zerograd::score::{self, published, Row};

const QUESTIONS: &str = "{\"id\":\"a\",\"question\":\"canary?\"}\n{\"id\":\"b\",\"question\":\"canary?\"}\n";
const KEY: &str = "{\"id\":\"a\",\"kind\":\"math\",\"answer\":\"canary\"}\n{\"id\":\"b\",\"kind\":\"math\",\"answer\":\"canary\"}\n";

fn row(id: &str, sample: u32, last: bool, whole: bool) -> Row {
    Row { id: id.into(), sample, right: [("final".to_string(), last), ("whole".to_string(), whole)].into() }
}

/// Two questions with two answers each: a is right once, b never in `final`.
fn two_by_two() -> (Vec<Answer>, Vec<Row>) {
    let mut answers = Vec::new();
    for id in ["a", "b"] {
        for sample in [0, 1] {
            answers.push(Answer { sample, ..answer(id, vec![1, 2, 3], Stop::Finished) });
        }
    }
    (answers, vec![row("a", 0, true, true), row("a", 1, false, true), row("b", 0, false, true), row("b", 1, false, false)])
}

fn twice() -> Settings {
    Settings { samples: 2, ..Settings::default() }
}

/// A project with the scorer's files, which only count as a fingerprint here.
fn project(sealed: bool) -> Tiny {
    let t = tiny();
    std::fs::create_dir_all(t.ctx.root.join("tools/score")).unwrap();
    for name in ["score.py", "requirements.txt", "get_ifeval.py"] {
        std::fs::write(t.ctx.root.join("tools/score").join(name), name).unwrap();
    }
    let name = if sealed { "sealed/gsm8k" } else { "practice/pool" };
    write_data(&t, &[(&format!("{name}.jsonl"), QUESTIONS, sealed), (&format!("{name}.key.jsonl"), KEY, sealed)]);
    t
}

#[test]
fn accuracy_averages_within_problems() {
    let t = project(false);
    let (answers, rows) = two_by_two();
    let run = answered(&t, &answers, twice(), 2, QUESTIONS);
    assert!(score::load(&t.ctx, &run).unwrap().is_none());
    score::save(&t.ctx, &run, &rows, "").unwrap();
    let s = score::load(&t.ctx, &run).unwrap().unwrap();
    assert_eq!(s.rates("final").unwrap(), [0.5, 0.0]);
    assert_eq!(s.rates("whole").unwrap(), [1.0, 0.5]);
    assert_eq!(s.first(), "final");
    // Already scored by this scorer, so no Python is needed.
    let (code, out) = cli(&t, &["score", &run]);
    let line = |name: &str| out.lines().find(|l| l.starts_with(name)).unwrap_or_else(|| panic!("{name}: {out}"));
    assert!(code == 0 && line("final").contains("25.0 %") && line("whole").contains("75.0 %"), "{out}");
    assert!(line("loop rate").contains("0.0 %") && !out.contains("canary") && !out.contains("MIT"), "{out}");
    assert!(cli(&t, &["brief"]).1.contains("25.0 % right"));
    let (_, out) = cli(&t, &["answers", &run]);
    assert!(out.contains("right") && out.lines().any(|l| l.starts_with("a ") && l.ends_with("yes")), "{out}");
}

#[test]
fn scores_must_fit_the_answers() {
    let t = project(false);
    let (answers, rows) = two_by_two();
    let run = answered(&t, &answers, twice(), 2, QUESTIONS);
    assert!(score::save(&t.ctx, &run, &rows[..3], "").is_err());
    score::save(&t.ctx, &run, &rows, "").unwrap();
    // Resuming a run adds answers, and then the old scores are no longer its scores.
    let (record, dir) = zerograd::run::load(&t.ctx, &run).unwrap();
    let record = zerograd::run::reopen(&dir, record).unwrap();
    let more = std::fs::read_to_string(dir.join("answers.jsonl")).unwrap().replace("1.0", "2.0");
    std::fs::write(dir.join("answers.jsonl"), more).unwrap();
    let record = zerograd::run::finish(&dir, record).unwrap();
    assert!(!record.outputs.contains_key("scores.jsonl"));
    let e = format!("{:#}", score::load(&t.ctx, &run).err().unwrap());
    assert!(e.contains("score it again"), "{e}");
}

#[test]
fn compare_shows_paired_accuracy() {
    let t = project(false);
    let (answers, rows) = two_by_two();
    let runs: Vec<String> = (0..2).map(|_| answered(&t, &answers, twice(), 2, QUESTIONS)).collect();
    let (_, out) = cli(&t, &["compare", &runs[0], &runs[1]]);
    assert!(out.contains("zerograd score"), "{out}");
    score::save(&t.ctx, &runs[0], &rows, "").unwrap();
    let better: Vec<Row> = rows.iter().map(|r| row(&r.id, r.sample, true, true)).collect();
    score::save(&t.ctx, &runs[1], &better, "").unwrap();
    let c = zerograd::analysis::compare::compare(&t.ctx, &runs[0], &runs[1]).unwrap();
    let [a, b, difference] = c.accuracy.unwrap();
    assert_eq!((a.value, b.value, difference.value), (0.25, 1.0, 0.75));
    assert_eq!((difference.low, difference.high), (0.5, 1.0));
    let (code, out) = cli(&t, &["compare", &runs[0], &runs[1]]);
    assert!(code == 0 && out.contains("75.0 %") && out.contains("accuracy"), "{out}");
}

#[test]
fn runs_with_and_without_early_stopping_can_be_compared() {
    let t = project(false);
    let (answers, _) = two_by_two();
    let stopping = Settings { stop_loops: Some(zerograd::loops::RULES[0]), ..twice() };
    let runs = [stopping, twice()].map(|settings| answered(&t, &answers, settings, 2, QUESTIONS));
    let (code, out) = cli(&t, &["compare", &runs[0], &runs[1]]);
    assert!(code == 0 && out.contains("differ in --stop-loops") && !out.contains("thinking"), "{out}");
}

#[test]
fn answers_without_thinking_are_scored_and_compared() {
    let t = project(false);
    let (answers, rows) = two_by_two();
    let run = answered(&t, &answers, Settings { thinking: false, ..twice() }, 2, QUESTIONS);
    // Stands for the checker: `final` is right if the mark that ends the thinking comes first.
    let fake = r#"
import json, sys
with open(sys.argv[3], "w") as out:
    for line in open(sys.argv[1]):
        a = json.loads(line)
        right = a["text"].startswith("</think>\n\n") and "</think>" not in a["text"][8:]
        print(json.dumps({"id": a["id"], "sample": a["sample"], "final": right, "whole": True}), file=out)
"#;
    std::fs::write(t.ctx.root.join("tools/score/score.py"), fake).unwrap();
    let before = std::fs::read(t.ctx.runs_dir().join(&run).join("answers.jsonl")).unwrap();
    let out = with_python(&t, &["score", &run]);
    assert!(out.contains("100.0 %") && !out.contains("whole"), "{out}");
    assert_eq!(std::fs::read(t.ctx.runs_dir().join(&run).join("answers.jsonl")).unwrap(), before);

    let thinking = answered(&t, &answers, twice(), 2, QUESTIONS);
    score::save(&t.ctx, &thinking, &rows, "").unwrap();
    let (code, out) = cli(&t, &["compare", &run, &thinking]);
    assert!(code == 0 && out.contains("A answered with thinking turned off") && out.contains("-75.0 %"), "{out}");
    for command in ["label", "examples"] {
        let (code, out) = cli(&t, &[command, &run]);
        assert!(code == 1 && out.contains("thinking turned off"), "{out}");
    }
}

/// Runs a command that starts the checkers, and returns what it printed.
fn with_python(t: &Tiny, args: &[&str]) -> String {
    let repository = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let r = std::process::Command::new(env!("CARGO_BIN_EXE_zerograd"))
        .args(args)
        .current_dir(&t.ctx.root)
        .env("ZEROGRAD_SCORE_PYTHON", zerograd::gguf::python(&repository))
        .output()
        .unwrap();
    let out = String::from_utf8_lossy(&r.stdout).into_owned() + &String::from_utf8_lossy(&r.stderr);
    assert!(r.status.success(), "{out}");
    out
}

#[test]
fn the_key_is_found_through_the_manifest() {
    let t = project(false);
    let root = &t.ctx.root;
    let find = |questions: &str, ids: &[&str]| {
        score::key(root, &Fingerprint::of_bytes(questions.as_bytes()), &mut ids.iter().copied()).map(|p| p.file_name().unwrap().to_owned())
    };
    assert_eq!(find(QUESTIONS, &["a", "b"]).unwrap(), "pool.key.jsonl");
    assert_eq!(find("picked", &["b"]).unwrap(), "pool.key.jsonl"); // from `pick`
    let e = format!("{:#}", find("own", &["b", "mine"]).unwrap_err());
    assert!(e.contains("mine"), "{e}");
    std::fs::write(root.join("data/practice/pool.key.jsonl"), KEY.replace("canary", "x")).unwrap();
    assert!(format!("{:#}", find(QUESTIONS, &["a"]).unwrap_err()).contains("changed"));
}

#[test]
fn published_numbers_only_for_the_full_original_test() {
    let t = project(true);
    let (answers, rows) = two_by_two();
    let mit = |settings: Settings, questions: &str| {
        let run = answered(&t, &answers, settings, 2, questions);
        published(&t.ctx, &zerograd::run::load(&t.ctx, &run).unwrap().0).unwrap()
    };
    assert_eq!(mit(twice(), QUESTIONS).unwrap().accuracy, 0.138);
    let stopping = Settings { stop_loops: Some(zerograd::loops::RULES[0]), ..twice() };
    assert!(mit(stopping, QUESTIONS).is_some());
    assert!(mit(twice(), "other").is_none());
    assert!(mit(Settings::default(), QUESTIONS).is_none()); // one sample
    assert!(mit(Settings { temperature: 0.0, ..twice() }, QUESTIONS).is_none());
    assert!(mit(Settings { max_tokens: 500, ..twice() }, QUESTIONS).is_none());
    assert!(mit(Settings { thinking: false, ..twice() }, QUESTIONS).is_none());

    let run = answered(&t, &answers, twice(), 2, QUESTIONS);
    let (mut other, _) = zerograd::run::load(&t.ctx, &run).unwrap();
    other.release = Fingerprint::of_bytes(b"edited");
    assert!(published(&t.ctx, &other).unwrap().is_none());

    score::save(&t.ctx, &run, &rows, "").unwrap();
    let (code, out) = cli(&t, &["score", &run]);
    let line = out.lines().find(|l| l.starts_with("final")).unwrap();
    assert!(code == 0 && line.contains("13.8 %") && line.ends_with("yes"), "{out}"); // 0 to 50 %
    // The author gets no numbers of a sealed run.
    let file = t.ctx.root.join("p.md");
    std::fs::write(&file, "nothing").unwrap();
    zerograd::author::turn_on(&t.ctx.root, Some(&file)).unwrap();
    let (code, out) = cli(&t, &["score", &run]);
    assert!(code == 1 && out.contains("sealed") && !out.contains('%'), "{out}");
}

#[test]
fn an_incomplete_run_is_not_scored() {
    let t = project(false);
    let run = answered(&t, &two_by_two().0[..3], twice(), 2, QUESTIONS);
    let (code, out) = cli(&t, &["score", &run]);
    assert!(code == 1 && out.contains("1 of 4") && out.contains("--resume"), "{out}");
}

#[test]
fn scores_remember_the_key_and_the_failures() {
    let t = project(false);
    let (answers, rows) = two_by_two();
    let runs: Vec<String> = (0..2).map(|_| answered(&t, &answers, twice(), 2, QUESTIONS)).collect();
    score::save(&t.ctx, &runs[0], &rows, "counted as wrong: 3 of 4").unwrap();
    // The failures are shown every time, not only the first.
    for _ in 0..2 {
        assert!(cli(&t, &["score", &runs[0]]).1.contains("counted as wrong: 3 of 4"));
    }
    score::save(&t.ctx, &runs[1], &rows, "").unwrap();
    let (_, out) = cli(&t, &["compare", &runs[0], &runs[1]]);
    assert!(out.contains("A: counted as wrong: 3 of 4") && !out.contains("B: counted"), "{out}");
    // Other right answers: the old scores are not used, and not compared with new ones.
    let key = KEY.replace("canary", "other");
    write_data(&t, &[("practice/pool.jsonl", QUESTIONS, false), ("practice/pool.key.jsonl", &key, false)]);
    assert_eq!(cli(&t, &["score", &runs[0]]).0, 1); // wants to score again, and there is no Python here
    score::save(&t.ctx, &runs[1], &rows, "").unwrap();
    assert!(zerograd::analysis::compare::compare(&t.ctx, &runs[0], &runs[1]).unwrap().accuracy.is_none());
}

#[test]
fn retry_shows_one_result_per_question_and_keeps_the_scores() {
    let t = project(false);
    let (answers, rows) = two_by_two();
    let run = answered(&t, &answers, twice(), 2, QUESTIONS);
    score::save(&t.ctx, &run, &rows, "").unwrap();
    let scores = std::fs::read(t.ctx.runs_dir().join(&run).join("scores.jsonl")).unwrap();
    let fake = "import sys\nopen(sys.argv[3], 'w').write('{\"id\":\"a\",\"sample\":0,\"final\":true,\"whole\":true}\\n{\"id\":\"b\",\"sample\":0,\"final\":false,\"whole\":true}\\n')\nprint('final: 12 tokens')\n";
    std::fs::write(t.ctx.root.join("tools/score/retry.py"), fake).unwrap();
    let out = with_python(&t, &["score", &run, "--retry"]);
    assert!(out.contains("50.0 %") && out.contains("100.0 %") && out.contains("12 tokens"), "{out}");
    assert_eq!(std::fs::read(t.ctx.runs_dir().join(&run).join("scores.jsonl")).unwrap(), scores);
}
