//! The loop detector, on made-up token lists.

mod common;

use std::ops::Range;

use common::{cli, tiny, Tiny};
use zerograd::fingerprint::Fingerprint;
use zerograd::generate::{open_run, Answer, Job, Settings, Stop, UNKNOWN_TOKEN};
use zerograd::loops::{check, find, CheckResult, Detector, Loop, RULES};

fn tokens(range: Range<i32>) -> Vec<i32> {
    range.collect()
}

/// `block` over and over, `length` tokens in all.
fn repeat(block: Range<i32>, length: usize) -> Vec<i32> {
    block.into_iter().cycle().take(length).collect()
}

/// 1,000 different tokens, then a block of 300 again and again. The first
/// repeated token is at 1,300.
fn looping(length: usize) -> Vec<i32> {
    let mut t = tokens(0..1000);
    t.extend(repeat(1000..1300, length - 1000));
    t
}

#[test]
fn an_exact_loop_is_flagged() {
    let Loop { start, noticed } = find(&looping(8000), RULES[0]).unwrap();
    assert!((1300 + 1800..=1300 + 2048 + 16).contains(&noticed), "{noticed}");
    assert!(start.abs_diff(1300) <= 256, "{start}");
}

#[test]
fn a_loop_with_small_changes_is_flagged() {
    let mut t = looping(8000);
    for i in (1300..t.len()).step_by(200) {
        t[i] = 100_000 + i as i32;
    }
    let l = find(&t, RULES[0]).unwrap();
    assert!(l.start.abs_diff(1300) <= 256, "{l:?}");
    // The stricter rules want fewer changes.
    assert_eq!(find(&t, RULES[2]), None);
}

#[test]
fn normal_repetition_is_not_flagged() {
    let mut t = Vec::new();
    for round in 0..20 {
        t.extend(tokens(0..400));
        t.extend(tokens(1000 * (round + 1)..1000 * (round + 1) + 600));
    }
    assert_eq!(t.len(), 20_000);
    for rule in RULES {
        assert_eq!(find(&t, rule), None);
    }
    assert_eq!(find(&tokens(0..32_768), RULES[0]), None);
    assert_eq!(find(&[], RULES[0]), None);
}

#[test]
fn long_blocks_are_loops_too() {
    let l = find(&repeat(0..5000, 20_000), RULES[0]).unwrap();
    assert!((5000..10_000).contains(&l.noticed), "{l:?}");
}

#[test]
fn unknown_tokens_are_never_repeats() {
    // They stand for different texts, so equal ones prove nothing.
    assert_eq!(find(&[UNKNOWN_TOKEN; 10_000], RULES[0]), None);
}

#[test]
fn find_and_push_agree() {
    let t = looping(20_000);
    for rule in RULES {
        let mut d = Detector::new(rule);
        let said: Vec<bool> = t.iter().map(|&id| d.push(id)).collect();
        let first = said.iter().position(|&x| x).unwrap();
        assert_eq!(find(&t, rule).unwrap().noticed, first + 1); // that many tokens had been read
        assert!(said[first..].iter().all(|&x| x));
    }
}

fn answer(id: &str, tokens: Vec<i32>, stop: Stop) -> Answer {
    Answer { id: id.into(), sample: 0, seed: 1, tokens, text: "canary".into(), stop, seconds: 1.0 }
}

fn four() -> Vec<Answer> {
    vec![
        answer("a", looping(8000), Stop::Limit),
        answer("b", looping(6000), Stop::Finished),
        answer("c", tokens(0..5000), Stop::Finished),
        answer("d", tokens(0..8000), Stop::Limit),
    ]
}

#[test]
fn check_counts_what_the_rule_says() {
    let noticed = find(&looping(8000), RULES[0]).unwrap().noticed as u64;
    let c = check(&four(), RULES[0]);
    let expected = CheckResult {
        answers: 4,
        flagged: 2,
        finished_anyway: 1,
        missed: 1,
        tokens: 27_000,
        tokens_with_stopping: 2 * noticed + 13_000,
    };
    assert_eq!(c, expected);
}

#[test]
fn passing_needs_enough_loops_and_few_mistakes() {
    let c = |flagged, finished_anyway| {
        CheckResult { answers: 400, flagged, finished_anyway, missed: 0, tokens: 0, tokens_with_stopping: 0 }
    };
    assert!(c(300, 2).passes() && !c(300, 3).passes()); // 3 of 300 is exactly 1 %
    assert!(!c(299, 0).passes() && !c(0, 0).passes());
}

/// A finished run with these answers.
fn saved(t: &Tiny, answers: &[Answer], settings: Settings, questions: usize) -> String {
    let job = Job {
        release: t.ctx.base.id.clone(),
        format: zerograd::gguf::Format::F32,
        settings,
        parallel: 2,
        problems: Fingerprint::of_bytes(b"x"),
        questions,
    };
    let (record, dir) = open_run(&t.ctx, &job, None).unwrap();
    let lines: String = answers.iter().map(|a| serde_json::to_string(a).unwrap() + "\n").collect();
    std::fs::write(dir.join("answers.jsonl"), lines).unwrap();
    zerograd::run::finish(&dir, record).unwrap().id
}

#[test]
fn loop_check_prints_counts_only() {
    let t = tiny();
    let run = saved(&t, &four(), Settings::default(), 4);
    let (code, out) = cli(&t, &["loop-check", &run]);
    assert!(code == 0 && out.contains("no rule passes") && !out.contains("canary"), "{out}");
    for rule in RULES {
        assert!(out.contains(&rule.to_string()), "{out}");
    }

    let many: Vec<Answer> = (0..300).map(|i| answer(&format!("p{i}"), looping(4000), Stop::Limit)).collect();
    let run = saved(&t, &many, Settings::default(), 300);
    let (code, out) = cli(&t, &["loop-check", &run]);
    assert!(code == 0 && out.contains("rule 0 passes") && !out.contains("4096"), "{out}");

    std::fs::create_dir_all(t.ctx.root.join("logs")).unwrap();
    std::fs::write(t.ctx.root.join("logs/author-mode"), "").unwrap();
    let (code, out) = cli(&t, &["loop-check", &run]);
    assert!(code == 1 && out.contains("belongs to the owner"), "{out}");
}

#[test]
fn loop_check_refuses_runs_that_cannot_tell() {
    let t = tiny();
    let refused = |settings: Settings, questions: usize, why: &str| {
        let (code, out) = cli(&t, &["loop-check", &saved(&t, &four(), settings, questions)]);
        assert!(code == 1 && out.contains(why), "{out}");
    };
    // The slowest answers go missing first, and those are the ones that matter.
    refused(Settings::default(), 5, "1 of 5 answers");
    refused(Settings { max_tokens: 8000, ..Settings::default() }, 4, "32768");
    refused(Settings { stop_loops: Some(RULES[0]), ..Settings::default() }, 4, "--stop-loops");
}

#[test]
fn watching_is_fast() {
    let t = looping(32_768);
    let begun = std::time::Instant::now();
    for _ in 0..31 {
        let mut d = Detector::new(RULES[0]);
        t.iter().for_each(|&id| {
            d.push(id);
        });
    }
    let (seconds, allowed) = (begun.elapsed().as_secs_f64(), if cfg!(debug_assertions) { 20.0 } else { 1.0 });
    println!("a million tokens in {seconds:.2} s");
    assert!(seconds < allowed, "{seconds}");
}
