//! Right or wrong. The standard checkers run in Python (tools/score/score.py);
//! this finds the right answers, keeps the result with the run, and computes
//! accuracy with its interval.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{ensure, Context as _};
use serde::{Deserialize, Serialize};

use crate::analysis::compare::{per_problem, read_answers, AnswerInfo, Answers};
use crate::context::Context;
use crate::data::Manifest;
use crate::fingerprint::Fingerprint;
use crate::generate::{request_body, Answer, Settings};
use crate::run::RunRecord;

/// One answer: right or wrong in every scoring variant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Row {
    pub id: String,
    pub sample: u32,
    #[serde(flatten)]
    pub right: BTreeMap<String, bool>,
}

/// The first line of `scores.jsonl`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Header {
    /// Fingerprint of the answers that were scored.
    answers: Fingerprint,
    /// Fingerprint of the checkers' code and versions.
    scorer: Fingerprint,
    /// Fingerprint of the right answers.
    key: Fingerprint,
    /// How often a checker failed; empty if never.
    notes: String,
}

pub struct Scores {
    pub scorer: Fingerprint,
    pub key: Fingerprint,
    /// How often a checker failed; empty if never.
    pub notes: String,
    pub rows: Vec<Row>,
}

impl Scores {
    /// The variants, the first choice first.
    pub fn variants(&self) -> Vec<&str> {
        const ORDER: [&str; 6] = ["final", "whole", "strict_final", "loose_final", "strict_whole", "loose_whole"];
        ORDER.into_iter().filter(|v| self.rows.first().is_some_and(|r| r.right.contains_key(*v))).collect()
    }

    /// The variant that counts, unless the original model's test says otherwise.
    pub fn first(&self) -> &str {
        self.variants()[0]
    }

    /// Per problem, in order of their ids: the share of its answers that are right.
    pub fn rates(&self, variant: &str) -> anyhow::Result<Vec<f64>> {
        let right = |r: &Row| r.right.get(variant).copied().with_context(|| format!("not scored as {variant:?}"));
        let all = self.rows.iter().map(|r| Ok((r.id.as_str(), right(r)?))).collect::<anyhow::Result<Vec<_>>>()?;
        Ok(per_problem(all.into_iter()))
    }

    /// Whether one answer is right in the first-choice variant.
    pub fn is_right(&self, id: &str, sample: u32) -> Option<bool> {
        self.rows.iter().find(|r| r.id == id && r.sample == sample)?.right.get(self.first()).copied()
    }
}

/// Fingerprint of everything that decides what the checkers say.
fn scorer(root: &Path) -> anyhow::Result<Fingerprint> {
    let mut all = String::new();
    for name in ["score.py", "requirements.txt", "get_ifeval.py"] {
        let path = root.join("tools/score").join(name);
        // Git may give the files other line endings.
        all += &std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?.replace("\r\n", "\n");
    }
    Ok(Fingerprint::of_bytes(all.as_bytes()))
}

fn scores_file(ctx: &Context, run: &str) -> PathBuf {
    ctx.runs_dir().join(run).join("scores.jsonl")
}

fn answers_fingerprint(run: &RunRecord) -> anyhow::Result<&Fingerprint> {
    run.outputs.get("answers.jsonl").with_context(|| format!("{} has no finished answers", run.id))
}

/// The right answers to a run's questions: the file and its fingerprint.
fn key_of(ctx: &Context, run: &RunRecord, answers: &[AnswerInfo]) -> anyhow::Result<(PathBuf, Fingerprint)> {
    let questions = run.inputs.get("problems").with_context(|| format!("{} doesn't say which questions it had", run.id))?;
    let path = key(&ctx.root, questions, &mut answers.iter().map(|a| a.id.as_str()))?;
    let fingerprint = Fingerprint::of_file(&path)?;
    Ok((path, fingerprint))
}

/// Saves the scores of a finished run. There must be one for every answer.
/// `notes` says how often a checker failed.
pub fn save(ctx: &Context, run: &str, rows: &[Row], notes: &str) -> anyhow::Result<()> {
    let Answers { run: record, answers, .. } = read_answers::<AnswerInfo>(ctx, run)?;
    let scored: BTreeSet<_> = rows.iter().map(|r| (r.id.as_str(), r.sample)).collect();
    let wanted: BTreeSet<_> = answers.iter().map(|a| (a.id.as_str(), a.sample)).collect();
    ensure!(scored == wanted && rows.len() == answers.len(), "{run}: the scores don't fit the answers");
    let header = Header { answers: answers_fingerprint(&record)?.clone(), scorer: scorer(&ctx.root)?, key: key_of(ctx, &record, &answers)?.1, notes: notes.into() };
    let mut text = serde_json::to_string(&header)? + "\n";
    for row in rows {
        text += &(serde_json::to_string(row)? + "\n");
    }
    std::fs::write(scores_file(ctx, run), text)?;
    Ok(())
}

/// A run's scores, or None if it wasn't scored. Refuses scores of answers that
/// have changed since.
pub fn load(ctx: &Context, run: &str) -> anyhow::Result<Option<Scores>> {
    let (record, _) = crate::run::load(ctx, run)?;
    let path = scores_file(ctx, run);
    if !path.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&path)?;
    let mut lines = text.lines();
    let header: Header = serde_json::from_str(lines.next().unwrap_or(""))
        .with_context(|| format!("{run}: can't read scores.jsonl; score it again"))?;
    ensure!(header.answers == *answers_fingerprint(&record)?, "{run} has other answers now: score it again");
    let rows = lines.map(serde_json::from_str).collect::<Result<Vec<Row>, _>>().with_context(|| format!("{run}: scores.jsonl"))?;
    ensure!(!rows.is_empty(), "{run}: scores.jsonl is empty");
    Ok(Some(Scores { scorer: header.scorer, key: header.key, notes: header.notes, rows }))
}

/// The file with the right answers to a run's questions: the one that belongs
/// to its questions file, or the practice pool's for picked questions.
pub fn key(root: &Path, questions: &Fingerprint, ids: &mut dyn Iterator<Item = &str>) -> anyhow::Result<PathBuf> {
    const POOL: &str = "practice/pool.jsonl";
    let manifest = Manifest::load(root)?;
    let known = manifest.files.iter().find(|(_, f)| f.fingerprint == *questions).map(|(name, _)| name.as_str());
    let name = known.unwrap_or(POOL).replace(".jsonl", ".key.jsonl");
    let info = manifest.files.get(&name).with_context(|| format!("data/manifest.json has no {name}"))?;
    let path = root.join("data").join(&name);
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("reading data/{name} (make it with tools/data/prepare.py)"))?;
    ensure!(Fingerprint::of_bytes(text.as_bytes()) == info.fingerprint, "data/{name} was changed");
    if known.is_none() {
        #[derive(Deserialize)]
        struct Key {
            id: String,
        }
        let keys = text.lines().map(|l| Ok(serde_json::from_str::<Key>(l)?.id)).collect::<anyhow::Result<BTreeSet<_>>>()?;
        for id in ids {
            ensure!(keys.contains(id), "no right answer is known for question {id}: it isn't from the practice pool");
        }
    }
    Ok(path)
}

/// Runs the checkers on a run's answers. Returns the rows and what they printed (counts only).
fn check(ctx: &Context, run: &RunRecord, script: &str, key: &Path) -> anyhow::Result<(Vec<Row>, String)> {
    let root = &ctx.root;
    let python = match std::env::var_os("ZEROGRAD_SCORE_PYTHON") {
        Some(p) => PathBuf::from(p),
        None if cfg!(windows) => root.join("tools/.venv-score/Scripts/python.exe"),
        None => root.join("tools/.venv-score/bin/python"),
    };
    ensure!(python.is_file(), "no Python at {}; README.md says how to set up scoring", python.display());
    let tmp = tempfile::tempdir()?;
    let out = tmp.path().join("scores.jsonl");
    let mut answers = ctx.runs_dir().join(&run.id).join("answers.jsonl");
    let thinking = run.settings["thinking"] != false;
    if !thinking {
        // The mark that ends the thinking was already in the question's text. The
        // checkers look for it in the answer, so it is put back.
        let mut all = String::new();
        for line in std::fs::read_to_string(&answers)?.lines() {
            let mut a: Answer = serde_json::from_str(line)?;
            a.text.insert_str(0, "</think>\n\n");
            all += &(serde_json::to_string(&a)? + "\n");
        }
        answers = tmp.path().join("answers.jsonl");
        std::fs::write(&answers, all)?;
    }
    let r = Command::new(&python)
        .args(["-X", "utf8"])
        .arg(root.join("tools/score").join(script))
        .args([&answers, key, &out])
        .output()
        .with_context(|| format!("running {}", python.display()))?;
    let (printed, errors) = (String::from_utf8_lossy(&r.stdout), String::from_utf8_lossy(&r.stderr));
    ensure!(r.status.success(), "tools/score/{script} failed: {}", errors.trim().lines().last().unwrap_or("no message"));
    let text = std::fs::read_to_string(&out)?;
    let mut rows = text.lines().map(serde_json::from_str).collect::<Result<Vec<Row>, _>>()?;
    if !thinking {
        // `whole` would be judged with that mark in it, which the model didn't write.
        rows.iter_mut().for_each(|r| r.right.retain(|variant, _| !variant.ends_with("whole")));
    }
    Ok((rows, printed.trim().replace("\r\n", "\n")))
}

pub struct Scored {
    pub answers: Vec<AnswerInfo>,
    pub scores: Scores,
    pub published: Option<Published>,
}

/// What asking again would bring: the first two of a question's answers that agree
/// count as its answer (tools/score/retry.py). One row per question. It isn't
/// saved, because it belongs to no single answer.
pub fn retry(ctx: &Context, run: &str) -> anyhow::Result<Scores> {
    let Answers { run: record, answers, missing } = read_answers::<AnswerInfo>(ctx, run)?;
    ensure!(missing == 0, "{missing} answers are missing from {run}; finish it with --resume first");
    let (path, key) = key_of(ctx, &record, &answers)?;
    let (rows, notes) = check(ctx, &record, "retry.py", &path)?;
    Ok(Scores { scorer: scorer(&ctx.root)?, key, notes, rows })
}

/// The whole `score` command. A run that this scorer already scored with the
/// same right answers isn't scored again, unless `again` is set.
pub fn score(ctx: &Context, run: &str, again: bool) -> anyhow::Result<Scored> {
    let Answers { run: record, answers, missing } = read_answers::<AnswerInfo>(ctx, run)?;
    ensure!(
        missing == 0,
        "{missing} of {} answers are missing from {run}; finish it with --resume first",
        missing + answers.len()
    );
    let published = published(ctx, &record)?;
    let current = scorer(&ctx.root)?;
    let (path, key) = key_of(ctx, &record, &answers)?;
    if !again
        && let Ok(Some(scores)) = load(ctx, run)
        && scores.scorer == current
        && scores.key == key
    {
        return Ok(Scored { answers, scores, published });
    }
    let (rows, notes) = check(ctx, &record, "score.py", &path)?;
    save(ctx, run, &rows, &notes)?;
    Ok(Scored { answers, scores: Scores { scorer: current, key, notes, rows }, published })
}

/// MIT's numbers for the original model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Published {
    pub accuracy: f64,
    /// The share of answers that hit the token limit.
    pub limit: Option<f64>,
}

/// MIT's numbers, if this run is one of its tests: the original model, all the
/// questions, and MIT's settings.
pub fn published(ctx: &Context, run: &RunRecord) -> anyhow::Result<Option<Published>> {
    let tests = [
        ("sealed/math500.jsonl", 4, Published { accuracy: 0.079, limit: Some(0.930) }),
        ("sealed/gsm8k.jsonl", 2, Published { accuracy: 0.138, limit: None }),
        ("sealed/ifeval.jsonl", 2, Published { accuracy: 0.210, limit: None }),
    ];
    if run.release != ctx.base.id || run.settings["thinking"] == false || !crate::data::sealed_run(&ctx.root, run)? {
        return Ok(None);
    }
    let manifest = Manifest::load(&ctx.root)?;
    let expected = request_body("", &Settings::default(), 0);
    let same = ["temperature", "top_p", "top_k", "presence_penalty", "n_predict"].iter().all(|s| run.settings[*s] == expected[*s]);
    Ok(tests.into_iter().find_map(|(name, samples, numbers)| {
        let questions = manifest.files.get(name).map(|f| &f.fingerprint);
        (same && run.settings["samples"] == samples && questions.is_some() && run.inputs.get("problems") == questions)
            .then_some(numbers)
    }))
}
