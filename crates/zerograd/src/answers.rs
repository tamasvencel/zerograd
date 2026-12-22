//! Reading a run's answers, and turning them into labelled texts for `record`.
//!
//! Neither runs the model. Runs on sealed questions are refused, and in author
//! mode so are runs that didn't cost the author any practice runs.

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{ensure, Context as _};
use serde_json::json;

use crate::analysis::compare::{read_answers, Answers};
use crate::context::Context;
use crate::fingerprint::Fingerprint;
use crate::generate::{parse_problems, render, Answer, Problem, Stop, UNKNOWN_TOKEN};
use crate::loops::{find, Loop, CHOSEN, RULES};
use crate::run::RunRecord;

/// Loads a run's answers, if they may be read at all.
pub fn open(ctx: &Context, run: &str) -> anyhow::Result<Answers<Answer>> {
    let (record, _) = crate::run::load(ctx, run)?;
    ensure!(
        !crate::data::sealed_run(&ctx.root, &record)?,
        "the questions of {run} are sealed: its answers stay unread, and only totals are reported"
    );
    ensure!(
        !crate::author::is_on(&ctx.root) || crate::author::made_run(&ctx.root, run)?,
        "{run} is the owner's run, so its answers didn't use up practice runs and the author can't read them; \
         generate your own"
    );
    read_answers(ctx, run)
}

/// The loop in an answer, by the rule that `--stop-loops` uses.
pub fn loop_in(a: &Answer) -> Option<Loop> {
    find(&a.tokens, RULES[CHOSEN])
}

/// The questions of a run, by id.
fn questions(ctx: &Context, run: &RunRecord) -> anyhow::Result<BTreeMap<String, Problem>> {
    const FILE: &str = "problems.jsonl";
    let path = ctx.runs_dir().join(&run.id).join(FILE);
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("{}: reading {FILE} (runs from before 2026-12-22 don't have it)", run.id))?;
    ensure!(
        run.inputs.get("problems") == Some(&Fingerprint::of_bytes(content.as_bytes())),
        "{}: {FILE} was changed",
        run.id
    );
    Ok(parse_problems(&content)?.into_iter().map(|p| (p.id.clone(), p)).collect())
}

/// Part of one answer.
pub struct Part {
    pub question: String,
    pub answer: Answer,
    pub found: Option<Loop>,
    /// The tokens asked for, `end` not included.
    pub start: usize,
    pub end: usize,
}

pub fn part(ctx: &Context, run: &str, id: &str, sample: u32, from: usize, tokens: usize) -> anyhow::Result<Part> {
    let all = open(ctx, run)?;
    let answer = all.answers.into_iter().find(|a| a.id == id && a.sample == sample);
    let answer = answer.with_context(|| format!("{run} has no answer {id} sample {sample}"))?;
    let n = answer.tokens.len();
    ensure!(from < n, "this answer has only {n} tokens");
    let question = questions(ctx, &all.run)?.remove(id).with_context(|| format!("{run} has no question {id}"))?.question;
    Ok(Part { question, found: loop_in(&answer), start: from, end: n.min(from + tokens), answer })
}

/// What `label` wrote.
pub struct Labelled {
    pub file: PathBuf,
    pub texts: usize,
    /// Positions per label. The questions come on top, labelled `prompt`.
    pub positions: BTreeMap<&'static str, usize>,
    /// Answers left out because they contain an unknown token.
    pub left_out: usize,
}

/// Writes `runs/<run>/texts.jsonl` for `record`: every answer after its question.
///
/// An answer with a loop is labelled `before_loop` and `loop`, others `finished`
/// or `limit`. Of a loop only `after_loop` tokens are kept, and of an answer
/// `max_tokens`. Otherwise a few endless loops would decide every average.
pub fn label(ctx: &Context, run: &str, after_loop: usize, max_tokens: usize) -> anyhow::Result<Labelled> {
    let all = open(ctx, run)?;
    let questions = questions(ctx, &all.run)?;
    let mut out = Labelled {
        file: ctx.runs_dir().join(run).join("texts.jsonl"),
        texts: 0,
        positions: BTreeMap::new(),
        left_out: 0,
    };
    let mut lines = String::new();
    for a in &all.answers {
        let found = loop_in(a);
        let end = found.map_or(usize::MAX, |l| l.start + after_loop).min(max_tokens).min(a.tokens.len());
        // Where the loop's part begins; without one, nothing is left for it.
        let start = found.map_or(end, |l| l.start.min(end));
        let ids = &a.tokens[..end];
        if ids.is_empty() || ids.contains(&UNKNOWN_TOKEN) {
            out.left_out += 1;
            continue;
        }
        let label = match (found, a.stop) {
            (Some(_), _) => "before_loop",
            (None, Stop::Finished) => "finished",
            (None, _) => "limit",
        };
        let question = questions.get(&a.id).with_context(|| format!("{run} has no question {}", a.id))?;
        let mut spans = Vec::new();
        if start < end {
            spans.push(json!({ "start": start, "end": end, "label": "loop" }));
        }
        for (name, n) in [(label, start), ("loop", end - start)] {
            if n > 0 {
                *out.positions.entry(name).or_default() += n;
            }
        }
        let id = format!("{}-{}", a.id, a.sample);
        let line = json!({ "id": id, "prompt": render(&question.question), "ids": ids, "label": label, "spans": spans });
        lines += &format!("{line}\n");
        out.texts += 1;
    }
    ensure!(out.texts > 0, "none of the answers can be used");
    std::fs::write(&out.file, lines)?;
    Ok(out)
}
