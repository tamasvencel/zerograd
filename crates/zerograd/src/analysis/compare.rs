//! `compare`: how often two models loop on the same questions, and whether the
//! difference could be chance.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead, BufReader};

use anyhow::{bail, ensure, Context as _};
use serde::de::{DeserializeOwned, IgnoredAny, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};

use crate::context::Context;
use crate::fingerprint::Fingerprint;
use crate::generate::Stop;
use crate::run::RunRecord;
use crate::stats::bootstrap;

/// An answer without its text.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct AnswerInfo {
    pub id: String,
    pub sample: u32,
    pub stop: Stop,
    #[serde(deserialize_with = "length")]
    pub tokens: usize,
}

/// Counts the numbers in a list without keeping them.
fn length<'de, D: Deserializer<'de>>(d: D) -> Result<usize, D::Error> {
    struct Count;
    impl<'de> Visitor<'de> for Count {
        type Value = usize;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a list")
        }
        fn visit_seq<S: SeqAccess<'de>>(self, mut seq: S) -> Result<usize, S::Error> {
            let mut n = 0;
            while seq.next_element::<IgnoredAny>()?.is_some() {
                n += 1;
            }
            Ok(n)
        }
    }
    d.deserialize_seq(Count)
}

/// A finished generation run. `A` is what to keep of each answer.
pub struct Answers<A = AnswerInfo> {
    pub run: RunRecord,
    pub answers: Vec<A>,
    /// Answers the run was asked for but doesn't have, for example because
    /// `--max-minutes` ended it.
    pub missing: usize,
}

/// Reads a run's answers, and refuses them if the file was changed.
pub fn read_answers<A: DeserializeOwned>(ctx: &Context, run: &str) -> anyhow::Result<Answers<A>> {
    const FILE: &str = "answers.jsonl";
    let (record, dir) = crate::run::load(ctx, run)?;
    ensure!(record.kind == "generate", "{run} is a {} run: it has no answers", record.kind);
    ensure!(record.finished.is_some(), "{run} is not finished: go on with --resume, or fetch its Kaggle job");
    let path = dir.join(FILE);
    let expected = record.outputs.get(FILE).with_context(|| format!("{run} has no {FILE}"))?;
    let actual = Fingerprint::of_file(&path).with_context(|| format!("{run}: reading {FILE}"))?;
    ensure!(actual == *expected, "{run}: {FILE} was changed");
    // Long answers make this a big file, so it is read line by line.
    let mut answers = Vec::new();
    for (i, line) in BufReader::new(std::fs::File::open(&path)?).lines().enumerate() {
        answers.push(serde_json::from_str(&line?).with_context(|| format!("{run}: {FILE} line {}", i + 1))?);
    }
    let setting = |name: &str| {
        record.settings[name].as_u64().with_context(|| format!("{run} doesn't say how many {name} it had"))
    };
    let asked = (setting("questions")? * setting("samples")?) as usize;
    Ok(Answers { missing: asked.saturating_sub(answers.len()), run: record, answers })
}

/// Per problem, in order of their ids: the share of its answers that hit the
/// limit or were cut off as loops.
pub fn loop_rates(answers: &[AnswerInfo]) -> Vec<f64> {
    per_problem(answers.iter().map(|a| (a.id.as_str(), a.stop != Stop::Finished)))
}

/// From one (problem, yes or no) per answer: the share of yes per problem, in
/// order of their ids.
pub fn per_problem<'a>(answers: impl Iterator<Item = (&'a str, bool)>) -> Vec<f64> {
    let mut problems: BTreeMap<&str, (u32, u32)> = BTreeMap::new();
    for (id, yes) in answers {
        let (count, all) = problems.entry(id).or_default();
        *count += u32::from(yes);
        *all += 1;
    }
    problems.values().map(|&(count, all)| f64::from(count) / f64::from(all)).collect()
}

/// A number and the range it could reasonably be in (95 %).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    pub value: f64,
    pub low: f64,
    pub high: f64,
}

/// The average of `values`. Pass both runs' values in the same order of
/// problems, and their difference is estimated on the same problems too.
pub fn average(values: &[f64]) -> Estimate {
    let mean = |pick: &mut dyn Iterator<Item = usize>| pick.map(|i| values[i]).sum::<f64>() / values.len() as f64;
    let (low, high) = bootstrap(values.len(), 1, &mut |pick| mean(&mut pick.iter().copied()));
    Estimate { value: mean(&mut (0..values.len())), low, high }
}

pub struct Side {
    pub run: RunRecord,
    pub rate: Estimate,
    pub finished: usize,
    /// Average tokens of the finished answers.
    pub finished_length: Option<f64>,
    /// Every answer looped, or none did.
    pub all_the_same: bool,
}

pub struct Comparison {
    pub problems: usize,
    pub answers: usize,
    pub a: Side,
    pub b: Side,
    /// B minus A.
    pub difference: Estimate,
    /// Accuracy of A, of B, and B minus A, if both runs were scored by the same
    /// scorer with the same right answers.
    pub accuracy: Option<[Estimate; 3]>,
    /// How often a checker failed, for A and for B.
    pub notes: [String; 2],
}

/// Refuses runs that differ in anything but the model, with two exceptions. Early
/// stopping: an answer that was stopped and one that hit the limit both count as a
/// loop. And thinking: the original with thinking off is one more model to compare with.
fn same_task(a: &RunRecord, b: &RunRecord) -> anyhow::Result<()> {
    let mut differences = Vec::new();
    if a.inputs.get("problems") != b.inputs.get("problems") {
        differences.push("the problems".to_string());
    }
    if a.format != b.format {
        differences.push(format!("format ({} and {})", a.format, b.format));
    }
    if a.llama_cpp != b.llama_cpp {
        differences.push("the llama.cpp version".to_string());
    }
    let empty = serde_json::Map::new();
    let (x, y) = (a.settings.as_object().unwrap_or(&empty), b.settings.as_object().unwrap_or(&empty));
    for name in x.keys().chain(y.keys()).collect::<BTreeSet<_>>() {
        if !["stop_loops", "thinking"].contains(&name.as_str()) && x.get(name) != y.get(name) {
            // Runs store settings under llama-server's names.
            let shown = if name == "n_predict" { "max-tokens" } else { name };
            differences.push(format!("{shown} ({} and {})", a.settings[name], b.settings[name]));
        }
    }
    if !differences.is_empty() {
        bail!("these runs can't be compared, because more than the model differs: {}", differences.join(", "));
    }
    Ok(())
}

pub fn compare(ctx: &Context, a: &str, b: &str) -> anyhow::Result<Comparison> {
    ensure!(a != b, "both runs are {a}: give two different ones");
    let (a, b) = (read_answers::<AnswerInfo>(ctx, a)?, read_answers::<AnswerInfo>(ctx, b)?);
    same_task(&a.run, &b.run)?;
    for x in [&a, &b] {
        // The slowest answers go missing first, and those are the loops.
        ensure!(
            x.missing == 0,
            "{} of {} answers are missing from {}, and the loop rate would look too low without them; finish it \
             with --resume first",
            x.missing,
            x.missing + x.answers.len(),
            x.run.id
        );
    }
    let ids = |x: &Answers| x.answers.iter().map(|a| (a.id.clone(), a.sample)).collect::<BTreeSet<_>>();
    ensure!(ids(&a) == ids(&b), "the two runs don't answer the same problems");
    ensure!(!a.answers.is_empty(), "the runs have no answers");

    let (rates_a, rates_b) = (loop_rates(&a.answers), loop_rates(&b.answers));
    let minus = |b: &[f64], a: &[f64]| average(&b.iter().zip(a).map(|(b, a)| b - a).collect::<Vec<_>>());
    let difference = minus(&rates_b, &rates_a);
    let scores = |x: &Answers| crate::score::load(ctx, &x.run.id).ok().flatten();
    let mut notes = [String::new(), String::new()];
    let accuracy = match (scores(&a), scores(&b)) {
        (Some(x), Some(y)) if x.scorer == y.scorer && x.key == y.key => {
            notes = [x.notes.clone(), y.notes.clone()];
            let (x, y) = (x.rates(x.first())?, y.rates(y.first())?);
            Some([average(&x), average(&y), minus(&y, &x)])
        }
        _ => None,
    };
    let answers = a.answers.len();
    let side = |x: Answers, rates: &[f64]| {
        let lengths: Vec<usize> = x.answers.iter().filter(|a| a.stop == Stop::Finished).map(|a| a.tokens).collect();
        let finished = lengths.len();
        Side {
            run: x.run,
            rate: average(rates),
            finished,
            finished_length: (finished > 0).then(|| lengths.iter().sum::<usize>() as f64 / finished as f64),
            all_the_same: finished == 0 || finished == answers,
        }
    };
    Ok(Comparison { problems: rates_a.len(), answers, a: side(a, &rates_a), b: side(b, &rates_b), difference, accuracy, notes })
}
