//! `brief`: where the project stands, for the start of an authoring session.
//! It never shows questions or answers. Something damaged gets a line saying
//! so, and the rest is still shown.

use std::path::{Path, PathBuf};

use crate::context::Context;
use crate::fingerprint::Fingerprint;
use crate::log::Log;

/// How many of each kind are shown, the newest first.
const SHOWN: usize = 8;

/// The names inside a folder, the last in order first. For runs that is the
/// newest, because their names start with the time.
fn names(dir: &Path) -> Vec<String> {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    let mut names: Vec<String> = entries.map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    names.retain(|n| !n.starts_with('.'));
    // Runs of the same second end in -2, -3 and so on, and -10 is newer than -9.
    let parts = |n: &String| n.split('-').map(|p| (p.parse::<u64>().ok(), p.to_string())).collect::<Vec<_>>();
    names.sort_by_cached_key(|n| std::cmp::Reverse(parts(n)));
    names
}

fn model_name(ctx: &Context, id: &Fingerprint) -> String {
    if *id == ctx.base.id { "base".into() } else { id.short().into() }
}

fn run_line(ctx: &Context, id: &str) -> anyhow::Result<String> {
    let (r, dir) = crate::run::load(ctx, id)?;
    let start = format!("{id}: {}", model_name(ctx, &r.release));
    if r.finished.is_none() {
        let place = if dir.join("job").exists() { " (a Kaggle job)" } else { "" };
        return Ok(format!("{start}, {}, not finished{place}", r.kind));
    }
    if r.kind == "train" {
        let names = crate::train::names(&r)?;
        let done = names.iter().filter(|n| crate::train::is_done(&dir, n)).count();
        return Ok(format!("{start}, train, {done} of {} trainings done", names.len()));
    }
    if r.kind != "generate" {
        return Ok(format!("{start}, {}, {} texts", r.kind, r.settings["texts"]));
    }
    if crate::author::is_on(&ctx.root) && crate::data::sealed_run(&ctx.root, &r)? {
        return Ok(format!("{start}, a run on sealed test questions"));
    }
    let a = super::compare::read_answers::<super::compare::AnswerInfo>(ctx, id)?;
    let n = a.answers.len();
    if a.missing > 0 || n == 0 {
        return Ok(format!("{start}, {} of {} answers missing", a.missing, a.missing + n));
    }
    let rates = super::compare::loop_rates(&a.answers);
    let rate = 100.0 * rates.iter().sum::<f64>() / rates.len() as f64;
    let right = match crate::score::load(ctx, id) {
        Ok(Some(s)) => {
            let rates = s.rates(s.first())?;
            format!(", {:.1} % right", 100.0 * rates.iter().sum::<f64>() / rates.len() as f64)
        }
        _ => String::new(),
    };
    Ok(format!("{start}, {n} answers, limit {} tokens, loop rate {rate:.1} %{right}", r.settings["n_predict"]))
}

fn release_line(ctx: &Context, id: &str) -> anyhow::Result<String> {
    let (r, _) = crate::release::load_release(ctx, id)?;
    let author = r.author.map_or("nobody (imported)".into(), |a| a.model);
    let label = format!("{:?}", r.label).to_lowercase();
    Ok(format!("{id}: from {}, {label}, {} weights, by {author}", model_name(ctx, &r.parent), r.changed_weights))
}

/// `runs/<run>/vectors/*`, as (reference, file), the newest run first.
fn vectors(ctx: &Context, runs: &[String]) -> Vec<(String, PathBuf)> {
    let of_run = |run: &String| {
        let dir = ctx.runs_dir().join(run).join("vectors");
        let files = names(&dir).into_iter();
        files.filter_map(|f| Some((format!("{run}/{}", f.strip_suffix(".safetensors")?), dir.join(&f)))).collect::<Vec<_>>()
    };
    // The author can't use the owner's vectors, so they aren't offered.
    runs.iter().filter(|r| crate::author::check_own(&ctx.root, r).is_ok()).flat_map(of_run).collect()
}

/// A heading, up to `SHOWN` lines, and how many are left out.
fn section<T>(out: &mut Vec<String>, title: &str, items: &[T], line: impl Fn(&T) -> String) {
    out.push(String::new());
    out.push(if items.is_empty() { format!("{title}: none") } else { format!("{title}:") });
    // Error messages can have several lines.
    out.extend(items.iter().take(SHOWN).map(|i| format!("  {}", line(i).replace('\n', " "))));
    if items.len() > SHOWN {
        out.push(format!("  and {} older", items.len() - SHOWN));
    }
}

pub fn brief(ctx: &Context) -> Vec<String> {
    let practice = match Log::open(&ctx.root) {
        Ok(log) => format!("{} of {} used", log.practice_used(), crate::author::PRACTICE_LIMIT),
        Err(e) => format!("{e:#}"),
    };
    let mut out = vec![format!("practice runs: {}", practice.replace('\n', " "))];

    let runs = names(&ctx.runs_dir());
    section(&mut out, "runs", &runs, |id| run_line(ctx, id).unwrap_or_else(|e| format!("{id}: {e:#}")));
    section(&mut out, "measured vectors", &vectors(ctx, &runs), |(name, file)| match Fingerprint::of_file(file) {
        Ok(fingerprint) => format!("{name} {fingerprint}"),
        Err(e) => format!("{name}: {e:#}"),
    });

    // Release names say nothing about time, so their records decide. A damaged
    // one comes first.
    let created = |id: &String| {
        let text = std::fs::read_to_string(ctx.releases_dir().join(id).join("release.json")).ok()?;
        let record: serde_json::Value = serde_json::from_str(&text).ok()?;
        record["created"].as_str().map(String::from)
    };
    let mut releases: Vec<_> = names(&ctx.releases_dir()).into_iter().map(|id| (created(&id), id)).collect();
    releases.sort_by(|a, b| (a.0.is_some(), &b.0, &a.1).cmp(&(b.0.is_some(), &a.0, &b.1)));
    section(&mut out, "releases", &releases, |(_, id)| release_line(ctx, id).unwrap_or_else(|e| format!("{id}: {e:#}")));
    out
}
