//! Author mode: the rules that hold while Claude writes weights.
//!
//! It is on while the file `logs/author-mode` exists. While it is on:
//! - every command and its output goes into the exposure log before it is shown;
//! - generating and reading use up practice runs, and there are 50 in total;
//! - answers can only be read if the author paid for them with practice runs;
//! - paths inside `data/sealed/` are refused, and so are copies of those files;
//! - commands that belong to the owner are refused.

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use anyhow::{bail, Context as _};

use crate::log::{Kind, Log};

pub const PRACTICE_LIMIT: i64 = 50;
/// One practice run covers up to this many generated answers...
pub const ANSWERS_PER_RUN: usize = 512;
/// ...or up to this many texts read.
pub const TEXTS_PER_RUN: usize = 1024;

fn marker(root: &Path) -> PathBuf {
    root.join("logs").join("author-mode")
}

pub fn is_on(root: &Path) -> bool {
    marker(root).exists()
}

/// Turns author mode on. The first time, `knows` must hold what the author
/// already knew; it becomes entry 1 of the log.
pub fn turn_on(root: &Path, knows: Option<&Path>) -> anyhow::Result<()> {
    Log::locked(root, |log| {
        match (log.entries().is_empty(), knows) {
            (true, None) => bail!("the log is empty: give --knows <file>, a text saying what the author already knows"),
            (false, Some(_)) => bail!("the log already starts with what the author knew; leave out --knows"),
            (true, Some(file)) => {
                let text = std::fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?;
                log.append(Kind::Prior, &[], BTreeMap::new(), &text, 0, 0)?;
            }
            (false, None) => {}
        }
        std::fs::write(marker(root), "Author mode is on. End it with: zerograd author stop\n")?;
        Ok(())
    })
}

/// Turns author mode off. Only `main.rs` calls this, after the owner confirms in a terminal.
pub fn turn_off(root: &Path) -> anyhow::Result<()> {
    std::fs::remove_file(marker(root)).context("author mode is not on")
}

/// Sets aside practice runs before a run starts, or refuses if too few are left.
/// Outside author mode it does nothing.
pub fn reserve(root: &Path, answers: usize, texts: usize, args: &[String]) -> anyhow::Result<()> {
    if !is_on(root) {
        return Ok(());
    }
    let cost = (answers.div_ceil(ANSWERS_PER_RUN) + texts.div_ceil(TEXTS_PER_RUN)) as i64;
    Log::locked(root, |log| {
        let used = log.practice_used();
        if used + cost > PRACTICE_LIMIT {
            bail!("practice limit: this needs {cost} practice runs, and {used} of {PRACTICE_LIMIT} are used");
        }
        log.append(Kind::Reserve, args, BTreeMap::new(), "", 0, cost)?;
        Ok(())
    })
}

/// Gives back the practice runs of entry `seq`, for a run whose results nobody saw.
pub fn refund(root: &Path, seq: u64, why: &str) -> anyhow::Result<i64> {
    Log::locked(root, |log| {
        let args = ["author", "refund", &seq.to_string(), "--why", why].map(String::from);
        let cost = match log.entries().iter().find(|e| e.seq == seq) {
            Some(e) if e.kind == Kind::Reserve => e.practice,
            _ => bail!("entry {seq} didn't set aside any practice runs"),
        };
        if log.entries().iter().any(|e| e.kind == Kind::Refund && e.args[2] == args[2]) {
            bail!("entry {seq} was already refunded");
        }
        log.append(Kind::Refund, &args, BTreeMap::new(), "", 0, -cost)?;
        Ok(cost)
    })
}

/// Whether the author generated this run, according to the log: a `generate` or
/// `job make` command printed its name. Continuing the owner's run with
/// `--resume` doesn't count.
pub fn made_run(root: &Path, run: &str) -> anyhow::Result<bool> {
    Ok(Log::open(root)?.entries().iter().any(|e| {
        let words: Vec<&str> = e.args.iter().map(String::as_str).collect();
        e.kind == Kind::Command
            && matches!(words[..], ["generate", ..] | ["job", "make", ..])
            && !words.iter().any(|w| w.starts_with("--resume"))
            && e.output.lines().any(|l| l.strip_prefix("run:").is_some_and(|name| name.trim() == run))
    }))
}

/// Resolves `.` and `..` by name, without needing the file to exist.
fn tidy(path: &Path) -> anyhow::Result<PathBuf> {
    let mut out = PathBuf::new();
    for part in std::path::absolute(path)?.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    // Windows ignores upper and lower case in file names.
    Ok(if cfg!(windows) { PathBuf::from(out.to_string_lossy().to_lowercase()) } else { out })
}

/// In author mode, refuses a path inside `data/sealed/`, also one that gets
/// there through `..` or a link, and a copy of a sealed file anywhere else.
pub fn check_path(root: &Path, path: &Path) -> anyhow::Result<()> {
    if !is_on(root) {
        return Ok(());
    }
    let (sealed, path) = (root.join("data").join("sealed"), root.join(path));
    let by_name = tidy(&path)?.starts_with(tidy(&sealed)?);
    let by_link = match (path.canonicalize(), sealed.canonicalize()) {
        (Ok(p), Ok(s)) => p.starts_with(s),
        _ => false,
    };
    let by_content = || match path.is_file() {
        true => crate::data::is_sealed(root, &crate::fingerprint::Fingerprint::of_file(&path)?),
        false => Ok(false),
    };
    if by_name || by_link || by_content()? {
        bail!("{} is sealed: the author must not see it", path.display());
    }
    Ok(())
}
