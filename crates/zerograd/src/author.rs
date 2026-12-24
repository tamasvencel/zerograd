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

/// Sets aside practice runs for run `run` before it starts, or refuses if too few
/// are left. `answers` and `texts` are for the whole run. Continuing a run that
/// the author already paid for is free; after a refund it costs the whole run
/// again. The owner's runs can't be continued. Outside author mode it does nothing.
pub fn reserve(root: &Path, run: &str, answers: usize, texts: usize, args: &[String]) -> anyhow::Result<()> {
    if !is_on(root) {
        return Ok(());
    }
    let cost = (answers.div_ceil(ANSWERS_PER_RUN) + texts.div_ceil(TEXTS_PER_RUN)) as i64;
    Log::locked(root, |log| {
        if continues(args) && !began(log, run) {
            bail!("{run} is the owner's run: the author can only continue its own");
        }
        let cost = if paid(log, run) { 0 } else { cost };
        let used = log.practice_used();
        if used + cost > PRACTICE_LIMIT {
            bail!("practice limit: this needs {cost} practice runs, and {used} of {PRACTICE_LIMIT} are used");
        }
        log.reserve(run, args, cost)?;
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

/// Whether a command goes on with a run that is already there.
fn continues(args: &[String]) -> bool {
    args.iter().any(|w| w.starts_with("--resume") || w.starts_with("--run"))
}

/// Whether the author made this run.
fn began(log: &Log, run: &str) -> bool {
    log.entries().iter().any(|e| e.kind == Kind::Reserve && e.run.as_deref() == Some(run) && !continues(&e.args))
}

/// Whether the author began this run and practice runs are spent on it that
/// weren't given back.
fn paid(log: &Log, run: &str) -> bool {
    let refunded = |seq: u64| log.entries().iter().any(|e| e.kind == Kind::Refund && e.args[2] == seq.to_string());
    began(log, run)
        && log
            .entries()
            .iter()
            .any(|e| e.kind == Kind::Reserve && e.run.as_deref() == Some(run) && e.practice > 0 && !refunded(e.seq))
}

/// In author mode, refuses a run whose results the author didn't pay for.
pub fn check_own(root: &Path, run: &str) -> anyhow::Result<()> {
    if is_on(root) && !paid(&Log::open(root)?, run) {
        bail!("{run} is the owner's run: it didn't use up practice runs, so the author can't look into it; make your own");
    }
    Ok(())
}

/// What a file that the author hands to a command is for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Input {
    Edit,
    Questions,
    Texts,
}

/// In author mode, refuses a file that isn't one of the author's own. Commands
/// quote parts of what they can't read, so any other file could be shown that way.
pub fn check_input(root: &Path, path: &Path, input: Input) -> anyhow::Result<()> {
    if !is_on(root) {
        return Ok(());
    }
    let name = path.to_string_lossy().replace('\\', "/");
    let ending = if input == Input::Edit { ".zg" } else { ".jsonl" };
    let own = |file: &str| file.ends_with(ending) && crate::measured::valid_part(file);
    // A link could lead to any other file. A hard link looks like a plain file,
    // but the file then has more than one name.
    if let Ok(real) = root.join(path).canonicalize() {
        let plain = tidy(&root.canonicalize()?.join(path))?;
        if tidy(&real)? != plain || (real.is_file() && names(&real)? > 1) {
            bail!("{name} is a link; in author mode it has to be a file of its own");
        }
    }
    match name.split('/').collect::<Vec<_>>()[..] {
        ["edits", file] if own(file) => Ok(()),
        ["runs", run, "texts.jsonl"] if input == Input::Texts => check_own(root, run),
        _ => {
            let or = if input == Input::Texts { ", or runs/<run>/texts.jsonl from `label`" } else { "" };
            bail!("{name}: in author mode this has to be edits/<name>{ending}{or}")
        }
    }
}

/// How many names (hard links) a file has.
#[cfg(windows)]
fn names(path: &Path) -> std::io::Result<u64> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION};
    let file = std::fs::File::open(path)?;
    // SAFETY: the file is open during the call, and all zeros is a valid value of this plain struct.
    unsafe {
        let mut info: BY_HANDLE_FILE_INFORMATION = std::mem::zeroed();
        match GetFileInformationByHandle(file.as_raw_handle(), &mut info) {
            0 => Err(std::io::Error::last_os_error()),
            _ => Ok(info.nNumberOfLinks.into()),
        }
    }
}

#[cfg(unix)]
fn names(path: &Path) -> std::io::Result<u64> {
    Ok(std::os::unix::fs::MetadataExt::nlink(&std::fs::metadata(path)?))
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
