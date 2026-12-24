//! The exposure log: everything the weight author was shown, in order.
//!
//! `logs/exposure.jsonl` holds one JSON entry per line and is only ever added to.
//! Each entry carries the fingerprint of the line before it, so changing or
//! removing an earlier line is noticed the next time the log is opened. (The
//! newest line has nothing after it yet, so a change there isn't noticed; git
//! history covers that.)

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context as _};
use serde::{Deserialize, Serialize};

use crate::fingerprint::Fingerprint;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// What the author already knew before the project. Always entry 1.
    Prior,
    /// A command and what it printed.
    Command,
    /// Practice runs set aside, written before the runs start.
    Reserve,
    /// Practice runs given back by the owner.
    Refund,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Entry {
    /// 1, 2, 3, ...
    pub seq: u64,
    pub time: String,
    pub kind: Kind,
    /// The command line, without the program's name.
    pub args: Vec<String>,
    /// Files the command was given, with their fingerprints at that moment.
    pub inputs: BTreeMap<String, Fingerprint>,
    /// Exactly what was shown.
    pub output: String,
    pub exit: i32,
    /// Practice runs used by this entry (negative for a refund).
    pub practice: i64,
    /// The run they were set aside for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<String>,
    /// Fingerprint of the previous line; none for entry 1.
    pub prev: Option<Fingerprint>,
}

static QUIET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turns off progress lines. They aren't logged, so the author must not see them.
pub fn no_progress() {
    QUIET.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Says how far a long command is, on stderr.
pub fn progress(line: std::fmt::Arguments) {
    if !QUIET.load(std::sync::atomic::Ordering::Relaxed) {
        eprintln!("{line}");
    }
}

pub struct Log {
    path: PathBuf,
    entries: Vec<Entry>,
    last_line: Option<Fingerprint>,
}

impl Log {
    /// Reads the log and checks every link of the chain. A missing file is an empty log.
    pub fn open(root: &Path) -> anyhow::Result<Log> {
        let path = root.join("logs").join("exposure.jsonl");
        let mut log = Log { path, entries: Vec::new(), last_line: None };
        let text = match std::fs::read_to_string(&log.path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(log),
            Err(e) => return Err(e).with_context(|| format!("reading {}", log.path.display())),
        };
        for (i, line) in text.lines().enumerate() {
            let n = i + 1;
            let entry: Entry = serde_json::from_str(line)
                .with_context(|| format!("{} line {n} is not a valid entry", log.path.display()))?;
            if entry.seq != n as u64 || entry.prev != log.last_line {
                bail!(
                    "{} line {n} doesn't follow from the line before it: the log was changed",
                    log.path.display()
                );
            }
            log.last_line = Some(Fingerprint::of_bytes(line.as_bytes()));
            log.entries.push(entry);
        }
        Ok(log)
    }

    /// Opens the log while no other zerograd process can, and runs `f` on it.
    /// All writing goes through here, so two commands can't claim the same line.
    pub fn locked<T>(root: &Path, f: impl FnOnce(&mut Log) -> anyhow::Result<T>) -> anyhow::Result<T> {
        let dir = root.join("logs");
        std::fs::create_dir_all(&dir)?;
        let lock = std::fs::File::create(dir.join("exposure.lock"))?;
        lock.lock()?; // released when `lock` is dropped
        f(&mut Log::open(root)?)
    }

    /// Adds one entry, on disk before this returns, and gives back its number.
    #[allow(clippy::too_many_arguments)]
    pub fn append(
        &mut self,
        kind: Kind,
        args: &[String],
        inputs: BTreeMap<String, Fingerprint>,
        output: &str,
        exit: i32,
        practice: i64,
    ) -> anyhow::Result<u64> {
        let entry = Entry {
            seq: self.entries.len() as u64 + 1,
            time: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
            kind,
            args: args.to_vec(),
            inputs,
            output: output.to_string(),
            exit,
            practice,
            run: None,
            prev: self.last_line.clone(),
        };
        self.add(entry)
    }

    /// Sets practice runs aside for run `run`.
    pub fn reserve(&mut self, run: &str, args: &[String], practice: i64) -> anyhow::Result<u64> {
        let entry = Entry {
            seq: self.entries.len() as u64 + 1,
            time: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
            kind: Kind::Reserve,
            args: args.to_vec(),
            inputs: BTreeMap::new(),
            output: String::new(),
            exit: 0,
            practice,
            run: Some(run.to_string()),
            prev: self.last_line.clone(),
        };
        self.add(entry)
    }

    fn add(&mut self, entry: Entry) -> anyhow::Result<u64> {
        let line = serde_json::to_string(&entry)?;
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&self.path)?;
        file.write_all(format!("{line}\n").as_bytes())?;
        file.sync_all()?;
        self.last_line = Some(Fingerprint::of_bytes(line.as_bytes()));
        self.entries.push(entry);
        Ok(self.entries.len() as u64)
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// Practice runs used so far, refunds taken off.
    pub fn practice_used(&self) -> i64 {
        self.entries.iter().map(|e| e.practice).sum()
    }
}
