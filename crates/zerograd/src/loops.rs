//! Noticing that an answer repeats itself.
//!
//! A token is *repeated* if the 16 tokens ending with it already appeared, in
//! the same order, earlier in the answer. When nearly all of the last few
//! thousand tokens are repeated, the answer is in a loop. This works for loops
//! of any length, also when a word changes here and there.

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::hash::{DefaultHasher, Hasher};

use crate::generate::{Answer, Stop, Watch, UNKNOWN_TOKEN};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rule {
    /// How many tokens in a row must have appeared before.
    pub ngram: usize,
    /// How many of the last tokens are looked at.
    pub window: usize,
    /// The share of them that must be repeated.
    pub share: f64,
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{:.0} % of the last {} tokens are repeated", 100.0 * self.share, self.window)
    }
}

/// From the quickest to the most careful. Fixed before any result was seen.
pub const RULES: [Rule; 3] = [
    Rule { ngram: 16, window: 2048, share: 0.90 },
    Rule { ngram: 16, window: 4096, share: 0.95 },
    Rule { ngram: 16, window: 8192, share: 0.99 },
];

/// The rule that `--stop-loops` uses, a position in `RULES`. The early-stop
/// check decides it: docs/results/m4-early-stop-check.md.
pub const CHOSEN: usize = 0;

/// Reads an answer token by token. Each token takes the same short time,
/// however long the answer is.
pub struct Detector {
    rule: Rule,
    /// The last `ngram` tokens.
    last: VecDeque<i32>,
    /// Every sequence of `ngram` tokens so far, as a hash.
    seen: HashSet<u64>,
    /// For each of the last `window` tokens: is it repeated?
    window: VecDeque<bool>,
    /// How many of them are.
    repeated: usize,
    noticed: bool,
}

impl Detector {
    pub fn new(rule: Rule) -> Detector {
        Detector {
            rule,
            last: VecDeque::new(),
            seen: HashSet::new(),
            window: VecDeque::new(),
            repeated: 0,
            noticed: false,
        }
    }

    /// Returns `true` from the first moment the rule holds.
    pub fn push(&mut self, token: i32) -> bool {
        self.step(token);
        self.noticed
    }

    /// Reads a token and says whether it is repeated.
    fn step(&mut self, token: i32) -> bool {
        if token == UNKNOWN_TOKEN {
            // It could be any token, so no sequence with it counts.
            self.last.clear();
        } else {
            self.last.push_back(token);
            if self.last.len() > self.rule.ngram {
                self.last.pop_front();
            }
        }
        let repeated = self.last.len() == self.rule.ngram && {
            let mut hash = DefaultHasher::new();
            self.last.iter().for_each(|&t| hash.write_i32(t));
            !self.seen.insert(hash.finish())
        };
        self.window.push_back(repeated);
        self.repeated += usize::from(repeated);
        if self.window.len() > self.rule.window {
            self.repeated -= usize::from(self.window.pop_front() == Some(true));
        }
        self.noticed |= self.window.len() == self.rule.window
            && self.repeated as f64 >= self.rule.share * self.rule.window as f64;
        repeated
    }
}

impl Watch for Detector {
    fn token(&mut self, id: i32) -> bool {
        self.push(id)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Loop {
    /// Where the repeating begins. The first round isn't repeated yet, so it
    /// counts as normal text.
    pub start: usize,
    /// How many tokens had been read when the loop was noticed.
    pub noticed: usize,
}

/// Looks for a loop in a whole answer.
pub fn find(tokens: &[i32], rule: Rule) -> Option<Loop> {
    let mut detector = Detector::new(rule);
    let mut repeated = Vec::new();
    for &token in tokens {
        repeated.push(detector.step(token));
        if detector.noticed {
            break;
        }
    }
    if !detector.noticed {
        return None;
    }
    // Going back from the end, a repeated token counts +1 and a new one -3; the
    // loop starts where the total is highest. So it is at least three quarters
    // repeated from its start on, and a short new stretch inside doesn't end it.
    // (A long passage copied once shortly before the loop can count as part of it.)
    let (mut start, mut total, mut best) = (repeated.len(), 0i64, 0i64);
    for (i, &r) in repeated.iter().enumerate().rev() {
        total += if r { 1 } else { -3 };
        if total > best {
            (start, best) = (i, total);
        }
    }
    // The first repeated token ends a sequence that was already all repeated.
    Some(Loop { start: start.saturating_sub(rule.ngram - 1), noticed: repeated.len() })
}

/// The early-stop check says nothing with fewer loops than this.
pub const ENOUGH_LOOPS: usize = 300;

/// What a rule would have done to answers that were generated without it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckResult {
    pub answers: usize,
    /// Answers in which the rule sees a loop.
    pub flagged: usize,
    /// Flagged answers that finished by themselves. Stopping them would have been a mistake.
    pub finished_anyway: usize,
    /// Answers that reached the token limit without being flagged.
    pub missed: usize,
    pub tokens: u64,
    pub tokens_with_stopping: u64,
}

impl CheckResult {
    /// Fewer than 1 % of the flagged answers finished, and there were enough of them.
    pub fn passes(&self) -> bool {
        self.flagged >= ENOUGH_LOOPS && 100 * self.finished_anyway < self.flagged
    }
}

pub fn check(answers: &[Answer], rule: Rule) -> CheckResult {
    let mut c = CheckResult {
        answers: answers.len(),
        flagged: 0,
        finished_anyway: 0,
        missed: 0,
        tokens: 0,
        tokens_with_stopping: 0,
    };
    for a in answers {
        let found = find(&a.tokens, rule);
        c.flagged += usize::from(found.is_some());
        c.finished_anyway += usize::from(found.is_some() && a.stop == Stop::Finished);
        c.missed += usize::from(found.is_none() && a.stop == Stop::Limit);
        c.tokens += a.tokens.len() as u64;
        c.tokens_with_stopping += found.map_or(a.tokens.len(), |l| l.noticed) as u64;
    }
    c
}
