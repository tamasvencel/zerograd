//! Turns the text of a `.zg` file into an `EditFile`, or a list of every error found.
//!
//! Three steps:
//! 1. **Split into items.** An item starts on a line whose first word is a keyword
//!    (`parent:`, `author:`, `vector`, `set`, `fill`, `scale`, `remove`, `add`, `why:`)
//!    and continues onto the next lines while a `[` is still open, so lists may span
//!    lines. Blank lines and lines starting with `#` are skipped.
//! 2. **Parse each item** with the pest grammar for its keyword. A bad item gives an
//!    error with its line; the other items are still checked, so the author sees
//!    every problem at once.
//! 3. **Check the structure:** the header (parent, author) comes first, and every
//!    vector and statement is followed by a non-empty `why:` line.

use pest::iterators::Pair;
use pest::Parser;
use pest_derive::Parser;

use super::ast::*;
use crate::fingerprint::Fingerprint;

#[derive(Parser)]
#[grammar = "edit/grammar.pest"]
struct ZgParser;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Parent,
    Author,
    Why,
    Vector,
    Set,
    Fill,
    Scale,
    Remove,
    Add,
}

/// One item: its kind, the line it starts on, and its text (possibly several lines).
struct Item {
    kind: Option<Kind>, // None = unknown first word
    line: usize,
    text: String,
    /// A `[` in it is never closed (already reported; the item is skipped).
    unclosed: bool,
}

/// How many `[` are still open at the end of `s` (brackets inside quotes don't count).
fn open_brackets(s: &str, mut depth: i64) -> i64 {
    let mut in_quote = false;
    for c in s.chars() {
        match c {
            '"' => in_quote = !in_quote,
            '[' if !in_quote => depth += 1,
            ']' if !in_quote => depth -= 1,
            _ => {}
        }
    }
    depth
}

fn kind_of(trimmed: &str) -> Option<Kind> {
    for (prefix, kind) in [("parent:", Kind::Parent), ("author:", Kind::Author), ("why:", Kind::Why)] {
        if trimmed.starts_with(prefix) {
            return Some(kind);
        }
    }
    let first = trimmed.split_whitespace().next().unwrap_or("");
    Some(match first {
        "vector" => Kind::Vector,
        "set" => Kind::Set,
        "fill" => Kind::Fill,
        "scale" => Kind::Scale,
        "remove" => Kind::Remove,
        "add" => Kind::Add,
        _ => return None,
    })
}

fn split_items(text: &str, errors: &mut Vec<EditError>) -> Vec<Item> {
    let mut items: Vec<Item> = Vec::new();
    let mut depth = 0i64; // open brackets of the last item
    for (i, raw) in text.split('\n').enumerate() {
        let line = i + 1;
        let trimmed = raw.trim();
        if depth > 0 {
            // Still inside a list: this line belongs to the previous item. A comment
            // leaves an empty line behind, so that later lines keep their numbers.
            let last = items.last_mut().expect("depth > 0 implies an item");
            last.text.push('\n');
            if trimmed.starts_with('#') {
                continue;
            }
            last.text.push_str(raw);
            depth = open_brackets(raw, depth);
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let kind = kind_of(trimmed);
        // A why line is free text: brackets in it mean nothing.
        depth = if kind == Some(Kind::Why) { 0 } else { open_brackets(trimmed, 0) };
        items.push(Item { kind, line, text: trimmed.to_string(), unclosed: false });
    }
    if depth > 0 {
        let last = items.last_mut().expect("depth > 0 implies an item");
        last.unclosed = true;
        errors.push(EditError { line: last.line, message: "a `[` is never closed".into() });
    }
    items
}

/// Friendlier names for grammar rules in error messages.
fn rule_name(r: &Rule) -> String {
    match r {
        Rule::number => "a number".into(),
        Rule::uint => "a whole number".into(),
        Rule::number_list => "a list like [1.0, 2.0]".into(),
        Rule::uint_list => "a list like [3, 7]".into(),
        Rule::ident => "a vector name".into(),
        Rule::tensor_name => "a tensor name".into(),
        Rule::target => "a tensor with an index, like T[0, 1]".into(),
        Rule::index_part => "an index (i, a:b or :)".into(),
        Rule::release_ref => "a release id (at least 12 hex letters, optionally after sha256:)".into(),
        Rule::fingerprint => "a fingerprint (sha256: plus 64 lowercase hex letters)".into(),
        Rule::quoted => "a quoted reference like \"r0001/name\"".into(),
        Rule::EOI => "the end of the statement".into(),
        Rule::kw_from => "`from`".into(),
        Rule::kw_to => "`to`".into(),
        Rule::kw_columns => "`columns`".into(),
        Rule::kw_strength => "`strength`".into(),
        Rule::kw_by => "`by`".into(),
        Rule::kw_typed | Rule::typed => "`typed`".into(),
        Rule::kw_measured | Rule::measured => "`measured`".into(),
        Rule::kw_effort => "`effort`".into(),
        Rule::kw_base => "`base`".into(),
        other => format!("{other:?}"),
    }
}

/// What one parsed item means.
enum Built {
    Parent(ParentRef),
    Author(Author),
    Vector { name: String, source: VectorSource },
    Op(Op),
}

/// An error inside an item: the line within the item (from 1) and a message.
type ItemError = (usize, String);

fn rel_line(p: &Pair<Rule>) -> usize {
    p.line_col().0
}

fn to_f32(p: Pair<Rule>) -> Result<f32, ItemError> {
    let s = p.as_str();
    let v: f32 = s.parse().map_err(|_| (rel_line(&p), format!("`{s}` is not a number")))?;
    if !v.is_finite() {
        return Err((rel_line(&p), format!("`{s}` is too large for f32")));
    }
    Ok(v)
}

fn to_usize(p: Pair<Rule>) -> Result<usize, ItemError> {
    let s = p.as_str();
    s.parse().map_err(|_| (rel_line(&p), format!("`{s}` is too large for an index")))
}

fn numbers(list: Pair<Rule>) -> Result<Vec<f32>, ItemError> {
    list.into_inner().map(to_f32).collect()
}

fn uints(list: Pair<Rule>) -> Result<Vec<usize>, ItemError> {
    list.into_inner().map(to_usize).collect()
}

fn target(p: Pair<Rule>) -> Result<Target, ItemError> {
    let mut inner = p.into_inner();
    let tensor = inner.next().unwrap().as_str().to_string();
    let mut index = Vec::new();
    for part in inner {
        let part = part.into_inner().next().unwrap(); // range | all | uint
        index.push(match part.as_rule() {
            Rule::all => IndexPart::All,
            Rule::uint => IndexPart::At(to_usize(part)?),
            Rule::range => {
                let line = rel_line(&part);
                let mut ab = part.into_inner();
                let a = to_usize(ab.next().unwrap())?;
                let b = to_usize(ab.next().unwrap())?;
                if a >= b {
                    return Err((line, format!("range {a}:{b} is empty (it covers {a} up to, not including, {b})")));
                }
                IndexPart::Range(a, b)
            }
            r => unreachable!("index part {r:?}"),
        });
    }
    Ok(Target { tensor, index })
}

/// Walks the parse tree of one item. Children come in grammar order; keywords
/// (kw_*) are skipped.
fn build(item: Pair<Rule>) -> Result<Built, ItemError> {
    let rule = item.as_rule();
    let mut parts = item.into_inner().filter(|p| {
        !matches!(
            p.as_rule(),
            Rule::EOI
                | Rule::kw_from
                | Rule::kw_to
                | Rule::kw_columns
                | Rule::kw_strength
                | Rule::kw_by
                | Rule::kw_effort
        )
    });
    let mut next = || parts.next().expect("grammar guarantees this part");
    Ok(match rule {
        Rule::parent_item => {
            let p = next();
            Built::Parent(match p.as_rule() {
                Rule::kw_base => ParentRef::Base,
                _ => ParentRef::Release(p.as_str().to_string()),
            })
        }
        Rule::author_item => {
            let model = next().as_str().to_string();
            let effort = next().as_str().to_string();
            Built::Author(Author { model, effort })
        }
        Rule::vector_item => {
            let name = next().as_str().to_string();
            let src = next();
            let source = match src.as_rule() {
                Rule::typed => {
                    let list = src.into_inner().find(|p| p.as_rule() == Rule::number_list).unwrap();
                    VectorSource::Typed(numbers(list)?)
                }
                Rule::measured => {
                    let mut m = src.into_inner().filter(|p| p.as_rule() != Rule::kw_measured);
                    let quoted = m.next().unwrap();
                    let line = rel_line(&quoted);
                    let reference = quoted.into_inner().next().unwrap().as_str().to_string();
                    if reference.is_empty() {
                        return Err((line, "the measured reference is empty".into()));
                    }
                    let fp = m.next().unwrap();
                    let fingerprint: Fingerprint =
                        fp.as_str().parse().map_err(|e| (rel_line(&fp), format!("{e}")))?;
                    VectorSource::Measured { reference, fingerprint }
                }
                r => unreachable!("vector source {r:?}"),
            };
            Built::Vector { name, source }
        }
        Rule::set_item => {
            let target = target(next())?;
            let v = next();
            let value = match v.as_rule() {
                Rule::number => Value::Scalar(to_f32(v)?),
                _ => Value::List(numbers(v)?),
            };
            Built::Op(Op::Set { target, value })
        }
        Rule::fill_item => Built::Op(Op::Fill { target: target(next())?, value: to_f32(next())? }),
        Rule::scale_item => Built::Op(Op::Scale { target: target(next())?, factor: to_f32(next())? }),
        Rule::remove_item | Rule::add_item => {
            let vector = next().as_str().to_string();
            let tensor = next().as_str().to_string();
            let columns = uints(next())?;
            let strength = to_f32(next())?;
            if columns.is_empty() {
                return Err((1, "the column list is empty".into()));
            }
            if rule == Rule::remove_item {
                Built::Op(Op::Remove { vector, tensor, columns, strength })
            } else {
                Built::Op(Op::Add { vector, tensor, columns, strength })
            }
        }
        r => unreachable!("item rule {r:?}"),
    })
}

fn parse_item(it: &Item, kind: Kind) -> Result<Built, EditError> {
    let rule = match kind {
        Kind::Parent => Rule::parent_item,
        Kind::Author => Rule::author_item,
        Kind::Vector => Rule::vector_item,
        Kind::Set => Rule::set_item,
        Kind::Fill => Rule::fill_item,
        Kind::Scale => Rule::scale_item,
        Kind::Remove => Rule::remove_item,
        Kind::Add => Rule::add_item,
        Kind::Why => unreachable!("why lines are not parsed with the grammar"),
    };
    match ZgParser::parse(rule, &it.text) {
        Ok(mut pairs) => build(pairs.next().unwrap())
            .map_err(|(rel, message)| EditError { line: it.line + rel - 1, message }),
        Err(e) => {
            let rel = match e.line_col {
                pest::error::LineColLocation::Pos((l, _)) | pest::error::LineColLocation::Span((l, _), _) => l,
            };
            let e = e.renamed_rules(rule_name);
            Err(EditError { line: it.line + rel - 1, message: e.variant.message().into_owned() })
        }
    }
}

/// Parses an edit file. Returns every error found, sorted by line.
pub fn parse_edit(text: &str) -> Result<EditFile, Vec<EditError>> {
    // Files saved on Windows: drop a UTF-8 byte-order mark and treat CRLF as LF.
    let text = text.strip_prefix('\u{feff}').unwrap_or(text).replace("\r\n", "\n");
    let mut errors = Vec::new();
    let items = split_items(&text, &mut errors);

    let mut parent = None;
    let mut parent_line = 0;
    let mut author = None;
    let mut vectors = Vec::new();
    let mut statements = Vec::new();
    let mut body_started = false;
    // The vector or statement waiting for its why line. `None` inside = it failed to parse.
    let mut pending: Option<(usize, Option<Built>)> = None;

    let missing_why = |line: usize| EditError { line, message: "missing `why:` line after this".into() };

    for it in &items {
        let Some(kind) = it.kind else {
            if let Some((line, _)) = pending.take() {
                errors.push(missing_why(line));
            }
            let word = it.text.split_whitespace().next().unwrap_or("");
            errors.push(EditError { line: it.line, message: format!("unknown statement `{word}`") });
            // Its why line (if any) belongs to it; don't report that one too.
            pending = Some((it.line, None));
            continue;
        };
        if kind == Kind::Why {
            let why = it.text["why:".len()..].trim().to_string();
            match pending.take() {
                None => errors.push(EditError { line: it.line, message: "`why:` without a statement before it".into() }),
                Some(_) if why.is_empty() => errors.push(EditError { line: it.line, message: "empty `why:`".into() }),
                Some((line, Some(Built::Vector { name, source }))) => vectors.push(VectorDecl { name, source, why, line }),
                Some((line, Some(Built::Op(op)))) => statements.push(Statement { op, why, line }),
                Some(_) => {} // the statement had an error, already reported
            }
            continue;
        }
        if let Some((line, _)) = pending.take() {
            errors.push(missing_why(line));
        }
        if it.unclosed {
            continue; // already reported; it runs to the end of the file
        }
        let built = parse_item(it, kind).map_err(|e| errors.push(e)).ok();
        match kind {
            Kind::Parent | Kind::Author => {
                if body_started {
                    errors.push(EditError { line: it.line, message: "`parent:` and `author:` must come before any vector or statement".into() });
                }
                if kind == Kind::Parent {
                    parent_line = it.line;
                }
                let slot_taken = match built {
                    Some(Built::Parent(p)) => parent.replace(p).is_some(),
                    Some(Built::Author(a)) => author.replace(a).is_some(),
                    _ => false,
                };
                if slot_taken {
                    errors.push(EditError { line: it.line, message: "this header line appears twice".into() });
                }
            }
            _ => {
                body_started = true;
                pending = Some((it.line, built));
            }
        }
    }
    if let Some((line, _)) = pending {
        errors.push(missing_why(line));
    }
    if parent.is_none() && !items.iter().any(|i| i.kind == Some(Kind::Parent)) {
        errors.push(EditError { line: 0, message: "missing `parent:` line (e.g. `parent: base`)".into() });
    }
    if author.is_none() && !items.iter().any(|i| i.kind == Some(Kind::Author)) {
        errors.push(EditError { line: 0, message: "missing `author:` line (e.g. `author: claude-opus-5-6, effort max`)".into() });
    }

    if !errors.is_empty() {
        errors.sort_by_key(|e| e.line);
        return Err(errors);
    }
    Ok(EditFile { parent: parent.unwrap(), parent_line, author: author.unwrap(), vectors, statements })
}
