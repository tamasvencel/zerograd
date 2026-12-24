//! The edit file after parsing: plain data, no checks against the model yet
//! (that is `check`, Task 7). Line numbers count from 1.

use crate::fingerprint::Fingerprint;

#[derive(Debug, Clone, PartialEq)]
pub struct EditFile {
    pub parent: ParentRef,
    pub parent_line: usize,
    pub author: Author,
    pub vectors: Vec<VectorDecl>,
    pub statements: Vec<Statement>,
}

/// What the edit applies to.
#[derive(Debug, Clone, PartialEq)]
pub enum ParentRef {
    /// The original model.
    Base,
    /// An earlier release: `sha256:` plus at least 12 hex letters (a short id is allowed).
    Release(String),
}

/// Who wrote the edit: model name and reasoning effort.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Author {
    pub model: String,
    pub effort: String,
}

/// `vector <name> = typed [...]` or `vector <name> = measured "<run>/<name>" sha256:...`.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorDecl {
    pub name: String,
    pub source: VectorSource,
    pub why: String,
    pub line: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum VectorSource {
    /// Numbers the author typed into the file.
    Typed(Vec<f32>),
    /// A vector zerograd measured, pinned by the fingerprint of its file.
    Measured { reference: String, fingerprint: Fingerprint },
}

/// One change to the weights, with its reason.
#[derive(Debug, Clone, PartialEq)]
pub struct Statement {
    pub op: Op,
    pub why: String,
    pub line: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// `set T[i, j] = x` or `set T[a:b, j] = [x, ...]`.
    Set { target: Target, value: Value },
    /// `fill T[...] = x`: one value over a slice.
    Fill { target: Target, value: f32 },
    /// `scale T[...] by s`: multiply a slice.
    Scale { target: Target, factor: f32 },
    /// `remove v from T columns [...] strength s`: w <- w - s (v̂·w) v̂ for each listed column.
    Remove { vector: String, tensor: String, columns: Vec<usize>, strength: f32 },
    /// `add v to T columns [...] strength s`: w <- w + s v̂ for each listed column.
    Add { vector: String, tensor: String, columns: Vec<usize>, strength: f32 },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Scalar(f32),
    List(Vec<f32>),
}

/// A tensor name and an index like `[0:2, :]`.
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    pub tensor: String,
    pub index: Vec<IndexPart>,
}

/// One position in an index. Counts from 0; `Range(a, b)` covers a..b, not b.
#[derive(Debug, Clone, PartialEq)]
pub enum IndexPart {
    At(usize),
    Range(usize, usize),
    /// A bare `:`.
    All,
}

/// A problem in an edit file. Line 0 means the file as a whole.
#[derive(Debug, Clone, PartialEq)]
pub struct EditError {
    pub line: usize,
    pub message: String,
}

impl std::fmt::Display for EditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.line == 0 {
            write!(f, "{}", self.message)
        } else {
            write!(f, "line {}: {}", self.line, self.message)
        }
    }
}
