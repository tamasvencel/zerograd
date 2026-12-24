//! The `.zg` edit format: parsing (Task 6), checking against the model
//! (Task 7), and computing the patch (Task 8).

mod apply;
mod ast;
mod check;
mod parse;

pub use apply::{compute_patch, patch_and_effects, Effect, MAX_TARGETED_WEIGHTS};
pub use ast::*;
pub use check::{check, check_stored, select, CheckedEdit, Label, Selection};
pub use parse::parse_edit;
