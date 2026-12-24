//! The analysis commands: what the weight author uses to find out where a
//! behaviour lives in the model. They read finished runs and weight files, and
//! never run the model.

pub mod brief;
pub mod compare;
pub mod edits;
pub mod lens;
pub mod mean_diff;
pub mod weights;

use std::io::Write;

/// A small text table. Columns of numbers are aligned to the right.
pub struct Table {
    rows: Vec<Vec<String>>,
}

impl Table {
    pub fn new(headers: &[&str]) -> Table {
        Table { rows: vec![headers.iter().map(|h| h.to_string()).collect()] }
    }

    pub fn row(&mut self, cells: Vec<String>) {
        assert_eq!(cells.len(), self.rows[0].len(), "a row with the wrong number of cells");
        self.rows.push(cells);
    }

    pub fn print(&self, out: &mut Vec<u8>) -> std::io::Result<()> {
        let columns = 0..self.rows[0].len();
        let width = |c: usize| self.rows.iter().map(|r| r[c].chars().count()).max().unwrap_or(0);
        let number = |c: usize| self.rows[1..].iter().all(|r| r[c] == "-" || r[c].parse::<f64>().is_ok());
        let layout: Vec<(usize, bool)> = columns.map(|c| (width(c), number(c))).collect();
        for row in &self.rows {
            let cells = row.iter().zip(&layout).map(|(cell, &(w, right))| {
                if right { format!("{cell:>w$}") } else { format!("{cell:<w$}") }
            });
            writeln!(out, "{}", cells.collect::<Vec<_>>().join("  ").trim_end())?;
        }
        Ok(())
    }
}
