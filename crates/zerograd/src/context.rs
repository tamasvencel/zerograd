//! The project context: where the project lives, which base model it uses,
//! and the base model's tensor list. Almost every command starts by opening it.

use std::path::{Path, PathBuf};

use crate::base::{load_base, BaseModel};
use crate::model::Inventory;

pub struct Context {
    /// The project folder (the one with `models/`, `edits/`, `releases/`).
    pub root: PathBuf,
    pub base: BaseModel,
    pub inventory: Inventory,
}

impl Context {
    /// Loads `models/base.json` and reads the base model's tensor headers.
    /// Cheap: it doesn't re-hash the model (`zerograd base verify` does that).
    pub fn open(root: &Path) -> anyhow::Result<Context> {
        let base = load_base(root)?;
        let inventory = Inventory::from_dir(&root.join(&base.dir))?;
        Ok(Context { root: root.to_path_buf(), base, inventory })
    }

    pub fn releases_dir(&self) -> PathBuf {
        self.root.join("releases")
    }

    pub fn runs_dir(&self) -> PathBuf {
        self.root.join("runs")
    }

    pub fn built_dir(&self) -> PathBuf {
        self.root.join("models").join("built")
    }
}
