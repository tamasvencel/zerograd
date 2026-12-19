//! The `zerograd` command-line program. Each subcommand is a thin wrapper
//! around a library function in `lib.rs`; the real work lives there.

use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use zerograd::context::Context;
use zerograd::edit::EditError;

#[derive(Parser)]
#[command(name = "zerograd", about = "Hand-edit a language model's weights")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Work with the base (original) model.
    Base {
        #[command(subcommand)]
        action: BaseAction,
    },
    /// List the base model's tensors: name, shape, dtype, role.
    Inventory {
        /// Only show tensors whose name contains this text.
        #[arg(long)]
        filter: Option<String>,
    },
    /// Check an edit file against the model without applying it.
    Check { edit: PathBuf },
    /// Apply an edit: compute its patch, build the model, save the release.
    Apply { edit: PathBuf },
    /// Build a release's model folder (default: models/built/<short id>).
    Build {
        id: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Rebuild a release from the base and its patches and compare with its record.
    Verify { id: String },
    /// Import an outside checkpoint folder as a release (diff against the base).
    Import {
        folder: PathBuf,
        /// external (someone else's model) or trained (a fine-tuned baseline).
        #[arg(long, value_parser = ["external", "trained"])]
        label: String,
        /// Where the checkpoint came from (URL, commit, paper...).
        #[arg(long)]
        source: String,
    },
    /// Work with releases.
    Release {
        #[command(subcommand)]
        action: ReleaseAction,
    },
}

#[derive(Subcommand)]
enum BaseAction {
    /// Fingerprint every file in <dir> and save the record as models/base.json.
    Init { dir: PathBuf },
    /// Check that the model files still match models/base.json.
    Verify,
}

#[derive(Subcommand)]
enum ReleaseAction {
    /// Print a release record.
    Show { id: String },
}

/// Prints edit errors as `<file>:<line>: <message>` and exits with code 1.
fn fail_edit(edit: &Path, errors: &[EditError]) -> ! {
    for e in errors {
        eprintln!("{}:{}: {}", edit.display(), e.line, e.message);
    }
    let n = errors.len();
    eprintln!("{n} error{}; nothing applied", if n == 1 { "" } else { "s" });
    std::process::exit(1);
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    // The project root is the folder you run the command from.
    let root = Path::new(".");
    match cli.command {
        Command::Base { action: BaseAction::Init { dir } } => {
            let base = zerograd::base::init_base(root, &dir)?;
            println!("{} files", base.files.len());
            println!("base id: {}", base.id);
        }
        Command::Base { action: BaseAction::Verify } => {
            let base = zerograd::base::load_base(root)?;
            zerograd::base::verify_base(root, &base)?;
            println!("ok: {} files match base {}", base.files.len(), base.id.short());
        }
        Command::Inventory { filter } => {
            let ctx = Context::open(root)?;
            let mut shown = 0;
            for e in ctx.inventory.entries() {
                if filter.as_deref().is_some_and(|f| !e.full_name.contains(f)) {
                    continue;
                }
                let shape = format!("{:?}", e.shape);
                let dtype = format!("{:?}", e.dtype);
                let edit = if e.editable { "edit" } else { "-" };
                println!("{:<48} {:<14} {:<5} {:<4} {}", e.display_name(), shape, dtype, edit, e.role);
                shown += 1;
            }
            eprintln!("{shown} of {} tensors", ctx.inventory.entries().len());
        }
        Command::Check { edit } => {
            let ctx = Context::open(root)?;
            let c = zerograd::edit::check(&edit, &ctx).unwrap_or_else(|errs| fail_edit(&edit, &errs));
            // Compute the patch without saving anything, to report the real change count.
            let parent = zerograd::release::open_parent(&ctx, &c.parent_id)?;
            let patch = zerograd::edit::compute_patch(&c, &parent, &ctx.inventory)
                .unwrap_or_else(|errs| fail_edit(&edit, &errs));
            println!("ok: {}", edit.display());
            println!("parent:           {}", c.parent_id);
            println!("label:            {:?}", c.label);
            println!("statements:       {}", c.file.statements.len());
            println!("targeted weights: {}", c.targeted_weights);
            println!("changed weights:  {}", patch.changed_weights());
        }
        Command::Apply { edit } => {
            let ctx = Context::open(root)?;
            let r = zerograd::release::apply_edit(&ctx, &edit).unwrap_or_else(|errs| fail_edit(&edit, &errs));
            println!("release: {}", r.id.short());
            println!("label:   {:?}", r.label);
            println!("changed weights: {}", r.changed_weights);
            println!("built:   {}", ctx.built_dir().join(r.id.short()).display());
        }
        Command::Build { id, out } => {
            let ctx = Context::open(root)?;
            let dir = zerograd::release::build_release(&ctx, &id, out.as_deref())?;
            println!("built: {}", dir.display());
        }
        Command::Verify { id } => {
            let ctx = Context::open(root)?;
            zerograd::release::verify_release(&ctx, &id)?;
            println!("ok");
        }
        Command::Import { folder, label, source } => {
            let ctx = Context::open(root)?;
            let label = if label == "trained" { zerograd::edit::Label::Trained } else { zerograd::edit::Label::External };
            let r = zerograd::import::import_checkpoint(&ctx, &folder, label, &source)?;
            println!("release: {}", r.id.short());
            println!("label:   {:?}", r.label);
            println!("changed weights: {}", r.changed_weights);
            println!("built:   {}", ctx.built_dir().join(r.id.short()).display());
        }
        Command::Release { action: ReleaseAction::Show { id } } => {
            let ctx = Context::open(root)?;
            let (r, _) = zerograd::release::load_release(&ctx, &id)?;
            println!("{}", serde_json::to_string_pretty(&r)?);
        }
    }
    Ok(())
}
