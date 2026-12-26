//! The commands. Each one is a thin wrapper around a library function.
//!
//! Commands write to a buffer instead of printing, so that in author mode the
//! output is in the exposure log before anyone sees it.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context as _};
use clap::{Args, Parser, Subcommand};

use crate::author;
use crate::context::Context;
use crate::edit::EditError;
use crate::fingerprint::Fingerprint;
use crate::log::{Kind, Log};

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
    /// Compare what two releases changed: which weights, how much, and how alike (owner only).
    CompareEdits { a: String, b: String },
    /// Write the list of weights in which a release differs from the base, for training.
    Places {
        id: String,
        /// Draw as many random places of the same shape instead, away from the release's.
        #[arg(long, value_name = "SEED")]
        random: Option<u64>,
        /// List every weight of the edited columns, also those that kept their value.
        /// Needed for training a direction.
        #[arg(long)]
        whole_columns: bool,
    },
    /// Import an outside checkpoint folder as a release (diff against the base).
    Import {
        /// The model folder. For a trained model also a patch file.
        folder: PathBuf,
        /// external (someone else's model) or trained (a fine-tuned baseline).
        #[arg(long, value_parser = ["external", "trained"])]
        label: String,
        /// Where the checkpoint came from (URL, commit, paper...).
        #[arg(long)]
        source: String,
        /// The list of weights the training was allowed to change (from `places`).
        /// Needed for trained, and only for that.
        #[arg(long, value_name = "PLACES")]
        only: Option<PathBuf>,
    },
    /// Convert a release (or `base`) to GGUF, the format llama.cpp runs.
    Gguf {
        id: String,
        #[arg(long, value_enum)]
        format: crate::gguf::Format,
    },
    /// Check that llama.cpp computes the same numbers as the official Qwen code.
    Refcheck {
        /// A release, or `base`.
        id: String,
        /// Folder with the official numbers of the same model.
        #[arg(long)]
        reference: PathBuf,
    },
    /// Read texts through the model and record averages of its internal values per label.
    Record(RecordArgs),
    /// Let the model answer problems. Prints counts, never the answers.
    ///
    /// Every answer has its own fixed seed. Even so, the same seed can give a
    /// different text when several answers run in parallel, because computing
    /// them together changes the rounding.
    Generate(GenerateArgs),
    /// The average internal values under label A minus those under label B.
    ///
    /// With one layer, the difference is saved as a measured vector, and the
    /// last line can be pasted into an edit file. With several layers, it only
    /// prints a table.
    ///
    /// size: the difference's length. vs spread: its length next to how much
    /// the values vary anyway. halves: the same measurement on each half of the
    /// texts, compared; near 1 means both halves show the same direction.
    MeanDiff {
        /// A finished recording.
        run: String,
        a: String,
        b: String,
        /// residual, mlp_out or neurons.
        #[arg(long, value_parser = crate::engine::Point::from_name)]
        at: crate::engine::Point,
        /// One layer, or several such as 0-23 or 3,15.
        #[arg(long)]
        layer: String,
    },
    /// How far two vectors point the same way (cosine: 1 same, 0 unrelated, -1 opposite).
    ///
    /// A vector is a measured one, <run>/<name>, or part of a weight matrix:
    /// <tensor>/col/<number> or <tensor>/row/<number>.
    Similar {
        v1: String,
        v2: String,
        /// The model that columns and rows are taken from: a release, or `base`.
        #[arg(long, default_value = "base")]
        model: String,
    },
    /// Show a tensor's shape and what its values look like, or some of the values.
    Inspect {
        tensor: String,
        /// Print the values of these rows: a:b (b not included) or one number. At most 40.
        #[arg(long)]
        rows: Option<String>,
        /// ...and of these columns. At most 64 values in total.
        #[arg(long)]
        cols: Option<String>,
        /// A release, or `base`.
        #[arg(long, default_value = "base")]
        model: String,
    },
    /// The columns of a weight matrix that point most along a vector, or against it.
    ///
    /// In down_proj, column j is what neuron j writes. In up_proj and gate_proj,
    /// row j is what neuron j reads, so use --rows there.
    Align {
        /// <run>/<name>, <tensor>/col/<number> or <tensor>/row/<number>.
        vector: String,
        tensor: String,
        /// Compare with the rows instead of the columns.
        #[arg(long)]
        rows: bool,
        #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u16).range(1..=40))]
        top: u16,
        /// A release, or `base`.
        #[arg(long, default_value = "base")]
        model: String,
    },
    /// Which layers and neurons write along a vector, under label A and under label B.
    ///
    /// With several layers: per layer, A minus B along the vector. residual is
    /// everything written so far, mixer what the layer's attention or DeltaNet
    /// block adds, mlp what its MLP adds.
    ///
    /// With one layer: per neuron, its average activation times how far its
    /// down_proj column goes along the vector. The weights are those of the
    /// model that was recorded.
    Contrib {
        /// A finished recording.
        run: String,
        /// <run>/<name>, <tensor>/col/<number> or <tensor>/row/<number>.
        vector: String,
        a: String,
        b: String,
        /// One layer, or several such as 0-23 or 3,15.
        #[arg(long)]
        layer: String,
        /// How many neurons to list by number. The table shows at most 20.
        #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u16).range(1..=256))]
        top: u16,
    },
    /// Which words a vector makes more or less likely as the next word.
    ///
    /// Scores are in standard deviations from the average word. The vector
    /// goes straight to the output, as if no layer came after it. That is close to
    /// the truth for what the last layer writes, and only a hint for earlier ones.
    Lens {
        /// <run>/<name>, <tensor>/col/<number> or <tensor>/row/<number>.
        vector: String,
        #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u16).range(1..=50))]
        top: u16,
        /// A release, or `base`.
        #[arg(long, default_value = "base")]
        model: String,
    },
    /// How often two models loop on the same questions, and whether it could be chance.
    /// Also how often they are right, if both runs were scored.
    ///
    /// Loop rate: the share of answers that hit the token limit or were cut off
    /// as loops. The 95 % interval says where the number could reasonably be
    /// with other questions of the same kind. Only the model may differ between
    /// the two runs.
    Compare { run_a: String, run_b: String },
    /// Check a run's answers and print how many are right.
    ///
    /// Maths answers are checked by math-verify, IFEval answers by Google's own
    /// code. The first line is the one that counts: only what comes after the
    /// thinking. Works for questions from the practice pool and the test sets.
    Score {
        run: String,
        /// Score it again, also if nothing changed: for when a checker was too slow.
        #[arg(long)]
        again: bool,
        /// Instead, count the first two answers to a question that agree as its
        /// answer: what asking the same model again is worth (owner only).
        #[arg(long, conflicts_with = "again")]
        retry: bool,
    },
    /// Pick random practice questions and write them to a file for `generate`.
    Pick {
        #[arg(long)]
        count: usize,
        /// The same seed always picks the same questions.
        #[arg(long)]
        seed: u64,
        /// Only from this source; without it, from both.
        #[arg(long, value_parser = ["gsm8k", "math"])]
        from: Option<String>,
        /// Leave out the questions that are in this file. Can be given several times.
        #[arg(long)]
        without: Vec<PathBuf>,
        /// edits/<name>.jsonl, a new file.
        #[arg(long)]
        out: String,
    },
    /// List a run's answers, or read part of one.
    ///
    /// Without an id: how each answer ended, its length, and where its loop
    /// begins. With an id: the question and some of the answer's text. Counts
    /// are in tokens. This doesn't cost practice runs, but the author can only
    /// read answers that were generated with practice runs.
    Answers {
        run: String,
        id: Option<String>,
        /// Only list answers that ended this way.
        #[arg(long, value_enum, conflicts_with = "id")]
        stop: Option<crate::generate::Stop>,
        /// How many answers to list.
        #[arg(long, default_value_t = 40, value_parser = clap::value_parser!(u16).range(1..=50), conflicts_with = "id")]
        top: u16,
        /// Which answer to the question.
        #[arg(long, default_value_t = 0, requires = "id")]
        sample: u32,
        /// The first token to show.
        #[arg(long, default_value_t = 0, requires = "id")]
        from: usize,
        /// How many tokens to show, at most 1000.
        #[arg(long, default_value_t = 400, value_parser = clap::value_parser!(u16).range(1..=1000), requires = "id")]
        tokens: u16,
    },
    /// Turn a run's answers into labelled texts for `record`.
    ///
    /// Labels: prompt (the question), finished (an answer that ended by
    /// itself), before_loop and loop (an answer with a loop), limit (one that
    /// reached the token limit without a loop).
    Label {
        run: String,
        /// How many tokens of each loop to keep.
        #[arg(long, default_value_t = 1024)]
        after_loop: usize,
        /// How many tokens of each answer to keep.
        #[arg(long, default_value_t = 8192)]
        max_tokens: usize,
    },
    /// Turn a scored run's answers into examples for training (owner only).
    ///
    /// Each answer with a loop gives its text up to the loop and the token that
    /// began it; each right answer is used whole. Prints counts, never the answers.
    Examples { run: String },
    /// Whether answers can safely be stopped once they repeat themselves (owner only).
    ///
    /// Takes a run without --stop-loops and checks, for each rule, how many of
    /// the answers it would have stopped finished by themselves. Prints counts,
    /// never the answers.
    LoopCheck {
        /// A finished generation run with MIT's token limit.
        run: String,
    },
    /// Where the project stands: practice runs, latest runs, measured vectors, releases.
    Brief,
    /// Run on Kaggle's GPUs.
    Job {
        #[command(subcommand)]
        action: JobAction,
    },
    /// Work with runs.
    Run {
        #[command(subcommand)]
        action: RunAction,
    },
    /// Author mode: the rules and the log for writing weights.
    Author {
        #[command(subcommand)]
        action: AuthorAction,
    },
    /// Work with releases.
    Release {
        #[command(subcommand)]
        action: ReleaseAction,
    },
}

#[derive(Args)]
struct RecordArgs {
    /// A release, or `base`.
    id: String,
    /// One JSON object per line: id, text or ids, label, and optional spans.
    #[arg(long)]
    texts: PathBuf,
    #[arg(long, default_value = "0-23")]
    layers: String,
    #[arg(long, default_value = "residual,mlp_out,neurons")]
    points: String,
    /// Residual rows to keep per label.
    #[arg(long, default_value_t = 256)]
    sample: usize,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Used on Kaggle: fill the run that `job make` made.
    #[arg(long, hide = true)]
    run: Option<String>,
}

impl RecordArgs {
    fn options(&self, root: &Path) -> anyhow::Result<crate::record::Options> {
        let layers = crate::record::parse_layers(&self.layers)?;
        let mut points = Vec::new();
        for name in self.points.split(',') {
            let point = crate::engine::Point::from_name(name.trim())?;
            points.extend(layers.iter().map(|&l| (point, l)));
        }
        let texts_file = root.join(&self.texts);
        Ok(crate::record::Options { texts_file, points, sample: self.sample, seed: self.seed, run: self.run.clone() })
    }
}

#[derive(Args)]
struct GenerateArgs {
    /// A release, or `base`.
    id: String,
    /// One JSON object per line: id and question.
    #[arg(long)]
    problems: PathBuf,
    /// Answers per problem.
    #[arg(long, default_value_t = 1)]
    samples: u32,
    #[arg(long, default_value_t = 32768)]
    max_tokens: u32,
    #[arg(long, default_value_t = 0.6)]
    temperature: f64,
    /// Answers at the same time, on each GPU.
    #[arg(long, default_value_t = 2)]
    parallel: u32,
    #[arg(long, value_enum, default_value = "f32")]
    format: crate::gguf::Format,
    /// GPUs to use, for example 0,1. Without it, the CPU.
    #[arg(long, value_delimiter = ',')]
    gpus: Vec<u32>,
    /// Stop after this many minutes; --resume can finish the rest later.
    #[arg(long)]
    max_minutes: Option<u32>,
    /// Stop an answer once it keeps repeating itself. It then counts as a loop.
    #[arg(long)]
    stop_loops: bool,
    /// Turn the model's thinking off, to compare an edit with that. Hidden, because the
    /// author of the edits gets no ideas from outside.
    #[arg(long, hide = true)]
    no_thinking: bool,
    /// Go on with an earlier run. Needs the same model, problems and settings.
    #[arg(long)]
    resume: Option<String>,
}

impl GenerateArgs {
    fn options(&self, root: &Path) -> crate::generate::Options {
        crate::generate::Options {
            problems_file: root.join(&self.problems),
            settings: crate::generate::Settings {
                samples: self.samples,
                max_tokens: self.max_tokens,
                temperature: self.temperature,
                stop_loops: self.stop_loops.then_some(crate::loops::RULES[crate::loops::CHOSEN]),
                thinking: !self.no_thinking,
                ..Default::default()
            },
            parallel: self.parallel,
            format: self.format,
            gpus: self.gpus.clone(),
            max_time: self.max_minutes.map(|m| std::time::Duration::from_secs(60 * u64::from(m))),
            resume: self.resume.clone(),
        }
    }
}

#[derive(Args)]
struct TrainArgs {
    /// A JSON list of trainings: name, places, way, learning_rate, seed, form, groups.
    list: PathBuf,
    /// The scored practice run whose answers are trained on.
    #[arg(long)]
    examples: String,
    /// The questions that will choose between the models. It stops if one of them
    /// would be trained on.
    #[arg(long, value_name = "PROBLEMS")]
    not_in: PathBuf,
    /// Stop each training after this many steps, to try things out.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    limit_steps: Option<u32>,
    /// Go on with an earlier run. Needs the same list, examples and training program.
    #[arg(long)]
    resume: Option<String>,
}

#[derive(Subcommand)]
enum JobAction {
    /// Prepare a run for Kaggle: `job make [--max-minutes M] generate|record|train <arguments>`.
    Make {
        /// Stop generating after this many minutes. --resume can finish the rest in another job.
        #[arg(long, default_value_t = 120)]
        max_minutes: u32,
        #[command(subcommand)]
        work: JobWork,
    },
    /// Send a prepared run to Kaggle (owner only).
    Push { run: String },
    /// Ask Kaggle how the job is doing.
    Status { run: String },
    /// Download a finished job's results into its run folder (owner only).
    Fetch {
        run: String,
        /// The job was stopped: keep the answers it has, and go on with --resume.
        #[arg(long)]
        unfinished: bool,
    },
}

#[derive(Subcommand)]
enum JobWork {
    Generate(GenerateArgs),
    Record(RecordArgs),
    /// Train listed weights of the base model (owner only).
    Train(TrainArgs),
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

#[derive(Subcommand)]
enum RunAction {
    /// Show which model, settings and files a run used, but never their contents.
    Show { id: String },
}

#[derive(Subcommand)]
enum AuthorAction {
    /// Turn author mode on (owner only).
    Start {
        /// A text file saying what the author already knows. Needed the first time.
        #[arg(long)]
        knows: Option<PathBuf>,
    },
    /// Turn author mode off (owner only; asks for confirmation in the terminal).
    Stop,
    /// Give back the practice runs of a log entry whose results nobody saw (owner only).
    Refund {
        seq: u64,
        #[arg(long)]
        why: String,
    },
    /// Show whether author mode is on and how many practice runs are used.
    Status,
}

impl Command {
    /// The paths given on the command line.
    fn paths(&self) -> Vec<&Path> {
        match self {
            Command::Check { edit } | Command::Apply { edit } => vec![edit],
            Command::Build { out: Some(out), .. } => vec![out],
            Command::Import { folder, only, .. } => std::iter::once(folder).chain(only).map(PathBuf::as_path).collect(),
            Command::Refcheck { reference, .. } => vec![reference],
            Command::Record(a) | Command::Job { action: JobAction::Make { work: JobWork::Record(a), .. } } => {
                vec![&a.texts]
            }
            Command::Generate(a) | Command::Job { action: JobAction::Make { work: JobWork::Generate(a), .. } } => {
                vec![&a.problems]
            }
            Command::Job { action: JobAction::Make { work: JobWork::Train(a), .. } } => vec![&a.list],
            Command::Pick { without, .. } => without.iter().map(PathBuf::as_path).collect(),
            Command::Base { action: BaseAction::Init { dir } } => vec![dir],
            Command::Author { action: AuthorAction::Start { knows: Some(file) } } => vec![file],
            _ => Vec::new(),
        }
    }

    /// Files that the author may only give from its own folder, and what they are for.
    fn author_inputs(&self) -> Vec<(&Path, author::Input)> {
        use author::Input;
        match self {
            Command::Check { edit } | Command::Apply { edit } => vec![(edit, Input::Edit)],
            Command::Record(a) | Command::Job { action: JobAction::Make { work: JobWork::Record(a), .. } } => {
                vec![(&a.texts, Input::Texts)]
            }
            Command::Generate(a) | Command::Job { action: JobAction::Make { work: JobWork::Generate(a), .. } } => {
                vec![(&a.problems, Input::Questions)]
            }
            Command::Pick { without, .. } => without.iter().map(|f| (f.as_path(), Input::Questions)).collect(),
            _ => Vec::new(),
        }
    }

    /// Commands the weight author may not run.
    fn owner_only(&self) -> bool {
        match self {
            Command::Base { action: BaseAction::Init { .. } } | Command::Import { .. } | Command::LoopCheck { .. } => true,
            Command::Score { retry: true, .. } | Command::Refcheck { .. } | Command::Build { out: Some(_), .. } | Command::Places { .. } => true,
            Command::Author { action } => !matches!(action, AuthorAction::Status),
            Command::CompareEdits { .. } | Command::Examples { .. } | Command::Job { action: JobAction::Make { work: JobWork::Train(_), .. } } => true,
            Command::Job { action } => matches!(action, JobAction::Push { .. } | JobAction::Fetch { .. }),
            _ => false,
        }
    }
}

/// Runs one command line (without the program's name) and returns its exit code.
/// Everything the user should see, errors included, ends up in `out`.
pub fn run(root: &Path, args: &[String], out: &mut Vec<u8>) -> i32 {
    let logged = author::is_on(root);
    let mut inputs = BTreeMap::new();
    let code = match Cli::try_parse_from(std::iter::once("zerograd").chain(args.iter().map(String::as_str))) {
        // Also covers --help, which clap treats as an "error" with exit code 0.
        Err(e) => {
            let _ = write!(out, "{e}");
            e.exit_code()
        }
        Ok(cli) => {
            for path in cli.command.paths() {
                if let Ok(fp) = Fingerprint::of_file(&root.join(path)) {
                    inputs.insert(path.display().to_string(), fp);
                }
            }
            // A crash must end up in the log like any other result.
            let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| guarded(root, cli.command, args, out)));
            match done.unwrap_or_else(|_| Err(anyhow::anyhow!("zerograd crashed: this is a bug, tell the owner"))) {
                Ok(()) => 0,
                Err(e) => {
                    let _ = writeln!(out, "{e:#}");
                    1
                }
            }
        }
    };
    if logged {
        let text = String::from_utf8_lossy(out).into_owned();
        let saved = Log::locked(root, |log| log.append(Kind::Command, args, inputs, &text, code, 0));
        if let Err(e) = saved {
            // What can't be logged must not be shown.
            *out = format!("the output is held back because it could not be logged: {e:#}\n").into_bytes();
            return 1;
        }
    }
    code
}

/// Checks the author-mode rules, then runs the command.
fn guarded(root: &Path, command: Command, args: &[String], out: &mut Vec<u8>) -> anyhow::Result<()> {
    if author::is_on(root) && command.owner_only() {
        bail!("author mode is on, and this command belongs to the owner");
    }
    for path in command.paths() {
        author::check_path(root, path)?;
    }
    for (path, input) in command.author_inputs() {
        author::check_input(root, path, input)?;
    }
    execute(root, command, args, out)
}

/// Edit errors as `<file>:<line>: <message>` lines.
fn edit_errors(edit: &Path, errors: &[EditError]) -> anyhow::Error {
    let mut text = String::new();
    for e in errors {
        text += &format!("{}:{}: {}\n", edit.display(), e.line, e.message);
    }
    let n = errors.len();
    text += &format!("{n} error{}; nothing applied", if n == 1 { "" } else { "s" });
    anyhow::Error::msg(text)
}

/// The weights of a release, or of `base`.
fn open_model(ctx: &Context, id: &str) -> anyhow::Result<crate::model::ModelBytes> {
    crate::release::open_parent(ctx, &crate::release::full_id(ctx, id)?)
}

/// Which model's weights the numbers are from.
fn print_model(ctx: &Context, id: &str, out: &mut Vec<u8>) -> anyhow::Result<()> {
    let id = crate::release::full_id(ctx, id)?;
    writeln!(out, "model: {}", if id == ctx.base.id { "base" } else { id.short() })?;
    Ok(())
}

/// The loop rate counts every answer that didn't finish.
fn note_short(run: &crate::run::RunRecord, out: &mut Vec<u8>) -> anyhow::Result<()> {
    let window = crate::loops::RULES[crate::loops::CHOSEN].window as u64;
    if run.settings["n_predict"].as_u64().is_some_and(|n| n <= window) {
        writeln!(out, "note: with --max-tokens {} no loop can be noticed; the loop rate counts all answers cut at the limit", run.settings["n_predict"])?;
    }
    Ok(())
}

fn print_release(ctx: &Context, r: &crate::release::Release, out: &mut Vec<u8>) -> anyhow::Result<()> {
    writeln!(out, "release: {}", r.id.short())?;
    writeln!(out, "label:   {:?}", r.label)?;
    writeln!(out, "changed weights: {}", r.changed_weights)?;
    if r.changed_weights == 0 {
        writeln!(out, "warning: this changes nothing")?;
    }
    let history = crate::release::history(ctx, &r.id)?;
    if history.len() > 1 {
        let labels: Vec<String> = history.iter().map(|r| format!("{:?}", r.label)).collect();
        writeln!(out, "against the base: {} changed weights, in {} steps: {}", crate::release::net_changed(ctx, &r.id)?, history.len(), labels.join(", "))?;
    }
    Ok(())
}

fn find_tensor<'a>(ctx: &'a Context, name: &str) -> anyhow::Result<&'a crate::model::TensorEntry> {
    ctx.inventory.resolve(name).with_context(|| format!("unknown tensor `{name}` (see `zerograd inventory`)"))
}

fn percent(x: f64) -> String {
    format!("{:.1} %", 100.0 * x)
}

/// A table row: name, value, and the 95 % interval.
fn estimate(name: &str, e: crate::analysis::compare::Estimate) -> Vec<String> {
    vec![name.into(), percent(e.value), format!("{} to {}", percent(e.low), percent(e.high))]
}

/// Stops the author from seeing numbers of a run on sealed questions.
fn refuse_sealed_numbers(ctx: &Context, run: &str) -> anyhow::Result<()> {
    ensure!(
        !author::is_on(&ctx.root) || !crate::data::sealed_run(&ctx.root, &crate::run::load(ctx, run)?.0)?,
        "{run} is on sealed test questions, so the author sees no numbers of it"
    );
    Ok(())
}

/// Two lines saying how much text is behind labels A and B.
fn print_labels(r: &crate::record::Recording, a: &str, b: &str, out: &mut Vec<u8>) -> anyhow::Result<()> {
    for (name, label) in [("A", a), ("B", b)] {
        let texts = r.texts(label).map_or("-".into(), |n| n.to_string());
        write!(out, "{name}: {label}, {} positions, {texts} texts", r.count(label)?)?;
        if let Some((longest, place)) = r.spread(label) {
            write!(out, "; average position {place:.0}, longest text {:.0} %", 100.0 * longest)?;
        }
        writeln!(out)?;
    }
    Ok(())
}

/// `args` is the command line as typed, for the log.
fn execute(root: &Path, command: Command, args: &[String], out: &mut Vec<u8>) -> anyhow::Result<()> {
    match command {
        Command::Base { action: BaseAction::Init { dir } } => {
            let base = crate::base::init_base(root, &root.join(dir))?;
            writeln!(out, "{} files", base.files.len())?;
            writeln!(out, "base id: {}", base.id)?;
        }
        Command::Base { action: BaseAction::Verify } => {
            let base = crate::base::load_base(root)?;
            crate::base::verify_base(root, &base)?;
            writeln!(out, "ok: {} files match base {}", base.files.len(), base.id.short())?;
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
                writeln!(out, "{:<48} {:<14} {:<5} {:<4} {}", e.display_name(), shape, dtype, edit, e.role)?;
                shown += 1;
            }
            writeln!(out, "{shown} of {} tensors", ctx.inventory.entries().len())?;
        }
        Command::Check { edit } => {
            let ctx = Context::open(root)?;
            let c = crate::edit::check(&root.join(&edit), &ctx).map_err(|errs| edit_errors(&edit, &errs))?;
            // Compute the patch without saving anything, to report the real change count.
            let parent = crate::release::open_parent(&ctx, &c.parent_id)?;
            let (patch, effects) = crate::edit::patch_and_effects(&c, &parent, &ctx.inventory)
                .map_err(|errs| edit_errors(&edit, &errs))?;
            writeln!(out, "ok: {}", edit.display())?;
            writeln!(out, "parent:           {}", c.parent_id)?;
            writeln!(out, "label:            {:?}", c.label)?;
            writeln!(out, "statements:       {}", c.file.statements.len())?;
            writeln!(out, "targeted weights: {}", c.targeted_weights)?;
            writeln!(out, "changed weights:  {}", patch.changed_weights())?;
            // Long lists only show the statements that did nothing.
            let some = effects.len() > 40;
            for e in effects.iter().filter(|e| !some || e.changed == 0) {
                writeln!(out, "line {}: changes {} of {} weights", e.line, e.changed, e.targeted)?;
            }
            if some {
                let working = effects.iter().filter(|e| e.changed > 0).count();
                writeln!(out, "the other {working} statements each change something")?;
            }
            if patch.changed_weights() == 0 {
                writeln!(out, "warning: this edit changes nothing")?;
            }
        }
        Command::Apply { edit } => {
            let ctx = Context::open(root)?;
            let r = crate::release::apply_edit(&ctx, &root.join(&edit)).map_err(|errs| edit_errors(&edit, &errs))?;
            print_release(&ctx, &r, out)?;
            if r.edit.as_ref() != Some(&Fingerprint::of_file(&root.join(&edit))?) {
                let what = if r.edit.is_some() { "an earlier edit" } else { "an import" };
                writeln!(out, "note: {what} already gave exactly these weights, so that release is kept, with its label and text, not this file's")?;
            }
            writeln!(out, "built:   {}", ctx.built_dir().join(r.id.short()).display())?;
        }
        Command::Build { id, out: folder } => {
            let folder = folder.map(|f| root.join(f));
            let ctx = Context::open(root)?;
            let dir = crate::release::build_release(&ctx, &id, folder.as_deref())?;
            writeln!(out, "built: {}", dir.display())?;
        }
        Command::Verify { id } => {
            let ctx = Context::open(root)?;
            crate::release::verify_release(&ctx, &id)?;
            writeln!(out, "ok")?;
        }
        Command::CompareEdits { a, b } => {
            use crate::analysis::{Table, edits};
            let ctx = Context::open(root)?;
            let (a, b) = (crate::release::full_id(&ctx, &a)?, crate::release::full_id(&ctx, &b)?);
            let c = edits::compare_edits(&ctx, &a, &b)?;
            writeln!(out, "A: {}, {} weights changed", a.short(), c.rows.iter().map(|r| r.a.weights).sum::<usize>())?;
            writeln!(out, "B: {}, {} weights changed", b.short(), c.rows.iter().map(|r| r.b.weights).sum::<usize>())?;
            writeln!(out, "in both: {}\n", c.rows.iter().map(|r| r.both).sum::<usize>())?;
            let number = |x: Option<f64>| x.filter(|x| x.is_finite()).map_or("-".to_string(), |x| format!("{x:.3}"));
            let size = |c: &edits::Change| number((c.weights > 0).then_some(c.size));
            let mut table = Table::new(&["tensor", "weights A", "weights B", "in both", "size A", "size B", "cosine"]);
            for r in &c.rows {
                let counts = [r.a.weights, r.b.weights, r.both].map(|n| n.to_string());
                let rest = [size(&r.a), size(&r.b), number(r.cosine)];
                table.row([r.tensor.clone()].into_iter().chain(counts).chain(rest).collect());
            }
            table.print(out)?;
            writeln!(out, "\ncosine of all changes together: {}", number(c.cosine))?;
            writeln!(out, "size: length of the change, as a share of the length of the same weights in the base")?;
            for (name, mine, other, others) in [("A", &c.a, "B", &c.b), ("B", &c.b, "A", &c.a)] {
                writeln!(out, "\nmain direction that each change in {name} writes or reads, and the closest one in {other}:")?;
                let closest = format!("closest in {other}");
                let mut table = Table::new(&["tensor", "share", &closest, "cosine"]);
                for d in mine {
                    let near = edits::closest(d, others);
                    let tensor = near.map_or("-", |n| n.0).to_string();
                    table.row(vec![d.tensor.clone(), number(Some(d.share)), tensor, number(near.map(|n| n.1))]);
                }
                table.print(out)?;
            }
            writeln!(out, "share: how much of the change lies along that one direction (1: all of it)")?;
            writeln!(out, "Two unrelated directions of 1,024 numbers have a cosine of about 0.03, without its sign. The closest of 24 has about 0.07.")?;
        }
        Command::Places { id, random, whole_columns } => {
            let ctx = Context::open(root)?;
            let id = crate::release::full_id(&ctx, &id)?;
            let mut places = crate::places::Places::of_release(&ctx, &id)?;
            let mut name = id.short().to_string();
            if whole_columns {
                places = places.whole_columns(&ctx)?;
                name += "-columns";
            }
            if let Some(seed) = random {
                places = places.random(&ctx, seed)?;
                name += &format!("-random-{seed}");
            }
            let file = root.join("training").join("places").join(name + ".safetensors");
            std::fs::create_dir_all(file.parent().unwrap())?;
            let fingerprint = places.save(&file)?;
            writeln!(out, "places:  {}", file.display())?;
            writeln!(out, "weights: {} in {} tensors", places.count(), places.tensors.len())?;
            writeln!(out, "{fingerprint}")?;
        }
        Command::Import { folder, label, source, only } => {
            let ctx = Context::open(root)?;
            let label = if label == "trained" { crate::edit::Label::Trained } else { crate::edit::Label::External };
            let from = root.join(&folder);
            let only = only.map(|file| root.join(file));
            let r = match &only {
                Some(only) => {
                    ensure!(label == crate::edit::Label::Trained, "--only is for trained models");
                    crate::import::import_trained(&ctx, &from, only, &source)?
                }
                None => crate::import::import_checkpoint(&ctx, &from, label, &source)?,
            };
            print_release(&ctx, &r, out)?;
            if r.label != label || r.source.as_ref() != Some(&source) {
                writeln!(out, "note: these weights were already here, so the old label and source are kept: {:?}, {}", r.label, r.source.as_deref().unwrap_or("an edit"))?;
            }
            if let Some(only) = &only
                && r.places != Some(Fingerprint::of_file(only)?)
            {
                writeln!(out, "note: these weights were already here, so this list of places isn't in the record")?;
            }
            if from.is_dir() {
                for line in crate::import::other_files(&ctx, &from)? {
                    writeln!(out, "not imported: {line}")?;
                }
            }
            writeln!(out, "built:   {}", ctx.built_dir().join(r.id.short()).display())?;
        }
        Command::Gguf { id, format } => {
            let ctx = Context::open(root)?;
            let path = crate::gguf::ensure(&ctx, &id, format)?;
            writeln!(out, "gguf: {}", path.display())?;
        }
        #[cfg(not(feature = "engine"))]
        Command::Refcheck { .. } => bail!("this zerograd was built without the engine; use build-engine.cmd"),
        #[cfg(feature = "engine")]
        Command::Refcheck { id, reference } => {
            let ctx = Context::open(root)?;
            let checks = crate::refcheck::check(&ctx, &id, &root.join(reference))?;
            if let Err(failures) = crate::refcheck::verdict(&checks) {
                bail!("{}\n{} failures: don't trust results from this setup", failures.join("\n"), failures.len());
            }
            let layers = || checks.iter().flat_map(|c| &c.layers);
            writeln!(out, "ok: {id} matches the official code on {} prompts", checks.len())?;
            writeln!(out, "largest logit difference: {:.4}", checks.iter().map(|c| c.max_dlogit).fold(0.0, f64::max))?;
            writeln!(out, "lowest cosine:            {:.6}", layers().map(|l| l.1).fold(1.0, f64::min))?;
            writeln!(out, "largest relative error:   {:.1e}", layers().map(|l| l.2).fold(0.0, f64::max))?;
        }
        #[cfg(not(feature = "engine"))]
        Command::Record(_) => bail!("this zerograd was built without the engine; use build-engine.cmd"),
        #[cfg(feature = "engine")]
        Command::Record(a) => {
            let ctx = Context::open(root)?;
            let r = crate::record::record(&ctx, &a.id, &a.options(root)?, &mut |run, n| author::reserve(root, run, 0, n, args))?;
            writeln!(out, "run:    {}", r.run.id)?;
            writeln!(out, "texts:  {}", r.texts)?;
            writeln!(out, "tokens: {}", r.tokens)?;
            for (label, n) in &r.counts {
                writeln!(out, "label {label}: {n} positions")?;
            }
        }
        Command::Generate(a) => {
            use crate::generate::Stop;
            let ctx = Context::open(root)?;
            let (run, o) =
                crate::generate::generate(&ctx, &a.id, &a.options(root), &mut |run, n| author::reserve(root, run, n, 0, args))?;
            let count = |stop: Stop| o.answers.iter().filter(|a| a.stop == stop).count();
            let tokens: usize = o.answers.iter().map(|a| a.tokens.len()).sum();
            writeln!(out, "run:            {}", run.id)?;
            writeln!(out, "answers:        {}", o.answers.len())?;
            writeln!(out, "finished:       {}", count(Stop::Finished))?;
            writeln!(out, "hit the limit:  {}", count(Stop::Limit))?;
            writeln!(out, "cut:            {}", count(Stop::Cut))?;
            writeln!(out, "average length: {:.0} tokens", tokens as f64 / o.answers.len().max(1) as f64)?;
            writeln!(out, "speed:          {:.1} tokens per second", o.new_tokens as f64 / o.seconds)?;
            if o.missing > 0 {
                writeln!(out, "missing:        {} (go on with --resume {})", o.missing, run.id)?;
            }
            if !o.errors.is_empty() {
                bail!("{} requests failed:\n{}", o.errors.len(), o.errors.join("\n"));
            }
        }
        Command::MeanDiff { run, a, b, at, layer } => {
            use crate::analysis::{mean_diff, Table};
            let ctx = Context::open(root)?;
            let r = crate::record::Recording::open(&ctx, &run)?;
            let layers = crate::record::parse_layers(&layer)?;
            let diffs =
                layers.iter().map(|&l| mean_diff::mean_diff(&r, &a, &b, at, l)).collect::<anyhow::Result<Vec<_>>>()?;
            print_labels(&r, &a, &b, out)?;
            let mut table = Table::new(&["layer", "size", "vs spread", "halves"]);
            for (l, d) in layers.iter().zip(&diffs) {
                let vs_spread = if d.vs_spread.is_finite() { format!("{:.3}", d.vs_spread) } else { "-".into() };
                let halves = d.halves.map_or("-".into(), |h| format!("{h:.3}"));
                table.row(vec![l.to_string(), format!("{:.3}", d.size), vs_spread, halves]);
            }
            table.print(out)?;
            if diffs.iter().any(|d| d.halves.is_none()) {
                writeln!(out, "halves: - means that all texts of a label are in one half, for example because they answer one question")?;
            }
            if let ([layer], [d]) = (&layers[..], &diffs[..]) {
                if d.size == 0.0 {
                    bail!("there is no difference between {a} and {b} here, so nothing was saved");
                }
                let name = mean_diff::file_name(&a, &b, at, *layer);
                let fingerprint = crate::measured::save_or_same(&ctx.runs_dir(), &run, &name, &d.vector)?;
                writeln!(out, "saved; to use it in an edit:")?;
                writeln!(out, "vector {} = measured \"{run}/{name}\" {fingerprint}", mean_diff::edit_name(&a, &b, at, *layer))?;
            }
        }
        Command::Similar { v1, v2, model } => {
            use crate::vector::{cosine, VectorRef};
            let (v1, v2) = (VectorRef::parse(&v1)?, VectorRef::parse(&v2)?);
            let ctx = Context::open(root)?;
            print_model(&ctx, &model, out)?;
            let model = open_model(&ctx, &model)?;
            let (v1, v2) = (v1.load(&ctx, &model)?, v2.load(&ctx, &model)?);
            writeln!(out, "cosine: {:.4}", cosine(&v1, &v2)?)?;
            writeln!(out, "chance: about {:.4} either way, for {} numbers", 1.0 / (v1.len() as f64).sqrt(), v1.len())?;
        }
        Command::Inspect { tensor, rows, cols, model } => {
            use crate::analysis::{weights, Table};
            let ctx = Context::open(root)?;
            let e = find_tensor(&ctx, &tensor)?;
            let model = open_model(&ctx, &model)?;
            writeln!(out, "{} {:?} {:?}", e.display_name(), e.shape, e.dtype)?;
            writeln!(out, "{}", e.role)?;
            if rows.is_none() && cols.is_none() {
                let s = weights::summarise(&model, e);
                writeln!(out, "smallest {:.4}, largest {:.4}, mean {:.6}, spread {:.6}", s.min, s.max, s.mean, s.spread)?;
                if let Some([short, middle, long]) = s.columns {
                    writeln!(out, "column length: shortest {short:.4}, middle {middle:.4}, longest {long:.4}")?;
                }
                return Ok(());
            }
            // A tensor with one dimension is shown as one column, numbered by --rows.
            let shape = match e.shape[..] {
                [n] => [n, 1],
                [rows, cols] => [rows, cols],
                _ => bail!("only tensors with one or two dimensions can be printed"),
            };
            let mut ranges = [(0, 0); 2];
            for (i, (given, what)) in [(rows, "rows"), (cols, "columns")].into_iter().enumerate() {
                let range = given.as_deref().map_or(Ok((0, shape[i])), weights::parse_range)?;
                ensure!(range.1 <= shape[i], "{what} {}:{} are out of range: there are {}", range.0, range.1, shape[i]);
                ranges[i] = range;
            }
            let [(r0, r1), (c0, c1)] = ranges;
            ensure!(r1 - r0 <= 40, "{} rows are too many to print: at most 40", r1 - r0);
            ensure!((r1 - r0) * (c1 - c0) <= 64, "{} values are too many to print: at most 64", (r1 - r0) * (c1 - c0));
            let headers: Vec<String> =
                std::iter::once("row".to_string()).chain((c0..c1).map(|c| format!("[{c}]"))).collect();
            let mut table = Table::new(&headers.iter().map(String::as_str).collect::<Vec<_>>());
            for r in r0..r1 {
                let values = (c0..c1).map(|c| model.get_f32(e, (r * shape[1] + c) as u64).to_string());
                table.row(std::iter::once(r.to_string()).chain(values).collect());
            }
            table.print(out)?;
        }
        Command::Align { vector, tensor, rows, top, model } => {
            use crate::analysis::{weights, Table};
            let vector = crate::vector::VectorRef::parse(&vector)?;
            let ctx = Context::open(root)?;
            let e = find_tensor(&ctx, &tensor)?;
            print_model(&ctx, &model, out)?;
            let model = open_model(&ctx, &model)?;
            let v = vector.load(&ctx, &model)?;
            let found = weights::align(&model, e, &v, rows)?;
            let mut table = Table::new(&[if rows { "row" } else { "column" }, "cosine", "length"]);
            for (i, cosine, length) in found.iter().take(top.into()) {
                table.row(vec![i.to_string(), format!("{cosine:.4}"), format!("{length:.4}")]);
            }
            table.print(out)?;
            writeln!(out, "of {}; by chance, one is about {:.4} either way, and the best of them about {:.4}",
                found.len(),
                1.0 / (v.len() as f64).sqrt(),
                weights::best_by_chance(found.len(), v.len())
            )?;
        }
        Command::Contrib { run, vector, a, b, layer, top } => {
            use crate::analysis::{weights, Table};
            let vector = crate::vector::VectorRef::parse(&vector)?;
            let ctx = Context::open(root)?;
            let r = crate::record::Recording::open(&ctx, &run)?;
            let layers = crate::record::parse_layers(&layer)?;
            let model = crate::release::open_parent(&ctx, &r.run().release)?;
            let v = vector.load(&ctx, &model)?;
            let [layer] = layers[..] else {
                let shares = weights::overview(&r, &model, &ctx.inventory, &v, &a, &b, &layers)?;
                print_labels(&r, &a, &b, out)?;
                writeln!(out, "A - B along the vector:")?;
                let mut table = Table::new(&["layer", "residual", "mixer", "mlp"]);
                let show = |x: Option<f64>| x.map_or("-".into(), |x| format!("{x:.3}"));
                for s in shares {
                    table.row(vec![s.layer.to_string(), show(s.residual), show(s.mixer), show(s.mlp)]);
                }
                table.print(out)?;
                return Ok(());
            };
            let c = weights::contrib(&r, &model, &ctx.inventory, &v, &a, &b, layer)?;
            print_labels(&r, &a, &b, out)?;
            if c.error.is_none() {
                writeln!(out, "not checked against the MLP's output: mlp_out wasn't recorded at layer {layer}")?;
            }
            let [total_a, total_b] = c.total;
            let total = total_a - total_b;
            writeln!(out, "all neurons of layer {layer}: A {total_a:.4}, B {total_b:.4}, A - B {total:.4}")?;
            let top = &c.neurons[..c.neurons.len().min(top.into())];
            let mut table = Table::new(&["neuron", "A", "B", "A - B"]);
            for (j, a, b) in top.iter().take(20) {
                table.row(vec![j.to_string(), format!("{a:.4}"), format!("{b:.4}"), format!("{:.4}", a - b)]);
            }
            table.print(out)?;
            let sum: f64 = top.iter().map(|(_, a, b)| a - b).sum();
            let share = if total == 0.0 { String::new() } else { format!(", {:.1} % of the layer's", 100.0 * sum / total) };
            writeln!(out, "the top {} together: A - B {sum:.4}{share}", top.len())?;
            let numbers: Vec<String> = top.iter().map(|c| c.0.to_string()).collect();
            writeln!(out, "their numbers: {}", numbers.join(", "))?;
        }
        Command::Lens { vector, top, model } => {
            use crate::analysis::{lens, Table};
            let vector = crate::vector::VectorRef::parse(&vector)?;
            let ctx = Context::open(root)?;
            print_model(&ctx, &model, out)?;
            let model = open_model(&ctx, &model)?;
            let scores = lens::scores(&model, &ctx.inventory, &vector.load(&ctx, &model)?)?;
            // Edits can't change the vocabulary, so the base's is right for every model.
            let vocab = lens::Vocab::load(&root.join(&ctx.base.dir))?;
            let ranked = lens::ranked(&scores, &vocab);
            let mut table = Table::new(&["more likely", "score", "less likely", "score"]);
            for (up, down) in ranked.iter().zip(ranked.iter().rev()).take(top.into()) {
                let cells = [up, down].map(|(id, score)| {
                    [lens::quoted(&vocab.text(*id).unwrap_or_default()), format!("{score:.2}")]
                });
                table.row(cells.concat());
            }
            table.print(out)?;
            // Measured on the original model: five random vectors reached 4.8 to 5.3, and a
            // clear direction (French minus English) no more than 5.8.
            writeln!(out, "of {} words and word pieces", ranked.len())?;
            writeln!(out, "a random vector scores up to about 5 too, so look for a common theme, not for high scores")?;
        }
        Command::Compare { run_a, run_b } => {
            use crate::analysis::{compare, Table};
            let ctx = Context::open(root)?;
            for run in [&run_a, &run_b] {
                refuse_sealed_numbers(&ctx, run)?;
            }
            let c = compare::compare(&ctx, &run_a, &run_b)?;
            for (name, side) in [("A", &c.a), ("B", &c.b)] {
                let model = if side.run.release == ctx.base.id { "base" } else { side.run.release.short() };
                writeln!(out, "{name}: {model}, run {}", side.run.id)?;
            }
            writeln!(out, "{} problems, {} answers each run", c.problems, c.answers)?;
            let mut table = Table::new(&["loop rate", "", "95 % interval"]);
            note_short(&c.a.run, out)?;
            for (name, e) in [("A", c.a.rate), ("B", c.b.rate), ("B - A", c.difference)] {
                table.row(estimate(name, e));
            }
            table.print(out)?;
            if c.a.run.settings["stop_loops"] != c.b.run.settings["stop_loops"] {
                writeln!(out, "note: the runs differ in --stop-loops. Stopped as a loop or at the token limit, both count as a loop here")?;
            }
            for (name, side) in [("A", &c.a), ("B", &c.b)] {
                if side.run.settings["thinking"] == false {
                    writeln!(out, "note: {name} answered with thinking turned off")?;
                }
            }
            match c.accuracy {
                Some([a, b, difference]) => {
                    let mut table = Table::new(&["accuracy", "", "95 % interval"]);
                    for (name, e) in [("A", a), ("B", b), ("B - A", difference)] {
                        table.row(estimate(name, e));
                    }
                    table.print(out)?;
                }
                None => writeln!(out, "for accuracy, first run `zerograd score` on both")?,
            }
            for (name, notes) in ["A", "B"].iter().zip(&c.notes) {
                for note in notes.lines() {
                    writeln!(out, "{name}: {note}")?;
                }
            }
            for (name, side) in [("A", &c.a), ("B", &c.b)] {
                let length = side.finished_length.map_or(String::new(), |l| format!(", {l:.0} tokens on average"));
                writeln!(out, "finished answers of {name}: {}{length}", side.finished)?;
            }
            for (name, side) in [("A", &c.a), ("B", &c.b)] {
                if side.all_the_same {
                    let what = if side.finished == 0 { "no" } else { "every" };
                    writeln!(out, "note: {what} answer of {name} finished, so its interval says little")?;
                }
            }
        }
        Command::Score { run, retry: true, .. } => {
            use crate::analysis::{compare::average, Table};
            let ctx = Context::open(root)?;
            refuse_sealed_numbers(&ctx, &run)?;
            let s = crate::score::retry(&ctx, &run)?;
            let mut table = Table::new(&["", "", "95 % interval"]);
            for v in s.variants() {
                table.row(estimate(v, average(&s.rates(v)?)));
            }
            table.print(out)?;
            writeln!(out, "{}", s.notes)?;
        }
        Command::Score { run, again, .. } => {
            use crate::analysis::compare::{average, loop_rates};
            use crate::analysis::Table;
            let ctx = Context::open(root)?;
            refuse_sealed_numbers(&ctx, &run)?;
            let s = crate::score::score(&ctx, &run, again)?;
            let loops = loop_rates(&s.answers);
            writeln!(out, "{} problems, {} answers", loops.len(), s.answers.len())?;
            let mut rows = Vec::new();
            for v in s.scores.variants() {
                rows.push((v, average(&s.scores.rates(v)?), s.published.map(|p| p.accuracy)));
            }
            rows.push(("loop rate", average(&loops), s.published.and_then(|p| p.limit)));
            note_short(&crate::run::load(&ctx, &run)?.0, out)?;
            let mut headers = vec!["", "", "95 % interval"];
            if s.published.is_some() {
                headers.extend(["MIT", "inside"]);
            }
            let mut table = Table::new(&headers);
            for (name, e, mit) in rows {
                let mut row = estimate(name, e);
                if s.published.is_some() {
                    row.push(mit.map_or("-".into(), percent));
                    let inside = |m: f64| if (e.low..=e.high).contains(&m) { "yes" } else { "no" };
                    row.push(mit.map_or("-", inside).into());
                }
                table.row(row);
            }
            table.print(out)?;
            if !s.scores.notes.is_empty() {
                writeln!(out, "{}", s.scores.notes)?;
            }
        }
        Command::Pick { count, seed, from, without, out: file } => {
            let name = file.strip_prefix("edits/").and_then(|f| f.strip_suffix(".jsonl"));
            ensure!(name.is_some_and(crate::measured::valid_part), "--out must be edits/<name>.jsonl");
            let path = root.join(&file);
            ensure!(!path.exists(), "{file} already exists");
            let questions = crate::data::pick(root, count, seed, from.as_deref(), &without)?;
            std::fs::create_dir_all(root.join("edits"))?;
            std::fs::write(path, questions)?;
            writeln!(out, "{count} questions in {file}")?;
        }
        Command::Answers { run, id: None, stop, top, .. } => {
            use crate::analysis::Table;
            use crate::generate::Stop;
            let ctx = Context::open(root)?;
            let all = crate::answers::open(&ctx, &run)?;
            let scores = crate::score::load(&ctx, &run)?;
            let mut answers: Vec<_> = all.answers.iter().map(|a| (a, crate::answers::loop_in(a))).collect();
            answers.sort_by_key(|(a, _)| (&a.id, a.sample));
            let count = |stop: Stop| all.answers.iter().filter(|a| a.stop == stop).count();
            let loops = answers.iter().filter(|(_, l)| l.is_some()).count();
            writeln!(
                out,
                "{} answers: {} finished, {} hit the limit, {} cut, {loops} with a loop",
                answers.len(),
                count(Stop::Finished),
                count(Stop::Limit),
                count(Stop::Cut)
            )?;
            if all.missing > 0 {
                writeln!(out, "{} more are missing", all.missing)?;
            }
            answers.retain(|(a, _)| stop.is_none_or(|s| a.stop == s));
            let mut headers = vec!["id", "sample", "ended", "tokens", "loop from"];
            if scores.is_some() {
                headers.push("right");
            }
            let mut table = Table::new(&headers);
            for (a, found) in answers.iter().take(top.into()) {
                let start = found.map_or("-".into(), |l| l.start.to_string());
                let mut row = vec![a.id.clone(), a.sample.to_string(), a.stop.name().into(), a.tokens.len().to_string(), start];
                if let Some(s) = &scores {
                    row.push(s.is_right(&a.id, a.sample).map_or("-", |r| if r { "yes" } else { "no" }).into());
                }
                table.row(row);
            }
            table.print(out)?;
            writeln!(out, "{} of {} shown", answers.len().min(top.into()), answers.len())?;
        }
        Command::Answers { run, id: Some(id), sample, from, tokens, .. } => {
            let ctx = Context::open(root)?;
            let p = crate::answers::part(&ctx, &run, &id, sample, from, tokens.into())?;
            let vocab = crate::analysis::lens::Vocab::load(&root.join(&ctx.base.dir))?;
            let found = p.found.map_or("no loop".into(), |l| format!("loop from about token {}", l.start));
            writeln!(out, "{id} sample {sample}: {}, {found}", p.answer.stop.name())?;
            writeln!(out, "--- question\n{}", p.question)?;
            writeln!(out, "--- answer, tokens {} to {} of {}", p.start, p.end, p.answer.tokens.len())?;
            writeln!(out, "{}", vocab.decode(&p.answer.tokens[p.start..p.end]))?;
        }
        Command::Label { run, after_loop, max_tokens } => {
            let l = crate::answers::label(&Context::open(root)?, &run, after_loop, max_tokens)?;
            writeln!(out, "texts: {} in runs/{run}/texts.jsonl", l.texts)?;
            for (label, n) in &l.positions {
                writeln!(out, "{label}: {n} positions")?;
            }
            if l.left_out > 0 {
                writeln!(out, "left out: {} (empty, or with a token whose id is unknown)", l.left_out)?;
            }
            for (n, what) in [
                (l.missing, "answers are missing: the run isn't finished"),
                (l.cut, "answers without a loop were cut at --max-tokens"),
                (l.late_loops, "answers loop only after --max-tokens, so they have `before_loop` but no `loop`"),
            ] {
                if n > 0 {
                    writeln!(out, "note: {n} {what}")?;
                }
            }
        }
        Command::Examples { run } => {
            let e = crate::answers::examples(&Context::open(root)?, &run)?;
            writeln!(out, "examples: {} in runs/{run}/examples.jsonl", e.loops + e.right)?;
            writeln!(out, "loop starts: {}", e.loops)?;
            writeln!(out, "right answers: {}", e.right)?;
            writeln!(out, "left out: {} finished, but wrong", e.wrong)?;
            writeln!(out, "left out: {} not finished, without a loop", e.unfinished)?;
            writeln!(out, "left out: {} with a token whose id is unknown", e.unknown)?;
        }
        Command::LoopCheck { run } => {
            use crate::analysis::compare::{read_answers, Answers};
            use crate::generate::{Answer, Settings};
            use crate::loops::{check, ENOUGH_LOOPS, RULES};
            let Answers { run, answers, missing } = read_answers::<Answer>(&Context::open(root)?, &run)?;
            let limit = Settings::default().max_tokens;
            ensure!(run.settings["n_predict"] == limit, "this check needs a run with --max-tokens {limit}");
            ensure!(run.settings["stop_loops"].is_null(), "this check needs a run without --stop-loops");
            // The slowest answers go missing first, and those are the ones that matter here.
            ensure!(missing == 0, "{missing} of {} answers are missing; finish the run with --resume first", missing + answers.len());
            for (i, rule) in RULES.into_iter().enumerate() {
                let c = check(&answers, rule);
                writeln!(out, "rule {i}: {rule}")?;
                writeln!(out, "  loops noticed:            {} of {} answers", c.flagged, c.answers)?;
                writeln!(out, "  finished anyway:          {}", c.finished_anyway)?;
                writeln!(out, "  at the limit, no loop:    {}", c.missed)?;
                let share = 100.0 * c.tokens_with_stopping as f64 / c.tokens.max(1) as f64;
                writeln!(out, "  tokens with stopping:     {} of {} ({share:.0} %)", c.tokens_with_stopping, c.tokens)?;
                if c.passes() {
                    writeln!(out, "rule {i} passes: fewer than 1 % of its loops finished anyway")?;
                    return Ok(());
                }
                if c.flagged < ENOUGH_LOOPS {
                    writeln!(out, "  too few loops to tell: at least {ENOUGH_LOOPS} are needed")?;
                }
            }
            writeln!(out, "no rule passes: don't stop answers early")?;
        }
        Command::Brief => {
            for line in crate::analysis::brief::brief(&Context::open(root)?) {
                writeln!(out, "{line}")?;
            }
        }
        Command::Job { action: JobAction::Make { max_minutes, work } } => {
            use crate::job::Work;
            let ctx = Context::open(root)?;
            let (id, work) = match work {
                JobWork::Generate(a) => (a.id.clone(), Work::Generate(a.options(root))),
                JobWork::Record(a) => {
                    (a.id.clone(), Work::Record { options: a.options(root)?, layers: a.layers, points: a.points })
                }
                JobWork::Train(a) => {
                    let list = root.join(&a.list);
                    let options = crate::train::Options { list, not_in: root.join(&a.not_in), examples: a.examples, limit_steps: a.limit_steps, resume: a.resume };
                    ("base".to_string(), Work::Train(options))
                }
            };
            let spec = crate::job::make(&ctx, &id, work, max_minutes, &mut |run, answers, texts| {
                author::reserve(root, run, answers, texts, args)
            })?;
            writeln!(out, "run:  {}", spec.run_id)?;
            writeln!(out, "send: zerograd job push {}", spec.run_id)?;
        }
        Command::Job { action: JobAction::Push { run } } => {
            writeln!(out, "{}", crate::job::push(&Context::open(root)?, &run)?)?;
        }
        Command::Job { action: JobAction::Status { run } } => {
            writeln!(out, "{}", crate::job::status(&Context::open(root)?, &run)?)?;
        }
        Command::Job { action: JobAction::Fetch { run, unfinished } } => {
            write!(out, "{}", crate::job::fetch(&Context::open(root)?, &run, unfinished)?)?;
        }
        Command::Run { action: RunAction::Show { id } } => {
            let ctx = Context::open(root)?;
            let (r, _) = crate::run::load(&ctx, &id)?;
            let model = if r.release == ctx.base.id { "base" } else { r.release.short() };
            writeln!(out, "run:       {}", r.id)?;
            writeln!(out, "kind:      {}", r.kind)?;
            writeln!(out, "model:     {model} ({}, llama.cpp {})", r.format, &r.llama_cpp[..10.min(r.llama_cpp.len())])?;
            writeln!(out, "settings:  {}", r.settings)?;
            writeln!(out, "started:   {}", r.started)?;
            writeln!(out, "finished:  {}", r.finished.as_deref().unwrap_or("no"))?;
            for (title, files) in [("input", &r.inputs), ("output", &r.outputs)] {
                for (name, fp) in files {
                    writeln!(out, "{:<10} {name} ({})", format!("{title}:"), fp.short())?;
                }
            }
        }
        Command::Author { action: AuthorAction::Start { knows } } => {
            author::turn_on(root, knows.map(|f| root.join(f)).as_deref())?;
            writeln!(out, "author mode is on: every command and its output is now logged")?;
        }
        Command::Author { action: AuthorAction::Stop } => bail!("author mode is not on"),
        Command::Author { action: AuthorAction::Refund { seq, why } } => {
            let n = author::refund(root, seq, &why)?;
            writeln!(out, "gave back {n} practice run{}", if n == 1 { "" } else { "s" })?;
        }
        Command::Author { action: AuthorAction::Status } => {
            let log = Log::open(root)?;
            writeln!(out, "author mode:   {}", if author::is_on(root) { "on" } else { "off" })?;
            writeln!(out, "log entries:   {}", log.entries().len())?;
            writeln!(out, "practice runs: {} of {} used", log.practice_used(), author::PRACTICE_LIMIT)?;
        }
        Command::Release { action: ReleaseAction::Show { id } } => {
            let ctx = Context::open(root)?;
            let (r, _) = crate::release::load_release(&ctx, &id)?;
            let mut shown = serde_json::to_value(&r)?;
            if let [first, .., last] = r.exposure[..]
                && last - first + 1 == r.exposure.len() as u64
            {
                shown["exposure"] = format!("{first} to {last}").into();
            }
            writeln!(out, "{}", serde_json::to_string_pretty(&shown)?)?;
        }
    }
    Ok(())
}
