//! Training fixed weights on Kaggle: the list of trainings and what their job
//! needs. The training itself is tools/train/train.py; kaggle/train/run.py gives
//! each GPU the next one from the list.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context as _};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::context::Context;
use crate::fingerprint::Fingerprint;
use crate::generate::parse_problems;
use crate::patch::Patch;
use crate::places::Places;
use crate::run::RunRecord;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Way {
    /// Prefer another token where a loop starts.
    LoopStart,
    /// Learn the model's own right answers.
    RightAnswers,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Form {
    /// Every weight on its own.
    Free,
    /// One direction and one strength per group of columns.
    Direction,
}

/// One entry of the list. train.py reads the same file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Training {
    pub name: String,
    /// The weights it may change: `places/<file>.safetensors`, next to the list.
    pub places: String,
    pub way: Way,
    pub learning_rate: f64,
    pub seed: u64,
    pub form: Form,
    /// For `direction`: `places/<file>.json`.
    pub groups: Option<String>,
}

/// Columns that share one trained direction. train.py reads the same file.
#[derive(Debug, Deserialize)]
struct Group {
    #[serde(rename = "op")]
    _op: Op,
    targets: Vec<Target>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Op {
    Add,
    Remove,
}

#[derive(Debug, Deserialize)]
struct Target {
    tensor: String,
    columns: Vec<u64>,
}

pub struct Options {
    pub list: PathBuf,
    /// Questions that must not be trained on: those that will choose between the models.
    pub not_in: PathBuf,
    /// The run whose answers are trained on.
    pub examples: String,
    /// Stop each training after this many steps, to try things out.
    pub limit_steps: Option<u32>,
    pub resume: Option<String>,
}

/// A checked request.
pub struct Plan {
    pub names: Vec<String>,
    pub settings: serde_json::Value,
    /// What Kaggle needs, by its path in the job's folder.
    pub files: BTreeMap<String, Vec<u8>>,
}

fn parse(content: &str) -> anyhow::Result<Vec<Training>> {
    let list: Vec<Training> = serde_json::from_str(content)?;
    ensure!(!list.is_empty(), "the list has no trainings");
    let mut names = BTreeSet::new();
    let place = |path: &str, ending: &str| {
        path.strip_prefix("places/").is_some_and(|f| f.ends_with(ending) && crate::measured::valid_part(f))
    };
    for t in &list {
        let name = &t.name;
        // The results are called <name>.json and so on, next to run.json.
        let plain = name.chars().all(|c| c.is_ascii_alphanumeric() || "-_".contains(c));
        ensure!(plain && !name.is_empty() && !name.eq_ignore_ascii_case("run"), "{name:?} can't be a training's name (letters, digits, _ -)");
        ensure!(names.insert(name.to_lowercase()), "the name {name:?} is used twice");
        ensure!(t.learning_rate > 0.0 && t.learning_rate.is_finite(), "{name}: bad learning rate {}", t.learning_rate);
        ensure!(place(&t.places, ".safetensors"), "{name}: places must be places/<file>.safetensors");
        ensure!(t.groups.is_some() == (t.form == Form::Direction), "{name}: groups are for the form `direction`, and only for it");
        ensure!(t.groups.as_deref().is_none_or(|g| place(g, ".json")), "{name}: groups must be places/<file>.json");
    }
    Ok(list)
}

/// Checks the list, makes the examples, and collects the files.
pub fn plan(ctx: &Context, o: &Options) -> anyhow::Result<Plan> {
    let read = |path: &Path| std::fs::read(path).with_context(|| format!("reading {}", path.display()));
    let content = read(&o.list)?;
    let list = parse(std::str::from_utf8(&content)?).with_context(|| o.list.display().to_string())?;
    let folder = o.list.parent().context("the list has no folder")?;

    // Made anew, so they can only be from a run that may be trained on.
    let e = crate::answers::examples(ctx, &o.examples)?;
    ensure!(e.loops > 0 || list.iter().all(|t| t.way != Way::LoopStart), "{} has no loops to train on", o.examples);
    ensure!(e.right > 0 || list.iter().all(|t| t.way != Way::RightAnswers), "{} has no right answers to train on", o.examples);

    #[derive(Deserialize)]
    struct Id {
        id: String,
    }
    let kept_back = read(&o.not_in)?;
    let ids: BTreeSet<String> = parse_problems(std::str::from_utf8(&kept_back)?)
        .with_context(|| o.not_in.display().to_string())?
        .into_iter()
        .map(|p| p.id)
        .collect();
    let used = std::fs::read_to_string(&e.file)?;
    let used = used.lines().map(|l| Ok(serde_json::from_str::<Id>(l)?.id)).collect::<anyhow::Result<BTreeSet<_>>>()?;
    let shared = used.intersection(&ids).count();
    ensure!(shared == 0, "{shared} questions of {} are also in {}, which must not be trained on", o.examples, o.not_in.display());

    // Git may give the program other line endings, which must not count as a change.
    let program = String::from_utf8(read(&ctx.root.join("tools/train/train.py"))?)?.replace("\r\n", "\n");
    let mut files = BTreeMap::from([
        ("trainings.json".to_string(), content),
        ("examples.jsonl".to_string(), read(&e.file)?),
        ("train.py".to_string(), program.into_bytes()),
    ]);
    for name in list.iter().flat_map(|t| [Some(&t.places), t.groups.as_ref()]).flatten() {
        files.insert(name.clone(), read(&folder.join(name))?);
    }
    for t in &list {
        let file = folder.join(&t.places);
        let places = Places::load(&file)?;
        places.exist(ctx).with_context(|| file.display().to_string())?;
        if let Some(name) = &t.groups {
            let groups: Vec<Group> = serde_json::from_slice(&files[name]).with_context(|| name.clone())?;
            let targets: Vec<&Target> = groups.iter().flat_map(|g| &g.targets).collect();
            ensure!(!targets.is_empty() && groups.iter().all(|g| !g.targets.is_empty()), "{name}: a group has no columns");
            for group in &groups {
                let rows: BTreeSet<_> = group.targets.iter().filter_map(|t| ctx.inventory.resolve(&t.tensor)).map(|e| e.shape[0]).collect();
                ensure!(rows.len() <= 1, "{name}: the columns of a group must be equally long");
            }
            for target in targets {
                ensure!(
                    !target.columns.is_empty() && places.has_columns(ctx, &target.tensor, &target.columns),
                    "{name}: not every weight of the columns in {} is in {} (make it with `places --whole-columns`)", target.tensor, t.places
                );
            }
        }
    }
    Ok(Plan {
        names: list.iter().map(|t| t.name.clone()).collect(),
        // The whole list, so that the run's record shows every setting.
        settings: json!({ "examples_from": o.examples, "not_in": Fingerprint::of_bytes(&kept_back), "limit_steps": o.limit_steps, "trainings": list }),
        files,
    })
}

/// The names of the trainings in a run.
pub fn names(run: &RunRecord) -> anyhow::Result<Vec<String>> {
    let list = Vec::<Training>::deserialize(&run.settings["trainings"]).with_context(|| format!("{}: bad list of trainings", run.id))?;
    Ok(list.into_iter().map(|t| t.name).collect())
}

/// The files of a finished training: the patch and the log.
pub fn results(name: &str) -> [String; 2] {
    [format!("{name}.safetensors"), format!("{name}.json")]
}

/// What a training that isn't finished goes on from.
pub fn state(name: &str) -> String {
    format!("{name}.state.pt")
}

/// Whether both files are there and can be read. A job can end while one is being written.
pub fn is_done(dir: &Path, name: &str) -> bool {
    let [patch, log] = results(name);
    let log = std::fs::read(dir.join(log)).is_ok_and(|text| serde_json::from_slice::<serde_json::Value>(&text).is_ok());
    log && Patch::load(&dir.join(patch)).is_ok()
}

/// What a run already has, for the next job: the results of finished trainings
/// and the states of the others. Also returns how many are finished.
pub fn earlier(dir: &Path, names: &[String]) -> anyhow::Result<(BTreeMap<String, Vec<u8>>, usize)> {
    let (mut files, mut done) = (BTreeMap::new(), 0);
    for name in names {
        let wanted = if is_done(dir, name) {
            done += 1;
            results(name).to_vec()
        } else {
            vec![state(name)]
        };
        for file in wanted.into_iter().filter(|f| dir.join(f).exists()) {
            files.insert(file.clone(), std::fs::read(dir.join(file))?);
        }
    }
    Ok((files, done))
}

/// Removes the states of finished trainings.
pub fn drop_old_states(dir: &Path, names: &[String]) -> anyhow::Result<()> {
    for name in names {
        let state = dir.join(state(name));
        if is_done(dir, name) && state.exists() {
            std::fs::remove_file(state)?;
        }
    }
    Ok(())
}

/// Fingerprints of the files, for the run's record.
pub fn fingerprints(files: &BTreeMap<String, Vec<u8>>) -> BTreeMap<String, Fingerprint> {
    files.iter().map(|(name, data)| (name.clone(), Fingerprint::of_bytes(data))).collect()
}
