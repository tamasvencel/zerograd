//! Releases: permanent, fingerprinted records of "parent + patch".
//!
//! `releases/<short id>/` holds `release.json` (the record), `patch.safetensors` and,
//! for edits, `edit.zg` (the exact file that was applied). Records are never changed
//! after creation. The id is the fingerprint of the parent id and the patch
//! fingerprint, so the same change to the same parent always gets the same id.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context as _};
use serde::{Deserialize, Serialize};

pub use crate::build::build_model;
use crate::context::Context;
use crate::edit::{check, check_stored, compute_patch, Author, EditError, Label};
use crate::fingerprint::Fingerprint;
use crate::model::ModelBytes;
use crate::patch::{Patch, TensorPatch};

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Release {
    /// `release_id(parent, patch)`.
    pub id: Fingerprint,
    /// The base id or a release id.
    pub parent: Fingerprint,
    /// Fingerprint of `patch.safetensors`.
    pub patch: Fingerprint,
    /// Fingerprint of the edit file's bytes; `None` for imports.
    pub edit: Option<Fingerprint>,
    pub label: Label,
    pub changed_weights: u64,
    pub author: Option<Author>,
    /// Where an imported checkpoint came from; `None` for edits.
    pub source: Option<String>,
    /// Fingerprint of the list of weights a training was allowed to change; `None`
    /// for everything else and in older records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub places: Option<Fingerprint>,
    /// Exposure-log entries the author had seen (filled in from Plan 2 on).
    pub exposure: Vec<u64>,
    /// Fingerprints of the built model's `.safetensors` files.
    pub model_files: BTreeMap<String, Fingerprint>,
    /// Creation time, RFC 3339 UTC. Not part of the id.
    pub created: String,
}

pub fn release_id(parent: &Fingerprint, patch: &Fingerprint) -> Fingerprint {
    Fingerprint::of_bytes(format!("{parent}\n{patch}").as_bytes())
}

fn release_dir(ctx: &Context, id: &Fingerprint) -> PathBuf {
    ctx.releases_dir().join(id.short())
}

/// A temporary folder next to `final_dir`, renamed into place when complete, so a
/// crash never leaves a half-written folder that looks finished.
fn staging_dir(final_dir: &Path) -> anyhow::Result<tempfile::TempDir> {
    let parent = final_dir.parent().context("folder has no parent")?;
    fs::create_dir_all(parent)?;
    Ok(tempfile::Builder::new().prefix(".staging-").tempdir_in(parent)?)
}

fn read_record(dir: &Path) -> anyhow::Result<Release> {
    let path = dir.join("release.json");
    let text = fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

/// Writes `releases/<short>/`. Does nothing if that folder already holds the same
/// id; refuses if it holds a different one. Never overwrites.
pub fn save_release(ctx: &Context, r: &Release, patch: &Patch, edit_text: Option<&str>) -> anyhow::Result<()> {
    let dir = release_dir(ctx, &r.id);
    if dir.exists() {
        let existing = read_record(&dir)?;
        if existing.id == r.id {
            return Ok(());
        }
        bail!("{} already holds a different release ({})", dir.display(), existing.id);
    }
    let staging = staging_dir(&dir)?;
    let fp = patch.save(&staging.path().join("patch.safetensors"))?;
    if fp != r.patch {
        bail!("the patch does not match the record's patch fingerprint");
    }
    fs::write(staging.path().join("release.json"), serde_json::to_string_pretty(r)? + "\n")?;
    if let Some(text) = edit_text {
        fs::write(staging.path().join("edit.zg"), text)?;
    }
    fs::rename(staging.keep(), &dir).with_context(|| format!("moving the release into {}", dir.display()))?;
    Ok(())
}

/// Loads a release by `sha256:<hex>` or a hex prefix of at least 12 letters, and
/// checks its patch file against the record.
pub fn load_release(ctx: &Context, id: &str) -> anyhow::Result<(Release, Patch)> {
    if id == "base" {
        bail!("`base` is the original model, not a release; to check its files, use: zerograd base verify");
    }
    let hex = id.strip_prefix("sha256:").unwrap_or(id);
    if hex.len() < 12 || hex.len() > 64 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        bail!("release id {id:?} must be at least 12 lowercase hex letters (optionally after sha256:), or `base` for the original model");
    }
    // Folders are named by the first 12 letters, and saving refuses a second release
    // with the same 12, so a 12-letter prefix is always unique.
    let dir = ctx.releases_dir().join(&hex[..12]);
    if !dir.exists() {
        bail!("no release {id} (looked in {})", dir.display());
    }
    let r = read_record(&dir)?;
    if !r.id.as_str()["sha256:".len()..].starts_with(hex) {
        bail!("no release {id} ({} holds {})", dir.display(), r.id);
    }
    if release_id(&r.parent, &r.patch) != r.id {
        bail!("release {}: its id does not match its parent and patch (record edited?)", r.id.short());
    }
    let patch_path = dir.join("patch.safetensors");
    if Fingerprint::of_file(&patch_path)? != r.patch {
        bail!("release {}: patch.safetensors does not match the fingerprint in the record (the patch file was changed)", r.id.short());
    }
    if crate::author::is_on(&ctx.root) {
        // MIT's edit, for example, must stay unseen until our own is done.
        if matches!(r.label, Label::External | Label::Trained) {
            bail!("release {} is a model from outside: the author can't look into it", r.id.short());
        }
        if r.parent != ctx.base.id && r.parent != r.id {
            load_release(ctx, r.parent.as_str())?;
        }
    }
    let patch = Patch::load(&patch_path)?;
    Ok((r, patch))
}

/// The full id of a release given in short, or of `base`.
pub fn full_id(ctx: &Context, id: &str) -> anyhow::Result<Fingerprint> {
    if id == "base" {
        return Ok(ctx.base.id.clone());
    }
    Ok(load_release(ctx, id)?.0.id)
}

/// The patches from the base to this release, oldest first.
pub fn chain(ctx: &Context, id: &Fingerprint) -> anyhow::Result<Vec<Patch>> {
    let mut patches = Vec::new();
    let mut cur = id.clone();
    while cur != ctx.base.id {
        let (r, p) = load_release(ctx, cur.as_str())?;
        if r.parent == r.id || patches.len() > 100_000 {
            bail!("release chain of {} does not lead back to the base", id.short());
        }
        patches.push(p);
        cur = r.parent;
    }
    patches.reverse();
    Ok(patches)
}

/// Every file of a release's model: its own weights, and the rest (settings,
/// tokenizer) as in the base.
pub fn files_of<'a>(ctx: &'a Context, r: &'a Release) -> impl Iterator<Item = (&'a String, &'a Fingerprint)> {
    ctx.base.files.iter().map(|(name, fp)| (name, r.model_files.get(name).unwrap_or(fp)))
}

/// Whether a built folder holds no file that doesn't belong to the model. The
/// converter would read a settings file that was put there.
pub fn no_others(ctx: &Context, built: &Path) -> anyhow::Result<bool> {
    for entry in fs::read_dir(built)? {
        if !ctx.base.files.contains_key(entry?.file_name().to_string_lossy().as_ref()) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Builds a release into `out` (default `models/built/<short>`) and returns the folder.
/// An existing default build is reused if its files still match the record.
pub fn build_release(ctx: &Context, id: &str, out: Option<&Path>) -> anyhow::Result<PathBuf> {
    let (r, _) = load_release(ctx, id)?;
    let default = ctx.built_dir().join(r.id.short());
    let out = out.map(Path::to_path_buf).unwrap_or_else(|| default.clone());
    if out.exists() {
        if out != default {
            bail!("{} already exists; choose another --out", out.display());
        }
        let ok = no_others(ctx, &out)? && files_of(ctx, &r).all(|(name, fp)| Fingerprint::of_file(&out.join(name)).is_ok_and(|actual| &actual == fp));
        if ok {
            return Ok(out);
        }
        fs::remove_dir_all(&out)?; // a stale or broken build of ours: rebuild it
    }
    let staging = staging_dir(&out)?;
    let fps = build_model(ctx, &chain(ctx, &r.id)?, staging.path())?;
    if fps != r.model_files {
        bail!("building {} gave different files than its record", r.id.short());
    }
    fs::rename(staging.keep(), &out)?;
    Ok(out)
}

/// The releases from the base's first child to this one, oldest first.
pub fn history(ctx: &Context, id: &Fingerprint) -> anyhow::Result<Vec<Release>> {
    let mut all = Vec::new();
    let mut cur = id.clone();
    while cur != ctx.base.id {
        let r = load_release(ctx, cur.as_str())?.0;
        cur = r.parent.clone();
        all.push(r);
    }
    all.reverse();
    Ok(all)
}

/// The difference between the base and a release as one patch. Smaller than the
/// sum over its history if a later edit takes back an earlier one.
pub fn net_patch(ctx: &Context, id: &Fingerprint) -> anyhow::Result<Patch> {
    let mut patches = chain(ctx, id)?;
    if patches.len() == 1 {
        return Ok(patches.remove(0));
    }
    // Per weight: its value in the base and its value now.
    let mut all = BTreeMap::<String, BTreeMap<u64, (u16, u16)>>::new();
    for (tensor, t) in patches.into_iter().flat_map(|p| p.tensors) {
        let weights = all.entry(tensor).or_default();
        for ((&i, &old), &new) in t.idx.iter().zip(&t.old).zip(&t.new) {
            weights.entry(i).or_insert((old, new)).1 = new;
        }
    }
    let mut net = Patch::default();
    for (tensor, mut weights) in all {
        weights.retain(|_, (old, new)| old != new);
        if !weights.is_empty() {
            let (old, new) = weights.values().copied().unzip();
            net.tensors.insert(tensor, TensorPatch { idx: weights.into_keys().collect(), old, new });
        }
    }
    Ok(net)
}

/// How many weights of a release differ from the base.
pub fn net_changed(ctx: &Context, id: &Fingerprint) -> anyhow::Result<u64> {
    Ok(net_patch(ctx, id)?.changed_weights())
}

/// The edit file kept with a release must be the one in its record, and doing it
/// again must give the same patch.
fn verify_edit(ctx: &Context, r: &Release) -> anyhow::Result<()> {
    let Some(expected) = &r.edit else { return Ok(()) };
    let path = release_dir(ctx, &r.id).join("edit.zg");
    ensure!(Fingerprint::of_file(&path)? == *expected, "release {}: edit.zg was changed", r.id.short());
    let all = |errors: Vec<EditError>| {
        let lines: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
        anyhow::anyhow!("release {}: its edit no longer works:\n  {}", r.id.short(), lines.join("\n  "))
    };
    let c = check_stored(&path, ctx).map_err(all)?;
    ensure!(c.parent_id == r.parent, "release {}: edit.zg names another parent", r.id.short());
    let patch = compute_patch(&c, &open_parent(ctx, &c.parent_id)?, &ctx.inventory).map_err(all)?;
    ensure!(Fingerprint::of_bytes(&patch.to_bytes()?) == r.patch, "release {}: edit.zg gives another patch", r.id.short());
    ensure!(
        c.label == r.label && Some(&c.file.author) == r.author.as_ref(),
        "release {}: the label or author isn't the one that edit.zg gives",
        r.id.short()
    );
    Ok(())
}

/// Checks a release from the start: the base's files, every edit on the way
/// (doing it again), and a rebuild in a temporary folder against the record.
pub fn verify_release(ctx: &Context, id: &str) -> anyhow::Result<()> {
    let (r, _) = load_release(ctx, id)?;
    crate::base::verify_base(&ctx.root, &ctx.base)?;
    for step in history(ctx, &r.id)? {
        let patch = load_release(ctx, step.id.as_str())?.1;
        ensure!(patch.changed_weights() == step.changed_weights, "release {}: the number of changed weights is wrong", step.id.short());
        verify_edit(ctx, &step)?;
    }
    fs::create_dir_all(ctx.built_dir())?;
    let tmp = tempfile::Builder::new().prefix(".verify-").tempdir_in(ctx.built_dir())?;
    let fps = build_model(ctx, &chain(ctx, &r.id)?, tmp.path())?;
    let mut diffs = Vec::new();
    for (name, expected) in &r.model_files {
        match fps.get(name) {
            Some(actual) if actual == expected => {}
            Some(actual) => diffs.push(format!("{name}: record {expected}, rebuilt {actual}")),
            None => diffs.push(format!("{name}: missing from the rebuild")),
        }
    }
    diffs.extend(fps.keys().filter(|n| !r.model_files.contains_key(*n)).map(|n| format!("{n}: missing from the record")));
    if !diffs.is_empty() {
        bail!("release {} does not match its record:\n  {}", r.id.short(), diffs.join("\n  "));
    }
    Ok(())
}

/// The parent's weights: the base, or the parent release built into `models/built`.
pub fn open_parent(ctx: &Context, parent: &Fingerprint) -> anyhow::Result<ModelBytes> {
    if parent == &ctx.base.id {
        return ModelBytes::open_base(ctx);
    }
    let dir = build_release(ctx, parent.as_str(), None)?;
    ModelBytes::open(&dir, &ctx.inventory)
}

/// What a new release says about where it came from (everything except the patch).
pub struct Provenance<'a> {
    pub parent: Fingerprint,
    pub label: Label,
    pub author: Option<Author>,
    pub edit: Option<Fingerprint>,
    pub edit_text: Option<&'a str>,
    pub source: Option<String>,
    pub places: Option<Fingerprint>,
}

/// Turns a patch into a release: if it already exists, returns the stored record;
/// otherwise builds the model into `models/built/<short>` and saves the record.
/// Shared by `apply_edit` and the imports.
pub fn record_release(ctx: &Context, patch: &Patch, p: Provenance) -> anyhow::Result<Release> {
    let patch_fp = Fingerprint::of_bytes(&patch.to_bytes()?);
    let id = release_id(&p.parent, &patch_fp);
    if release_dir(ctx, &id).exists() {
        build_release(ctx, id.as_str(), None)?; // it may be gone, for example in a fresh clone
        return Ok(load_release(ctx, id.as_str())?.0);
    }
    // Everything the author had been shown when this release was made.
    let exposure = crate::log::Log::open(&ctx.root)?.entries().iter().map(|e| e.seq).collect();
    let mut patches = chain(ctx, &p.parent)?;
    patches.push(patch.clone());
    let built = ctx.built_dir().join(id.short());
    if built.exists() {
        fs::remove_dir_all(&built)?; // left over from an interrupted run
    }
    let staging = staging_dir(&built)?;
    let model_files = build_model(ctx, &patches, staging.path())?;
    fs::rename(staging.keep(), &built)?;
    let r = Release {
        id,
        parent: p.parent,
        patch: patch_fp,
        edit: p.edit,
        label: p.label,
        changed_weights: patch.changed_weights(),
        author: p.author,
        source: p.source,
        places: p.places,
        exposure,
        model_files,
        created: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
    };
    save_release(ctx, &r, patch, p.edit_text)?;
    Ok(r)
}

/// Checks an edit, computes its patch, builds the model and saves the release.
/// Applying the same edit again returns the stored record unchanged.
pub fn apply_edit(ctx: &Context, edit_path: &Path) -> Result<Release, Vec<EditError>> {
    let whole = |e: anyhow::Error| vec![EditError { line: 0, message: format!("{e:#}") }];

    let c = check(edit_path, ctx)?;
    let parent = open_parent(ctx, &c.parent_id).map_err(whole)?;
    let patch = compute_patch(&c, &parent, &ctx.inventory)?;
    drop(parent); // unmap the parent before building

    let provenance = Provenance {
        parent: c.parent_id.clone(),
        label: c.label,
        author: Some(c.file.author.clone()),
        edit: Some(c.edit_fingerprint.clone()),
        edit_text: Some(&c.text),
        source: None,
        places: None,
    };
    record_release(ctx, &patch, provenance).map_err(whole)
}
