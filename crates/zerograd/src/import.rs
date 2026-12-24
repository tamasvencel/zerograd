//! Importing an outside checkpoint (for example MIT's edited model, or a
//! fine-tuned baseline) as a release: compare it with the base weight by weight
//! and record every difference as a patch, labelled `external` or `trained`.
//! A trained model can also come as a patch file. It must have kept to its places,
//! the list of weights it was allowed to change.
//!
//! The checkpoint may be split into several `*.safetensors` files; it must contain
//! exactly the base model's tensors with the same shapes and types.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{bail, ensure, Context as _};
use safetensors::Dtype;

use crate::context::Context;
use crate::edit::Label;
use crate::fingerprint::Fingerprint;
use crate::model::{Inventory, ModelBytes};
use crate::patch::{Patch, TensorPatch};
use crate::places::Places;
use crate::release::{record_release, Provenance, Release};

/// Which settings or tokenizer files of a checkpoint differ from the base's. They
/// aren't imported, so the release runs with the base's files.
pub fn other_files(ctx: &Context, folder: &Path) -> anyhow::Result<Vec<String>> {
    let base = ctx.root.join(&ctx.base.dir);
    let mut names: BTreeSet<String> = ctx.base.files.keys().cloned().collect();
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        if entry.file_type()?.is_file() {
            names.insert(entry.file_name().to_string_lossy().into_owned());
        }
    }
    let matters = |n: &String| {
        (n.ends_with(".json") || n.ends_with(".jinja") || n.ends_with(".txt")) && !n.ends_with(".safetensors.index.json")
    };
    let mut found = Vec::new();
    for name in names.into_iter().filter(matters) {
        let read = |dir: &Path| std::fs::read(dir.join(&name)).ok();
        match (read(&base), read(folder)) {
            (Some(ours), Some(theirs)) if ours != theirs => {
                let parse = |b: &[u8]| serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(b).ok();
                match parse(&ours).zip(parse(&theirs)) {
                    // The same content written differently.
                    Some((ours, theirs)) if ours == theirs => {}
                    Some((ours, theirs)) => {
                        let keys: BTreeSet<&String> = ours.keys().chain(theirs.keys()).filter(|k| ours.get(*k) != theirs.get(*k)).collect();
                        let keys: Vec<&str> = keys.into_iter().map(String::as_str).collect();
                        found.push(format!("{name}: differs in {}", keys.join(", ")));
                    }
                    None => found.push(format!("{name}: differs")),
                }
            }
            (Some(_), None) => found.push(format!("{name}: only in the base")),
            (None, Some(_)) => found.push(format!("{name}: only in the checkpoint")),
            _ => {}
        }
    }
    Ok(found)
}

pub fn import_checkpoint(ctx: &Context, folder: &Path, label: Label, source: &str) -> anyhow::Result<Release> {
    match label {
        Label::External => record(ctx, &compare(ctx, folder)?, label, source, None),
        Label::Trained => bail!("a trained model needs the list of weights it was allowed to change: --only <places>"),
        _ => bail!("an import must be labelled external or trained, not {label:?}"),
    }
}

/// Imports a trained model, a folder or a patch file, if it changed only weights
/// that are in the list `only`.
pub fn import_trained(ctx: &Context, from: &Path, only: &Path, source: &str) -> anyhow::Result<Release> {
    let places = Places::load(only)?;
    let patch = if from.is_dir() { compare(ctx, from)? } else { load_patch(ctx, from)? };
    places.check(&patch)?;
    for (name, t) in &patch.tensors {
        let broken = t.new.iter().filter(|&&b| !half::bf16::from_bits(b).is_finite()).count();
        ensure!(broken == 0, "{name}: {broken} new values are infinite or not a number: the training blew up");
    }
    record(ctx, &patch, Label::Trained, source, Some(Fingerprint::of_file(only)?))
}

/// Reads a patch and checks that its old values are the base's.
fn load_patch(ctx: &Context, path: &Path) -> anyhow::Result<Patch> {
    let mut patch = Patch::load(path)?;
    let base = ModelBytes::open_base(ctx)?;
    for (name, t) in &patch.tensors {
        let e = ctx.inventory.entries().iter().find(|e| e.full_name == *name && e.dtype == Dtype::BF16);
        let e = e.with_context(|| format!("{name}: the base model has no BF16 tensor of this name"))?;
        for (&i, &old) in t.idx.iter().zip(&t.old) {
            if i >= e.numel() || base.get_bits(e, i) != old {
                bail!("{name}: the old value at position {i} isn't the base's, so this patch is for another model");
            }
        }
    }
    // Leave out what didn't change, so that a patch gives the same release as a folder.
    for t in patch.tensors.values_mut() {
        let changed: Vec<usize> = (0..t.idx.len()).filter(|&k| t.old[k] != t.new[k]).collect();
        *t = TensorPatch {
            idx: changed.iter().map(|&k| t.idx[k]).collect(),
            old: changed.iter().map(|&k| t.old[k]).collect(),
            new: changed.iter().map(|&k| t.new[k]).collect(),
        };
    }
    patch.tensors.retain(|_, t| !t.idx.is_empty());
    Ok(patch)
}

/// Every weight in which a checkpoint folder differs from the base.
fn compare(ctx: &Context, folder: &Path) -> anyhow::Result<Patch> {
    // Reading the folder's inventory also refuses a tensor that appears in two files.
    let theirs = Inventory::from_dir(folder).with_context(|| format!("reading the checkpoint in {}", folder.display()))?;

    // Same tensors, shapes and types as the base, in both directions.
    let mut problems = Vec::new();
    for b in ctx.inventory.entries() {
        match theirs.resolve(&b.full_name) {
            None => problems.push(format!("{}: missing from the checkpoint", b.full_name)),
            Some(t) if t.shape != b.shape || t.dtype != b.dtype => problems.push(format!(
                "{}: checkpoint has {:?} {:?}, base has {:?} {:?}",
                b.full_name, t.dtype, t.shape, b.dtype, b.shape
            )),
            _ => {}
        }
    }
    for t in theirs.entries() {
        if ctx.inventory.resolve(&t.full_name).is_none() {
            problems.push(format!("{}: not in the base model", t.full_name));
        }
    }
    if !problems.is_empty() {
        bail!("the checkpoint doesn't match the base model:\n  {}", problems.join("\n  "));
    }

    // Compare tensor by tensor through memory maps: equal bytes are skipped quickly,
    // and only differing BF16 elements go into the patch.
    let base = ModelBytes::open_base(ctx)?;
    let other = ModelBytes::open(folder, &theirs)?;
    let mut patch = Patch::default();
    for b in ctx.inventory.entries() {
        let t = theirs.resolve(&b.full_name).unwrap();
        let (old, new) = (base.tensor_bytes(b), other.tensor_bytes(t));
        if old == new {
            continue;
        }
        if b.dtype != Dtype::BF16 {
            bail!(
                "{}: the checkpoint changed this {:?} tensor; patches store BF16 values only, \
                 so changes to {:?} tensors can't be imported yet",
                b.full_name, b.dtype, b.dtype
            );
        }
        let mut tp = TensorPatch { idx: Vec::new(), old: Vec::new(), new: Vec::new() };
        for (k, (o, n)) in old.chunks_exact(2).zip(new.chunks_exact(2)).enumerate() {
            if o != n {
                tp.idx.push(k as u64);
                tp.old.push(u16::from_le_bytes([o[0], o[1]]));
                tp.new.push(u16::from_le_bytes([n[0], n[1]]));
            }
        }
        patch.tensors.insert(b.full_name.clone(), tp);
    }
    Ok(patch)
}

fn record(ctx: &Context, patch: &Patch, label: Label, source: &str, places: Option<Fingerprint>) -> anyhow::Result<Release> {
    let provenance = Provenance {
        parent: ctx.base.id.clone(),
        label,
        author: None,
        edit: None,
        edit_text: None,
        source: Some(source.to_string()),
        places,
    };
    record_release(ctx, patch, provenance)
}
