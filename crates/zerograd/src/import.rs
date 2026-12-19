//! Importing an outside checkpoint (for example MIT's edited model, or a
//! fine-tuned baseline) as a release: compare it with the base weight by weight
//! and record every difference as a patch, labelled `external` or `trained`.
//!
//! The checkpoint may be split into several `*.safetensors` files; it must contain
//! exactly the base model's tensors with the same shapes and types.

use std::path::Path;

use anyhow::{bail, Context as _};
use safetensors::Dtype;

use crate::context::Context;
use crate::edit::Label;
use crate::model::{Inventory, ModelBytes};
use crate::patch::{Patch, TensorPatch};
use crate::release::{record_release, Provenance, Release};

pub fn import_checkpoint(ctx: &Context, folder: &Path, label: Label, source: &str) -> anyhow::Result<Release> {
    if !matches!(label, Label::External | Label::Trained) {
        bail!("an import must be labelled external or trained, not {label:?}");
    }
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
    drop((base, other)); // unmap before building

    let provenance = Provenance {
        parent: ctx.base.id.clone(),
        label,
        author: None,
        edit: None,
        edit_text: None,
        source: Some(source.to_string()),
    };
    record_release(ctx, &patch, provenance)
}
