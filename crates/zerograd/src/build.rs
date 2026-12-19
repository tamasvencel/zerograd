//! Building a model folder from the base and a list of patches.
//!
//! An edited model is a byte copy of the base with the patched elements written in
//! place. Nothing is re-serialised, so an empty patch list gives files identical to
//! the base by construction, and the same patches give the same bytes on any machine.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{bail, Context as _};
use memmap2::MmapMut;

use crate::context::Context;
use crate::fingerprint::Fingerprint;
use crate::patch::Patch;

/// Copies every base file into `out_dir`, applies `patches` in order, and returns the
/// fingerprints of the written `.safetensors` files.
///
/// Before writing each element it checks that the bytes there equal the patch's
/// `old` value: a patch applied to the wrong parent is an error, never a silent mix.
pub fn build_model(ctx: &Context, patches: &[Patch], out_dir: &Path) -> anyhow::Result<BTreeMap<String, Fingerprint>> {
    let base_dir = ctx.root.join(&ctx.base.dir);
    fs::create_dir_all(out_dir).with_context(|| format!("creating {}", out_dir.display()))?;
    for name in ctx.base.files.keys() {
        fs::copy(base_dir.join(name), out_dir.join(name)).with_context(|| format!("copying {name}"))?;
    }

    // Group the patched tensors by file, so each file is mapped once.
    let mut files: BTreeMap<String, MmapMut> = BTreeMap::new();
    for (p_i, patch) in patches.iter().enumerate() {
        for (tensor, tp) in &patch.tensors {
            let e = ctx.inventory.resolve(tensor).with_context(|| format!("patch {p_i}: unknown tensor {tensor}"))?;
            if tp.idx.last().is_some_and(|&last| last >= e.numel()) {
                bail!("patch {p_i}: {tensor} has an index past its {} elements", e.numel());
            }
            if !files.contains_key(&e.file) {
                let f = fs::OpenOptions::new().read(true).write(true).open(out_dir.join(&e.file))?;
                // SAFETY: this is our own fresh copy; nothing else has it open.
                files.insert(e.file.clone(), unsafe { MmapMut::map_mut(&f) }?);
            }
            let map = files.get_mut(&e.file).unwrap();
            for ((&flat, &old), &new) in tp.idx.iter().zip(&tp.old).zip(&tp.new) {
                let at = (e.data_start + 2 * flat) as usize;
                let here = u16::from_le_bytes([map[at], map[at + 1]]);
                if here != old {
                    bail!(
                        "patch {p_i}: {tensor} element {flat} is {here:#06x}, but the patch expects {old:#06x} \
                         (wrong parent, or the patches are out of order)"
                    );
                }
                map[at..at + 2].copy_from_slice(&new.to_le_bytes());
            }
        }
    }
    for map in files.values() {
        map.flush()?;
    }
    drop(files); // unmap before hashing (and before Windows lets anyone rename the folder)

    let mut fps = BTreeMap::new();
    for name in ctx.base.files.keys().filter(|n| n.ends_with(".safetensors")) {
        fps.insert(name.clone(), Fingerprint::of_file(&out_dir.join(name))?);
    }
    Ok(fps)
}
