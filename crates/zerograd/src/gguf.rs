//! GGUF files: the format llama.cpp runs. A release is converted once, with
//! llama.cpp's own converter, and kept in `models/gguf/`.
//!
//! Next to each GGUF, `<file>.json` says which release it holds. It is checked,
//! together with the file's fingerprint, every time the GGUF is used, so a file
//! left over from another model can never be run by mistake.

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, ensure, Context as _};
use serde::{Deserialize, Serialize};

use crate::context::Context;
use crate::fingerprint::Fingerprint;

/// The llama.cpp version used for everything (build b12388).
pub const LLAMA_COMMIT: &str = "1c2adc75f619d05efc5d49ce08eaaa96272ebfa2";

/// Number format of the weights in a GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    /// Exact: for the laptop, and for all recording and comparing.
    F32,
    /// Faster and half the size, but noisier: only for generating on Kaggle.
    F16,
}

impl std::fmt::Display for Format {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(match self {
            Format::F32 => "f32",
            Format::F16 => "f16",
        })
    }
}

/// What `<file>.gguf.json` holds.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Sidecar {
    release: Fingerprint,
    format: Format,
    llama_cpp: String,
    file: Fingerprint,
}

/// Returns the GGUF of a release (or of `base`), converting it first if needed.
pub fn ensure(ctx: &Context, id: &str, format: Format) -> anyhow::Result<PathBuf> {
    ensure_with(ctx, id, format, &|model, out, format| convert(&ctx.root, model, out, format))
}

/// `ensure` with the converter passed in: `convert(model folder, output file, format)`.
pub fn ensure_with(
    ctx: &Context,
    id: &str,
    format: Format,
    convert: &dyn Fn(&Path, &Path, Format) -> anyhow::Result<()>,
) -> anyhow::Result<PathBuf> {
    // The base has no release record; its files are listed in models/base.json.
    let release = if id == "base" { None } else { Some(crate::release::load_release(ctx, id)?.0) };
    let (full_id, name) = match &release {
        None => (&ctx.base.id, "base"),
        Some(r) => (&r.id, r.id.short()),
    };
    let dir = ctx.root.join("models").join("gguf");
    let path = dir.join(format!("{name}-{format}.gguf"));
    let sidecar = dir.join(format!("{name}-{format}.gguf.json"));

    if path.exists() {
        check(&path, &sidecar, full_id, format)
            .with_context(|| format!("{} can't be trusted; delete it to convert again", path.display()))?;
        return Ok(path);
    }

    let model = match &release {
        None => {
            crate::base::verify_base(&ctx.root, &ctx.base)?;
            ctx.root.join(&ctx.base.dir)
        }
        Some(r) => {
            let built = ctx.built_dir().join(name);
            if !built.exists() {
                crate::release::build_release(ctx, r.id.as_str(), None)?;
            }
            ensure!(
                crate::release::no_others(ctx, &built)?,
                "{} holds files that don't belong to the model; delete it to build it again",
                built.display()
            );
            check_built(&built, crate::release::files_of(ctx, r))?;
            built
        }
    };

    std::fs::create_dir_all(&dir)?;
    let partial = dir.join(format!("{name}-{format}.{}.gguf.partial", std::process::id()));
    let converted = convert(&model, &partial, format).and_then(|()| {
        let record = Sidecar {
            release: full_id.clone(),
            format,
            llama_cpp: LLAMA_COMMIT.to_string(),
            file: Fingerprint::of_file(&partial)?,
        };
        // The record goes first: a GGUF is only ever in place together with it.
        std::fs::write(&sidecar, serde_json::to_string_pretty(&record)? + "\n")?;
        std::fs::rename(&partial, &path)?;
        Ok(())
    });
    if let Err(e) = converted {
        let _ = std::fs::remove_file(&partial);
        let _ = std::fs::remove_file(&sidecar);
        return Err(e.context(format!("converting {name} to GGUF")));
    }
    Ok(path)
}

fn check(path: &Path, sidecar: &Path, release: &Fingerprint, format: Format) -> anyhow::Result<()> {
    let text = std::fs::read_to_string(sidecar).with_context(|| format!("no record at {}", sidecar.display()))?;
    let record: Sidecar = serde_json::from_str(&text).with_context(|| format!("bad record {}", sidecar.display()))?;
    ensure!(record.release == *release, "it was made from {}, not {release}", record.release);
    ensure!(record.format == format, "it is recorded as {}, not {format}", record.format);
    ensure!(record.llama_cpp == LLAMA_COMMIT, "it was made with llama.cpp {}", record.llama_cpp);
    ensure!(Fingerprint::of_file(path)? == record.file, "the file was changed after it was made");
    Ok(())
}

/// A built model folder may be old or edited by hand, so compare it with the release.
fn check_built<'a>(built: &Path, files: impl Iterator<Item = (&'a String, &'a Fingerprint)>) -> anyhow::Result<()> {
    for (name, expected) in files {
        let path = built.join(name);
        let same = path.is_file() && Fingerprint::of_file(&path)? == *expected;
        ensure!(same, "{} doesn't match its release; delete {} to build it again", path.display(), built.display());
    }
    Ok(())
}

/// The Python that has the converter's packages: `$ZEROGRAD_PYTHON`, or the one in tools/.venv.
pub fn python(root: &Path) -> PathBuf {
    match std::env::var_os("ZEROGRAD_PYTHON") {
        Some(p) => PathBuf::from(p),
        None if cfg!(windows) => root.join("tools/.venv/Scripts/python.exe"),
        None => root.join("tools/.venv/bin/python"),
    }
}

/// Runs llama.cpp's converter.
fn convert(root: &Path, model: &Path, out: &Path, format: Format) -> anyhow::Result<()> {
    let python = python(root);
    let script = root.join("third_party/llama.cpp/convert_hf_to_gguf.py");
    crate::log::progress(format_args!("converting {} to {format}...", model.display()));
    let result = Command::new(&python)
        .arg(&script)
        .arg(model)
        .args(["--outtype", &format.to_string(), "--outfile"])
        .arg(out)
        .output()
        .with_context(|| format!("running {}", python.display()))?;
    if !result.status.success() {
        let text = String::from_utf8_lossy(&result.stderr);
        let lines: Vec<&str> = text.lines().collect();
        bail!("the converter failed:\n{}", lines[lines.len().saturating_sub(15)..].join("\n"));
    }
    Ok(())
}
