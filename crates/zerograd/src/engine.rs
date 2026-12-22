//! Running the model with llama.cpp and reading its internal values.
//!
//! `Point` says where in the model a value is taken. `Engine` needs the
//! `engine` feature (build-engine.cmd); everything else in zerograd works
//! without it.

/// The model's number of layers.
pub const LAYERS: u32 = 24;

/// A place in each layer where values can be read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Point {
    /// The residual stream after the layer.
    Residual,
    /// What the layer's MLP adds to the residual stream.
    MlpOut,
    /// The MLP's neuron activations, which `down_proj` turns into `MlpOut`.
    Neurons,
}

impl Point {
    /// llama.cpp's name for this value. Fixed for the pinned llama.cpp version.
    pub fn tensor_name(self, layer: u32) -> String {
        let name = match self {
            Point::Residual => "l_out",
            Point::MlpOut => "ffn_out",
            Point::Neurons => "ffn_swiglu",
        };
        format!("{name}-{layer}")
    }

    /// The name used in files and on the command line.
    pub fn name(self) -> &'static str {
        match self {
            Point::Residual => "residual",
            Point::MlpOut => "mlp_out",
            Point::Neurons => "neurons",
        }
    }

    pub fn from_name(name: &str) -> anyhow::Result<Point> {
        [Point::Residual, Point::MlpOut, Point::Neurons]
            .into_iter()
            .find(|p| p.name() == name)
            .ok_or_else(|| anyhow::anyhow!("unknown point {name:?}: use residual, mlp_out or neurons"))
    }

    /// How many numbers it has per token.
    pub fn width(self) -> usize {
        match self {
            Point::Residual | Point::MlpOut => 1024,
            Point::Neurons => 3584,
        }
    }
}

/// Called with the point, the layer, the position of the first row, and the
/// rows themselves (one per token, `width` numbers each).
pub type OnRows<'a> = dyn FnMut(Point, u32, usize, &[f32]) -> anyhow::Result<()> + 'a;

#[cfg(feature = "engine")]
pub use with_llama::Engine;

#[cfg(feature = "engine")]
mod with_llama {
    use std::collections::BTreeMap;
    use std::num::NonZeroU32;
    use std::path::Path;
    use std::sync::OnceLock;

    use anyhow::{anyhow, bail, ensure, Context as _};
    use llama_cpp_4::context::tensor_transaction::{
        CapturedTensorData, TensorAccess, TensorElementType, TensorRowMapping, TensorSelector, TensorTransactions,
        MAX_TENSOR_ELEMENTS,
    };
    use llama_cpp_4::prelude::*;

    use super::{OnRows, Point, LAYERS};

    /// Tokens processed at a time when nothing limits it further.
    const MAX_CHUNK: usize = 512;

    /// llama.cpp may be started only once per process.
    fn backend() -> anyhow::Result<&'static LlamaBackend> {
        static BACKEND: OnceLock<std::result::Result<LlamaBackend, String>> = OnceLock::new();
        BACKEND
            .get_or_init(|| {
                let mut backend = LlamaBackend::init().map_err(|e| e.to_string())?;
                backend.void_logs();
                Ok(backend)
            })
            .as_ref()
            .map_err(|e| anyhow!("starting llama.cpp: {e}"))
    }

    pub struct Engine {
        model: LlamaModel,
        threads: i32,
    }

    impl Engine {
        /// Loads a GGUF. With the `cuda` feature the whole model goes to the GPU.
        pub fn load(gguf: &Path) -> anyhow::Result<Engine> {
            let model = LlamaModel::load_from_file(backend()?, gguf, &LlamaModelParams::default())
                .with_context(|| format!("loading {}", gguf.display()))?;
            let (layers, width) = (model.n_layer() as u32, model.n_embd() as usize);
            ensure!(
                layers == LAYERS && width == Point::Residual.width(),
                "{} has {layers} layers of width {width}, not Qwen3.5-0.8B's {LAYERS} of {}",
                gguf.display(),
                Point::Residual.width()
            );
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get() as i32);
            Ok(Engine { model, threads })
        }

        /// The number of different tokens.
        pub fn vocab_size(&self) -> i32 {
            self.model.n_vocab()
        }

        /// Text to token ids. Special tokens written in the text count as special,
        /// and nothing is added at the start.
        pub fn tokenize(&self, text: &str) -> anyhow::Result<Vec<i32>> {
            let tokens = self.model.str_to_token_with_special(text, AddBos::Never, Special::Tokenize)?;
            Ok(tokens.iter().map(|t| t.0).collect())
        }

        /// Runs the model over `ids`, hands every captured value to `on_rows`, and
        /// returns the logits (one score per possible next token) at the last position.
        ///
        /// Long texts are read in chunks; the model's state carries over, so the
        /// result is the same as in one go.
        pub fn read(&self, ids: &[i32], capture: &[(Point, u32)], on_rows: &mut OnRows) -> anyhow::Result<Vec<f32>> {
            ensure!(!ids.is_empty(), "nothing to read: no tokens");
            let vocab = self.model.n_vocab();
            if let Some(bad) = ids.iter().find(|&&t| t < 0 || t >= vocab) {
                bail!("token id {bad} is outside the vocabulary of {vocab}");
            }
            let mut wanted = BTreeMap::new(); // sorted by name, as the capture API requires
            for &(point, layer) in capture {
                ensure!(layer < LAYERS, "layer {layer} doesn't exist (0 to {})", LAYERS - 1);
                wanted.insert(point.tensor_name(layer), (point, layer));
            }

            // The capture API keeps a limited amount of numbers per step.
            let per_token: usize = wanted.values().map(|(p, _)| p.width()).sum();
            let chunk = MAX_CHUNK.min(MAX_TENSOR_ELEMENTS / per_token.max(1)).min(ids.len());

            let mut params = LlamaContextParams::default()
                .with_n_ctx(NonZeroU32::new(ids.len() as u32))
                .with_n_batch(chunk as u32)
                .with_n_ubatch(chunk as u32)
                .with_n_threads(self.threads)
                .with_n_threads_batch(self.threads);
            if !wanted.is_empty() {
                let selectors = wanted
                    .iter()
                    .map(|(name, (point, _))| {
                        TensorSelector::new(
                            name.clone(),
                            TensorElementType::F32,
                            point.width(),
                            chunk,
                            TensorAccess::ReadOnly,
                            TensorRowMapping::BatchTokens,
                            true, // keep the values for take_captures
                        )
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                params = params.with_tensor_transactions(TensorTransactions::capture(selectors)?);
            }
            let mut ctx = self.model.new_context(backend()?, params)?;

            // In its last layer llama.cpp only keeps positions whose logits were asked for.
            let all_logits = wanted.values().any(|(_, layer)| *layer == LAYERS - 1);
            let mut batch = LlamaBatch::new(chunk, 1);
            let mut last = 0;
            for (n, part) in ids.chunks(chunk).enumerate() {
                let first = n * chunk;
                batch.clear();
                for (i, &id) in part.iter().enumerate() {
                    let is_last = first + i + 1 == ids.len();
                    batch.add(LlamaToken(id), (first + i) as i32, &[0], all_logits || is_last)?;
                }
                ctx.decode(&mut batch)?;
                last = part.len() - 1;
                if wanted.is_empty() {
                    continue;
                }
                let captures = ctx.tensor_transactions_mut().context("capturing is off")?.take_captures();
                let mut seen: BTreeMap<String, usize> = BTreeMap::new();
                for c in captures {
                    let &(point, layer) = wanted.get(&c.name).with_context(|| format!("unexpected value {}", c.name))?;
                    let CapturedTensorData::F32(rows) = &c.data else { bail!("{} is not f32", c.name) };
                    let done = seen.entry(c.name.clone()).or_default();
                    on_rows(point, layer, first + *done, rows)?;
                    *done += rows.len() / point.width();
                }
                for name in wanted.keys() {
                    let rows = seen.get(name).copied().unwrap_or(0);
                    ensure!(rows == part.len(), "{name}: got {rows} rows for {} tokens", part.len());
                }
            }
            Ok(ctx.get_logits_ith(last as i32).to_vec())
        }
    }
}
