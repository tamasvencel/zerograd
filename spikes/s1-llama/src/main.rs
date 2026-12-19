//! Spike S1: can we run Qwen3.5-0.8B through llama.cpp from Rust, and read
//! values from inside the model while it runs?
//!
//! Usage: s1-llama <model.gguf>
//!
//! Steps (numbered as in Plan 1, Task 2):
//!   4. load the model, print layer count and hidden size
//!   5. generate 300 tokens greedily with thinking on, measure speed
//!   6. list every graph tensor of layer 15 (name, type, shape), then capture
//!      layer 15's output for the last token: first 8 values and L2 norm

use std::ffi::{c_void, CStr};
use std::num::NonZeroU32;
use std::time::Instant;

use anyhow::{bail, Context};
use llama_cpp_4::context::tensor_transaction::{
    CapturedTensorData, TensorAccess, TensorSelector, TensorTransactions,
};
use llama_cpp_4::prelude::*;

/// The chat template (models/base/chat_template.jinja) renders one user turn,
/// with thinking on, as exactly this. The tokenizer adds no BOS token.
fn chat_prompt(question: &str) -> String {
    format!("<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n")
}

/// Puts the prompt into one batch. Only the last position asks for logits.
fn prompt_batch(tokens: &[LlamaToken]) -> anyhow::Result<LlamaBatch> {
    let mut batch = LlamaBatch::new(tokens.len().max(512), 1);
    for (i, &tok) in tokens.iter().enumerate() {
        batch.add(tok, i as i32, &[0], i == tokens.len() - 1)?;
    }
    Ok(batch)
}

// ---- Step 6a: list tensor names with a raw eval callback ----

/// One graph node seen during a forward pass.
struct NodeInfo {
    name: String,
    ty: String,
    ne: [i64; 4],
}

/// llama.cpp calls this twice per graph node: first with `ask = true`
/// ("do you want this one?"), later with the data. We only record the name,
/// type and shape and answer "no", so no data is ever copied.
unsafe extern "C" fn list_nodes(t: *mut llama_cpp_sys_4::ggml_tensor, ask: bool, user: *mut c_void) -> bool {
    if ask && !t.is_null() && !user.is_null() {
        let nodes = unsafe { &mut *user.cast::<Vec<NodeInfo>>() };
        let t = unsafe { &*t };
        let name = unsafe { CStr::from_ptr(t.name.as_ptr()) }.to_string_lossy().into_owned();
        let ty = unsafe { CStr::from_ptr(llama_cpp_sys_4::ggml_type_name(t.type_)) }
            .to_string_lossy()
            .into_owned();
        nodes.push(NodeInfo { name, ty, ne: t.ne });
    }
    false
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).context("usage: s1-llama <model.gguf>")?;
    // S1_THREADS overrides the thread count (this laptop: 4 performance + 4 efficiency cores).
    let threads = std::env::var("S1_THREADS").ok().and_then(|s| s.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get() as i32).unwrap_or(4));

    // ---- Step 4: load ----
    let backend = LlamaBackend::init()?;
    let t0 = Instant::now();
    let model = LlamaModel::load_from_file(&backend, &path, &LlamaModelParams::default())?;
    println!("== step 4: load ==");
    println!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    println!("n_layer = {}, n_embd = {}", model.n_layer(), model.n_embd());

    // ---- Step 5: generate with thinking on ----
    println!("\n== step 5: generate ==");
    let prompt = chat_prompt("What is 17 × 23?");
    println!("prompt string: {prompt:?}");
    let tokens = model.str_to_token_with_special(&prompt, AddBos::Never, Special::Tokenize)?;
    println!("prompt tokens: {}", tokens.len());

    let params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(2048))
        .with_n_threads(threads)
        .with_n_threads_batch(threads);
    let mut ctx = model.new_context(&backend, params)?;
    let mut batch = prompt_batch(&tokens)?;
    let t0 = Instant::now();
    ctx.decode(&mut batch)?;
    let prefill = t0.elapsed().as_secs_f64();

    let sampler = LlamaSampler::greedy();
    let mut pos = tokens.len() as i32;
    let mut out = String::new();
    let mut generated = 0;
    let t0 = Instant::now();
    // S1_MAX_TOKENS overrides the 300-token budget of Plan 1, Task 2, Step 5.
    let max_tokens: usize = std::env::var("S1_MAX_TOKENS").ok().and_then(|s| s.parse().ok()).unwrap_or(300);
    while generated < max_tokens {
        let tok = sampler.sample(&ctx, batch.n_tokens() - 1);
        generated += 1;
        if model.is_eog_token(tok) {
            break;
        }
        out.push_str(&model.token_to_str(tok, Special::Tokenize)?);
        batch.clear();
        batch.add(tok, pos, &[0], true)?;
        pos += 1;
        ctx.decode(&mut batch)?;
    }
    let gen_secs = t0.elapsed().as_secs_f64();
    println!("--- output ---\n{out}\n--- end ---");
    println!("closes thinking with </think>: {}", out.contains("</think>"));
    println!(
        "prefill: {} tokens in {prefill:.2}s ({:.1} tok/s); generate: {generated} tokens in {gen_secs:.2}s ({:.1} tok/s); threads = {threads}",
        tokens.len(),
        tokens.len() as f64 / prefill,
        generated as f64 / gen_secs
    );
    drop(ctx);

    // ---- Step 6a: list the graph nodes of layer 15 ----
    println!("\n== step 6: capture ==");
    let short = model.str_to_token_with_special(&chat_prompt("Hello"), AddBos::Never, Special::Tokenize)?;
    let mut nodes: Vec<NodeInfo> = Vec::new();
    let params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(512))
        .with_n_threads(threads)
        .with_n_threads_batch(threads)
        .with_cb_eval(Some(list_nodes))
        .with_cb_eval_user_data(std::ptr::from_mut(&mut nodes).cast());
    {
        let mut ctx = model.new_context(&backend, params)?;
        nodes.clear(); // context creation may run a warm-up graph
        ctx.decode(&mut prompt_batch(&short)?)?;
    } // the context (and its pointer to `nodes`) is dropped here
    println!("graph nodes in one forward pass: {}", nodes.len());
    println!("nodes ending in -15 (name, type, ne):");
    for n in nodes.iter().filter(|n| n.name.ends_with("-15")) {
        println!("  {:<40} {:<5} {:?}", n.name, n.ty, n.ne);
    }

    // ---- Step 6b: capture layer 15's output with the checked API ----
    let n_embd = model.n_embd() as usize;
    let selector = TensorSelector::layer_output(15, n_embd, 512, TensorAccess::ReadOnly, true)?;
    let params = LlamaContextParams::default()
        .with_n_ctx(NonZeroU32::new(512))
        .with_n_threads(threads)
        .with_n_threads_batch(threads)
        .with_tensor_transactions(TensorTransactions::capture(vec![selector])?);
    let mut ctx = model.new_context(&backend, params)?;
    ctx.decode(&mut prompt_batch(&short)?)?;
    let caps = ctx.tensor_transactions_mut().context("no transactions on context")?.take_captures();
    let Some(cap) = caps.iter().find(|c| c.name == "l_out-15") else {
        bail!("l_out-15 was not captured; captured: {:?}", caps.iter().map(|c| &c.name).collect::<Vec<_>>());
    };
    let CapturedTensorData::F32(data) = &cap.data else { bail!("l_out-15 is not f32") };
    println!(
        "l_out-15: rows = {}, row_elements = {}, prompt tokens = {}",
        cap.shape.rows,
        cap.shape.row_elements,
        short.len()
    );
    // Only the last position may survive in l_out of the final layers; on layer 15
    // every prompt position should be present. Take the last row either way.
    let last = &data[(cap.shape.rows - 1) * cap.shape.row_elements..cap.shape.rows * cap.shape.row_elements];
    let norm = last.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    println!("last token, first 8 values: {:?}", &last[..8]);
    println!("last token, L2 norm: {norm:.4}");
    Ok(())
}
