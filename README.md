# zerograd

**Changing how a language model behaves by editing its weights by hand.** An AI (Claude) studies a small model, decides which of its numbers to change, and gives a reason for every change. There is no training and there are no gradients, hence the name.

[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) is a small model that thinks before it answers. On maths questions it usually gets stuck: it repeats itself until it runs out of space. We edited 531,481 of its weights (about 0.065 %) to stop that. On MATH-500, a public benchmark of 500 competition maths questions, with four answers per question:

| | Original | Edited | Difference |
|---|---|---|---|
| Right answers | 7.3 % | **54.5 %** | +47.2 points (43.9 to 50.6) |
| Answers that loop or reach the length limit | 92.7 % | **24.2 %** | -68.5 points (-71.3 to -65.5) |

![Right answers on MATH-500](docs/results/final/right.png)

The numbers in brackets are 95 % intervals. Claude never saw these questions, and the [test plan](docs/analysis-plan.md) was fixed before the test began. Part of the gain is that the model now finishes: in some answers the original reaches the right result while thinking, but never gets to a final answer. The [report](docs/report.md) has the details.

## The idea

A language model is a long list of numbers, called weights. They are normally set by training, and nobody reads or writes them directly. In November 2026, researchers at MIT reported that an AI could: [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/). One of their examples was this model and this problem.

zerograd is an independent attempt to repeat that, with a different AI, its own tools and its own edit, and without looking at MIT's edited weights.

## What the edit does

It consists of three small text files, applied one after the other:

1. **[A stronger way out](edits/end-channel.zg).** The model ends its thinking with a marker, `</think>`. It already has an internal channel that pushes towards this marker, and the edit makes that push about five times stronger. It also makes the word "Wait", which starts many repeated lines, a little less likely.
2. **[Less certainty inside a loop](edits/less-sure.zg).** One neuron is active while the model repeats itself. Changing a single weight lets it lower the model's certainty at exactly those moments.
3. **[A clock](edits/clock-2500.zg).** One of the model's small memory units is erased and rebuilt by hand as a timer. It starts when the thinking starts, and after roughly 2,500 to 3,000 tokens it pushes the model to finish at the next line end.

**A simpler way exists.** The model has a built-in switch that turns its thinking off. With it, the original loops in 20.1 % of its answers on MATH-500, slightly less than with our edit. Which of the two answers more questions correctly isn't known yet. So the edit shows what can be done by changing weights by hand, not that this is the best way to stop loops.

**Known flaws.** On MATH-500, about one answer in four still loops or reaches the length limit. The edited model often starts its answer over: in 7 of 40 everyday requests it gave the answer twice, which the original never did. And a question that needs very long thinking gets cut off.

## How an edit is made

1. **Study.** zerograd runs the model on practice texts and records averages of its internal values.
2. **Write.** Claude writes an edit file. Without a reason for every change, the file is rejected. This is all of step 2 above:

   ```
   parent: sha256:30218f498402
   author: claude-opus-5-6, effort max

   set layers.23.mlp.down_proj[0, 19] = -6.0
   why: neuron 19 is on in loops (+1.85) and near 0 elsewhere (+0.2); minus in position 0 makes the model less sure while it repeats itself
   ```

3. **Apply.** zerograd checks the file, changes exactly those weights, and saves the result as a *release*: a small patch on the original model. It can be rebuilt at any time, and zerograd checks that every byte matches.
4. **Test.** The original and the edited model answer the same questions.

The format is explained in [edits/README.md](edits/README.md). All edits are in [`edits/`](edits), including the ones that failed, and so are [Claude's notes](edits/notes.md).

## Rules that keep it honest

- No training, no gradients and no automated search for edits.
- At most 50 practice runs, each up to 512 answers or 1,024 texts. The final edit took 40.
- Claude never sees the test questions. While writing weights, it can only use zerograd and the `edits/` folder.
- Every command Claude ran is in a [log](logs/commands.jsonl) in which later changes can be detected.
- How the final edit is chosen was fixed before the first one was written, and how it is tested before the tests began.

One limit remains: nobody can fully know what Claude already learned in its own training. What it knew about this work is written down in [author/PRIOR.md](author/PRIOR.md).

## How to run it

You need permission first; see [Licence](#licence).

Checking and rebuilding edits needs [Rust](https://rustup.rs), Python and about 5 GB of disk space. From the project folder:

```
pip install huggingface_hub
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir models/base
cargo build --release

target/release/zerograd base verify
target/release/zerograd release show 7477163ba2c2
target/release/zerograd check edits/clock-2500.zg
target/release/zerograd verify 7477163ba2c2
```

These check the download, describe the final edit, check its last file, and rebuild the edited model from the original. `zerograd --help` shows all commands.

<details>
<summary>Comparing an edit with training</summary>

| Command | What it does |
|---|---|
| `compare-edits <a> <b>` | shows how alike two releases' changes are: which weights, how large, which direction |
| `places <release>` | writes the list of weights that the release changed |
| `examples <run>` | turns a scored run's answers into training examples |
| `job make train <list> --examples <run> --not-in <questions>` | prepares a Kaggle job that trains only the listed weights, and refuses questions that are kept back |
| `import <folder> --label trained --source <where from> --only <places>` | saves the trained model as a release, and refuses it if other weights changed |
| `score <run> --retry` | shows what asking the same model several times would bring |

</details>

<details>
<summary>Running the model (Windows)</summary>

This also needs the Visual Studio 2022 Build Tools with C++, and about 3.3 GB of free memory.

```
git clone --depth 1 --branch b12388 https://github.com/ggml-org/llama.cpp third_party/llama.cpp
python -m venv tools/.venv
tools\.venv\Scripts\activate
pip install -r third_party/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
pip install third_party/llama.cpp/gguf-py
pip install --upgrade cmake==4.5.1 ninja==1.13.2 libclang==18.1.1 kaggle==2.2.5 protobuf six
python tools/get_llama_server.py
python -m venv tools/.venv-score
tools\.venv-score\Scripts\pip install -r tools/score/requirements.txt
python tools/score/get_ifeval.py
build-engine.cmd
```

The full program is then `target\engine\release\zerograd.exe`. For example, this lets the original model answer the questions in a file with one `{"id": "1", "question": "What is 2 + 2?"}` per line:

```
target\engine\release\zerograd.exe gguf base --format f32
target\engine\release\zerograd.exe generate base --problems questions.jsonl --max-tokens 500
```

A laptop's processor writes about 10 to 30 tokens per second. With an NVIDIA GPU of 8 GB it is about 390: `python tools/get_llama_server.py --gpu`, then `generate` with `--gpus 0 --parallel 8`. Large runs go to Kaggle's free GPUs with `zerograd job`. That needs a Kaggle token in a file named `.env`: `KAGGLE_API_TOKEN=<your token>`.

</details>

## Folders

| Folder | What is in it |
|---|---|
| `crates/zerograd/` | the program, in Rust |
| `edits/` | the edit files, Claude's notes, and the ids of the practice questions |
| `releases/` | the saved patches and their records |
| `runs/` | the settings and fingerprints of every run, and the directions measured in them |
| `logs/` | every command Claude ran while writing weights |
| `docs/` | the report, the test plan and the results |
| `author/` | the locked-down session in which Claude writes weights |
| `kaggle/`, `tools/` | scripts for Kaggle's GPUs, for data, scoring and charts, and for comparing with the official Qwen code |
| `data/` | the list of the question files; `tools/data/prepare.py` downloads the questions |
| `vendor/` | a slightly patched copy of `llama-cpp-4` |

## Credits

- **Idea and first experiment:** [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) by Takehi, Teoh, Zhang and Khattab.
- **Model:** [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) by the Qwen team (Apache 2.0). The files in `releases/` are changes to it.
- **Software:** [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), through the Rust crate `llama-cpp-4` (MIT or Apache 2.0).
- **Practice questions:** the training sets of [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (Cobbe et al., 2021) and [MATH](https://github.com/hendrycks/math) (Hendrycks et al., 2021).
- **Test questions:** the test set of GSM8K, [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) (Lightman et al., 2023) and [IFEval](https://huggingface.co/datasets/google/IFEval) (Zhou et al., 2023).

The questions themselves are not in this repository.

## Licence

All rights reserved. You may read this project, but you may not use, run, copy, change or share it without permission. Work by others keeps its own licence. See [LICENSE](LICENSE).
