# zerograd

zerograd is an experiment in changing a language model by editing its weights by hand. An AI (Claude) studies a small model, decides which of its numbers to change, and writes down each change with a reason. There is no training and there are no gradients, hence the name.

## Why

A language model is a long list of numbers, called weights. They are normally set by training, and nobody reads or writes them directly. In November 2026, researchers at MIT reported that an AI could: [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).

One of their examples was [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), a small model that thinks before it answers. It often gets stuck repeating itself until it runs out of space: on one maths test, this happened in 93% of its answers. After an edit to 131,072 weights (0.016% of the model), it was 33%.

1. **First goal:** find out whether this can be repeated independently, without looking at MIT's edited weights.
2. **After that:** go further. The ideas are to compare hand-written edits with ordinary fine-tuning, to add a new skill by hand, and to map the parts of the model that are still poorly understood.

## How it works

1. **Study.** zerograd runs the model on practice texts and records averages of its internal values.
2. **Write.** Claude writes an edit file. Every change needs a reason, or the file is rejected:

   ```
   parent: base
   author: claude-opus-5-6, effort max

   fill layers.15.mlp.down_proj[:, 7] = 0.0
   why: neuron 7 of layer 15 should write nothing
   ```

   This only shows the format; it is not a real finding. An edit can also remove a direction from chosen weights, or add one.
3. **Apply.** zerograd checks the file, changes exactly those weights, and saves the result as a *release*: the original model plus a small patch. It can be rebuilt from the original model at any time, and zerograd checks that every byte matches.
4. **Test.** The original and the edited model answer the same questions.

## Rules that keep it honest

- No training, no gradients and no automated search for edits.
- Before an edit is final, Claude gets at most 50 practice runs. One run is up to 512 answers or 1,024 texts.
- Claude never sees the test questions. While writing weights, it can only use zerograd and the `edits/` folder.
- Everything zerograd shows Claude in those sessions is logged, and later changes to the log can be detected.
- Each edit is labelled `typed` (Claude wrote every number) or `measured` (it uses a direction measured inside the model).

One limit remains: nobody can fully know what Claude already learned in its own training. What it knew about this work is written down in [author/PRIOR.md](author/PRIOR.md).

## What has been checked so far

- zerograd runs the model with [llama.cpp](https://github.com/ggml-org/llama.cpp). On 20 test prompts it picks the same next token as the official Qwen code every time, and the scores behind that choice differ by less than 0.01.
- A test edit of 1,025 weights changed exactly those weights, and gave identical files on a laptop and on Kaggle.
- A full practice round, including attempts to break the rules, went as planned: [docs/results/m2-rehearsal.md](docs/results/m2-rehearsal.md).

## How to run it

You need permission first; see [Licence](#licence).

Checking and applying edits needs [Rust](https://rustup.rs), Python and about 5 GB of disk space. From the project folder:

```
pip install huggingface_hub
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir models/base
cargo build --release

target/release/zerograd base verify
target/release/zerograd inventory --filter layers.15.mlp
target/release/zerograd check edits/s4-roundtrip.zg
target/release/zerograd apply edits/s4-roundtrip.zg
```

These check the download, list some of the weights you can edit, and check and apply the small test edit. `zerograd --help` shows all commands.

Comparing an edit with training has its own commands:

| Command | What it does |
|---|---|
| `compare-edits <a> <b>` | shows how alike two releases' changes are: which weights, how large, which direction |
| `places <release>` | writes the list of weights that the release changed |
| `examples <run>` | turns a scored run's answers into training examples |
| `job make train <list> --examples <run> --not-in <questions>` | prepares a Kaggle job that trains only the listed weights, and refuses questions that are kept back |
| `import <folder> --label trained --source <where from> --only <places>` | saves the trained model as a release, and refuses it if other weights changed |
| `score <run> --retry` | shows what asking the same model several times would bring |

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
| `edits/` | the edit files |
| `data/` | the practice and test questions (only their list is in git) |
| `releases/` | the saved patches and their records |
| `author/` | the locked-down session in which Claude writes weights |
| `kaggle/`, `tools/` | scripts for Kaggle, for the tables and charts of the results, and for comparing with the official Qwen code |
| `docs/` | the design, the plans and the results |
| `spikes/` | early experiments that settled the technical choices |
| `vendor/` | a slightly patched copy of `llama-cpp-4` (MIT or Apache 2.0) |

## Credits

The idea and the first experiment come from the MIT post by Takehi, Teoh, Zhang and Khattab. The model is Qwen3.5-0.8B by the Qwen team (Apache 2.0). It runs on llama.cpp, through the Rust crate `llama-cpp-4`.

## Licence

All rights reserved. You may read this project, but you may not use, run, copy, change or share it without permission. See [LICENSE](LICENSE).
