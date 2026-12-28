# Does our program run the model correctly?

An edit can only be judged if the model behaves as its makers intended, and if the edit really arrives in the model that answers the questions. We checked both before any edit was written (19 to 21 December 2026).

## Same answers as the official code

The official Qwen code (transformers, 32-bit) and llama.cpp read the same 20 prompts. "Edited" is a test edit of 1,025 weights in layer 15.

| Model | Machine | Weight format | Same next token | Largest difference in a score | Largest error in the internal values |
|---|---|---|---|---|---|
| Original | laptop, processor | 32-bit | 20 of 20 | 0.0044 | 0.05 % |
| Original | laptop, processor | 16-bit | 20 of 20 | 0.138 | 0.8 % |
| Edited | laptop, processor | 32-bit | 20 of 20 | 0.0040 | 0.05 % |
| Edited | Kaggle, T4 GPU | 32-bit | 20 of 20 | 0.0072 | 0.06 % |
| Edited | Kaggle, T4 GPU | 16-bit | 20 of 20 | 0.220 | 0.8 % |

The internal values were compared after layers 3, 15 and 19.

**The check notices a wrong model.** We also compared the edited model with the official results of the original one. Before the edited layer nothing differs; after it the error is 2.3 %, about 50 times more than normal in 32-bit, but only 3 times in 16-bit. That is why everything here runs in 32-bit.

## The edit arrives unchanged

- In the converted file, exactly the 1,025 edited weights differ from the original, and no others.
- The same edit applied on Windows and on Linux gives the same release id, the same patch and the same model file, byte for byte.

## Versions

llama.cpp at commit `1c2adc75f619d05efc5d49ce08eaaa96272ebfa2` (build b12388), through the Rust crate `llama-cpp-4` 0.12.0. The model is Qwen3.5-0.8B at revision `2fc06364715b967f1860aea9cf38778875588b17`.
