# Builds llama-server and llama-batched-bench with CUDA, for the T4 (architecture 75).
# Output: bin/ (programs and llama.cpp's own libraries), results.json.
together(llama_source, install_cuda)
RESULTS["llama"] = LLAMA_COMMIT

# GGML_NATIVE=OFF: the GPU machines may have a different CPU from this one.
# Without it ggml uses AVX2, which all of Kaggle's machines have.
sh(
    f"cmake -S {TMP}/llama.cpp -B {TMP}/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON"
    " -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75"
    " -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF"
    f" && cmake --build {TMP}/build --target llama-server llama-batched-bench",
    "build llama.cpp",
)
(WORK / "bin").mkdir()
sh(f"cd {TMP}/build/bin && cp -L llama-server llama-batched-bench *.so* {WORK}/bin/ && ls -la {WORK}/bin")
