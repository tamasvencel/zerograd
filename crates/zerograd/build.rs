//! Links llama.cpp's missing libraries when the `engine` feature is on.
//!
//! Works around a Windows-only gap in llama-cpp-sys-4 0.12.0: with static linking
//! it builds `cpp-httplib.lib` (used by llama.cpp's download helper) but never
//! tells the linker about it, so linking fails with unresolved `httplib::` symbols.
//!
//! llama-cpp-sys-4 builds llama.cpp under %LOCALAPPDATA%\llcb\<hash>\. We take the
//! most recently built folder that has the library and link it.

//!
//! With the `cuda` feature on Linux, the crate builds ggml's CUDA code but
//! doesn't link NVIDIA's libraries, so that is done here too.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_ENGINE").is_none() {
        return;
    }
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        // Link arguments go last on the command line, after the code that needs them.
        // libcuda belongs to the GPU driver; stubs/ has a stand-in for build machines.
        let cuda = std::env::var("CUDA_PATH").unwrap_or_else(|_| "/usr/local/cuda".into());
        for arg in [
            format!("-L{cuda}/lib64"),
            format!("-L{cuda}/lib64/stubs"),
            "-Wl,-rpath,/usr/local/cuda/lib64".into(),
            "-lcublas".into(),
            "-lcublasLt".into(),
            "-lcudart".into(),
            "-lcuda".into(),
        ] {
            println!("cargo:rustc-link-arg={arg}");
        }
    }
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let base = std::path::PathBuf::from(std::env::var("LOCALAPPDATA").expect("LOCALAPPDATA")).join("llcb");
    let newest = std::fs::read_dir(&base)
        .expect("llcb folder: build llama-cpp-sys-4 first")
        .filter_map(|e| e.ok())
        .map(|e| e.path().join("build").join("vendor").join("cpp-httplib"))
        .filter(|p| p.join("cpp-httplib.lib").is_file())
        .max_by_key(|p| p.join("cpp-httplib.lib").metadata().and_then(|m| m.modified()).ok());
    let dir = newest.expect("cpp-httplib.lib not found under %LOCALAPPDATA%\\llcb");
    println!("cargo:rustc-link-search=native={}", dir.display());
    println!("cargo:rustc-link-lib=static=cpp-httplib");
    // httplib on Windows also uses the Windows crypto and socket libraries.
    println!("cargo:rustc-link-lib=crypt32");
    println!("cargo:rustc-link-lib=ws2_32");
}
