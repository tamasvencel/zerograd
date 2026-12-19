//! Works around a Windows-only gap in llama-cpp-sys-4 0.12.0: with static linking
//! it builds `cpp-httplib.lib` (used by llama.cpp's download helper) but never
//! tells the linker about it, so linking fails with unresolved `httplib::` symbols.
//!
//! llama-cpp-sys-4 builds llama.cpp under %LOCALAPPDATA%\llcb\<hash>\. We take the
//! most recently built folder that has the library and link it.

fn main() {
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
    println!("cargo:rerun-if-changed=build.rs");
}
