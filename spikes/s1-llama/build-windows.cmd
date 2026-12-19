@echo off
rem Builds the S1 spike on Windows. Run from this folder: build-windows.cmd
rem
rem Why each line is needed:
rem  - vcvars64.bat puts the MSVC compiler (cl.exe) on PATH, which Ninja needs.
rem  - tools\.venv holds cmake, ninja and libclang, installed with pip (no admin rights).
rem  - llama-cpp-sys-4 0.12.0 always passes "-jN" to the build tool; MSBuild rejects
rem    that, so Ninja must be on PATH (the build script then uses it).
rem  - libclang from pip is version 18; MSVC's headers want 19+. bindgen only reads
rem    the headers, so we tell them to skip that version check.

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "VENV=%~dp0..\..\tools\.venv"
set "PATH=%VENV%\Scripts;%PATH%"
set "LIBCLANG_PATH=%VENV%\Lib\site-packages\clang\native"
set "BINDGEN_EXTRA_CLANG_ARGS=-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
cargo build --release -j 4
