@echo off
rem Builds zerograd with the engine (llama.cpp) on Windows:
rem   build-engine.cmd         the program, as target\engine\release\zerograd.exe
rem   build-engine.cmd test    runs the tests that need the real model
rem It has its own target folder, so an ordinary cargo build doesn't replace it.
rem
rem Why the settings are needed:
rem   vcvars64.bat puts Microsoft's compiler on PATH, which Ninja needs.
rem   tools\.venv holds cmake, ninja and libclang. llama-cpp-sys-4 needs Ninja,
rem   because it passes an option that MSBuild rejects.
rem   libclang from pip is version 18, and Microsoft's headers ask for 19. Only the
rem   headers are read, so skipping that version check is safe.

cd /d "%~dp0"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "VENV=%~dp0tools\.venv"
set "PATH=%VENV%\Scripts;%PATH%"
set "LIBCLANG_PATH=%VENV%\Lib\site-packages\clang\native"
set "BINDGEN_EXTRA_CLANG_ARGS=-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
set "FLAGS=--release -j 4 -p zerograd --features engine,native --target-dir target\engine"
if "%1"=="test" (
  rem One test at a time: each loads a 3 GB model.
  cargo test %FLAGS% --test engine_real -- --ignored --nocapture --test-threads 1
) else (
  cargo build %FLAGS%
)
