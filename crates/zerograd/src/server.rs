//! Starts llama.cpp's own server program, and stops it again.

use std::fs::File;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context as _};

/// How long loading the model may take.
const START_TIMEOUT: Duration = Duration::from_secs(300);

/// `$ZEROGRAD_LLAMA_SERVER`, or the program tools/get_llama_server.py unpacks.
pub fn program(root: &Path) -> anyhow::Result<PathBuf> {
    let path = match std::env::var_os("ZEROGRAD_LLAMA_SERVER") {
        Some(p) => PathBuf::from(p),
        None => root.join("third_party/llama-server").join(format!("llama-server{}", std::env::consts::EXE_SUFFIX)),
    };
    ensure!(path.is_file(), "no llama-server at {}; run: python tools/get_llama_server.py", path.display());
    Ok(path)
}

/// A running llama-server. It is stopped when this is dropped.
pub struct Server {
    child: Child,
    #[cfg(windows)]
    _job: Job,
    url: String,
}

impl Server {
    /// Starts the server with room for `parallel` answers of `context_per_answer`
    /// tokens each (question included), and waits until the model is loaded.
    pub fn start(
        program: &Path,
        gguf: &Path,
        parallel: u32,
        context_per_answer: u32,
        gpu: Option<u32>,
    ) -> anyhow::Result<Server> {
        let context = parallel.checked_mul(context_per_answer).context("too many or too long answers")?;
        // Ask the system for a free port.
        let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        let mut log = tempfile::NamedTempFile::new()?;

        let mut cmd = Command::new(program);
        // Settings in the environment would silently change how the model runs.
        for (name, _) in std::env::vars_os() {
            if name.to_string_lossy().starts_with("LLAMA_ARG_") {
                cmd.env_remove(name);
            }
        }
        cmd.arg("-m").arg(gguf);
        cmd.args(["--host", "127.0.0.1", "--port", &port.to_string()]);
        cmd.args(["-np", &parallel.to_string(), "-c", &context.to_string()]);
        // Every answer has its own fixed share of the context, and llama-server
        // must fail rather than quietly shrink something to make it fit.
        cmd.args(["--no-kv-unified", "--no-context-shift", "-fit", "off", "--cache-ram", "0"]);
        cmd.args(["--no-ui", "--offline"]);
        if let Some(gpu) = gpu {
            cmd.args(["-ngl", "99"]).env("CUDA_VISIBLE_DEVICES", gpu.to_string());
        }
        if cfg!(target_os = "linux") {
            // Its .so files sit next to it.
            let mut dirs = program.parent().unwrap_or(Path::new(".")).as_os_str().to_owned();
            if let Some(old) = std::env::var_os("LD_LIBRARY_PATH") {
                dirs.push(":");
                dirs.push(old);
            }
            cmd.env("LD_LIBRARY_PATH", dirs);
        }
        let output: File = log.as_file().try_clone()?;
        cmd.stdin(Stdio::null()).stdout(output.try_clone()?).stderr(output);
        let child = cmd.spawn().with_context(|| format!("starting {}", program.display()))?;
        let mut server = Server {
            #[cfg(windows)]
            _job: Job::holding(&child)?,
            child,
            url: format!("http://127.0.0.1:{port}"),
        };

        let started = Instant::now();
        loop {
            if let Some(status) = server.child.try_wait()? {
                bail!("llama-server stopped while starting ({status}):\n{}", tail(&mut log));
            }
            let health = ureq::get(&format!("{}/health", server.url)).timeout(Duration::from_secs(5)).call();
            if health.is_ok() {
                return Ok(server);
            }
            if started.elapsed() > START_TIMEOUT {
                bail!("llama-server didn't start within {START_TIMEOUT:?}:\n{}", tail(&mut log));
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    }

    pub fn url(&self) -> &str {
        &self.url
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A Windows "job": when zerograd ends, however it ends, Windows closes the job
/// and stops the server in it. Without this, a killed zerograd would leave a
/// server behind that keeps gigabytes of memory.
#[cfg(windows)]
pub struct Job(windows_sys::Win32::Foundation::HANDLE);

#[cfg(windows)]
impl Job {
    pub fn holding(child: &Child) -> anyhow::Result<Job> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::System::JobObjects::*;
        // SAFETY: plain calls with valid handles; `limits` lives through the call.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            ensure!(!job.is_null(), "creating a job: {}", std::io::Error::last_os_error());
            let job = Job(job);
            let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let size = std::mem::size_of_val(&limits) as u32;
            let set = SetInformationJobObject(job.0, JobObjectExtendedLimitInformation, (&raw const limits).cast(), size);
            ensure!(set != 0, "setting up a job: {}", std::io::Error::last_os_error());
            let put = AssignProcessToJobObject(job.0, child.as_raw_handle());
            ensure!(put != 0, "putting llama-server into a job: {}", std::io::Error::last_os_error());
            Ok(job)
        }
    }
}

#[cfg(windows)]
impl Drop for Job {
    fn drop(&mut self) {
        // SAFETY: the handle is ours and is closed once.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(self.0) };
    }
}

/// The last lines of the server's log.
fn tail(log: &mut tempfile::NamedTempFile) -> String {
    let bytes = std::fs::read(log.path()).unwrap_or_default();
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(15)..].join("\n")
}
