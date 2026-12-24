//! The `zerograd` command-line program. The commands live in `cli.rs`.

use std::io::{IsTerminal, Write};
use std::path::Path;

/// Leaving author mode needs a person at a real terminal. Claude's shell isn't one.
fn stop_author_mode(root: &Path) -> anyhow::Result<()> {
    anyhow::ensure!(std::io::stdin().is_terminal(), "only the owner can do this, by typing it in a terminal");
    print!("Type stop to end author mode: ");
    std::io::stdout().flush()?;
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer)?;
    anyhow::ensure!(answer.trim() == "stop", "author mode is still on");
    zerograd::author::turn_off(root)?;
    println!("author mode is off");
    Ok(())
}

fn main() -> std::process::ExitCode {
    // The project root is the folder you run the command from.
    let root = Path::new(".");
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args == ["author", "stop"] && zerograd::author::is_on(root) && std::io::stdin().is_terminal() {
        return match stop_author_mode(root) {
            Ok(()) => 0.into(),
            Err(e) => {
                eprintln!("{e:#}");
                1.into()
            }
        };
    }
    if zerograd::author::is_on(root) {
        // Whatever goes past `out` isn't logged.
        zerograd::log::no_progress();
        std::panic::set_hook(Box::new(|_| {}));
    }
    let mut out = Vec::new();
    let code = zerograd::cli::run(root, &args, &mut out);
    // Results go to stdout, failures to stderr. A closed pipe is not our problem.
    let _ = if code == 0 { std::io::stdout().write_all(&out) } else { std::io::stderr().write_all(&out) };
    (code as u8).into()
}
