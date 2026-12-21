//! Author mode, the exposure log and the practice limit.

mod common;

use std::path::Path;

use common::{tiny, write_edit, Tiny};
use zerograd::author::{self, check_path, reserve};
use zerograd::fingerprint::Fingerprint;
use zerograd::log::{Kind, Log};

const GOOD: &str = "parent: base\nauthor: test, effort none\n\nset layers.0.mlp.down_proj[0, 0] = 0.5\nwhy: test\n";

fn cli(t: &Tiny, args: &[&str]) -> (i32, String) {
    let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
    let mut out = Vec::new();
    let code = zerograd::cli::run(&t.ctx.root, &args, &mut out);
    (code, String::from_utf8(out).unwrap())
}

/// A project in author mode, with a good and a bad edit file.
fn author_project() -> Tiny {
    let t = tiny();
    write_edit(&t, "a", GOOD);
    write_edit(&t, "bad", &GOOD.replace("0.5", "banana"));
    std::fs::write(t.ctx.root.join("prior.md"), "knows nothing").unwrap();
    assert_eq!(cli(&t, &["author", "start", "--knows", "prior.md"]).0, 0);
    t
}

fn log(t: &Tiny) -> Log {
    Log::open(&t.ctx.root).unwrap()
}

#[test]
fn author_mode_logs_command_inputs_and_output() {
    let t = author_project();
    let (code, shown) = cli(&t, &["check", "edits/a.zg"]);
    assert_eq!(code, 0, "{shown}");
    let log = log(&t);
    let [prior, command] = log.entries() else { panic!("{} entries", log.entries().len()) };
    assert_eq!((prior.kind, prior.seq, prior.output.as_str()), (Kind::Prior, 1, "knows nothing"));
    assert_eq!((command.kind, command.exit), (Kind::Command, 0));
    assert_eq!(command.args, ["check", "edits/a.zg"]);
    assert_eq!(command.inputs["edits/a.zg"], Fingerprint::of_file(&t.ctx.root.join("edits/a.zg")).unwrap());
    assert_eq!(command.output, shown);
    assert!(shown.contains("changed weights:  1"));
}

#[test]
fn failed_command_is_logged_with_its_error() {
    let t = author_project();
    let (code, shown) = cli(&t, &["check", "edits/bad.zg"]);
    assert_eq!(code, 1);
    assert!(shown.contains("edits/bad.zg:4:") && shown.contains("nothing applied"), "{shown}");
    let log = log(&t);
    assert_eq!((log.entries()[1].exit, &log.entries()[1].output), (1, &shown));
}

#[test]
fn mistyped_command_is_logged_too() {
    let t = author_project();
    assert_eq!(cli(&t, &["chekc"]).0, 2);
    assert_eq!(log(&t).entries()[1].args, ["chekc"]);
}

#[test]
fn outside_author_mode_nothing_is_logged() {
    let t = tiny();
    write_edit(&t, "a", GOOD);
    assert_eq!(cli(&t, &["check", "edits/a.zg"]).0, 0);
    assert!(log(&t).entries().is_empty());
    assert!(!t.ctx.root.join("logs").exists());
}

#[test]
fn changed_log_line_is_detected() {
    let t = author_project();
    cli(&t, &["check", "edits/a.zg"]);
    let path = t.ctx.root.join("logs/exposure.jsonl");
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, text.replacen("knows nothing", "knows nothinG", 1)).unwrap();
    let e = format!("{:#}", Log::open(&t.ctx.root).err().unwrap());
    assert!(e.contains("line 2"), "{e}");
    // With a broken log nothing can be recorded, so the output must not be shown.
    let (code, shown) = cli(&t, &["check", "edits/a.zg"]);
    assert_eq!(code, 1);
    assert!(!shown.contains("changed weights"), "{shown}");
}

#[test]
fn fifty_first_practice_run_is_refused() {
    let t = author_project();
    let root = &t.ctx.root;
    for _ in 0..49 {
        reserve(root, 512, 0, &[]).unwrap();
    }
    assert_eq!(log(&t).practice_used(), 49);
    let e = reserve(root, 513, 0, &[]).unwrap_err().to_string(); // needs 2
    assert!(e.contains("practice limit"), "{e}");
    assert_eq!(log(&t).practice_used(), 49);
    reserve(root, 0, 1024, &[]).unwrap();
    assert_eq!(log(&t).practice_used(), 50);
    assert!(reserve(root, 1, 0, &[]).is_err());
}

#[test]
fn reserving_at_the_same_time_never_passes_the_limit() {
    let t = author_project();
    let root = &t.ctx.root;
    let ok = std::thread::scope(|s| {
        let threads: Vec<_> = (0..6)
            .map(|_| s.spawn(|| (0..10).filter(|_| reserve(root, 1, 0, &[]).is_ok()).count()))
            .collect();
        threads.into_iter().map(|h| h.join().unwrap()).sum::<usize>()
    });
    assert_eq!(ok, 50);
    assert_eq!(log(&t).practice_used(), 50);
}

#[test]
fn refund_gives_a_run_back() {
    let t = author_project();
    reserve(&t.ctx.root, 1, 0, &[]).unwrap(); // entry 2
    author::turn_off(&t.ctx.root).unwrap();
    assert_eq!(cli(&t, &["author", "refund", "2", "--why", "job crashed"]).0, 0);
    assert_eq!(log(&t).practice_used(), 0);
    assert_eq!(cli(&t, &["author", "refund", "2", "--why", "again"]).0, 1);
    assert_eq!(cli(&t, &["author", "refund", "1", "--why", "not a run"]).0, 1);
    assert_eq!(log(&t).practice_used(), 0);
}

#[test]
fn author_cannot_leave_author_mode_or_import() {
    let t = author_project();
    for args in [
        &["author", "stop"][..],
        &["author", "start"],
        &["author", "refund", "1", "--why", "x"],
        &["base", "init", "models/base"],
        &["import", "models/base", "--label", "external", "--source", "x"],
    ] {
        let (code, shown) = cli(&t, args);
        assert_eq!(code, 1, "{args:?}");
        assert!(shown.contains("owner"), "{args:?}: {shown}");
    }
    assert!(author::is_on(&t.ctx.root));
}

#[test]
fn sealed_path_is_refused_in_author_mode() {
    let t = author_project();
    let root = &t.ctx.root;
    let paths = ["data/sealed/x", "edits/../data/sealed/x", "./data/./sealed"];
    for p in paths {
        assert!(check_path(root, Path::new(p)).is_err(), "{p}");
    }
    assert!(check_path(root, &root.join("data/sealed/x")).is_err());
    check_path(root, Path::new("data/sealed-not/x")).unwrap();
    check_path(root, Path::new("edits/a.zg")).unwrap();
    let (code, shown) = cli(&t, &["check", "data/sealed/x.zg"]);
    assert!(code == 1 && shown.contains("sealed"), "{shown}");
    author::turn_off(root).unwrap();
    for p in paths {
        check_path(root, Path::new(p)).unwrap();
    }
}

#[test]
fn release_lists_the_log_before_it() {
    let t = author_project();
    cli(&t, &["check", "edits/a.zg"]);
    let (code, shown) = cli(&t, &["apply", "edits/a.zg"]);
    assert_eq!(code, 0, "{shown}");
    let id = shown.lines().next().unwrap().strip_prefix("release: ").unwrap();
    assert_eq!(zerograd::release::load_release(&t.ctx, id).unwrap().0.exposure, [1, 2]);
}

#[test]
fn start_needs_the_prior_text_once() {
    let t = tiny();
    assert_eq!(cli(&t, &["author", "start"]).0, 1);
    assert!(!author::is_on(&t.ctx.root));
    std::fs::write(t.ctx.root.join("p.md"), "x").unwrap();
    assert_eq!(cli(&t, &["author", "start", "--knows", "p.md"]).0, 0);
    author::turn_off(&t.ctx.root).unwrap();
    assert_eq!(cli(&t, &["author", "start"]).0, 0);
    assert_eq!(log(&t).entries().len(), 1);
}
