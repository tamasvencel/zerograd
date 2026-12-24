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
    for i in 0..49 {
        reserve(root, &format!("r{i}"), 512, 0, &[]).unwrap();
    }
    assert_eq!(log(&t).practice_used(), 49);
    let e = reserve(root, "big", 513, 0, &[]).unwrap_err().to_string(); // needs 2
    assert!(e.contains("practice limit"), "{e}");
    assert_eq!(log(&t).practice_used(), 49);
    reserve(root, "texts", 0, 1024, &[]).unwrap();
    assert_eq!(log(&t).practice_used(), 50);
    assert!(reserve(root, "one more", 1, 0, &[]).is_err());
    // Continuing a run that is paid for costs nothing, so it still works.
    reserve(root, "r7", 512, 0, &["--resume=r7".into()]).unwrap();
    assert_eq!(log(&t).practice_used(), 50);
}

#[test]
fn reserving_at_the_same_time_never_passes_the_limit() {
    let t = author_project();
    let root = &t.ctx.root;
    let ok = std::thread::scope(|s| {
        let threads: Vec<_> = (0..6)
            .map(|n| s.spawn(move || (0..10).filter(|i| reserve(root, &format!("{n}-{i}"), 1, 0, &[]).is_ok()).count()))
            .collect();
        threads.into_iter().map(|h| h.join().unwrap()).sum::<usize>()
    });
    assert_eq!(ok, 50);
    assert_eq!(log(&t).practice_used(), 50);
}

#[test]
fn refund_gives_a_run_back() {
    let t = author_project();
    reserve(&t.ctx.root, "r", 1, 0, &[]).unwrap(); // entry 2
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
        &["places", "base"],
        &["compare-edits", "x", "y"],
        &["score", "x", "--retry"],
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

#[test]
fn only_the_authors_own_files_are_read() {
    let t = author_project();
    let root = &t.ctx.root;
    std::fs::write(root.join(".env"), "KEY=canary\n").unwrap();
    std::fs::create_dir_all(root.join("runs/r")).unwrap();
    std::fs::write(root.join("runs/r/scores.jsonl"), "{\"canary\":1}\n").unwrap();
    std::fs::write(root.join("runs/r/texts.jsonl"), "canary\n").unwrap();
    let outside = root.join(".env").display().to_string();
    for file in [".env", "runs/r/scores.jsonl", "edits/../.env", "./edits/../.env", &outside, "edits/sub/a.zg"] {
        for command in ["check", "apply"] {
            let (code, out) = cli(&t, &[command, file]);
            assert!(code == 1 && out.contains("author mode") && !out.contains("canary"), "{command} {file}: {out}");
        }
    }
    // Questions and texts are quoted in error messages too.
    for args in [
        ["generate", "base", "--problems", ".env"].as_slice(),
        &["generate", "base", "--problems", "runs/r/scores.jsonl"],
        &["record", "base", "--layers", "0", "--texts", ".env"],
        &["record", "base", "--layers", "0", "--texts", "runs/r/texts.jsonl"], // the owner's run
        &["pick", "--count", "1", "--seed", "1", "--without", ".env", "--out", "edits/q.jsonl"],
    ] {
        let (code, out) = cli(&t, args);
        assert!(code != 0 && !out.contains("canary"), "{args:?}: {out}");
    }
    assert_eq!(cli(&t, &["check", "edits/a.zg"]).0, 0);
    assert_eq!(cli(&t, &["refcheck", "base", "--reference", "x"]).0, 1);
}

#[test]
fn a_hard_link_is_not_an_own_file() {
    let t = author_project();
    let root = &t.ctx.root;
    std::fs::write(root.join(".env"), "KEY=canary\n").unwrap();
    std::fs::hard_link(root.join(".env"), root.join("edits/linked.zg")).unwrap();
    let (code, out) = cli(&t, &["check", "edits/linked.zg"]);
    assert!(code == 1 && out.contains("link") && !out.contains("canary"), "{out}");
}

#[test]
fn only_own_runs_can_be_looked_into() {
    let t = author_project();
    let root = &t.ctx.root;
    let own = |run: &str| author::check_own(root, run);
    assert!(own("r").unwrap_err().to_string().contains("owner"));
    // The owner's run can't be continued, and trying costs nothing.
    let e = reserve(root, "r", 1, 0, &["generate".into(), "--resume=r".into()]).unwrap_err().to_string();
    assert!(e.contains("owner") && own("r").is_err() && log(&t).practice_used() == 0, "{e}");
    reserve(root, "mine", 1, 0, &["generate".into()]).unwrap();
    own("mine").unwrap();
    // A refunded run is no longer readable: nobody was to see its results.
    let entry = log(&t).entries().last().unwrap().seq.to_string();
    author::turn_off(root).unwrap();
    assert_eq!(cli(&t, &["author", "refund", &entry, "--why", "crashed"]).0, 0);
    author::turn_on(root, None).unwrap();
    assert!(own("mine").is_err());
    // Going on with it costs the whole run again, once, and then it is readable.
    let resume = ["generate".into(), "--resume=mine".into()];
    for _ in 0..2 {
        reserve(root, "mine", 600, 0, &resume).unwrap();
        own("mine").unwrap();
        assert_eq!(log(&t).practice_used(), 2);
    }
}

#[test]
fn author_cannot_look_into_outside_models() {
    let t = author_project();
    let root = &t.ctx.root;
    author::turn_off(root).unwrap();
    let ext = tempfile::tempdir().unwrap();
    common::copy_base(&t, ext.path());
    let e = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap();
    common::poke_bf16(&ext.path().join("model.safetensors"), e, 0, 0.5);
    let outside = zerograd::import::import_checkpoint(&t.ctx, ext.path(), zerograd::edit::Label::External, "x").unwrap().id;
    let child = format!("parent: {outside}\nauthor: test, effort none\n\nset layers.0.mlp.down_proj[0, 1] = 0.5\nwhy: a\n");
    let child = zerograd::release::apply_edit(&t.ctx, &common::write_edit(&t, "child", &child)).unwrap().id;
    author::turn_on(root, None).unwrap();
    for id in [outside.short(), child.short()] {
        for args in [["inspect", "layers.0.mlp.down_proj", "--model", id].as_slice(), &["release", "show", id], &["verify", id]] {
            let (code, out) = cli(&t, args);
            assert!(code == 1 && out.contains("outside"), "{args:?}: {out}");
        }
    }
    assert_eq!(cli(&t, &["check", "edits/child.zg"]).0, 1);
}
