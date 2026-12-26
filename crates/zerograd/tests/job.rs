//! Kaggle jobs, without Kaggle.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{tiny, write_edit, Tiny};
use zerograd::fingerprint::Fingerprint;
use zerograd::generate::{Options, Settings};
use zerograd::gguf::Format;
use zerograd::job::{accept, make, source_fingerprint, JobSpec, Work};
use zerograd::{author, cli, log::Log, release, run};

fn project() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn python(args: &[&str]) -> std::process::Output {
    Command::new(zerograd::gguf::python(&project())).arg("-B").args(args).current_dir(project()).output().unwrap()
}

/// The tiny project, with stand-ins for its source code and a problems file.
fn with_source() -> Tiny {
    let t = tiny();
    let root = &t.ctx.root;
    for (name, text) in [
        ("Cargo.toml", "a"),
        ("Cargo.lock", "b"),
        ("crates/x/y.rs", "one\ntwo\n"),
        ("vendor/z", "c"),
        ("problems.jsonl", "{\"id\":\"a\",\"question\":\"Why?\"}\n{\"id\":\"b\",\"question\":\"How?\"}\n"),
    ] {
        std::fs::create_dir_all(root.join(name).parent().unwrap()).unwrap();
        std::fs::write(root.join(name), text).unwrap();
    }
    t
}

fn work(t: &Tiny, resume: Option<&str>) -> Work {
    Work::Generate(Options {
        problems_file: t.ctx.root.join("problems.jsonl"),
        settings: Settings { max_tokens: 100, ..Settings::default() },
        parallel: 8,
        format: Format::F16,
        gpus: vec![],
        max_time: None,
        resume: resume.map(String::from),
    })
}

#[test]
fn stopping_loops_reaches_kaggle() {
    let t = with_source();
    let Work::Generate(mut o) = work(&t, None) else { unreachable!() };
    o.settings.stop_loops = Some(zerograd::loops::RULES[zerograd::loops::CHOSEN]);
    let spec = make(&t.ctx, "base", Work::Generate(o), 30, &mut |_, _, _| Ok(())).unwrap();
    assert_eq!(spec.command[spec.command.len() - 3..], ["--stop-loops", "--resume", &spec.run_id]);
}

#[test]
fn turning_thinking_off_reaches_kaggle() {
    let t = with_source();
    let (code, out) = common::cli(&t, &["job", "make", "generate", "base", "--problems", "problems.jsonl", "--no-thinking"]);
    assert_eq!(code, 0, "{out}");
    let run = std::fs::read_dir(t.ctx.runs_dir()).unwrap().next().unwrap().unwrap().path();
    let read = |name: &str| serde_json::from_slice::<serde_json::Value>(&std::fs::read(run.join(name)).unwrap()).unwrap();
    assert_eq!(read("run.json")["settings"]["thinking"], false);
    assert!(read("job/spec.json")["command"].as_array().unwrap().contains(&"--no-thinking".into()));
    // The author of the edits doesn't learn of it here.
    assert!(!common::cli(&t, &["generate", "--help"]).1.contains("no-thinking"));
}

#[test]
fn penalty_sees_the_whole_answer_and_no_more() {
    let t = with_source();
    let spec = make_job(&t, "base", None).unwrap();
    let run = std::fs::read_to_string(t.ctx.runs_dir().join(&spec.run_id).join("run.json")).unwrap();
    let run: serde_json::Value = serde_json::from_str(&run).unwrap();
    // The question takes at most 66 tokens and the answer 100, rounded up.
    assert_eq!(run["settings"]["repeat_last_n"], 256);
}

fn make_job(t: &Tiny, id: &str, resume: Option<&str>) -> anyhow::Result<JobSpec> {
    make(&t.ctx, id, work(t, resume), 30, &mut |_, _, _| Ok(()))
}

/// What Kaggle sends back: the run folder from the job, with answers, finished.
fn pretend_kaggle(t: &Tiny, spec: &JobSpec, answers: &str) -> tempfile::TempDir {
    let back = tempfile::tempdir().unwrap();
    let job = t.ctx.runs_dir().join(&spec.run_id).join("job");
    let record = serde_json::from_str(&std::fs::read_to_string(job.join("run.json")).unwrap()).unwrap();
    std::fs::write(back.path().join("answers.jsonl"), answers).unwrap();
    run::finish(back.path(), record).unwrap();
    back
}

#[test]
fn job_folder_holds_the_whole_release_chain() {
    let t = with_source();
    let edit = |parent: &str, col: u32| {
        format!("parent: {parent}\nauthor: test, effort none\n\nset layers.0.mlp.down_proj[0, {col}] = 0.5\nwhy: test\n")
    };
    let a = release::apply_edit(&t.ctx, &write_edit(&t, "a", &edit("base", 0))).unwrap();
    let b = release::apply_edit(&t.ctx, &write_edit(&t, "b", &edit(a.id.as_str(), 1))).unwrap();
    let spec = make_job(&t, b.id.short(), None).unwrap();
    assert_eq!(spec.releases, [a.id.short(), b.id.short()]);
    assert_eq!(spec.release, b.id);
    let job = t.ctx.runs_dir().join(&spec.run_id).join("job");
    for r in [&a, &b] {
        for file in ["release.json", "patch.safetensors", "edit.zg"] {
            let name = format!("{}/{file}", r.id.short());
            let (ours, copy) = (t.ctx.releases_dir().join(&name), job.join("releases").join(&name));
            assert_eq!(std::fs::read(ours).unwrap(), std::fs::read(copy).unwrap(), "{name}");
        }
    }
    assert_eq!(serde_json::from_str::<JobSpec>(&std::fs::read_to_string(job.join("spec.json")).unwrap()).unwrap(), spec);
    // The command is what Kaggle runs: this model, these files, this run.
    assert_eq!(spec.command[..4], ["generate", b.id.as_str(), "--problems", "job/problems.jsonl"]);
    assert_eq!(spec.command[spec.command.len() - 6..], ["--gpus", "0,1", "--max-minutes", "30", "--resume", &spec.run_id]);
    assert!(make_job(&t, "base", None).unwrap().releases.is_empty());
}

#[test]
fn job_refuses_programs_built_from_other_source() {
    let check = |a: &str, b: &str| {
        let code = format!(
            "import sys; sys.path.insert(0, 'kaggle/run'); import run; run.check_source({{'source': '{a}'}}, {{'source': '{b}'}})"
        );
        let r = python(&["-c", &code]);
        (r.status.code(), String::from_utf8_lossy(&r.stderr).into_owned())
    };
    assert_eq!(check("sha256:aa", "sha256:aa"), (Some(0), String::new()));
    let (code, message) = check("sha256:aa", "sha256:bb");
    assert_eq!(code, Some(1));
    assert!(message.contains("sha256:aa") && message.contains("sha256:bb"), "{message}");
}

#[test]
fn rust_and_python_agree_on_the_source_fingerprint() {
    let r = python(&["kaggle/job.py", "source"]);
    let python = String::from_utf8_lossy(&r.stdout).trim().to_string();
    assert_eq!(source_fingerprint(&project()).unwrap().as_str(), python, "{}", String::from_utf8_lossy(&r.stderr));
}

#[test]
fn source_fingerprint_sees_changes_but_not_line_endings() {
    let t = with_source();
    let root = &t.ctx.root;
    let before = source_fingerprint(root).unwrap();
    std::fs::write(root.join("crates/x/y.rs"), "one\r\ntwo\r\n").unwrap();
    assert_eq!(source_fingerprint(root).unwrap(), before);
    std::fs::write(root.join("crates/x/y.rs"), "one\ntwo!\n").unwrap();
    assert_ne!(source_fingerprint(root).unwrap(), before);
}

#[test]
fn author_can_make_but_not_push() {
    let t = with_source();
    let root = &t.ctx.root;
    std::fs::write(root.join("knows.txt"), "nothing").unwrap();
    author::turn_on(root, Some(&root.join("knows.txt"))).unwrap();
    std::fs::create_dir_all(root.join("edits")).unwrap();
    std::fs::copy(root.join("problems.jsonl"), root.join("edits/questions.jsonl")).unwrap();
    let run = |line: &str| {
        let args: Vec<String> = line.split(' ').map(String::from).collect();
        let mut out = Vec::new();
        (cli::run(root, &args, &mut out), String::from_utf8(out).unwrap())
    };
    let (code, text) = run("job make --max-minutes 30 generate base --problems edits/questions.jsonl --format f16");
    assert_eq!(code, 0, "{text}");
    assert_eq!(Log::open(root).unwrap().practice_used(), 1);
    let id = text.lines().next().unwrap().split_whitespace().last().unwrap().to_string();
    for command in ["push", "fetch"] {
        let (code, text) = run(&format!("job {command} {id}"));
        assert_eq!(code, 1);
        assert!(text.contains("belongs to the owner"), "{text}");
    }
    // Reading texts is charged as well.
    std::fs::write(root.join("edits/texts.jsonl"), "{\"id\":\"a\",\"text\":\"hi\",\"label\":\"x\"}\n").unwrap();
    let (code, text) = run("job make record base --texts edits/texts.jsonl --layers 3,15 --points residual");
    assert_eq!(code, 0, "{text}");
    assert_eq!(Log::open(root).unwrap().practice_used(), 2);
}

#[test]
fn fetch_refuses_changed_outputs() {
    let t = with_source();
    let spec = make_job(&t, "base", None).unwrap();
    let dir = t.ctx.runs_dir().join(&spec.run_id);
    let before = std::fs::read(dir.join("run.json")).unwrap();
    let back = pretend_kaggle(&t, &spec, "answer 1\n");

    std::fs::write(back.path().join("answers.jsonl"), "answer 2\n").unwrap(); // one byte differs
    let e = accept(&t.ctx, &spec.run_id, back.path()).unwrap_err().to_string();
    assert!(e.contains("answers.jsonl"), "{e}");
    assert!(!dir.join("answers.jsonl").exists());
    assert_eq!(std::fs::read(dir.join("run.json")).unwrap(), before);

    std::fs::write(back.path().join("answers.jsonl"), "answer 1\n").unwrap();
    std::fs::write(back.path().join("extra"), "").unwrap();
    assert!(accept(&t.ctx, &spec.run_id, back.path()).unwrap_err().to_string().contains("extra"));
    std::fs::remove_file(back.path().join("extra")).unwrap();

    accept(&t.ctx, &spec.run_id, back.path()).unwrap();
    assert_eq!(std::fs::read_to_string(dir.join("answers.jsonl")).unwrap(), "answer 1\n");
    assert!(run::load(&t.ctx, &spec.run_id).unwrap().0.finished.is_some());
    assert!(accept(&t.ctx, &spec.run_id, back.path()).is_err()); // only once
    let other = make_job(&t, "base", None).unwrap(); // results of another run
    assert!(accept(&t.ctx, &other.run_id, back.path()).is_err());
}

#[test]
fn a_resumed_job_only_adds_answers() {
    let t = with_source();
    let spec = make_job(&t, "base", None).unwrap();
    let id = Some(spec.run_id.as_str());
    assert!(make_job(&t, "base", id).is_err(), "the first job wasn't fetched yet");
    accept(&t.ctx, &spec.run_id, pretend_kaggle(&t, &spec, "one\n").path()).unwrap();

    let mut reserved = 0;
    let again = make(&t.ctx, "base", work(&t, id), 30, &mut |_, n, _| Ok(reserved = n)).unwrap();
    assert_eq!((again.run_id.as_str(), reserved), (spec.run_id.as_str(), 2)); // the whole run; `author::reserve` knows what is paid
    let dir = t.ctx.runs_dir().join(&spec.run_id);
    assert_eq!(std::fs::read_to_string(dir.join("job/answers.jsonl")).unwrap(), "one\n");
    let e = accept(&t.ctx, &spec.run_id, pretend_kaggle(&t, &again, "ONE\ntwo\n").path()).unwrap_err();
    assert!(e.to_string().contains("other contents"), "{e}");
    accept(&t.ctx, &spec.run_id, pretend_kaggle(&t, &again, "one\ntwo\n").path()).unwrap();
    assert!(make_job(&t, "base", id).unwrap_err().to_string().contains("nothing is missing"));
}

#[test]
fn bad_jobs_are_refused() {
    let t = with_source();
    let e = make(&t.ctx, "base", work(&t, None), 481, &mut |_, _, _| Ok(())).unwrap_err().to_string();
    assert!(!t.ctx.runs_dir().exists(), "{e}");
}

/// Runs Python code that can import kaggle/job.py as `job` and kaggle/jobfiles.py as `jobfiles`.
fn with_kaggle(code: &str) -> (Option<i32>, String) {
    let r = python(&["-c", &format!("import sys; sys.path[:0] = ['kaggle']; import job, jobfiles\n{code}")]);
    (r.status.code(), String::from_utf8_lossy(&r.stdout).into_owned() + &String::from_utf8_lossy(&r.stderr))
}

/// A resumed job that brings along 1 MB of earlier answers.
fn big_job(t: &Tiny) -> (JobSpec, PathBuf, String) {
    let spec = make_job(t, "base", None).unwrap();
    let earlier = format!("{}\n", "canary ".repeat(150_000));
    accept(&t.ctx, &spec.run_id, pretend_kaggle(t, &spec, &earlier).path()).unwrap();
    let spec = make_job(t, "base", Some(&spec.run_id)).unwrap();
    let job = t.ctx.runs_dir().join(&spec.run_id).join("job");
    (spec, job, earlier)
}

#[test]
fn big_inputs_travel_as_a_dataset() {
    let t = with_source();
    let (spec, job, earlier) = big_job(&t);
    // Only the big file goes there; the questions stay in the script.
    assert_eq!(spec.big, [("answers.jsonl".to_string(), Fingerprint::of_bytes(earlier.as_bytes()))].into());
    let there = tempfile::tempdir().unwrap();
    let (code, out) = with_kaggle(&format!(
        "from pathlib import Path; import base64, io, json, tarfile
folder, there = Path({:?}), Path({:?})
spec = json.loads((folder / 'spec.json').read_text())
small = tarfile.open(fileobj=io.BytesIO(base64.b64decode(job.job_archive(folder))))
print(sorted(small.getnames()))
small.extractall(there, filter='data')
(there / 'inputs.bin').write_bytes(job.big_archive(folder))
jobfiles.take_big(spec, there / 'inputs.bin', there)",
        job, there.path()
    ));
    assert_eq!(code, Some(0), "{out}");
    assert!(out.contains("problems.jsonl") && !out.contains("answers.jsonl"), "{out}");
    assert_eq!(std::fs::read_to_string(there.path().join("answers.jsonl")).unwrap(), earlier);
}

#[test]
fn wrong_dataset_is_refused() {
    let t = with_source();
    let (_, job, _) = big_job(&t);
    let there = tempfile::tempdir().unwrap();
    for (change, why) in [
        ("spec['big']['answers.jsonl'] = 'sha256:00'", "answers.jsonl"),
        ("spec['big']['texts.jsonl'] = 'sha256:00'", "texts.jsonl"),
    ] {
        let (code, out) = with_kaggle(&format!(
            "from pathlib import Path; import json
folder, there = Path({job:?}), Path({:?})
spec = json.loads((folder / 'spec.json').read_text())
(there / 'inputs.bin').write_bytes(job.big_archive(folder))
{change}
jobfiles.take_big(spec, there / 'inputs.bin', there)",
            there.path()
        ));
        assert!(code == Some(1) && out.contains(why) && !out.contains("Traceback"), "{out}");
    }
}

#[test]
fn small_jobs_stay_as_they_were() {
    let t = with_source();
    let spec = make_job(&t, "base", None).unwrap();
    assert!(spec.big.is_empty());
    // A job from before this existed can still be read.
    let mut old = serde_json::to_value(&spec).unwrap();
    old.as_object_mut().unwrap().remove("big");
    assert_eq!(serde_json::from_value::<JobSpec>(old).unwrap(), spec);
}

#[test]
fn inputs_are_never_sent_to_a_public_dataset() {
    // `kaggle` is replaced, so nothing leaves the computer here.
    let send = |private: &str| {
        with_kaggle(&format!(
            "import json; from pathlib import Path
calls = []
def fake(*args):
    calls.append(args[1])
    if args[1] == 'status':
        # Kaggle's tool can print a warning before its answer.
        return 'Warning: an old version\\n' + json.dumps(dict(status='ready', current_version_number=calls.count('version') + 4))
    if args[1] == 'metadata':
        (Path(args[args.index('-p') + 1]) / 'dataset-metadata.json').write_text(json.dumps(dict(info=dict(isPrivate={private}))))
    return ''
job.kaggle = job.ask = fake
try:
    job.send_inputs('someone', b'data')
finally:
    print(calls)"
        ))
    };
    let (code, out) = send("True");
    assert!(code == Some(0) && out.contains("'version'"), "{out}");
    for private in ["False", "None"] {
        let (code, out) = send(private);
        assert!(code == Some(1) && out.contains("private") && !out.contains("'version'"), "{out}");
    }
}

#[test]
fn both_sides_agree_on_which_job_it_is() {
    let t = with_source();
    let spec = make_job(&t, "base", None).unwrap();
    let job = t.ctx.runs_dir().join(&spec.run_id).join("job");
    let python = |job: &std::path::Path| {
        let r = python(&["-c", &format!("import sys, pathlib; sys.path[:0] = ['kaggle']; import jobfiles; print(jobfiles.job_id(pathlib.Path({:?})))", job.to_str().unwrap())]);
        String::from_utf8_lossy(&r.stdout).trim().to_string()
    };
    let before = zerograd::job::job_id(&job).unwrap();
    assert_eq!(before.as_str(), python(&job));
    std::fs::write(job.join("answers.jsonl"), "answer 1\n").unwrap();
    let after = zerograd::job::job_id(&job).unwrap();
    assert_eq!(after.as_str(), python(&job));
    assert_ne!(before, after);
}

#[test]
fn answers_of_a_stopped_job_are_kept() {
    let t = with_source();
    let spec = make_job(&t, "base", None).unwrap();
    let dir = t.ctx.runs_dir().join(&spec.run_id);
    let back = tempfile::tempdir().unwrap();
    std::fs::copy(dir.join("job/run.json"), back.path().join("run.json")).unwrap();
    let salvage = |answers: &str| {
        std::fs::write(back.path().join("answers.jsonl"), answers).unwrap();
        zerograd::job::salvage(&t.ctx, &spec.run_id, back.path())
    };
    assert_eq!(salvage("answer 1\nanswer 2\nhal").unwrap(), (2, 2));
    assert_eq!(std::fs::read_to_string(dir.join("answers.jsonl")).unwrap(), "answer 1\nanswer 2\n");
    assert!(run::load(&t.ctx, &spec.run_id).unwrap().0.finished.is_none());
    assert!(!dir.join("job").exists());
    // A second try after a crash halfway, and a job without any new answer, end well too.
    std::fs::create_dir(dir.join("job")).unwrap();
    assert_eq!(salvage("answer 1\nanswer 2\nhal").unwrap(), (0, 2));
    assert!(!dir.join("job").exists());
    assert!(salvage("other\nanswer 2\nanswer 3\n").unwrap_err().to_string().contains("other contents"));
}

#[test]
fn a_job_that_kaggle_did_not_take_is_an_error() {
    let code = r#"
import json, tempfile, pathlib
job.OUT = pathlib.Path(tempfile.mkdtemp()); job.user = lambda: "me"
def push(answer):
    job.kaggle = lambda *args: answer
    try:
        job.push("gpu-check", {"slug": "x", "gpu": False, "timeout": 60})
    except SystemExit:
        return "refused"
    return "sent"
print(push("Kernel version 2 successfully pushed.  Please check progress at https://x"),
      push("Kernel push error: Maximum batch GPU session count of 2 reached."),
      push("The following are not valid dataset sources: a/b\nKernel version 3 successfully pushed."))
"#;
    let r = python(&["-c", &format!("import sys; sys.path[:0] = ['kaggle']; import job\n{code}")]);
    let out = String::from_utf8_lossy(&r.stdout);
    assert!(out.trim().ends_with("sent refused refused"), "{out}{}", String::from_utf8_lossy(&r.stderr));
}

#[test]
fn two_jobs_for_one_run_differ_without_new_answers() {
    let t = with_source();
    let first = make_job(&t, "base", None).unwrap();
    let job = t.ctx.runs_dir().join(&first.run_id).join("job");
    let before = zerograd::job::job_id(&job).unwrap();
    std::fs::remove_file(job.join("spec.json")).unwrap(); // as if `job make` had crashed before writing it
    make_job(&t, "base", Some(&first.run_id)).unwrap();
    assert_ne!(zerograd::job::job_id(&job).unwrap(), before);
}
