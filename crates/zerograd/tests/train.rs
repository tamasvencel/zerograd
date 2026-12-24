//! Examples to train on, and training jobs, without Kaggle and without PyTorch.

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{answer, answered, cli, tiny, write_data, write_edit, Tiny};
use zerograd::fingerprint::Fingerprint;
use zerograd::generate::{render, Answer, Settings, Stop, UNKNOWN_TOKEN};
use zerograd::job::{accept, job_id, make, salvage_trainings, JobSpec, Work};
use zerograd::loops::{find, RULES};
use zerograd::score::{self, Row};
use zerograd::{author, release, run, train};

const IDS: [&str; 6] = ["loop", "right", "wrong", "limit", "gap", "both"];

/// Stands in for tools/train/train.py. It needs `seed` steps of 0.1 s and counts
/// them in its state file. A learning rate of 0.5 makes it crash.
const FAKE: &str = r#"
import argparse, json, os, pathlib, sys, time
p = argparse.ArgumentParser()
for name in ("base", "examples", "list", "name", "out", "device"):
    p.add_argument("--" + name, required=True)
p.add_argument("--deadline", type=float, required=True)
p.add_argument("--limit-steps", type=int)
p.add_argument("--shared", required=True)
a = p.parse_args()
folder = pathlib.Path(a.list).parent
t = next(t for t in json.loads(pathlib.Path(a.list).read_text()) if t["name"] == a.name)
assert (folder / t["places"]).is_file() and pathlib.Path(a.examples).is_file()
out = pathlib.Path(a.out)
(out / f"{a.name}.leftover").write_text("x")
if t["learning_rate"] == 0.5:
    sys.exit("the loss isn't a number")
state = out / f"{a.name}.state.pt"
begun = step = int(state.read_text()) if state.exists() else 0
print("step", step)
while step < (a.limit_steps or t["seed"]):
    if time.time() >= a.deadline:
        state.write_text(str(step))
        sys.exit(3)
    time.sleep(0.1)
    step += 1
(out / f"{a.name}.safetensors").write_bytes((8).to_bytes(8, "little") + b"{}      ")
log = {"gpu": os.environ["CUDA_VISIBLE_DEVICES"], "begun": begun, "steps": step, "seconds": 0.1 * step}
(out / f"{a.name}.json").write_text(json.dumps(log))
"#;

fn looping(length: i32) -> Vec<i32> {
    (0..length).map(|i| if i < 1000 { i } else { 1000 + (i - 1000) % 300 }).collect()
}

fn questions() -> String {
    IDS.iter().map(|id| format!("{{\"id\":\"{id}\",\"question\":\"Why {id}?\"}}\n")).collect()
}

/// A project with practice questions, the source files a job needs, and a list of trainings.
fn project() -> Tiny {
    let t = tiny();
    let root = &t.ctx.root;
    let key: String = IDS.iter().map(|id| format!("{{\"id\":\"{id}\",\"kind\":\"math\",\"answer\":\"1\"}}\n")).collect();
    let sealed = "{\"id\":\"s\",\"question\":\"canary?\"}\n";
    write_data(&t, &[
        ("practice/pool.jsonl", &questions(), false),
        ("practice/pool.key.jsonl", &key, false),
        ("sealed/test.jsonl", sealed, true),
        ("sealed/test.key.jsonl", "{\"id\":\"s\",\"kind\":\"math\",\"answer\":\"1\"}\n", true),
    ]);
    for (name, text) in [
        ("Cargo.toml", "a"),
        ("Cargo.lock", "b"),
        ("crates/x", "c"),
        ("vendor/x", "d"),
        ("tools/score/score.py", ""),
        ("tools/score/requirements.txt", ""),
        ("tools/score/get_ifeval.py", ""),
        ("tools/train/train.py", FAKE),
    ] {
        std::fs::create_dir_all(root.join(name).parent().unwrap()).unwrap();
        std::fs::write(root.join(name), text).unwrap();
    }
    std::fs::create_dir_all(root.join("training/places")).unwrap();
    // Columns 0 and 1 of down_proj, and one more weight.
    let cols = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap().shape[1] as u64;
    write_places(&t, "same", (0..24).filter(|i| i % cols < 2 || *i == 2).collect());
    write_groups(&t, "groups", &[0, 1]);
    std::fs::write(root.join("set2.jsonl"), "{\"id\":\"other\",\"question\":\"Other?\"}\n").unwrap();
    t
}

fn write_places(t: &Tiny, name: &str, idx: Vec<u64>) {
    let tensors = [(common::full("layers.0.mlp.down_proj"), idx)].into();
    zerograd::places::Places { tensors }.save(&t.ctx.root.join(format!("training/places/{name}.safetensors"))).unwrap();
}

fn write_groups(t: &Tiny, name: &str, columns: &[u64]) {
    let groups = serde_json::json!([{"op": "add", "targets": [{"tensor": common::full("layers.0.mlp.down_proj"), "columns": columns}]}]);
    std::fs::write(t.ctx.root.join(format!("training/places/{name}.json")), groups.to_string()).unwrap();
}

fn training(name: &str, steps: u32) -> serde_json::Value {
    serde_json::json!({
        "name": name, "places": "places/same.safetensors", "way": "loop-start",
        "learning_rate": 0.00003, "seed": steps, "form": "free", "groups": null,
    })
}

fn write_list(t: &Tiny, trainings: &[serde_json::Value]) {
    std::fs::write(t.ctx.root.join("training/list.json"), serde_json::to_string(trainings).unwrap()).unwrap();
}

/// A scored run with one answer of every sort.
fn scored(t: &Tiny) -> String {
    let answers = [
        answer("loop", looping(8000), Stop::Cut),
        answer("right", vec![1, 2, 3], Stop::Finished),
        answer("wrong", vec![4, 5, 6], Stop::Finished),
        answer("limit", vec![7, 8, 9], Stop::Limit),
        answer("gap", vec![1, UNKNOWN_TOKEN, 3], Stop::Finished),
        answer("both", looping(8000), Stop::Finished),
    ];
    save_scored(t, &answers, &questions())
}

fn save_scored(t: &Tiny, answers: &[Answer], questions: &str) -> String {
    let run = answered(t, answers, Settings::default(), answers.len(), questions);
    let right = |a: &Answer| [("final".to_string(), a.id != "wrong")].into();
    let rows: Vec<Row> = answers.iter().map(|a| Row { id: a.id.clone(), sample: a.sample, right: right(a) }).collect();
    score::save(&t.ctx, &run, &rows, "").unwrap();
    run
}

fn examples(t: &Tiny, run: &str) -> Vec<serde_json::Value> {
    let text = std::fs::read_to_string(t.ctx.runs_dir().join(run).join("examples.jsonl")).unwrap();
    text.lines().map(|l| serde_json::from_str(l).unwrap()).collect()
}

#[test]
fn examples_end_right_before_the_loop() {
    let t = project();
    let run = scored(&t);
    let (code, out) = cli(&t, &["examples", &run]);
    assert!(code == 0 && !out.contains("canary") && !out.contains("Why"), "{out}");
    let tokens = looping(8000);
    let start = find(&tokens, RULES[0]).unwrap().start;
    let first = &examples(&t, &run)[0];
    assert_eq!(*first, serde_json::json!({
        "id": "loop", "sample": 0, "kind": "loop", "prompt": render("Why loop?"),
        "answer": tokens[..start], "reject": tokens[start],
    }));
    // A resumed run must not take the examples for one of its results.
    let (record, dir) = run::load(&t.ctx, &run).unwrap();
    let record = run::reopen(&dir, record).unwrap();
    assert!(!run::finish(&dir, record).unwrap().outputs.contains_key("examples.jsonl"));
}

#[test]
fn only_right_answers_are_whole_examples() {
    let t = project();
    let run = scored(&t);
    let (code, out) = cli(&t, &["examples", &run]);
    assert_eq!(code, 0, "{out}");
    let all = examples(&t, &run);
    let kinds: Vec<_> = all.iter().map(|e| (e["id"].as_str().unwrap(), e["kind"].as_str().unwrap())).collect();
    // An answer that got out of its loop still shows where a loop starts.
    assert_eq!(kinds, [("loop", "loop"), ("right", "right"), ("both", "loop")]);
    assert_eq!((&all[1]["answer"], &all[1]["reject"]), (&serde_json::json!([1, 2, 3]), &serde_json::Value::Null));
    for line in ["loop starts: 2", "right answers: 1", "left out: 1 finished, but wrong", "left out: 1 not finished, without a loop", "left out: 1 with a token whose id is unknown"] {
        assert!(out.contains(line), "{line}: {out}");
    }

    let unscored = answered(&t, &[answer("right", vec![1], Stop::Finished)], Settings::default(), 1, &questions());
    let (code, out) = cli(&t, &["examples", &unscored]);
    assert!(code == 1 && out.contains("zerograd score"), "{out}");
}

#[test]
fn sealed_runs_give_no_examples() {
    let t = project();
    write_list(&t, &[training("a", 1)]);
    let sealed = save_scored(&t, &[answer("s", vec![1, 2], Stop::Finished)], "{\"id\":\"s\",\"question\":\"canary?\"}\n");
    for args in [&["examples", &sealed][..], &["job", "make", "train", "training/list.json", "--not-in", "set2.jsonl", "--examples", &sealed]] {
        let (code, out) = cli(&t, args);
        assert!(code == 1 && out.contains("sealed") && !out.contains("canary"), "{out}");
    }
    assert!(!t.ctx.runs_dir().join(&sealed).join("examples.jsonl").exists());

    // Answers of an edited model aren't for training either.
    let edit = write_edit(&t, "a", "parent: base\nauthor: test, effort none\n\nset layers.0.mlp.down_proj[0, 0] = 0.5\nwhy: test\n");
    let edited = release::apply_edit(&t.ctx, &edit).unwrap().id;
    let run = scored(&t);
    let file = t.ctx.runs_dir().join(&run).join("run.json");
    let text = std::fs::read_to_string(&file).unwrap().replace(t.ctx.base.id.as_str(), edited.as_str());
    std::fs::write(&file, text).unwrap();
    let (code, out) = cli(&t, &["examples", &run]);
    assert!(code == 1 && out.contains("original model"), "{out}");
}

#[test]
fn training_belongs_to_the_owner() {
    let t = project();
    write_list(&t, &[training("a", 1)]);
    let run = scored(&t);
    std::fs::write(t.ctx.root.join("p.md"), "nothing").unwrap();
    author::turn_on(&t.ctx.root, Some(&t.ctx.root.join("p.md"))).unwrap();
    for args in [&["examples", &run][..], &["job", "make", "train", "training/list.json", "--not-in", "set2.jsonl", "--examples", &run]] {
        let (code, out) = cli(&t, args);
        assert!(code == 1 && out.contains("belongs to the owner"), "{out}");
    }
}

fn options(t: &Tiny, examples: &str, resume: Option<&str>) -> train::Options {
    train::Options { list: t.ctx.root.join("training/list.json"), not_in: t.ctx.root.join("set2.jsonl"), examples: examples.into(), limit_steps: None, resume: resume.map(String::from) }
}

fn make_job(t: &Tiny, examples: &str, resume: Option<&str>) -> anyhow::Result<JobSpec> {
    make(&t.ctx, "base", Work::Train(options(t, examples, resume)), 30, &mut |_, _, _| Ok(()))
}

fn files_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> =
        std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
    names.sort();
    names
}

#[test]
fn a_training_job_carries_only_practice_data() {
    let t = project();
    let direction = serde_json::json!({
        "name": "b", "places": "places/same.safetensors", "way": "right-answers",
        "learning_rate": 0.0001, "seed": 2, "form": "direction", "groups": "places/groups.json",
    });
    write_list(&t, &[training("a", 1), direction]);
    let run = scored(&t);
    let args = ["job", "make", "--max-minutes", "30", "train", "training/list.json", "--not-in", "set2.jsonl", "--examples", &run, "--limit-steps", "20"];
    let (code, out) = cli(&t, &args);
    assert_eq!(code, 0, "{out}");
    let id = out.lines().next().unwrap().split_whitespace().last().unwrap();
    let job = t.ctx.runs_dir().join(id).join("job");
    assert_eq!(files_in(&job), ["base.json", "examples.jsonl", "places", "run.json", "spec.json", "train.py", "trainings.json"]);
    assert_eq!(files_in(&job.join("places")), ["groups.json", "same.safetensors"]);
    // Exactly what `examples` makes, and every file is in the record.
    let ours = t.ctx.runs_dir().join(&run).join("examples.jsonl");
    assert_eq!(std::fs::read(&ours).unwrap(), std::fs::read(job.join("examples.jsonl")).unwrap());
    let (record, _) = run::load(&t.ctx, id).unwrap();
    assert_eq!(record.inputs.keys().collect::<Vec<_>>(), ["examples.jsonl", "places/groups.json", "places/same.safetensors", "train.py", "trainings.json"]);
    for (name, expected) in &record.inputs {
        assert_eq!(Fingerprint::of_file(&job.join(name)).unwrap(), *expected, "{name}");
    }
    assert_eq!(record.settings["examples_from"], run.as_str());
    assert_eq!(record.settings["trainings"][1]["name"], "b");
    let spec: JobSpec = serde_json::from_str(&std::fs::read_to_string(job.join("spec.json")).unwrap()).unwrap();
    assert_eq!(spec.command, ["train", "--limit-steps", "20"]);
    let (_, out) = cli(&t, &["brief"]);
    assert!(out.contains("base, train, not finished (a Kaggle job)"), "{out}");
}

#[test]
fn bad_lists_are_refused() {
    let t = project();
    let run = scored(&t);
    let before = files_in(&t.ctx.runs_dir()).len();
    let with = |field: &str, value: serde_json::Value| {
        let mut one = training("a", 1);
        one[field] = value;
        vec![one]
    };
    for (list, why) in [
        (vec![], "no trainings"),
        (vec![training("a", 1), training("A", 2)], "twice"),
        (with("name", "run".into()), "name"),
        (with("name", "../a".into()), "name"),
        (with("way", "dpo".into()), "dpo"),
        (with("learning_rate", 0.into()), "learning rate"),
        (with("places", "../places/same.safetensors".into()), "places/<file>"),
        (with("places", "places/other.safetensors".into()), "other.safetensors"),
        (with("form", "direction".into()), "groups"),
        (with("groups", "places/groups.json".into()), "groups"),
        (with("extra", 1.into()), "extra"),
    ] {
        write_list(&t, &list);
        let e = format!("{:#}", make_job(&t, &run, None).unwrap_err());
        assert!(e.contains(why), "{why}: {e}");
    }
    // Lists of weights that the model doesn't have (down_proj has 24).
    write_places(&t, "outside", vec![0, 24]);
    write_places(&t, "empty", vec![]);
    for (name, why) in [("outside", "only 24 weights"), ("empty", "empty")] {
        write_list(&t, &with("places", format!("places/{name}.safetensors").into()));
        let e = format!("{:#}", make_job(&t, &run, None).unwrap_err());
        assert!(e.contains(why), "{why}: {e}");
    }
    // Groups with a column that isn't in the list as a whole, or with none.
    for (columns, why) in [(&[1, 2][..], "--whole-columns"), (&[99], "--whole-columns"), (&[], "--whole-columns")] {
        write_groups(&t, "bad", columns);
        let mut one = training("a", 1);
        (one["form"], one["groups"]) = ("direction".into(), "places/bad.json".into());
        write_list(&t, &[one]);
        let e = format!("{:#}", make_job(&t, &run, None).unwrap_err());
        assert!(e.contains(why), "{why}: {e}");
    }
    // A question that will choose between the models.
    write_list(&t, &[training("a", 1)]);
    let set2 = std::fs::read(t.ctx.root.join("set2.jsonl")).unwrap();
    std::fs::write(t.ctx.root.join("set2.jsonl"), "{\"id\":\"right\",\"question\":\"Why?\"}\n").unwrap();
    let e = format!("{:#}", make_job(&t, &run, None).unwrap_err());
    assert!(e.contains("1 questions") && e.contains("must not be trained on"), "{e}");
    std::fs::write(t.ctx.root.join("set2.jsonl"), set2).unwrap();
    // Nothing to learn from.
    write_list(&t, &with("way", "right-answers".into()));
    let loops = save_scored(&t, &[answer("loop", looping(8000), Stop::Cut)], &questions());
    assert!(format!("{:#}", make_job(&t, &loops, None).unwrap_err()).contains("no right answers"));
    assert_eq!(files_in(&t.ctx.runs_dir()).len(), before + 1);
}

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Runs Python code that can import kaggle/job.py as `job` and kaggle/train/run.py as `run`.
fn python(code: &str) -> (Option<i32>, String) {
    let code = format!("import sys; sys.path[:0] = ['kaggle', 'kaggle/train']; import job, run\n{code}");
    let r = Command::new(zerograd::gguf::python(&repository())).args(["-B", "-c", &code]).current_dir(repository()).output().unwrap();
    (r.status.code(), String::from_utf8_lossy(&r.stdout).into_owned() + &String::from_utf8_lossy(&r.stderr))
}

/// Lets job.py build the script as for Kaggle, and runs it here with `minutes`
/// of time. Only the model and the packages are left out. Returns the output
/// folder, the exit code and what was printed.
fn kaggle(t: &Tiny, spec: &JobSpec, minutes: f64) -> (tempfile::TempDir, Option<i32>, String) {
    let job = t.ctx.runs_dir().join(&spec.run_id).join("job");
    let file = job.join("spec.json");
    let mut told: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    told["max_minutes"] = minutes.into();
    std::fs::write(&file, told.to_string()).unwrap();
    let there = tempfile::tempdir().unwrap();
    let (code, out) = python(&format!(
        "from pathlib import Path
root, there = Path({:?}), Path({:?})
for name in ('working', 'input', 'tmp'):
    (there / name).mkdir()
job.ROOT, job.OUT, job.user = root, there / 'out', lambda: 'me'
def fake(*args):
    assert args[:2] == ('kernels', 'push'), args  # it must not look for Rust programs
    return 'Kernel version 1 successfully pushed.'
job.kaggle = fake
job.send_inputs = lambda who, data: (there / 'input/inputs.bin').write_bytes(data)
sys.argv = ['job.py', 'push', 'run', {:?}]
job.main()
script = (there / 'out/jobs/train/run.py').read_text(encoding='utf-8')
for path, name in (('/kaggle/working', 'working'), ('/kaggle/input', 'input'), ('/tmp/zerograd', 'tmp')):
    script = script.replace(path, (there / name).as_posix())
all = {{'__name__': 'kaggle'}}
exec(compile(script, 'run.py', 'exec'), all)
all['prepare'] = lambda job, base: None
all['main']()",
        t.ctx.root, there.path(), spec.run_id
    ));
    (there, code, out)
}

fn results(there: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(there.join("working/results.json")).unwrap()).unwrap()
}

fn log(t: &Tiny, run: &str, name: &str) -> serde_json::Value {
    let file = t.ctx.runs_dir().join(run).join(format!("{name}.json"));
    serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap()
}

#[test]
fn a_changed_training_program_is_noticed() {
    let t = project();
    write_list(&t, &[training("a", 1), training("b", 400)]);
    let examples = scored(&t);
    let spec = make_job(&t, &examples, None).unwrap();
    let dir = t.ctx.runs_dir().join(&spec.run_id);
    let ours = std::fs::read(dir.join("job/train.py")).unwrap();
    std::fs::write(dir.join("job/train.py"), "print('other')").unwrap();
    let (_there, code, out) = kaggle(&t, &spec, 0.1);
    assert!(code == Some(1) && out.contains("train.py") && !out.contains("Traceback"), "{out}");

    std::fs::write(dir.join("job/train.py"), ours).unwrap();
    let (there, code, out) = kaggle(&t, &spec, 0.1);
    assert_eq!(code, Some(0), "{out}");
    accept(&t.ctx, &spec.run_id, &there.path().join("working/run")).unwrap();
    let program = t.ctx.root.join("tools/train/train.py");
    std::fs::write(&program, FAKE.replace('\n', "\r\n")).unwrap(); // git may do this
    make_job(&t, &examples, Some(&spec.run_id)).unwrap();
    std::fs::remove_dir_all(dir.join("job")).unwrap();
    std::fs::write(&program, FAKE.replace("0.1", "0.2")).unwrap();
    let e = make_job(&t, &examples, Some(&spec.run_id)).unwrap_err().to_string();
    assert!(e.contains("train.py"), "{e}");
}

#[test]
fn both_gpus_work_through_the_list() {
    let t = project();
    let mut broken = training("broken", 5);
    broken["learning_rate"] = 0.5.into();
    write_list(&t, &[training("a", 5), training("b", 5), broken, training("c", 5)]);
    let spec = make_job(&t, &scored(&t), None).unwrap();
    let (there, code, out) = kaggle(&t, &spec, 1.0);
    assert_eq!(code, Some(0), "{out}");
    let results = results(there.path());
    let job = t.ctx.runs_dir().join(&spec.run_id).join("job");
    assert_eq!(results["job"], job_id(&job).unwrap().as_str());
    assert_eq!(results["exit"], 1);
    let report = results["report"].as_str().unwrap();
    assert!(report.contains("broken: failed (exit code 1)") && report.contains("the loss isn't a number"), "{report}");

    accept(&t.ctx, &spec.run_id, &there.path().join("working/run")).unwrap();
    let (record, _) = run::load(&t.ctx, &spec.run_id).unwrap();
    assert!(record.finished.is_some());
    assert_eq!(record.outputs.keys().collect::<Vec<_>>(), ["a.json", "a.safetensors", "b.json", "b.safetensors", "c.json", "c.safetensors"]);
    let gpu = |name| log(&t, &spec.run_id, name)["gpu"].as_str().unwrap().to_string();
    let mut used = [gpu("a"), gpu("b")];
    used.sort();
    assert_eq!(used, ["0", "1"]);
}

#[test]
fn a_stopped_training_goes_on_in_the_next_job() {
    let t = project();
    write_list(&t, &[training("short", 3), training("long", 200)]);
    let examples = scored(&t);
    let spec = make_job(&t, &examples, None).unwrap();
    let dir = t.ctx.runs_dir().join(&spec.run_id);
    let (there, code, out) = kaggle(&t, &spec, 0.1); // 6 seconds
    assert_eq!(code, Some(0), "{out}");
    let told = results(there.path());
    assert!(told["exit"] == 0 && told["report"].as_str().unwrap().contains("--resume"), "{told}");
    accept(&t.ctx, &spec.run_id, &there.path().join("working/run")).unwrap();
    assert!(dir.join("short.safetensors").exists() && !dir.join("long.json").exists());
    let steps: u32 = std::fs::read_to_string(dir.join("long.state.pt")).unwrap().parse().unwrap();
    assert!(steps > 0 && steps < 200);

    let short = std::fs::read(dir.join("short.json")).unwrap();
    // A second stop: the state is replaced by a later one.
    let again = make_job(&t, &examples, Some(&spec.run_id)).unwrap();
    assert_eq!(files_in(&dir.join("job/earlier")), ["long.state.pt", "short.json", "short.safetensors"]);
    let (there, code, out) = kaggle(&t, &again, 0.1);
    assert_eq!(code, Some(0), "{out}");
    accept(&t.ctx, &spec.run_id, &there.path().join("working/run")).unwrap();
    let more: u32 = std::fs::read_to_string(dir.join("long.state.pt")).unwrap().parse().unwrap();
    assert!(more > steps && more < 200);

    let again = make_job(&t, &examples, Some(&spec.run_id)).unwrap();
    let (there, code, out) = kaggle(&t, &again, 1.0);
    assert_eq!(code, Some(0), "{out}");
    accept(&t.ctx, &spec.run_id, &there.path().join("working/run")).unwrap();
    let long = log(&t, &spec.run_id, "long");
    assert!(long["begun"] == more && long["steps"] == 200, "{long}");
    assert_eq!(std::fs::read(dir.join("short.json")).unwrap(), short); // not trained again
    assert!(!dir.join("long.state.pt").exists());
    assert!(make_job(&t, &examples, Some(&spec.run_id)).unwrap_err().to_string().contains("nothing is missing"));
}

#[test]
fn a_killed_training_job_keeps_what_it_has() {
    let t = project();
    write_list(&t, &[training("a", 3), training("b", 3), training("c", 3)]);
    let examples = scored(&t);
    let spec = make_job(&t, &examples, None).unwrap();
    let dir = t.ctx.runs_dir().join(&spec.run_id);
    let back = tempfile::tempdir().unwrap();
    let put = |name: &str, data: &[u8]| std::fs::write(back.path().join(name), data).unwrap();
    std::fs::copy(dir.join("job/run.json"), back.path().join("run.json")).unwrap();
    put("a.safetensors", b"\x08\0\0\0\0\0\0\0{}      ");
    put("a.json", b"{}");
    put("b.safetensors", b"half"); // the job ended while this was written
    put("b.state.pt", b"7");
    assert_eq!(salvage_trainings(&t.ctx, &spec.run_id, back.path()).unwrap(), (1, 1));
    assert_eq!(files_in(&dir), ["a.json", "a.safetensors", "b.state.pt", "run.json"]);
    make_job(&t, &examples, Some(&spec.run_id)).unwrap();
    assert_eq!(files_in(&dir.join("job/earlier")), ["a.json", "a.safetensors", "b.state.pt"]);
}

#[test]
fn no_training_starts_that_cannot_finish() {
    let (code, out) = python(
        "a, b = dict(name='a', way='loop-start'), dict(name='b', way='right-answers')
def pick(seconds, left, started=(), whole=1000, waiting=(a, b)):
    t = run.next_training(list(waiting), seconds, started, left, whole)
    return t and t['name']
print(pick({}, 100),                                      # nothing is known yet
      pick({'loop-start': [80, 100]}, 200),
      pick({'loop-start': [80, 100]}, 105),               # the other way may be quicker
      pick({'loop-start': [100], 'right-answers': [100]}, 105),
      pick({'loop-start': [100]}, 60, started=['a']),     # its state is kept, so nothing is lost
      pick({'loop-start': [2000]}, 500),                  # needs two jobs in any case
      pick({}, 50, started=['a'])) # only enough to load the model",
    );
    assert!(code == Some(0) && out.trim() == "a a b None a a None", "{out}");
}

#[test]
fn large_examples_travel_as_a_dataset() {
    let t = project();
    let mut whole = training("a", 1);
    whole["way"] = "right-answers".into();
    write_list(&t, &[whole]);
    let long = |id: &str| answer(id, (0..250_000).collect(), Stop::Finished);
    let run = save_scored(&t, &[long("right"), long("both")], &questions());
    let spec = make_job(&t, &run, None).unwrap();
    assert_eq!(spec.big.keys().collect::<Vec<_>>(), ["examples.jsonl"]);
    let (there, code, out) = kaggle(&t, &spec, 1.0);
    assert_eq!(code, Some(0), "{out}");
    accept(&t.ctx, &spec.run_id, &there.path().join("working/run")).unwrap();
}
