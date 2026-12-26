//! Generating answers, against a small fake llama-server.

mod common;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use common::tiny;
use serde_json::json;
use zerograd::fingerprint::Fingerprint;
use zerograd::generate::*;
use zerograd::gguf::Format;

/// Answers each connection with `handle(path, body, stream)`, then closes it.
fn fake(handle: impl Fn(&str, serde_json::Value, &mut TcpStream) + Send + Sync + 'static) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let handle = Arc::new(handle);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let (mut stream, handle) = (stream.unwrap(), handle.clone());
            std::thread::spawn(move || {
                let mut r = BufReader::new(stream.try_clone().unwrap());
                let (mut first, mut length) = (String::new(), 0);
                r.read_line(&mut first).unwrap();
                loop {
                    let mut h = String::new();
                    r.read_line(&mut h).unwrap();
                    if let Some(n) = h.to_lowercase().strip_prefix("content-length:") {
                        length = n.trim().parse().unwrap();
                    }
                    if h.trim().is_empty() {
                        break;
                    }
                }
                let mut body = vec![0; length];
                r.read_exact(&mut body).unwrap();
                stream.write_all(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n").unwrap();
                handle(first.split(' ').nth(1).unwrap(), serde_json::from_slice(&body).unwrap(), &mut stream);
            });
        }
    });
    url
}

fn send(s: &mut TcpStream, event: serde_json::Value) -> std::io::Result<()> {
    write!(s, "data: {event}\n\n")
}

fn piece(content: &str, token: i32, n: usize) -> serde_json::Value {
    json!({"content": content, "tokens": [token], "stop": false, "tokens_predicted": n})
}

fn last(stop_type: &str, n: usize) -> serde_json::Value {
    json!({"content": "", "tokens": [], "stop": true, "stop_type": stop_type, "tokens_predicted": n, "truncated": false})
}

fn problems(n: usize) -> Vec<Problem> {
    (0..n).map(|i| Problem { id: format!("p{i}"), question: format!("Question {i}?") }).collect()
}

/// Runs one worker with `NeverCut`.
fn run(url: &str, n: usize, settings: &Settings, path: &Path) -> Outcome {
    generate_all(&[url.to_string()], 1, &problems(n), settings, path, None, &|| Box::new(NeverCut)).unwrap()
}

fn temp() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("answers.jsonl");
    (dir, path)
}

#[test]
fn render_matches_the_official_template() {
    // The chat_examples of reference/base/ref.json, made by the official code.
    for (question, official) in [
        (
            "A farmer has 15 sheep and all but 8 run away. How many are left?",
            "<|im_start|>user\nA farmer has 15 sheep and all but 8 run away. How many are left?<|im_end|>\n<|im_start|>assistant\n<think>\n",
        ),
        (
            "Write a Python function that checks whether a string is a palindrome.",
            "<|im_start|>user\nWrite a Python function that checks whether a string is a palindrome.<|im_end|>\n<|im_start|>assistant\n<think>\n",
        ),
    ] {
        assert_eq!(render(question), official);
    }
}

#[test]
fn thinking_can_be_turned_off() {
    let off = Settings { thinking: false, ..Settings::default() };
    // What the model's own template gives with enable_thinking=False.
    let official = "<|im_start|>user\nQuestion 0?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let url = fake(move |_, body, s| {
        let same = body["prompt"] == official;
        send(s, piece(if same { "same" } else { "other" }, 1, 1)).unwrap();
        send(s, last("eos", 1)).unwrap();
    });
    for (settings, text) in [(&off, "same"), (&Settings::default(), "other")] {
        let (_dir, path) = temp();
        assert_eq!(run(&url, 1, settings, &path).answers[0].text, text);
    }
    let recorded = |settings: &Settings| {
        let (release, problems) = (Fingerprint::of_bytes(b"model"), Fingerprint::of_bytes(b"x"));
        let job = Job { release, format: Format::F32, settings: settings.clone(), parallel: 1, problems, questions: 1 };
        job.recorded_settings()
    };
    // Runs with thinking don't mention it, so that older ones still fit.
    let (on, mut off) = (recorded(&Settings::default()), recorded(&off));
    assert!(on.get("thinking").is_none());
    assert_eq!(off.as_object_mut().unwrap().remove("thinking"), Some(json!(false)));
    assert_eq!(on, off);
}

#[test]
fn seeds_are_fixed() {
    assert_eq!(seed("gsm8k-train-17", 0), 2_193_363_225);
    assert_eq!(seed("gsm8k-train-17", 1), 2_060_285_001);
}

#[test]
fn request_pins_every_sampling_field() {
    let expected = json!({
        "prompt": "hi", "seed": 7, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5,
        "n_predict": 32768, "min_p": 0.0, "repeat_penalty": 1.0, "repeat_last_n": 262144,
        "samplers": ["penalties", "temperature", "top_k", "top_p"],
        "backend_sampling": true,
        "cache_prompt": false, "return_tokens": true, "stream": true,
    });
    assert_eq!(request_body("hi", &Settings::default(), 7), expected);
}

#[test]
fn answers_are_collected_from_a_stream() {
    for (stop_type, stop) in [("eos", Stop::Finished), ("limit", Stop::Limit)] {
        let url = fake(move |path, body, s| {
            assert_eq!(path, "/completion");
            assert_eq!(body, request_body(&render("Question 0?"), &Settings::default(), seed("p0", 0)));
            send(s, piece("a", 11, 1)).unwrap();
            write!(s, ": still alive\n\n").unwrap();
            send(s, piece("b", 12, 2)).unwrap();
            send(s, piece("c", 13, 3)).unwrap();
            send(s, last(stop_type, 3)).unwrap();
        });
        let (_dir, path) = temp();
        let o = run(&url, 1, &Settings::default(), &path);
        assert_eq!((o.missing, o.new_tokens, o.errors.len()), (0, 3, 0), "{:?}", o.errors);
        let a = &o.answers[0];
        assert_eq!((a.text.as_str(), &a.tokens[..], a.stop, a.seed), ("abc", &[11, 12, 13][..], stop, seed("p0", 0)));
        assert_eq!(serde_json::from_str::<Answer>(&std::fs::read_to_string(&path).unwrap()).unwrap(), *a);
    }
}

#[test]
fn tokens_of_split_characters_are_recovered() {
    // The real server sends nothing for the first tokens of an emoji.
    for (answer, expected) in [
        (json!([21, 22, 23]), [11, 21, 22, 23, UNKNOWN_TOKEN]),
        (json!([21, 23]), [11, UNKNOWN_TOKEN, UNKNOWN_TOKEN, 23, UNKNOWN_TOKEN]), // wrong number
        (json!([21, 22, 24]), [11, UNKNOWN_TOKEN, UNKNOWN_TOKEN, 23, UNKNOWN_TOKEN]), // wrong last token
    ] {
        let url = fake(move |path, body, s| {
            if path == "/tokenize" {
                assert_eq!(body["content"], "🦊");
                write!(s, "{}", json!({"tokens": answer})).unwrap();
            } else {
                send(s, piece("a", 11, 1)).unwrap();
                send(s, piece("🦊", 23, 4)).unwrap();
                send(s, last("limit", 5)).unwrap(); // the limit fell inside another character
            }
        });
        let (_dir, path) = temp();
        let o = run(&url, 1, &Settings::default(), &path);
        assert_eq!(o.answers[0].tokens, expected, "{:?}", o.errors);
    }
}

#[test]
fn resume_runs_only_what_is_missing() {
    let requests = Arc::new(AtomicUsize::new(0));
    let count = requests.clone();
    let url = fake(move |_, _, s| {
        count.fetch_add(1, Ordering::SeqCst);
        send(s, piece("x", 1, 1)).unwrap();
        send(s, last("eos", 1)).unwrap();
    });
    let (_dir, path) = temp();
    let settings = Settings { samples: 2, ..Settings::default() };
    assert_eq!(run(&url, 3, &settings, &path).answers.len(), 6);
    let text = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    std::fs::write(&path, lines[..4].join("\n") + "\n" + &lines[4][..20]).unwrap();
    requests.store(0, Ordering::SeqCst);

    let o = run(&url, 3, &settings, &path);
    assert_eq!(requests.load(Ordering::SeqCst), 2);
    assert_eq!((o.answers.len(), o.missing, o.new_tokens), (6, 0, 2));
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.ends_with('\n'));
    let done: std::collections::BTreeSet<_> =
        text.lines().map(|l| serde_json::from_str::<Answer>(l).unwrap()).map(|a| (a.id, a.sample)).collect();
    assert_eq!(done.len(), 6);
}

#[test]
fn resume_with_other_settings_is_refused() {
    let t = tiny();
    let job = |temperature: f64, problems: &str| Job {
        release: t.ctx.base.id.clone(),
        format: Format::F32,
        settings: Settings { temperature, ..Settings::default() },
        parallel: 2,
        problems: Fingerprint::of_bytes(problems.as_bytes()),
        questions: 1,
    };
    let (record, dir) = open_run(&t.ctx, &job(0.6, "a"), None).unwrap();
    std::fs::write(dir.join("answers.jsonl"), "").unwrap();
    let record = zerograd::run::finish(&dir, record).unwrap();
    let id = Some(record.id.as_str());
    assert!(open_run(&t.ctx, &job(0.7, "a"), id).is_err());
    assert!(open_run(&t.ctx, &job(0.6, "b"), id).is_err());
    let (again, _) = open_run(&t.ctx, &job(0.6, "a"), id).unwrap();
    assert!(again.finished.is_none() && again.outputs.is_empty());
    zerograd::run::finish(&dir, again).unwrap();
    std::fs::write(dir.join("answers.jsonl"), "changed by hand").unwrap();
    assert!(open_run(&t.ctx, &job(0.6, "a"), id).is_err());
}

#[test]
fn cut_closes_the_connection() {
    struct CutAt(i32);
    impl Watch for CutAt {
        fn token(&mut self, id: i32) -> bool {
            id == self.0
        }
    }
    let (closed, wait) = mpsc::channel();
    let url = fake(move |_, _, s| {
        let begun = Instant::now();
        let mut n = 0;
        while begun.elapsed() < Duration::from_secs(10) {
            n += 1;
            if send(s, piece("x", n as i32, n)).is_err() {
                closed.send(()).unwrap();
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    });
    let (_dir, path) = temp();
    let o = generate_all(&[url], 1, &problems(1), &Settings::default(), &path, None, &|| Box::new(CutAt(2))).unwrap();
    assert_eq!((o.answers[0].stop, &o.answers[0].tokens[..]), (Stop::Cut, &[1, 2][..]));
    wait.recv_timeout(Duration::from_secs(8)).expect("the server never saw the connection close");
}

#[test]
fn stop_loops_cuts_and_is_recorded() {
    let url = fake(|_, _, s| {
        for n in 1..=5000 {
            if send(s, piece("x", (n % 100) as i32, n)).is_err() {
                return;
            }
        }
        let _ = send(s, last("limit", 5000));
    });
    let recorded = |settings: &Settings| {
        let job = Job {
            release: Fingerprint::of_bytes(b"model"),
            format: Format::F32,
            settings: settings.clone(),
            parallel: 1,
            problems: Fingerprint::of_bytes(b"x"),
            questions: 1,
        };
        job.recorded_settings()["stop_loops"].clone()
    };
    let rule = zerograd::loops::RULES[0];
    for (stop_loops, stop, setting) in [(None, Stop::Limit, json!(null)), (Some(rule), Stop::Cut, json!([16, 2048, 0.9]))] {
        let settings = Settings { stop_loops, ..Settings::default() };
        let (_dir, path) = temp();
        let o = generate_all(&[url.clone()], 1, &problems(1), &settings, &path, None, &|| settings.watch()).unwrap();
        let a = &o.answers[0];
        assert_eq!((a.stop, recorded(&settings)), (stop, setting), "{:?}", o.errors);
        if stop == Stop::Cut {
            // Cut exactly where the same code finds the loop afterwards.
            assert_eq!(zerograd::loops::find(&a.tokens, rule).unwrap().noticed, a.tokens.len());
        }
    }
}

#[test]
fn lost_server_is_an_error_not_an_answer() {
    let url = fake(|_, _, s| send(s, piece("a", 1, 1)).unwrap()); // then the connection closes
    let (_dir, path) = temp();
    let o = run(&url, 1, &Settings::default(), &path);
    assert_eq!((o.missing, o.errors.len(), o.answers.len()), (1, 1, 0));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "");
}

#[test]
fn time_limit_drops_running_answers() {
    let url = fake(|_, _, s| {
        for n in 1.. {
            if send(s, piece("x", 1, n)).is_err() {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    });
    let (_dir, path) = temp();
    let deadline = Some(Instant::now() + Duration::from_millis(300));
    let o = generate_all(&[url], 2, &problems(5), &Settings::default(), &path, deadline, &|| Box::new(NeverCut)).unwrap();
    assert_eq!((o.missing, o.errors.len()), (5, 0), "{:?}", o.errors);
    assert!(o.seconds < 5.0);
    // The dropped answers cost time, so their tokens count for the speed.
    assert!(o.new_tokens >= 20, "{}", o.new_tokens);
}

#[test]
fn resuming_a_complete_run_needs_no_server() {
    let t = tiny(); // it has no llama-server, so starting one would fail
    let file = t.ctx.root.join("q.jsonl");
    let content = "{\"id\":\"q\",\"question\":\"Why?\"}\n";
    std::fs::write(&file, content).unwrap();
    let mut o = Options {
        problems_file: file,
        settings: Settings { samples: 1, ..Settings::default() },
        parallel: 2,
        format: Format::F32,
        gpus: vec![],
        max_time: None,
        resume: None,
    };
    let settings = plan(&t.ctx, "base", &o).unwrap().job.settings;
    let answer = common::answer("q", vec![1, 2], Stop::Finished);
    let run = common::answered(&t, &[answer], settings, 1, content);
    o.resume = Some(run.clone());
    let mut reserved = 0;
    let mut resume = || generate(&t.ctx, "base", &o, &mut |_, _| Ok(reserved += 1));
    let e = format!("{:#}", resume().err().unwrap());
    assert!(e.contains("nothing is missing"), "{e}");

    // Stopped between its last answer and the end: it can still be finished.
    let (record, dir) = zerograd::run::load(&t.ctx, &run).unwrap();
    assert!(record.finished.is_some());
    zerograd::run::reopen(&dir, record).unwrap();
    let (record, outcome) = resume().unwrap();
    assert!(record.finished.is_some() && record.outputs.contains_key("answers.jsonl"));
    assert_eq!((outcome.answers.len(), outcome.missing, reserved), (1, 0, 1));
}

#[test]
fn bad_problems_are_refused_with_their_line() {
    let good = r#"{"id":"a","question":"Why?"}"#;
    for bad in [r#"{"id":"a","question":"How?"}"#, r#"{"id":"b","question":" "}"#, r#"{"id":"b"}"#, "x"] {
        let e = format!("{:#}", parse_problems(&format!("{good}\n{bad}\n")).unwrap_err());
        assert!(e.contains("line 2"), "{bad}: {e}");
    }
    assert!(parse_problems("").is_err());
}

#[test]
fn a_cut_line_can_be_removed_while_the_file_is_open() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("answers.jsonl");
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap();
    file.write_all(b"whole\nhal").unwrap();
    zerograd::generate::cut_to(&path, 6).unwrap();
    file.write_all(b"next\n").unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "whole\nnext\n");
}

#[cfg(windows)]
#[test]
fn the_server_ends_with_its_job() {
    let mut child = std::process::Command::new("ping").args(["-n", "60", "127.0.0.1"]).stdout(std::process::Stdio::null()).spawn().unwrap();
    let job = zerograd::server::Job::holding(&child).unwrap();
    assert!(child.try_wait().unwrap().is_none());
    drop(job); // Windows does the same when zerograd is killed
    let begun = std::time::Instant::now();
    child.wait().unwrap();
    assert!(begun.elapsed().as_secs() < 10);
}
