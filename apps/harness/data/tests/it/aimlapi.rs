//! An AI/ML API turn over real HTTP against local servers: the key goes to
//! AI/ML API's base as a bearer token with nothing of OpenRouter's, the
//! model id loses its `aimlapi:` prefix, and the key reaches no other host,
//! neither through a redirect nor through another provider's route.

use exact_plan::Value;
use exact_runner::DataSource;
use harness_data::shapes::{Ack, ContractValue, Session};
use harness_data::{Harness, Options};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const KEY: &str = "aiml-TESTONLY-0123456789abcdef";

const REPLY: &str = concat!(
    "data: {\"id\":\"c-1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello.\"},\"finish_reason\":null}]}\n\n",
    "data: {\"id\":\"c-1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
    "data: [DONE]\n\n",
);

/// What a server saw: each request's head and body.
type Seen = Arc<Mutex<Vec<(String, String)>>>;

/// Serve on `listener`, recording requests; `redirect` answers each with
/// a 307 to it instead of a stream.
fn serve(listener: TcpListener, seen: Seen, redirect: Option<String>) {
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { return };
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let (mut length, mut head) = (0, String::new());
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                break;
            }
            if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                length = v.trim().parse().unwrap();
            }
            head.push_str(&line);
        }
        let mut body = vec![0; length];
        let _ = reader.read_exact(&mut body);
        seen.lock()
            .unwrap()
            .push((head, String::from_utf8_lossy(&body).into_owned()));
        let reply = match &redirect {
            Some(to) => format!(
                "HTTP/1.1 307 Temporary Redirect\r\nlocation: {to}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            ),
            None => format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n{REPLY}"
            ),
        };
        let _ = stream.write_all(reply.as_bytes());
        let _ = stream.flush();
    }
}

/// A recording server: its address and what it saw.
fn server(redirect: Option<String>) -> (String, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = format!("http://{}", listener.local_addr().unwrap());
    let seen: Seen = Arc::default();
    let server = seen.clone();
    std::thread::spawn(move || serve(listener, server, redirect));
    (addr, seen)
}

fn harness(aimlapi_base: String, openrouter_base: String) -> Harness {
    Harness::with_options(Options {
        config_dir: None,
        openrouter_base,
        aimlapi_base,
        network: false,
    })
}

fn session(h: &mut Harness) -> Session {
    Session::from_value(&h.query("session", &[]).unwrap()).expect("a Session")
}

fn ack(h: &mut Harness, source: &str, args: &[&str]) -> bool {
    let args: Vec<Value> = args.iter().map(|a| Value::str(a)).collect();
    Ack::from_value(&h.query(source, &args).unwrap())
        .expect("an Ack")
        .ok
}

fn idle(h: &mut Harness) -> Session {
    let start = Instant::now();
    loop {
        let s = session(h);
        if !s.busy {
            return s;
        }
        assert!(start.elapsed() < Duration::from_secs(20), "never idle");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn carries_key(head: &str) -> bool {
    head.to_ascii_lowercase().contains("authorization") || head.contains(KEY)
}

#[test]
fn the_default_base_is_aimlapi() {
    assert_eq!(
        Options::default().aimlapi_base,
        "https://api.aimlapi.com/v1"
    );
}

#[test]
fn an_aimlapi_turn_end_to_end() {
    let (addr, seen) = server(None);
    let mut h = harness(format!("{addr}/v1"), "http://127.0.0.1:9".into());
    assert!(ack(&mut h, "setModel", &["mock"]));
    assert!(ack(&mut h, "setKey", &["aimlapi", KEY]));
    let s = session(&mut h);
    assert_eq!(s.model, "aimlapi:anthropic/claude-sonnet-5.5");
    assert_eq!(s.provider, "aimlapi");
    let picker: Vec<&str> = s
        .models
        .iter()
        .filter(|m| m.provider == "aimlapi" && m.available)
        .map(|m| m.label.as_str())
        .collect();
    assert!(picker.contains(&"AI/ML API: GPT-5.5"), "{picker:?}");

    assert!(ack(&mut h, "submit", &["hi"]));
    let s = idle(&mut h);
    let kinds: Vec<&str> = s.entries.iter().map(|e| e.kind.as_str()).collect();
    assert_eq!(kinds, ["banner", "user", "assistant"]);

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    let (head, body) = &seen[0];
    assert!(head.starts_with("POST /v1/chat/completions "), "{head}");
    let head = head.to_ascii_lowercase();
    assert!(head.contains(&format!(
        "authorization: bearer {}",
        KEY.to_ascii_lowercase()
    )));
    assert!(!head.contains("http-referer") && !head.contains("x-title"));
    let body: serde_json::Value = serde_json::from_str(body).unwrap();
    assert_eq!(body["model"], "anthropic/claude-sonnet-5.5");
    assert_eq!(body["stream"], true);
    assert_eq!(body["tools"][0]["type"], "function");
    assert!(body.get("usage").is_none());
}

#[test]
fn a_redirect_does_not_carry_the_key_to_another_host() {
    let (elsewhere, other) = server(None);
    let (addr, seen) = server(Some(format!("{elsewhere}/v1/chat/completions")));
    let mut h = harness(format!("{addr}/v1"), "http://127.0.0.1:9".into());
    assert!(ack(&mut h, "setKey", &["aimlapi", KEY]));
    assert!(ack(&mut h, "setModel", &["aimlapi:openai/gpt-5-5"]));
    assert!(ack(&mut h, "submit", &["hi"]));
    let s = idle(&mut h);
    assert!(!format!("{s:?}").contains(KEY));
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert!(carries_key(&seen[0].0));
    // A redirected POST is not followed: the turn fails and the other
    // host hears nothing, let alone the key.
    let last = s.entries.last().unwrap();
    assert_eq!(last.kind, "error");
    assert!(format!("{last:?}").contains("redirect failed"), "{last:?}");
    for (head, body) in other.lock().unwrap().iter() {
        assert!(!carries_key(head), "{head}");
        assert!(!body.contains(KEY));
    }
}

#[test]
fn the_key_does_not_go_to_another_provider() {
    let (aiml, aiml_seen) = server(None);
    let (openrouter, openrouter_seen) = server(None);
    let mut h = harness(format!("{aiml}/v1"), format!("{openrouter}/api/v1"));
    assert!(ack(&mut h, "setKey", &["aimlapi", KEY]));
    assert!(ack(
        &mut h,
        "setKey",
        &["openrouter", "sk-or-v1-TESTONLY-other"]
    ));
    assert!(ack(&mut h, "setModel", &["openrouter:openrouter/auto"]));
    assert!(ack(&mut h, "submit", &["hi"]));
    idle(&mut h);
    assert!(aiml_seen.lock().unwrap().is_empty());
    let seen = openrouter_seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert!(!seen[0].0.contains(KEY) && !seen[0].1.contains(KEY));
}
