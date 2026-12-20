//! The HTTP server end to end, on the tiny random fixture model: real sockets, real requests.
//! The model has random weights, so the text is meaningless; what is checked is the protocol and that the server
//! path gives exactly the tokens the engine gives when called directly.

use miniinfer::chat::Message;
use miniinfer::engine::{Engine, Params};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

const IM_START: u32 = 117;
const IM_END: u32 = 118;

/// A copy of the fixture with chat special tokens added to its tokenizer, plus a tokenizer_config.json.
fn model_dir() -> PathBuf {
    let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/f32_basic");
    let dir = std::env::temp_dir().join(format!("miniinfer_server_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["config.json", "model.safetensors"] {
        std::fs::copy(src.join(f), dir.join(f)).unwrap();
    }
    let mut tok: Value = serde_json::from_str(&std::fs::read_to_string(src.join("tokenizer.json")).unwrap()).unwrap();
    let special = |id: u32, content: &str| json!({"id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true});
    // The special tokens must already be words of the model's vocabulary, or the tokenizer gives them new ids
    // beyond the model's embedding table. So two unused words are renamed.
    let vocab = tok["model"]["vocab"].as_object_mut().unwrap();
    vocab.remove("w117");
    vocab.remove("w118");
    vocab.insert("<|im_start|>".into(), json!(IM_START));
    vocab.insert("<|im_end|>".into(), json!(IM_END));
    tok["added_tokens"] = json!([special(IM_START, "<|im_start|>"), special(IM_END, "<|im_end|>")]);
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"chat_template": "<|im_start|>{{ role }}"}"#).unwrap();
    dir
}

/// All tests share one engine (and so one KV cache), so they take turns; otherwise one test's request could
/// replace the cache contents between two requests of another test.
fn exclusive() -> std::sync::MutexGuard<'static, ()> {
    static L: std::sync::Mutex<()> = std::sync::Mutex::new(());
    L.lock().unwrap_or_else(|e| e.into_inner())
}

fn server() -> &'static (u16, Arc<Engine>) {
    static S: OnceLock<(u16, Arc<Engine>)> = OnceLock::new();
    S.get_or_init(|| {
        miniinfer::pool::init(2);
        let engine = Arc::new(Engine::load(&model_dir(), 64, false, None, Some("tiny".into())).unwrap());
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let e = engine.clone();
        std::thread::spawn(move || miniinfer::server::run(e, listener, miniinfer::server::Limits::default()).unwrap());
        (port, engine)
    })
}

/// One HTTP/1.1 request; returns (status, body text).
fn http(method: &str, path: &str, body: Option<&Value>) -> (u16, String) {
    let (port, _) = server();
    http_on(*port, method, path, body)
}

fn http_on(port: u16, method: &str, path: &str, body: Option<&Value>) -> (u16, String) {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let payload = body.map(|b| b.to_string()).unwrap_or_default();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    )
    .unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let status = raw.split_whitespace().nth(1).unwrap().parse().unwrap();
    let body = raw.split("\r\n\r\n").nth(1).unwrap_or("").to_string();
    (status, body)
}

fn chat(body: Value) -> (u16, Value) {
    let (st, b) = http("POST", "/v1/chat/completions", Some(&body));
    (st, serde_json::from_str(&b).unwrap_or_else(|_| panic!("not JSON: {b}")))
}

/// Server-sent events: the JSON payloads of every `data:` line, and whether `[DONE]` came last.
fn sse(body: Value) -> (Vec<Value>, bool) {
    let (st, b) = http("POST", "/v1/chat/completions", Some(&body));
    assert_eq!(st, 200, "{b}");
    let datas: Vec<&str> = b.lines().filter_map(|l| l.strip_prefix("data: ")).collect();
    let done = datas.last() == Some(&"[DONE]");
    let events = datas
        .iter()
        .filter(|d| **d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    (events, done)
}

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

#[test]
fn health_and_models() {
    let _turn = exclusive();
    let (st, b) = http("GET", "/health", None);
    assert_eq!((st, b.contains("ok")), (200, true));
    let (st, b) = http("GET", "/v1/models", None);
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(st, 200);
    assert_eq!(v["data"][0]["id"], "tiny");
}

#[test]
fn chat_completion_has_the_openai_shape_and_matches_the_engine() {
    let _turn = exclusive();
    let (st, v) = chat(json!({"messages": user("w1 w2 w3"), "temperature": 0, "max_tokens": 12}));
    assert_eq!(st, 200, "{v}");
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    let fr = v["choices"][0]["finish_reason"].as_str().unwrap();
    assert!(fr == "stop" || fr == "length");
    let u = &v["usage"];
    assert_eq!(
        u["total_tokens"].as_u64().unwrap(),
        u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap()
    );
    assert!(u["completion_tokens"].as_u64().unwrap() <= 12);

    // The same prompt straight through the engine must give the same text.
    let (_, engine) = server();
    let ids = engine
        .encode_chat(&[Message {
            role: "user".into(),
            content: "w1 w2 w3".into(),
        }])
        .unwrap();
    let direct = engine
        .generate(
            &ids,
            &Params {
                max_tokens: 12,
                temperature: 0.0,
                top_p: 1.0,
                seed: 1,
            },
            |_| true,
        )
        .unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], direct.text);
    assert_eq!(u["prompt_tokens"].as_u64().unwrap() as usize, ids.len());
    assert_eq!(u["completion_tokens"].as_u64().unwrap() as usize, direct.completion_tokens);
}

#[test]
fn streaming_deltas_add_up_to_the_non_streaming_answer() {
    let _turn = exclusive();
    let req = json!({"messages": user("w5 w6 w7 w8"), "temperature": 0, "max_tokens": 16});
    let (_, plain) = chat(req.clone());
    let want = plain["choices"][0]["message"]["content"].as_str().unwrap().to_string();
    assert!(
        plain["usage"]["completion_tokens"].as_u64().unwrap() > 0,
        "test needs a reply with tokens"
    );

    let mut sreq = req.clone();
    sreq["stream"] = json!(true);
    sreq["stream_options"] = json!({"include_usage": true});
    let (events, done) = sse(sreq);
    assert!(done, "stream must end with [DONE]");
    assert_eq!(events[0]["choices"][0]["delta"]["role"], "assistant");
    let text: String = events.iter().filter_map(|e| e["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(text, want);
    let finals: Vec<&Value> = events.iter().filter(|e| e["choices"][0]["finish_reason"].is_string()).collect();
    assert_eq!(finals.len(), 1);
    assert_eq!(finals[0]["choices"][0]["finish_reason"], plain["choices"][0]["finish_reason"]);
    let last = events.last().unwrap();
    assert_eq!(last["usage"]["completion_tokens"], plain["usage"]["completion_tokens"]);
    assert_eq!(last["choices"].as_array().unwrap().len(), 0);
}

#[test]
fn a_repeated_conversation_start_is_served_from_the_cache() {
    let _turn = exclusive();
    let first = chat(json!({"messages": user("w9 w10 w11 w12"), "temperature": 0, "max_tokens": 8})).1;
    let second = chat(json!({"messages": user("w9 w10 w11 w12"), "temperature": 0, "max_tokens": 8})).1;
    // Everything but the last prompt token is reused, and the answer does not change.
    let prompt = second["usage"]["prompt_tokens"].as_u64().unwrap();
    assert_eq!(second["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap(), prompt - 1);
    assert_eq!(first["choices"][0]["message"]["content"], second["choices"][0]["message"]["content"]);
    // A different start reuses nothing past the shared template prefix, and still works.
    let other = chat(json!({"messages": user("w50 w51"), "temperature": 0, "max_tokens": 4})).1;
    assert!(other["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() < other["usage"]["prompt_tokens"].as_u64().unwrap());
}

#[test]
fn bad_requests_get_a_json_error_and_do_not_break_the_server() {
    let _turn = exclusive();
    let cases = [
        json!({"messages": []}),
        json!({"messages": [{"role": "robot", "content": "hi"}]}),
        json!({"messages": user("hi"), "n": 2}),
        json!({"messages": user("hi"), "stop": ["x"]}),
        json!({"messages": user("hi"), "temperature": 9}),
        json!({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}),
        json!({"messages": user(&"w1 ".repeat(200))}), // longer than the 64-token context
    ];
    for c in cases {
        let (st, v) = chat(c.clone());
        assert_eq!(st, 400, "{c} -> {v}");
        assert!(v["error"]["message"].is_string(), "{v}");
    }
    let (st, _) = http("POST", "/v1/chat/completions", Some(&json!({"nope": 1})));
    assert!(st == 400 || st == 422);
    let (st, _) = chat(json!({"messages": user("w1"), "max_tokens": 2}));
    assert_eq!(st, 200, "server must still work after errors");
}

#[test]
fn concurrent_requests_are_all_answered() {
    let _turn = exclusive();
    let handles: Vec<_> = (0..6)
        .map(|i| {
            std::thread::spawn(move || {
                let (st, v) = chat(json!({"messages": user(&format!("w{} w{}", i + 1, i + 20)), "temperature": 0, "max_tokens": 6}));
                (st, v["choices"][0]["message"]["content"].is_string())
            })
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), (200, true));
    }
}

/// The prefix cache must never change an answer: a conversation that shares a start with the previous one must give
/// exactly what it gives when the cache holds something unrelated.
#[test]
fn prefix_cache_never_changes_the_answer() {
    let _turn = exclusive();
    let (_, engine) = server();
    let p = Params {
        max_tokens: 10,
        temperature: 0.0,
        top_p: 1.0,
        seed: 1,
    };
    let a: Vec<u32> = vec![5, 6, 7, 8, 9, 10, 11, 12];
    let b: Vec<u32> = vec![5, 6, 7, 8, 40, 41]; // shares four tokens with a, then differs
    let unrelated: Vec<u32> = vec![90, 91, 92];
    let run = |ids: &[u32]| engine.generate(ids, &p, |_| true).unwrap();

    run(&unrelated);
    let b_fresh = run(&b);
    assert_eq!(b_fresh.cached_tokens, 0);

    run(&a);
    let b_after_a = run(&b);
    assert_eq!(b_after_a.cached_tokens, 4, "should reuse exactly the shared start");
    assert_eq!(b_after_a.text, b_fresh.text);
    assert_eq!(b_after_a.completion_tokens, b_fresh.completion_tokens);

    // A prompt that is a strict prefix of what is cached, and one that is identical to it.
    let a_fresh = {
        run(&unrelated);
        run(&a)
    };
    let a_again = run(&a);
    assert_eq!(a_again.text, a_fresh.text);
    let a_short = run(&a[..5]);
    run(&unrelated);
    assert_eq!(a_short.text, run(&a[..5]).text);
}

fn limited_server(limits: miniinfer::server::Limits) -> u16 {
    let (_, engine) = server();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let e = engine.clone();
    std::thread::spawn(move || miniinfer::server::run(e, listener, limits).unwrap());
    port
}

#[test]
fn chat_page_is_served() {
    let _turn = exclusive();
    let (st, body) = http("GET", "/", None);
    assert_eq!(st, 200);
    assert!(body.contains("<title>miniinfer") && body.contains("/v1/chat/completions"));
}

#[test]
fn reply_length_is_capped_by_the_server() {
    let _turn = exclusive();
    let port = limited_server(miniinfer::server::Limits {
        max_in_flight: 4,
        max_reply_tokens: 3,
    });
    let body = json!({"messages": user("w1 w2 w3"), "temperature": 0, "max_tokens": 50});
    let (st, b) = http_on(port, "POST", "/v1/chat/completions", Some(&body));
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(st, 200);
    assert!(v["usage"]["completion_tokens"].as_u64().unwrap() <= 3, "{v}");
}

#[test]
fn a_full_server_answers_503_with_retry_after_and_recovers() {
    let _turn = exclusive();
    // No room at all: every generation request is refused at once, other endpoints still work.
    let port = limited_server(miniinfer::server::Limits {
        max_in_flight: 0,
        max_reply_tokens: 16,
    });
    let body = json!({"messages": user("w1"), "max_tokens": 2});
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let payload = body.to_string();
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    )
    .unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    assert!(raw.starts_with("HTTP/1.1 503"), "{raw}");
    assert!(raw.to_ascii_lowercase().contains("retry-after: 5"), "{raw}");
    assert_eq!(http_on(port, "GET", "/health", None).0, 200);

    // Room for one: sequential requests all pass, which shows the slot is released after every request,
    // including streamed ones.
    let port = limited_server(miniinfer::server::Limits {
        max_in_flight: 1,
        max_reply_tokens: 16,
    });
    for stream in [false, true, false, true, false] {
        let b = json!({"messages": user("w1 w2"), "max_tokens": 3, "temperature": 0, "stream": stream});
        assert_eq!(http_on(port, "POST", "/v1/chat/completions", Some(&b)).0, 200);
    }
}
