//! OpenAI-compatible HTTP server: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (with SSE streaming).

use crate::chat::Message;
use crate::engine::{Engine, Params};
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_stream::wrappers::UnboundedReceiverStream;

/// Limits that keep a public demo usable. `max_in_flight` counts the request being generated plus those waiting;
/// beyond it new requests get a 503 at once instead of queueing for minutes.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub max_in_flight: usize,
    pub max_reply_tokens: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            max_in_flight: 64,
            max_reply_tokens: 4096,
        }
    }
}

#[derive(Clone)]
struct App {
    engine: Arc<Engine>,
    limits: Limits,
    in_flight: Arc<AtomicUsize>,
}

/// Holds one place in the queue; the place is freed when this is dropped, however the request ends.
struct Slot(Arc<AtomicUsize>);

impl Slot {
    fn take(app: &App) -> Option<Slot> {
        let n = app.in_flight.fetch_add(1, Ordering::SeqCst);
        if n >= app.limits.max_in_flight {
            app.in_flight.fetch_sub(1, Ordering::SeqCst);
            None
        } else {
            Some(Slot(app.in_flight.clone()))
        }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

const UI: &str = include_str!("ui.html");

async fn index() -> impl IntoResponse {
    ([(axum::http::header::CONTENT_TYPE, "text/html; charset=utf-8")], UI)
}

static REQUESTS: AtomicU64 = AtomicU64::new(0);

#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<WireMessage>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    seed: Option<u64>,
    n: Option<usize>,
    stop: Option<Value>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
}

#[derive(Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Deserialize)]
struct WireMessage {
    role: String,
    content: Value,
}

fn error(status: StatusCode, message: impl Into<String>) -> Response {
    let kind = if status.is_client_error() {
        "invalid_request_error"
    } else {
        "server_error"
    };
    (
        status,
        Json(json!({"error": {"message": message.into(), "type": kind, "code": status.as_u16()}})),
    )
        .into_response()
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// `content` is a string, or a list of parts where text parts have `{"type":"text","text":...}`.
fn content_text(v: &Value) -> Result<String, String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                match (p.get("type").and_then(Value::as_str), p.get("text").and_then(Value::as_str)) {
                    (Some("text"), Some(t)) => out.push_str(t),
                    _ => return Err("only text content parts are supported".into()),
                }
            }
            Ok(out)
        }
        _ => Err("message content must be a string or a list of text parts".into()),
    }
}

async fn health() -> Json<Value> {
    Json(json!({"status": "ok"}))
}

async fn models(State(app): State<App>) -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": app.engine.name, "object": "model", "created": 0, "owned_by": "miniinfer"}]}))
}

async fn chat(State(app): State<App>, Json(req): Json<ChatRequest>) -> Response {
    // Validate before touching the model, so a bad request costs nothing.
    if req.messages.is_empty() {
        return error(StatusCode::BAD_REQUEST, "messages must not be empty");
    }
    if req.n.unwrap_or(1) != 1 {
        return error(StatusCode::BAD_REQUEST, "only n = 1 is supported");
    }
    match &req.stop {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if s.is_empty() => {}
        Some(Value::Array(a)) if a.is_empty() => {}
        Some(_) => return error(StatusCode::BAD_REQUEST, "stop sequences are not supported yet"),
    }
    let temperature = req.temperature.unwrap_or(1.0);
    let top_p = req.top_p.unwrap_or(1.0);
    if !(0.0..=2.0).contains(&temperature) || !(top_p > 0.0 && top_p <= 1.0) {
        return error(StatusCode::BAD_REQUEST, "temperature must be in [0, 2] and top_p in (0, 1]");
    }
    let mut messages = vec![];
    for m in &req.messages {
        if !matches!(m.role.as_str(), "system" | "user" | "assistant") {
            return error(StatusCode::BAD_REQUEST, format!("unsupported role '{}'", m.role));
        }
        match content_text(&m.content) {
            Ok(content) => messages.push(Message {
                role: m.role.clone(),
                content,
            }),
            Err(e) => return error(StatusCode::BAD_REQUEST, e),
        }
    }
    let slot = match Slot::take(&app) {
        Some(s) => s,
        None => {
            let mut r = error(StatusCode::SERVICE_UNAVAILABLE, "the server is busy, try again in a few seconds");
            r.headers_mut()
                .insert(axum::http::header::RETRY_AFTER, axum::http::HeaderValue::from_static("5"));
            return r;
        }
    };
    let engine = app.engine.clone();
    let prompt = match engine.encode_chat(&messages) {
        Ok(p) => p,
        Err(e) => return error(StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    if prompt.len() >= engine.ctx {
        return error(
            StatusCode::BAD_REQUEST,
            format!("this conversation is {} tokens but the context window is {}", prompt.len(), engine.ctx),
        );
    }
    let room = engine.ctx - prompt.len();
    let params = Params {
        max_tokens: req
            .max_tokens
            .or(req.max_completion_tokens)
            .unwrap_or(256)
            .min(room)
            .min(app.limits.max_reply_tokens),
        temperature,
        top_p,
        seed: req.seed.unwrap_or(1),
    };
    let id = format!("chatcmpl-{}-{}", now(), REQUESTS.fetch_add(1, Ordering::Relaxed));
    let created = now();
    let model_name = engine.name.clone();

    if !req.stream {
        let run = tokio::task::spawn_blocking(move || {
            let _slot = slot;
            engine.generate(&prompt, &params, |_| true)
        })
        .await;
        return match run {
            Ok(Ok(o)) => Json(json!({
                "id": id, "object": "chat.completion", "created": created, "model": model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": o.text}, "finish_reason": o.finish_reason}],
                "usage": usage(&o),
            }))
            .into_response(),
            Ok(Err(e)) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
            Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, format!("generation task failed: {e}")),
        };
    }

    // Streaming: generation runs on a blocking thread and sends each piece through a channel. If the client
    // disconnects, the receiver is dropped, the next send fails, and generation stops.
    let include_usage = req.stream_options.map(|o| o.include_usage).unwrap_or(false);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    let (id2, model2) = (id.clone(), model_name.clone());
    let chunk = move |delta: Value, finish: Option<&str>| -> Value {
        json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_name,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
    };
    tokio::task::spawn_blocking(move || {
        let _slot = slot;
        let send = |v: Value| tx.send(Ok(Event::default().data(v.to_string()))).is_ok();
        if !send(chunk(json!({"role": "assistant", "content": ""}), None)) {
            return;
        }
        let result = engine.generate(&prompt, &params, |piece| send(chunk(json!({"content": piece}), None)));
        match result {
            Ok(o) => {
                send(chunk(json!({}), Some(o.finish_reason)));
                if include_usage {
                    send(json!({"id": id2, "object": "chat.completion.chunk", "created": created, "model": model2,
                                "choices": [], "usage": usage(&o)}));
                }
            }
            Err(e) => {
                send(json!({"error": {"message": e, "type": "server_error"}}));
            }
        }
        let _ = tx.send(Ok(Event::default().data("[DONE]")));
    });
    Sse::new(UnboundedReceiverStream::new(rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn usage(o: &crate::engine::Outcome) -> Value {
    json!({
        "prompt_tokens": o.prompt_tokens,
        "completion_tokens": o.completion_tokens,
        "total_tokens": o.prompt_tokens + o.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": o.cached_tokens},
    })
}

pub fn router(engine: Arc<Engine>, limits: Limits) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .layer(DefaultBodyLimit::max(4 * 1024 * 1024))
        .with_state(App {
            engine,
            limits,
            in_flight: Arc::new(AtomicUsize::new(0)),
        })
}

/// Serves until the process ends. Blocks the calling thread.
pub fn run(engine: Arc<Engine>, listener: std::net::TcpListener, limits: Limits) -> Result<(), String> {
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::from_std(listener).map_err(|e| e.to_string())?;
        axum::serve(listener, router(engine, limits)).await.map_err(|e| e.to_string())
    })
}
