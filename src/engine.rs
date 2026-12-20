//! A loaded model that can serve many requests, one at a time.
//!
//! The engine owns one KV cache. After a request it remembers which token ids that cache holds, so the next request
//! that starts with the same tokens (the usual case in a chat, where every turn repeats the earlier turns) skips
//! recomputing them. This is a single-sequence prefix cache, not paged attention and not batching.

use crate::chat::Template;
use crate::config::{ids_from, Config};
use crate::model::{KvCache, Model, State};
use crate::sampler::Sampler;
use crate::tokenizer::Tok;
use crate::weights::Weights;
use std::path::Path;
use std::sync::Mutex;

pub struct Params {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
}

#[derive(Debug)]
pub struct Outcome {
    pub text: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    /// "stop" when the model ended its turn, "length" when a limit was hit
    pub finish_reason: &'static str,
}

struct Session {
    cache: KvCache,
    state: State,
    /// token ids whose keys and values are in `cache`, positions 0..len
    cached: Vec<u32>,
}

pub struct Engine {
    model: Model<'static>,
    pub tok: Tok,
    pub template: Template,
    stop_ids: Vec<u32>,
    pub ctx: usize,
    pub name: String,
    session: Mutex<Session>,
}

impl Engine {
    /// `quantize` turns on int8 weights. `template` overrides the format found in `tokenizer_config.json`.
    pub fn load(dir: &Path, ctx: usize, quantize: bool, template: Option<Template>, name: Option<String>) -> Result<Engine, String> {
        let cfg = Config::load(dir)?;
        let mut eos = cfg.eos_ids();
        if let Ok(t) = std::fs::read_to_string(dir.join("generation_config.json")) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&t) {
                eos.extend(ids_from(v.get("eos_token_id")));
            }
        }
        let ctx = ctx.min(cfg.max_position_embeddings.unwrap_or(ctx));
        let mut weights = Weights::open(dir)?;
        if quantize {
            weights.quantize_q8(crate::pool::global());
        }
        // The server lives as long as the process, so the weights are leaked to get a 'static borrow.
        let weights: &'static Weights = Box::leak(Box::new(weights));
        let model = Model::new(cfg, weights)?;
        let tok = Tok::from_dir(dir)?;

        let template = match template {
            Some(t) => t,
            None => {
                let text = std::fs::read_to_string(dir.join("tokenizer_config.json"))
                    .map_err(|_| "no tokenizer_config.json next to the model; pass --chat-template chatml|llama3".to_string())?;
                Template::detect(&text).ok_or_else(|| "unrecognized chat_template; pass --chat-template chatml|llama3".to_string())?
            }
        };
        let mut stop_ids = eos;
        for t in template.stop_tokens() {
            if let Some(id) = tok.token_to_id(t) {
                stop_ids.push(id);
            }
        }
        stop_ids.sort_unstable();
        stop_ids.dedup();

        let session = Session {
            cache: KvCache::new(&model, ctx),
            state: State::new(&model, ctx),
            cached: vec![],
        };
        let name = name.unwrap_or_else(|| {
            dir.canonicalize()
                .ok()
                .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
                .unwrap_or_else(|| "miniinfer".into())
        });
        Ok(Engine {
            model,
            tok,
            template,
            stop_ids,
            ctx,
            name,
            session: Mutex::new(session),
        })
    }

    /// Prompt text for a chat, as token ids. The special tokens in the text (like `<|im_start|>`) are recognized.
    pub fn encode_chat(&self, messages: &[crate::chat::Message]) -> Result<Vec<u32>, String> {
        self.tok.encode_raw(&self.template.render(messages))
    }

    /// Runs one request. Requests are handled one at a time: this call waits if another one is running.
    /// `on_text` receives each new piece of text as soon as it is final; return `false` from it to stop early
    /// (for example when the client has disconnected).
    pub fn generate(&self, prompt: &[u32], p: &Params, mut on_text: impl FnMut(&str) -> bool) -> Result<Outcome, String> {
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }
        if prompt.len() >= self.ctx {
            return Err(format!("prompt has {} tokens but the context is {}", prompt.len(), self.ctx));
        }
        let mut guard = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let s = &mut *guard;

        // Reuse the cached keys and values for the longest shared start. The last prompt token is always recomputed,
        // because its logits are needed to pick the first new token.
        let shared = s.cached.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        let start = shared.min(prompt.len() - 1);
        s.cached.truncate(start);
        for (i, &t) in prompt.iter().enumerate().skip(start) {
            self.model.forward(t, i, &mut s.cache, &mut s.state);
            s.cached.push(t);
        }

        let mut sampler = Sampler::new(p.temperature, p.top_p, p.seed);
        let mut pos = prompt.len();
        let mut gen: Vec<u32> = vec![];
        let mut emitted = 0usize; // bytes of decoded text already passed to on_text
        let mut finish = "length";
        let mut aborted = false;
        while gen.len() < p.max_tokens && pos < self.ctx {
            let next = sampler.sample(&mut s.state.logits);
            if self.stop_ids.contains(&next) {
                finish = "stop";
                break;
            }
            gen.push(next);
            self.model.forward(next, pos, &mut s.cache, &mut s.state);
            s.cached.push(next);
            pos += 1;

            // A token can be half a UTF-8 character; wait until the decoded text no longer ends in U+FFFD.
            let text = self.tok.decode(&gen);
            if !text.ends_with('\u{FFFD}') && text.len() > emitted && text.is_char_boundary(emitted) {
                if !on_text(&text[emitted..]) {
                    aborted = true;
                    break;
                }
                emitted = text.len();
            }
        }
        let text = self.tok.decode(&gen);
        if !aborted && text.len() > emitted && text.is_char_boundary(emitted) {
            on_text(&text[emitted..]);
        }
        // The last sampled token was not fed through the model when we stopped on a stop token, which is fine:
        // `cached` only lists tokens whose keys and values are in the cache.
        Ok(Outcome {
            text,
            prompt_tokens: prompt.len(),
            cached_tokens: start,
            completion_tokens: gen.len(),
            finish_reason: finish,
        })
    }
}
