use clap::{Parser, Subcommand, ValueEnum};
use miniinfer::config::{ids_from, Config};
use miniinfer::kernels::{matvec, matvec_naive_f32, matvec_simd_f32};
use miniinfer::model::{KvCache, Model, State};
use miniinfer::sampler::Sampler;
use miniinfer::weights::{Data, Mat, Weights};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "miniinfer", about = "A small LLM inference engine in Rust")]
struct Cli {
    /// Worker threads for matrix products (default: half the logical CPUs, at most 8)
    #[arg(long, global = true)]
    threads: Option<usize>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Quant {
    /// keep the stored precision (bf16 or f32)
    None,
    /// int8 weights, one scale per 32 values
    Q8,
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate text from a prompt with a local Hugging Face model folder.
    Generate {
        /// Folder with config.json, model.safetensors and tokenizer.json
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "Once upon a time")]
        prompt: String,
        /// Skip the tokenizer and give token ids directly, for example "1,15,99"
        #[arg(long)]
        ids: Option<String>,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        /// 0 means greedy
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Maximum prompt + generated tokens. The KV cache is sized from this.
        #[arg(long, default_value_t = 2048)]
        ctx: usize,
        /// Print where the time of each decoded token goes
        #[arg(long)]
        profile: bool,
        /// Quantize weights when loading
        #[arg(long, value_enum, default_value = "none")]
        quant: Quant,
    },
    /// Run a prompt through the model and write the logits at every position to a JSON file
    /// (used by tools/compare_hf.py to check the engine against Hugging Face transformers).
    Logits {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        prompt: Option<String>,
        /// Token ids instead of a prompt, for example "1,15,99"
        #[arg(long)]
        ids: Option<String>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, value_enum, default_value = "none")]
        quant: Quant,
    },
    /// Start an OpenAI-compatible HTTP server (chat completions, with streaming).
    Serve {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// Maximum conversation length in tokens (prompt + reply)
        #[arg(long, default_value_t = 2048)]
        ctx: usize,
        #[arg(long, value_enum, default_value = "none")]
        quant: Quant,
        /// chatml or llama3; by default it is detected from tokenizer_config.json
        #[arg(long)]
        chat_template: Option<String>,
        /// Name reported by /v1/models (default: the model folder's name)
        #[arg(long)]
        model_name: Option<String>,
        /// Requests being generated plus waiting; more get a 503 right away
        #[arg(long, default_value_t = 8)]
        max_in_flight: usize,
        /// Upper limit for max_tokens in any request
        #[arg(long, default_value_t = 512)]
        max_reply_tokens: usize,
    },
    /// Print the token ids of a chat (messages JSON file) after applying the chat template, as a JSON list.
    /// tools/check_template.py compares this with Hugging Face's `apply_chat_template`.
    ChatIds {
        #[arg(long)]
        model: PathBuf,
        /// JSON file: [{"role": "user", "content": "..."}, ...]
        #[arg(long)]
        messages: PathBuf,
        #[arg(long)]
        chat_template: Option<String>,
        /// Write the ids here instead of printing them
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Time three matrix-vector kernels on the same data.
    BenchKernel {
        #[arg(long, default_value_t = 2048)]
        rows: usize,
        #[arg(long, default_value_t = 2048)]
        cols: usize,
        #[arg(long, default_value_t = 200)]
        reps: usize,
    },
}

fn mb(b: usize) -> f64 {
    b as f64 / 1048576.0
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let cli = Cli::parse();
    if let Some(n) = cli.threads {
        miniinfer::pool::init(n.max(1));
    }
    match cli.cmd {
        Cmd::Generate {
            model,
            prompt,
            ids,
            max_tokens,
            temperature,
            top_p,
            seed,
            ctx,
            profile,
            quant,
        } => generate(model, prompt, ids, max_tokens, temperature, top_p, seed, ctx, quant, profile),
        Cmd::Logits {
            model,
            prompt,
            ids,
            out,
            quant,
        } => dump_logits(model, prompt, ids, out, quant),
        Cmd::Serve {
            model,
            addr,
            ctx,
            quant,
            chat_template,
            model_name,
            max_in_flight,
            max_reply_tokens,
        } => serve(
            model,
            addr,
            ctx,
            quant,
            chat_template,
            model_name,
            miniinfer::server::Limits {
                max_in_flight,
                max_reply_tokens,
            },
        ),
        Cmd::ChatIds {
            model,
            messages,
            chat_template,
            out,
        } => chat_ids(model, messages, chat_template, out),
        Cmd::BenchKernel { rows, cols, reps } => {
            bench_kernel(rows, cols, reps);
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn generate(
    dir: PathBuf,
    prompt: String,
    ids: Option<String>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    seed: u64,
    ctx: usize,
    quant: Quant,
    profile: bool,
) -> Result<(), String> {
    let t0 = Instant::now();
    let cfg = Config::load(&dir)?;
    let mut eos = cfg.eos_ids();
    if let Ok(t) = std::fs::read_to_string(dir.join("generation_config.json")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&t) {
            eos.extend(ids_from(v.get("eos_token_id")));
        }
    }
    let ctx = ctx.min(cfg.max_position_embeddings.unwrap_or(ctx));
    let mut weights = Weights::open(&dir)?;
    if quant == Quant::Q8 {
        let tq = Instant::now();
        let (n, before, after) = weights.quantize_q8(miniinfer::pool::global());
        eprintln!(
            "quantized {n} matrices to int8 in {:.0} ms: {:.0} MB -> {:.0} MB",
            tq.elapsed().as_secs_f64() * 1000.0,
            mb(before),
            mb(after)
        );
    }
    let model = Model::new(cfg, &weights)?;
    let mut cache = KvCache::new(&model, ctx);
    let mut state = State::new(&model, ctx);
    let load = t0.elapsed();
    eprintln!(
        "threads: {} | int8 kernel (used with --quant q8): {}",
        miniinfer::pool::threads(),
        miniinfer::kernels::q8_kernel_name()
    );
    eprintln!(
        "loaded in {:.0} ms | weights mapped {:.0} MB | resident after load {:.0} MB | kv cache {:.0} MB",
        load.as_secs_f64() * 1000.0,
        mb(weights.mapped_bytes()),
        mb(miniinfer::resident_bytes().unwrap_or(0)),
        mb(cache.bytes())
    );

    #[cfg(feature = "tokenizer")]
    let tok = if ids.is_none() {
        Some(miniinfer::tokenizer::Tok::from_dir(&dir)?)
    } else {
        None
    };
    let prompt_ids: Vec<u32> = match &ids {
        Some(s) => s
            .split(',')
            .map(|x| x.trim().parse::<u32>().map_err(|e| format!("bad id '{x}': {e}")))
            .collect::<Result<_, _>>()?,
        None => {
            #[cfg(feature = "tokenizer")]
            {
                tok.as_ref().unwrap().encode(&prompt)?
            }
            #[cfg(not(feature = "tokenizer"))]
            {
                let _ = &prompt;
                return Err("built without the tokenizer feature; pass --ids".into());
            }
        }
    };
    if prompt_ids.is_empty() {
        return Err("empty prompt".into());
    }
    if prompt_ids.len() >= ctx {
        return Err(format!("prompt has {} tokens but the context is {ctx}", prompt_ids.len()));
    }

    let mut sampler = Sampler::new(temperature, top_p, seed);
    let mut out_ids: Vec<u32> = vec![];
    let mut printed = String::new();

    // Prefill: feed the prompt one token at a time through the same cached path.
    let tp = Instant::now();
    let mut pos = 0;
    for &t in &prompt_ids {
        model.forward(t, pos, &mut cache, &mut state);
        pos += 1;
    }
    let prefill = tp.elapsed();

    if ids.is_none() {
        print!("{prompt}");
    }
    state.profile = profile;
    state.prof = [0; 7];
    let td = Instant::now();
    let mut generated = 0;
    while generated < max_tokens && pos < ctx {
        let next = sampler.sample(&mut state.logits);
        if eos.contains(&next) {
            break;
        }
        out_ids.push(next);
        generated += 1;
        #[cfg(feature = "tokenizer")]
        if let Some(tok) = &tok {
            let text = tok.decode(&out_ids);
            if !text.ends_with('\u{FFFD}') && text.len() >= printed.len() && text.starts_with(&printed) {
                print!("{}", &text[printed.len()..]);
                printed = text;
                std::io::stdout().flush().ok();
            }
        }
        if ids.is_some() {
            print!("{next} ");
            std::io::stdout().flush().ok();
        }
        model.forward(next, pos, &mut cache, &mut state);
        pos += 1;
    }
    let _ = &printed;
    println!();
    let dec = td.elapsed();
    eprintln!(
        "prefill {} tokens: {:.1} tok/s | decode {} tokens: {:.1} tok/s | resident {:.0} MB",
        prompt_ids.len(),
        prompt_ids.len() as f64 / prefill.as_secs_f64(),
        generated,
        generated as f64 / dec.as_secs_f64().max(1e-9),
        mb(miniinfer::resident_bytes().unwrap_or(0))
    );
    if profile && generated > 0 {
        let total: u64 = state.prof.iter().sum();
        eprintln!("time per decoded token (ms), {} threads:", miniinfer::pool::threads());
        for (name, ns) in miniinfer::model::PROFILE_NAMES.iter().zip(state.prof) {
            eprintln!(
                "  {name:<24} {:>7.3}  {:>4.1}%",
                ns as f64 / generated as f64 / 1e6,
                ns as f64 / total as f64 * 100.0
            );
        }
        eprintln!("  {:<24} {:>7.3}", "total (forward only)", total as f64 / generated as f64 / 1e6);
    }
    Ok(())
}

fn serve(
    dir: PathBuf,
    addr: String,
    ctx: usize,
    quant: Quant,
    template: Option<String>,
    name: Option<String>,
    limits: miniinfer::server::Limits,
) -> Result<(), String> {
    use miniinfer::chat::Template;
    let template = match template {
        Some(t) => Some(Template::parse(&t).ok_or_else(|| format!("unknown chat template '{t}' (use chatml or llama3)"))?),
        None => None,
    };
    let t0 = Instant::now();
    let engine = miniinfer::engine::Engine::load(&dir, ctx, quant == Quant::Q8, template, name)?;
    let listener = std::net::TcpListener::bind(&addr).map_err(|e| format!("cannot listen on {addr}: {e}"))?;
    eprintln!(
        "loaded '{}' in {:.0} ms | chat template: {} | context: {} tokens | threads: {}{}",
        engine.name,
        t0.elapsed().as_secs_f64() * 1000.0,
        engine.template.name(),
        engine.ctx,
        miniinfer::pool::threads(),
        if quant == Quant::Q8 {
            format!(" | int8 kernel: {}", miniinfer::kernels::q8_kernel_name())
        } else {
            String::new()
        }
    );
    eprintln!(
        "limits: {} requests in flight, replies capped at {} tokens",
        limits.max_in_flight, limits.max_reply_tokens
    );
    eprintln!("listening on http://{addr}  (chat page at /, POST /v1/chat/completions, GET /v1/models, GET /health)");
    miniinfer::server::run(std::sync::Arc::new(engine), listener, limits)
}

fn chat_ids(dir: PathBuf, messages: PathBuf, template: Option<String>, out: Option<PathBuf>) -> Result<(), String> {
    use miniinfer::chat::{Message, Template};
    let template = match template {
        Some(t) => Template::parse(&t).ok_or_else(|| format!("unknown chat template '{t}'"))?,
        None => {
            let text = std::fs::read_to_string(dir.join("tokenizer_config.json")).map_err(|e| format!("tokenizer_config.json: {e}"))?;
            Template::detect(&text).ok_or("unrecognized chat_template")?
        }
    };
    #[derive(serde::Deserialize)]
    struct M {
        role: String,
        content: String,
    }
    let raw = std::fs::read_to_string(&messages).map_err(|e| format!("{}: {e}", messages.display()))?;
    let ms: Vec<M> = serde_json::from_str(&raw).map_err(|e| format!("bad messages file: {e}"))?;
    let ms: Vec<Message> = ms
        .into_iter()
        .map(|m| Message {
            role: m.role,
            content: m.content,
        })
        .collect();
    let tok = miniinfer::tokenizer::Tok::from_dir(&dir)?;
    let ids = tok.encode_raw(&template.render(&ms))?;
    let json = serde_json::to_string(&ids).map_err(|e| e.to_string())?;
    match out {
        Some(p) => std::fs::write(&p, json).map_err(|e| format!("{}: {e}", p.display())),
        None => {
            println!("{json}");
            Ok(())
        }
    }
}

fn parse_ids(s: &str) -> Result<Vec<u32>, String> {
    s.split(',')
        .map(|x| x.trim().parse::<u32>().map_err(|e| format!("bad id '{x}': {e}")))
        .collect()
}

#[derive(serde::Serialize)]
struct LogitsDump {
    prompt: Option<String>,
    ids: Vec<u32>,
    quant: String,
    int8_kernel: Option<String>,
    logits: Vec<Vec<f32>>,
}

fn dump_logits(dir: PathBuf, prompt: Option<String>, ids: Option<String>, out: PathBuf, quant: Quant) -> Result<(), String> {
    let cfg = Config::load(&dir)?;
    let mut weights = Weights::open(&dir)?;
    if quant == Quant::Q8 {
        weights.quantize_q8(miniinfer::pool::global());
    }
    let ids: Vec<u32> = match (&ids, &prompt) {
        (Some(s), _) => parse_ids(s)?,
        (None, Some(p)) => {
            #[cfg(feature = "tokenizer")]
            {
                miniinfer::tokenizer::Tok::from_dir(&dir)?.encode(p)?
            }
            #[cfg(not(feature = "tokenizer"))]
            {
                let _ = p;
                return Err("built without the tokenizer feature; pass --ids".into());
            }
        }
        (None, None) => return Err("give --prompt or --ids".into()),
    };
    let ctx = ids.len();
    let model = Model::new(cfg, &weights)?;
    let mut cache = KvCache::new(&model, ctx);
    let mut state = State::new(&model, ctx);
    let mut logits = vec![];
    for (pos, &t) in ids.iter().enumerate() {
        logits.push(model.forward(t, pos, &mut cache, &mut state).to_vec());
    }
    let dump = LogitsDump {
        prompt,
        ids: ids.clone(),
        quant: if quant == Quant::Q8 { "q8".into() } else { "none".into() },
        int8_kernel: if quant == Quant::Q8 {
            Some(miniinfer::kernels::q8_kernel_name().into())
        } else {
            None
        },
        logits,
    };
    let f = std::fs::File::create(&out).map_err(|e| format!("cannot write {}: {e}", out.display()))?;
    serde_json::to_writer(std::io::BufWriter::new(f), &dump).map_err(|e| e.to_string())?;
    eprintln!("wrote logits for {} positions to {}", ids.len(), out.display());
    Ok(())
}

fn bench_kernel(rows: usize, cols: usize, reps: usize) {
    let w: Vec<f32> = (0..rows * cols).map(|i| ((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0).collect();
    let x: Vec<f32> = (0..cols).map(|i| ((i * 40503) % 100) as f32 / 50.0 - 1.0).collect();
    let mut out = vec![0f32; rows];
    let mut reference = vec![0f32; rows];
    matvec_naive_f32(&mut reference, &w, rows, cols, &x);
    let flops = 2.0 * rows as f64 * cols as f64;
    let mut report = |name: &str, bytes: usize, f: &mut dyn FnMut(&mut [f32])| {
        f(&mut out);
        let err = out.iter().zip(&reference).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        // Best of 7 trials: a shared machine adds noise, and the fastest trial is the least disturbed one.
        let mut s = f64::MAX;
        for _ in 0..7 {
            let t = Instant::now();
            for _ in 0..reps {
                f(&mut out);
                std::hint::black_box(&out);
            }
            s = s.min(t.elapsed().as_secs_f64() / reps as f64);
        }
        println!(
            "{name:<34} {:>8.1} us  {:>6.1} GFLOP/s  {:>6.1} GB/s of weights  max diff vs f32 {err:.1e}",
            s * 1e6,
            flops / s / 1e9,
            bytes as f64 / s / 1e9
        );
    };
    println!("matrix {rows}x{cols}, {reps} reps, {} threads in the pool", miniinfer::pool::threads());
    report("f32 scalar, one accumulator", rows * cols * 4, &mut |o| {
        matvec_naive_f32(o, &w, rows, cols, &x)
    });
    report("f32 8 accumulators, 1 thread", rows * cols * 4, &mut |o| {
        matvec_simd_f32(o, &w, rows, cols, &x)
    });
    let mat = Mat {
        data: Data::F32(&w),
        rows,
        cols,
    };
    report("f32 8 accumulators + pool", rows * cols * 4, &mut |o| matvec(o, &mat, &x));
    let wb: Vec<u16> = w.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
    let mb16 = Mat {
        data: Data::BF16(&wb),
        rows,
        cols,
    };
    report("bf16 + pool", rows * cols * 2, &mut |o| matvec(o, &mb16, &x));
    if cols % 32 == 0 {
        let (q, sc) = miniinfer::weights::quantize_f32_rows(&w, rows, cols);
        let mq = Mat {
            data: Data::Q8 { q: &q, s: &sc },
            rows,
            cols,
        };
        let bytes = q.len() + sc.len() * 4;
        let pool = miniinfer::pool::global();
        report("int8 x f32 activations + pool", bytes, &mut |o| {
            miniinfer::kernels::matvec_mode(pool, o, &mq, &x, false)
        });
        report("int8 x int8 + pool (default)", bytes, &mut |o| {
            miniinfer::kernels::matvec_mode(pool, o, &mq, &x, true)
        });
        println!("int8 x int8 kernel: {}", miniinfer::kernels::q8_kernel_name());
    }
}
