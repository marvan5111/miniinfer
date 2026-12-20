# miniinfer

A small LLM inference engine in Rust. It loads a Hugging Face Llama-style model (Llama, Qwen2, SmolLM), runs the
transformer by hand, and generates text. The goal is a project where every number can be re-run and every step is measured.

## Status

| Tier | What | State |
|---|---|---|
| Baseline | safetensors loading, RMSNorm, RoPE, grouped-query attention, SwiGLU, greedy / temperature / top-p sampling | done, tested |
| Systems | mmap weights (instant start, flat memory), KV cache, bf16 weights converted inside the kernel | done, tested |
| Performance | SIMD-friendly kernels, own spinning thread pool, int8 (`--quant q8`) with a hand-written AVX2 kernel | done; Q4, ARM NEON and a mmap-able quantized file **not yet** |
| Serving | OpenAI-compatible streaming HTTP endpoint (`serve`), ChatML and Llama 3 chat templates, prefix cache for chat turns | done, tested on a tiny random model; **not yet run on a real instruct model** |
| Later | paged KV cache, continuous batching, speculative decoding, own BPE tokenizer | **not yet** |

Run on real weights: SmolLM2-135M generates coherent text (for example it answers that Paris is the capital of France).
Checked against Hugging Face `transformers` on this model: logits agree to within 9e-5 (see below).
Qwen2.5 and Llama-3.2 have not been tried.

## How the correctness is checked

`tools/make_fixture.py` builds two tiny random models and computes their logits with an independent numpy implementation
that runs the whole sequence at once, with no cache. The Rust engine decodes one token at a time with a KV cache.
`tests/reference.rs` requires the same logits at every position.

- `f32_basic`: f32 weights, 8 query heads sharing 2 key/value heads, separate output head. Max logit difference 6.7e-6.
- `bf16_qwenlike`: bf16 weights, q/k/v biases, tied embeddings, Llama-3 rope scaling. Max logit difference 4.8e-6.

I also checked that the tests can fail: flipping a sign in RoPE, or making attention always read the first cached key,
makes both reference tests fail.

Limit of this check: the numpy reference was written by me, so a misunderstanding of the model format that appears in both
would not be caught. The fix is to compare with the real Hugging Face implementation:

```bash
miniinfer logits --model models/smollm2-135m --prompt "The capital of France is" --out engine_logits.json
python tools/compare_hf.py --model models/smollm2-135m --engine engine_logits.json     # needs torch + transformers
```

`compare_hf.py` runs the same token ids through `transformers` in float32 and prints, for every position, the largest
logit difference, the cosine similarity, whether the top token matches and the top-5 overlap, plus whether the tokenizer
produced the same ids. It exits non-zero on failure (defaults: max difference 0.05, cosine 0.9999; use looser limits
for `--quant q8`). The comparison logic is also tested against the numpy reference, including a case that must fail.

Result on SmolLM2-135M (bf16 checkpoint, prompt "The capital of France is", 5 tokens), float32 reference from
`transformers`, run in Docker on a laptop:

| | result |
|---|---|
| tokenizer ids | identical to Hugging Face |
| largest logit difference, any position | 0.00009 |
| cosine similarity | 1.000000 at every position |
| top-1 token matches | 5 of 5 positions |
| top-5 overlap | 5 of 5 at every position |

One model and one short prompt, f32 engine path only. The int8 path is checked against the f32 path in `tests/quant.rs`,
not against Hugging Face.

## Run

```bash
cargo test --release                       # 29 tests: reference logits, thread pool, int8, CLI, chat template, HTTP server, limits
cargo run --release -- bench-kernel        # kernel timings
# download config.json, model.safetensors, tokenizer.json (and generation_config.json) into one folder, then:
cargo run --release -- generate --model models/smollm2-135m --prompt "The capital of France is" --max-tokens 40
```

Build without the Hugging Face tokenizer (faster compile, token ids only): `cargo build --release --no-default-features`.

## Serving (OpenAI-compatible API)

```bash
miniinfer serve --model models/smollm2-135m-instruct --addr 127.0.0.1:8080 --quant q8
python tools/chat.py --url http://localhost:8080 --system "You are a helpful assistant."
```

| endpoint | what |
|---|---|
| `POST /v1/chat/completions` | `messages`, `max_tokens`, `temperature`, `top_p`, `seed`, `stream` (server-sent events, ends with `data: [DONE]`), `stream_options.include_usage` |
| `GET /v1/models` | the loaded model |
| `GET /health` | `{"status":"ok"}` |

How it works:
- **Chat template.** The chat format is detected from `tokenizer_config.json` (ChatML, as used by Qwen2 and SmolLM2, or Llama 3);
  `--chat-template chatml|llama3` overrides it. These two formats are written by hand; it is not a Jinja interpreter, so a model
  with another template is refused with a clear message. Some models add a default system message when you send none
  (Qwen2.5, SmolLM2); this server does not, so send a system message. `tools/check_template.py` compares our prompt ids with
  Hugging Face's `apply_chat_template` for a given model. Checked on SmolLM2-135M-Instruct with a four-message conversation
  (system, user, assistant, user): identical token ids (49 of 49).
- **Streaming.** Tokens are decoded together and only text that is final is sent, so a character split across two tokens is
  never sent half. If the client disconnects, generation stops at the next token.
- **Prefix cache.** The engine keeps one KV cache and remembers which tokens are in it. A chat turn repeats all the earlier turns,
  so the next request reuses the shared start and only computes the new tokens (`usage.prompt_tokens_details.cached_tokens`
  reports how many were reused). The last prompt token is always recomputed, because its logits are needed. Tests check that the
  cache never changes an answer, and three deliberately broken versions of it (reuse too much, never truncate, off by one) each make a test fail.
- **Concurrency.** One request is generated at a time; others wait. There is no batching of requests and no paged KV cache.
- **Errors.** Bad requests get a 400 with an OpenAI-style JSON error body (empty messages, unknown role, `n` other than 1,
  `stop` sequences, a conversation longer than the context). Not supported: `stop` strings, `n > 1`, tool calls, logprobs, images.

What is tested (`tests/server.rs`, real sockets, tiny random model): response shape, the server returns exactly the text the
engine returns when called directly, streamed pieces add up to the non-streamed answer, usage counts, cache behaviour, errors,
six requests at once. Also run by hand: SmolLM2-135M-Instruct served on a laptop and chatted with in the browser, and the chat
template compared with Hugging Face's (identical ids). What is **not** done: an answer-quality evaluation (no benchmark was run;
135M models are weak, and I only read a few replies).

## Web demo

`GET /` serves a chat page (one HTML file, no build step, streaming with a stop button, shows tokens per second and how much of the prompt
came from the cache). A `Dockerfile` packages the binary with a small chat model, and `DEPLOY.md` explains putting it on Hugging Face Spaces,
any Docker host, or your own computer behind a tunnel. A `docker-image` workflow builds the image, starts it and asks it a question in CI, then publishes it to GitHub's container registry for hosts like IBM Cloud Code Engine. A Gradio Space variant (`deploy/huggingface-gradio`) needs no paid plan: it downloads
the release binary built by `.github/workflows/release.yml` and puts a Gradio chat window in front of the Rust server (tested locally in headless Chrome). For public use there are two limits: `--max-in-flight` (excess requests get a
503 immediately; the page shows a "busy" message) and `--max-reply-tokens`. Tested with real HTTP requests, and the page itself was driven
in headless Chrome against the real server (a chat turn, a second turn that reuses the cache, the busy message, clearing the chat).
The image uses a generic x86-64 build, because the build machine is not the run machine; the int8 AVX2 kernel is still selected at run time,
and decoding speed was the same as the native build in my test (noisy 2-core VM). **Not done yet:** the Docker image has not been built
or run here, and the live deployment has not been done.

## Kernel measurements

`miniinfer --threads 2 bench-kernel`, 2048 x 2048 f32 matrix-vector product, best of 7 trials, on a shared 2-core cloud VM
(noisy; rerun on your machine):

| Kernel | Time | GFLOP/s |
|---|---|---|
| scalar loop, one accumulator | 7942 us | 1.1 |
| 8 accumulators, one thread | 882 us | 9.5 |
| 8 accumulators + spinning pool (2 threads) | 470 us | 17.9 |

The scalar row varied between 1.1 and 3.3 GFLOP/s across my runs on this shared VM, so treat the ratios as rough.

Weights are stored `[out, in]`, so each output reads one contiguous row; no transpose is needed.

## Where the time goes (`--profile`)

`miniinfer generate ... --profile` prints milliseconds per decoded token for each part of the forward pass
(q/k/v, attention, output projection, gate/up, silu, down, lm_head).

On the laptop (SmolLM2-135M, int8 AVX2, 6 threads) one token takes 7.9 ms:

| part | ms per token |
|---|---|
| norm + q/k/v | 1.30 |
| rope + attention | 0.44 |
| output projection | 0.67 |
| norm + gate/up | 2.63 |
| silu | 0.29 |
| down | 1.44 |
| final norm + lm_head | 1.14 |

The matrix products are about 91% of the time. Reading this as roughly 28 GB/s of memory bandwidth plus about 9 us of
thread synchronization per product (around 2 ms per token) is my inference from these numbers, not a direct measurement.
It suggests int8 is already close to the memory limit; fusing q/k/v and gate/up (fewer synchronizations, maybe 10%) or a
4-bit format are the remaining options. On my 2-core cloud VM with a synthetic model of the same size, int8 cut the
forward pass from 49.3 to 18.5 ms per token (2 threads).

## Measured speed

SmolLM2-135M, bf16 weights, greedy decoding, 60 new tokens. Windows laptop with 12 logical CPUs, run inside Docker
Desktop (WSL2), so native Linux or Windows may differ. One run per setting, so expect a few percent of noise.

| threads | 1 | 2 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|
| tokens/s | 32.3 | 66.7 | 108.6 | 111.3 | 110.8 | 61.7 |

Speed grows to about 4 threads, stays flat to 8, and drops at 12, where the threads compete with the host for the same
cores. The plateau is about 30 GB/s of weights read per second, so the limit is probably memory bandwidth. That is why
the next step is int8 weights (half the bytes of bf16; results in the next section). I have **not** compared against
llama.cpp yet, so there is no claim about how it ranks.

## int8 weights (`--quant q8`)

Weights are stored as int8 in groups of 32 that share one f32 scale (1.125 bytes per weight, against 2 for bf16).
Quantization happens at load time: about 0.2 to 0.7 s for a 135M model, with a start-up line showing the size change
(256 MB to 144 MB for SmolLM2-135M).

Three kernels, so the choice is measured and not assumed:

| kernel | idea | when used |
|---|---|---|
| int8 x int8, AVX2 | activations are quantized too; hand-written AVX2 (`sign`, `maddubs`, `madd`, `fmadd`), the same approach as llama.cpp's Q8_0 | default when the CPU has AVX2 and FMA (checked at run time) |
| int8 x int8, portable | same math in plain Rust | `MINIINFER_Q8=int` on a CPU without AVX2 |
| int8 x f32 | dequantize each weight and multiply by the f32 activation | default without AVX2; `MINIINFER_Q8=f32` forces it |

Why three: the compiler's auto-vectorized integer loop was slower than the f32 one on my 2-core VM (9 against 15
tokens/s) but faster on a Windows laptop (114 against 54 tokens/s), so which plain-Rust kernel wins depends on the
CPU. The AVX2 kernel does not depend on the compiler's choices.

What is verified (`tests/quant.rs`):
- the rounding error of every value is at most half a quantization step;
- the f32-activation kernel gives the same answer as the f32 kernel on the dequantized matrix (within float rounding);
- the integer kernels stay within 3% of the result range of it (the activations are rounded to int8 too);
- the AVX2 kernel matches the portable integer kernel on many random inputs, including all-zero groups, and the
  extreme case (-127 times 127 over 64 values) does not saturate;
- on the tiny random test model the int8 logits differ from the reference by 2.5% of the logit range on average
  (worst single logit 0.35 on a range of about 13) and keep the same top token at 8 of 8 positions.

Measured on my 2-core VM (AVX-512 CPU, noisy), 4096 x 2048 matrix, `miniinfer --threads 2 bench-kernel`.
This matrix fits in the CPU cache, so it shows compute speed, not memory-bound decoding:

| kernel | us per product | GFLOP/s |
|---|---|---|
| f32, 8 accumulators + pool | 916 | 18.3 |
| bf16 + pool | 1184 | 14.2 |
| int8 x f32 + pool | 1599 | 10.5 |
| int8 x int8 AVX2 + pool | 253 | 66.3 |

End to end on that VM, a synthetic model of SmolLM2-135M's size, 2 threads: bf16 18.8 tokens/s, int8 58.9 tokens/s.

On the laptop (real SmolLM2-135M weights, 6 threads, 60 new tokens, three runs each, run in turn):

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| bf16, tokens/s | 99.4 | 100.1 | 100.5 |
| int8, AVX2 kernel, tokens/s | 147.2 | 142.2 | 130.1 |

So int8 was about 1.3 to 1.5 times faster. The same laptop's speeds vary a lot between runs, so use repeated runs. The
kernel benchmark on the laptop (4096 x 2048, fits in cache): int8 x int8 AVX2 113.7 GFLOP/s, bf16 50.5, f32 + pool 17.0,
int8 x f32 21.9. End-to-end decoding reads far more than the cache holds, so it is limited by memory, not by those numbers.

Not measured: output quality on a real model beyond reading the text (no perplexity run).

Notes:
- Resident memory goes up at load time, because the original bf16 file stays mapped until the OS drops those pages.
  A quantized file format that can be mapped directly is the planned fix.
- The AVX2 kernel is x86-64 only. Other CPUs use the f32-activation kernel (ARM NEON is a future task).

## Why there is a custom thread pool

Decoding one token runs about 200 short matrix-vector jobs. My first version used rayon, and on the same laptop it did this:

| threads (rayon) | 1 | 2 | 4 | 8 | 12 (default) |
|---|---|---|---|---|---|
| tokens/s | 16.6 | 22.7 | 12.0 | 4.5 | 3.7 |

More threads made it slower, because sleeping threads cost more to wake than the job takes. `src/pool.rs` replaces rayon
with workers that spin on an atomic counter, then yield, then sleep when idle. The best setting went from 22.7 to
111.3 tokens/s. `--threads N` (or `MINIINFER_THREADS`) sets the count; the default is half the logical CPUs, at most 8.
Its `unsafe` code is covered by `tests/pool.rs` (every chunk runs once, 20,000 back-to-back jobs on an oversubscribed
pool, a panicking job, concurrent callers).

## Layout

```
src/config.rs    config.json, rope scaling
src/weights.rs   mmap safetensors, f32 and bf16 matrix views
src/kernels.rs   dot, matvec, rmsnorm, softmax, rope
src/pool.rs      spinning thread pool
src/model.rs     transformer forward pass, KV cache
src/sampler.rs   greedy, temperature, top-p
src/chat.rs      chat templates
src/engine.rs    loaded model, one KV cache, prefix reuse, streaming text
src/server.rs    HTTP server (axum), limits
src/ui.html      the chat page served at /
src/main.rs      CLI: generate, serve, logits, chat-ids, bench-kernel
tests/reference.rs, pool.rs, quant.rs, cli.rs, server.rs
tools/make_fixture.py   tiny random models + numpy reference logits
tools/compare_hf.py     compare engine logits with Hugging Face transformers
tools/check_template.py compare our chat prompt ids with Hugging Face's apply_chat_template
tools/chat.py           terminal chat client for the server
Dockerfile, DEPLOY.md   packaging and hosting
```

## Known limits

- Server: one request at a time, no `stop` strings, no tool calls; only ChatML and Llama 3 templates.
- Single `model.safetensors` file only (sharded checkpoints not supported yet).
- f32 and bf16 weights only (f16 gives a clear error).
- Rope scaling: none or `llama3`.
- The prompt is prefilled one token at a time. Batched prefill is a planned optimization.
- The compiled kernels use `target-cpu=native` (see `.cargo/config.toml`); remove it to build a portable binary.
