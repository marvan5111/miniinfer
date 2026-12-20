#!/usr/bin/env python3
"""Make tiny random Llama-style models plus expected logits from an independent numpy reference.

The reference runs the WHOLE sequence at once with a causal mask and no KV cache.
The Rust engine runs one token at a time with a KV cache. If their logits match,
the cache logic and the model math are both right.

Usage: python3 tools/make_fixture.py
"""
import json
import os
import struct

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "tests", "fixtures")


# ---------- bf16 helpers (numpy has no bf16) ----------
def f32_to_bf16_bits(a):
    u = a.astype(np.float32).view(np.uint32)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) >> 16  # round to nearest even
    return rounded.astype(np.uint16)


def bf16_bits_to_f32(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


# ---------- minimal safetensors writer ----------
def write_safetensors(path, tensors, dtype):
    """tensors: dict name -> float32 array. dtype: 'F32' or 'BF16'."""
    header = {"__metadata__": {"format": "pt"}}
    blobs = []
    offset = 0
    for name in sorted(tensors):
        arr = tensors[name]
        raw = arr.astype(np.float32).tobytes() if dtype == "F32" else f32_to_bf16_bits(arr).tobytes()
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


# ---------- reference model (float32, full sequence, no cache) ----------
def rms(x, w, eps):
    return (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def inv_freq(cfg):
    hd = cfg["head_dim"]
    theta = np.float32(cfg["rope_theta"])
    f = (1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float32) / np.float32(hd)))).astype(np.float32)
    rs = cfg.get("rope_scaling")
    if rs and rs.get("rope_type") == "llama3":
        factor, low, high = rs["factor"], rs["low_freq_factor"], rs["high_freq_factor"]
        old = rs["original_max_position_embeddings"]
        out = []
        for v in f:
            wl = 2 * np.pi / v
            if wl < old / high:
                out.append(v)
            elif wl > old / low:
                out.append(v / factor)
            else:
                smooth = (old / wl - low) / (high - low)
                out.append((1 - smooth) * v / factor + smooth * v)
        f = np.array(out, dtype=np.float32)
    return f


def rope(x, pos, f):
    # x: [T, heads, hd]; HF rotate_half convention
    ang = pos[:, None].astype(np.float32) * f[None, :]  # [T, hd/2]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    half = x.shape[-1] // 2
    x0, x1 = x[..., :half], x[..., half:]
    return np.concatenate([x0 * c - x1 * s, x1 * c + x0 * s], axis=-1)


def forward(W, cfg, tokens):
    T = len(tokens)
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    group = nh // nkv
    eps = np.float32(cfg["rms_norm_eps"])
    pos = np.arange(T)
    f = inv_freq(cfg)
    x = W["model.embed_tokens.weight"][tokens]
    mask = np.triu(np.full((T, T), -np.inf, dtype=np.float32), k=1)
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        h = rms(x, W[p + "input_layernorm.weight"], eps)
        q = h @ W[p + "self_attn.q_proj.weight"].T
        k = h @ W[p + "self_attn.k_proj.weight"].T
        v = h @ W[p + "self_attn.v_proj.weight"].T
        if p + "self_attn.q_proj.bias" in W:
            q = q + W[p + "self_attn.q_proj.bias"]
            k = k + W[p + "self_attn.k_proj.bias"]
            v = v + W[p + "self_attn.v_proj.bias"]
        q = rope(q.reshape(T, nh, hd), pos, f)
        k = rope(k.reshape(T, nkv, hd), pos, f)
        v = v.reshape(T, nkv, hd)
        k = np.repeat(k, group, axis=1)
        v = np.repeat(v, group, axis=1)
        sc = np.einsum("thd,shd->hts", q, k) / np.sqrt(np.float32(hd)) + mask[None]
        sc = sc - sc.max(-1, keepdims=True)
        pr = np.exp(sc)
        pr = pr / pr.sum(-1, keepdims=True)
        o = np.einsum("hts,shd->thd", pr, v).reshape(T, nh * hd)
        x = x + o @ W[p + "self_attn.o_proj.weight"].T
        h = rms(x, W[p + "post_attention_layernorm.weight"], eps)
        g = h @ W[p + "mlp.gate_proj.weight"].T
        u = h @ W[p + "mlp.up_proj.weight"].T
        x = x + (silu(g) * u) @ W[p + "mlp.down_proj.weight"].T
    x = rms(x, W["model.norm.weight"], eps)
    head = W["lm_head.weight"] if "lm_head.weight" in W else W["model.embed_tokens.weight"]
    return (x @ head.T).astype(np.float32)


def make(name, cfg, dtype, bias, tie, seed):
    rng = np.random.default_rng(seed)
    H, I, V = cfg["hidden_size"], cfg["intermediate_size"], cfg["vocab_size"]
    nh, nkv, hd = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]

    def w(*shape, s=0.12):
        return rng.normal(0, s, shape).astype(np.float32)

    W = {"model.embed_tokens.weight": w(V, H, s=0.5), "model.norm.weight": 1 + w(H, s=0.1)}
    if not tie:
        W["lm_head.weight"] = w(V, H, s=0.5)
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        W[p + "input_layernorm.weight"] = 1 + w(H, s=0.1)
        W[p + "post_attention_layernorm.weight"] = 1 + w(H, s=0.1)
        W[p + "self_attn.q_proj.weight"] = w(nh * hd, H)
        W[p + "self_attn.k_proj.weight"] = w(nkv * hd, H)
        W[p + "self_attn.v_proj.weight"] = w(nkv * hd, H)
        W[p + "self_attn.o_proj.weight"] = w(H, nh * hd)
        if bias:
            W[p + "self_attn.q_proj.bias"] = w(nh * hd, s=0.2)
            W[p + "self_attn.k_proj.bias"] = w(nkv * hd, s=0.2)
            W[p + "self_attn.v_proj.bias"] = w(nkv * hd, s=0.2)
        W[p + "mlp.gate_proj.weight"] = w(I, H)
        W[p + "mlp.up_proj.weight"] = w(I, H)
        W[p + "mlp.down_proj.weight"] = w(H, I)

    if dtype == "BF16":  # the reference must use exactly what the file stores
        W = {k: bf16_bits_to_f32(f32_to_bf16_bits(v)) for k, v in W.items()}

    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    write_safetensors(os.path.join(d, "model.safetensors"), W, dtype)
    hf_cfg = dict(cfg, tie_word_embeddings=tie, model_type="llama", eos_token_id=2)
    json.dump(hf_cfg, open(os.path.join(d, "config.json"), "w"), indent=1)

    tokens = [3, 17, 42, 8, 99, 5, 61, 0][: cfg["max_position_embeddings"]]
    logits = forward(W, cfg, np.array(tokens))
    json.dump({"tokens": tokens, "logits": logits.tolist()}, open(os.path.join(d, "expected.json"), "w"))
    print(f"{name}: {dtype}, params={sum(v.size for v in W.values())}, logit scale={np.abs(logits).max():.2f}")
    return d, W


if __name__ == "__main__":
    base = dict(rms_norm_eps=1e-5, max_position_embeddings=64, vocab_size=120)
    # A: plain Llama, f32, grouped-query attention (8 heads share 2 kv heads), untied head
    a = dict(base, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=8,
             num_key_value_heads=2, head_dim=8, rope_theta=10000.0)
    d, W = make("f32_basic", a, "F32", bias=False, tie=False, seed=1)
    # check my hand-written file with the official library
    from safetensors.numpy import load_file
    L = load_file(os.path.join(d, "model.safetensors"))
    assert all(np.array_equal(L[k], W[k]) for k in W), "writer disagrees with safetensors library"
    print("f32 fixture verified against the official safetensors reader")

    # B: Qwen-like, bf16 weights, qkv bias, tied embeddings, Llama-3 rope scaling
    b = dict(base, hidden_size=48, intermediate_size=80, num_hidden_layers=3, num_attention_heads=6,
             num_key_value_heads=3, head_dim=8, rope_theta=100.0,
             rope_scaling=dict(rope_type="llama3", factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,
                               original_max_position_embeddings=32))
    make("bf16_qwenlike", b, "BF16", bias=True, tie=True, seed=2)
