//! The transformer: one token in, next-token logits out, with a KV cache.

use crate::config::Config;
use crate::kernels::*;
use crate::weights::{Mat, Weights};

struct Layer<'w> {
    attn_norm: Vec<f32>,
    wq: Mat<'w>,
    wk: Mat<'w>,
    wv: Mat<'w>,
    wo: Mat<'w>,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    wg: Mat<'w>,
    wu: Mat<'w>,
    wd: Mat<'w>,
}

pub struct Model<'w> {
    pub cfg: Config,
    embed: Mat<'w>,
    layers: Vec<Layer<'w>>,
    final_norm: Vec<f32>,
    lm_head: Mat<'w>,
    inv_freq: Vec<f32>,
    n_heads: usize,
    n_kv: usize,
    head_dim: usize,
}

/// Keys and values of every past position, so each new token only computes its own.
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    kv_dim: usize,
    pub max_len: usize,
}

impl KvCache {
    pub fn new(model: &Model, max_len: usize) -> KvCache {
        let kv_dim = model.n_kv * model.head_dim;
        let n = model.cfg.num_hidden_layers;
        KvCache {
            k: vec![vec![0.0; max_len * kv_dim]; n],
            v: vec![vec![0.0; max_len * kv_dim]; n],
            kv_dim,
            max_len,
        }
    }
    pub fn bytes(&self) -> usize {
        self.k.len() * 2 * self.max_len * self.kv_dim * 4
    }
}

/// Scratch buffers reused for every token, so decoding does no allocation.
pub struct State {
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    att: Vec<f32>,
    hb: Vec<f32>,
    hb2: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    pub logits: Vec<f32>,
    /// Set to true to collect `prof`: nanoseconds per section of the forward pass, see `PROFILE_NAMES`.
    pub profile: bool,
    pub prof: [u64; 7],
}

pub const PROFILE_NAMES: [&str; 7] = [
    "norm + q/k/v matvec",
    "rope + attention",
    "output matvec",
    "norm + gate/up matvec",
    "silu",
    "down matvec",
    "final norm + lm_head",
];

/// Add the time since the last mark to a profile slot (does nothing unless profiling).
macro_rules! mark {
    ($s:ident, $t:ident, $slot:expr) => {
        if $s.profile {
            let now = std::time::Instant::now();
            $s.prof[$slot] += now.duration_since($t).as_nanos() as u64;
            $t = now;
        }
    };
}

impl State {
    pub fn new(model: &Model, max_len: usize) -> State {
        let c = &model.cfg;
        let q_dim = model.n_heads * model.head_dim;
        let kv_dim = model.n_kv * model.head_dim;
        State {
            x: vec![0.0; c.hidden_size],
            xb: vec![0.0; c.hidden_size.max(q_dim)],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_out: vec![0.0; q_dim],
            att: vec![0.0; max_len],
            hb: vec![0.0; c.intermediate_size],
            hb2: vec![0.0; c.intermediate_size],
            cos: vec![0.0; model.head_dim / 2],
            sin: vec![0.0; model.head_dim / 2],
            logits: vec![0.0; c.vocab_size],
            profile: false,
            prof: [0; 7],
        }
    }
}

fn rope_inv_freq(cfg: &Config) -> Result<Vec<f32>, String> {
    if let Some(kind) = cfg.rope_kind() {
        if kind != "llama3" {
            return Err(format!("rope scaling type '{kind}' is not supported (only 'llama3' and none)"));
        }
    }
    let hd = cfg.head_dim();
    let theta = cfg.theta();
    let mut f: Vec<f32> = (0..hd / 2).map(|i| 1.0 / theta.powf((2 * i) as f32 / hd as f32)).collect();
    if let Some(s) = cfg.llama3_scaling() {
        let old = s.original_max_position as f32;
        for v in f.iter_mut() {
            let wavelen = 2.0 * std::f32::consts::PI / *v;
            if wavelen < old / s.high_freq_factor {
                // high frequency: unchanged
            } else if wavelen > old / s.low_freq_factor {
                *v /= s.factor;
            } else {
                let smooth = (old / wavelen - s.low_freq_factor) / (s.high_freq_factor - s.low_freq_factor);
                *v = (1.0 - smooth) * *v / s.factor + smooth * *v;
            }
        }
    }
    Ok(f)
}

impl<'w> Model<'w> {
    pub fn new(cfg: Config, w: &'w Weights) -> Result<Model<'w>, String> {
        let (h, hd) = (cfg.hidden_size, cfg.head_dim());
        let (nh, nkv) = (cfg.num_attention_heads, cfg.n_kv_heads());
        if nh % nkv != 0 {
            return Err("num_attention_heads must be a multiple of num_key_value_heads".into());
        }
        let embed = w.mat("model.embed_tokens.weight")?;
        if embed.cols != h || embed.rows != cfg.vocab_size {
            return Err(format!(
                "embedding is {}x{}, config says {}x{}",
                embed.rows, embed.cols, cfg.vocab_size, h
            ));
        }
        let mut layers = vec![];
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}.");
            let opt = |n: &str, len: usize| -> Result<Option<Vec<f32>>, String> {
                if w.has(&format!("{p}{n}")) {
                    w.vec_f32(&format!("{p}{n}"), len).map(Some)
                } else {
                    Ok(None)
                }
            };
            let wq = w.mat(&format!("{p}self_attn.q_proj.weight"))?;
            let wk = w.mat(&format!("{p}self_attn.k_proj.weight"))?;
            let wv = w.mat(&format!("{p}self_attn.v_proj.weight"))?;
            let wo = w.mat(&format!("{p}self_attn.o_proj.weight"))?;
            if wq.rows != nh * hd || wk.rows != nkv * hd || wv.rows != nkv * hd || wo.cols != nh * hd || wo.rows != h {
                return Err(format!("layer {i}: attention shapes do not match config"));
            }
            layers.push(Layer {
                attn_norm: w.vec_f32(&format!("{p}input_layernorm.weight"), h)?,
                bq: opt("self_attn.q_proj.bias", nh * hd)?,
                bk: opt("self_attn.k_proj.bias", nkv * hd)?,
                bv: opt("self_attn.v_proj.bias", nkv * hd)?,
                wq,
                wk,
                wv,
                wo,
                ffn_norm: w.vec_f32(&format!("{p}post_attention_layernorm.weight"), h)?,
                wg: w.mat(&format!("{p}mlp.gate_proj.weight"))?,
                wu: w.mat(&format!("{p}mlp.up_proj.weight"))?,
                wd: w.mat(&format!("{p}mlp.down_proj.weight"))?,
            });
        }
        let lm_head = if cfg.tied() || !w.has("lm_head.weight") {
            embed
        } else {
            w.mat("lm_head.weight")?
        };
        Ok(Model {
            final_norm: w.vec_f32("model.norm.weight", h)?,
            inv_freq: rope_inv_freq(&cfg)?,
            n_heads: nh,
            n_kv: nkv,
            head_dim: hd,
            cfg,
            embed,
            layers,
            lm_head,
        })
    }

    /// Run one token at position `pos` and return the logits for the next token.
    /// Positions must be fed in order (0, 1, 2, ...) so the cache holds every earlier key and value.
    pub fn forward<'s>(&self, token: u32, pos: usize, cache: &mut KvCache, s: &'s mut State) -> &'s [f32] {
        let c = &self.cfg;
        let (hd, nh, nkv) = (self.head_dim, self.n_heads, self.n_kv);
        let kv_dim = nkv * hd;
        let group = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        assert!(pos < cache.max_len, "position {pos} is beyond the context length {}", cache.max_len);
        assert!((token as usize) < c.vocab_size, "token id {token} is outside the vocabulary");

        for i in 0..hd / 2 {
            let a = pos as f32 * self.inv_freq[i];
            let (sn, cs) = a.sin_cos();
            s.sin[i] = sn;
            s.cos[i] = cs;
        }
        self.embed.row_into(token as usize, &mut s.x);
        let mut t = std::time::Instant::now();

        for (li, l) in self.layers.iter().enumerate() {
            rmsnorm(&mut s.xb[..c.hidden_size], &s.x, &l.attn_norm, c.rms_norm_eps);
            let xb = &s.xb[..c.hidden_size];
            matvec(&mut s.q, &l.wq, xb);
            matvec(&mut s.k, &l.wk, xb);
            matvec(&mut s.v, &l.wv, xb);
            for (buf, bias) in [(&mut s.q, &l.bq), (&mut s.k, &l.bk), (&mut s.v, &l.bv)] {
                if let Some(b) = bias {
                    for (o, b) in buf.iter_mut().zip(b) {
                        *o += b;
                    }
                }
            }
            mark!(s, t, 0);
            rope(&mut s.q, nh, hd, &s.cos, &s.sin);
            rope(&mut s.k, nkv, hd, &s.cos, &s.sin);
            cache.k[li][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&s.k);
            cache.v[li][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&s.v);

            let (ck, cv) = (&cache.k[li], &cache.v[li]);
            for h in 0..nh {
                let kvh = h / group;
                let qh = &s.q[h * hd..(h + 1) * hd];
                let att = &mut s.att[..=pos];
                for t in 0..=pos {
                    let kt = &ck[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
                    att[t] = dot_f32(qh, kt) * scale;
                }
                softmax(att);
                let out = &mut s.attn_out[h * hd..(h + 1) * hd];
                out.fill(0.0);
                for t in 0..=pos {
                    let vt = &cv[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
                    let a = att[t];
                    for i in 0..hd {
                        out[i] += a * vt[i];
                    }
                }
            }
            mark!(s, t, 1);
            matvec(&mut s.xb[..c.hidden_size], &l.wo, &s.attn_out);
            for i in 0..c.hidden_size {
                s.x[i] += s.xb[i];
            }

            mark!(s, t, 2);
            rmsnorm(&mut s.xb[..c.hidden_size], &s.x, &l.ffn_norm, c.rms_norm_eps);
            let xb = &s.xb[..c.hidden_size];
            matvec(&mut s.hb, &l.wg, xb);
            matvec(&mut s.hb2, &l.wu, xb);
            mark!(s, t, 3);
            for i in 0..c.intermediate_size {
                s.hb[i] = silu(s.hb[i]) * s.hb2[i];
            }
            mark!(s, t, 4);
            matvec(&mut s.xb[..c.hidden_size], &l.wd, &s.hb);
            for i in 0..c.hidden_size {
                s.x[i] += s.xb[i];
            }
            mark!(s, t, 5);
        }

        rmsnorm(&mut s.xb[..c.hidden_size], &s.x, &self.final_norm, c.rms_norm_eps);
        matvec(&mut s.logits, &self.lm_head, &s.xb[..c.hidden_size]);
        mark!(s, t, 6);
        let _ = t;
        &s.logits
    }
}
