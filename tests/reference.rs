//! The engine decodes one token at a time with a KV cache.
//! The numpy reference (tools/make_fixture.py) runs the whole sequence at once with no cache.
//! Matching logits at every position proves the cache, attention, RoPE, GQA, biases, tied embeddings,
//! bf16 loading and Llama-3 rope scaling.

use miniinfer::config::Config;
use miniinfer::model::{KvCache, Model, State};
use miniinfer::sampler::{argmax, Sampler};
use miniinfer::weights::Weights;
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Deserialize)]
struct Expected {
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

fn check(name: &str) -> f32 {
    let dir = fixture(name);
    let exp: Expected = serde_json::from_str(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    let cfg = Config::load(&dir).unwrap();
    let w = Weights::open(&dir).unwrap();
    let model = Model::new(cfg, &w).unwrap();
    let mut cache = KvCache::new(&model, 32);
    let mut st = State::new(&model, 32);
    let mut worst = 0f32;
    for (pos, &t) in exp.tokens.iter().enumerate() {
        let got = model.forward(t, pos, &mut cache, &mut st).to_vec();
        assert_eq!(got.len(), exp.logits[pos].len());
        let d = got.iter().zip(&exp.logits[pos]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        worst = worst.max(d);
        assert_eq!(argmax(&got), argmax(&exp.logits[pos]), "{name}: top token differs at position {pos}");
    }
    worst
}

#[test]
fn f32_gqa_matches_reference() {
    let d = check("f32_basic");
    println!("f32_basic max abs logit diff {d:e}");
    assert!(d < 2e-3, "max diff {d}");
}

#[test]
fn bf16_qwen_like_matches_reference() {
    let d = check("bf16_qwenlike");
    println!("bf16_qwenlike max abs logit diff {d:e}");
    assert!(d < 2e-3, "max diff {d}");
}

#[test]
fn cache_is_order_sensitive_and_reusable() {
    // Restarting from position 0 with a fresh cache must reproduce the same logits as before.
    let dir = fixture("f32_basic");
    let cfg = Config::load(&dir).unwrap();
    let w = Weights::open(&dir).unwrap();
    let model = Model::new(cfg, &w).unwrap();
    let run = |toks: &[u32]| {
        let mut cache = KvCache::new(&model, 16);
        let mut st = State::new(&model, 16);
        let mut last = vec![];
        for (p, &t) in toks.iter().enumerate() {
            last = model.forward(t, p, &mut cache, &mut st).to_vec();
        }
        last
    };
    assert_eq!(run(&[3, 17, 42]), run(&[3, 17, 42]));
    assert_ne!(run(&[3, 17, 42]), run(&[17, 3, 42]), "different history must change the output");
}

#[test]
fn sampler_greedy_and_top_p() {
    let mut s = Sampler::new(0.0, 1.0, 7);
    assert_eq!(s.sample(&mut [0.1, 2.0, -1.0, 0.5]), 1);
    // with a very small top_p only the best token survives, whatever the seed
    for seed in 0..50 {
        let mut s = Sampler::new(0.8, 0.01, seed);
        assert_eq!(s.sample(&mut [0.1, 3.0, -1.0, 0.5]), 1);
    }
    // plain sampling reaches more than one token
    let mut seen = std::collections::HashSet::new();
    let mut s = Sampler::new(1.5, 1.0, 3);
    for _ in 0..200 {
        seen.insert(s.sample(&mut [1.0, 1.1, 0.9, 1.0]));
    }
    assert!(seen.len() >= 3);
}

#[test]
fn rejects_unsupported_dtype() {
    // a header that declares F16 must give a clear error, not wrong numbers
    let dir = std::env::temp_dir().join("miniinfer_f16_test");
    std::fs::create_dir_all(&dir).unwrap();
    let header = br#"{"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}      "#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(&[0, 0]);
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
    let err = Weights::open(&dir).err().expect("should fail");
    assert!(err.contains("F16"), "{err}");
}
