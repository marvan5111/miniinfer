//! int8 quantization: the stored values, the kernel, and the whole model.

use miniinfer::config::Config;
use miniinfer::kernels::{dot_q8, dot_q8_q8, dot_q8_q8_scalar, has_avx2, matvec_in, matvec_mode, matvec_naive_f32};
use miniinfer::model::{KvCache, Model, State};
use miniinfer::pool::Pool;
use miniinfer::sampler::argmax;
use miniinfer::weights::{quantize_f32_rows, quantize_row, Data, Mat, Weights, Q8_GROUP};
use serde::Deserialize;
use std::path::PathBuf;

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

#[test]
fn rounding_error_is_at_most_half_a_step() {
    let mut seed = 5;
    let (rows, cols) = (16, 128);
    let w: Vec<f32> = (0..rows * cols).map(|i| lcg(&mut seed) * (1.0 + (i % 7) as f32)).collect();
    let (q, s) = quantize_f32_rows(&w, rows, cols);
    let g = cols / Q8_GROUP;
    let mut worst_ratio = 0f32;
    for r in 0..rows {
        for c in 0..cols {
            let scale = s[r * g + c / Q8_GROUP];
            let back = q[r * cols + c] as f32 * scale;
            let err = (back - w[r * cols + c]).abs();
            assert!(err <= scale * 0.5 + 1e-6, "error {err} is more than half a step {scale}");
            if scale > 0.0 {
                worst_ratio = worst_ratio.max(err / scale);
            }
        }
    }
    println!("worst error as a fraction of one step: {worst_ratio:.3}");
    // an all-zero group must not produce NaN
    let (q0, s0) = quantize_f32_rows(&vec![0.0; 64], 1, 64);
    assert!(q0.iter().all(|v| *v == 0) && s0.iter().all(|v| *v == 0.0));
}

#[test]
fn q8_kernels_agree_with_the_f32_kernel_on_the_dequantized_matrix() {
    let mut seed = 9;
    for (rows, cols) in [(300usize, 320usize), (77, 96), (2000, 64)] {
        let w: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut seed)).collect();
        let x: Vec<f32> = (0..cols).map(|_| lcg(&mut seed)).collect();
        let (q, s) = quantize_f32_rows(&w, rows, cols);
        let g = cols / Q8_GROUP;
        let deq: Vec<f32> = (0..rows * cols)
            .map(|i| q[i] as f32 * s[(i / cols) * g + (i % cols) / Q8_GROUP])
            .collect();
        let mut want = vec![0f32; rows];
        matvec_naive_f32(&mut want, &deq, rows, cols, &x);
        let range = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
        for threads in [1, 3] {
            let pool = Pool::new(threads);
            let mat = Mat {
                data: Data::Q8 { q: &q, s: &s },
                rows,
                cols,
            };
            // f32 activations: only float rounding differs from the dequantized product
            let mut got = vec![0f32; rows];
            matvec_mode(&pool, &mut got, &mat, &x, false);
            let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(d < 1e-3, "f32-activation {rows}x{cols} threads={threads}: diff {d}");
            // integer path (the default with AVX2): the activations are rounded to int8 as well
            matvec_mode(&pool, &mut got, &mat, &x, true);
            let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(
                d < 0.03 * range + 1e-3,
                "integer {rows}x{cols} threads={threads}: diff {d}, range {range}"
            );
            // and the default entry point picks one of the two
            matvec_in(&pool, &mut got, &mat, &x);
        }
    }
}

#[derive(Deserialize)]
struct Expected {
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
}

#[test]
fn quantized_model_stays_close_to_the_reference() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/f32_basic");
    let exp: Expected = serde_json::from_str(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    let mut w = Weights::open(&dir).unwrap();
    let (n, before, after) = w.quantize_q8(&Pool::new(2));
    println!("quantized {n} matrices, {before} -> {after} bytes");
    assert!(n >= 10, "expected most matrices to be quantized, got {n}");
    assert!(after * 2 < before, "int8 should be well under half of f32");
    let model = Model::new(Config::load(&dir).unwrap(), &w).unwrap();
    let mut cache = KvCache::new(&model, 32);
    let mut st = State::new(&model, 32);
    let (mut worst, mut same_top, mut rel_sum) = (0f32, 0, 0f32);
    for (pos, &t) in exp.tokens.iter().enumerate() {
        let got = model.forward(t, pos, &mut cache, &mut st).to_vec();
        let want = &exp.logits[pos];
        let d = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max);
        worst = worst.max(d);
        rel_sum += d / scale;
        if argmax(&got) == argmax(want) {
            same_top += 1;
        }
    }
    let n_pos = exp.tokens.len();
    println!(
        "q8 vs f32 reference: worst logit diff {worst:.4}, mean diff relative to logit range {:.4}, same top token at {same_top}/{n_pos} positions",
        rel_sum / n_pos as f32
    );
    assert!(rel_sum / (n_pos as f32) < 0.05, "quantization error is larger than expected");
    assert!(same_top * 4 >= n_pos * 3, "top token changed at too many positions");
}

#[test]
fn integer_kernel_is_close_to_the_f32_activation_kernel() {
    let mut seed = 11;
    let cols = 512;
    let w: Vec<f32> = (0..cols).map(|_| lcg(&mut seed)).collect();
    let x: Vec<f32> = (0..cols).map(|_| lcg(&mut seed)).collect();
    let (q, s) = quantize_f32_rows(&w, 1, cols);
    let (mut xq, mut xs) = (vec![0i8; cols], vec![0f32; cols / Q8_GROUP]);
    quantize_row(&x, &mut xq, &mut xs);
    let a = dot_q8(&q, &s, &x);
    let b = dot_q8_q8(&q, &s, &xq, &xs);
    // activation rounding adds a little error; the dot product of 512 values is on the order of 10
    assert!((a - b).abs() < 0.15, "f32-activation {a} vs integer {b}");
}

#[test]
fn simd_int8_kernel_matches_the_portable_one() {
    if !has_avx2() {
        println!("no AVX2 on this CPU: the portable kernel is the only one, nothing to compare");
        return;
    }
    let mut seed = 21;
    for cols in [32usize, 64, 96, 576, 1536, 4864] {
        for _ in 0..20 {
            // include extreme values: every int8 value from -127 to 127 appears, as do all-zero groups
            let w: Vec<f32> = (0..cols).map(|i| if (i / 32) % 5 == 4 { 0.0 } else { lcg(&mut seed) * 3.0 }).collect();
            let x: Vec<f32> = (0..cols).map(|_| lcg(&mut seed) * 2.0).collect();
            let (q, s) = quantize_f32_rows(&w, 1, cols);
            let (mut xq, mut xs) = (vec![0i8; cols], vec![0f32; cols / Q8_GROUP]);
            quantize_row(&x, &mut xq, &mut xs);
            let a = dot_q8_q8_scalar(&q, &s, &xq, &xs);
            let b = dot_q8_q8(&q, &s, &xq, &xs);
            assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "cols {cols}: scalar {a} vs simd {b}");
        }
    }
    // worst-case magnitudes must not saturate the 16-bit intermediate
    let (q, xq) = (vec![-127i8; 64], vec![127i8; 64]);
    let (s, xs) = (vec![1.0f32; 2], vec![1.0f32; 2]);
    assert_eq!(dot_q8_q8(&q, &s, &xq, &xs), -127.0 * 127.0 * 64.0);
}
