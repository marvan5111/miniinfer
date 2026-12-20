//! Compute kernels. Written by hand so each step can be measured.
//!
//! `matvec` computes `out = W x` where `W` is `[rows, cols]` row-major. Every output value reads one
//! contiguous row of `W`, which is the cache-friendly order: no transposing is needed because
//! Hugging Face stores linear weights as `[out, in]`.

use crate::pool::{self, Pool, SendPtr};
use crate::weights::{bf16_to_f32, quantize_row, Data, Mat, Q8_GROUP};
use std::sync::OnceLock;

/// Below this many multiply-adds a matrix-vector product stays on one thread.
const PAR_THRESHOLD: usize = 1 << 16;
/// Output rows handled per parallel task.
const ROWS_PER_TASK: usize = 16;

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    // Eight independent accumulators let the compiler use SIMD and hide add latency.
    let mut acc = [0f32; 8];
    let ca = a.chunks_exact(8);
    let cb = b.chunks_exact(8);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

#[inline]
pub fn dot_bf16(w: &[u16], x: &[f32]) -> f32 {
    debug_assert_eq!(w.len(), x.len());
    let mut acc = [0f32; 8];
    let cw = w.chunks_exact(8);
    let cx = x.chunks_exact(8);
    let (rw, rx) = (cw.remainder(), cx.remainder());
    for (a, b) in cw.zip(cx) {
        for i in 0..8 {
            acc[i] += bf16_to_f32(a[i]) * b[i];
        }
    }
    let mut s = (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
    for (a, b) in rw.iter().zip(rx) {
        s += bf16_to_f32(*a) * b;
    }
    s
}

/// Dot product of one int8 row with an f32 vector. Each group of 32 weights shares one scale.
/// The weights are dequantized on the fly, so the memory read per weight is 1 byte plus 4/32 for the scale.
#[inline]
pub fn dot_q8(q: &[i8], scales: &[f32], x: &[f32]) -> f32 {
    debug_assert_eq!(q.len(), x.len());
    debug_assert_eq!(q.len(), scales.len() * Q8_GROUP);
    let mut acc = [0f32; 8];
    for ((qg, xg), &sc) in q.chunks_exact(Q8_GROUP).zip(x.chunks_exact(Q8_GROUP)).zip(scales) {
        for k in 0..Q8_GROUP / 8 {
            let o = k * 8;
            for i in 0..8 {
                acc[i] += (qg[o + i] as f32 * sc) * xg[o + i];
            }
        }
    }
    (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

fn rows_into(out: &mut [f32], first_row: usize, w: &Mat, x: &[f32]) {
    let c = w.cols;
    match w.data {
        Data::F32(d) => {
            for (i, o) in out.iter_mut().enumerate() {
                let r = first_row + i;
                *o = dot_f32(&d[r * c..(r + 1) * c], x);
            }
        }
        Data::BF16(d) => {
            for (i, o) in out.iter_mut().enumerate() {
                let r = first_row + i;
                *o = dot_bf16(&d[r * c..(r + 1) * c], x);
            }
        }
        Data::Q8 { q, s } => {
            let g = c / Q8_GROUP;
            for (i, o) in out.iter_mut().enumerate() {
                let r = first_row + i;
                *o = dot_q8(&q[r * c..(r + 1) * c], &s[r * g..(r + 1) * g], x);
            }
        }
    }
}

/// Which kernel int8 weights use. The integer path quantizes the activations too (one scale per 32 values) and
/// multiplies int8 by int8 into int32. It is the default when the CPU has AVX2 (hand-written kernel below).
/// Without AVX2 the f32-activation kernel is the default, because the compiler's auto-vectorized integer loop was
/// slower on one machine and faster on another. `MINIINFER_Q8=int` or `=f32` forces a choice, to compare them.
fn q8_integer_path() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("MINIINFER_Q8").as_deref() {
        Ok("int") => true,
        Ok("f32") => false,
        _ => has_avx2(),
    })
}

/// Name of the int8 kernel in use, for the start-up line.
pub fn q8_kernel_name() -> &'static str {
    match (q8_integer_path(), has_avx2()) {
        (true, true) => "int8 x int8, AVX2",
        (true, false) => "int8 x int8, portable",
        (false, _) => "int8 x f32",
    }
}

/// Portable version of the int8 x int8 dot product (reference for the SIMD version).
#[inline]
pub fn dot_q8_q8_scalar(wq: &[i8], ws: &[f32], xq: &[i8], xs: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    for (((wg, xg), &sw), &sx) in wq.chunks_exact(Q8_GROUP).zip(xq.chunks_exact(Q8_GROUP)).zip(ws).zip(xs) {
        let mut isum = [0i32; 8];
        for k in 0..Q8_GROUP / 8 {
            let o = k * 8;
            for i in 0..8 {
                isum[i] += (wg[o + i] as i16 * xg[o + i] as i16) as i32;
            }
        }
        let sc = sw * sx;
        for i in 0..8 {
            acc[i] += isum[i] as f32 * sc;
        }
    }
    (acc[0] + acc[4]) + (acc[1] + acc[5]) + ((acc[2] + acc[6]) + (acc[3] + acc[7]))
}

/// True when this CPU has the AVX2 and FMA instructions the hand-written kernel needs.
pub fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static OK: OnceLock<bool> = OnceLock::new();
        *OK.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Dot product of an int8 weight row with an int8-quantized activation vector. Uses AVX2 when available.
#[inline]
pub fn dot_q8_q8(wq: &[i8], ws: &[f32], xq: &[i8], xs: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            assert!(wq.len() == ws.len() * Q8_GROUP && xq.len() == wq.len() && xs.len() == ws.len());
            // SAFETY: the CPU supports avx2+fma (checked above) and every pointer read below stays inside the slices
            // (lengths asserted above: `ws.len()` groups of 32 values).
            return unsafe { dot_q8_q8_avx2(wq, ws, xq, xs) };
        }
    }
    dot_q8_q8_scalar(wq, ws, xq, xs)
}

/// The same trick llama.cpp uses for Q8_0 x Q8_0: `maddubs` multiplies unsigned bytes by signed bytes, so the
/// weight's absolute value goes in the first operand and the activation takes the weight's sign. Products of two
/// int8 values (at most 127 * 127) summed in pairs fit in 16 bits, so nothing saturates.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q8_q8_avx2(wq: &[i8], ws: &[f32], xq: &[i8], xs: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let ones = _mm256_set1_epi16(1);
    for g in 0..ws.len() {
        let w = _mm256_loadu_si256(wq.as_ptr().add(g * Q8_GROUP) as *const __m256i);
        let x = _mm256_loadu_si256(xq.as_ptr().add(g * Q8_GROUP) as *const __m256i);
        let abs_w = _mm256_sign_epi8(w, w);
        let x_signed = _mm256_sign_epi8(x, w);
        let pairs = _mm256_maddubs_epi16(abs_w, x_signed);
        let sums = _mm256_madd_epi16(pairs, ones);
        let scale = _mm256_set1_ps(*ws.get_unchecked(g) * *xs.get_unchecked(g));
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums), scale, acc);
    }
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    _mm_cvtss_f32(s)
}

/// Split the output rows into chunks and run `f(chunk, first_row)` on the pool's threads.
fn par_rows(pool: &Pool, out: &mut [f32], cols: usize, f: &(dyn Fn(&mut [f32], usize) + Sync)) {
    let rows = out.len();
    if rows * cols < PAR_THRESHOLD || pool.threads() == 1 {
        f(out, 0);
        return;
    }
    let ptr = SendPtr(out.as_mut_ptr());
    pool.run(rows.div_ceil(ROWS_PER_TASK), &|c| {
        let start = c * ROWS_PER_TASK;
        let end = (start + ROWS_PER_TASK).min(rows);
        // Chunks cover disjoint row ranges, so no two threads write the same element.
        let chunk = unsafe { std::slice::from_raw_parts_mut(ptr.get().add(start), end - start) };
        f(chunk, start);
    });
}

/// `out = W x`, split across the pool's threads when the matrix is large enough to pay for it.
pub fn matvec_in(pool: &Pool, out: &mut [f32], w: &Mat, x: &[f32]) {
    matvec_mode(pool, out, w, x, q8_integer_path())
}

/// Like `matvec_in`, with the int8 kernel chosen explicitly (`integer` only matters for int8 weights).
pub fn matvec_mode(pool: &Pool, out: &mut [f32], w: &Mat, x: &[f32], integer: bool) {
    debug_assert_eq!(out.len(), w.rows);
    debug_assert_eq!(x.len(), w.cols);
    if let Data::Q8 { q, s } = w.data {
        if integer {
            let c = w.cols;
            let g = c / Q8_GROUP;
            let mut xq = vec![0i8; c];
            let mut xs = vec![0f32; g];
            quantize_row(x, &mut xq, &mut xs);
            let (xq, xs) = (&xq[..], &xs[..]);
            par_rows(pool, out, c, &|o, r0| {
                for (i, v) in o.iter_mut().enumerate() {
                    let r = r0 + i;
                    *v = dot_q8_q8(&q[r * c..(r + 1) * c], &s[r * g..(r + 1) * g], xq, xs);
                }
            });
            return;
        }
    }
    par_rows(pool, out, w.cols, &|o, r0| rows_into(o, r0, w, x));
}

pub fn matvec(out: &mut [f32], w: &Mat, x: &[f32]) {
    matvec_in(pool::global(), out, w, x)
}

/// Same result as `matvec`, but one thread and one scalar accumulator. Used as the benchmark baseline.
pub fn matvec_naive_f32(out: &mut [f32], w: &[f32], rows: usize, cols: usize, x: &[f32]) {
    for r in 0..rows {
        let mut s = 0f32;
        for c in 0..cols {
            s += w[r * cols + c] * x[c];
        }
        out[r] = s;
    }
}

/// Same result, one thread, SIMD-friendly accumulators.
pub fn matvec_simd_f32(out: &mut [f32], w: &[f32], rows: usize, cols: usize, x: &[f32]) {
    for r in 0..rows {
        out[r] = dot_f32(&w[r * cols..(r + 1) * cols], x);
    }
}

pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
}

pub fn softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0f32;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    let inv = 1.0 / s;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Rotary position embedding using the Hugging Face "rotate half" layout: dimension `i` pairs with `i + hd/2`.
pub fn rope(v: &mut [f32], heads: usize, hd: usize, cos: &[f32], sin: &[f32]) {
    let half = hd / 2;
    for h in 0..heads {
        let b = &mut v[h * hd..(h + 1) * hd];
        for i in 0..half {
            let (x0, x1) = (b[i], b[i + half]);
            b[i] = x0 * cos[i] - x1 * sin[i];
            b[i + half] = x1 * cos[i] + x0 * sin[i];
        }
    }
}
