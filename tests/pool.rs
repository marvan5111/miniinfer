//! The thread pool contains `unsafe` code, so it gets its own stress tests.

use miniinfer::kernels::{matvec_in, matvec_naive_f32};
use miniinfer::pool::Pool;
use miniinfer::weights::{bf16_to_f32, Data, Mat};
use std::sync::atomic::{AtomicUsize, Ordering::*};

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

#[test]
fn every_chunk_runs_exactly_once() {
    for threads in [1, 2, 3, 8] {
        let pool = Pool::new(threads);
        let hits: Vec<AtomicUsize> = (0..1000).map(|_| AtomicUsize::new(0)).collect();
        pool.run(1000, &|c| {
            hits[c].fetch_add(1, SeqCst);
        });
        assert!(hits.iter().all(|h| h.load(SeqCst) == 1), "threads={threads}");
    }
}

#[test]
fn many_short_jobs_do_not_hang_or_lose_work() {
    // 8 threads on a small machine is oversubscribed on purpose.
    let pool = Pool::new(8);
    let sum = AtomicUsize::new(0);
    for round in 0..20_000 {
        pool.run(7, &|c| {
            sum.fetch_add(c + 1, Relaxed);
        });
        if round % 5000 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(3)); // let workers go idle, then wake them
        }
    }
    assert_eq!(sum.load(SeqCst), 20_000 * 28);
}

#[test]
fn parallel_matvec_matches_serial_f32_and_bf16() {
    let mut seed = 42;
    for (rows, cols) in [(300usize, 300usize), (301, 257), (1000, 96), (49, 2000)] {
        let w: Vec<f32> = (0..rows * cols).map(|_| lcg(&mut seed)).collect();
        let x: Vec<f32> = (0..cols).map(|_| lcg(&mut seed)).collect();
        let mut want = vec![0f32; rows];
        matvec_naive_f32(&mut want, &w, rows, cols, &x);
        let wb: Vec<u16> = w.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
        let wb_f32: Vec<f32> = wb.iter().map(|b| bf16_to_f32(*b)).collect();
        let mut want_b = vec![0f32; rows];
        matvec_naive_f32(&mut want_b, &wb_f32, rows, cols, &x);
        for threads in [1, 2, 5] {
            let pool = Pool::new(threads);
            let mut got = vec![0f32; rows];
            matvec_in(
                &pool,
                &mut got,
                &Mat {
                    data: Data::F32(&w),
                    rows,
                    cols,
                },
                &x,
            );
            let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(d < 1e-3, "f32 {rows}x{cols} threads={threads}: diff {d}");
            let mut got_b = vec![0f32; rows];
            matvec_in(
                &pool,
                &mut got_b,
                &Mat {
                    data: Data::BF16(&wb),
                    rows,
                    cols,
                },
                &x,
            );
            let d = got_b.iter().zip(&want_b).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(d < 1e-3, "bf16 {rows}x{cols} threads={threads}: diff {d}");
        }
    }
}

#[test]
fn a_panicking_job_is_reported_and_the_pool_survives() {
    let pool = Pool::new(3);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.run(10, &|c| {
            if c == 4 {
                panic!("boom");
            }
        })
    }));
    assert!(r.is_err());
    let n = AtomicUsize::new(0);
    pool.run(10, &|_| {
        n.fetch_add(1, SeqCst);
    });
    assert_eq!(n.load(SeqCst), 10);
}

#[test]
fn concurrent_callers_are_serialized() {
    let pool = Pool::new(3);
    let total = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                for _ in 0..500 {
                    pool.run(5, &|_| {
                        total.fetch_add(1, Relaxed);
                    });
                }
            });
        }
    });
    assert_eq!(total.load(SeqCst), 4 * 500 * 5);
}
