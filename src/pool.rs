//! A small thread pool whose workers spin while they wait.
//!
//! Decoding one token runs about 200 short matrix-vector jobs, each lasting tens of microseconds.
//! A general-purpose pool puts idle threads to sleep between jobs, and waking a sleeping thread costs
//! more than the job itself (measured: with rayon, 8 threads decoded at 4.5 tokens/s while 2 threads
//! reached 22.7). Here the workers poll an atomic counter instead, the way llama.cpp's thread pool does.
//! After a short spin they yield, and after a longer idle spell they sleep, so an idle process stays quiet.
//!
//! One job is a range of chunk numbers. Every thread, including the caller, claims chunks from a shared
//! atomic counter until none are left, then all threads meet at a barrier.

use std::cell::UnsafeCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

type JobPtr = *const (dyn Fn(usize) + Sync + 'static);

struct Shared {
    generation: AtomicUsize,
    total: AtomicUsize,
    next: AtomicUsize,
    done: AtomicUsize,
    panicked: AtomicBool,
    job: UnsafeCell<Option<JobPtr>>,
}

// `job` is written only by the caller while no worker is running a job, and read by workers only
// after they observe the new generation (Acquire) that the caller published (Release).
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

impl Shared {
    /// Claim and run chunks until none are left.
    fn work(&self) {
        let job = unsafe { (*self.job.get()).expect("job missing") };
        let total = self.total.load(Relaxed);
        loop {
            let c = self.next.fetch_add(1, Relaxed);
            if c >= total {
                break;
            }
            if catch_unwind(AssertUnwindSafe(|| unsafe { (*job)(c) })).is_err() {
                self.panicked.store(true, Relaxed);
            }
        }
    }
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: usize,
    /// One job at a time: a second caller waits here.
    gate: Mutex<()>,
}

const SPINS: u32 = 3000;
const YIELDS: u32 = 400;

fn wait_step(spins: &mut u32) {
    *spins += 1;
    if *spins < SPINS {
        std::hint::spin_loop();
    } else if *spins < SPINS + YIELDS {
        std::thread::yield_now();
    } else {
        std::thread::sleep(Duration::from_micros(100));
    }
}

impl Pool {
    /// `threads` counts the calling thread, so `Pool::new(1)` runs everything inline.
    pub fn new(threads: usize) -> Pool {
        let workers = threads.max(1) - 1;
        let shared = Arc::new(Shared {
            generation: AtomicUsize::new(0),
            total: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            job: UnsafeCell::new(None),
        });
        for i in 0..workers {
            let sh = shared.clone();
            std::thread::Builder::new()
                .name(format!("miniinfer-{i}"))
                .spawn(move || {
                    let mut seen = 0usize;
                    let mut spins = 0u32;
                    loop {
                        let g = sh.generation.load(Acquire);
                        if g != seen {
                            seen = g;
                            spins = 0;
                            sh.work();
                            sh.done.fetch_add(1, Release);
                        } else {
                            wait_step(&mut spins);
                        }
                    }
                })
                .expect("cannot start worker thread");
        }
        Pool {
            shared,
            workers,
            gate: Mutex::new(()),
        }
    }

    pub fn threads(&self) -> usize {
        self.workers + 1
    }

    /// Run `f(0..total)` across all threads and return when every chunk is done.
    pub fn run(&self, total: usize, f: &(dyn Fn(usize) + Sync)) {
        if self.workers == 0 || total <= 1 {
            (0..total).for_each(f);
            return;
        }
        let _g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        let sh = &*self.shared;
        // The pointer is only used until this function returns, after every worker has reported done.
        let raw: *const (dyn Fn(usize) + Sync + '_) = f;
        let ptr: JobPtr = unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), JobPtr>(raw) };
        unsafe { *sh.job.get() = Some(ptr) };
        sh.total.store(total, Relaxed);
        sh.next.store(0, Relaxed);
        sh.done.store(0, Relaxed);
        sh.generation.fetch_add(1, Release);
        sh.work();
        let mut spins = 0u32;
        while sh.done.load(Acquire) < self.workers {
            wait_step(&mut spins);
        }
        if sh.panicked.swap(false, Relaxed) {
            panic!("a pool job panicked");
        }
    }
}

/// A raw pointer that jobs on different threads may write through, each to its own disjoint range.
pub struct SendPtr<T>(pub *mut T);
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    /// A method, so closures capture the whole wrapper (which is Sync) and not the raw field.
    pub fn get(&self) -> *mut T {
        self.0
    }
}

static GLOBAL: OnceLock<Pool> = OnceLock::new();

/// Choose the global pool size. Only the first call (or first use) has any effect.
pub fn init(threads: usize) {
    let _ = GLOBAL.set(Pool::new(threads));
}

/// Default: half the logical CPUs (they are usually hyper-threads that share memory bandwidth), at most 8.
pub fn default_threads() -> usize {
    if let Some(n) = std::env::var("MINIINFER_THREADS").ok().and_then(|s| s.parse::<usize>().ok()) {
        return n.max(1);
    }
    let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    (n / 2).clamp(1, 8)
}

pub fn global() -> &'static Pool {
    GLOBAL.get_or_init(|| Pool::new(default_threads()))
}

pub fn threads() -> usize {
    global().threads()
}
