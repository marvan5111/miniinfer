//! miniinfer: a small LLM inference engine.

pub mod chat;
pub mod config;
#[cfg(feature = "tokenizer")]
pub mod engine;
pub mod kernels;
pub mod model;
pub mod pool;
pub mod sampler;
#[cfg(feature = "server")]
pub mod server;
#[cfg(feature = "tokenizer")]
pub mod tokenizer;
pub mod weights;

/// Resident memory of this process in bytes (Linux), to show that memory-mapped weights stay cheap.
pub fn resident_bytes() -> Option<usize> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = s.lines().find(|l| l.starts_with("VmRSS:"))?;
    let kb: usize = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}
