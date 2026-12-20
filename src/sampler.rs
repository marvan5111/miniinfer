//! Picking the next token: greedy, temperature, and top-p (nucleus) sampling.

use crate::kernels::softmax;

pub struct Sampler {
    pub temperature: f32,
    pub top_p: f32,
    rng: u64,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, seed: u64) -> Sampler {
        Sampler {
            temperature,
            top_p,
            rng: seed.wrapping_mul(0x9E3779B97F4A7C15) | 1,
        }
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        ((x.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / (1u64 << 24) as f32
    }

    /// `logits` is overwritten.
    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        if self.temperature <= 0.0 {
            return argmax(logits);
        }
        for l in logits.iter_mut() {
            *l /= self.temperature;
        }
        softmax(logits);
        if self.top_p >= 1.0 {
            return self.draw(logits.iter().enumerate().map(|(i, p)| (i, *p)).collect(), 1.0);
        }
        // Keep only candidates that could matter (at least 1e-4 of the best), sort them, cut at top_p.
        let best = logits.iter().cloned().fold(0.0, f32::max);
        let mut cand: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, p)| **p >= best * 1e-4)
            .map(|(i, p)| (i, *p))
            .collect();
        cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let mut cum = 0.0;
        let mut cut = cand.len();
        for (i, (_, p)) in cand.iter().enumerate() {
            cum += p;
            if cum >= self.top_p {
                cut = i + 1;
                break;
            }
        }
        cand.truncate(cut);
        let total: f32 = cand.iter().map(|c| c.1).sum();
        self.draw(cand, total)
    }

    fn draw(&mut self, cand: Vec<(usize, f32)>, total: f32) -> u32 {
        let mut r = self.next_f32() * total;
        for (i, p) in &cand {
            r -= p;
            if r <= 0.0 {
                return *i as u32;
            }
        }
        cand.last().map(|c| c.0 as u32).unwrap_or(0)
    }
}

pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] {
            best = i;
        }
    }
    best as u32
}
