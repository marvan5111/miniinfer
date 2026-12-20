//! Memory-mapped safetensors loading.
//!
//! The weight file is mapped, not read: start-up is near instant and the operating system pages
//! weights in on first use and can drop them again under memory pressure. Matrices stay in their
//! stored precision (f32 or bf16) and are converted to f32 inside the matmul kernel.

use memmap2::Mmap;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    BF16,
}

#[derive(Debug, Deserialize)]
struct RawInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    start: usize,
    end: usize,
}

/// A borrowed view of a weight matrix of shape `[rows, cols]`, row-major (Hugging Face `[out, in]`).
/// Weights per int8 quantization group; each group shares one f32 scale.
pub const Q8_GROUP: usize = 32;

#[derive(Clone, Copy)]
pub enum Data<'a> {
    F32(&'a [f32]),
    BF16(&'a [u16]),
    /// int8 values (`rows * cols`) and one scale per group of 32 (`rows * cols / 32`).
    Q8 {
        q: &'a [i8],
        s: &'a [f32],
    },
}

#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub data: Data<'a>,
    pub rows: usize,
    pub cols: usize,
}

#[inline(always)]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

impl<'a> Mat<'a> {
    /// Copy row `r` into `out` as f32 (used for embedding lookup).
    pub fn row_into(&self, r: usize, out: &mut [f32]) {
        let c = self.cols;
        match self.data {
            Data::F32(w) => out.copy_from_slice(&w[r * c..(r + 1) * c]),
            Data::BF16(w) => {
                for (o, &b) in out.iter_mut().zip(&w[r * c..(r + 1) * c]) {
                    *o = bf16_to_f32(b);
                }
            }
            Data::Q8 { q, s } => {
                let g = c / Q8_GROUP;
                for (j, o) in out.iter_mut().enumerate() {
                    *o = q[r * c + j] as f32 * s[r * g + j / Q8_GROUP];
                }
            }
        }
    }

    /// Bytes this matrix occupies in memory.
    pub fn bytes(&self) -> usize {
        match self.data {
            Data::F32(w) => w.len() * 4,
            Data::BF16(w) => w.len() * 2,
            Data::Q8 { q, s } => q.len() + s.len() * 4,
        }
    }
}

/// Quantize a row-major f32 matrix to int8 with one scale per group of 32 along each row.
/// Each value is rounded to the nearest multiple of `scale = max|group| / 127`, so the error per value is at most `scale / 2`.
pub fn quantize_f32_rows(w: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(cols % Q8_GROUP, 0);
    let g = cols / Q8_GROUP;
    let mut q = vec![0i8; rows * cols];
    let mut s = vec![0f32; rows * g];
    for r in 0..rows {
        quantize_row(&w[r * cols..(r + 1) * cols], &mut q[r * cols..(r + 1) * cols], &mut s[r * g..(r + 1) * g]);
    }
    (q, s)
}

pub fn quantize_row(row: &[f32], q: &mut [i8], s: &mut [f32]) {
    for (gi, grp) in row.chunks_exact(Q8_GROUP).enumerate() {
        let amax = grp.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = amax / 127.0;
        s[gi] = scale;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        for (j, v) in grp.iter().enumerate() {
            q[gi * Q8_GROUP + j] = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
}

enum Owned {
    F32(Vec<f32>),
    BF16(Vec<u16>),
    Q8(Vec<i8>, Vec<f32>),
}

pub struct Weights {
    mmap: Mmap,
    data_start: usize,
    pub tensors: HashMap<String, TensorInfo>,
    /// Tensors whose bytes were not aligned inside the file are copied here (rare).
    owned: HashMap<String, Owned>,
}

impl Weights {
    pub fn open(dir: &Path) -> Result<Weights, String> {
        let path = dir.join("model.safetensors");
        let file = File::open(&path).map_err(|e| format!("cannot open {} ({e}). Sharded checkpoints are not supported yet.", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;
        if mmap.len() < 8 {
            return Err("file too small to be safetensors".into());
        }
        let hlen = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let data_start = 8 + hlen;
        if data_start > mmap.len() {
            return Err("corrupt safetensors header length".into());
        }
        let header: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&mmap[8..data_start]).map_err(|e| format!("bad safetensors header: {e}"))?;
        let mut tensors = HashMap::new();
        for (name, v) in header {
            if name == "__metadata__" {
                continue;
            }
            let raw: RawInfo = serde_json::from_value(v).map_err(|e| format!("bad entry {name}: {e}"))?;
            let dtype = match raw.dtype.as_str() {
                "F32" => DType::F32,
                "BF16" => DType::BF16,
                other => return Err(format!("tensor {name} has dtype {other}; only F32 and BF16 are supported")),
            };
            let [s, e] = raw.data_offsets;
            let n: usize = raw.shape.iter().product();
            let width = if dtype == DType::F32 { 4 } else { 2 };
            if e < s || data_start + e > mmap.len() || e - s != n * width {
                return Err(format!("tensor {name} has inconsistent offsets"));
            }
            tensors.insert(
                name,
                TensorInfo {
                    dtype,
                    shape: raw.shape,
                    start: s,
                    end: e,
                },
            );
        }
        let mut w = Weights {
            mmap,
            data_start,
            tensors,
            owned: HashMap::new(),
        };
        w.fix_alignment();
        Ok(w)
    }

    fn bytes(&self, t: &TensorInfo) -> &[u8] {
        &self.mmap[self.data_start + t.start..self.data_start + t.end]
    }

    fn fix_alignment(&mut self) {
        let mut copies = vec![];
        for (name, t) in &self.tensors {
            let b = self.bytes(t);
            match t.dtype {
                DType::F32 => {
                    let (p, _, s) = unsafe { b.align_to::<f32>() };
                    if !p.is_empty() || !s.is_empty() {
                        let v = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                        copies.push((name.clone(), Owned::F32(v)));
                    }
                }
                DType::BF16 => {
                    let (p, _, s) = unsafe { b.align_to::<u16>() };
                    if !p.is_empty() || !s.is_empty() {
                        let v = b.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect();
                        copies.push((name.clone(), Owned::BF16(v)));
                    }
                }
            }
        }
        self.owned.extend(copies);
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// A 2-D matrix view with no copy.
    pub fn mat(&self, name: &str) -> Result<Mat<'_>, String> {
        let t = self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        if t.shape.len() != 2 {
            return Err(format!("tensor {name} is not a matrix: shape {:?}", t.shape));
        }
        let (rows, cols) = (t.shape[0], t.shape[1]);
        let data = if let Some(o) = self.owned.get(name) {
            match o {
                Owned::F32(v) => Data::F32(v),
                Owned::BF16(v) => Data::BF16(v),
                Owned::Q8(q, s) => Data::Q8 { q, s },
            }
        } else {
            let b = self.bytes(t);
            match t.dtype {
                DType::F32 => Data::F32(unsafe { b.align_to::<f32>().1 }),
                DType::BF16 => Data::BF16(unsafe { b.align_to::<u16>().1 }),
            }
        };
        Ok(Mat { data, rows, cols })
    }

    /// A 1-D tensor converted to f32 (norm weights and biases are small).
    pub fn vec_f32(&self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        let t = self.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        let n: usize = t.shape.iter().product();
        if n != len {
            return Err(format!("tensor {name} has {n} values, expected {len}"));
        }
        let m = Mat {
            data: match self.owned.get(name) {
                Some(Owned::F32(v)) => Data::F32(v),
                Some(Owned::BF16(v)) => Data::BF16(v),
                Some(Owned::Q8(..)) => return Err(format!("tensor {name} is quantized and cannot be read as a vector")),
                None => {
                    let b = self.bytes(t);
                    match t.dtype {
                        DType::F32 => Data::F32(unsafe { b.align_to::<f32>().1 }),
                        DType::BF16 => Data::BF16(unsafe { b.align_to::<u16>().1 }),
                    }
                }
            },
            rows: 1,
            cols: n,
        };
        let mut out = vec![0f32; n];
        m.row_into(0, &mut out);
        Ok(out)
    }

    /// Convert every large matrix whose row length is a multiple of 32 to int8.
    /// Returns (tensors converted, bytes before, bytes after). Vectors (norms, biases) stay as they are.
    /// This reads each weight once; the converted copy lives in ordinary memory, the original stays mapped.
    pub fn quantize_q8(&mut self, pool: &crate::pool::Pool) -> (usize, usize, usize) {
        let mut names: Vec<String> = self
            .tensors
            .iter()
            .filter(|(n, t)| t.shape.len() == 2 && t.shape[1] % Q8_GROUP == 0 && !self.owned.contains_key(*n))
            .map(|(n, _)| n.clone())
            .collect();
        names.sort();
        let (mut before, mut after) = (0usize, 0usize);
        let mut done = vec![];
        for name in names {
            let m = self.mat(&name).expect("listed tensor");
            let (rows, cols) = (m.rows, m.cols);
            let g = cols / Q8_GROUP;
            let mut q = vec![0i8; rows * cols];
            let mut sc = vec![0f32; rows * g];
            let (qp, sp) = (crate::pool::SendPtr(q.as_mut_ptr()), crate::pool::SendPtr(sc.as_mut_ptr()));
            const ROWS_PER_JOB: usize = 32;
            pool.run(rows.div_ceil(ROWS_PER_JOB), &|job| {
                let (r0, r1) = (job * ROWS_PER_JOB, ((job + 1) * ROWS_PER_JOB).min(rows));
                let mut buf = vec![0f32; cols];
                for r in r0..r1 {
                    m.row_into(r, &mut buf);
                    // each row writes only its own slice of the outputs
                    let qr = unsafe { std::slice::from_raw_parts_mut(qp.get().add(r * cols), cols) };
                    let sr = unsafe { std::slice::from_raw_parts_mut(sp.get().add(r * g), g) };
                    quantize_row(&buf, qr, sr);
                }
            });
            before += m.bytes();
            after += q.len() + sc.len() * 4;
            done.push((name, q, sc));
        }
        let n = done.len();
        for (name, q, sc) in done {
            self.owned.insert(name, Owned::Q8(q, sc));
        }
        (n, before, after)
    }

    pub fn mapped_bytes(&self) -> usize {
        self.mmap.len()
    }
}
