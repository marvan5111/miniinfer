//! Text to token ids and back, using the Hugging Face `tokenizers` crate.
//! A from-scratch BPE tokenizer is a later milestone; this keeps the focus on the inference math first.

use std::path::Path;

pub struct Tok {
    inner: tokenizers::Tokenizer,
}

impl Tok {
    pub fn from_dir(dir: &Path) -> Result<Tok, String> {
        let p = dir.join("tokenizer.json");
        let inner = tokenizers::Tokenizer::from_file(&p).map_err(|e| format!("cannot load {}: {e}", p.display()))?;
        Ok(Tok { inner })
    }
    /// Adds the model's special tokens (for example the Llama-3 start-of-text token) when it defines them.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>, String> {
        let e = self.inner.encode(text, true).map_err(|e| e.to_string())?;
        Ok(e.get_ids().to_vec())
    }
    /// Encodes without adding special tokens. Special tokens written in the text (such as `<|im_start|>`) are still recognized.
    pub fn encode_raw(&self, text: &str) -> Result<Vec<u32>, String> {
        let e = self.inner.encode(text, false).map_err(|e| e.to_string())?;
        Ok(e.get_ids().to_vec())
    }
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }
    pub fn decode(&self, ids: &[u32]) -> String {
        self.inner.decode(ids, true).unwrap_or_default()
    }
}
