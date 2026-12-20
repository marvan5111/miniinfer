//! Reads the Hugging Face `config.json` of a Llama-style model (Llama, Qwen2, SmolLM and similar).

use serde::Deserialize;
use std::path::Path;

/// Either `rope_scaling` (older files) or `rope_parameters` (newer files).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct RopeParams {
    pub rope_type: Option<String>,
    #[serde(rename = "type")]
    pub kind: Option<String>,
    pub rope_theta: Option<f32>,
    pub factor: Option<f32>,
    pub low_freq_factor: Option<f32>,
    pub high_freq_factor: Option<f32>,
    pub original_max_position_embeddings: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
    pub rms_norm_eps: f32,
    pub rope_theta: Option<f32>,
    pub rope_scaling: Option<RopeParams>,
    pub rope_parameters: Option<RopeParams>,
    pub vocab_size: usize,
    pub max_position_embeddings: Option<usize>,
    pub tie_word_embeddings: Option<bool>,
    pub eos_token_id: Option<serde_json::Value>,
}

/// The Llama-3 long-context frequency rescaling.
#[derive(Debug, Clone, Copy)]
pub struct Llama3Scaling {
    pub factor: f32,
    pub low_freq_factor: f32,
    pub high_freq_factor: f32,
    pub original_max_position: usize,
}

impl Config {
    pub fn load(dir: &Path) -> Result<Config, String> {
        let p = dir.join("config.json");
        let text = std::fs::read_to_string(&p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
        serde_json::from_str(&text).map_err(|e| format!("bad config.json: {e}"))
    }
    pub fn n_kv_heads(&self) -> usize {
        self.num_key_value_heads.unwrap_or(self.num_attention_heads)
    }
    pub fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(self.hidden_size / self.num_attention_heads)
    }
    pub fn tied(&self) -> bool {
        self.tie_word_embeddings.unwrap_or(false)
    }
    pub fn theta(&self) -> f32 {
        self.rope_theta
            .or(self.rope_parameters.as_ref().and_then(|r| r.rope_theta))
            .or(self.rope_scaling.as_ref().and_then(|r| r.rope_theta))
            .unwrap_or(10000.0)
    }
    /// Only the "llama3" scaling is implemented. Other types are reported as an error by the model loader.
    pub fn rope_kind(&self) -> Option<String> {
        let r = self.rope_scaling.as_ref().or(self.rope_parameters.as_ref())?;
        let k = r.rope_type.clone().or(r.kind.clone())?;
        if k == "default" {
            None
        } else {
            Some(k)
        }
    }
    pub fn llama3_scaling(&self) -> Option<Llama3Scaling> {
        if self.rope_kind().as_deref() != Some("llama3") {
            return None;
        }
        let r = self.rope_scaling.as_ref().or(self.rope_parameters.as_ref())?;
        Some(Llama3Scaling {
            factor: r.factor?,
            low_freq_factor: r.low_freq_factor?,
            high_freq_factor: r.high_freq_factor?,
            original_max_position: r.original_max_position_embeddings?,
        })
    }
    pub fn eos_ids(&self) -> Vec<u32> {
        ids_from(self.eos_token_id.as_ref())
    }
}

pub fn ids_from(v: Option<&serde_json::Value>) -> Vec<u32> {
    match v {
        Some(serde_json::Value::Number(n)) => n.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
        Some(serde_json::Value::Array(a)) => a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect(),
        _ => vec![],
    }
}
