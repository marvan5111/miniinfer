//! Chat templates: turning a list of messages into the prompt text a chat model was trained on.
//!
//! Only two common formats are implemented by hand (ChatML, used by Qwen2 and SmolLM2, and the Llama 3 format).
//! The `chat_template` in `tokenizer_config.json` is a Jinja program; this is not a Jinja interpreter, it only
//! recognizes which of the two formats the model uses.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Template {
    ChatMl,
    Llama3,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Template {
    pub fn parse(name: &str) -> Option<Template> {
        match name.to_ascii_lowercase().as_str() {
            "chatml" => Some(Template::ChatMl),
            "llama3" => Some(Template::Llama3),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Template::ChatMl => "chatml",
            Template::Llama3 => "llama3",
        }
    }

    /// Looks at the text of `tokenizer_config.json` and guesses the format from the markers in its `chat_template`.
    pub fn detect(tokenizer_config: &str) -> Option<Template> {
        let v: serde_json::Value = serde_json::from_str(tokenizer_config).ok()?;
        let t = match v.get("chat_template")? {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(), // some models store a list of named templates
        };
        if t.contains("<|im_start|>") {
            Some(Template::ChatMl)
        } else if t.contains("<|start_header_id|>") {
            Some(Template::Llama3)
        } else {
            None
        }
    }

    /// Token texts that end an assistant turn.
    pub fn stop_tokens(&self) -> &'static [&'static str] {
        match self {
            Template::ChatMl => &["<|im_end|>"],
            Template::Llama3 => &["<|eot_id|>", "<|end_of_text|>"],
        }
    }

    /// The prompt for the next assistant reply: every message, then the start of an assistant turn.
    pub fn render(&self, messages: &[Message]) -> String {
        let mut s = String::new();
        match self {
            Template::ChatMl => {
                for m in messages {
                    s.push_str("<|im_start|>");
                    s.push_str(&m.role);
                    s.push('\n');
                    s.push_str(&m.content);
                    s.push_str("<|im_end|>\n");
                }
                s.push_str("<|im_start|>assistant\n");
            }
            Template::Llama3 => {
                s.push_str("<|begin_of_text|>");
                for m in messages {
                    s.push_str("<|start_header_id|>");
                    s.push_str(&m.role);
                    s.push_str("<|end_header_id|>\n\n");
                    s.push_str(m.content.trim());
                    s.push_str("<|eot_id|>");
                }
                s.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(role: &str, content: &str) -> Message {
        Message {
            role: role.into(),
            content: content.into(),
        }
    }

    #[test]
    fn chatml_format() {
        let p = Template::ChatMl.render(&[m("system", "Be brief."), m("user", "Hi")]);
        assert_eq!(
            p,
            "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn llama3_format() {
        let p = Template::Llama3.render(&[m("user", "Hi"), m("assistant", "Hello"), m("user", "Bye")]);
        assert_eq!(
            p,
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\nHello<|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\nBye<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }

    #[test]
    fn detects_the_format_from_the_jinja_text() {
        let chatml = r#"{"chat_template": "{% for m in messages %}<|im_start|>{{m.role}}\n{{m.content}}<|im_end|>\n{% endfor %}"}"#;
        let llama = r#"{"chat_template": "<|start_header_id|>{{ m.role }}<|end_header_id|>"}"#;
        assert_eq!(Template::detect(chatml), Some(Template::ChatMl));
        assert_eq!(Template::detect(llama), Some(Template::Llama3));
        assert_eq!(Template::detect(r#"{"chat_template": "[INST] {{ x }} [/INST]"}"#), None);
        assert_eq!(Template::detect(r#"{"model_max_length": 10}"#), None);
        assert_eq!(Template::detect("not json"), None);
    }
}
