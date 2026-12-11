//! Named OpenAI-compatible endpoints. Built-in presets can be overridden, and new providers
//! added, in `$LUMO_HOME/providers.json`:
//!
//! ```json
//! { "providers": { "groq": { "base_url": "https://api.groq.com/openai/v1",
//!                            "api_key_env": "GROQ_API_KEY", "model": "qwen-qwq-32b",
//!                            "context_window": 131072,
//!                            "extra_body": { "temperature": 0.6 } } } }
//! ```

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::chat::{RESERVED_BODY_FIELDS, RESERVED_LUMO_BODY_FIELDS};
use crate::{ChatCompletions, LlmError, LumoExtensions};

pub struct Preset {
    pub name: &'static str,
    pub base_url: &'static str,
    pub api_key_env: Option<&'static str>,
    pub model: Option<&'static str>,
    pub lumo: bool,
}

pub const LUMO_API_BASE_URL: &str = "https://lumo.proton.me/api/ai/v1";
pub const LUMO_CHAT_COMPLETIONS_URL: &str = "https://lumo-api.proton.me/v1/chat/completions";

pub const PRESETS: &[Preset] = &[
    Preset {
        name: "lumo",
        base_url: LUMO_API_BASE_URL,
        api_key_env: Some("LUMO_API_KEY"),
        model: Some("lumo-lite"),
        lumo: true,
    },
    Preset {
        // Anthropic's OpenAI-compatible endpoint.
        name: "anthropic",
        base_url: "https://api.anthropic.com/v1",
        api_key_env: Some("ANTHROPIC_API_KEY"),
        model: None,
        lumo: false,
    },
    Preset {
        name: "openai",
        base_url: "https://api.openai.com/v1",
        api_key_env: Some("OPENAI_API_KEY"),
        model: None,
        lumo: false,
    },
    Preset {
        name: "openrouter",
        base_url: "https://openrouter.ai/api/v1",
        api_key_env: Some("OPENROUTER_API_KEY"),
        model: None,
        lumo: false,
    },
    Preset {
        name: "ollama",
        base_url: "http://localhost:11434/v1",
        api_key_env: None,
        model: None,
        lumo: false,
    },
    Preset {
        name: "lmstudio",
        base_url: "http://localhost:1234/v1",
        api_key_env: None,
        model: None,
        lumo: false,
    },
];

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProviderConfig {
    pub base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// Discouraged (prefer `api_key_env`), but convenient for local servers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Tokens of prompt plus reply the model can hold, for a provider that doesn't say one in
    /// `GET /models`. Without it Lumo's default of 128k is assumed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    /// Enable Lumo's request extensions (U2L encryption, server tools).
    #[serde(default)]
    pub lumo: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    /// Fields added to every `/chat/completions` request body, e.g. a model's reasoning effort.
    /// They may not name a field Lumo Code sets itself (see [`ProviderConfig::validate`]).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_body: BTreeMap<String, serde_json::Value>,
}

impl ProviderConfig {
    pub fn api_key(&self) -> Option<String> {
        self.api_key
            .clone()
            .or_else(|| {
                self.api_key_env
                    .as_ref()
                    .and_then(|v| std::env::var(v).ok())
            })
            .filter(|k| !k.is_empty())
    }

    /// Rejects `extra_body` fields that would collide with ones Lumo Code sets.
    pub fn validate(&self) -> Result<(), String> {
        let lumo_only: &[&str] = if self.lumo {
            RESERVED_LUMO_BODY_FIELDS
        } else {
            &[]
        };
        let clash: Vec<&str> = self
            .extra_body
            .keys()
            .map(String::as_str)
            .filter(|k| RESERVED_BODY_FIELDS.contains(k) || lumo_only.contains(k))
            .collect();
        if clash.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "extra_body can't set {}: Lumo Code sets {} itself",
                clash.join(", "),
                if clash.len() == 1 { "it" } else { "them" }
            ))
        }
    }

    pub fn build(&self, name: &str, api_key: Option<String>, u2l: bool) -> ChatCompletions {
        let mut c = ChatCompletions::new(name, &self.base_url, api_key.or_else(|| self.api_key()));
        if self.lumo {
            c = c.with_lumo(LumoExtensions { u2l });
        }
        for (k, v) in &self.headers {
            c = c.with_header(k, v);
        }
        for (k, v) in &self.extra_body {
            c = c.with_extra_body(k, v.clone());
        }
        c
    }
}

#[derive(Deserialize)]
struct File {
    #[serde(default)]
    providers: BTreeMap<String, ProviderConfig>,
}

/// Built-in presets merged with the user's `providers.json` (if present).
pub fn load_providers(path: &Path) -> Result<BTreeMap<String, ProviderConfig>, LlmError> {
    let mut all: BTreeMap<String, ProviderConfig> = PRESETS
        .iter()
        .map(|p| {
            (
                p.name.to_string(),
                ProviderConfig {
                    base_url: p.base_url.into(),
                    api_key_env: p.api_key_env.map(Into::into),
                    api_key: None,
                    model: p.model.map(Into::into),
                    context_window: None,
                    lumo: p.lumo,
                    headers: BTreeMap::new(),
                    extra_body: BTreeMap::new(),
                },
            )
        })
        .collect();
    match std::fs::read_to_string(path) {
        Ok(text) => {
            let file: File = serde_json::from_str(&text)
                .map_err(|e| LlmError::Config(format!("{}: {e}", path.display())))?;
            for (name, cfg) in &file.providers {
                cfg.validate().map_err(|e| {
                    LlmError::Config(format!("{}: provider `{name}`: {e}", path.display()))
                })?;
            }
            all.extend(file.providers);
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(LlmError::Config(format!("{}: {e}", path.display()))),
    }
    Ok(all)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_file_overrides_and_extends() {
        let dir = std::env::temp_dir().join(format!("lumo-presets-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("providers.json");
        std::fs::write(
            &path,
            r#"{"providers": {"groq": {"base_url": "https://api.groq.com/openai/v1", "model": "m",
                                       "context_window": 65536},
                              "ollama": {"base_url": "http://gpu-box:11434/v1"}}}"#,
        )
        .unwrap();
        let all = load_providers(&path).unwrap();
        assert_eq!(all["groq"].model.as_deref(), Some("m"));
        assert_eq!(all["groq"].context_window, Some(65_536));
        assert_eq!(all["ollama"].base_url, "http://gpu-box:11434/v1");
        assert_eq!(all["ollama"].context_window, None);
        assert!(all["lumo"].lumo);
        assert_eq!(
            all["lumo"].build("lumo", None, true).url(),
            "https://lumo.proton.me/api/ai/v1/chat/completions"
        );
        assert!(
            load_providers(&dir.join("missing.json"))
                .unwrap()
                .contains_key("openai")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn extra_body_is_loaded_and_checked_for_clashes() {
        let dir = std::env::temp_dir().join(format!("lumo-extra-body-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("providers.json");
        let load = |json: &str| {
            std::fs::write(&path, json).unwrap();
            load_providers(&path)
        };

        let all = load(
            r#"{"providers": {"claude": {"base_url": "https://x/v1",
                "extra_body": {"output_config": {"effort": "medium"}, "reasoning_effort": "high"}}}}"#,
        )
        .unwrap();
        assert_eq!(
            all["claude"].extra_body["output_config"],
            serde_json::json!({"effort": "medium"})
        );

        let e = load(
            r#"{"providers": {"bad": {"base_url": "https://x/v1",
                "extra_body": {"messages": [], "tools": []}}}}"#,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(
            e.contains("provider `bad`") && e.contains("messages, tools"),
            "{e}"
        );

        let e = load(
            r#"{"providers": {"lumo": {"base_url": "https://x/v1", "lumo": true,
                "extra_body": {"reasoning_effort": "low"}}}}"#,
        );
        assert!(e.is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}
