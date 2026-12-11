//! Model providers for Lumo Code.
//!
//! Every provider turns a [`ChatRequest`] into a stream of [`StreamEvent`]s delivered over a
//! channel. Dropping the receiver cancels the request.

mod chat;
mod hermes;
mod mock;
mod models;
mod presets;
pub mod privacy;
mod sse;

pub use chat::{ChatCompletions, LumoExtensions, RESERVED_BODY_FIELDS, RESERVED_LUMO_BODY_FIELDS};
pub use hermes::HermesProvider;
pub use mock::{MockProvider, MockScript};
pub use models::{ModelInfo, parse_models};
pub use presets::{
    LUMO_API_BASE_URL, LUMO_CHAT_COMPLETIONS_URL, PRESETS, Preset, ProviderConfig, load_providers,
};
pub use privacy::{
    ENTITIES as PII_ENTITIES, Hit, ML_ENTITIES, MlConfig, PrivacyConfig, PrivacyProvider,
    Recognizer,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::mpsc;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Raw JSON arguments as produced by the model.
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum ChatMessage {
    System {
        content: String,
    },
    User {
        content: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        images: Vec<Image>,
    },
    Assistant {
        content: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<ToolCall>,
    },
    Tool {
        tool_call_id: String,
        content: String,
    },
}

/// An image attached to a user message.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
pub struct Image {
    /// e.g. `image/png`.
    pub media_type: String,
    /// Base64-encoded image bytes.
    pub data: String,
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Image({}, {} base64 chars)",
            self.media_type,
            self.data.len()
        )
    }
}

impl ChatMessage {
    pub fn user(content: impl Into<String>) -> Self {
        ChatMessage::User {
            content: content.into(),
            images: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema for the arguments object.
    pub parameters: Value,
}

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<ToolSpec>,
    /// Built-in server tools to enable by name (Lumo only, e.g. `web_search`).
    pub server_tools: Vec<String>,
    pub reasoning: bool,
    /// Send the tools but have the model call none (`tool_choice: "none"`): a last step that
    /// must answer keeps the prompt the steps before it sent, and the provider's cache of it.
    pub no_tool_calls: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RemainingLimits {
    pub lite: Option<u64>,
    pub max: Option<u64>,
    pub images: Option<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub remaining_limits: Option<RemainingLimits>,
    /// How much of the prompt the server had cached, as OpenAI and vLLM report it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    /// Whatever else the server reported, kept for the session's record: a server that reports
    /// its cache some other way shows it there.
    #[serde(flatten, default, skip_serializing_if = "serde_json::Map::is_empty")]
    pub other: serde_json::Map<String, serde_json::Value>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PromptTokensDetails {
    /// Prompt tokens the server reused from an earlier request with the same start.
    #[serde(default)]
    pub cached_tokens: Option<u64>,
}

impl Usage {
    /// Prompt tokens the server had cached, if it says.
    pub fn cached_tokens(&self) -> Option<u64> {
        self.prompt_tokens_details.as_ref()?.cached_tokens
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    ToolCalls,
    Length,
    ContentFilter,
    Other,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    /// The serving model reported by the backend.
    Model(String),
    Text(String),
    Reasoning(String),
    /// A client tool call has started streaming (its name is known).
    ToolCallStarted {
        id: String,
        name: String,
    },
    /// A server-side tool (e.g. web search) was run by the backend.
    ServerTool {
        name: String,
    },
    Usage(Usage),
    Finish {
        reason: FinishReason,
        tool_calls: Vec<ToolCall>,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum LlmError {
    #[error("HTTP {status}: {body}")]
    Http { status: u16, body: String },
    #[error("rate limited: {0}")]
    RateLimited(String),
    #[error("network: {0}")]
    Network(String),
    #[error("stream error: {0}")]
    Stream(String),
    #[error("encryption: {0}")]
    Crypto(String),
    #[error("configuration: {0}")]
    Config(String),
    #[error("bad image attachment: {0}")]
    Image(String),
}

impl LlmError {
    /// Whether the same request may well work a little later: a rate limit, the service being
    /// down or overloaded, the network, or the reply breaking off.
    pub fn is_transient(&self) -> bool {
        match self {
            Self::RateLimited(_) | Self::Network(_) | Self::Stream(_) => true,
            Self::Http { status, .. } => matches!(status, 408 | 500 | 502 | 503 | 504 | 529),
            Self::Crypto(_) | Self::Config(_) | Self::Image(_) => false,
        }
    }
}

pub type EventRx = mpsc::Receiver<Result<StreamEvent, LlmError>>;

pub type ModelsFuture =
    std::pin::Pin<Box<dyn std::future::Future<Output = Result<Vec<ModelInfo>, LlmError>> + Send>>;

/// A short random id for synthesised tool calls.
pub(crate) fn short_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..8].to_string()
}

pub trait Provider: Send + Sync {
    /// Short identifier shown in the UI (`lumo`, `openai`, `mock`).
    fn id(&self) -> &str;
    /// Whether requests are encrypted all the way to the inference server (U2L), not just over TLS.
    fn encrypted(&self) -> bool {
        false
    }
    /// Whether personal data is masked before requests leave this machine.
    fn privacy_guard(&self) -> bool {
        false
    }
    /// Whether the privacy guard also uses a name-finding model (whether or not it's on now).
    fn privacy_ml(&self) -> bool {
        false
    }
    /// Turn the privacy guard on or off. Returns false when this provider has no guard.
    fn set_privacy_guard(&self, _on: bool) -> bool {
        false
    }
    fn stream(&self, request: ChatRequest) -> EventRx;
    /// The models this provider serves; empty when it can't say.
    fn models(&self) -> ModelsFuture {
        Box::pin(async { Ok(Vec::new()) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outages_and_the_network_are_transient_bad_requests_are_not() {
        let http = |status| LlmError::Http {
            status,
            body: String::new(),
        };
        for e in [
            http(503),
            http(500),
            http(529),
            LlmError::RateLimited("slow down".into()),
            LlmError::Network("error sending request".into()),
            LlmError::Stream("An error occurred during generation.".into()),
        ] {
            assert!(e.is_transient(), "{e}");
        }
        for e in [
            http(400),
            http(401),
            http(404),
            LlmError::Config("no key".into()),
            LlmError::Crypto("bad key".into()),
        ] {
            assert!(!e.is_transient(), "{e}");
        }
    }
}
