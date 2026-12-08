use std::sync::Arc;
use std::time::Duration;

use gst::glib;
use reqwest::{Client, Url};

use crate::prompt::Message;

mod openai_chat;

#[derive(Clone, Copy, Debug, Default, Eq, glib::Enum, PartialEq)]
#[repr(i32)]
#[enum_type(name = "GstSmithVlmResponseFormat")]
pub(crate) enum ResponseFormat {
    #[default]
    #[enum_value(name = "Provider default", nick = "default")]
    Default = 0,
    #[enum_value(name = "Text", nick = "text")]
    Text = 1,
    #[enum_value(name = "JSON object", nick = "json-object")]
    JsonObject = 2,
    #[enum_value(name = "JSON schema", nick = "json-schema")]
    JsonSchema = 3,
}

#[derive(Clone, Copy, Debug, Default, Eq, glib::Enum, PartialEq)]
#[repr(i32)]
#[enum_type(name = "GstSmithVlmTokenLimitMode")]
pub(crate) enum TokenLimitMode {
    #[default]
    #[enum_value(name = "Legacy", nick = "legacy")]
    Legacy = 0,
    #[enum_value(name = "Completion", nick = "completion")]
    Completion = 1,
}

#[derive(Clone, Copy, Debug, Default, Eq, glib::Enum, PartialEq)]
#[repr(i32)]
#[enum_type(name = "GstSmithVlmSamplingMode")]
pub(crate) enum SamplingMode {
    #[default]
    #[enum_value(name = "Configured", nick = "configured")]
    Configured = 0,
    #[enum_value(name = "Provider default", nick = "provider-default")]
    ProviderDefault = 1,
}

pub(crate) struct GenerationRequest {
    pub(crate) model: String,
    pub(crate) messages: Vec<Message>,
    pub(crate) max_tokens: u32,
    pub(crate) temperature: f64,
    pub(crate) top_p: f64,
    pub(crate) response_format: ResponseFormat,
    pub(crate) response_schema: Option<Arc<serde_json::Value>>,
    pub(crate) token_limit_mode: TokenLimitMode,
    pub(crate) sampling_mode: SamplingMode,
    pub(crate) reasoning_effort: Option<Arc<str>>,
}

pub(crate) struct Usage {
    pub(crate) prompt: Option<u64>,
    pub(crate) completion: Option<u64>,
    pub(crate) reasoning: Option<u64>,
}

pub(crate) struct GenerationResult {
    pub(crate) text: String,
    pub(crate) usage: Usage,
}

#[derive(Debug)]
pub(crate) enum BackendError {
    Timeout,
    Http {
        status: Option<u16>,
        body_bytes: Option<usize>,
        message: &'static str,
    },
    Response(&'static str),
}

#[expect(
    deprecated,
    reason = "Ring is the plugin's configured fallback when the host has no TLS provider"
)]
pub(crate) fn ensure_crypto_provider() -> Result<(), &'static str> {
    if rustls::crypto::CryptoProvider::get_default().is_none()
        && rustls::crypto::ring::default_provider()
            .install_default()
            .is_err()
        && rustls::crypto::CryptoProvider::get_default().is_none()
    {
        return Err("failed to install the TLS crypto provider");
    }
    Ok(())
}

pub(crate) async fn generate(
    client: &Client,
    endpoint: Url,
    api_key: Option<&str>,
    request: GenerationRequest,
    timeout: Duration,
) -> Result<GenerationResult, BackendError> {
    openai_chat::generate(client, endpoint, api_key, request, timeout).await
}
