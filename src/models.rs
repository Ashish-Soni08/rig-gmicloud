//! Curated GMI Cloud model identifiers plus model-listing and credential-verification wires.

use rig_core::error::{EncodeError, ProviderError};
use rig_core::model::{ModelInfo, ModelList};
use rig_core::operation::{ModelListing, ModelPage, Verify, VerifyDecoder};
use rig_core::wire::document::Unreassembled;
use rig_core::wire::{
    Body, Decoder, Descriptor, Encoded, Flow, Framing, Mode, Out, Secret, Wire, WireEvent,
    WireFrame,
};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use crate::PROVIDER_NAME;
use crate::config::{GmiConfig, GmiConfigError};

// --- Curated verified GMI Cloud model identifiers (from docs.gmicloud.ai) ---

/// Recommended default non-gated serverless model on GMI Cloud.
pub const DEFAULT_MODEL: &str = DEEPSEEK_V4_FLASH;

// DeepSeek
/// DeepSeek V4.1 Flash (1214) (`deepseek-ai/deepseek-v4.1-flash-1214`).
pub const DEEPSEEK_V4_1_FLASH: &str = "deepseek-ai/deepseek-v4.1-flash-1214";
/// DeepSeek V4 Flash (`deepseek-ai/DeepSeek-V4-Flash`).
pub const DEEPSEEK_V4_FLASH: &str = "deepseek-ai/DeepSeek-V4-Flash";
/// DeepSeek V4 Pro (`deepseek-ai/DeepSeek-V4-Pro`).
pub const DEEPSEEK_V4_PRO: &str = "deepseek-ai/DeepSeek-V4-Pro";
/// DeepSeek V3.2 (`deepseek-ai/DeepSeek-V3.2`).
pub const DEEPSEEK_V3_2: &str = "deepseek-ai/DeepSeek-V3.2";
/// DeepSeek R1 0528 (`deepseek-ai/DeepSeek-R1-0528`).
pub const DEEPSEEK_R1_0528: &str = "deepseek-ai/DeepSeek-R1-0528";

// Qwen
/// Qwen 4 Max (`Qwen/Qwen4-Max`).
pub const QWEN_4_MAX: &str = "Qwen/Qwen4-Max";
/// Qwen 3.8 Max (`Qwen/Qwen3.8-Max`).
pub const QWEN_3_8_MAX: &str = "Qwen/Qwen3.8-Max";
/// Qwen 3.8 Flash (`Qwen/Qwen3.8-Flash`).
pub const QWEN_3_8_FLASH: &str = "Qwen/Qwen3.8-Flash";
/// Qwen 3.7 Max (`Qwen/Qwen3.7-Max`).
pub const QWEN_3_7_MAX: &str = "Qwen/Qwen3.7-Max";
/// Qwen 3.6 Plus (`Qwen/Qwen3.6-Plus`).
pub const QWEN_3_6_PLUS: &str = "Qwen/Qwen3.6-Plus";

// Z.ai GLM
/// GLM 5.4 (`zai-org/GLM-5.4`).
pub const GLM_5_4: &str = "zai-org/GLM-5.4";
/// GLM 5.3 (`zai-org/GLM-5.3`).
pub const GLM_5_3: &str = "zai-org/GLM-5.3";
/// GLM 5.3 Flash (`zai-org/GLM-5.3-Flash`).
pub const GLM_5_3_FLASH: &str = "zai-org/GLM-5.3-Flash";

// Moonshot Kimi
/// Kimi K3.1 Pro (`moonshotai/kimi-k3.1-pro`).
pub const KIMI_K3_1_PRO: &str = "moonshotai/kimi-k3.1-pro";
/// Kimi K3 (`moonshotai/kimi-k3`).
pub const KIMI_K3: &str = "moonshotai/kimi-k3";

// MiniMax
/// MiniMax M4 (`MiniMaxAI/MiniMax-M4`).
pub const MINIMAX_M4: &str = "MiniMaxAI/MiniMax-M4";
/// MiniMax M3.1 Flash (`MiniMaxAI/MiniMax-M3.1-Flash`).
pub const MINIMAX_M3_1_FLASH: &str = "MiniMaxAI/MiniMax-M3.1-Flash";
/// MiniMax M3 (`MiniMaxAI/MiniMax-M3`).
pub const MINIMAX_M3: &str = "MiniMaxAI/MiniMax-M3";

// Google Gemini
/// Gemini 4 Neon (`google/gemini-4-neon`).
pub const GEMINI_4_NEON: &str = "google/gemini-4-neon";
/// Gemini 3.5 Flash (`google/gemini-3.5-flash`).
pub const GEMINI_3_5_FLASH: &str = "google/gemini-3.5-flash";

// OpenAI
/// GPT 6.3 Astra (`openai/gpt-6.3-astra`).
pub const GPT_6_3_ASTRA: &str = "openai/gpt-6.3-astra";
/// GPT 5.6 Sol (`openai/gpt-5.6-sol`).
pub const GPT_5_6_SOL: &str = "openai/gpt-5.6-sol";

// xAI Grok
/// Grok 4.7 (`xai/grok4.7`).
pub const GROK_4_7: &str = "xai/grok4.7";
/// Grok 4.6 (`xai/grok4.6`).
pub const GROK_4_6: &str = "xai/grok4.6";

// Anthropic (verified GMI accounts only)
/// Claude Sonnet 4.6 (`anthropic/claude-sonnet-4.6`).
///
/// Note: Anthropic Claude models on GMI Cloud require a verified GMI account.
pub const CLAUDE_SONNET_4_6: &str = "anthropic/claude-sonnet-4.6";
/// Claude Opus 4.7 (`anthropic/claude-opus-4.7`).
///
/// Note: Anthropic Claude models on GMI Cloud require a verified GMI account.
pub const CLAUDE_OPUS_4_7: &str = "anthropic/claude-opus-4.7";
/// Claude Haiku 4.5 (`anthropic/claude-haiku-4.5`).
///
/// Note: Anthropic Claude models on GMI Cloud require a verified GMI account.
pub const CLAUDE_HAIKU_4_5: &str = "anthropic/claude-haiku-4.5";

fn encode_models_get(config: &GmiConfig) -> Result<Encoded, EncodeError> {
    let uri = format!("{}/models", config.base_url());
    let request = config
        .apply_headers(http::Request::get(uri))?
        .body(Body::empty())?;
    Ok(Encoded::new(request, Framing::Whole))
}

/// Wire for listing available models from `GET {base_url}/models`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GmiModels {
    /// GMI Cloud configuration.
    pub config: GmiConfig,
}

impl GmiModels {
    /// Construct a model-listing wire from `config`.
    pub fn new(config: GmiConfig) -> Self {
        Self { config }
    }

    /// Replace or re-arm the Bearer API key on this wire.
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError`] if `api_key` is empty or contains invalid header characters.
    pub fn with_api_key(mut self, api_key: impl Into<Secret>) -> Result<Self, GmiConfigError> {
        self.config = self.config.with_api_key(api_key)?;
        Ok(self)
    }
}

fn deserialize_present_nullable<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Some(
        Option::<T>::deserialize(deserializer)?.unwrap_or_default(),
    ))
}

#[derive(Debug, Deserialize)]
struct GmiModelsReplyRaw {
    #[serde(default)]
    error: Option<Value>,
    #[serde(default, deserialize_with = "deserialize_present_nullable")]
    data: Option<Vec<GmiModelEntry>>,
}

#[derive(Debug, Deserialize)]
#[serde(try_from = "GmiModelsReplyRaw")]
struct GmiModelsReply {
    data: Vec<GmiModelEntry>,
}

impl TryFrom<GmiModelsReplyRaw> for GmiModelsReply {
    type Error = String;

    fn try_from(raw: GmiModelsReplyRaw) -> Result<Self, Self::Error> {
        if let Some(err_val) = raw.error.filter(|v| !v.is_null()) {
            let message = err_val
                .as_str()
                .map(str::to_owned)
                .or_else(|| {
                    err_val
                        .get("message")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| err_val.to_string());
            return Err(format!("GMI Cloud models endpoint error: {message}"));
        }
        let Some(data) = raw.data else {
            return Err("GMI Cloud models response missing required `data` array".to_owned());
        };
        Ok(Self { data })
    }
}

#[derive(Debug, Deserialize)]
struct GmiModelEntry {
    #[serde(default)]
    id: String,
    #[serde(default)]
    object: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    created: Option<u64>,
    #[serde(default)]
    owned_by: Option<String>,
    #[serde(default)]
    context_window: Option<u32>,
    #[serde(default)]
    context_length: Option<u32>,
    #[serde(default)]
    max_context_length: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
}

impl GmiModelEntry {
    fn into_model_info(self) -> Option<ModelInfo> {
        // GMI's LLM API reference example snippet swaps `id: ""` and `object: "<model-id>"`
        // while the schema table documents standard `id` + `object: "model"`. Recover both cleanly.
        let trimmed_id = self.id.trim();
        let id = if !trimmed_id.is_empty() {
            trimmed_id.to_owned()
        } else {
            self.object
                .as_deref()
                .map(str::trim)
                .filter(|val| !val.is_empty() && !val.eq_ignore_ascii_case("model"))?
                .to_owned()
        };

        let mut info = ModelInfo::from_id(id);
        info.name = self.name;
        info.description = self.description;
        info.r#type = self.kind;
        info.created_at = self.created;
        info.owned_by = self.owned_by;
        info.context_length = self
            .context_window
            .or(self.context_length)
            .or(self.max_context_length);
        info.max_output_tokens = self.max_completion_tokens;
        Some(info)
    }
}

/// Decoder for `GET /v1/models` responses from GMI Cloud.
#[derive(Debug, Default)]
pub struct GmiModelsDecoder;

impl<'id> Decoder<'id, ModelListing> for GmiModelsDecoder {
    type Event = ModelList;

    fn classify(&self, frame: WireFrame) -> WireEvent<Self::Event> {
        let body = frame.as_str();
        match serde_json::from_str::<GmiModelsReply>(&body) {
            Ok(reply) => {
                let models = reply
                    .data
                    .into_iter()
                    .filter_map(GmiModelEntry::into_model_info)
                    .collect();
                WireEvent::Known(ModelList::new(models))
            }
            Err(error) => WireEvent::Corrupt(error),
        }
    }

    fn decode(
        &mut self,
        models: Self::Event,
        out: Out<'id, ModelListing>,
    ) -> Result<Flow, ProviderError> {
        Ok(out.end(ModelPage { models, next: None }))
    }
}

impl Wire for GmiModels {
    type Op = ModelListing;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Event = ModelList;
    type Decoder<'id> = GmiModelsDecoder;
    type Reassembler = Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(PROVIDER_NAME)
    }

    fn encode(&self, _cursor: Option<String>, _mode: Mode) -> Result<Encoded, EncodeError> {
        encode_models_get(&self.config)
    }

    fn decoder<'id>(&self) -> Self::Decoder<'id> {
        GmiModelsDecoder
    }
}

/// Wire for verifying GMI Cloud credentials via `GET {base_url}/models`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GmiVerify {
    /// GMI Cloud configuration.
    pub config: GmiConfig,
}

impl GmiVerify {
    /// Construct a credential-verification wire from `config`.
    pub fn new(config: GmiConfig) -> Self {
        Self { config }
    }

    /// Replace or re-arm the Bearer API key on this wire.
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError`] if `api_key` is empty or contains invalid header characters.
    pub fn with_api_key(mut self, api_key: impl Into<Secret>) -> Result<Self, GmiConfigError> {
        self.config = self.config.with_api_key(api_key)?;
        Ok(self)
    }
}

impl Wire for GmiVerify {
    type Op = Verify;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Event = ();
    type Decoder<'id> = VerifyDecoder;
    type Reassembler = Unreassembled;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(PROVIDER_NAME)
    }

    fn encode(&self, _request: (), _mode: Mode) -> Result<Encoded, EncodeError> {
        encode_models_get(&self.config)
    }

    fn decoder<'id>(&self) -> Self::Decoder<'id> {
        VerifyDecoder
    }
}
