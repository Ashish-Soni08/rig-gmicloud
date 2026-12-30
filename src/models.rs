//! Curated GMI Cloud model identifiers plus model-listing and credential-verification wires.

use rig_core::error::{EncodeError, ProviderError};
use rig_core::model::{ModelInfo, ModelList};
use rig_core::operation::{ModelListing, ModelPage, Verify, VerifyDecoder};
use rig_core::wire::document::Unreassembled;
use rig_core::wire::{
    Body, Decoder, Descriptor, Encoded, Flow, Framing, Mode, Out, Wire, WireEvent, WireFrame,
};
use serde::{Deserialize, Serialize};

use crate::PROVIDER_NAME;
use crate::config::GmiConfig;

// --- Curated verified GMI Cloud model identifiers ---

/// Recommended default non-gated serverless model on GMI Cloud.
pub const DEFAULT_MODEL: &str = DEEPSEEK_V4_FLASH;

// DeepSeek
/// DeepSeek V4.1 Flash (`deepseek-ai/DeepSeek-V4.1-Flash-1214`).
pub const DEEPSEEK_V4_1_FLASH: &str = "deepseek-ai/DeepSeek-V4.1-Flash-1214";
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
/// Kimi K3.1 Pro (`moonshotai/Kimi-K3.1-Pro`).
pub const KIMI_K3_1_PRO: &str = "moonshotai/Kimi-K3.1-Pro";
/// Kimi K3 (`moonshotai/Kimi-K3`).
pub const KIMI_K3: &str = "moonshotai/Kimi-K3";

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
/// Grok 4.7 (`x-ai/grok-4.7`).
pub const GROK_4_7: &str = "x-ai/grok-4.7";
/// Grok 4.6 (`x-ai/grok-4.6`).
pub const GROK_4_6: &str = "x-ai/grok-4.6";

// Anthropic (verified GMI accounts only)
/// Claude Sonnet 4.6 (`anthropic/claude-sonnet-4-6`).
///
/// Note: Anthropic Claude models on GMI Cloud require a verified GMI account.
pub const CLAUDE_SONNET_4_6: &str = "anthropic/claude-sonnet-4-6";
/// Claude Opus 4.7 (`anthropic/claude-opus-4-7`).
///
/// Note: Anthropic Claude models on GMI Cloud require a verified GMI account.
pub const CLAUDE_OPUS_4_7: &str = "anthropic/claude-opus-4-7";
/// Claude Haiku 4.5 (`anthropic/claude-haiku-4-5`).
///
/// Note: Anthropic Claude models on GMI Cloud require a verified GMI account.
pub const CLAUDE_HAIKU_4_5: &str = "anthropic/claude-haiku-4-5";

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
}

#[derive(Debug, Deserialize)]
struct GmiModelsReply {
    #[serde(default)]
    data: Vec<GmiModelEntry>,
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

impl From<GmiModelEntry> for ModelInfo {
    fn from(entry: GmiModelEntry) -> Self {
        // GMI's LLM API reference example snippet swaps `id: ""` and `object: "<model-id>"`
        // while the schema table documents standard `id` + `object: "model"`. Recover both cleanly.
        let id = if !entry.id.trim().is_empty() {
            entry.id
        } else if let Some(object) = entry
            .object
            .as_deref()
            .map(str::trim)
            .filter(|val| !val.is_empty() && !val.eq_ignore_ascii_case("model"))
        {
            object.to_owned()
        } else {
            entry.id
        };

        let mut info = ModelInfo::from_id(id);
        info.name = entry.name;
        info.description = entry.description;
        info.r#type = entry.kind;
        info.created_at = entry.created;
        info.owned_by = entry.owned_by;
        info.context_length = entry
            .context_window
            .or(entry.context_length)
            .or(entry.max_context_length);
        info.max_output_tokens = entry.max_completion_tokens;
        info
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
                let models = reply.data.into_iter().map(ModelInfo::from).collect();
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
        let uri = format!("{}/models", self.config.base_url());
        let request = self
            .config
            .apply_headers(http::Request::get(uri))
            .body(Body::empty())?;
        Ok(Encoded::new(request, Framing::Whole))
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
        let uri = format!("{}/models", self.config.base_url());
        let request = self
            .config
            .apply_headers(http::Request::get(uri))
            .body(Body::empty())?;
        Ok(Encoded::new(request, Framing::Whole))
    }

    fn decoder<'id>(&self) -> Self::Decoder<'id> {
        VerifyDecoder
    }
}
