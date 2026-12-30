//! GMI Cloud LLM Inference Chat Completions wire (`POST {base_url}/chat/completions`).
//!
//! [`GmiChat`] delegates OpenAI-compatible Chat Completions encoding, SSE decoding,
//! reasoning replay (`reasoning_content`), tool calling, and streamed document
//! reassembly to `rig_core::providers::openai::wire::Chat`, while wrapping it in
//! a safely serializable [`GmiConfig`] (avoiding `rig-core`'s unregistered-dialect
//! serialization restriction) and injecting optional `X-Organization-ID` headers.

use rig_core::catalog::ModelFacts;
use rig_core::completion::options::{OptionFields, OptionMap};
use rig_core::completion::{Accepts, CompletionRequest, LaterSystem, Media, ReplayTarget};
use rig_core::error::EncodeError;
use rig_core::message::{Api, AssistantContent, Origin};
use rig_core::operation::Completion;
use rig_core::providers::openai::wire::{Chat, Dialect, OpenAIConfig, Quirks};
use rig_core::wire::{Descriptor, Encoded, Mode, Wire, WireFrame};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::PROVIDER_NAME;
use crate::config::{DEFAULT_BASE_URL, ENV_API_KEY, ENV_BASE_URL, GmiConfig};

const fn gmi_dialect() -> Dialect {
    let mut quirks = Quirks::openai();
    quirks.reasoning_field = Some("reasoning_content");
    quirks.stream_include_usage = true;
    quirks.supports_tools = true;
    quirks.supports_response_format = true;

    let mut dialect = Dialect::gateway(PROVIDER_NAME, DEFAULT_BASE_URL, ENV_API_KEY);
    dialect.base_url_env = Some(ENV_BASE_URL);
    dialect.request_id_header = Some("x-request-id");
    dialect.with_quirks(quirks)
}

/// Static GMI Cloud OpenAI-compatible dialect configuration.
pub(crate) const GMI_DIALECT: Dialect = gmi_dialect();

fn build_inner_chat(
    config: &GmiConfig,
    model: &str,
    strict_tools: bool,
    tool_result_array_content: bool,
    facts: &ModelFacts,
) -> Chat {
    let provider = OpenAIConfig::with_key(&GMI_DIALECT, config.api_key().clone())
        .with_base_url(config.base_url());
    let mut chat = Chat::new(provider, model).with_facts(facts.clone());
    chat.strict_tools = strict_tools;
    chat.tool_result_array_content = tool_result_array_content;
    chat
}

/// Rig completion [`Wire`] for the GMI Cloud LLM Inference API (`POST /v1/chat/completions`).
///
/// Supports unary and SSE streaming completions, multi-turn tool calling,
/// structured JSON outputs, reasoning models (`reasoning_content`),
/// [`crate::GmiOptions`] extensions, and `X-Organization-ID` multi-org routing.
#[derive(Clone, Debug)]
pub struct GmiChat {
    config: GmiConfig,
    model: String,
    strict_tools: bool,
    tool_result_array_content: bool,
    facts: ModelFacts,
    inner: Chat,
}

impl PartialEq for GmiChat {
    fn eq(&self, other: &Self) -> bool {
        self.config == other.config
            && self.model == other.model
            && self.strict_tools == other.strict_tools
            && self.tool_result_array_content == other.tool_result_array_content
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct GmiChatSerde {
    config: GmiConfig,
    model: String,
    #[serde(default)]
    strict_tools: bool,
    #[serde(default)]
    tool_result_array_content: bool,
}

impl Serialize for GmiChat {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // Serialize our own config rather than `rig_core`'s `OpenAIConfig`, whose
        // `Dialect` serializer rejects dialects outside `rig_core`'s built-in registry.
        GmiChatSerde {
            config: self.config.clone(),
            model: self.model.clone(),
            strict_tools: self.strict_tools,
            tool_result_array_content: self.tool_result_array_content,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for GmiChat {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let data = GmiChatSerde::deserialize(deserializer)?;
        let facts = ModelFacts::default();
        let inner = build_inner_chat(
            &data.config,
            &data.model,
            data.strict_tools,
            data.tool_result_array_content,
            &facts,
        );
        Ok(Self {
            config: data.config,
            model: data.model,
            strict_tools: data.strict_tools,
            tool_result_array_content: data.tool_result_array_content,
            facts,
            inner,
        })
    }
}

impl GmiChat {
    /// Construct a [`GmiChat`] wire for `model` using `config`.
    pub fn new(config: GmiConfig, model: impl Into<String>) -> Self {
        let model = model.into();
        let facts = ModelFacts::default();
        let inner = build_inner_chat(&config, &model, false, false, &facts);
        Self {
            config,
            model,
            strict_tools: false,
            tool_result_array_content: false,
            facts,
            inner,
        }
    }

    /// Borrow the underlying [`GmiConfig`].
    pub fn config(&self) -> &GmiConfig {
        &self.config
    }

    /// The GMI Cloud model identifier this wire addresses.
    pub fn model_name(&self) -> &str {
        &self.model
    }

    /// Enable strict tool-schema sanitization (`additionalProperties: false`, `strict: true`).
    pub fn with_strict_tools(mut self) -> Self {
        self.strict_tools = true;
        self.inner.strict_tools = true;
        self
    }

    /// Serialize tool-result message content as part arrays instead of joined strings.
    pub fn with_tool_result_array_content(mut self) -> Self {
        self.tool_result_array_content = true;
        self.inner.tool_result_array_content = true;
        self
    }

    /// Attach custom [`ModelFacts`] for encoding and pricing.
    pub fn with_facts(mut self, facts: ModelFacts) -> Self {
        self.facts = facts.clone();
        self.inner = build_inner_chat(
            &self.config,
            &self.model,
            self.strict_tools,
            self.tool_result_array_content,
            &facts,
        );
        self
    }
}

impl Wire for GmiChat {
    type Op = Completion;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Event = <Chat as Wire>::Event;
    type Decoder<'id> = <Chat as Wire>::Decoder<'id>;
    type Reassembler = <Chat as Wire>::Reassembler;

    fn describe(&self) -> Descriptor<'_> {
        self.inner.describe()
    }

    fn encode(&self, request: CompletionRequest, mode: Mode) -> Result<Encoded, EncodeError> {
        let mut encoded = self.inner.encode(request, mode)?;
        self.config
            .insert_organization_header(encoded.request.headers_mut())?;
        Ok(encoded)
    }

    fn decoder<'id>(&self) -> Self::Decoder<'id> {
        self.inner.decoder()
    }

    fn reassembler(&self) -> Self::Reassembler {
        self.inner.reassembler()
    }
}

impl ReplayTarget for GmiChat {
    fn api(&self) -> Api {
        self.inner.api()
    }

    fn provider(&self) -> &str {
        self.inner.provider()
    }

    fn model(&self) -> &str {
        self.inner.model()
    }

    fn accepts(&self, model: &str) -> Accepts {
        self.inner.accepts(model)
    }

    fn map_options(&self, request: &CompletionRequest, fields: OptionFields<'_>) -> OptionMap {
        self.inner.map_options(request, fields)
    }

    fn facts(&self) -> Option<&ModelFacts> {
        self.inner.facts()
    }

    fn catalog_priced(&self) -> bool {
        self.inner.catalog_priced()
    }

    fn encodes(&self, model: &str, media: Media<'_>) -> bool {
        self.inner.encodes(model, media)
    }

    fn normalize_tool_call_id(&self, id: &str, model: &str, origin: Option<&Origin>) -> String {
        self.inner.normalize_tool_call_id(id, model, origin)
    }

    fn identity(&self, item: &Value) -> Map<String, Value> {
        self.inner.identity(item)
    }

    fn call_id_slot(&self) -> Option<&'static str> {
        self.inner.call_id_slot()
    }

    fn blob_slots(&self) -> &'static [&'static str] {
        self.inner.blob_slots()
    }

    fn later_system(&self, model: &str) -> LaterSystem {
        self.inner.later_system(model)
    }

    fn result_parts(&self, model: &str) -> bool {
        self.inner.result_parts(model)
    }

    fn sends_alone(&self, block: &AssistantContent) -> bool {
        self.inner.sends_alone(block)
    }
}
