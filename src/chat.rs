//! GMI Cloud LLM Inference Chat Completions wire (`POST {base_url}/chat/completions`).
//!
//! [`GmiChat`] delegates OpenAI-compatible Chat Completions framing, SSE decoding,
//! reasoning replay (`reasoning_content`), tool calling, and streamed document
//! reassembly to `rig_core::providers::openai::wire::Chat`, while mapping Rig's
//! portable [`GenerationOptions`] for GMI Cloud, wrapping credentials in a safely
//! serializable [`GmiConfig`], and injecting optional `X-Organization-ID` headers.

use rig_core::catalog::ModelFacts;
use rig_core::completion::options::{Mapping, OptionFields, OptionMap, RawAt, request_params};
use rig_core::completion::{
    Accepts, CompletionRequest, GenerationOptions, LaterSystem, Media, ProviderCapabilities,
    ProviderOptions, Reasoning, ReplayTarget,
};
use rig_core::error::EncodeError;
use rig_core::message::{Api, AssistantContent, Origin};
use rig_core::operation::Completion;
use rig_core::providers::openai::wire::{Chat, Dialect, OpenAIConfig, Quirks};
use rig_core::wire::{Capabilities, Descriptor, Encoded, Mode, Secret, Wire, WireFrame};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value, json};

use crate::PROVIDER_NAME;
use crate::config::{DEFAULT_BASE_URL, ENV_API_KEY, ENV_BASE_URL, GmiConfig, GmiConfigError};

const MAX_STOP_SEQUENCES: usize = 4;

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

fn build_provider_config(config: &GmiConfig) -> OpenAIConfig {
    OpenAIConfig::with_key(&GMI_DIALECT, config.api_key().clone()).with_base_url(config.base_url())
}

fn build_inner_chat(
    config: &GmiConfig,
    model: impl Into<String>,
    strict_tools: bool,
    tool_result_array_content: bool,
) -> Chat {
    let mut chat = Chat::new(build_provider_config(config), model);
    chat.strict_tools = strict_tools;
    chat.tool_result_array_content = tool_result_array_content;
    chat
}

/// Rig completion [`Wire`] for the GMI Cloud LLM Inference API (`POST /v1/chat/completions`).
///
/// Supports unary and SSE streaming completions, portable Rig [`GenerationOptions`]
/// (`top_p`, `stop`, `seed`, `reasoning`, `parallel_tool_calls`), multi-turn tool calling,
/// structured JSON outputs, reasoning models (`reasoning_content`),
/// [`crate::GmiOptions`] extensions, and `X-Organization-ID` multi-org routing.
#[derive(Clone, Debug, PartialEq)]
pub struct GmiChat {
    config: GmiConfig,
    inner: Chat,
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
            model: self.inner.model.clone(),
            strict_tools: self.inner.strict_tools,
            tool_result_array_content: self.inner.tool_result_array_content,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for GmiChat {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let data = GmiChatSerde::deserialize(deserializer)?;
        let inner = build_inner_chat(
            &data.config,
            data.model,
            data.strict_tools,
            data.tool_result_array_content,
        );
        Ok(Self {
            config: data.config,
            inner,
        })
    }
}

impl GmiChat {
    /// Construct a [`GmiChat`] wire for `model` using `config`.
    pub fn new(config: GmiConfig, model: impl Into<String>) -> Self {
        let inner = build_inner_chat(&config, model, false, false);
        Self { config, inner }
    }

    /// Borrow the underlying [`GmiConfig`].
    pub fn config(&self) -> &GmiConfig {
        &self.config
    }

    /// The GMI Cloud model identifier this wire addresses.
    pub fn model_name(&self) -> &str {
        &self.inner.model
    }

    /// Replace or re-arm the Bearer API key (for example, after deserializing a [`GmiChat`]).
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError`] if `api_key` is empty or contains invalid HTTP header characters.
    pub fn with_api_key(mut self, api_key: impl Into<Secret>) -> Result<Self, GmiConfigError> {
        self.config = self.config.with_api_key(api_key)?;
        self.inner.provider = build_provider_config(&self.config);
        Ok(self)
    }

    /// Enable strict tool-schema sanitization (`additionalProperties: false`, `strict: true`).
    pub fn with_strict_tools(mut self) -> Self {
        self.inner.strict_tools = true;
        self
    }

    /// Serialize tool-result message content as part arrays instead of joined strings.
    pub fn with_tool_result_array_content(mut self) -> Self {
        self.inner.tool_result_array_content = true;
        self
    }

    /// Attach custom [`ModelFacts`] for encoding and pricing.
    pub fn with_facts(mut self, facts: ModelFacts) -> Self {
        self.inner = self.inner.with_facts(facts);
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
        Descriptor::new(PROVIDER_NAME)
            .model(self.inner.model.as_str())
            .facts(&self.inner.facts)
            .capabilities(Capabilities::completion(
                ProviderCapabilities::default().with_native_output_tool_composition(
                    GMI_DIALECT.quirks.supports_response_format,
                ),
            ))
            .replay(self)
    }

    fn encode(&self, request: CompletionRequest, mode: Mode) -> Result<Encoded, EncodeError> {
        self.config.ensure_api_key()?;

        let resolved_model = request
            .model
            .as_deref()
            .filter(|m| !m.trim().is_empty())
            .unwrap_or(self.inner.model.as_str());
        if resolved_model.trim().is_empty() {
            return Err(EncodeError::request(
                "GMI Cloud chat completion requires a non-empty model identifier",
            ));
        }

        // Settle portable `GenerationOptions`, `provider_options`, and `additional_params`
        // against `GmiChat::map_options` in Rig's exact precedence order
        // (`mapped GenerationOptions < provider_options < additional_params`), then hand
        // the merged upper layer to `self.inner.encode` with cleared `options` so `rig-core`'s
        // built-in OpenAI gateway fallback does not reject GMI Cloud's options.
        let mut raw_tools = Vec::new();
        let upper = request_params(
            self,
            &request,
            |input| {
                raw_tools = input.raw_tools()?;
                Ok(Map::new())
            },
            RawAt::Top,
            &[],
        )?;
        let mut merged_upper: Map<String, Value> = upper
            .deserialize()
            .map_err(|err| EncodeError::request(err.to_string()))?;
        if !raw_tools.is_empty() {
            merged_upper.insert("tools".to_owned(), Value::Array(raw_tools));
        }

        let mut inner_request = request;
        inner_request.options = GenerationOptions::default();
        inner_request.provider_options = ProviderOptions::default();
        inner_request.additional_params =
            (!merged_upper.is_empty()).then_some(Value::Object(merged_upper));

        let mut encoded = self.inner.encode(inner_request, mode)?;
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

    fn map_options(&self, _request: &CompletionRequest, fields: OptionFields<'_>) -> OptionMap {
        let OptionFields {
            reasoning,
            cache,
            service_tier,
            verbosity,
            parallel_tool_calls,
            top_p,
            seed,
            stop,
            cache_key,
        } = fields;

        OptionMap {
            reasoning: Mapping::of(reasoning, |reasoning| match reasoning {
                Reasoning::Off => Mapping::Send(json!({ "reasoning": { "enabled": false } })),
                Reasoning::Effort(effort) => {
                    Mapping::Send(json!({ "reasoning_effort": effort.as_str() }))
                }
                Reasoning::Budget { .. } => Mapping::unsupported(
                    "GMI Cloud Chat Completions takes a reasoning effort level or `Off`, not a token budget",
                ),
                _ => Mapping::unsupported(
                    "unsupported reasoning mode for GMI Cloud Chat Completions",
                ),
            }),
            cache: Mapping::of(cache, |_| {
                Mapping::unsupported(
                    "GMI Cloud Chat Completions does not expose a portable prompt-cache retention parameter",
                )
            }),
            service_tier: Mapping::of(service_tier, |_| {
                Mapping::unsupported("GMI Cloud Chat Completions does not support `service_tier`")
            }),
            verbosity: Mapping::of(verbosity, |_| {
                Mapping::unsupported("GMI Cloud Chat Completions does not support `verbosity`")
            }),
            parallel_tool_calls: Mapping::of(parallel_tool_calls, |parallel| {
                Mapping::Send(json!({ "parallel_tool_calls": parallel }))
            }),
            top_p: Mapping::of(top_p, |top_p| Mapping::Send(json!({ "top_p": top_p }))),
            seed: Mapping::of(seed, |seed| Mapping::Send(json!({ "seed": seed }))),
            stop: Mapping::of_stop(stop, |stop| {
                if stop.len() > MAX_STOP_SEQUENCES {
                    Mapping::unsupported(format!(
                        "GMI Cloud Chat Completions accepts at most {MAX_STOP_SEQUENCES} stop sequences, got {}",
                        stop.len()
                    ))
                } else {
                    Mapping::Send(json!({ "stop": stop }))
                }
            }),
            cache_key: Mapping::unrouted(cache_key),
        }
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
