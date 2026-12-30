//! GMI Router (`/autoroute`) Rig completion wire and standalone typed DTOs.
//!
//! GMI Router automatically selects the best upstream model per request based on
//! conversation history and a [`RouterMode`] (`cost`, `balanced`, or `quality`).
//! Use [`GmiRouter`] through Rig's `Model<GmiRouter>` / prompt-only `rig_agent::AgentBuilder`,
//! or call [`crate::GmiClient::autoroute`] directly for a typed [`AutorouteResponse`].

pub mod decoder;
pub mod document;

use rig_core::completion::options::{
    Mapping, OptionFields, OptionMap, RawAt, Rewrite, UnsupportedOption, request_params,
};
use rig_core::completion::{
    Accepts, CompletionRequest, CompletionResponse, Media, OnUnsupported, Place,
    ProviderCapabilities, ReplayTarget, Usage,
};
use rig_core::error::{EncodeError, ProviderError};
use rig_core::message::{
    Api, AssistantContent, DocumentData, DocumentSourceKind, Message, MimeType, ToolResultContent,
    UserContent,
};
use rig_core::operation::Completion;
use rig_core::wire::{Capabilities, Descriptor, Encoded, Framing, Mode, Secret, Wire, WireFrame};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::PROVIDER_NAME;
use crate::config::{GmiConfig, GmiConfigError};
use crate::extension::GmiExt;
pub use crate::extension::{RouterMode, RoutingMetadata};
pub use decoder::{RouterChunk, RouterDecoder, RouterEvent, RouterUnary};
pub use document::RouterDocument;

/// Rig API identifier for the GMI Router wire.
pub const ROUTER_API: &str = "gmicloud.router";

/// Response header carrying GMI Router's recommendation identifier.
pub const RECOMMENDATION_ID_HEADER: &str = "x-recommendation-id";

const ROUTER_UNSUPPORTED_REASON: &str =
    "GMI Router /autoroute only accepts messages, mode, and stream";

/// Rig completion [`Wire`] for GMI Router (`POST {router_base_url}/autoroute`).
///
/// Supports both unary (`stream: false`) and SSE streaming (`stream: true`) calls,
/// captures `X-Recommendation-ID` in `CompletionResponse.provider_request_id`,
/// and populates [`RoutingMetadata`] in `response.extras::<GmiExt>()` for both modes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GmiRouter {
    /// GMI Cloud configuration (contains `router_base_url`, API key, optional org ID).
    pub config: GmiConfig,
    /// Default routing optimization mode (`cost`, `balanced`, or `quality`).
    #[serde(default)]
    pub mode: RouterMode,
}

impl GmiRouter {
    /// Create a [`GmiRouter`] wire with `config` and `mode`.
    pub fn new(config: GmiConfig, mode: RouterMode) -> Self {
        Self { config, mode }
    }

    /// Borrow the underlying [`GmiConfig`].
    pub fn config(&self) -> &GmiConfig {
        &self.config
    }

    /// Replace or re-arm the Bearer API key (for example, after deserializing a [`GmiRouter`]).
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError`] if `api_key` is empty or contains invalid HTTP header characters.
    pub fn with_api_key(mut self, api_key: impl Into<Secret>) -> Result<Self, GmiConfigError> {
        self.config = self.config.with_api_key(api_key)?;
        Ok(self)
    }

    /// Return a copy of this wire with a different default [`RouterMode`].
    pub fn with_mode(mut self, mode: RouterMode) -> Self {
        self.mode = mode;
        self
    }

    fn base_body(&self, request: &CompletionRequest) -> Result<Map<String, Value>, EncodeError> {
        if !request.tools.is_empty() {
            refuse_router_field(request, "tools")?;
        }
        if request.tool_choice.is_some() {
            refuse_router_field(request, "tool_choice")?;
        }
        if request.max_tokens.is_some() {
            refuse_router_field(request, "max_tokens")?;
        }
        if request.temperature.is_some() {
            refuse_router_field(request, "temperature")?;
        }
        if request.output_schema.is_some() {
            refuse_router_field(request, "output_schema")?;
        }

        let messages = encode_router_messages(&request.chat_history)?;
        if messages.is_empty() {
            return Err(EncodeError::request(
                "GMI Router /autoroute requires at least one message",
            ));
        }

        let mut map = Map::new();
        map.insert("messages".to_owned(), Value::Array(messages));
        map.insert(
            "mode".to_owned(),
            Value::String(self.mode.as_str().to_owned()),
        );
        Ok(map)
    }
}

fn refuse_router_field(
    request: &CompletionRequest,
    field: &'static str,
) -> Result<(), EncodeError> {
    match request.options.unsupported_policy() {
        OnUnsupported::Error => Err(EncodeError::unsupported(UnsupportedOption::new(
            field,
            PROVIDER_NAME,
            "",
            ROUTER_UNSUPPORTED_REASON,
        ))),
        OnUnsupported::Ignore => {
            tracing::warn!(
                option = field,
                provider = PROVIDER_NAME,
                reason = ROUTER_UNSUPPORTED_REASON,
                "option skipped: GMI Router /autoroute cannot honour it"
            );
            Ok(())
        }
        _ => Err(EncodeError::unsupported(UnsupportedOption::new(
            field,
            PROVIDER_NAME,
            "",
            ROUTER_UNSUPPORTED_REASON,
        ))),
    }
}

impl Wire for GmiRouter {
    type Op = Completion;
    type Payload = Encoded;
    type Frame = WireFrame;
    type Event = RouterEvent;
    type Decoder<'id> = RouterDecoder;
    type Reassembler = RouterDocument;

    fn describe(&self) -> Descriptor<'_> {
        Descriptor::new(PROVIDER_NAME)
            .capabilities(Capabilities::completion(ProviderCapabilities::default()))
            .replay(self)
    }

    fn encode(&self, request: CompletionRequest, mode: Mode) -> Result<Encoded, EncodeError> {
        let uri = format!("{}/autoroute", self.config.router_base_url());
        let builder = self
            .config
            .apply_headers(http::Request::post(uri))?
            .header(http::header::CONTENT_TYPE, "application/json");

        let rewrites = [Rewrite::Stream(mode == Mode::Streaming)];
        let body = request_params(
            self,
            &request,
            |_input| self.base_body(&request),
            RawAt::Top,
            &rewrites,
        )?;

        let http_request = builder.body(body.into_body())?;
        let framing = match mode {
            Mode::Streaming => Framing::Sse,
            Mode::Unary => Framing::Whole,
        };

        Ok(Encoded::new(http_request, framing)
            .with_request_id_header(Some(RECOMMENDATION_ID_HEADER)))
    }

    fn decoder<'id>(&self) -> Self::Decoder<'id> {
        RouterDecoder::default()
    }
}

impl ReplayTarget for GmiRouter {
    fn api(&self) -> Api {
        Api::from_static(ROUTER_API)
    }

    fn provider(&self) -> &str {
        PROVIDER_NAME
    }

    fn model(&self) -> &str {
        // GMI Router chooses the model dynamically; leaving the target model empty lets
        // `rig-core` stamp the selected model reported by the reply onto `Origin`.
        ""
    }

    fn accepts(&self, _model: &str) -> Accepts {
        Accepts {
            user_images: true,
            assistant_images: false,
            tool_result_images: false,
            tools: false,
            foreign_reasoning: false,
        }
    }

    fn encodes(&self, _model: &str, media: Media<'_>) -> bool {
        match media {
            Media::Image(image, Place::User) => match &image.data {
                DocumentSourceKind::Url(_) => true,
                DocumentSourceKind::Base64(_) => image.media_type.is_some(),
                _ => false,
            },
            Media::Document(doc) => matches!(doc.data, DocumentData::Text(_)),
            Media::Image(_, _) | Media::Audio(_) | Media::Video(_) => false,
        }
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
            reasoning: Mapping::of(reasoning, |_| {
                Mapping::unsupported(ROUTER_UNSUPPORTED_REASON)
            }),
            cache: Mapping::of(cache, |_| Mapping::unsupported(ROUTER_UNSUPPORTED_REASON)),
            service_tier: Mapping::of(service_tier, |_| {
                Mapping::unsupported(ROUTER_UNSUPPORTED_REASON)
            }),
            verbosity: Mapping::of(verbosity, |_| {
                Mapping::unsupported(ROUTER_UNSUPPORTED_REASON)
            }),
            parallel_tool_calls: Mapping::of(parallel_tool_calls, |_| {
                Mapping::unsupported(ROUTER_UNSUPPORTED_REASON)
            }),
            top_p: Mapping::of(top_p, |_| Mapping::unsupported(ROUTER_UNSUPPORTED_REASON)),
            seed: Mapping::of(seed, |_| Mapping::unsupported(ROUTER_UNSUPPORTED_REASON)),
            stop: Mapping::of_stop(stop, |_| Mapping::unsupported(ROUTER_UNSUPPORTED_REASON)),
            cache_key: Mapping::of(cache_key, |_| {
                Mapping::unsupported(ROUTER_UNSUPPORTED_REASON)
            }),
        }
    }

    fn catalog_priced(&self) -> bool {
        false
    }
}

fn unsendable_router_media(what: &str) -> EncodeError {
    EncodeError::request(format!(
        "GMI Router /autoroute cannot encode {what} in this form"
    ))
}

fn encode_router_messages(history: &[std::sync::Arc<Message>]) -> Result<Vec<Value>, EncodeError> {
    let mut out = Vec::new();

    for message in history {
        match message.as_ref() {
            Message::System { content } => {
                out.push(json!({ "role": "system", "content": content }));
            }
            Message::User { content } => {
                let mut user_parts: Vec<Value> = Vec::new();
                for part in content {
                    match part {
                        UserContent::Text(text) => {
                            user_parts.push(json!({ "type": "text", "text": text.text }));
                        }
                        UserContent::Image(image) => {
                            let mime = image.media_type.as_ref().map(MimeType::to_mime_type);
                            let url = match (&image.data, mime) {
                                (DocumentSourceKind::Url(u), _) => u.clone(),
                                (DocumentSourceKind::Base64(b64), Some(m)) => {
                                    format!("data:{m};base64,{b64}")
                                }
                                _ => return Err(unsendable_router_media("an image")),
                            };
                            user_parts.push(json!({
                                "type": "image_url",
                                "image_url": { "url": url }
                            }));
                        }
                        UserContent::Document(doc) => match &doc.data {
                            DocumentData::Text(text) => {
                                user_parts.push(json!({ "type": "text", "text": text }));
                            }
                            DocumentData::File(_) => {
                                return Err(unsendable_router_media("a binary document"));
                            }
                        },
                        UserContent::ToolResult(result) => {
                            flush_user_parts(&mut out, &mut user_parts);
                            let text = result
                                .content
                                .iter()
                                .filter_map(|item| match item {
                                    ToolResultContent::Text(t) => Some(t.text.clone()),
                                    ToolResultContent::Json { value } => Some(value.to_string()),
                                    ToolResultContent::Image(_) => None,
                                })
                                .collect::<Vec<_>>()
                                .join("\n");
                            out.push(json!({
                                "role": "tool",
                                "tool_call_id": result.call.to_string(),
                                "content": text,
                            }));
                        }
                        UserContent::Audio(_) => {
                            return Err(unsendable_router_media("audio"));
                        }
                        UserContent::Video(_) => {
                            return Err(unsendable_router_media("video"));
                        }
                    }
                }
                flush_user_parts(&mut out, &mut user_parts);
            }
            Message::Assistant(assistant) => {
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut tool_calls = Vec::new();
                for part in &assistant.content {
                    match part {
                        AssistantContent::Text(t) => text.push_str(&t.text),
                        AssistantContent::Reasoning(r) => reasoning.push_str(&r.text),
                        AssistantContent::ToolCall(call) => {
                            let arguments = serde_json::to_string(&call.function.arguments)?;
                            tool_calls.push(json!({
                                "id": call.id.to_string(),
                                "type": "function",
                                "function": {
                                    "name": call.function.name.as_str(),
                                    "arguments": arguments,
                                }
                            }));
                        }
                        _ => {}
                    }
                }
                let mut msg = Map::new();
                msg.insert("role".to_owned(), Value::String("assistant".to_owned()));
                if !text.is_empty() {
                    msg.insert("content".to_owned(), Value::String(text));
                }
                if !reasoning.is_empty() {
                    msg.insert("reasoning_content".to_owned(), Value::String(reasoning));
                }
                if !tool_calls.is_empty() {
                    msg.insert("tool_calls".to_owned(), Value::Array(tool_calls));
                }
                if msg.len() > 1 {
                    out.push(Value::Object(msg));
                }
            }
        }
    }

    Ok(out)
}

fn flush_user_parts(messages: &mut Vec<Value>, parts: &mut Vec<Value>) {
    let content = match parts.as_mut_slice() {
        [] => return,
        [single] if single.get("type").and_then(Value::as_str) == Some("text") => single
            .get_mut("text")
            .map(Value::take)
            .unwrap_or_else(|| Value::String(String::new())),
        _ => Value::Array(std::mem::take(parts)),
    };
    parts.clear();
    messages.push(json!({ "role": "user", "content": content }));
}

// --- Direct typed GMI Router client DTOs ---

/// Message role in a standalone [`AutorouteRequest`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AutorouteRole {
    /// System prompt instructions.
    System,
    /// User message.
    User,
    /// Prior assistant reply.
    Assistant,
}

impl AutorouteRole {
    /// Wire string representation (`"system"`, `"user"`, or `"assistant"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

impl std::fmt::Display for AutorouteRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One message in a standalone [`AutorouteRequest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutorouteMessage {
    /// Message role (`system`, `user`, or `assistant`).
    pub role: AutorouteRole,
    /// Plain-text message content.
    pub content: String,
}

impl AutorouteMessage {
    /// Construct a message with an explicit [`AutorouteRole`] and `content`.
    pub fn new(role: AutorouteRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
        }
    }

    /// Construct a `"system"` message.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(AutorouteRole::System, content)
    }

    /// Construct a `"user"` message.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(AutorouteRole::User, content)
    }

    /// Construct an `"assistant"` message.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(AutorouteRole::Assistant, content)
    }
}

/// Standalone request payload for [`crate::GmiClient::autoroute`] and
/// [`crate::GmiClient::autoroute_stream`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutorouteRequest {
    /// Full conversation history (GMI Router is stateless and routes using all turns).
    pub messages: Vec<AutorouteMessage>,
    /// Optimization objective (`cost`, `balanced`, or `quality`).
    #[serde(default)]
    pub mode: RouterMode,
}

impl AutorouteRequest {
    /// Create a request from a list of messages using [`RouterMode::Balanced`].
    pub fn new(messages: impl IntoIterator<Item = AutorouteMessage>) -> Self {
        Self {
            messages: messages.into_iter().collect(),
            mode: RouterMode::Balanced,
        }
    }

    /// Convenience constructor for a single user prompt using [`RouterMode::Balanced`].
    pub fn prompt(content: impl Into<String>) -> Self {
        Self::new([AutorouteMessage::user(content)])
    }

    /// Set the routing optimization mode.
    pub fn mode(mut self, mode: RouterMode) -> Self {
        self.mode = mode;
        self
    }

    /// Append a message to the conversation history.
    pub fn message(mut self, message: AutorouteMessage) -> Self {
        self.messages.push(message);
        self
    }

    /// Convert this standalone request into a Rig [`CompletionRequest`].
    pub(crate) fn into_completion_request(self) -> Result<CompletionRequest, ProviderError> {
        let mut history: Vec<Message> = Vec::with_capacity(self.messages.len());
        for msg in self.messages {
            match msg.role {
                AutorouteRole::System => history.push(Message::system(msg.content)),
                AutorouteRole::User => history.push(Message::user(msg.content)),
                AutorouteRole::Assistant => history.push(Message::assistant(msg.content)),
            }
        }
        let Some(last) = history.pop() else {
            return Err(ProviderError::request(
                "GMI Router /autoroute requires at least one message",
            ));
        };
        Ok(CompletionRequest::new(last).messages(history))
    }
}

/// Typed standalone response returned by [`crate::GmiClient::autoroute`] and
/// [`AutorouteResponse::try_from`] on a finished [`crate::GmiClient::autoroute_stream`].
#[derive(Clone, Debug, PartialEq)]
pub struct AutorouteResponse {
    /// Upstream model identifier selected by GMI Router.
    pub model: String,
    /// Assistant reply text.
    pub content: String,
    /// Structured routing metadata returned by GMI Router, when present.
    pub routing_metadata: Option<RoutingMetadata>,
    /// Value of the `X-Recommendation-ID` response header (or metadata fallback), when present.
    pub recommendation_id: Option<String>,
    /// Token usage reported by the upstream model, when present.
    pub usage: Usage,
    /// Full raw provider JSON document.
    pub raw: Value,
}

impl TryFrom<CompletionResponse> for AutorouteResponse {
    type Error = ProviderError;

    fn try_from(response: CompletionResponse) -> Result<Self, Self::Error> {
        let routing_metadata = match response.extras::<GmiExt>() {
            Some(Ok(extras)) => extras.routing_metadata,
            Some(Err(err)) => return Err(ProviderError::Response(err.to_string())),
            None => None,
        };

        let recommendation_id = response.provider_request_id.clone().or_else(|| {
            routing_metadata
                .as_ref()
                .and_then(|meta| meta.recommendation_id.clone())
        });

        let model = response
            .model()
            .filter(|m| !m.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                routing_metadata
                    .as_ref()
                    .map(|meta| meta.selected_model.clone())
            })
            .unwrap_or_default();

        Ok(Self {
            model,
            content: response.text(),
            routing_metadata,
            recommendation_id,
            usage: response.usage,
            raw: response.raw,
        })
    }
}
