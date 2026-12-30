//! Synchronous decoder and typed DTOs for GMI Router (`/autoroute`) unary and SSE replies.

use std::collections::BTreeMap;

use rig_core::completion::{FinishReason, Usage};
use rig_core::error::ProviderError;
use rig_core::message::{CallId, ToolName};
use rig_core::operation::{Block, Completion, Finish};
use rig_core::wire::{Decoder, Flow, Out, WireEvent, WireFrame};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::extension::{RoutingMetadata, deserialize_null_default};

/// Prompt token breakdown reported in OpenAI-compatible usage objects.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PromptTokensDetails {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u64>,
}

/// Completion token breakdown reported in OpenAI-compatible usage objects.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct CompletionTokensDetails {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u64>,
}

/// OpenAI-compatible token usage object parsed once and shared across decoder and document.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RouterUsage {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens_details: Option<CompletionTokensDetails>,
}

impl RouterUsage {
    pub(crate) fn is_empty(&self) -> bool {
        self.prompt_tokens.is_none()
            && self.completion_tokens.is_none()
            && self.total_tokens.is_none()
            && self
                .prompt_tokens_details
                .as_ref()
                .and_then(|d| d.cached_tokens)
                .is_none()
            && self
                .completion_tokens_details
                .as_ref()
                .and_then(|d| d.reasoning_tokens)
                .is_none()
    }

    pub(crate) fn to_usage(&self) -> Usage {
        let mut usage = Usage::default();
        usage.input_tokens = self.prompt_tokens;
        usage.output_tokens = self.completion_tokens;
        usage.total_tokens = self.total_tokens;
        usage.cached_input_tokens = self
            .prompt_tokens_details
            .as_ref()
            .and_then(|d| d.cached_tokens);
        usage.reasoning_tokens = self
            .completion_tokens_details
            .as_ref()
            .and_then(|d| d.reasoning_tokens);
        usage
    }
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct RouterContentPart {
    #[serde(default)]
    pub text: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum RouterContent {
    Text(String),
    Parts(Vec<RouterContentPart>),
}

impl RouterContent {
    pub(crate) fn non_empty_text(&self) -> Option<String> {
        match self {
            Self::Text(text) => (!text.is_empty()).then(|| text.clone()),
            Self::Parts(parts) => {
                let mut combined = String::new();
                for part in parts {
                    if let Some(text) = part.text.as_deref() {
                        combined.push_str(text);
                    }
                }
                (!combined.is_empty()).then_some(combined)
            }
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct RouterToolFunction {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub arguments: Option<Value>,
}

impl RouterToolFunction {
    pub(crate) fn arguments_string(&self) -> Option<String> {
        match self.arguments.as_ref() {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(other) => serde_json::to_string(other).ok(),
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct RouterToolCall {
    #[serde(default)]
    pub index: Option<usize>,
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default, rename = "type")]
    pub kind: Option<String>,
    #[serde(default)]
    pub function: Option<RouterToolFunction>,
}

/// Shared assistant message / streaming delta payload used by both decoder and document.
#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct RouterMessagePayload {
    #[serde(default)]
    pub content: Option<RouterContent>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default)]
    pub reasoning_text: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub tool_calls: Vec<RouterToolCall>,
}

impl RouterMessagePayload {
    pub(crate) fn reasoning_text(&self) -> Option<&str> {
        [
            self.reasoning_content.as_deref(),
            self.reasoning.as_deref(),
            self.reasoning_text.as_deref(),
        ]
        .into_iter()
        .flatten()
        .find(|s| !s.is_empty())
    }

    pub(crate) fn content_text(&self) -> Option<String> {
        self.content
            .as_ref()
            .and_then(RouterContent::non_empty_text)
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct RouterChoice {
    #[serde(default)]
    pub index: Option<usize>,
    #[serde(default)]
    pub delta: Option<RouterMessagePayload>,
    #[serde(default)]
    pub message: Option<RouterMessagePayload>,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

/// Parsed unary `/autoroute` JSON payload (`{ model, message, routing_metadata }`).
#[derive(Clone, Debug, Default, Deserialize)]
pub struct RouterUnary {
    #[serde(default)]
    pub(crate) id: Option<String>,
    #[serde(default)]
    pub(crate) model: Option<String>,
    #[serde(default)]
    pub(crate) message: Option<RouterMessagePayload>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub(crate) choices: Vec<RouterChoice>,
    #[serde(default)]
    pub(crate) finish_reason: Option<String>,
    #[serde(default)]
    pub(crate) usage: Option<RouterUsage>,
    #[serde(default)]
    pub(crate) routing_metadata: Option<RoutingMetadata>,
}

impl RouterUnary {
    fn primary_choice(&self) -> Option<&RouterChoice> {
        self.choices
            .iter()
            .find(|c| c.index.unwrap_or(0) == 0)
            .or_else(|| self.choices.first())
    }

    fn primary_message(&self) -> Option<&RouterMessagePayload> {
        self.message
            .as_ref()
            .or_else(|| self.primary_choice().and_then(|c| c.message.as_ref()))
    }
}

/// Parsed SSE delta chunk from GMI Router (optionally co-carrying `routing_metadata`).
#[derive(Clone, Debug, Default, Deserialize)]
pub struct RouterChunk {
    #[serde(default)]
    pub(crate) id: Option<String>,
    #[serde(default)]
    pub(crate) model: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub(crate) choices: Vec<RouterChoice>,
    #[serde(default)]
    pub(crate) usage: Option<RouterUsage>,
    #[serde(default)]
    pub(crate) routing_metadata: Option<RoutingMetadata>,
}

impl RouterChunk {
    pub(crate) fn primary_choice(&self) -> Option<&RouterChoice> {
        self.choices
            .iter()
            .find(|c| c.index.unwrap_or(0) == 0)
            .or_else(|| self.choices.first())
    }
}

/// Classified frame emitted by [`RouterDecoder`].
#[derive(Debug, Clone)]
pub enum RouterEvent {
    /// Complete unary `/autoroute` JSON response (`{ model, message, routing_metadata }`).
    Unary {
        /// Verbatim provider JSON preserved for `CompletionResponse.raw`.
        raw: Value,
        /// Typed parsed unary payload.
        parsed: Box<RouterUnary>,
    },
    /// Proxied OpenAI-style SSE delta chunk (may also include `routing_metadata`).
    Chunk(Box<RouterChunk>),
    /// Standalone GMI Router `routing_metadata` SSE event (wrapped or bare).
    RoutingMetadata(RoutingMetadata),
    /// Terminal `[DONE]` SSE sentinel.
    Done,
    /// In-band error envelope delivered on HTTP 200 or mid-stream SSE.
    Failure(ProviderError),
}

struct OpenRouterCall {
    writer_index: usize,
    opened: bool,
    id: Option<String>,
    name: String,
    arguments: String,
}

/// Decoder for both unary and SSE streaming replies from GMI Router (`/autoroute`).
#[derive(Default)]
pub struct RouterDecoder {
    next_index: usize,
    text_index: Option<usize>,
    reasoning_index: Option<usize>,
    calls: BTreeMap<usize, OpenRouterCall>,
    response_id: Option<String>,
    routing_model: Option<String>,
    chunk_model: Option<String>,
    usage: Usage,
    finish_reason: Option<FinishReason>,
    saw_any_content: bool,
}

impl RouterDecoder {
    fn alloc_index(&mut self) -> usize {
        let idx = self.next_index;
        self.next_index += 1;
        idx
    }

    fn apply_routing_metadata(&mut self, meta: &RoutingMetadata) {
        if !meta.selected_model.is_empty() {
            self.routing_model = Some(meta.selected_model.clone());
        }
        if self.response_id.is_none()
            && let Some(rec_id) = meta.recommendation_id.as_deref().filter(|s| !s.is_empty())
        {
            self.response_id = Some(rec_id.to_owned());
        }
    }

    fn close_reasoning(&mut self, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
        if let Some(idx) = self.reasoning_index.take() {
            out.close(idx)?;
        }
        Ok(())
    }

    fn close_text(&mut self, out: &mut Out<'_, Completion>) -> Result<(), ProviderError> {
        if let Some(idx) = self.text_index.take() {
            out.close(idx)?;
        }
        Ok(())
    }

    fn open_buffered_call(
        call: &mut OpenRouterCall,
        out: &mut Out<'_, Completion>,
    ) -> Result<(), ProviderError> {
        if call.opened {
            return Ok(());
        }
        if call.name.is_empty() {
            return Err(ProviderError::Response(
                "GMI Router streamed a tool call without a function name".to_owned(),
            ));
        }
        let tool_name = ToolName::new(call.name.clone()).map_err(|err| {
            ProviderError::Response(format!(
                "GMI Router returned invalid tool name `{}`: {err}",
                call.name
            ))
        })?;
        let id = CallId::from_wire(call.id.as_deref().unwrap_or_default());
        out.open(
            call.writer_index,
            Block::Call {
                id,
                name: tool_name,
            },
            Value::Null,
        )?;
        call.opened = true;
        if !call.arguments.is_empty() {
            let pending = std::mem::take(&mut call.arguments);
            out.push(call.writer_index, &pending)?;
        }
        Ok(())
    }

    fn decode_unary(
        &mut self,
        parsed: RouterUnary,
        raw: &Value,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        let response_id = parsed
            .id
            .as_deref()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                parsed
                    .routing_metadata
                    .as_ref()
                    .and_then(|m| m.recommendation_id.as_deref())
                    .filter(|s| !s.is_empty())
            })
            .map(str::to_owned);

        let model = parsed
            .routing_metadata
            .as_ref()
            .map(|m| m.selected_model.as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| parsed.model.as_deref().filter(|s| !s.is_empty()))
            .map(str::to_owned);

        let usage = parsed
            .usage
            .as_ref()
            .map(RouterUsage::to_usage)
            .unwrap_or_default();

        let message = parsed.primary_message().ok_or_else(|| {
            ProviderError::Response(
                "GMI Router unary reply contained no `message` object".to_owned(),
            )
        })?;

        if let Some(reasoning) = message.reasoning_text() {
            let idx = self.alloc_index();
            out.whole(
                idx,
                Block::Reasoning { redacted: false },
                Value::Null,
                reasoning,
            )?;
        }

        if let Some(text) = message.content_text() {
            let idx = self.alloc_index();
            out.whole(idx, Block::Text, Value::Null, &text)?;
        }

        let raw_calls = raw
            .pointer("/message/tool_calls")
            .or_else(|| raw.pointer("/choices/0/message/tool_calls"))
            .and_then(Value::as_array);

        let mut emitted_tool_calls = false;
        for (pos, call) in message.tool_calls.iter().enumerate() {
            let Some(func) = call.function.as_ref() else {
                return Err(ProviderError::Response(
                    "GMI Router unary tool call missing `function` object".to_owned(),
                ));
            };
            let name_str = func.name.as_deref().unwrap_or_default();
            let name = ToolName::new(name_str).map_err(|err| {
                ProviderError::Response(format!(
                    "GMI Router returned invalid tool name `{name_str}`: {err}"
                ))
            })?;
            let id = CallId::from_wire(call.id.as_deref().unwrap_or_default());
            let args = func.arguments_string().unwrap_or_else(|| "{}".to_owned());
            let native = raw_calls
                .and_then(|arr| arr.get(pos))
                .cloned()
                .unwrap_or(Value::Null);
            let idx = self.alloc_index();
            out.whole(idx, Block::Call { id, name }, native, &args)?;
            emitted_tool_calls = true;
        }

        let explicit_reason = parsed
            .finish_reason
            .as_deref()
            .or_else(|| {
                parsed
                    .primary_choice()
                    .and_then(|c| c.finish_reason.as_deref())
            })
            .filter(|s| !s.is_empty())
            .map(parse_finish_reason);

        let reason = explicit_reason.unwrap_or(if emitted_tool_calls {
            FinishReason::ToolCalls
        } else {
            FinishReason::Stop
        });

        Ok(out.end(Finish {
            usage,
            reason: Some(reason),
            response_id,
            model,
            error: None,
        }))
    }

    fn decode_chunk(
        &mut self,
        chunk: RouterChunk,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        if let Some(meta) = chunk.routing_metadata.as_ref() {
            self.apply_routing_metadata(meta);
        }
        if let Some(id) = chunk.id.as_deref().filter(|s| !s.is_empty()) {
            self.response_id = Some(id.to_owned());
        }
        if let Some(model) = chunk.model.as_deref().filter(|s| !s.is_empty()) {
            self.chunk_model = Some(model.to_owned());
        }
        if let Some(usage_dto) = chunk.usage.as_ref().filter(|u| !u.is_empty()) {
            let parsed = usage_dto.to_usage();
            self.usage = parsed;
            out.usage(parsed);
        }

        let Some(choice) = chunk.primary_choice() else {
            return Ok(Flow::More);
        };

        if let Some(delta) = choice.delta.as_ref() {
            if let Some(reasoning) = delta.reasoning_text() {
                self.saw_any_content = true;
                let idx = match self.reasoning_index {
                    Some(idx) => idx,
                    None => {
                        let idx = self.alloc_index();
                        out.open(idx, Block::Reasoning { redacted: false }, Value::Null)?;
                        self.reasoning_index = Some(idx);
                        idx
                    }
                };
                out.push(idx, reasoning)?;
            }

            if let Some(text) = delta.content_text() {
                self.saw_any_content = true;
                self.close_reasoning(&mut out)?;
                let idx = match self.text_index {
                    Some(idx) => idx,
                    None => {
                        let idx = self.alloc_index();
                        out.open(idx, Block::Text, Value::Null)?;
                        self.text_index = Some(idx);
                        idx
                    }
                };
                out.push(idx, &text)?;
            }

            if !delta.tool_calls.is_empty() {
                self.close_reasoning(&mut out)?;
                self.close_text(&mut out)?;
                for (pos, call) in delta.tool_calls.iter().enumerate() {
                    self.saw_any_content = true;
                    let call_idx = call.index.unwrap_or(pos);

                    let writer_index = match self.calls.get(&call_idx) {
                        Some(existing) => existing.writer_index,
                        None => {
                            let idx = self.alloc_index();
                            self.calls.insert(
                                call_idx,
                                OpenRouterCall {
                                    writer_index: idx,
                                    opened: false,
                                    id: None,
                                    name: String::new(),
                                    arguments: String::new(),
                                },
                            );
                            idx
                        }
                    };

                    if let Some(entry) = self.calls.get_mut(&call_idx) {
                        if let Some(id) = call.id.as_deref().filter(|s| !s.is_empty()) {
                            entry.id = Some(id.to_owned());
                        }
                        if let Some(func) = call.function.as_ref() {
                            if let Some(name) = func.name.as_deref().filter(|s| !s.is_empty()) {
                                entry.name.push_str(name);
                            }
                            if let Some(args) = func.arguments_string() {
                                if entry.opened {
                                    out.push(writer_index, &args)?;
                                } else {
                                    entry.arguments.push_str(&args);
                                }
                            }
                        }
                        // Defer opening until arguments arrive (or stream finalizes) so
                        // split `function.name` fragments and late `id` fields are intact.
                        if !entry.opened && !entry.name.is_empty() && !entry.arguments.is_empty() {
                            Self::open_buffered_call(entry, &mut out)?;
                        }
                    }
                }
            }
        }

        if let Some(reason) = choice.finish_reason.as_deref().filter(|s| !s.is_empty()) {
            self.finish_reason = Some(parse_finish_reason(reason));
        }

        Ok(Flow::More)
    }

    fn finalize_stream(&mut self, mut out: Out<'_, Completion>) -> Result<Flow, ProviderError> {
        let mut has_calls = false;
        for call in self.calls.values_mut() {
            Self::open_buffered_call(call, &mut out)?;
            if call.opened {
                has_calls = true;
            }
        }
        out.finish_open()?;

        let model = self
            .routing_model
            .clone()
            .or_else(|| self.chunk_model.clone());
        let reason = self.finish_reason.clone().or_else(|| {
            if self.saw_any_content || model.is_some() {
                Some(if has_calls {
                    FinishReason::ToolCalls
                } else {
                    FinishReason::Stop
                })
            } else {
                None
            }
        });
        Ok(out.end(Finish {
            usage: self.usage,
            reason,
            response_id: self.response_id.clone(),
            model,
            error: None,
        }))
    }
}

impl<'id> Decoder<'id, Completion> for RouterDecoder {
    type Event = RouterEvent;

    fn classify(&self, frame: WireFrame) -> WireEvent<Self::Event> {
        let raw_text = frame.as_str();
        let trimmed = raw_text.trim();
        if trimmed == "[DONE]" {
            return WireEvent::Known(RouterEvent::Done);
        }

        let obj = match serde_json::from_str::<Map<String, Value>>(trimmed) {
            Ok(map) => map,
            Err(err) => return WireEvent::Corrupt(err),
        };

        // 1. In-band / mid-stream error envelopes must never be swallowed as normal stops.
        if let Some(err_val) = obj.get("error").filter(|v| !v.is_null()) {
            let message = extract_error_message(err_val);
            return WireEvent::Known(RouterEvent::Failure(ProviderError::Response(message)));
        }
        if obj.get("type").and_then(Value::as_str) == Some("error") {
            let message = obj
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .unwrap_or_else(|| Value::Object(obj.clone()).to_string());
            return WireEvent::Known(RouterEvent::Failure(ProviderError::Response(message)));
        }

        // 2. Unary `/autoroute` response (`{ model, message, routing_metadata }`)
        // or OpenAI unary response (`{ choices: [{ message: ... }] }`).
        if obj.get("message").is_some_and(Value::is_object)
            || obj
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|arr| arr.first())
                .and_then(|c| c.get("message"))
                .is_some_and(Value::is_object)
        {
            let raw = Value::Object(obj);
            return match serde_json::from_value::<RouterUnary>(raw.clone()) {
                Ok(parsed) => WireEvent::Known(RouterEvent::Unary {
                    raw,
                    parsed: Box::new(parsed),
                }),
                Err(err) => WireEvent::Corrupt(err),
            };
        }

        // 3. Proxied OpenAI streaming chunk (checked BEFORE standalone `routing_metadata`
        // so frames carrying BOTH `choices`/`usage` and `routing_metadata` lose nothing).
        if obj.get("choices").is_some_and(Value::is_array)
            || obj.get("usage").is_some_and(Value::is_object)
            || obj.get("object").and_then(Value::as_str) == Some("chat.completion.chunk")
        {
            return match serde_json::from_value::<RouterChunk>(Value::Object(obj)) {
                Ok(chunk) => WireEvent::Known(RouterEvent::Chunk(Box::new(chunk))),
                Err(err) => WireEvent::Corrupt(err),
            };
        }

        // 4. Standalone GMI Router `routing_metadata` SSE frame (wrapped or bare).
        if let Some(meta_val) = obj.get("routing_metadata").filter(|v| v.is_object()) {
            return match serde_json::from_value::<RoutingMetadata>(meta_val.clone()) {
                Ok(meta) => WireEvent::Known(RouterEvent::RoutingMetadata(meta)),
                Err(err) => WireEvent::Corrupt(err),
            };
        }
        if obj.get("selected_model").is_some_and(Value::is_string) {
            return match serde_json::from_value::<RoutingMetadata>(Value::Object(obj)) {
                Ok(meta) => WireEvent::Known(RouterEvent::RoutingMetadata(meta)),
                Err(err) => WireEvent::Corrupt(err),
            };
        }

        let event_type = obj
            .get("type")
            .or_else(|| obj.get("object"))
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        WireEvent::Unknown {
            event_type,
            value: rig_core::streaming::UnknownPayload::new(Value::Object(obj)),
        }
    }

    fn decode(
        &mut self,
        event: Self::Event,
        out: Out<'id, Completion>,
    ) -> Result<Flow, ProviderError> {
        match event {
            RouterEvent::Failure(err) => Err(err),
            RouterEvent::Unary { raw, parsed } => self.decode_unary(*parsed, &raw, out),
            RouterEvent::Chunk(chunk) => self.decode_chunk(*chunk, out),
            RouterEvent::RoutingMetadata(meta) => {
                self.apply_routing_metadata(&meta);
                Ok(Flow::More)
            }
            RouterEvent::Done => self.finalize_stream(out),
        }
    }

    fn eof(&mut self, out: Out<'id, Completion>) -> Result<Flow, ProviderError> {
        if self.finish_reason.is_some() {
            self.finalize_stream(out)
        } else {
            Err(ProviderError::Truncated)
        }
    }
}

fn extract_error_message(err_val: &Value) -> String {
    if let Some(msg) = err_val.as_str() {
        return msg.to_owned();
    }
    if let Some(msg) = err_val.get("message").and_then(Value::as_str) {
        return msg.to_owned();
    }
    err_val.to_string()
}

fn parse_finish_reason(reason: &str) -> FinishReason {
    match reason {
        "stop" => FinishReason::Stop,
        "length" | "max_tokens" => FinishReason::Length,
        "tool_calls" | "function_call" => FinishReason::ToolCalls,
        "content_filter" => FinishReason::ContentFilter,
        other => FinishReason::Other(other.to_owned()),
    }
}
