//! Synchronous decoder for GMI Router (`/autoroute`) unary and SSE streaming replies.

use std::collections::BTreeMap;

use rig_core::completion::{FinishReason, Usage};
use rig_core::error::ProviderError;
use rig_core::message::{CallId, ToolName};
use rig_core::operation::{Block, Completion, Finish};
use rig_core::wire::{Decoder, Flow, Out, WireEvent, WireFrame};
use serde_json::{Map, Value};

use crate::extension::RoutingMetadata;

/// Classified frame emitted by [`RouterDecoder`].
#[derive(Debug, Clone)]
pub enum RouterEvent {
    /// Complete unary `/autoroute` JSON response (`{ model, message, routing_metadata }`).
    Unary(Value),
    /// Proxied OpenAI-style SSE delta chunk (`{ choices: [{ delta: ... }], usage? }`).
    Chunk(Value),
    /// GMI Router's `routing_metadata` SSE event (wrapped or bare).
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
    model: Option<String>,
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

    fn decode_unary(
        &mut self,
        value: Value,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        let response_id = value
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                value
                    .pointer("/routing_metadata/recommendation_id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            })
            .map(str::to_owned);

        let model = value
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                value
                    .pointer("/routing_metadata/selected_model")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            })
            .map(str::to_owned);

        let usage = value.get("usage").map(parse_usage).unwrap_or_default();

        let message = value
            .get("message")
            .and_then(Value::as_object)
            .or_else(|| {
                value
                    .pointer("/choices/0/message")
                    .and_then(Value::as_object)
            })
            .ok_or_else(|| {
                ProviderError::Response(
                    "GMI Router unary reply contained no `message` object".to_owned(),
                )
            })?;

        let mut emitted_tool_calls = false;

        if let Some(reasoning) = extract_reasoning_text(message) {
            let idx = self.alloc_index();
            out.whole(
                idx,
                Block::Reasoning { redacted: false },
                Value::Null,
                &reasoning,
            )?;
        }

        if let Some(text) = extract_content_text(message) {
            let idx = self.alloc_index();
            out.whole(idx, Block::Text, Value::Null, &text)?;
        }

        if let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array) {
            for call in tool_calls {
                if let Some(name_str) = call.pointer("/function/name").and_then(Value::as_str)
                    && let Ok(name) = ToolName::new(name_str)
                {
                    let id = CallId::from_wire(
                        call.get("id").and_then(Value::as_str).unwrap_or_default(),
                    );
                    let args = call
                        .pointer("/function/arguments")
                        .and_then(Value::as_str)
                        .unwrap_or("{}");
                    let idx = self.alloc_index();
                    out.whole(idx, Block::Call { id, name }, call.clone(), args)?;
                    emitted_tool_calls = true;
                }
            }
        }

        let explicit_reason = value
            .get("finish_reason")
            .and_then(Value::as_str)
            .or_else(|| {
                value
                    .pointer("/choices/0/finish_reason")
                    .and_then(Value::as_str)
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
        chunk: Value,
        mut out: Out<'_, Completion>,
    ) -> Result<Flow, ProviderError> {
        if let Some(id) = chunk
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.response_id = Some(id.to_owned());
        }
        if let Some(model) = chunk
            .get("model")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.model = Some(model.to_owned());
        }
        if let Some(usage_val) = chunk.get("usage").filter(|u| !u.is_null()) {
            let parsed = parse_usage(usage_val);
            if parsed != Usage::default() {
                self.usage = parsed;
                out.usage(parsed);
            }
        }

        let Some(choices) = chunk.get("choices").and_then(Value::as_array) else {
            return Ok(Flow::More);
        };
        let choice = choices
            .iter()
            .find(|c| c.get("index").and_then(Value::as_u64).unwrap_or(0) == 0)
            .or_else(|| choices.first());
        let Some(choice) = choice else {
            return Ok(Flow::More);
        };

        if let Some(delta) = choice.get("delta").and_then(Value::as_object) {
            if let Some(reasoning) = extract_reasoning_text(delta) {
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
                out.push(idx, &reasoning)?;
            }

            if let Some(text) = extract_content_text(delta) {
                self.saw_any_content = true;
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

            if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
                for (pos, call) in tool_calls.iter().enumerate() {
                    self.saw_any_content = true;
                    let call_idx = call
                        .get("index")
                        .and_then(Value::as_u64)
                        .and_then(|v| usize::try_from(v).ok())
                        .unwrap_or(pos);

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
                        if let Some(id) = call
                            .get("id")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            entry.id = Some(id.to_owned());
                        }
                        if let Some(func) = call.get("function").and_then(Value::as_object) {
                            if let Some(name) = func
                                .get("name")
                                .and_then(Value::as_str)
                                .filter(|s| !s.is_empty())
                            {
                                entry.name.push_str(name);
                            }
                            if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                                if entry.opened {
                                    out.push(writer_index, args)?;
                                } else {
                                    entry.arguments.push_str(args);
                                }
                            }
                        }
                        if !entry.opened
                            && !entry.name.is_empty()
                            && let Ok(tool_name) = ToolName::new(entry.name.clone())
                        {
                            let id = CallId::from_wire(entry.id.as_deref().unwrap_or_default());
                            out.open(
                                writer_index,
                                Block::Call {
                                    id,
                                    name: tool_name,
                                },
                                Value::Null,
                            )?;
                            entry.opened = true;
                            if !entry.arguments.is_empty() {
                                let pending = std::mem::take(&mut entry.arguments);
                                out.push(writer_index, &pending)?;
                            }
                        }
                    }
                }
            }
        }

        if let Some(reason) = choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.finish_reason = Some(parse_finish_reason(reason));
        }

        Ok(Flow::More)
    }

    fn finalize_stream(&mut self, mut out: Out<'_, Completion>) -> Result<Flow, ProviderError> {
        out.finish_open()?;
        let has_calls = !self.calls.is_empty();
        let reason = self.finish_reason.clone().or_else(|| {
            if self.saw_any_content || self.model.is_some() {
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
            model: self.model.clone(),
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

        let value = match serde_json::from_str::<Value>(trimmed) {
            Ok(val) => val,
            Err(err) => return WireEvent::Corrupt(err),
        };

        let Some(obj) = value.as_object() else {
            return match serde_json::from_value::<Map<String, Value>>(value) {
                Ok(_) => unreachable!(),
                Err(err) => WireEvent::Corrupt(err),
            };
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
                .unwrap_or_else(|| value.to_string());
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
            return WireEvent::Known(RouterEvent::Unary(value));
        }

        // 3. GMI Router `routing_metadata` SSE frame (wrapped or bare).
        if let Some(meta_val) = obj.get("routing_metadata").filter(|v| v.is_object()) {
            return match serde_json::from_value::<RoutingMetadata>(meta_val.clone()) {
                Ok(meta) => WireEvent::Known(RouterEvent::RoutingMetadata(meta)),
                Err(err) => WireEvent::Corrupt(err),
            };
        }
        if obj.get("selected_model").is_some_and(Value::is_string) && !obj.contains_key("choices") {
            return match serde_json::from_value::<RoutingMetadata>(value) {
                Ok(meta) => WireEvent::Known(RouterEvent::RoutingMetadata(meta)),
                Err(err) => WireEvent::Corrupt(err),
            };
        }

        // 4. Proxied OpenAI streaming chunk (`choices`, `usage`, or `chat.completion.chunk`).
        if obj.get("choices").is_some_and(Value::is_array)
            || obj.get("usage").is_some_and(Value::is_object)
            || obj.get("object").and_then(Value::as_str) == Some("chat.completion.chunk")
        {
            return WireEvent::Known(RouterEvent::Chunk(value));
        }

        let event_type = obj
            .get("type")
            .or_else(|| obj.get("object"))
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        WireEvent::Unknown {
            event_type,
            value: rig_core::streaming::UnknownPayload::new(value),
        }
    }

    fn decode(
        &mut self,
        event: Self::Event,
        out: Out<'id, Completion>,
    ) -> Result<Flow, ProviderError> {
        match event {
            RouterEvent::Failure(err) => Err(err),
            RouterEvent::Unary(value) => self.decode_unary(value, out),
            RouterEvent::Chunk(chunk) => self.decode_chunk(chunk, out),
            RouterEvent::RoutingMetadata(meta) => {
                if !meta.selected_model.is_empty() {
                    self.model = Some(meta.selected_model);
                }
                if self.response_id.is_none() {
                    self.response_id = meta.recommendation_id;
                }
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

fn extract_reasoning_text(obj: &Map<String, Value>) -> Option<String> {
    for key in ["reasoning_content", "reasoning", "reasoning_text"] {
        if let Some(text) = obj
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            return Some(text.to_owned());
        }
    }
    None
}

fn extract_content_text(obj: &Map<String, Value>) -> Option<String> {
    match obj.get("content") {
        Some(Value::String(text)) if !text.is_empty() => Some(text.clone()),
        Some(Value::Array(parts)) => {
            let mut combined = String::new();
            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    combined.push_str(text);
                }
            }
            (!combined.is_empty()).then_some(combined)
        }
        _ => None,
    }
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

fn parse_usage(value: &Value) -> Usage {
    let mut usage = Usage::default();
    if let Some(prompt) = value.get("prompt_tokens").and_then(Value::as_u64) {
        usage.input_tokens = Some(prompt);
    }
    if let Some(completion) = value.get("completion_tokens").and_then(Value::as_u64) {
        usage.output_tokens = Some(completion);
    }
    if let Some(total) = value.get("total_tokens").and_then(Value::as_u64) {
        usage.total_tokens = Some(total);
    }
    usage
}
