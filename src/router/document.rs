//! Streamed document reassembler for GMI Router (`/autoroute`) replies.
//!
//! Unifies streamed OpenAI-style delta chunks and GMI Router's `routing_metadata`
//! SSE event into the same JSON shape as a unary `/autoroute` response so
//! `response.extras::<GmiExt>()` works identically for both modes.

use std::collections::BTreeMap;

use rig_core::operation::Completion;
use rig_core::wire::document::{Reassemble, Serves};
use serde_json::{Map, Value, json};

use crate::extension::RoutingMetadata;
use crate::router::decoder::{RouterChunk, RouterEvent, RouterMessagePayload, RouterUsage};

#[derive(Default)]
struct ReassembledCall {
    id: String,
    kind: String,
    name: String,
    arguments: String,
}

/// Reassembles streamed GMI Router events into a unified unary-shaped JSON document.
#[derive(Default)]
pub struct RouterDocument {
    unary: Option<Value>,
    saw_stream_data: bool,
    id: Option<String>,
    chunk_model: Option<String>,
    content: String,
    reasoning: String,
    calls: BTreeMap<usize, ReassembledCall>,
    finish_reason: Option<String>,
    usage: Option<RouterUsage>,
    routing_metadata: Option<RoutingMetadata>,
}

impl Reassemble<RouterEvent> for RouterDocument {
    fn absorb(&mut self, event: &RouterEvent) {
        match event {
            RouterEvent::Unary { raw, .. } => {
                self.unary = Some(raw.clone());
            }
            RouterEvent::RoutingMetadata(meta) => {
                self.saw_stream_data = true;
                self.routing_metadata = Some(meta.clone());
            }
            RouterEvent::Chunk(chunk) => {
                self.saw_stream_data = true;
                self.absorb_chunk(chunk);
            }
            RouterEvent::Done | RouterEvent::Failure(_) => {}
        }
    }

    fn finish(self) -> Value {
        if let Some(unary) = self.unary {
            return unary;
        }
        if !self.saw_stream_data {
            return Value::Null;
        }

        let mut message = Map::new();
        message.insert("role".to_owned(), Value::String("assistant".to_owned()));
        message.insert("content".to_owned(), Value::String(self.content));
        if !self.reasoning.is_empty() {
            message.insert(
                "reasoning_content".to_owned(),
                Value::String(self.reasoning),
            );
        }
        if !self.calls.is_empty() {
            let calls: Vec<Value> = self
                .calls
                .into_values()
                .map(|call| {
                    json!({
                        "id": call.id,
                        "type": if call.kind.is_empty() { "function" } else { call.kind.as_str() },
                        "function": {
                            "name": call.name,
                            "arguments": call.arguments,
                        }
                    })
                })
                .collect();
            message.insert("tool_calls".to_owned(), Value::Array(calls));
        }

        let mut doc = Map::new();
        if let Some(id) = self.id {
            doc.insert("id".to_owned(), Value::String(id));
        }
        if let Some(model) = self
            .routing_metadata
            .as_ref()
            .map(|meta| meta.selected_model.clone())
            .filter(|m| !m.is_empty())
            .or(self.chunk_model)
        {
            doc.insert("model".to_owned(), Value::String(model));
        }
        doc.insert("message".to_owned(), Value::Object(message));
        if let Some(reason) = self.finish_reason {
            doc.insert("finish_reason".to_owned(), Value::String(reason));
        }
        if let Some(usage) = self.usage
            && let Ok(val) = serde_json::to_value(usage)
        {
            doc.insert("usage".to_owned(), val);
        }
        if let Some(meta) = self.routing_metadata
            && let Ok(val) = serde_json::to_value(meta)
        {
            doc.insert("routing_metadata".to_owned(), val);
        }

        Value::Object(doc)
    }
}

impl Serves<Completion> for RouterDocument {}

impl RouterDocument {
    fn absorb_chunk(&mut self, chunk: &RouterChunk) {
        if let Some(meta) = chunk.routing_metadata.as_ref() {
            self.routing_metadata = Some(meta.clone());
        }
        if let Some(id) = chunk.id.as_deref().filter(|s| !s.is_empty()) {
            self.id = Some(id.to_owned());
        }
        if let Some(model) = chunk.model.as_deref().filter(|s| !s.is_empty()) {
            self.chunk_model = Some(model.to_owned());
        }
        if let Some(usage) = chunk.usage.as_ref().filter(|u| !u.is_empty()) {
            self.usage = Some(usage.clone());
        }
        let Some(choice) = chunk.primary_choice() else {
            return;
        };
        if let Some(reason) = choice.finish_reason.as_deref().filter(|s| !s.is_empty()) {
            self.finish_reason = Some(reason.to_owned());
        }
        if let Some(delta) = choice.delta.as_ref() {
            self.absorb_delta(delta);
        }
    }

    fn absorb_delta(&mut self, delta: &RouterMessagePayload) {
        if let Some(reasoning) = delta.reasoning_text() {
            self.reasoning.push_str(reasoning);
        }
        if let Some(content) = delta.content_text() {
            self.content.push_str(&content);
        }
        for (pos, call) in delta.tool_calls.iter().enumerate() {
            let idx = call.index.unwrap_or(pos);
            let entry = self.calls.entry(idx).or_default();
            if let Some(id) = call.id.as_deref().filter(|s| !s.is_empty()) {
                entry.id = id.to_owned();
            }
            if let Some(kind) = call.kind.as_deref().filter(|s| !s.is_empty()) {
                entry.kind = kind.to_owned();
            }
            if let Some(func) = call.function.as_ref() {
                if let Some(name) = func.name.as_deref().filter(|s| !s.is_empty()) {
                    entry.name.push_str(name);
                }
                if let Some(args) = func.arguments_string() {
                    entry.arguments.push_str(&args);
                }
            }
        }
    }
}
