# Changelog

All notable changes to `rig-gmicloud` will be documented in this file.

## [Unreleased]

### Fixed
- `GmiConfig::apply_headers` now marks the `Authorization` header value sensitive (`HeaderValue::set_sensitive(true)`), preventing `HeaderMap` and `http::Request` `Debug` formatting from exposing Bearer API keys on `GmiRouter`, `GmiModels`, and `GmiVerify`.
- Updated `README.md` installation snippets to use the Git dependency (`git = "https://github.com/Ashish-Soni08/rig-gmicloud"`) until `rig-gmicloud` is published to crates.io.
- `GmiChat` now maps all portable Rig `GenerationOptions` (`top_p`, `stop` (max 4), `seed`, `parallel_tool_calls`, `reasoning` via `reasoning_effort` / `{"reasoning":{"enabled":false}}`) for GMI Cloud instead of failing with `Unsupported`; `service_tier`, `cache`, `verbosity`, and `Reasoning::Budget` are refused through `OnUnsupported`.
- Corrected 8 curated model IDs against the live `docs.gmicloud.ai` catalog (`DEEPSEEK_V4_1_FLASH`, `KIMI_K3_1_PRO`, `KIMI_K3`, `GROK_4_7`, `GROK_4_6`, `CLAUDE_SONNET_4_6`, `CLAUDE_OPUS_4_7`, `CLAUDE_HAIKU_4_5`).
- `GmiRouter` no longer silently drops `tools`, `tool_choice`, `max_tokens`, `temperature`, or `output_schema`: they are refused under `OnUnsupported::Error` and skipped with a warning under `Ignore`. `accepts.tools` is now `false`, `encodes` covers only sendable media, and unsendable media fails cleanly. `README.md` documents that tool-calling agents use `gmi.chat(...)`.
- `GmiConfig` deserialization now runs full boundary validation (`try_from = "GmiConfigRaw"`): `file://`/`ftp://` URLs, queries, fragments, and embedded credentials are rejected (credentials redacted in errors), and CRLF/non-ASCII API keys fail with `InvalidApiKey`. `with_api_key` re-arms deserialized `GmiConfig` / `GmiChat` / `GmiRouter` / `GmiModels` / `GmiVerify` wires, which otherwise fail fast on encode.
- `RouterDecoder` / `RouterDocument` now parse frames once into typed DTOs: co-occurring `choices` + `routing_metadata` frames lose nothing, `"fallback_models": null` and `"data": null` deserialize as empty, split tool-call names and late `id`s are intact, invalid (empty) tool names error instead of yielding `FinishReason::ToolCalls` with zero calls, unary object `function.arguments` are serialized, `routing_metadata.selected_model` stays authoritative in both decoder and document, and usage details (`cached_tokens`, `reasoning_tokens`) are parsed.

### Changed
- `GmiChat` stores only `{ config, inner }` (fields read from `inner`), `AutorouteMessage.role` is a typed `AutorouteRole` enum (unknown roles now fail deserialization), and `AutorouteResponse` unpacking is shared via `TryFrom<CompletionResponse>`.
- `GmiOptions` serializes chat-only fields under the `"openai.chat"` section and router-only `mode` under `"gmicloud.router"`, so options never leak across routes even after request Serde round-trips; `ReasoningEffort` gained `None`, `Minimal`, `XHigh`, and `Max`.
- `Cargo.toml` trims unused dependencies (`futures` moved to dev-dependencies; `bytes`, `schemars`, and the duplicate `rig-core` dev-dep removed; `rig-agent` no longer enables `derive`), adds `required-features` for examples and the live test so `--no-default-features` builds, and CI gains least-privilege `permissions`, the no-default-features / native-tls / MSRV lanes, and a real `cargo package` verification.

## [0.1.0] - 2026-12-29

### Added
- `GmiConfig` and `GmiConfigBuilder` with environment resolution (`GMI_API_KEY` -> `GMICLOUD_API_KEY` -> `GMI_CLOUD_APIKEY`), optional `GMI_BASE_URL`, `GMI_ROUTER_BASE_URL`, and `GMI_ORGANIZATION_ID` overrides, URL/header boundary validation, and secret redaction.
- `GmiChat` (`Wire<Op = Completion>` + `ReplayTarget`) for the GMI Cloud LLM Inference API (`https://api.gmi-serving.com/v1/chat/completions`) with unary and SSE streaming, multi-turn tool calling, structured outputs, `reasoning_content` replay, `X-Organization-ID` header injection, and safe Serde serialization.
- `GmiRouter` (`Wire<Op = Completion>` + `ReplayTarget`), `RouterDecoder`, and `RouterDocument` for GMI Router (`https://console.gmicloud.ai/api/v1/ie/recommendation/autoroute`) across `cost`, `balanced`, and `quality` modes, capturing `X-Recommendation-ID` and exposing typed `RoutingMetadata` via `response.extras::<GmiExt>()` for both unary and streaming replies.
- `GmiExt`, `GmiOptions`, and `GmiExtras` Rig provider extensions (`top_k`, `ignore_eos`, `context_length_exceeded_behavior`, `reasoning_effort`, `reasoning`, and per-request `router_mode`).
- `GmiModels` (`GmiModelsDecoder`), `GmiVerify`, curated GMI Cloud model constants, and high-level `GmiClient` facade (`chat`, `completion`, `router`, `list_models`, `verify`, `autoroute`, `autoroute_stream`).
- Offline unit, wire, and `rig-agent` integration test suites plus runnable examples and a spend-capped gated live smoke runner.
