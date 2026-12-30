# Changelog

All notable changes to `rig-gmicloud` will be documented in this file.

## [0.1.0] - 2026-12-29

### Added
- `GmiConfig` and `GmiConfigBuilder` with environment resolution (`GMI_API_KEY` -> `GMICLOUD_API_KEY` -> `GMI_CLOUD_APIKEY`), optional `GMI_BASE_URL`, `GMI_ROUTER_BASE_URL`, and `GMI_ORGANIZATION_ID` overrides, URL/header boundary validation, and secret redaction.
- `GmiChat` (`Wire<Op = Completion>` + `ReplayTarget`) for the GMI Cloud LLM Inference API (`https://api.gmi-serving.com/v1/chat/completions`) with unary and SSE streaming, multi-turn tool calling, structured outputs, `reasoning_content` replay, `X-Organization-ID` header injection, and safe Serde serialization.
- `GmiRouter` (`Wire<Op = Completion>` + `ReplayTarget`), `RouterDecoder`, and `RouterDocument` for GMI Router (`https://console.gmicloud.ai/api/v1/ie/recommendation/autoroute`) across `cost`, `balanced`, and `quality` modes, capturing `X-Recommendation-ID` and exposing typed `RoutingMetadata` via `response.extras::<GmiExt>()` for both unary and streaming replies.
- `GmiExt`, `GmiOptions`, and `GmiExtras` Rig provider extensions (`top_k`, `ignore_eos`, `context_length_exceeded_behavior`, `reasoning_effort`, `reasoning`, and per-request `router_mode`).
- `GmiModels` (`GmiModelsDecoder`), `GmiVerify`, curated GMI Cloud model constants, and high-level `GmiClient` facade (`chat`, `completion`, `router`, `list_models`, `verify`, `autoroute`, `autoroute_stream`).
- Offline unit, wire, and `rig-agent` integration test suites plus runnable examples and a spend-capped gated live smoke runner.
