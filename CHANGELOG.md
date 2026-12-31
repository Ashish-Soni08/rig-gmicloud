# Changelog

All notable changes to `rig-gmicloud` will be documented in this file.

## [Unreleased]

## [0.1.0] - 2026-12-31

### Added
- `GmiConfig` and `GmiConfigBuilder` with environment resolution (`GMI_API_KEY` -> `GMICLOUD_API_KEY` -> `GMI_CLOUD_APIKEY`), optional `GMI_BASE_URL`, `GMI_ROUTER_BASE_URL`, and `GMI_ORGANIZATION_ID` overrides, strict URL/header/API-key boundary validation on construction and deserialization, sensitive `Authorization` header marking (`HeaderValue::set_sensitive(true)`), secret redaction, and `with_api_key` re-arming.
- `GmiChat` (`Wire<Op = Completion>` + `ReplayTarget`) for the GMI Cloud LLM Inference API (`https://api.gmi-serving.com/v1/chat/completions`) with unary and SSE streaming, portable Rig `GenerationOptions` mapping (`top_p`, `stop`, `seed`, `parallel_tool_calls`, `reasoning`), multi-turn tool calling, structured outputs, `reasoning_content` replay, `X-Organization-ID` header injection, and safe Serde serialization.
- `GmiRouter` (`Wire<Op = Completion>` + `ReplayTarget`), `RouterDecoder`, and `RouterDocument` for GMI Router (`https://console.gmicloud.ai/api/v1/ie/recommendation/autoroute`) across `cost`, `balanced`, and `quality` modes, capturing `X-Recommendation-ID` and exposing typed `RoutingMetadata` via `response.extras::<GmiExt>()` for both unary and streaming replies, with `OnUnsupported` handling for unsupported generation options and typed `AutorouteRole`.
- `GmiExt`, `GmiOptions`, and `GmiExtras` Rig provider extensions (`top_k`, `ignore_eos`, `context_length_exceeded_behavior`, `reasoning_effort`, `reasoning`, and per-request `router_mode`) with route-scoped serialization (`openai.chat` vs `gmicloud.router`).
- `GmiModels` (`GmiModelsDecoder`), `GmiVerify`, curated GMI Cloud model constants verified against the GMI Cloud catalog, and high-level `GmiClient` facade (`chat`, `completion`, `router`, `list_models`, `verify`, `autoroute`, `autoroute_stream`).
- Optional transport and TLS feature flags (`default = ["reqwest", "rustls"]`, `native-tls`, and `--no-default-features` support for custom `HttpClientExt` transports).
- Offline unit, wire, doc, and `rig-agent` integration test suites, runnable examples, gated spend-capped live smoke verification, CI matrix (including MSRV `1.97.1`, `--no-default-features`, `native-tls`, and `cargo package`), and automated crates.io + GitHub Releases workflow (`.github/workflows/release.yml`).

[Unreleased]: https://github.com/Ashish-Soni08/rig-gmicloud/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Ashish-Soni08/rig-gmicloud/releases/tag/v0.1.0
