# rig-gmicloud

[![crates.io](https://img.shields.io/crates/v/rig-gmicloud.svg)](https://crates.io/crates/rig-gmicloud)
[![docs.rs](https://docs.rs/rig-gmicloud/badge.svg)](https://docs.rs/rig-gmicloud)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Idiomatic, strictly typed Rust provider connecting [Rig](https://github.com/0xPlaygrounds/rig) (`rig-core 0.47.2` + `rig-agent`) to **GMI Cloud** across both inference surfaces:

1. **GMI Cloud LLM Inference API** (`https://api.gmi-serving.com/v1`) — unary and SSE streaming chat completions, multi-turn tool calling, structured outputs (`response_format`), reasoning models (`reasoning_content`, `reasoning_effort`, `reasoning`), model discovery (`GET /models`), credential verification (`verify()`), and multi-organization routing (`X-Organization-ID`).
2. **GMI Router** (`https://console.gmicloud.ai/api/v1/ie/recommendation/autoroute`) — automatic model selection across `cost`, `balanced`, and `quality` modes as a first-class Rig `Wire<Op = Completion>` (`Model<GmiRouter>`, compatible with `rig-agent`) and standalone typed client (`client.autoroute(...)` / `client.autoroute_stream(...)`), exposing `RoutingMetadata` via `response.extras::<GmiExt>()` and `X-Recommendation-ID` via `response.provider_request_id` for both unary and streaming replies.

## Installation

Add `rig-gmicloud` and `rig-core` to your `Cargo.toml` (requires Rust `>= 1.97.1`, Edition 2024):

```toml
[dependencies]
futures = "0.3"
rig-core = "0.47.2"
rig-gmicloud = "0.1.0"
tokio = { version = "1", features = ["macros", "rt-multi-thread"] }
```

To bring your own `HttpClientExt` transport (or compile for WASM without `reqwest`), disable default features:

```toml
[dependencies]
rig-gmicloud = { version = "0.1.0", default-features = false }
```

To install the latest unreleased commit from source instead of crates.io:

```toml
[dependencies]
rig-gmicloud = { git = "https://github.com/Ashish-Soni08/rig-gmicloud" }
```

Available feature flags:
- `default = ["reqwest", "rustls"]` — bundles `rig-reqwest` with `rustls` so `GmiClient::from_env()` works out of the box.
- `reqwest` — enables `rig-reqwest` transport constructors (`GmiClient::new`, `GmiClient::from_env`, `GmiConfig::client`).
- `rustls` / `native-tls` — selects the TLS backend forwarded to `rig-reqwest` and `rig-core`.

## Environment Variables

`GmiConfig::from_env()` and `GmiClient::from_env()` resolve credentials in fallback order:

| Variable | Purpose |
| --- | --- |
| `GMI_API_KEY` | Canonical GMI Cloud API key (checked first) |
| `GMICLOUD_API_KEY` | Fallback API key name |
| `GMI_CLOUD_APIKEY` | Fallback API key name |
| `GMI_BASE_URL` | Optional override for `https://api.gmi-serving.com/v1` |
| `GMI_ROUTER_BASE_URL` | Optional override for `https://console.gmicloud.ai/api/v1/ie/recommendation` |
| `GMI_ORGANIZATION_ID` | Optional `X-Organization-ID` header value |

## Quickstart

### 1. GMI Cloud Chat Completions (Unary & Streaming)

```rust
use futures::StreamExt;
use rig_core::completion::CompletionRequest;
use rig_core::streaming::{Item, StreamEvent};
use rig_gmicloud::{
    ContextLengthExceededBehavior, GmiClient, GmiOptions, models,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gmi = GmiClient::from_env()?;
    let model = gmi.chat(models::DEEPSEEK_V4_FLASH);

    let reply = model
        .call(
            CompletionRequest::new("Explain Rust's Pin in two sentences.")
                .max_tokens(256)
                .provider_option(
                    GmiOptions::new()
                        .top_k(40)
                        .context_length_exceeded_behavior(ContextLengthExceededBehavior::Error),
                ),
        )
        .await?;
    println!("{}", reply.text());

    let mut stream = model.stream(CompletionRequest::new("List 3 Rust async crates."))?;
    while let Some(item) = stream.next().await {
        if let Item::Event(StreamEvent::Text { text, .. }) = item? {
            print!("{text}");
        }
    }
    let _final = stream.finish().await?;
    Ok(())
}
```

### 2. GMI Router (`/autoroute`) with Typed `RoutingMetadata`

```rust
use rig_core::completion::CompletionRequest;
use rig_gmicloud::{AutorouteRequest, GmiClient, GmiExt, RouterMode};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let gmi = GmiClient::from_env()?;

    // Use GMI Router directly as a Rig Model (unary or streaming)
    let routed = gmi.router(RouterMode::Balanced);
    let reply = routed
        .call(CompletionRequest::new("Summarize this contract in 3 bullets."))
        .await?;

    println!("Selected model: {:?}", reply.model());
    println!("X-Recommendation-ID: {:?}", reply.provider_request_id);
    if let Some(Ok(extras)) = reply.extras::<GmiExt>() {
        println!("Routing metadata: {:?}", extras.routing_metadata);
    }

    // Or call the standalone typed helper directly
    let direct = gmi
        .autoroute(AutorouteRequest::prompt("What is 6 * 7?").mode(RouterMode::Cost))
        .await?;
    println!("{} -> {}", direct.model, direct.content);
    Ok(())
}
```

### 3. Multi-Turn `rig-agent` with Tools

```rust
use rig_agent::AgentBuilder;
use rig_gmicloud::{GmiClient, models};

// Tool-calling agents use `gmi.chat(...)`.
// Prompt-only agents (without tools, temperature, max_tokens, or output_schema)
// work with both `gmi.chat(...)` and `gmi.router(RouterMode::Balanced)`.
let gmi = GmiClient::from_env()?;
let agent = AgentBuilder::new(gmi.chat(models::DEEPSEEK_V4_FLASH))
    .preamble("You are a concise Rust assistant.")
    .default_max_turns(4)
    .tool(MyTool)
    .build();
let answer = agent.prompt("Use MyTool to compute the result.").await?;
println!("{}", answer.output());
```

## Architecture

`rig-gmicloud` follows `rig-core 0.47`'s sans-IO `Wire` + `Decoder` + `Reassemble` architecture:

- `GmiConfig` (`src/config.rs`): validates URLs and `X-Organization-ID` at construction time, stores credentials in `rig_core::wire::Secret` (redacted in `Debug`, never serialized).
- `GmiChat` (`src/chat.rs`): implements `Wire<Op = Completion>` and `ReplayTarget`, delegating OpenAI Chat Completions framing/SSE/reasoning/tool replay to `rig_core::providers::openai::wire::Chat` with a GMI dialect (`reasoning_content`, `stream_options.include_usage`), injecting `X-Organization-ID`, and providing safe Serde round-tripping without relying on `rig-core`'s built-in dialect registry.
- `GmiRouter` (`src/router/`): implements a dedicated `Wire<Op = Completion>`, `RouterDecoder`, and `RouterDocument` reassembler for `/autoroute` so unary responses (`{ model, message, routing_metadata }`) and SSE streams (`choices[].delta` + `routing_metadata` + `[DONE]`) fold into the same JSON document shape for `response.extras::<GmiExt>()`. Unsupported generation options are surfaced via Rig's `OnUnsupported` policy rather than silently dropped.
- `GmiModels` & `GmiVerify` (`src/models.rs`): implement `Wire<Op = ModelListing>` and `Wire<Op = Verify>` against `GET /v1/models`, mapping HTTP `401`/`403` to `ProviderError::InvalidAuthentication`.

## Curated Model Constants

All model identifiers in `rig_gmicloud::models` are verified GMI Cloud catalog IDs, and any arbitrary `&str` / `String` model ID can also be passed to `client.chat(...)`:

- **Default**: `models::DEFAULT_MODEL` (`deepseek-ai/DeepSeek-V4-Flash`)
- **DeepSeek**: `DEEPSEEK_V4_1_FLASH`, `DEEPSEEK_V4_FLASH`, `DEEPSEEK_V4_PRO`, `DEEPSEEK_V3_2`, `DEEPSEEK_R1_0528`
- **Qwen**: `QWEN_4_MAX`, `QWEN_3_8_MAX`, `QWEN_3_8_FLASH`, `QWEN_3_7_MAX`, `QWEN_3_6_PLUS`
- **Z.ai GLM**: `GLM_5_4`, `GLM_5_3`, `GLM_5_3_FLASH`
- **Moonshot Kimi**: `KIMI_K3_1_PRO`, `KIMI_K3`
- **MiniMax**: `MINIMAX_M4`, `MINIMAX_M3_1_FLASH`, `MINIMAX_M3`
- **Google**: `GEMINI_4_NEON`, `GEMINI_3_5_FLASH`
- **OpenAI**: `GPT_6_3_ASTRA`, `GPT_5_6_SOL`
- **xAI**: `GROK_4_7`, `GROK_4_6`
- **Anthropic** *(verified GMI accounts only)*: `CLAUDE_SONNET_4_6`, `CLAUDE_OPUS_4_7`, `CLAUDE_HAIKU_4_5`

## Verification & Testing

### Automated Offline Tests

All automated offline unit, wire, `rig-agent`, and documentation tests pass deterministically without network access or API credentials using `rig-http`'s `RecordingHttpClient` and `SequencedHttpClient` doubles:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo clippy --all-targets --no-default-features -- -D warnings
cargo test --all-targets --all-features
cargo test --no-default-features
cargo test --doc --all-features
cargo test --doc --no-default-features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
```

### Live Verification (Gated, Spend-Capped)

Live network calls are disabled by default and strictly gated behind `GMI_LIVE_TESTS=1` and a GMI Cloud API key (`GMI_API_KEY`). Requests in the live smoke runner cap `max_tokens` to `64` on cost-efficient serverless models (`deepseek-ai/DeepSeek-V4-Flash`, `RouterMode::Cost` / `RouterMode::Balanced`).

Run the live smoke runner (6 checks: `verify`, `list_models`, unary chat, streaming chat, unary & streaming `/autoroute`, and multi-turn `rig-agent` tool calling):

```bash
GMI_LIVE_TESTS=1 GMI_API_KEY="your-gmi-api-key" cargo run --example live_smoke
```

Or run the gated live integration test:

```bash
GMI_LIVE_TESTS=1 GMI_API_KEY="your-gmi-api-key" cargo test --test live_verification -- --ignored --nocapture
```

## Releasing

Releases are automated via `.github/workflows/release.yml` using crates.io OIDC Trusted Publishing and GitHub Releases:

1. Bump `version` in `Cargo.toml` and move unreleased entries under the new version heading in `CHANGELOG.md`.
2. Merge the release preparation commit to `main` and wait for CI to pass.
3. Push a matching `vX.Y.Z` Git tag:
   ```bash
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   git push origin vX.Y.Z
   ```

To rehearse packaging and publishing without uploading, run the **Release** workflow manually (`workflow_dispatch`) with `dry_run: true`.

## License

Licensed under the [MIT License](LICENSE).
