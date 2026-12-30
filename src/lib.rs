#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(missing_docs)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
// Upstream `rig_core::error::{ProviderError, EncodeError}` exceed Clippy's default
// 128-byte threshold and are required unboxed by `rig_core::wire::{Wire, Decoder}`.
#![allow(clippy::result_large_err)]
//! GMI Cloud LLM Inference and GMI Router (`/autoroute`) provider for Rig (`rig-core`).
//!
//! `rig-gmicloud` implements Rig's sans-IO `Wire` + `Decoder` + `Reassemble` architecture
//! for both GMI Cloud inference surfaces:
//!
//! - **GMI Cloud LLM Inference API** (`https://api.gmi-serving.com/v1`) via [`GmiChat`],
//!   [`GmiModels`], and [`GmiVerify`].
//! - **GMI Router** (`https://console.gmicloud.ai/api/v1/ie/recommendation/autoroute`) via
//!   [`GmiRouter`] and [`GmiClient::autoroute`] / [`GmiClient::autoroute_stream`].
//!
//! # Quickstart
//!
//! ```no_run
//! # #[cfg(feature = "reqwest")]
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! use rig_core::completion::CompletionRequest;
//! use rig_gmicloud::{GmiClient, GmiExt, GmiOptions, RouterMode, models};
//!
//! let gmi = GmiClient::from_env()?;
//!
//! // 1. Direct GMI Cloud LLM Inference
//! let model = gmi.chat(models::DEEPSEEK_V4_FLASH);
//! let reply = model
//!     .call(
//!         CompletionRequest::new("Explain Rust's Pin in two sentences.")
//!             .top_p(0.9)
//!             .provider_option(GmiOptions::new().top_k(40)),
//!     )
//!     .await?;
//! println!("{}", reply.text());
//!
//! // 2. GMI Router (/autoroute) with typed RoutingMetadata
//! let routed = gmi.router(RouterMode::Balanced);
//! let routed_reply = routed
//!     .call(CompletionRequest::new("Summarize this architecture in 3 bullets."))
//!     .await?;
//! if let Some(Ok(extras)) = routed_reply.extras::<GmiExt>() {
//!     println!("Routed to: {:?}", extras.routing_metadata);
//! }
//! # Ok(())
//! # }
//! # fn main() {}
//! ```

/// Provider descriptor name used in Rig `Origin`, telemetry, and [`GmiExt`].
pub const PROVIDER_NAME: &str = "gmicloud";

pub mod chat;
pub mod client;
pub mod config;
pub mod extension;
pub mod models;
pub mod router;

pub use chat::GmiChat;
pub use client::GmiClient;
pub use config::{
    DEFAULT_BASE_URL, DEFAULT_ROUTER_BASE_URL, GmiConfig, GmiConfigBuilder, GmiConfigError,
    ORGANIZATION_ID_HEADER,
};
pub use extension::{
    ContextLengthExceededBehavior, GmiExt, GmiExtras, GmiOptions, GmiReasoning, ReasoningEffort,
    RouterMode, RoutingMetadata,
};
pub use models::{GmiModels, GmiModelsDecoder, GmiVerify};
pub use router::{
    AutorouteMessage, AutorouteRequest, AutorouteResponse, AutorouteRole, GmiRouter,
    RECOMMENDATION_ID_HEADER, ROUTER_API, RouterChunk, RouterDecoder, RouterDocument, RouterEvent,
    RouterUnary,
};

// Compile-time thread-safety contract matching `rig-core`.
#[cfg(not(target_family = "wasm"))]
const _: fn() = || {
    fn assert_send_sync_static<T: Send + Sync + 'static>() {}
    assert_send_sync_static::<GmiConfig>();
    assert_send_sync_static::<GmiClient>();
    assert_send_sync_static::<GmiChat>();
    assert_send_sync_static::<GmiRouter>();
    assert_send_sync_static::<GmiModels>();
    assert_send_sync_static::<GmiVerify>();
    assert_send_sync_static::<GmiOptions>();
    assert_send_sync_static::<GmiExtras>();
    assert_send_sync_static::<RoutingMetadata>();
    assert_send_sync_static::<AutorouteRole>();
    assert_send_sync_static::<AutorouteMessage>();
    assert_send_sync_static::<AutorouteRequest>();
    assert_send_sync_static::<AutorouteResponse>();
};
