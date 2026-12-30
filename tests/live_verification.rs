//! Gated live integration test suite.
//!
//! Strictly ignored by default and additionally gated behind `GMI_LIVE_TESTS=1`
//! so offline `cargo test` runs never touch the network or spend credits.
//!
//! Run explicitly with:
//! ```bash
//! GMI_LIVE_TESTS=1 GMI_API_KEY="your-key" cargo test --test live_verification -- --ignored --nocapture
//! ```

use std::env;

use rig_core::completion::CompletionRequest;
use rig_gmicloud::{GmiClient, GmiExt, RouterMode, models};

#[tokio::test]
#[ignore = "requires GMI_LIVE_TESTS=1 and GMI_API_KEY"]
async fn live_gmi_inference_and_router_smoke() {
    if env::var("GMI_LIVE_TESTS").as_deref() != Ok("1") {
        return;
    }

    let client = GmiClient::from_env().expect("GMI_API_KEY must be set for live verification");

    client.verify().await.expect("live verify() failed");

    let list = client
        .list_models()
        .await
        .expect("live list_models() failed");
    assert!(!list.is_empty(), "live model list was empty");

    let reply = client
        .chat(models::DEEPSEEK_V4_FLASH)
        .call(CompletionRequest::new("Reply with: ok").max_tokens(32))
        .await
        .expect("live chat call failed");
    assert!(!reply.text().trim().is_empty());

    let routed = client
        .router(RouterMode::Cost)
        .call(CompletionRequest::new("Reply with: ok"))
        .await
        .expect("live router call failed");
    assert!(!routed.text().trim().is_empty());
    let _extras = routed.extras::<GmiExt>().transpose().expect("valid extras");
}
