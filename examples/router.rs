//! Using GMI Router (`/autoroute`) through Rig and inspecting typed `RoutingMetadata`.
//!
//! Run with:
//! ```bash
//! GMI_API_KEY="your-key" cargo run --example router
//! ```

use futures::StreamExt;
use rig_core::completion::CompletionRequest;
use rig_core::streaming::{Item, StreamEvent};
use rig_gmicloud::{AutorouteRequest, GmiClient, GmiExt, RouterMode};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let client = GmiClient::from_env()?;

    // 1. Via Rig's Model<GmiRouter> (unary)
    let router = client.router(RouterMode::Balanced);
    let reply = router
        .call(CompletionRequest::new(
            "Summarize why sans-IO HTTP clients are easy to test in 2 bullets.",
        ))
        .await?;

    println!("=== Unary GMI Router Reply ===");
    println!("{}", reply.text());
    println!("Selected model: {:?}", reply.model());
    println!("X-Recommendation-ID: {:?}", reply.provider_request_id);
    if let Some(Ok(extras)) = reply.extras::<GmiExt>() {
        println!("Routing metadata: {:#?}\n", extras.routing_metadata);
    }

    // 2. Via Rig's Model<GmiRouter> (streaming)
    println!("=== Streaming GMI Router Reply ===");
    let mut stream = client
        .router(RouterMode::Cost)
        .stream(CompletionRequest::new(
            "Name 3 crates in the Rust async ecosystem.",
        ))?;
    while let Some(item) = stream.next().await {
        if let Item::Event(StreamEvent::Text { text, .. }) = item? {
            print!("{text}");
        }
    }
    let streamed_reply = stream.finish().await?;
    println!(
        "\nStreamed routing metadata: {:?}",
        streamed_reply.extras::<GmiExt>()
    );

    // 3. Direct standalone typed client helper
    let direct = client
        .autoroute(AutorouteRequest::prompt("What is 6 * 7?").mode(RouterMode::Cost))
        .await?;
    println!(
        "\nDirect autoroute -> model={}, content={}",
        direct.model, direct.content
    );

    Ok(())
}
