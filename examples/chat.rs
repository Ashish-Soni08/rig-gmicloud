//! Basic unary and streaming chat completions against GMI Cloud LLM Inference.
//!
//! Run with:
//! ```bash
//! GMI_API_KEY="your-key" cargo run --example chat
//! ```

use futures::StreamExt;
use rig_core::completion::CompletionRequest;
use rig_core::streaming::{Item, StreamEvent};
use rig_gmicloud::{GmiClient, GmiOptions, models};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let client = GmiClient::from_env()?;
    let model = client.chat(models::DEEPSEEK_V4_FLASH);

    // 1. Unary completion with GMI-specific options
    let reply = model
        .call(
            CompletionRequest::new("Explain Rust's Pin<P> in two concise sentences.")
                .max_tokens(128)
                .provider_option(GmiOptions::new().top_k(40)),
        )
        .await?;

    println!(
        "=== Unary Reply ({}) ===",
        reply.model().unwrap_or(models::DEEPSEEK_V4_FLASH)
    );
    println!("{}", reply.text());
    println!("Usage: {:?}\n", reply.usage);

    // 2. Streaming completion
    println!("=== Streaming Reply ===");
    let mut stream = model.stream(
        CompletionRequest::new("List three benefits of Rust's ownership model.").max_tokens(160),
    )?;
    while let Some(item) = stream.next().await {
        if let Item::Event(StreamEvent::Text { text, .. }) = item? {
            print!("{text}");
        }
    }
    let final_reply = stream.finish().await?;
    println!("\nFinal usage: {:?}", final_reply.usage);

    Ok(())
}
