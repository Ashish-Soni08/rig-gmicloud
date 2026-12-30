//! Gated, spend-capped live verification script for GMI Cloud Inference and GMI Router.
//!
//! Never runs unless BOTH `GMI_LIVE_TESTS=1` and a GMI API key (`GMI_API_KEY`,
//! `GMICLOUD_API_KEY`, or `GMI_CLOUD_APIKEY`) are set in the environment.
//!
//! Run with:
//! ```bash
//! GMI_LIVE_TESTS=1 GMI_API_KEY="your-key" cargo run --example live_smoke
//! ```

use std::env;

use futures::StreamExt;
use rig_agent::AgentBuilder;
use rig_agent::tool::{Tool, ToolContext};
use rig_core::completion::CompletionRequest;
use rig_core::streaming::{Item, StreamEvent};
use rig_gmicloud::{GmiClient, GmiExt, RouterMode, models};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const MAX_TOKENS_CAP: u64 = 64;
const AGENT_MAX_TOKENS_CAP: u64 = 128;

#[derive(Debug, thiserror::Error)]
#[error("add tool error")]
struct AddError;

#[derive(Deserialize)]
struct AddArgs {
    a: i64,
    b: i64,
}

#[derive(Serialize, Deserialize)]
struct AddTool;

impl Tool for AddTool {
    const NAME: &'static str = "add";
    type Error = AddError;
    type Args = AddArgs;
    type Output = i64;

    fn description(&self) -> String {
        "Add two integers a and b".to_owned()
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "a": { "type": "integer" },
                "b": { "type": "integer" }
            },
            "required": ["a", "b"]
        })
    }

    async fn call(
        &self,
        _ctx: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        Ok(args.a + args.b)
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    if env::var("GMI_LIVE_TESTS").as_deref() != Ok("1") {
        println!("Skipping live smoke verification: set GMI_LIVE_TESTS=1 and GMI_API_KEY to run.");
        return Ok(());
    }

    let client = GmiClient::from_env()?;
    println!("Running spend-capped GMI Cloud live smoke checks (max_tokens={MAX_TOKENS_CAP})...");

    // 1. Credential verification
    client.verify().await?;
    println!("[1/6] verify(): OK");

    // 2. Model listing
    let catalog = client.list_models().await?;
    anyhow::ensure!(!catalog.is_empty(), "expected non-empty live model catalog");
    let sample: Vec<&str> = catalog.iter().take(5).map(|m| m.id.as_str()).collect();
    println!(
        "[2/6] list_models(): {} models (sample: {sample:?})",
        catalog.len()
    );

    // 3. Unary chat completion
    let chat = client.chat(models::DEEPSEEK_V4_FLASH);
    let unary = chat
        .call(CompletionRequest::new("Reply with the single word: pong").max_tokens(MAX_TOKENS_CAP))
        .await?;
    println!(
        "[3/6] chat.call(): text={:?} usage={:?}",
        unary.text().trim(),
        unary.usage
    );

    // 4. Streaming chat completion
    let mut stream = chat.stream(
        CompletionRequest::new("Count from 1 to 3 separated by commas.").max_tokens(MAX_TOKENS_CAP),
    )?;
    let mut streamed_text = String::new();
    while let Some(item) = stream.next().await {
        if let Item::Event(StreamEvent::Text { text, .. }) = item? {
            streamed_text.push_str(&text);
        }
    }
    let folded = stream.finish().await?;
    println!(
        "[4/6] chat.stream(): deltas={:?} usage={:?}",
        streamed_text.trim(),
        folded.usage
    );

    // 5. GMI Router (/autoroute) unary + streaming
    let router_unary = client
        .router(RouterMode::Balanced)
        .call(CompletionRequest::new("Reply with one word: routed"))
        .await?;
    let router_unary_meta = router_unary.extras::<GmiExt>().transpose()?;
    println!(
        "[5a/6] router.call(): model={:?} req_id={:?} meta={:?} text={:?}",
        router_unary.model(),
        router_unary.provider_request_id,
        router_unary_meta.and_then(|e| e.routing_metadata),
        router_unary.text().trim()
    );

    let mut router_stream = client
        .router(RouterMode::Cost)
        .stream(CompletionRequest::new("Reply with one word: streamed"))?;
    while let Some(item) = router_stream.next().await {
        let _ = item?;
    }
    let router_folded = router_stream.finish().await?;
    let router_stream_meta = router_folded.extras::<GmiExt>().transpose()?;
    println!(
        "[5b/6] router.stream(): model={:?} req_id={:?} meta={:?} text={:?}",
        router_folded.model(),
        router_folded.provider_request_id,
        router_stream_meta.and_then(|e| e.routing_metadata),
        router_folded.text().trim()
    );

    // 6. Multi-turn rig-agent tool call
    let agent = AgentBuilder::new(client.chat(models::DEEPSEEK_V4_FLASH))
        .preamble("Use the `add` tool to sum numbers, then reply concisely with the result.")
        .default_max_turns(4)
        .max_tokens(AGENT_MAX_TOKENS_CAP)
        .tool(AddTool)
        .build();
    let agent_reply = agent.prompt("What is 14 + 28?").await?;
    println!(
        "[6/6] rig-agent tool call: {:?}",
        agent_reply.output().trim()
    );

    println!("All 6 live GMI Cloud smoke checks passed.");
    Ok(())
}
