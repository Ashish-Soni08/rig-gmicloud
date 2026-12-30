//! Multi-turn `rig-agent` tool calling on GMI Cloud.
//!
//! Run with:
//! ```bash
//! GMI_API_KEY="your-key" cargo run --example agent_tools
//! ```

use rig_agent::AgentBuilder;
use rig_agent::tool::{Tool, ToolContext};
use rig_gmicloud::{GmiClient, models};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, thiserror::Error)]
#[error("arithmetic error")]
struct MathError;

#[derive(Deserialize)]
struct MultiplyArgs {
    a: i64,
    b: i64,
}

#[derive(Serialize, Deserialize)]
struct MultiplyTool;

impl Tool for MultiplyTool {
    const NAME: &'static str = "multiply";
    type Error = MathError;
    type Args = MultiplyArgs;
    type Output = i64;

    fn description(&self) -> String {
        "Multiply two integers a and b".to_owned()
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "a": { "type": "integer", "description": "First integer" },
                "b": { "type": "integer", "description": "Second integer" }
            },
            "required": ["a", "b"]
        })
    }

    async fn call(
        &self,
        _ctx: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        Ok(args.a * args.b)
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let client = GmiClient::from_env()?;
    let agent = AgentBuilder::new(client.chat(models::DEEPSEEK_V4_FLASH))
        .preamble("You are a precise math assistant. Always use the multiply tool for products.")
        .default_max_turns(4)
        .tool(MultiplyTool)
        .build();

    let answer = agent.prompt("Compute 137 * 29.").await?;
    println!("Agent answer: {}", answer.output());
    Ok(())
}
