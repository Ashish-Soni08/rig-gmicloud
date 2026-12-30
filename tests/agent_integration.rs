use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use rig_agent::AgentBuilder;
use rig_agent::tool::{Tool, ToolContext};
use rig_gmicloud::{GmiConfig, RouterMode, models};
use rig_http::test_utils::{MockHttpResponse, SequencedHttpClient};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, thiserror::Error)]
#[error("calculator error")]
struct CalcError;

#[derive(Deserialize)]
struct AddArgs {
    a: i64,
    b: i64,
}

#[derive(Clone, Serialize, Deserialize)]
struct AddTool {
    #[serde(skip)]
    invocations: Arc<AtomicUsize>,
}

impl Tool for AddTool {
    const NAME: &'static str = "add";
    type Error = CalcError;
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
        self.invocations.fetch_add(1, Ordering::SeqCst);
        Ok(args.a + args.b)
    }
}

#[tokio::test]
async fn rig_agent_executes_multi_turn_tool_calling_on_gmi_chat() {
    let turn1_tool_call = json!({
        "id": "chatcmpl-agent-1",
        "object": "chat.completion",
        "model": "deepseek-ai/DeepSeek-V4-Flash",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_add_42",
                    "type": "function",
                    "function": {
                        "name": "add",
                        "arguments": "{\"a\":19,\"b\":23}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": { "prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32 }
    });

    let turn2_final = json!({
        "id": "chatcmpl-agent-2",
        "object": "chat.completion",
        "model": "deepseek-ai/DeepSeek-V4-Flash",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "19 + 23 equals 42."
            },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 35, "completion_tokens": 7, "total_tokens": 42 }
    });

    let http = SequencedHttpClient::new([
        MockHttpResponse::success(serde_json::to_vec(&turn1_tool_call).unwrap()),
        MockHttpResponse::success(serde_json::to_vec(&turn2_final).unwrap()),
    ]);
    let client = GmiConfig::new("agent-key").unwrap().connect(http.clone());

    let invocations = Arc::new(AtomicUsize::new(0));
    let tool = AddTool {
        invocations: Arc::clone(&invocations),
    };

    let agent = AgentBuilder::new(client.chat(models::DEEPSEEK_V4_FLASH))
        .preamble("You are a helpful calculator assistant.")
        .default_max_turns(4)
        .tool(tool)
        .build();

    let answer = agent.prompt("What is 19 + 23?").await.unwrap();
    assert_eq!(answer.output(), "19 + 23 equals 42.");
    assert_eq!(invocations.load(Ordering::SeqCst), 1);

    let captured = http.requests();
    assert_eq!(captured.len(), 2);
    let second_body: Value = serde_json::from_slice(&captured[1].body).unwrap();
    let messages = second_body["messages"].as_array().unwrap();
    assert!(
        messages
            .iter()
            .any(|m| m["role"] == "tool" && m["content"] == "42"),
        "expected tool output 42 in second turn messages: {messages:?}"
    );
}

#[tokio::test]
async fn rig_agent_runs_prompt_only_on_gmi_router_and_rejects_tools() {
    let router_reply = json!({
        "model": "Qwen/Qwen3.8-Flash",
        "message": {
            "role": "assistant",
            "content": "Routed agent answer."
        },
        "routing_metadata": {
            "selected_model": "Qwen/Qwen3.8-Flash",
            "task_type": "general",
            "selected_mode": "balanced",
            "fallback_models": ["deepseek-ai/DeepSeek-V4-Flash"],
            "recommendation_id": "rec_agent_1"
        }
    });

    let http = SequencedHttpClient::new([MockHttpResponse::success(
        serde_json::to_vec(&router_reply).unwrap(),
    )]);
    let client = GmiConfig::new("agent-router-key")
        .unwrap()
        .connect(http.clone());

    let agent = AgentBuilder::new(client.router(RouterMode::Balanced))
        .preamble("Respond concisely.")
        .build();

    let answer = agent.prompt("Hello router").await.unwrap();
    assert_eq!(answer.output(), "Routed agent answer.");
    assert_eq!(http.requests().len(), 1);
    assert_eq!(
        http.requests()[0].uri,
        "https://console.gmicloud.ai/api/v1/ie/recommendation/autoroute"
    );

    // Adding a tool to a GmiRouter agent fails fast instead of silently dropping tool definitions.
    let tool = AddTool {
        invocations: Arc::new(AtomicUsize::new(0)),
    };
    let tool_agent = AgentBuilder::new(client.router(RouterMode::Balanced))
        .tool(tool)
        .build();
    let err = tool_agent.prompt("Add 1 and 2").await.unwrap_err();
    assert!(
        err.to_string().contains("tools"),
        "expected unsupported tools error on GmiRouter agent, got: {err}"
    );
    assert_eq!(
        http.requests().len(),
        1,
        "rejected tool-calling router agent must not hit transport"
    );
}
