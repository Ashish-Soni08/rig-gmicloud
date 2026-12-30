use futures::StreamExt;
use http::{HeaderMap, HeaderValue, StatusCode};
use rig_core::catalog::{Catalog, ModelFacts};
use rig_core::completion::{
    CacheRetention, CompletionRequest, Effort, FinishReason, GenerationOptions, Message,
    OnUnsupported, Reasoning, ServiceTier, ToolDefinition, Verbosity,
};
use rig_core::error::ProviderError;
use rig_core::message::{AssistantContent, CallId, ToolName};
use rig_core::streaming::{Item, StreamEvent};
use rig_core::wire::{Body, Mode, Wire};
use rig_gmicloud::{
    ContextLengthExceededBehavior, GmiChat, GmiConfig, GmiConfigError, GmiOptions, GmiReasoning,
    GmiRouter, ReasoningEffort, RouterMode, models,
};
use rig_http::test_utils::{MockHttpResponse, RecordingHttpClient, SequencedHttpClient};
use serde_json::{Value, json};

#[test]
fn config_validation_and_secret_redaction() {
    assert!(matches!(
        GmiConfig::new(""),
        Err(GmiConfigError::EmptyApiKey)
    ));
    assert!(matches!(
        GmiConfig::new("   "),
        Err(GmiConfigError::EmptyApiKey)
    ));

    let bad_url = GmiConfig::new("k-1")
        .unwrap()
        .with_base_url("ftp://example.com/v1");
    assert!(matches!(
        bad_url,
        Err(GmiConfigError::InvalidUrl {
            field: "base_url",
            ..
        })
    ));

    let bad_org = GmiConfig::new("k-1")
        .unwrap()
        .with_organization_id("org-1\r\nX-Injected: yes");
    assert!(matches!(
        bad_org,
        Err(GmiConfigError::InvalidOrganizationId(_))
    ));

    let sentinel = "gmi-secret-sentinel-12345";
    let config = GmiConfig::builder()
        .api_key(sentinel)
        .base_url("https://api.gmi-serving.com/v1/")
        .organization_id("org-42")
        .build()
        .unwrap();

    assert_eq!(config.base_url(), "https://api.gmi-serving.com/v1");
    assert_eq!(config.organization_id(), Some("org-42"));

    let debug_str = format!("{config:?}");
    let json_str = serde_json::to_string(&config).unwrap();
    assert!(!debug_str.contains(sentinel), "Debug leaked API key");
    assert!(!json_str.contains(sentinel), "Serialize leaked API key");
}

#[test]
fn chat_and_router_wires_round_trip_through_serde_and_require_rearming() {
    let sentinel = "gmi-secret-sentinel-roundtrip";
    let config = GmiConfig::new(sentinel)
        .unwrap()
        .with_organization_id("org-99")
        .unwrap();

    let chat = GmiChat::new(config.clone(), models::DEEPSEEK_V4_FLASH)
        .with_strict_tools()
        .with_tool_result_array_content();
    let chat_json = serde_json::to_string(&chat).unwrap();
    assert!(!chat_json.contains(sentinel));
    let chat_back: GmiChat = serde_json::from_str(&chat_json).unwrap();
    assert_eq!(chat_back.model_name(), models::DEEPSEEK_V4_FLASH);
    assert_eq!(chat_back.config().organization_id(), Some("org-99"));

    // Deserialized wire has an empty key and fails fast before hitting transport.
    let err = chat_back
        .encode(CompletionRequest::new("hi"), Mode::Unary)
        .unwrap_err();
    assert!(
        err.to_string().contains("with_api_key"),
        "expected re-arm guidance, got: {err}"
    );

    // Re-arming via with_api_key restores valid Bearer authentication.
    let rearmed_chat = chat_back.with_api_key("fresh-chat-key").unwrap();
    let encoded_chat = rearmed_chat
        .encode(CompletionRequest::new("hi"), Mode::Unary)
        .unwrap();
    assert_eq!(
        encoded_chat
            .request
            .headers()
            .get(http::header::AUTHORIZATION),
        Some(&HeaderValue::from_static("Bearer fresh-chat-key"))
    );

    let router = GmiRouter::new(config, RouterMode::Quality);
    let router_json = serde_json::to_string(&router).unwrap();
    assert!(!router_json.contains(sentinel));
    let router_back: GmiRouter = serde_json::from_str(&router_json).unwrap();
    assert_eq!(router_back.mode, RouterMode::Quality);
    assert_eq!(router_back.config().organization_id(), Some("org-99"));

    let err = router_back
        .encode(CompletionRequest::new("hi"), Mode::Unary)
        .unwrap_err();
    assert!(err.to_string().contains("with_api_key"));

    let rearmed_router = router_back.with_api_key("fresh-router-key").unwrap();
    let encoded_router = rearmed_router
        .encode(CompletionRequest::new("hi"), Mode::Unary)
        .unwrap();
    assert_eq!(
        encoded_router
            .request
            .headers()
            .get(http::header::AUTHORIZATION),
        Some(&HeaderValue::from_static("Bearer fresh-router-key"))
    );
}

#[tokio::test]
async fn unary_chat_sends_headers_gmi_options_and_decodes_reply() {
    let response_body = json!({
        "id": "chatcmpl-gmi-001",
        "object": "chat.completion",
        "created": 1_767_000_000u64,
        "model": "deepseek-ai/DeepSeek-V4-Flash",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Pin prevents a value from moving in memory."
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 18,
            "completion_tokens": 9,
            "total_tokens": 27
        }
    });

    let http = RecordingHttpClient::new(serde_json::to_vec(&response_body).unwrap());
    let config = GmiConfig::new("test-gmi-key")
        .unwrap()
        .with_organization_id("org-42")
        .unwrap();
    let client = config.connect(http.clone());

    let request = CompletionRequest::new("Explain Rust's Pin.")
        .max_tokens(2048)
        .provider_option(
            GmiOptions::new()
                .top_k(40)
                .ignore_eos(false)
                .context_length_exceeded_behavior(ContextLengthExceededBehavior::Error)
                .reasoning_effort(ReasoningEffort::Medium)
                .reasoning(GmiReasoning::enabled().with_effort(ReasoningEffort::High)),
        );

    let reply = client
        .chat(models::DEEPSEEK_V4_FLASH)
        .call(request)
        .await
        .unwrap();

    assert_eq!(reply.text(), "Pin prevents a value from moving in memory.");
    assert_eq!(reply.finish_reason(), Some(FinishReason::Stop));
    assert_eq!(reply.origin.provider, "gmicloud");
    assert_eq!(reply.model(), Some("deepseek-ai/DeepSeek-V4-Flash"));
    assert_eq!(reply.usage.input_tokens, Some(18));
    assert_eq!(reply.usage.output_tokens, Some(9));
    assert_eq!(reply.usage.total_tokens, Some(27));

    let captured = http.requests();
    assert_eq!(captured.len(), 1);
    assert_eq!(
        captured[0].uri,
        "https://api.gmi-serving.com/v1/chat/completions"
    );
    assert_eq!(
        captured[0].headers.get(http::header::AUTHORIZATION),
        Some(&HeaderValue::from_static("Bearer test-gmi-key"))
    );
    assert_eq!(
        captured[0].headers.get("x-organization-id"),
        Some(&HeaderValue::from_static("org-42"))
    );

    let body: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(body["model"], "deepseek-ai/DeepSeek-V4-Flash");
    // Ensure max_tokens is passed through faithfully (never clamped to doc typo 128).
    assert_eq!(body["max_tokens"], 2048);
    assert_eq!(body["top_k"], 40);
    assert_eq!(body["ignore_eos"], false);
    assert_eq!(body["context_length_exceeded_behavior"], "error");
    assert_eq!(body["reasoning_effort"], "medium");
    assert_eq!(body["reasoning"]["enabled"], true);
    assert_eq!(body["reasoning"]["effort"], "high");
}

#[tokio::test]
async fn chat_maps_portable_generation_options_and_enforces_precedence_and_policy() {
    let ok_reply = serde_json::to_vec(&json!({
        "id": "chatcmpl-opt",
        "object": "chat.completion",
        "model": "deepseek-ai/DeepSeek-V4-Flash",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "ok" },
            "finish_reason": "stop"
        }]
    }))
    .unwrap();

    let http = RecordingHttpClient::new(ok_reply);
    let client = GmiConfig::new("opt-key").unwrap().connect(http.clone());
    let model = client.chat(models::DEEPSEEK_V4_FLASH);

    // 1. All supported portable GenerationOptions serialize cleanly onto the wire.
    let req = CompletionRequest::new("hi").options(
        GenerationOptions::new()
            .top_p(0.9)
            .stop(["END", "STOP"])
            .seed(42)
            .parallel_tool_calls(true)
            .reasoning(Effort::High)
            .cache_key("conv-1"),
    );
    model.call(req).await.unwrap();

    let body: Value = serde_json::from_slice(&http.requests()[0].body).unwrap();
    assert_eq!(body["top_p"], 0.9);
    assert_eq!(body["stop"], json!(["END", "STOP"]));
    assert_eq!(body["seed"], 42);
    assert_eq!(body["parallel_tool_calls"], true);
    assert_eq!(body["reasoning_effort"], "high");
    assert!(
        body.get("cache_key").is_none(),
        "unrouted cache_key should be omitted"
    );

    // 2. Reasoning::Off maps to {"reasoning": {"enabled": false}}.
    model
        .call(CompletionRequest::new("hi").reasoning(Reasoning::Off))
        .await
        .unwrap();
    let body_off: Value = serde_json::from_slice(&http.requests()[1].body).unwrap();
    assert_eq!(body_off["reasoning"], json!({ "enabled": false }));

    // 3. Precedence: mapped GenerationOptions < provider_options < additional_params,
    // and additional_params.tools appends after request.tools.
    let tool_def = ToolDefinition::new(
        ToolName::new("ping").unwrap(),
        "Ping tool",
        json!({"type": "object", "properties": {}}),
    );
    let req_prec = CompletionRequest::new("hi")
        .tool(tool_def)
        .top_p(0.9)
        .reasoning(Effort::Low)
        .provider_option(GmiOptions::new().reasoning_effort(ReasoningEffort::XHigh))
        .additional_params(json!({
            "top_p": 0.5,
            "tools": [{ "type": "custom", "custom": { "name": "extra" } }]
        }));
    model.call(req_prec).await.unwrap();
    let body_prec: Value = serde_json::from_slice(&http.requests()[2].body).unwrap();
    assert_eq!(body_prec["top_p"], 0.5);
    assert_eq!(body_prec["reasoning_effort"], "xhigh");
    assert_eq!(body_prec["tools"].as_array().unwrap().len(), 2);

    // 4. Unsupported options (service_tier, cache, verbosity, Reasoning::Budget, >4 stops)
    // fail under OnUnsupported::Error without hitting transport.
    let count_before = http.requests().len();
    for bad_req in [
        CompletionRequest::new("hi").service_tier(ServiceTier::Priority),
        CompletionRequest::new("hi").cache(CacheRetention::Long),
        CompletionRequest::new("hi").verbosity(Verbosity::High),
        CompletionRequest::new("hi").reasoning(Reasoning::Budget { tokens: 1024 }),
        CompletionRequest::new("hi").stop(["1", "2", "3", "4", "5"]),
    ] {
        let err = model.call(bad_req).await.unwrap_err();
        assert!(
            matches!(err, ProviderError::UnsupportedOption(_)),
            "expected UnsupportedOption error, got: {err:?}"
        );
    }
    assert_eq!(http.requests().len(), count_before);

    // 5. Under OnUnsupported::Ignore, unsupported options are skipped while supported ones stay.
    model
        .call(
            CompletionRequest::new("hi")
                .top_p(0.85)
                .service_tier(ServiceTier::Flex)
                .on_unsupported(OnUnsupported::Ignore),
        )
        .await
        .unwrap();
    let body_ign: Value = serde_json::from_slice(&http.requests().last().unwrap().body).unwrap();
    assert_eq!(body_ign["top_p"], 0.85);
    assert!(body_ign.get("service_tier").is_none());
}

#[test]
fn chat_modifiers_facts_equality_and_empty_model_guard() {
    let config = GmiConfig::new("mod-key").unwrap();
    let base = GmiChat::new(config.clone(), models::DEEPSEEK_V4_FLASH);

    let spec = Catalog::builtin()
        .resolve("anthropic/claude-haiku-4-5")
        .unwrap()
        .spec;
    let custom_facts = ModelFacts::new(spec.clone());
    let with_facts = base.clone().with_facts(custom_facts);
    assert!(
        base.describe().facts.and_then(ModelFacts::spec).is_none(),
        "default GmiChat should not bind a custom ModelSpec"
    );
    assert_eq!(
        with_facts
            .describe()
            .facts
            .and_then(ModelFacts::spec)
            .map(|s| s.id.as_str()),
        Some(spec.id.as_str()),
        "with_facts must bind the custom ModelSpec on GmiChat::describe"
    );

    let strict = base
        .clone()
        .with_strict_tools()
        .with_tool_result_array_content();
    assert_ne!(base, strict);

    let tool_def = ToolDefinition::new(
        ToolName::new("calc").unwrap(),
        "Add numbers",
        json!({
            "type": "object",
            "properties": { "a": { "type": "integer" } }
        }),
    );
    let req = CompletionRequest::new(Message::tool_result(
        CallId::from_wire("call_1"),
        ToolName::new("calc").unwrap(),
        "42",
    ))
    .messages([Message::user("hi")])
    .tool(tool_def);
    let encoded = strict.encode(req, Mode::Unary).unwrap();
    let Body::Bytes(bytes) = encoded.request.body() else {
        panic!("expected Body::Bytes");
    };
    let body: Value = serde_json::from_slice(bytes).unwrap();
    assert_eq!(body["tools"][0]["function"]["strict"], true);
    assert_eq!(
        body["tools"][0]["function"]["parameters"]["additionalProperties"],
        false
    );
    let tool_msg = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "tool")
        .unwrap();
    assert!(
        tool_msg["content"].is_array(),
        "tool_result_array_content must serialize tool content as array"
    );

    let empty_model = GmiChat::new(config, "   ");
    let err = empty_model
        .encode(CompletionRequest::new("hi"), Mode::Unary)
        .unwrap_err();
    assert!(err.to_string().contains("non-empty model"));
}

#[tokio::test]
async fn streaming_chat_decodes_reasoning_text_and_usage() {
    let sse = concat!(
        "data: {\"id\":\"chatcmpl-s1\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"Let me think. \"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"chatcmpl-s1\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello \"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"chatcmpl-s1\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world!\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"id\":\"chatcmpl-s1\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":6,\"total_tokens\":16}}\n\n",
        "data: [DONE]\n\n"
    );

    let http = SequencedHttpClient::new([MockHttpResponse::success_typed(
        sse.as_bytes().to_vec(),
        "text/event-stream",
    )]);
    let client = GmiConfig::new("test-gmi-key")
        .unwrap()
        .connect(http.clone());

    let mut stream = client
        .chat(models::DEEPSEEK_V4_FLASH)
        .stream(CompletionRequest::new("Say hi"))
        .unwrap();

    let mut reasoning_deltas = String::new();
    let mut text_deltas = String::new();
    while let Some(item) = stream.next().await {
        match item.unwrap() {
            Item::Event(StreamEvent::Reasoning { text, .. }) => reasoning_deltas.push_str(&text),
            Item::Event(StreamEvent::Text { text, .. }) => text_deltas.push_str(&text),
            _ => {}
        }
    }

    let response = stream.finish().await.unwrap();
    assert_eq!(reasoning_deltas, "Let me think. ");
    assert_eq!(text_deltas, "Hello world!");
    assert_eq!(response.text(), "Hello world!");
    assert_eq!(response.finish_reason(), Some(FinishReason::Stop));
    assert_eq!(response.usage.input_tokens, Some(10));
    assert_eq!(response.usage.output_tokens, Some(6));
    assert_eq!(response.usage.total_tokens, Some(16));

    let has_reasoning = response
        .choice
        .iter()
        .any(|block| matches!(block, AssistantContent::Reasoning(r) if r.text == "Let me think. "));
    assert!(has_reasoning, "expected reasoning block in folded choice");

    let body: Value = serde_json::from_slice(&http.requests()[0].body).unwrap();
    assert_eq!(body["stream"], true);
    assert_eq!(body["stream_options"]["include_usage"], true);
}

#[tokio::test]
async fn chat_tool_calling_streamed_fragments_and_tool_result_second_turn() {
    let sse_turn1 = concat!(
        "data: {\"id\":\"chatcmpl-t1\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"tool_calls\":[{\"index\":0,\"id\":\"call_weather_1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\"}}]},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"chatcmpl-t1\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"Tokyo\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let unary_turn2 = json!({
        "id": "chatcmpl-t2",
        "object": "chat.completion",
        "model": "deepseek-ai/DeepSeek-V4-Flash",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Tokyo is 22C and sunny."
            },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 30, "completion_tokens": 8, "total_tokens": 38 }
    });

    let http = SequencedHttpClient::new([
        MockHttpResponse::success_typed(sse_turn1.as_bytes().to_vec(), "text/event-stream"),
        MockHttpResponse::success(serde_json::to_vec(&unary_turn2).unwrap()),
    ]);
    let client = GmiConfig::new("test-gmi-key")
        .unwrap()
        .connect(http.clone());
    let model = client.chat(models::DEEPSEEK_V4_FLASH);

    let tool_def = ToolDefinition::new(
        ToolName::new("get_weather").unwrap(),
        "Look up weather for a city",
        json!({
            "type": "object",
            "properties": { "city": { "type": "string" } },
            "required": ["city"]
        }),
    );

    let req1 = CompletionRequest::new("Weather in Tokyo?").tool(tool_def.clone());
    let turn1 = model.stream(req1).unwrap().finish().await.unwrap();
    assert_eq!(turn1.finish_reason(), Some(FinishReason::ToolCalls));

    let calls: Vec<_> = turn1
        .choice
        .iter()
        .filter_map(|c| match c {
            AssistantContent::ToolCall(tc) => Some(tc),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id.to_string(), "call_weather_1");
    assert_eq!(calls[0].function.name.as_str(), "get_weather");
    assert_eq!(
        Value::Object(calls[0].function.arguments.clone()),
        json!({ "city": "Tokyo" })
    );

    let tool_result_msg = Message::tool_result(
        calls[0].id.clone(),
        calls[0].function.name.clone(),
        "22C, sunny",
    );
    let req2 = CompletionRequest::new(tool_result_msg)
        .messages([Message::user("Weather in Tokyo?"), turn1.message().unwrap()])
        .tool(tool_def);
    let turn2 = model.call(req2).await.unwrap();
    assert_eq!(turn2.text(), "Tokyo is 22C and sunny.");

    let captured = http.requests();
    assert_eq!(captured.len(), 2);
    let second_body: Value = serde_json::from_slice(&captured[1].body).unwrap();
    let messages = second_body["messages"].as_array().unwrap();
    assert!(
        messages
            .iter()
            .any(|m| m["role"] == "tool" && m["tool_call_id"] == "call_weather_1"),
        "second turn must send role=tool with matching tool_call_id"
    );
}

#[tokio::test]
async fn chat_error_status_mapping_and_retryability() {
    for (status, expected_retryable) in [
        (StatusCode::UNAUTHORIZED, false),
        (StatusCode::TOO_MANY_REQUESTS, true),
        (StatusCode::INTERNAL_SERVER_ERROR, true),
    ] {
        let http = RecordingHttpClient::with_error_headers(
            status,
            r#"{"error":{"message":"boom"}}"#,
            HeaderMap::new(),
        );
        let client = GmiConfig::new("test-key").unwrap().connect(http);
        let err = client
            .chat(models::DEEPSEEK_V4_FLASH)
            .call(CompletionRequest::new("hi"))
            .await
            .unwrap_err();
        assert_eq!(
            err.is_retryable(),
            expected_retryable,
            "unexpected retryability for HTTP {status}: {err:?}"
        );
    }

    // Malformed JSON on HTTP 200 fails cleanly as ProviderError.
    let http = RecordingHttpClient::new(b"not-valid-json".to_vec());
    let client = GmiConfig::new("test-key").unwrap().connect(http);
    let err = client
        .chat(models::DEEPSEEK_V4_FLASH)
        .call(CompletionRequest::new("hi"))
        .await
        .unwrap_err();
    assert!(
        matches!(err, ProviderError::Json(_) | ProviderError::Response(_)),
        "expected decode error, got {err:?}"
    );
}

#[tokio::test]
async fn gmi_options_uses_route_scoped_sections_and_survives_request_serde_round_trip() {
    let opts = GmiOptions::new()
        .top_k(32)
        .reasoning_effort(ReasoningEffort::XHigh)
        .router_mode(RouterMode::Cost);

    let serialized = serde_json::to_value(&opts).unwrap();
    assert_eq!(serialized["openai.chat"]["top_k"], 32);
    assert_eq!(serialized["openai.chat"]["reasoning_effort"], "xhigh");
    assert_eq!(serialized["gmicloud.router"]["mode"], "cost");
    assert!(serialized.get("*").is_none());

    let deserialized: GmiOptions = serde_json::from_value(serialized).unwrap();
    assert_eq!(deserialized, opts);

    // All GMI-documented reasoning effort tiers serialize cleanly.
    for (tier, wire_str) in [
        (ReasoningEffort::None, "none"),
        (ReasoningEffort::Minimal, "minimal"),
        (ReasoningEffort::Low, "low"),
        (ReasoningEffort::Medium, "medium"),
        (ReasoningEffort::High, "high"),
        (ReasoningEffort::XHigh, "xhigh"),
        (ReasoningEffort::Max, "max"),
    ] {
        assert_eq!(serde_json::to_value(tier).unwrap(), json!(wire_str));
    }

    // Even after deserializing a CompletionRequest (which drops ExtensionOptions hooks),
    // route-scoped sections never leak across GmiChat and GmiRouter.
    let req = CompletionRequest::new("hi").provider_option(opts);
    let req_json = serde_json::to_string(&req).unwrap();
    let req_for_chat: CompletionRequest = serde_json::from_str(&req_json).unwrap();
    let req_for_router: CompletionRequest = serde_json::from_str(&req_json).unwrap();

    let chat_http = RecordingHttpClient::new(
        serde_json::to_vec(&json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": "deepseek-ai/DeepSeek-V4-Flash",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "ok" },
                "finish_reason": "stop"
            }]
        }))
        .unwrap(),
    );
    let chat_client = GmiConfig::new("test-key")
        .unwrap()
        .connect(chat_http.clone());
    chat_client
        .chat(models::DEEPSEEK_V4_FLASH)
        .call(req_for_chat)
        .await
        .unwrap();
    let chat_body: Value = serde_json::from_slice(&chat_http.requests()[0].body).unwrap();
    assert_eq!(chat_body["top_k"], 32);
    assert!(
        chat_body.get("mode").is_none(),
        "router section must not leak onto GmiChat after serde round-trip"
    );

    let router_http = RecordingHttpClient::new(
        serde_json::to_vec(&json!({
            "model": "deepseek-ai/DeepSeek-V4-Flash",
            "message": { "role": "assistant", "content": "ok" }
        }))
        .unwrap(),
    );
    let router_client = GmiConfig::new("test-key")
        .unwrap()
        .connect(router_http.clone());
    router_client
        .router(RouterMode::Balanced)
        .call(req_for_router)
        .await
        .unwrap();
    let router_body: Value = serde_json::from_slice(&router_http.requests()[0].body).unwrap();
    assert_eq!(router_body["mode"], "cost");
    assert!(
        router_body.get("top_k").is_none(),
        "chat section must not leak onto GmiRouter after serde round-trip"
    );
}
