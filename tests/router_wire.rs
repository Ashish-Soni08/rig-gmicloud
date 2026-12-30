use futures::StreamExt;
use http::{HeaderMap, HeaderValue, StatusCode};
use rig_core::completion::{
    CompletionRequest, FinishReason, Message, OnUnsupported, ToolDefinition,
};
use rig_core::error::ProviderError;
use rig_core::message::{
    AssistantContent, Audio, DocumentContent, DocumentData, DocumentSourceKind, Image, ToolChoice,
    ToolName, UserContent,
};
use rig_core::streaming::{Item, StreamEvent};
use rig_core::wire::{Mode, Wire};
use rig_gmicloud::{
    AutorouteMessage, AutorouteRequest, AutorouteResponse, AutorouteRole, GmiConfig, GmiExt,
    GmiOptions, GmiRouter, RouterMode, RoutingMetadata,
};
use rig_http::test_utils::{MockHttpResponse, RecordingHttpClient, SequencedHttpClient};
use serde_json::{Value, json};

#[tokio::test]
async fn unary_autoroute_captures_header_model_and_routing_metadata() {
    let body = json!({
        "model": "deepseek-ai/DeepSeek-V4-Flash",
        "message": {
            "role": "assistant",
            "content": "Three concise bullets about the contract."
        },
        "routing_metadata": {
            "selected_model": "deepseek-ai/DeepSeek-V4-Flash",
            "task_type": "summarization",
            "selected_mode": "balanced",
            "fallback_models": ["Qwen/Qwen3.8-Flash", "zai-org/GLM-5.3-Flash"],
            "recommendation_id": "rec_meta_001"
        }
    });

    let mut headers = HeaderMap::new();
    headers.insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    headers.insert(
        "x-recommendation-id",
        HeaderValue::from_static("rec_hdr_001"),
    );

    let http = SequencedHttpClient::new([MockHttpResponse::SuccessWithHeaders(
        serde_json::to_vec(&body).unwrap().into(),
        headers,
    )]);
    let config = GmiConfig::new("router-key")
        .unwrap()
        .with_organization_id("org-router")
        .unwrap();
    let client = config.connect(http.clone());

    let reply = client
        .router(RouterMode::Balanced)
        .call(CompletionRequest::new("Summarize this contract in 3 bullets.").preamble("Be brief."))
        .await
        .unwrap();

    assert_eq!(reply.text(), "Three concise bullets about the contract.");
    assert_eq!(reply.finish_reason(), Some(FinishReason::Stop));
    assert_eq!(reply.model(), Some("deepseek-ai/DeepSeek-V4-Flash"));
    assert_eq!(reply.origin.provider, "gmicloud");
    assert_eq!(reply.provider_request_id.as_deref(), Some("rec_hdr_001"));

    let extras = reply.extras::<GmiExt>().unwrap().unwrap();
    assert_eq!(
        extras.routing_metadata,
        Some(RoutingMetadata {
            selected_model: "deepseek-ai/DeepSeek-V4-Flash".to_owned(),
            task_type: Some("summarization".to_owned()),
            selected_mode: Some(RouterMode::Balanced),
            fallback_models: vec![
                "Qwen/Qwen3.8-Flash".to_owned(),
                "zai-org/GLM-5.3-Flash".to_owned(),
            ],
            recommendation_id: Some("rec_meta_001".to_owned()),
        })
    );

    let captured = http.requests();
    assert_eq!(captured.len(), 1);
    assert_eq!(
        captured[0].uri,
        "https://console.gmicloud.ai/api/v1/ie/recommendation/autoroute"
    );
    assert_eq!(
        captured[0].headers.get(http::header::AUTHORIZATION),
        Some(&HeaderValue::from_static("Bearer router-key"))
    );
    assert_eq!(
        captured[0].headers.get("x-organization-id"),
        Some(&HeaderValue::from_static("org-router"))
    );

    let req_body: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert!(
        req_body.get("model").is_none(),
        "/autoroute must not emit a spurious model key"
    );
    assert_eq!(req_body["mode"], "balanced");
    assert_eq!(req_body["stream"], false);
    assert_eq!(req_body["messages"][0]["role"], "system");
    assert_eq!(req_body["messages"][0]["content"], "Be brief.");
    assert_eq!(req_body["messages"][1]["role"], "user");
    assert_eq!(
        req_body["messages"][1]["content"],
        "Summarize this contract in 3 bullets."
    );
}

#[tokio::test]
async fn streaming_autoroute_reconstructs_wrapped_bare_and_cooccurring_routing_metadata() {
    let wrapped_sse = concat!(
        "data: {\"id\":\"cmpl-r1\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Fast \"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"cmpl-r1\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"answer.\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"routing_metadata\":{\"selected_model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"task_type\":\"qa\",\"selected_mode\":\"cost\",\"fallback_models\":[\"Qwen/Qwen3.8-Flash\"],\"recommendation_id\":\"rec_stream_wrapped\"}}\n\n",
        "data: [DONE]\n\n"
    );

    let bare_sse = concat!(
        "data: {\"id\":\"cmpl-r2\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen/Qwen3.8-Max\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Quality \"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"cmpl-r2\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen/Qwen3.8-Max\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"answer.\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"selected_model\":\"Qwen/Qwen3.8-Max\",\"task_type\":\"coding\",\"selected_mode\":\"quality\",\"fallback_models\":null,\"recommendation_id\":\"rec_stream_bare\"}\n\n",
        "data: [DONE]\n\n"
    );

    // Combined chunk: carries BOTH choices + usage (with details) AND routing_metadata
    // with `"fallback_models": null`, followed by an empty `"usage": {}` and different chunk model.
    let combined_sse = concat!(
        "data: {\"id\":\"cmpl-r3\",\"object\":\"chat.completion.chunk\",\"model\":\"upstream/alias\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Combined \"},\"finish_reason\":null}],\"routing_metadata\":{\"selected_model\":\"Qwen/Qwen4-Max\",\"selected_mode\":\"quality\",\"fallback_models\":null,\"recommendation_id\":\"rec_combined\"},\"usage\":{\"prompt_tokens\":14,\"completion_tokens\":6,\"total_tokens\":20,\"prompt_tokens_details\":{\"cached_tokens\":4},\"completion_tokens_details\":{\"reasoning_tokens\":2}}}\n\n",
        "data: {\"id\":\"cmpl-r3\",\"object\":\"chat.completion.chunk\",\"model\":\"upstream/alias\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"frame!\"},\"finish_reason\":\"stop\"}],\"usage\":{}}\n\n",
        "data: [DONE]\n\n"
    );

    let mut hdrs1 = HeaderMap::new();
    hdrs1.insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    hdrs1.insert(
        "x-recommendation-id",
        HeaderValue::from_static("rec_stream_wrapped"),
    );

    let http = SequencedHttpClient::new([
        MockHttpResponse::SuccessWithHeaders(wrapped_sse.as_bytes().to_vec().into(), hdrs1),
        MockHttpResponse::success_typed(bare_sse.as_bytes().to_vec(), "text/event-stream"),
        MockHttpResponse::success_typed(combined_sse.as_bytes().to_vec(), "text/event-stream"),
    ]);
    let client = GmiConfig::new("router-key").unwrap().connect(http.clone());

    // 1. Wrapped routing_metadata SSE event
    let mut s1 = client
        .router(RouterMode::Cost)
        .stream(CompletionRequest::new("Quick answer"))
        .unwrap();
    let mut streamed1 = String::new();
    while let Some(item) = s1.next().await {
        if let Item::Event(StreamEvent::Text { text, .. }) = item.unwrap() {
            streamed1.push_str(&text);
        }
    }
    let reply1 = s1.finish().await.unwrap();
    assert_eq!(streamed1, "Fast answer.");
    assert_eq!(reply1.text(), "Fast answer.");
    assert_eq!(
        reply1.provider_request_id.as_deref(),
        Some("rec_stream_wrapped")
    );
    let extras1 = reply1.extras::<GmiExt>().unwrap().unwrap();
    assert_eq!(
        extras1.routing_metadata.unwrap().selected_model,
        "deepseek-ai/DeepSeek-V4-Flash"
    );

    // 2. Bare routing_metadata with `"fallback_models": null`
    let reply2 = client
        .router(RouterMode::Quality)
        .stream(CompletionRequest::new("Write Rust"))
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(reply2.text(), "Quality answer.");
    assert_eq!(reply2.model(), Some("Qwen/Qwen3.8-Max"));
    let meta2 = reply2
        .extras::<GmiExt>()
        .unwrap()
        .unwrap()
        .routing_metadata
        .unwrap();
    assert!(meta2.fallback_models.is_empty());

    // 3. Co-occurring choices + routing_metadata + usage details + authoritative selected_model
    let reply3 = client
        .router(RouterMode::Quality)
        .stream(CompletionRequest::new("Combined"))
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(reply3.text(), "Combined frame!");
    assert_eq!(reply3.model(), Some("Qwen/Qwen4-Max"));
    assert_eq!(reply3.raw["model"], "Qwen/Qwen4-Max");
    assert_eq!(reply3.usage.input_tokens, Some(14));
    assert_eq!(reply3.usage.output_tokens, Some(6));
    assert_eq!(reply3.usage.total_tokens, Some(20));
    assert_eq!(reply3.usage.cached_input_tokens, Some(4));
    assert_eq!(reply3.usage.reasoning_tokens, Some(2));
    assert_eq!(reply3.raw["usage"]["prompt_tokens"], 14);
    let meta3 = reply3
        .extras::<GmiExt>()
        .unwrap()
        .unwrap()
        .routing_metadata
        .unwrap();
    assert_eq!(meta3.selected_model, "Qwen/Qwen4-Max");
    assert!(meta3.fallback_models.is_empty());

    let req1_body: Value = serde_json::from_slice(&http.requests()[0].body).unwrap();
    assert_eq!(req1_body["stream"], true);
    assert_eq!(req1_body["mode"], "cost");
}

#[tokio::test]
async fn router_unary_and_streaming_tool_calls_and_reasoning_variants() {
    // 1. Unary reply with `reasoning_text` and JSON object `function.arguments`
    let unary_obj_args = json!({
        "model": "Qwen/Qwen4-Max",
        "message": {
            "role": "assistant",
            "reasoning_text": "Thinking about weather.",
            "tool_calls": [{
                "id": "call_u1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": { "city": "Paris" }
                }
            }]
        }
    });

    // 2. Unary reply with an empty tool name -> must error instead of silently skipping
    let unary_bad_tool = json!({
        "model": "Qwen/Qwen4-Max",
        "message": {
            "role": "assistant",
            "tool_calls": [{
                "id": "call_bad",
                "type": "function",
                "function": { "name": "", "arguments": "{}" }
            }]
        }
    });

    // 3. Streaming reply with empty `reasoning_content: ""` falling back to `reasoning_text`,
    // plus split tool call `name` (`"get_"` + `"weather"`) and late-arriving `id`.
    let split_tool_sse = concat!(
        "data: {\"id\":\"cmpl-st1\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen/Qwen4-Max\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"\",\"reasoning_text\":\"Step 1. \"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"cmpl-st1\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen/Qwen4-Max\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Calling tool.\"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"cmpl-st1\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen/Qwen4-Max\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"get_\"}}]},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"cmpl-st1\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen/Qwen4-Max\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_split_1\",\"function\":{\"name\":\"weather\"}}]},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"cmpl-st1\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen/Qwen4-Max\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"city\\\":\\\"Berlin\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );

    // 4. Streaming reply with an empty tool name -> must error (never a bogus
    //    FinishReason::ToolCalls with zero decoded calls)
    let bad_tool_sse = concat!(
        "data: {\"id\":\"cmpl-bad\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen/Qwen4-Max\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"\",\"arguments\":\"{}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: [DONE]\n\n"
    );

    let http = SequencedHttpClient::new([
        MockHttpResponse::success(serde_json::to_vec(&unary_obj_args).unwrap()),
        MockHttpResponse::success(serde_json::to_vec(&unary_bad_tool).unwrap()),
        MockHttpResponse::success_typed(split_tool_sse.as_bytes().to_vec(), "text/event-stream"),
        MockHttpResponse::success_typed(bad_tool_sse.as_bytes().to_vec(), "text/event-stream"),
    ]);
    let client = GmiConfig::new("router-key").unwrap().connect(http);
    let router = client.router(RouterMode::Quality);

    // Check 1: Unary object args + reasoning_text
    let r1 = router
        .call(CompletionRequest::new("weather"))
        .await
        .unwrap();
    assert_eq!(r1.finish_reason(), Some(FinishReason::ToolCalls));
    assert!(r1.choice.iter().any(
        |b| matches!(b, AssistantContent::Reasoning(r) if r.text == "Thinking about weather.")
    ));
    let c1 = r1
        .choice
        .iter()
        .find_map(|b| match b {
            AssistantContent::ToolCall(tc) => Some(tc),
            _ => None,
        })
        .unwrap();
    assert_eq!(c1.function.name.as_str(), "get_weather");
    assert_eq!(
        Value::Object(c1.function.arguments.clone()),
        json!({ "city": "Paris" })
    );

    // Check 2: Unary invalid tool name fails cleanly
    let err2 = router
        .call(CompletionRequest::new("bad"))
        .await
        .unwrap_err();
    assert!(matches!(err2, ProviderError::Response(_)));

    // Check 3: Streamed split tool name + late id + reasoning_text fallback
    let r3 = router
        .stream(CompletionRequest::new("split"))
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(r3.finish_reason(), Some(FinishReason::ToolCalls));
    assert_eq!(r3.text(), "Calling tool.");
    assert!(
        r3.choice
            .iter()
            .any(|b| matches!(b, AssistantContent::Reasoning(r) if r.text == "Step 1. "))
    );
    let c3 = r3
        .choice
        .iter()
        .find_map(|b| match b {
            AssistantContent::ToolCall(tc) => Some(tc),
            _ => None,
        })
        .unwrap();
    assert_eq!(c3.id.to_string(), "call_split_1");
    assert_eq!(c3.function.name.as_str(), "get_weather");
    assert_eq!(
        Value::Object(c3.function.arguments.clone()),
        json!({ "city": "Berlin" })
    );
    assert_eq!(r3.raw["message"]["reasoning_content"], "Step 1. ");
    assert_eq!(
        r3.raw["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );

    // Check 4: Streamed empty tool name fails cleanly
    let err4 = router
        .stream(CompletionRequest::new("bad stream"))
        .unwrap()
        .finish()
        .await
        .unwrap_err();
    assert!(matches!(err4, ProviderError::Response(_)));
}

#[tokio::test]
async fn router_error_envelopes_eof_truncation_and_http_statuses() {
    let error_obj_sse = concat!(
        "data: {\"id\":\"cmpl-err\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Partial \"},\"finish_reason\":null}]}\n\n",
        "data: {\"error\":{\"message\":\"upstream reset\"}}\n\n"
    );
    let type_error_sse = "data: {\"type\":\"error\",\"message\":\"router overloaded\"}\n\n";
    let truncated_sse = "data: {\"id\":\"cmpl-trunc\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Cut off\"},\"finish_reason\":null}]}\n\n";
    let eof_after_stop_sse = "data: {\"id\":\"cmpl-eof\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Done\"},\"finish_reason\":\"stop\"}]}\n\n";

    let http = SequencedHttpClient::new([
        MockHttpResponse::success_typed(error_obj_sse.as_bytes().to_vec(), "text/event-stream"),
        MockHttpResponse::success_typed(type_error_sse.as_bytes().to_vec(), "text/event-stream"),
        MockHttpResponse::success_typed(truncated_sse.as_bytes().to_vec(), "text/event-stream"),
        MockHttpResponse::success_typed(
            eof_after_stop_sse.as_bytes().to_vec(),
            "text/event-stream",
        ),
    ]);
    let client = GmiConfig::new("router-key").unwrap().connect(http);
    let router = client.router(RouterMode::Balanced);

    let err1 = router
        .stream(CompletionRequest::new("hello"))
        .unwrap()
        .finish()
        .await
        .unwrap_err();
    assert!(err1.to_string().contains("upstream reset"));

    let err2 = router
        .stream(CompletionRequest::new("hello"))
        .unwrap()
        .finish()
        .await
        .unwrap_err();
    assert!(err2.to_string().contains("router overloaded"));

    let err3 = router
        .stream(CompletionRequest::new("hello"))
        .unwrap()
        .finish()
        .await
        .unwrap_err();
    assert!(
        matches!(err3, ProviderError::Truncated),
        "expected Truncated on EOF without finish_reason, got: {err3:?}"
    );

    let ok4 = router
        .stream(CompletionRequest::new("hello"))
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(ok4.text(), "Done");
    assert_eq!(ok4.finish_reason(), Some(FinishReason::Stop));

    // HTTP error status retryability
    for (status, expected_retryable) in [
        (StatusCode::UNAUTHORIZED, false),
        (StatusCode::TOO_MANY_REQUESTS, true),
        (StatusCode::INTERNAL_SERVER_ERROR, true),
    ] {
        let err_http = RecordingHttpClient::with_error_headers(
            status,
            r#"{"error":{"message":"boom"}}"#,
            HeaderMap::new(),
        );
        let err_client = GmiConfig::new("router-key").unwrap().connect(err_http);
        let err = err_client
            .router(RouterMode::Balanced)
            .call(CompletionRequest::new("hi"))
            .await
            .unwrap_err();
        assert_eq!(err.is_retryable(), expected_retryable);
    }
}

#[tokio::test]
async fn router_rejects_unsupported_top_level_fields_options_and_adapts_media() {
    let unary = json!({
        "model": "deepseek-ai/DeepSeek-V4-Flash",
        "message": { "role": "assistant", "content": "done" },
        "routing_metadata": {
            "selected_model": "deepseek-ai/DeepSeek-V4-Flash",
            "selected_mode": "cost"
        }
    });
    let http = RecordingHttpClient::new(serde_json::to_vec(&unary).unwrap());
    let config = GmiConfig::new("router-key").unwrap();
    let client = config.clone().connect(http.clone());
    let router = client.router(RouterMode::Balanced);

    let tool_def = ToolDefinition::new(
        ToolName::new("calc").unwrap(),
        "Add",
        json!({"type": "object", "properties": {}}),
    );

    // Every unsupported top-level CompletionRequest field and GenerationOption fails under Error.
    for (label, bad_req) in [
        ("seed", CompletionRequest::new("hi").seed(7)),
        ("tools", CompletionRequest::new("hi").tool(tool_def.clone())),
        (
            "tool_choice",
            CompletionRequest::new("hi").tool_choice(ToolChoice::Auto),
        ),
        ("max_tokens", CompletionRequest::new("hi").max_tokens(128)),
        ("temperature", CompletionRequest::new("hi").temperature(0.2)),
        (
            "output_schema",
            CompletionRequest::new("hi").output_schema(
                rig_core::schemars::Schema::try_from(json!({"type": "object", "properties": {}}))
                    .unwrap(),
            ),
        ),
    ] {
        let err = router.call(bad_req).await.unwrap_err();
        assert!(
            err.to_string().contains(label),
            "expected error mentioning `{label}`, got: {err}"
        );
    }
    assert!(
        http.requests().is_empty(),
        "rejected requests must never hit transport"
    );

    // Under OnUnsupported::Ignore, unsupported fields are skipped and router_mode overrides default.
    let reply = router
        .call(
            CompletionRequest::new("hi")
                .seed(7)
                .tool(tool_def)
                .max_tokens(128)
                .temperature(0.2)
                .on_unsupported(OnUnsupported::Ignore)
                .provider_option(GmiOptions::new().router_mode(RouterMode::Cost)),
        )
        .await
        .unwrap();
    assert_eq!(reply.text(), "done");

    let req_body: Value = serde_json::from_slice(&http.requests()[0].body).unwrap();
    assert!(req_body.get("seed").is_none());
    assert!(req_body.get("tools").is_none());
    assert!(req_body.get("max_tokens").is_none());
    assert!(req_body.get("temperature").is_none());
    assert_eq!(req_body["mode"], "cost");

    // Unsupported media (Audio / binary Document) is adapted to placeholder text by rig-core
    // instead of silently erasing the user turn.
    let audio_msg = Message::User {
        content: vec![UserContent::Audio(Audio {
            data: DocumentSourceKind::Base64("AAAA".to_owned()),
            media_type: None,
        })],
    };
    router
        .call(CompletionRequest::new(audio_msg))
        .await
        .unwrap();
    let media_body: Value = serde_json::from_slice(&http.requests()[1].body).unwrap();
    assert_eq!(media_body["messages"].as_array().unwrap().len(), 1);
    assert!(
        !media_body["messages"][0]["content"]
            .as_str()
            .unwrap_or_default()
            .is_empty(),
        "adapted audio turn must carry placeholder text, never be erased"
    );

    // Direct Wire::encode without prepare rejects unsendable media cleanly.
    let raw_router = GmiRouter::new(config, RouterMode::Balanced);
    let untyped_img = Message::User {
        content: vec![UserContent::Image(Image {
            data: DocumentSourceKind::Base64("AAAA".to_owned()),
            media_type: None,
            detail: None,
            native: None,
        })],
    };
    assert!(
        raw_router
            .encode(CompletionRequest::new(untyped_img), Mode::Unary)
            .is_err()
    );
    let bin_doc = Message::User {
        content: vec![UserContent::Document(DocumentContent {
            data: DocumentData::File(DocumentSourceKind::Base64("AAAA".to_owned())),
            media_type: None,
            additional_params: None,
        })],
    };
    assert!(
        raw_router
            .encode(CompletionRequest::new(bin_doc), Mode::Unary)
            .is_err()
    );
}

#[tokio::test]
async fn standalone_autoroute_typed_roles_and_try_from_streamed_response() {
    // Misspelled/unknown role fails serde deserialization instead of coercing to "user".
    let bad_role =
        serde_json::from_str::<AutorouteMessage>(r#"{"role":"assistent","content":"hi"}"#);
    assert!(bad_role.is_err());
    let dev_role =
        serde_json::from_str::<AutorouteMessage>(r#"{"role":"developer","content":"hi"}"#);
    assert!(dev_role.is_err());

    let msg = AutorouteMessage::new(AutorouteRole::Assistant, "prior reply");
    assert_eq!(msg.role.as_str(), "assistant");

    let unary = json!({
        "model": "Qwen/Qwen4-Max",
        "message": { "role": "assistant", "content": "Standalone response" },
        "routing_metadata": {
            "selected_model": "Qwen/Qwen4-Max",
            "task_type": "reasoning",
            "selected_mode": "quality",
            "fallback_models": ["deepseek-ai/DeepSeek-V4-Pro"],
            "recommendation_id": "rec_standalone_1"
        }
    });
    let sse = concat!(
        "data: {\"id\":\"cmpl-s\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen/Qwen4-Max\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Streamed standalone\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"routing_metadata\":{\"selected_model\":\"Qwen/Qwen4-Max\",\"selected_mode\":\"quality\",\"recommendation_id\":\"rec_standalone_2\"}}\n\n",
        "data: [DONE]\n\n"
    );

    let mut hdrs = HeaderMap::new();
    hdrs.insert(
        "x-recommendation-id",
        HeaderValue::from_static("rec_hdr_standalone"),
    );

    let http = SequencedHttpClient::new([
        MockHttpResponse::SuccessWithHeaders(serde_json::to_vec(&unary).unwrap().into(), hdrs),
        MockHttpResponse::success_typed(sse.as_bytes().to_vec(), "text/event-stream"),
    ]);
    let client = GmiConfig::new("router-key").unwrap().connect(http.clone());

    let req = AutorouteRequest::new([
        AutorouteMessage::system("You are helpful."),
        AutorouteMessage::user("Solve this."),
    ])
    .mode(RouterMode::Quality);

    let res = client.autoroute(req.clone()).await.unwrap();
    assert_eq!(res.model, "Qwen/Qwen4-Max");
    assert_eq!(res.content, "Standalone response");
    assert_eq!(res.recommendation_id.as_deref(), Some("rec_hdr_standalone"));
    assert_eq!(
        res.routing_metadata.as_ref().unwrap().selected_model,
        "Qwen/Qwen4-Max"
    );

    let streamed_completion = client
        .autoroute_stream(req)
        .unwrap()
        .finish()
        .await
        .unwrap();
    let streamed_res = AutorouteResponse::try_from(streamed_completion).unwrap();
    assert_eq!(streamed_res.model, "Qwen/Qwen4-Max");
    assert_eq!(streamed_res.content, "Streamed standalone");
    assert_eq!(
        streamed_res.recommendation_id.as_deref(),
        Some("rec_standalone_2")
    );

    // Empty message list fails cleanly before hitting transport.
    let empty_err = client
        .autoroute(AutorouteRequest::new([]))
        .await
        .unwrap_err();
    assert!(empty_err.to_string().contains("at least one message"));
}
