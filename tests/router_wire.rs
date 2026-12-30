use futures::StreamExt;
use http::{HeaderMap, HeaderValue};
use rig_core::completion::{CompletionRequest, FinishReason, OnUnsupported};
use rig_core::streaming::{Item, StreamEvent};
use rig_gmicloud::{
    AutorouteMessage, AutorouteRequest, GmiConfig, GmiExt, GmiOptions, RouterMode, RoutingMetadata,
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
async fn streaming_autoroute_reconstructs_wrapped_and_bare_routing_metadata() {
    let wrapped_sse = concat!(
        "data: {\"id\":\"cmpl-r1\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Fast \"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"cmpl-r1\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"answer.\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"routing_metadata\":{\"selected_model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"task_type\":\"qa\",\"selected_mode\":\"cost\",\"fallback_models\":[\"Qwen/Qwen3.8-Flash\"],\"recommendation_id\":\"rec_stream_wrapped\"}}\n\n",
        "data: [DONE]\n\n"
    );

    let bare_sse = concat!(
        "data: {\"id\":\"cmpl-r2\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen/Qwen3.8-Max\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Quality \"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"cmpl-r2\",\"object\":\"chat.completion.chunk\",\"model\":\"Qwen/Qwen3.8-Max\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"answer.\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"selected_model\":\"Qwen/Qwen3.8-Max\",\"task_type\":\"coding\",\"selected_mode\":\"quality\",\"fallback_models\":[],\"recommendation_id\":\"rec_stream_bare\"}\n\n",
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

    let mut hdrs2 = HeaderMap::new();
    hdrs2.insert(
        http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    hdrs2.insert(
        "x-recommendation-id",
        HeaderValue::from_static("rec_stream_bare"),
    );

    let http = SequencedHttpClient::new([
        MockHttpResponse::SuccessWithHeaders(wrapped_sse.as_bytes().to_vec().into(), hdrs1),
        MockHttpResponse::SuccessWithHeaders(bare_sse.as_bytes().to_vec().into(), hdrs2),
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
        extras1.routing_metadata,
        Some(RoutingMetadata {
            selected_model: "deepseek-ai/DeepSeek-V4-Flash".to_owned(),
            task_type: Some("qa".to_owned()),
            selected_mode: Some(RouterMode::Cost),
            fallback_models: vec!["Qwen/Qwen3.8-Flash".to_owned()],
            recommendation_id: Some("rec_stream_wrapped".to_owned()),
        })
    );

    // 2. Bare routing_metadata SSE event
    let reply2 = client
        .router(RouterMode::Quality)
        .stream(CompletionRequest::new("Write Rust"))
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(reply2.text(), "Quality answer.");
    assert_eq!(reply2.model(), Some("Qwen/Qwen3.8-Max"));
    let extras2 = reply2.extras::<GmiExt>().unwrap().unwrap();
    assert_eq!(
        extras2.routing_metadata,
        Some(RoutingMetadata {
            selected_model: "Qwen/Qwen3.8-Max".to_owned(),
            task_type: Some("coding".to_owned()),
            selected_mode: Some(RouterMode::Quality),
            fallback_models: vec![],
            recommendation_id: Some("rec_stream_bare".to_owned()),
        })
    );

    let req1_body: Value = serde_json::from_slice(&http.requests()[0].body).unwrap();
    assert_eq!(req1_body["stream"], true);
    assert_eq!(req1_body["mode"], "cost");
}

#[tokio::test]
async fn mid_stream_error_event_surfaces_as_error_not_normal_stop() {
    let sse = concat!(
        "data: {\"id\":\"cmpl-err\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Partial \"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"cmpl-err\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-ai/DeepSeek-V4-Flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"output...\"},\"finish_reason\":null}]}\n\n",
        "data: {\"error\":{\"message\":\"upstream reset\"}}\n\n"
    );

    let http = SequencedHttpClient::new([MockHttpResponse::success_typed(
        sse.as_bytes().to_vec(),
        "text/event-stream",
    )]);
    let client = GmiConfig::new("router-key").unwrap().connect(http);

    let err = client
        .router(RouterMode::Balanced)
        .stream(CompletionRequest::new("hello"))
        .unwrap()
        .finish()
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("upstream reset"),
        "expected mid-stream error message, got: {err}"
    );
}

#[tokio::test]
async fn router_unsupported_options_policy_and_per_request_mode_override() {
    let unary = json!({
        "model": "deepseek-ai/DeepSeek-V4-Flash",
        "message": { "role": "assistant", "content": "done" },
        "routing_metadata": {
            "selected_model": "deepseek-ai/DeepSeek-V4-Flash",
            "selected_mode": "cost"
        }
    });
    let http = RecordingHttpClient::new(serde_json::to_vec(&unary).unwrap());
    let client = GmiConfig::new("router-key").unwrap().connect(http.clone());
    let router = client.router(RouterMode::Balanced);

    // Unsupported generation option errors under default OnUnsupported::Error.
    let err = router
        .call(CompletionRequest::new("hi").seed(7))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("seed"));
    assert!(http.requests().is_empty());

    // Unsupported chat-only provider option errors under default policy.
    let err = router
        .call(CompletionRequest::new("hi").provider_option(GmiOptions::new().top_k(20)))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("top_k"));
    assert!(http.requests().is_empty());

    // Under OnUnsupported::Ignore, seed is omitted and per-request router_mode overrides default.
    let reply = router
        .call(
            CompletionRequest::new("hi")
                .seed(7)
                .on_unsupported(OnUnsupported::Ignore)
                .provider_option(GmiOptions::new().router_mode(RouterMode::Cost)),
        )
        .await
        .unwrap();
    assert_eq!(reply.text(), "done");

    let req_body: Value = serde_json::from_slice(&http.requests()[0].body).unwrap();
    assert!(req_body.get("seed").is_none());
    assert_eq!(req_body["mode"], "cost");
}

#[tokio::test]
async fn standalone_autoroute_and_autoroute_stream_helpers() {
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

    let streamed = client
        .autoroute_stream(req)
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(streamed.text(), "Streamed standalone");

    // Empty message list fails cleanly before hitting transport.
    let empty_err = client
        .autoroute(AutorouteRequest::new([]))
        .await
        .unwrap_err();
    assert!(empty_err.to_string().contains("at least one message"));
}
