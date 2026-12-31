use http::{HeaderValue, StatusCode};
use rig_core::completion::CompletionRequest;
use rig_core::error::ProviderError;
use rig_core::wire::{Mode, Wire};
use rig_gmicloud::{GmiChat, GmiConfig, GmiModels, GmiRouter, GmiVerify, RouterMode, models};
use rig_http::test_utils::RecordingHttpClient;
use serde_json::json;

#[test]
fn curated_model_constants_match_official_gmi_catalog_ids() {
    assert_eq!(
        models::DEEPSEEK_V4_1_FLASH,
        "deepseek-ai/deepseek-v4.1-flash-1214"
    );
    assert_eq!(models::DEEPSEEK_V4_FLASH, "deepseek-ai/DeepSeek-V4-Flash");
    assert_eq!(models::KIMI_K3_1_PRO, "moonshotai/kimi-k3.1-pro");
    assert_eq!(models::KIMI_K3, "moonshotai/kimi-k3");
    assert_eq!(models::GROK_4_7, "xai/grok4.7");
    assert_eq!(models::GROK_4_6, "xai/grok4.6");
    assert_eq!(models::CLAUDE_SONNET_4_6, "anthropic/claude-sonnet-4.6");
    assert_eq!(models::CLAUDE_OPUS_4_7, "anthropic/claude-opus-4.7");
    assert_eq!(models::CLAUDE_HAIKU_4_5, "anthropic/claude-haiku-4.5");
}

#[tokio::test]
async fn list_models_parses_standard_and_doc_quirk_entries() {
    let body = json!({
        "object": "list",
        "data": [
            {
                "id": "  deepseek-ai/DeepSeek-V4-Flash  ",
                "object": "model",
                "created": 1_767_000_000u64,
                "owned_by": "public",
                "context_length": 131072
            },
            {
                "id": "",
                "object": "deepseek-ai/DeepSeek-R1",
                "created": 1_687_530_000u64,
                "owned_by": "public"
            },
            {
                "id": "   ",
                "object": "model"
            }
        ]
    });

    let http = RecordingHttpClient::new(serde_json::to_vec(&body).unwrap());
    let client = GmiConfig::new("list-key")
        .unwrap()
        .with_organization_id("org-models")
        .unwrap()
        .connect(http.clone());

    let list = client.list_models().await.unwrap();
    assert_eq!(list.len(), 2, "blank model IDs must be filtered out");
    assert_eq!(list.data[0].id, "deepseek-ai/DeepSeek-V4-Flash");
    assert_eq!(list.data[0].owned_by.as_deref(), Some("public"));
    assert_eq!(list.data[0].context_length, Some(131_072));
    assert_eq!(list.data[1].id, "deepseek-ai/DeepSeek-R1");

    let captured = http.requests();
    assert_eq!(captured.len(), 1);
    assert_eq!(captured[0].uri, "https://api.gmi-serving.com/v1/models");
    assert_eq!(
        captured[0].headers.get(http::header::AUTHORIZATION),
        Some(&HeaderValue::from_static("Bearer list-key"))
    );
    assert_eq!(
        captured[0].headers.get("x-organization-id"),
        Some(&HeaderValue::from_static("org-models"))
    );
}

#[tokio::test]
async fn list_models_rejects_http_200_errors_and_missing_data_and_accepts_null_data() {
    // 1. HTTP 200 error envelope must fail rather than return empty ModelList.
    let err_http =
        RecordingHttpClient::new(br#"{"error":{"message":"upstream catalog degraded"}}"#.to_vec());
    let err_client = GmiConfig::new("k").unwrap().connect(err_http);
    let err = err_client.list_models().await.unwrap_err();
    assert!(
        err.to_string().contains("upstream catalog degraded"),
        "expected upstream error message, got: {err}"
    );

    // 2. Empty object `{}` without `data` must fail.
    let empty_http = RecordingHttpClient::new(b"{}".to_vec());
    let empty_client = GmiConfig::new("k").unwrap().connect(empty_http);
    assert!(empty_client.list_models().await.is_err());

    // 3. Malformed JSON must fail.
    let bad_http = RecordingHttpClient::new(b"not-json".to_vec());
    let bad_client = GmiConfig::new("k").unwrap().connect(bad_http);
    assert!(bad_client.list_models().await.is_err());

    // 4. `"data": null` deserializes cleanly to an empty ModelList.
    let null_http = RecordingHttpClient::new(br#"{"object":"list","data":null}"#.to_vec());
    let null_client = GmiConfig::new("k").unwrap().connect(null_http);
    let list = null_client.list_models().await.unwrap();
    assert!(list.is_empty());
}

#[tokio::test]
async fn verify_succeeds_on_200_and_maps_401_403_to_invalid_authentication() {
    let ok_http = RecordingHttpClient::new(b"{\"object\":\"list\",\"data\":[]}".to_vec());
    let ok_client = GmiConfig::new("good-key").unwrap().connect(ok_http);
    ok_client.verify().await.unwrap();

    for status in [StatusCode::UNAUTHORIZED, StatusCode::FORBIDDEN] {
        let err_http = RecordingHttpClient::with_error(status, "invalid api key");
        let err_client = GmiConfig::new("bad-key").unwrap().connect(err_http);
        let err = err_client.verify().await.unwrap_err();
        assert!(
            matches!(err, ProviderError::InvalidAuthentication(_)),
            "expected InvalidAuthentication for HTTP {status}, got {err:?}"
        );
    }
}

#[test]
fn all_wires_mark_authorization_header_sensitive_and_hide_key_from_debug() {
    let sentinel = "gmi-wire-secret-sentinel-abcde";
    let config = GmiConfig::new(sentinel)
        .unwrap()
        .with_organization_id("org-sec")
        .unwrap();

    let encoded_requests = [
        (
            "GmiChat (unary)",
            GmiChat::new(config.clone(), models::DEEPSEEK_V4_FLASH)
                .encode(CompletionRequest::new("hi"), Mode::Unary)
                .unwrap()
                .request,
        ),
        (
            "GmiRouter (unary)",
            GmiRouter::new(config.clone(), RouterMode::Balanced)
                .encode(CompletionRequest::new("hi"), Mode::Unary)
                .unwrap()
                .request,
        ),
        (
            "GmiRouter (streaming)",
            GmiRouter::new(config.clone(), RouterMode::Cost)
                .encode(CompletionRequest::new("hi"), Mode::Streaming)
                .unwrap()
                .request,
        ),
        (
            "GmiModels",
            GmiModels::new(config.clone())
                .encode(None, Mode::Unary)
                .unwrap()
                .request,
        ),
        (
            "GmiVerify",
            GmiVerify::new(config)
                .encode((), Mode::Unary)
                .unwrap()
                .request,
        ),
    ];

    for (label, request) in encoded_requests {
        let auth = request
            .headers()
            .get(http::header::AUTHORIZATION)
            .unwrap_or_else(|| panic!("{label}: missing Authorization header"));
        assert_eq!(
            auth,
            &HeaderValue::from_str(&format!("Bearer {sentinel}")).unwrap(),
            "{label}: unexpected Authorization value"
        );
        assert!(
            auth.is_sensitive(),
            "{label}: Authorization header must be marked sensitive"
        );
        let headers_debug = format!("{:?}", request.headers());
        let request_debug = format!("{request:?}");
        assert!(
            !headers_debug.contains(sentinel),
            "{label}: HeaderMap Debug leaked API key: {headers_debug}"
        );
        assert!(
            !request_debug.contains(sentinel),
            "{label}: http::Request Debug leaked API key: {request_debug}"
        );
    }
}
