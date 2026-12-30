use http::{HeaderValue, StatusCode};
use rig_core::error::ProviderError;
use rig_gmicloud::GmiConfig;
use rig_http::test_utils::RecordingHttpClient;
use serde_json::json;

#[tokio::test]
async fn list_models_parses_standard_and_doc_quirk_entries() {
    let body = json!({
        "object": "list",
        "data": [
            {
                "id": "deepseek-ai/DeepSeek-V4-Flash",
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
    assert_eq!(list.len(), 2);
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
