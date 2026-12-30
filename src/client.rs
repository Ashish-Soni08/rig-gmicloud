//! High-level GMI Cloud client facade binding wires to a Rig HTTP transport.

use rig_core::Model;
use rig_core::error::ProviderError;
use rig_core::http_client::DynHttpClient;
use rig_core::model::ModelList;
use rig_core::operation::Completion;
use rig_core::streaming::Streamed;
#[cfg(feature = "reqwest")]
use rig_core::wire::Secret;

use crate::chat::GmiChat;
use crate::config::GmiConfig;
#[cfg(feature = "reqwest")]
use crate::config::GmiConfigError;
use crate::extension::GmiExt;
use crate::models::{GmiModels, GmiVerify};
use crate::router::{AutorouteRequest, AutorouteResponse, GmiRouter, RouterMode};

/// High-level client for GMI Cloud LLM Inference and GMI Router (`/autoroute`).
///
/// Cloning is cheap: clones share the underlying [`DynHttpClient`] connection pool.
#[derive(Clone, Debug)]
pub struct GmiClient {
    config: GmiConfig,
    http: DynHttpClient,
}

impl GmiClient {
    /// Construct a client from an explicit API key using the bundled `rig-reqwest` transport.
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError::EmptyApiKey`] if `api_key` is empty or whitespace-only.
    #[cfg(feature = "reqwest")]
    #[cfg_attr(docsrs, doc(cfg(feature = "reqwest")))]
    pub fn new(api_key: impl Into<Secret>) -> Result<Self, GmiConfigError> {
        Ok(GmiConfig::new(api_key)?.client())
    }

    /// Construct a client from environment variables using the bundled `rig-reqwest` transport.
    ///
    /// Checks `GMI_API_KEY` -> `GMICLOUD_API_KEY` -> `GMI_CLOUD_APIKEY`, plus optional
    /// `GMI_BASE_URL`, `GMI_ROUTER_BASE_URL`, and `GMI_ORGANIZATION_ID`.
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError`] if credentials are missing or any override is invalid.
    #[cfg(feature = "reqwest")]
    #[cfg_attr(docsrs, doc(cfg(feature = "reqwest")))]
    pub fn from_env() -> Result<Self, GmiConfigError> {
        Ok(GmiConfig::from_env()?.client())
    }

    pub(crate) fn from_parts(config: GmiConfig, http: DynHttpClient) -> Self {
        Self { config, http }
    }

    /// Borrow the underlying [`GmiConfig`].
    pub fn config(&self) -> &GmiConfig {
        &self.config
    }

    /// Borrow the bound Rig HTTP transport.
    pub fn transport(&self) -> &DynHttpClient {
        &self.http
    }

    /// Build a Rig completion [`Model`] targeting `model` on the GMI Cloud LLM Inference API.
    ///
    /// Alias for [`Self::chat`]. Works with `.call()`, `.stream()`, and
    /// `rig_agent::AgentBuilder::new(model)`.
    pub fn completion(&self, model: impl Into<String>) -> Model<GmiChat> {
        self.chat(model)
    }

    /// Build a Rig completion [`Model`] targeting `model` on `POST {base_url}/chat/completions`.
    pub fn chat(&self, model: impl Into<String>) -> Model<GmiChat> {
        Model::new(GmiChat::new(self.config.clone(), model), self.http.clone())
    }

    /// Build a Rig completion [`Model`] targeting GMI Router (`POST {router_base_url}/autoroute`).
    ///
    /// Works directly with `.call()`, `.stream()`, and `rig_agent::AgentBuilder::new(model)`.
    /// Inspect model-selection metadata via `response.extras::<GmiExt>()` and header
    /// `X-Recommendation-ID` via `response.provider_request_id`.
    pub fn router(&self, mode: RouterMode) -> Model<GmiRouter> {
        Model::new(GmiRouter::new(self.config.clone(), mode), self.http.clone())
    }

    /// Build a Rig model-listing [`Model`] for `GET {base_url}/models`.
    pub fn models(&self) -> Model<GmiModels> {
        Model::new(GmiModels::new(self.config.clone()), self.http.clone())
    }

    /// Build a Rig credential-verification [`Model`] for `GET {base_url}/models`.
    pub fn verifier(&self) -> Model<GmiVerify> {
        Model::new(GmiVerify::new(self.config.clone()), self.http.clone())
    }

    /// List available models from `GET {base_url}/models`.
    ///
    /// # Errors
    ///
    /// Returns [`ProviderError`] on transport, HTTP, or response-decoding failure.
    pub async fn list_models(&self) -> Result<ModelList, ProviderError> {
        self.models().list().await
    }

    /// Verify configured credentials against `GET {base_url}/models`.
    ///
    /// HTTP `401` and `403` replies are returned as [`ProviderError::InvalidAuthentication`].
    ///
    /// # Errors
    ///
    /// Returns [`ProviderError`] if credentials are rejected or the request fails.
    pub async fn verify(&self) -> Result<(), ProviderError> {
        self.verifier().verify().await
    }

    /// Send a unary request to GMI Router (`/autoroute`) and unpack its typed response.
    ///
    /// # Errors
    ///
    /// Returns [`ProviderError`] if encoding, HTTP transport, or decoding fails.
    pub async fn autoroute(
        &self,
        request: AutorouteRequest,
    ) -> Result<AutorouteResponse, ProviderError> {
        let mode = request.mode;
        let completion_req = request.into_completion_request()?;
        let response = self.router(mode).call(completion_req).await?;

        let routing_metadata = match response.extras::<GmiExt>() {
            Some(Ok(extras)) => extras.routing_metadata,
            Some(Err(err)) => return Err(ProviderError::Response(err.to_string())),
            None => None,
        };

        let recommendation_id = response.provider_request_id.clone().or_else(|| {
            routing_metadata
                .as_ref()
                .and_then(|meta| meta.recommendation_id.clone())
        });

        let model = response
            .model()
            .filter(|m| !m.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                routing_metadata
                    .as_ref()
                    .map(|meta| meta.selected_model.clone())
            })
            .unwrap_or_default();

        Ok(AutorouteResponse {
            model,
            content: response.text(),
            routing_metadata,
            recommendation_id,
            usage: response.usage,
            raw: response.raw,
        })
    }

    /// Open a streamed SSE request against GMI Router (`/autoroute`).
    ///
    /// # Errors
    ///
    /// Returns [`ProviderError`] if request preparation or encoding fails.
    pub fn autoroute_stream(
        &self,
        request: AutorouteRequest,
    ) -> Result<Streamed<Completion>, ProviderError> {
        let mode = request.mode;
        let completion_req = request.into_completion_request()?;
        self.router(mode).stream(completion_req)
    }
}
