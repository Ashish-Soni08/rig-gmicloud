//! Configuration, environment variable resolution, and boundary validation for GMI Cloud.

use std::env;
use std::fmt;

use http::HeaderValue;
use rig_core::http_client::{DynHttpClient, HttpClientExt};
use rig_core::wire::Secret;
use serde::{Deserialize, Serialize};
use url::Url;

use crate::client::GmiClient;

/// Default base URL for the GMI Cloud LLM Inference API.
pub const DEFAULT_BASE_URL: &str = "https://api.gmi-serving.com/v1";

/// Default base URL for the GMI Router (`/autoroute`) API.
pub const DEFAULT_ROUTER_BASE_URL: &str = "https://console.gmicloud.ai/api/v1/ie/recommendation";

/// Optional HTTP header for scoping requests to a specific GMI Cloud organization.
pub const ORGANIZATION_ID_HEADER: &str = "X-Organization-ID";

/// Canonical API key environment variable (documented on `docs.gmicloud.ai`).
pub const ENV_API_KEY: &str = "GMI_API_KEY";
/// Fallback API key environment variable (`models.dev` / community convention).
pub const ENV_API_KEY_ALT: &str = "GMICLOUD_API_KEY";
/// Fallback API key environment variable (`ai-sdk-provider-gmicloud` convention).
pub const ENV_API_KEY_SDK: &str = "GMI_CLOUD_APIKEY";
/// Optional environment variable overriding [`DEFAULT_BASE_URL`].
pub const ENV_BASE_URL: &str = "GMI_BASE_URL";
/// Optional environment variable overriding [`DEFAULT_ROUTER_BASE_URL`].
pub const ENV_ROUTER_BASE_URL: &str = "GMI_ROUTER_BASE_URL";
/// Optional environment variable setting the `X-Organization-ID` header.
pub const ENV_ORGANIZATION_ID: &str = "GMI_ORGANIZATION_ID";

/// Errors returned while constructing or validating a [`GmiConfig`].
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum GmiConfigError {
    /// None of the supported GMI API key environment variables were set.
    #[error(
        "missing GMI Cloud API key: set `GMI_API_KEY` (or `GMICLOUD_API_KEY` / `GMI_CLOUD_APIKEY`)"
    )]
    MissingApiKey,
    /// An API key was supplied, but it was empty or whitespace-only.
    #[error("GMI Cloud API key must not be empty")]
    EmptyApiKey,
    /// A configured endpoint URL failed validation.
    #[error("invalid {field} URL `{value}`: {reason}")]
    InvalidUrl {
        /// Which configuration field failed validation.
        field: &'static str,
        /// The rejected URL value.
        value: String,
        /// Why the URL was rejected.
        reason: String,
    },
    /// The configured `X-Organization-ID` header value was empty or contained invalid bytes.
    #[error("invalid X-Organization-ID header value: {0}")]
    InvalidOrganizationId(String),
    /// An environment variable contained non-UTF-8 data.
    #[error("environment variable `{var}` contains non-UTF-8 data")]
    InvalidEnvUnicode {
        /// The offending environment variable name.
        var: &'static str,
    },
}

/// Configuration for connecting to GMI Cloud Inference and GMI Router.
///
/// Credentials are stored in [`Secret`], redacted in [`Debug`], and omitted
/// during serialization so configuration structs can be safely persisted.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GmiConfig {
    /// Bearer API key for GMI Cloud. Never serialized.
    #[serde(default, skip_serializing)]
    api_key: Secret,
    /// Base URL for the GMI Cloud OpenAI-compatible inference API.
    #[serde(default = "default_base_url")]
    base_url: String,
    /// Base URL for the GMI Router (`/autoroute`) API.
    #[serde(default = "default_router_base_url")]
    router_base_url: String,
    /// Optional organization identifier sent in `X-Organization-ID`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    organization_id: Option<String>,
}

fn default_base_url() -> String {
    DEFAULT_BASE_URL.to_owned()
}

fn default_router_base_url() -> String {
    DEFAULT_ROUTER_BASE_URL.to_owned()
}

impl fmt::Debug for GmiConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GmiConfig")
            .field("api_key", &self.api_key)
            .field("base_url", &self.base_url)
            .field("router_base_url", &self.router_base_url)
            .field("organization_id", &self.organization_id)
            .finish()
    }
}

impl GmiConfig {
    /// Create a configuration with `api_key` and default GMI Cloud endpoints.
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError::EmptyApiKey`] if `api_key` is empty or whitespace-only.
    pub fn new(api_key: impl Into<Secret>) -> Result<Self, GmiConfigError> {
        let api_key = validate_api_key(api_key.into())?;
        Ok(Self {
            api_key,
            base_url: DEFAULT_BASE_URL.to_owned(),
            router_base_url: DEFAULT_ROUTER_BASE_URL.to_owned(),
            organization_id: None,
        })
    }

    /// Start building a [`GmiConfig`] incrementally.
    pub fn builder() -> GmiConfigBuilder {
        GmiConfigBuilder::default()
    }

    /// Load configuration from environment variables.
    ///
    /// Resolves the API key in fallback order:
    /// 1. `GMI_API_KEY` (canonical in `docs.gmicloud.ai`)
    /// 2. `GMICLOUD_API_KEY`
    /// 3. `GMI_CLOUD_APIKEY`
    ///
    /// Also reads optional overrides `GMI_BASE_URL`, `GMI_ROUTER_BASE_URL`,
    /// and `GMI_ORGANIZATION_ID` when present and non-empty.
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError`] if no valid API key is found or any override
    /// variable is invalid or non-UTF-8.
    pub fn from_env() -> Result<Self, GmiConfigError> {
        Self::from_env_lookup(|name| env::var(name))
    }

    /// Internal lookup helper enabling deterministic environment resolution tests.
    pub(crate) fn from_env_lookup(
        mut lookup: impl FnMut(&str) -> Result<String, env::VarError>,
    ) -> Result<Self, GmiConfigError> {
        let mut saw_empty = false;
        let mut resolved_key = None;

        for var in [ENV_API_KEY, ENV_API_KEY_ALT, ENV_API_KEY_SDK] {
            match lookup(var) {
                Ok(val) if !val.trim().is_empty() => {
                    resolved_key = Some(val);
                    break;
                }
                Ok(_) => {
                    saw_empty = true;
                }
                Err(env::VarError::NotPresent) => {}
                Err(env::VarError::NotUnicode(_)) => {
                    return Err(GmiConfigError::InvalidEnvUnicode { var });
                }
            }
        }

        let api_key = match resolved_key {
            Some(key) => key,
            None if saw_empty => return Err(GmiConfigError::EmptyApiKey),
            None => return Err(GmiConfigError::MissingApiKey),
        };

        let mut config = Self::new(api_key)?;

        if let Some(base_url) = optional_env(&mut lookup, ENV_BASE_URL)? {
            config = config.with_base_url(base_url)?;
        }
        if let Some(router_base_url) = optional_env(&mut lookup, ENV_ROUTER_BASE_URL)? {
            config = config.with_router_base_url(router_base_url)?;
        }
        if let Some(org_id) = optional_env(&mut lookup, ENV_ORGANIZATION_ID)? {
            config = config.with_organization_id(org_id)?;
        }

        Ok(config)
    }

    /// Override the GMI Cloud LLM Inference base URL.
    ///
    /// Trailing slashes are normalized away.
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError::InvalidUrl`] if `url` is not a valid `http` or `https` URL with a host.
    pub fn with_base_url(mut self, url: impl Into<String>) -> Result<Self, GmiConfigError> {
        self.base_url = validate_url("base_url", url.into())?;
        Ok(self)
    }

    /// Override the GMI Router (`/autoroute`) base URL.
    ///
    /// Trailing slashes are normalized away.
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError::InvalidUrl`] if `url` is not a valid `http` or `https` URL with a host.
    pub fn with_router_base_url(mut self, url: impl Into<String>) -> Result<Self, GmiConfigError> {
        self.router_base_url = validate_url("router_base_url", url.into())?;
        Ok(self)
    }

    /// Set the `X-Organization-ID` header value sent on every request.
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError::InvalidOrganizationId`] if `org_id` is empty,
    /// contains control characters / CRLF, or is not a valid HTTP header value.
    pub fn with_organization_id(
        mut self,
        org_id: impl Into<String>,
    ) -> Result<Self, GmiConfigError> {
        self.organization_id = Some(validate_organization_id(org_id.into())?);
        Ok(self)
    }

    /// The configured API key secret.
    pub fn api_key(&self) -> &Secret {
        &self.api_key
    }

    /// The normalized GMI Cloud LLM Inference base URL (no trailing slash).
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The normalized GMI Router base URL (no trailing slash).
    pub fn router_base_url(&self) -> &str {
        &self.router_base_url
    }

    /// The configured `X-Organization-ID`, if any.
    pub fn organization_id(&self) -> Option<&str> {
        self.organization_id.as_deref()
    }

    /// Bind this configuration to a custom [`HttpClientExt`] transport.
    pub fn connect(self, http: impl HttpClientExt + 'static) -> GmiClient {
        GmiClient::from_parts(self, DynHttpClient::new(http))
    }

    /// Bind this configuration to the shared `rig-reqwest` transport.
    #[cfg(feature = "reqwest")]
    #[cfg_attr(docsrs, doc(cfg(feature = "reqwest")))]
    pub fn client(self) -> GmiClient {
        GmiClient::from_parts(self, rig_reqwest::shared())
    }

    /// Attach `Authorization` and optional `X-Organization-ID` headers to an HTTP request builder.
    pub(crate) fn apply_headers(
        &self,
        mut builder: http::request::Builder,
    ) -> http::request::Builder {
        builder = builder.header(
            http::header::AUTHORIZATION,
            format!("Bearer {}", self.api_key.expose()),
        );
        if let Some(org_id) = &self.organization_id {
            builder = builder.header(ORGANIZATION_ID_HEADER, org_id.as_str());
        }
        builder
    }

    /// Insert `X-Organization-ID` onto an already-built HTTP request if configured.
    pub(crate) fn insert_organization_header(
        &self,
        headers: &mut http::HeaderMap,
    ) -> Result<(), http::Error> {
        if let Some(org_id) = &self.organization_id {
            let value = HeaderValue::from_str(org_id).map_err(http::Error::from)?;
            headers.insert(
                http::header::HeaderName::from_static("x-organization-id"),
                value,
            );
        }
        Ok(())
    }
}

/// Builder for [`GmiConfig`].
#[derive(Clone, Debug, Default)]
pub struct GmiConfigBuilder {
    api_key: Option<Secret>,
    base_url: Option<String>,
    router_base_url: Option<String>,
    organization_id: Option<String>,
}

impl GmiConfigBuilder {
    /// Set the GMI Cloud API key.
    pub fn api_key(mut self, api_key: impl Into<Secret>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Override the GMI Cloud Inference base URL.
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = Some(url.into());
        self
    }

    /// Override the GMI Router base URL.
    pub fn router_base_url(mut self, url: impl Into<String>) -> Self {
        self.router_base_url = Some(url.into());
        self
    }

    /// Set the optional `X-Organization-ID` header value.
    pub fn organization_id(mut self, org_id: impl Into<String>) -> Self {
        self.organization_id = Some(org_id.into());
        self
    }

    /// Validate all fields and build a [`GmiConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError`] if the API key is missing/empty or any URL or
    /// organization ID fails validation.
    pub fn build(self) -> Result<GmiConfig, GmiConfigError> {
        let api_key = self.api_key.ok_or(GmiConfigError::MissingApiKey)?;
        let mut config = GmiConfig::new(api_key)?;
        if let Some(base_url) = self.base_url {
            config = config.with_base_url(base_url)?;
        }
        if let Some(router_base_url) = self.router_base_url {
            config = config.with_router_base_url(router_base_url)?;
        }
        if let Some(org_id) = self.organization_id {
            config = config.with_organization_id(org_id)?;
        }
        Ok(config)
    }
}

fn optional_env(
    lookup: &mut impl FnMut(&str) -> Result<String, env::VarError>,
    var: &'static str,
) -> Result<Option<String>, GmiConfigError> {
    match lookup(var) {
        Ok(val) if val.trim().is_empty() => Ok(None),
        Ok(val) => Ok(Some(val)),
        Err(env::VarError::NotPresent) => Ok(None),
        Err(env::VarError::NotUnicode(_)) => Err(GmiConfigError::InvalidEnvUnicode { var }),
    }
}

fn validate_api_key(key: Secret) -> Result<Secret, GmiConfigError> {
    let trimmed = key.expose().trim();
    if trimmed.is_empty() {
        return Err(GmiConfigError::EmptyApiKey);
    }
    if trimmed.len() != key.expose().len() {
        return Ok(Secret::from(trimmed.to_owned()));
    }
    Ok(key)
}

fn validate_url(field: &'static str, raw: String) -> Result<String, GmiConfigError> {
    let trimmed = raw.trim();
    let parsed = Url::parse(trimmed).map_err(|err| GmiConfigError::InvalidUrl {
        field,
        value: raw.clone(),
        reason: err.to_string(),
    })?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(GmiConfigError::InvalidUrl {
            field,
            value: raw,
            reason: format!(
                "unsupported scheme `{}`; expected http or https",
                parsed.scheme()
            ),
        });
    }
    if parsed.host_str().is_none() {
        return Err(GmiConfigError::InvalidUrl {
            field,
            value: raw,
            reason: "URL must include a host".to_owned(),
        });
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

fn validate_organization_id(raw: String) -> Result<String, GmiConfigError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(GmiConfigError::InvalidOrganizationId(
            "value must not be empty".to_owned(),
        ));
    }
    if trimmed.contains('\r') || trimmed.contains('\n') {
        return Err(GmiConfigError::InvalidOrganizationId(
            "value must not contain CR or LF characters".to_owned(),
        ));
    }
    HeaderValue::from_str(trimmed)
        .map_err(|err| GmiConfigError::InvalidOrganizationId(err.to_string()))?;
    Ok(trimmed.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn env_fallback_order_prefers_canonical_key() {
        let mut vars = HashMap::from([
            (ENV_API_KEY, "canonical-key"),
            (ENV_API_KEY_ALT, "alt-key"),
            (ENV_API_KEY_SDK, "sdk-key"),
        ]);
        let cfg = GmiConfig::from_env_lookup(|k| {
            vars.get(k)
                .map(|v| (*v).to_owned())
                .ok_or(env::VarError::NotPresent)
        })
        .expect("canonical key resolves");
        assert_eq!(cfg.api_key().expose(), "canonical-key");

        vars.remove(ENV_API_KEY);
        let cfg = GmiConfig::from_env_lookup(|k| {
            vars.get(k)
                .map(|v| (*v).to_owned())
                .ok_or(env::VarError::NotPresent)
        })
        .expect("alt key resolves");
        assert_eq!(cfg.api_key().expose(), "alt-key");

        vars.remove(ENV_API_KEY_ALT);
        let cfg = GmiConfig::from_env_lookup(|k| {
            vars.get(k)
                .map(|v| (*v).to_owned())
                .ok_or(env::VarError::NotPresent)
        })
        .expect("sdk key resolves");
        assert_eq!(cfg.api_key().expose(), "sdk-key");
    }

    #[test]
    fn env_reads_optional_overrides() {
        let vars = HashMap::from([
            (ENV_API_KEY, "k-1"),
            (ENV_BASE_URL, "https://custom.gmi.example/v1/"),
            (
                ENV_ROUTER_BASE_URL,
                "https://router.gmi.example/api/v1/ie/recommendation/",
            ),
            (ENV_ORGANIZATION_ID, "org-123"),
        ]);
        let cfg = GmiConfig::from_env_lookup(|k| {
            vars.get(k)
                .map(|v| (*v).to_owned())
                .ok_or(env::VarError::NotPresent)
        })
        .expect("config resolves with overrides");
        assert_eq!(cfg.base_url(), "https://custom.gmi.example/v1");
        assert_eq!(
            cfg.router_base_url(),
            "https://router.gmi.example/api/v1/ie/recommendation"
        );
        assert_eq!(cfg.organization_id(), Some("org-123"));
    }

    #[test]
    fn env_reports_missing_and_empty_keys() {
        let err = GmiConfig::from_env_lookup(|_| Err(env::VarError::NotPresent))
            .expect_err("missing key errors");
        assert!(matches!(err, GmiConfigError::MissingApiKey));

        let err = GmiConfig::from_env_lookup(|k| {
            if k == ENV_API_KEY {
                Ok("   ".to_owned())
            } else {
                Err(env::VarError::NotPresent)
            }
        })
        .expect_err("blank key errors");
        assert!(matches!(err, GmiConfigError::EmptyApiKey));
    }
}
