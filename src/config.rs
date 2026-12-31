//! Configuration, environment variable resolution, and boundary validation for GMI Cloud.

use std::env;
use std::fmt;
use std::net::IpAddr;

use http::HeaderValue;
use http::header::HeaderName;
use rig_core::error::EncodeError;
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

const ORGANIZATION_ID_HEADER_NAME: HeaderName = HeaderName::from_static("x-organization-id");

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
    /// An API key contained characters not valid in an HTTP `Authorization` header.
    #[error("invalid GMI Cloud API key: {0}")]
    InvalidApiKey(String),
    /// A configured endpoint URL failed validation.
    #[error("invalid {field} URL `{value}`: {reason}")]
    InvalidUrl {
        /// Which configuration field failed validation.
        field: &'static str,
        /// The rejected URL value (with any embedded credentials redacted).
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
/// Deserialized configs validate all URLs and headers and must be re-armed
/// with [`GmiConfig::with_api_key`] before encoding requests.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "GmiConfigRaw")]
pub struct GmiConfig {
    /// Bearer API key for GMI Cloud. Never serialized.
    #[serde(skip_serializing)]
    api_key: Secret,
    /// Base URL for the GMI Cloud OpenAI-compatible inference API.
    base_url: String,
    /// Base URL for the GMI Router (`/autoroute`) API.
    router_base_url: String,
    /// Optional organization identifier sent in `X-Organization-ID`.
    #[serde(skip_serializing_if = "Option::is_none")]
    organization_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GmiConfigRaw {
    #[serde(default)]
    api_key: Option<Secret>,
    #[serde(default = "default_base_url")]
    base_url: String,
    #[serde(default = "default_router_base_url")]
    router_base_url: String,
    #[serde(default)]
    organization_id: Option<String>,
}

impl TryFrom<GmiConfigRaw> for GmiConfig {
    type Error = GmiConfigError;

    fn try_from(raw: GmiConfigRaw) -> Result<Self, Self::Error> {
        let api_key = match raw.api_key {
            Some(key) => validate_api_key(key)?,
            None => Secret::default(),
        };
        let base_url = validate_url("base_url", raw.base_url)?;
        let router_base_url = validate_url("router_base_url", raw.router_base_url)?;
        let organization_id = raw
            .organization_id
            .map(validate_organization_id)
            .transpose()?;
        Ok(Self {
            api_key,
            base_url,
            router_base_url,
            organization_id,
        })
    }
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
    /// Returns [`GmiConfigError::EmptyApiKey`] or [`GmiConfigError::InvalidApiKey`]
    /// if `api_key` is empty, whitespace-only, or contains invalid HTTP header bytes.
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

    /// Set or replace the Bearer API key (for example, to re-arm a deserialized [`GmiConfig`]).
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError::EmptyApiKey`] or [`GmiConfigError::InvalidApiKey`]
    /// if `api_key` is empty, whitespace-only, or contains invalid HTTP header bytes.
    pub fn with_api_key(mut self, api_key: impl Into<Secret>) -> Result<Self, GmiConfigError> {
        self.api_key = validate_api_key(api_key.into())?;
        Ok(self)
    }

    /// Override the GMI Cloud LLM Inference base URL.
    ///
    /// Trailing slashes are normalized away.
    ///
    /// # Errors
    ///
    /// Returns [`GmiConfigError::InvalidUrl`] if `url` is not a valid `http` or `https` URL
    /// with a host, or contains embedded credentials, a query string, or a fragment.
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
    /// Returns [`GmiConfigError::InvalidUrl`] if `url` is not a valid `http` or `https` URL
    /// with a host, or contains embedded credentials, a query string, or a fragment.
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

    /// Ensure an API key is configured before sending an HTTP request.
    pub(crate) fn ensure_api_key(&self) -> Result<&str, EncodeError> {
        let key = self.api_key.expose();
        if key.trim().is_empty() {
            return Err(EncodeError::request(
                "GMI Cloud API key is empty; re-arm deserialized config or wire with `with_api_key(...)` before sending requests",
            ));
        }
        Ok(key)
    }

    /// Attach `Authorization` and optional `X-Organization-ID` headers to an HTTP request builder.
    pub(crate) fn apply_headers(
        &self,
        mut builder: http::request::Builder,
    ) -> Result<http::request::Builder, EncodeError> {
        let key = self.ensure_api_key()?;
        let mut auth = HeaderValue::from_str(&format!("Bearer {key}"))
            .map_err(|err| EncodeError::request(format!("invalid Authorization header: {err}")))?;
        auth.set_sensitive(true);
        builder = builder.header(http::header::AUTHORIZATION, auth);
        if let Some(org_id) = &self.organization_id {
            builder = builder.header(ORGANIZATION_ID_HEADER_NAME, org_id.as_str());
        }
        Ok(builder)
    }

    /// Insert `X-Organization-ID` onto an already-built HTTP request if configured.
    pub(crate) fn insert_organization_header(
        &self,
        headers: &mut http::HeaderMap,
    ) -> Result<(), http::Error> {
        if let Some(org_id) = &self.organization_id {
            let value = HeaderValue::from_str(org_id).map_err(http::Error::from)?;
            headers.insert(ORGANIZATION_ID_HEADER_NAME, value);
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
    /// Returns [`GmiConfigError`] if the API key is missing/empty/invalid or any URL or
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
    if trimmed.contains('\r') || trimmed.contains('\n') {
        return Err(GmiConfigError::InvalidApiKey(
            "value must not contain CR or LF characters".to_owned(),
        ));
    }
    if HeaderValue::from_str(&format!("Bearer {trimmed}")).is_err() {
        return Err(GmiConfigError::InvalidApiKey(
            "value contains characters not valid in an HTTP Authorization header".to_owned(),
        ));
    }
    if trimmed.len() != key.expose().len() {
        return Ok(Secret::from(trimmed.to_owned()));
    }
    Ok(key)
}

fn redact_url_for_error(raw: &str, parsed: Option<&Url>) -> String {
    if let Some(url) = parsed {
        if !url.username().is_empty() || url.password().is_some() {
            let mut safe = url.clone();
            let _ = safe.set_username("REDACTED");
            let _ = safe.set_password(None);
            return safe.to_string();
        }
        return raw.to_owned();
    }
    // Redact `scheme://user:pass@host` even when `Url::parse` failed.
    if let Some(scheme_end) = raw.find("://") {
        let after_scheme = &raw[scheme_end + 3..];
        let authority_end = after_scheme
            .find(['/', '?', '#'])
            .unwrap_or(after_scheme.len());
        let authority = &after_scheme[..authority_end];
        if let Some(at_pos) = authority.rfind('@') {
            return format!(
                "{}://REDACTED@{}",
                &raw[..scheme_end],
                &after_scheme[at_pos + 1..]
            );
        }
    }
    raw.to_owned()
}

fn is_loopback_host(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    let bare = host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(host);
    bare.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

fn validate_url(field: &'static str, raw: String) -> Result<String, GmiConfigError> {
    let trimmed = raw.trim();
    let parsed = Url::parse(trimmed).map_err(|err| GmiConfigError::InvalidUrl {
        field,
        value: redact_url_for_error(trimmed, None),
        reason: err.to_string(),
    })?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(GmiConfigError::InvalidUrl {
            field,
            value: redact_url_for_error(trimmed, Some(&parsed)),
            reason: "URL must not contain embedded credentials".to_owned(),
        });
    }
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(GmiConfigError::InvalidUrl {
            field,
            value: redact_url_for_error(trimmed, Some(&parsed)),
            reason: format!(
                "unsupported scheme `{}`; expected http or https",
                parsed.scheme()
            ),
        });
    }
    let Some(host) = parsed.host_str() else {
        return Err(GmiConfigError::InvalidUrl {
            field,
            value: redact_url_for_error(trimmed, Some(&parsed)),
            reason: "URL must include a host".to_owned(),
        });
    };
    if parsed.query().is_some() {
        return Err(GmiConfigError::InvalidUrl {
            field,
            value: redact_url_for_error(trimmed, Some(&parsed)),
            reason: "base URL must not contain a query string".to_owned(),
        });
    }
    if parsed.fragment().is_some() {
        return Err(GmiConfigError::InvalidUrl {
            field,
            value: redact_url_for_error(trimmed, Some(&parsed)),
            reason: "base URL must not contain a fragment".to_owned(),
        });
    }

    let normalized = trimmed.trim_end_matches('/').to_owned();
    if parsed.scheme() == "http" && !is_loopback_host(host) {
        tracing::warn!(
            field,
            host,
            "configuring plaintext http:// base URL for non-loopback host; Bearer API key will be transmitted unencrypted"
        );
    }
    Ok(normalized)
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
    use std::ffi::OsString;

    fn map_lookup<'a>(
        vars: &'a HashMap<&'static str, &'static str>,
    ) -> impl FnMut(&str) -> Result<String, env::VarError> + 'a {
        move |k| {
            vars.get(k)
                .map(|v| (*v).to_owned())
                .ok_or(env::VarError::NotPresent)
        }
    }

    #[test]
    fn env_fallback_order_prefers_canonical_key() {
        let mut vars = HashMap::from([
            (ENV_API_KEY, "canonical-key"),
            (ENV_API_KEY_ALT, "alt-key"),
            (ENV_API_KEY_SDK, "sdk-key"),
        ]);
        let cfg = GmiConfig::from_env_lookup(map_lookup(&vars)).expect("canonical key resolves");
        assert_eq!(cfg.api_key().expose(), "canonical-key");

        vars.remove(ENV_API_KEY);
        let cfg = GmiConfig::from_env_lookup(map_lookup(&vars)).expect("alt key resolves");
        assert_eq!(cfg.api_key().expose(), "alt-key");

        vars.remove(ENV_API_KEY_ALT);
        let cfg = GmiConfig::from_env_lookup(map_lookup(&vars)).expect("sdk key resolves");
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
        let cfg =
            GmiConfig::from_env_lookup(map_lookup(&vars)).expect("config resolves with overrides");
        assert_eq!(cfg.base_url(), "https://custom.gmi.example/v1");
        assert_eq!(
            cfg.router_base_url(),
            "https://router.gmi.example/api/v1/ie/recommendation"
        );
        assert_eq!(cfg.organization_id(), Some("org-123"));
    }

    #[test]
    fn env_reports_missing_empty_and_non_unicode_vars() {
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

        let err = GmiConfig::from_env_lookup(|k| {
            if k == ENV_API_KEY {
                Err(env::VarError::NotUnicode(OsString::from("bad")))
            } else {
                Err(env::VarError::NotPresent)
            }
        })
        .expect_err("non-unicode API key errors");
        assert!(matches!(
            err,
            GmiConfigError::InvalidEnvUnicode { var: ENV_API_KEY }
        ));

        let err = GmiConfig::from_env_lookup(|k| match k {
            ENV_API_KEY => Ok("k-1".to_owned()),
            ENV_BASE_URL => Err(env::VarError::NotUnicode(OsString::from("bad"))),
            _ => Err(env::VarError::NotPresent),
        })
        .expect_err("non-unicode base URL errors");
        assert!(matches!(
            err,
            GmiConfigError::InvalidEnvUnicode { var: ENV_BASE_URL }
        ));
    }

    #[test]
    fn serde_deserialization_enforces_boundary_validation() {
        let bad_base = serde_json::from_str::<GmiConfig>(r#"{"base_url":"file:///etc/passwd"}"#);
        assert!(bad_base.is_err(), "file:// base_url must be rejected");

        let bad_router =
            serde_json::from_str::<GmiConfig>(r#"{"router_base_url":"ftp://example.com"}"#);
        assert!(
            bad_router.is_err(),
            "ftp:// router_base_url must be rejected"
        );

        let bad_org =
            serde_json::from_str::<GmiConfig>(r#"{"organization_id":"org\r\nX-Injected: 1"}"#);
        assert!(bad_org.is_err(), "CRLF organization_id must be rejected");

        let bad_key = serde_json::from_str::<GmiConfig>(r#"{"api_key":"bad\r\nkey"}"#);
        assert!(bad_key.is_err(), "CRLF api_key must be rejected");

        let blank_key = serde_json::from_str::<GmiConfig>(r#"{"api_key":"   "}"#);
        assert!(blank_key.is_err(), "blank api_key must be rejected");

        // Omitting api_key succeeds for persisted config, then with_api_key re-arms it.
        let cfg: GmiConfig = serde_json::from_str(
            r#"{"base_url":"https://api.gmi-serving.com/v1/","organization_id":"org-7"}"#,
        )
        .expect("valid persisted config deserializes");
        assert_eq!(cfg.base_url(), "https://api.gmi-serving.com/v1");
        assert!(cfg.ensure_api_key().is_err());

        let armed = cfg.with_api_key("fresh-key").expect("re-arms config");
        assert_eq!(armed.api_key().expose(), "fresh-key");
        assert_eq!(armed.ensure_api_key().expect("key present"), "fresh-key");
    }

    #[test]
    fn url_validation_rejects_query_fragment_and_redacts_userinfo() {
        let query_err = GmiConfig::new("k-1")
            .unwrap()
            .with_base_url("https://api.gmi-serving.com/v1?tenant=1")
            .unwrap_err();
        assert!(matches!(
            query_err,
            GmiConfigError::InvalidUrl {
                field: "base_url",
                ..
            }
        ));

        let frag_err = GmiConfig::new("k-1")
            .unwrap()
            .with_router_base_url("https://console.gmicloud.ai/api/v1#section")
            .unwrap_err();
        assert!(matches!(
            frag_err,
            GmiConfigError::InvalidUrl {
                field: "router_base_url",
                ..
            }
        ));

        let secret_pass = "super-secret-url-password";
        let cred_err = GmiConfig::new("k-1")
            .unwrap()
            .with_base_url(format!(
                "https://alice:{secret_pass}@api.gmi-serving.com/v1"
            ))
            .unwrap_err();
        assert!(matches!(
            cred_err,
            GmiConfigError::InvalidUrl {
                field: "base_url",
                ..
            }
        ));
        assert!(
            !cred_err.to_string().contains(secret_pass),
            "InvalidUrl error leaked password: {cred_err}"
        );
    }

    #[test]
    fn api_key_validation_rejects_crlf_and_non_ascii_without_leaking_key() {
        let crlf_secret = "secret-line1\r\nX-Evil: 1";
        let err = GmiConfig::new(crlf_secret).unwrap_err();
        assert!(matches!(err, GmiConfigError::InvalidApiKey(_)));
        assert!(!err.to_string().contains("secret-line1"));

        let unicode_secret = "secret-key-π";
        let err = GmiConfig::new(unicode_secret).unwrap_err();
        assert!(matches!(err, GmiConfigError::InvalidApiKey(_)));
        assert!(!err.to_string().contains(unicode_secret));
    }

    #[test]
    fn apply_headers_marks_authorization_sensitive_and_redacts_debug() {
        let sentinel = "gmi-header-secret-sentinel-98765";
        let cfg = GmiConfig::new(sentinel)
            .unwrap()
            .with_organization_id("org-sensitive")
            .unwrap();
        let req = cfg
            .apply_headers(http::Request::get("https://api.gmi-serving.com/v1/models"))
            .unwrap()
            .body(())
            .unwrap();

        let auth = req
            .headers()
            .get(http::header::AUTHORIZATION)
            .expect("Authorization header must be present");
        assert_eq!(
            auth,
            &HeaderValue::from_str(&format!("Bearer {sentinel}")).unwrap()
        );
        assert!(
            auth.is_sensitive(),
            "Authorization header must be marked sensitive"
        );
        assert_eq!(
            req.headers().get(ORGANIZATION_ID_HEADER_NAME),
            Some(&HeaderValue::from_static("org-sensitive"))
        );

        let headers_debug = format!("{:?}", req.headers());
        let request_debug = format!("{req:?}");
        assert!(
            !headers_debug.contains(sentinel),
            "HeaderMap Debug leaked API key: {headers_debug}"
        );
        assert!(
            !request_debug.contains(sentinel),
            "http::Request Debug leaked API key: {request_debug}"
        );
    }
}
