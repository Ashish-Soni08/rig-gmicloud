//! Typed GMI Cloud provider extension options and reply extras for Rig.
//!
//! Attach GMI-specific request options to any [`rig_core::completion::CompletionRequest`]
//! with `.provider_option(GmiOptions::new()...)`, and extract GMI Router routing metadata
//! from any [`rig_core::completion::CompletionResponse`] with `response.extras::<GmiExt>()`.

use rig_core::completion::{ExtensionOptions, ProviderExtension, ReplyExtras};
use rig_core::message::Api;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use crate::PROVIDER_NAME;

/// Deserialize a JSON value that may be `null` into `T::default()`.
pub(crate) fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

/// Rig [`ProviderExtension`] marker for GMI Cloud (`"gmicloud"`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GmiExt;

impl ProviderExtension for GmiExt {
    const PROVIDER: &'static str = PROVIDER_NAME;
    type Options = GmiOptions;
    type Extras = GmiExtras;
}

/// Optimization objective for GMI Router (`/autoroute`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RouterMode {
    /// Prioritize lower inference cost.
    Cost,
    /// Balance latency, cost, and quality (GMI Router default).
    #[default]
    Balanced,
    /// Prioritize highest response quality.
    Quality,
}

impl RouterMode {
    /// Wire string representation expected by GMI Router (`"cost"`, `"balanced"`, `"quality"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cost => "cost",
            Self::Balanced => "balanced",
            Self::Quality => "quality",
        }
    }
}

impl std::fmt::Display for RouterMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Behavior when a GMI Cloud inference request exceeds the model's context window.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ContextLengthExceededBehavior {
    /// Truncate older context to fit the model window (GMI server default).
    Truncate,
    /// Return an error instead of truncating the prompt.
    Error,
}

/// Reasoning effort level supported by GMI Cloud reasoning models.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    /// Disable reasoning on models that accept `"none"`.
    None,
    /// Minimal reasoning token budget.
    Minimal,
    /// Lower reasoning token budget.
    Low,
    /// Moderate reasoning token budget.
    Medium,
    /// Higher reasoning token budget.
    High,
    /// Extra-high reasoning token budget.
    XHigh,
    /// Maximum reasoning token budget.
    Max,
}

/// Structured GMI Cloud `reasoning` request object (`{ enabled, effort? }`).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GmiReasoning {
    /// Whether model reasoning is enabled.
    pub enabled: bool,
    /// Optional reasoning effort level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffort>,
}

impl GmiReasoning {
    /// Enable reasoning without specifying an explicit effort tier.
    pub const fn enabled() -> Self {
        Self {
            enabled: true,
            effort: None,
        }
    }

    /// Disable reasoning explicitly.
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            effort: None,
        }
    }

    /// Set the reasoning effort level.
    pub const fn with_effort(mut self, effort: ReasoningEffort) -> Self {
        self.effort = Some(effort);
        self
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct GmiChatOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    ignore_eos: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    context_length_exceeded_behavior: Option<ContextLengthExceededBehavior>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<ReasoningEffort>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reasoning: Option<GmiReasoning>,
}

impl GmiChatOptions {
    fn is_empty(&self) -> bool {
        self.top_k.is_none()
            && self.ignore_eos.is_none()
            && self.context_length_exceeded_behavior.is_none()
            && self.reasoning_effort.is_none()
            && self.reasoning.is_none()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
struct GmiRouterOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mode: Option<RouterMode>,
}

impl GmiRouterOptions {
    fn is_empty(&self) -> bool {
        self.mode.is_none()
    }
}

/// Typed request options for GMI Cloud Inference and GMI Router.
///
/// Chat-only fields serialize under Rig's `"openai.chat"` route section and
/// router-only fields serialize under `"gmicloud.router"`, so each wire reads
/// only its own route's options — including after [`rig_core::completion::CompletionRequest`]
/// serialization round-trips.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GmiOptions {
    #[serde(
        rename = "openai.chat",
        default,
        skip_serializing_if = "GmiChatOptions::is_empty"
    )]
    chat: GmiChatOptions,
    #[serde(
        rename = "gmicloud.router",
        default,
        skip_serializing_if = "GmiRouterOptions::is_empty"
    )]
    router: GmiRouterOptions,
}

impl GmiOptions {
    /// Create an empty set of GMI Cloud options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set `top_k` sampling on GMI Inference requests (`openai.chat` route).
    pub fn top_k(mut self, top_k: u32) -> Self {
        self.chat.top_k = Some(top_k);
        self
    }

    /// Set `ignore_eos` on GMI Inference requests (`openai.chat` route).
    pub fn ignore_eos(mut self, ignore_eos: bool) -> Self {
        self.chat.ignore_eos = Some(ignore_eos);
        self
    }

    /// Set `context_length_exceeded_behavior` (`"truncate"` or `"error"`) on GMI Inference requests (`openai.chat` route).
    pub fn context_length_exceeded_behavior(
        mut self,
        behavior: ContextLengthExceededBehavior,
    ) -> Self {
        self.chat.context_length_exceeded_behavior = Some(behavior);
        self
    }

    /// Set `reasoning_effort` on GMI Inference requests (`openai.chat` route).
    pub fn reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.chat.reasoning_effort = Some(effort);
        self
    }

    /// Set structured `reasoning: { enabled, effort? }` on GMI Inference requests (`openai.chat` route).
    pub fn reasoning(mut self, reasoning: GmiReasoning) -> Self {
        self.chat.reasoning = Some(reasoning);
        self
    }

    /// Override the GMI Router mode (`cost`, `balanced`, `quality`) for a single request (`gmicloud.router` route).
    pub fn router_mode(mut self, mode: RouterMode) -> Self {
        self.router.mode = Some(mode);
        self
    }
}

impl ExtensionOptions for GmiOptions {
    type Ext = GmiExt;
}

/// Model-selection metadata returned by GMI Router (`/autoroute`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutingMetadata {
    /// Upstream provider/model identifier selected by GMI Router.
    pub selected_model: String,
    /// Task classification inferred by the router, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_type: Option<String>,
    /// Optimization mode used for routing, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selected_mode: Option<RouterMode>,
    /// Ordered fallback models configured for pre-first-token failover.
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub fallback_models: Vec<String>,
    /// Unique recommendation identifier for the routed decision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommendation_id: Option<String>,
}

/// Typed GMI Cloud reply extras extracted via `response.extras::<GmiExt>()`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GmiExtras {
    /// Routing metadata populated for both unary and streamed GMI Router replies.
    pub routing_metadata: Option<RoutingMetadata>,
}

impl ReplyExtras for GmiExtras {
    fn from_reply(_api: &Api, raw: &Value) -> Result<Self, serde_json::Error> {
        let routing_metadata = match raw.pointer("/routing_metadata") {
            None | Some(Value::Null) => None,
            Some(value) => Some(serde_json::from_value(value.clone())?),
        };
        Ok(Self { routing_metadata })
    }
}
