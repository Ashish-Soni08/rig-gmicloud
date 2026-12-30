//! Typed GMI Cloud provider extension options and reply extras for Rig.
//!
//! Attach GMI-specific request options to any [`rig_core::completion::CompletionRequest`]
//! with `.provider_option(GmiOptions::new()...)`, and extract GMI Router routing metadata
//! from any [`rig_core::completion::CompletionResponse`] with `response.extras::<GmiExt>()`.

use rig_core::completion::{
    CompletionRequest, ExtensionOptions, ProviderExtension, ReplayTarget, ReplyExtras,
};
use rig_core::message::Api;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::PROVIDER_NAME;
use crate::router::ROUTER_API;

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
    /// Lower reasoning token budget.
    Low,
    /// Moderate reasoning token budget.
    Medium,
    /// Higher reasoning token budget.
    High,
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

/// Typed request options for GMI Cloud Inference and GMI Router.
///
/// Serializes under Rig's shared section (`"*"`) so both [`crate::GmiChat`]
/// and [`crate::GmiRouter`] read their applicable fields cleanly, while
/// route-incompatible fields are surfaced through Rig's `OnUnsupported` policy.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct GmiOptions {
    /// Fields serialized into the `"*"` shared provider-options section.
    #[serde(rename = "*")]
    pub shared: GmiSharedOptions,
}

/// Body fields supported by GMI Cloud provider options.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct GmiSharedOptions {
    /// Sample from the `k` most likely tokens (`1..=128` on GMI Inference).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// Ignore end-of-sequence tokens during generation (GMI Inference).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ignore_eos: Option<bool>,
    /// Behavior when prompt + completion exceeds context length (GMI Inference).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_length_exceeded_behavior: Option<ContextLengthExceededBehavior>,
    /// Reasoning effort string (GMI Inference).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Structured reasoning settings (`{ enabled, effort? }`) (GMI Inference).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<GmiReasoning>,
    /// Per-request routing mode override for GMI Router (`/autoroute`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<RouterMode>,
}

impl GmiOptions {
    /// Create an empty set of GMI Cloud options.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set `top_k` sampling on GMI Inference requests.
    pub fn top_k(mut self, top_k: u32) -> Self {
        self.shared.top_k = Some(top_k);
        self
    }

    /// Set `ignore_eos` on GMI Inference requests.
    pub fn ignore_eos(mut self, ignore_eos: bool) -> Self {
        self.shared.ignore_eos = Some(ignore_eos);
        self
    }

    /// Set `context_length_exceeded_behavior` (`"truncate"` or `"error"`) on GMI Inference requests.
    pub fn context_length_exceeded_behavior(
        mut self,
        behavior: ContextLengthExceededBehavior,
    ) -> Self {
        self.shared.context_length_exceeded_behavior = Some(behavior);
        self
    }

    /// Set `reasoning_effort` on GMI Inference requests.
    pub fn reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.shared.reasoning_effort = Some(effort);
        self
    }

    /// Set structured `reasoning: { enabled, effort? }` on GMI Inference requests.
    pub fn reasoning(mut self, reasoning: GmiReasoning) -> Self {
        self.shared.reasoning = Some(reasoning);
        self
    }

    /// Override the GMI Router mode (`cost`, `balanced`, `quality`) for a single request.
    ///
    /// Supported on [`crate::GmiRouter`]; reported as unsupported on [`crate::GmiChat`].
    pub fn router_mode(mut self, mode: RouterMode) -> Self {
        self.shared.mode = Some(mode);
        self
    }
}

impl ExtensionOptions for GmiOptions {
    type Ext = GmiExt;

    fn unsupported(
        &self,
        target: &dyn ReplayTarget,
        _request: &CompletionRequest,
    ) -> Vec<(&'static str, String)> {
        let mut refused = Vec::new();
        if target.api().as_str() == ROUTER_API {
            let reason = "GMI Router /autoroute only accepts messages, mode, and stream";
            if self.shared.top_k.is_some() {
                refused.push(("top_k", reason.to_owned()));
            }
            if self.shared.ignore_eos.is_some() {
                refused.push(("ignore_eos", reason.to_owned()));
            }
            if self.shared.context_length_exceeded_behavior.is_some() {
                refused.push(("context_length_exceeded_behavior", reason.to_owned()));
            }
            if self.shared.reasoning_effort.is_some() {
                refused.push(("reasoning_effort", reason.to_owned()));
            }
            if self.shared.reasoning.is_some() {
                refused.push(("reasoning", reason.to_owned()));
            }
        } else if self.shared.mode.is_some() {
            refused.push((
                "mode",
                "GMI Router `mode` is only supported on GmiRouter (/autoroute), not GmiChat"
                    .to_owned(),
            ));
        }
        refused
    }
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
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
