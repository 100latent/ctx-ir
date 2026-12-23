//! Provider-specific code, one module per provider.
//!
//! | File | Holds |
//! | --- | --- |
//! | `<provider>/capabilities.rs` | Caching and reasoning defaults by model ID |
//! | `<provider>/lower.rs` | `L2Layout` to request bytes |
//! | `<provider>/validate.rs` | Checks on the finished request body |
//! | `<provider>/import.rs` | Stored conversation JSON to L0 history (Anthropic, OpenAI Chat) |
//! | `<provider>/response.rs` | Response bodies and stream events to reply parts |
//!
//! Code that several providers use goes in [`wire`] (lowering) or
//! [`check`] (validation).
//!
//! The functions below are the only place that picks a provider module from a
//! [`ProviderTarget`]. This module is private: the public paths are [`crate::l3`],
//! [`crate::profile`], [`crate::import`] and [`crate::response`].

pub(crate) mod anthropic;
pub(crate) mod check;
pub(crate) mod gemini;
pub(crate) mod openai;
pub(crate) mod wire;

use crate::l0::{ProviderTarget, TargetModelSpec};
use crate::l2::L2Layout;
use crate::l3::{L3Error, L3WireArtifact};
use crate::profile::TargetCapabilities;
use crate::response::{Reply, ResponseError};
use openai::OpenAiWireMode;

/// Default capabilities for `target`.
pub(crate) fn capabilities(target: &TargetModelSpec) -> TargetCapabilities {
    let model = target.model_id.to_ascii_lowercase();
    match target.provider {
        ProviderTarget::Anthropic => anthropic::capabilities(&model),
        ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses => {
            openai::capabilities(target.provider, &model)
        }
        ProviderTarget::Gemini => gemini::capabilities(&model),
    }
}

/// Lowers a verified layout to its target provider's request.
pub(crate) fn lower(layout: &L2Layout) -> Result<L3WireArtifact, L3Error> {
    match layout.target_model.provider {
        ProviderTarget::Anthropic => anthropic::lower(layout),
        ProviderTarget::OpenAI => openai::lower(layout, OpenAiWireMode::ChatCompletions),
        ProviderTarget::OpenAiResponses => openai::lower(layout, OpenAiWireMode::Responses),
        ProviderTarget::Gemini => gemini::lower(layout),
    }
}

/// Checks the provider's limit on the request's size, where it has one.
pub(crate) fn validate_size(artifact: &L3WireArtifact) -> Result<(), L3Error> {
    match artifact.provider {
        ProviderTarget::Gemini => gemini::validate_size(artifact),
        ProviderTarget::Anthropic | ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses => {
            Ok(())
        }
    }
}

/// Checks a parsed request body against the provider's rules.
pub(crate) fn validate_body(
    provider: ProviderTarget,
    parsed: &serde_json::Value,
    reported_breakpoints: usize,
) -> Result<(), L3Error> {
    let obj = parsed
        .as_object()
        .ok_or_else(|| L3Error::ValidationFailed("top-level JSON must be an object".into()))?;
    match provider {
        ProviderTarget::Anthropic => anthropic::validate(obj, reported_breakpoints),
        ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses => openai::validate(provider, obj),
        ProviderTarget::Gemini => gemini::validate(obj),
    }
}

/// Parses a whole response body.
pub(crate) fn parse_response(
    provider: ProviderTarget,
    body: &serde_json::Value,
) -> Result<Reply, ResponseError> {
    match provider {
        ProviderTarget::Anthropic => anthropic::parse(body),
        ProviderTarget::OpenAI => openai::parse_chat(body),
        ProviderTarget::OpenAiResponses => openai::parse_responses(body),
        ProviderTarget::Gemini => gemini::parse(body),
    }
}
