//! What OpenAI models support for caching and reasoning.

use crate::l0::ProviderTarget;
use crate::profile::{TargetCapabilities, ThinkingMode};
use crate::reasoning::ReasoningEffort;

/// Defaults for `provider` (`OpenAI` or `OpenAiResponses`) and `model`, a lowercased model
/// ID. Models behind an OpenAI-compatible server get the defaults of current OpenAI models.
pub(crate) fn capabilities(provider: ProviderTarget, model: &str) -> TargetCapabilities {
    TargetCapabilities {
        provider,
        max_cache_breakpoints: 0,
        reserved_tail_breakpoints: 0,
        cache_lookback_blocks: 0,
        min_cacheable_tokens: 1_024,
        cache_key_param: true,
        // Chat Completions has no field to return reasoning in.
        replays_reasoning: provider == ProviderTarget::OpenAiResponses,
        thinking: ThinkingMode::Effort,
        effort_levels: effort_levels(provider, model),
        can_disable_reasoning: !always_reasons(model),
        use_max_tokens_field: false,
        omit_false_tool_strict: false,
        omit_model_field: false,
        anthropic_version_body: None,
    }
}

/// The model name after any gateway prefix (`openai/gpt-5`).
fn base_name(model: &str) -> &str {
    model.rsplit('/').next().unwrap_or(model)
}

/// Matches `prefix` at the start of `model` followed by end-of-string or a delimiter.
fn matches_prefix(model: &str, prefix: &str) -> bool {
    model.strip_prefix(prefix).is_some_and(|rest| {
        rest.is_empty() || matches!(rest.as_bytes()[0], b'-' | b'.' | b':' | b'@')
    })
}

fn is_o_series(model: &str) -> bool {
    ["o1", "o3", "o4"].iter().any(|p| matches_prefix(model, p))
}

/// GPT-5 itself (`gpt-5`, `gpt-5-mini`), not a later point release such as `gpt-5.4`
/// or a `-chat` variant.
fn is_first_gpt_5(model: &str) -> bool {
    (model == "gpt-5" || model.starts_with("gpt-5-")) && !model.contains("-chat")
}

/// Effort levels by model (checked 2026-12-23). Chat Completions rejects `max`.
fn effort_levels(provider: ProviderTarget, model: &str) -> Vec<ReasoningEffort> {
    use ReasoningEffort::{High, Low, Max, Medium, Minimal, XHigh};
    let model = base_name(model);
    if is_o_series(model) {
        vec![Low, Medium, High]
    } else if is_first_gpt_5(model) {
        vec![Minimal, Low, Medium, High]
    } else if provider == ProviderTarget::OpenAiResponses && matches_prefix(model, "gpt-6") {
        vec![Low, Medium, High, XHigh, Max]
    } else {
        vec![Low, Medium, High, XHigh]
    }
}

/// Models that reject effort `none` (checked 2026-12-23).
fn always_reasons(model: &str) -> bool {
    let model = base_name(model);
    if model.contains("-chat") {
        return false;
    }
    is_o_series(model)
        || is_first_gpt_5(model)
        || ["gpt-6-astra", "gpt-6.1", "gpt-6.2", "gpt-6.3"]
            .iter()
            .any(|p| matches_prefix(model, p))
}
