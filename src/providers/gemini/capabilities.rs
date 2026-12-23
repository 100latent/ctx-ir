//! What Gemini models support for caching and reasoning.

use crate::l0::ProviderTarget;
use crate::profile::{TargetCapabilities, ThinkingMode};
use crate::reasoning::ReasoningEffort;

/// Defaults for `model`, a lowercased model ID.
pub(crate) fn capabilities(model: &str) -> TargetCapabilities {
    TargetCapabilities {
        provider: ProviderTarget::Gemini,
        max_cache_breakpoints: 0,
        reserved_tail_breakpoints: 0,
        cache_lookback_blocks: 0,
        min_cacheable_tokens: if model.contains("2.5") || model.contains("2-5") {
            2_048
        } else {
            4_096
        },
        cache_key_param: false,
        replays_reasoning: false,
        thinking: ThinkingMode::GenerationConfig,
        effort_levels: effort_levels(model),
        // Gemini 3 and later always think, and so does 2.5 Pro.
        can_disable_reasoning: takes_budget_only(model) && !model.contains("pro"),
    }
}

/// Gemini 2.5 and earlier take a thinking budget and no level.
fn takes_budget_only(model: &str) -> bool {
    model.contains("gemini-2") || model.contains("gemini-1")
}

/// Thinking levels by model (checked 2026-12-23).
fn effort_levels(model: &str) -> Vec<ReasoningEffort> {
    use ReasoningEffort::{High, Low, Medium, Minimal};
    if takes_budget_only(model) {
        vec![]
    } else if model.contains("gemini-3-pro") {
        vec![Low, High]
    } else if model.contains("flash") && !model.contains("3.8") {
        vec![Minimal, Low, Medium, High]
    } else {
        vec![Low, Medium, High]
    }
}
