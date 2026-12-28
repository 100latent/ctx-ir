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
        replays_reasoning: true,
        thinking: ThinkingMode::GenerationConfig,
        effort_levels: effort_levels(model),
        // Gemini 3 and later always think, and so does 2.5 Pro. Strip any Vertex resource
        // path (`projects/.../models/...`) so "projects" does not falsely match "pro".
        can_disable_reasoning: takes_budget_only(model) && !base_name(model).contains("pro"),
        use_max_tokens_field: false,
        omit_false_tool_strict: false,
        omit_model_field: false,
        anthropic_version_body: None,
    }
}

/// Strips any Vertex AI resource path prefix (`projects/.../locations/.../models/`).
fn base_name(model: &str) -> &str {
    model.rsplit('/').next().unwrap_or(model)
}

/// Gemini 2.5 and earlier take a thinking budget and no level.
fn takes_budget_only(model: &str) -> bool {
    let model = base_name(model);
    model.contains("gemini-2") || model.contains("gemini-1")
}

/// Thinking levels by model (checked 2026-12-23).
fn effort_levels(model: &str) -> Vec<ReasoningEffort> {
    use ReasoningEffort::{High, Low, Medium, Minimal};
    let model = base_name(model);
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
