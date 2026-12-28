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
        min_cacheable_tokens: if gemini_version(model) == Some((2, 5)) {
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
        can_disable_reasoning: takes_budget_only(model) && !has_token(model, "pro"),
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

/// Parses the `(major, minor)` version following `gemini-` in the model's base name.
fn gemini_version(model: &str) -> Option<(u32, u32)> {
    let base = base_name(model);
    let (_, v) = base.rsplit_once("gemini-")?;
    let mut parts = v.split(['-', '.', '@', ':']);
    let major_str = parts.next()?;
    if major_str.is_empty() || !major_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let major = major_str.parse::<u32>().ok()?;
    let minor = parts
        .next()
        .filter(|s| !s.is_empty() && s.len() <= 2 && s.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    Some((major, minor))
}

fn has_token(model: &str, token: &str) -> bool {
    base_name(model)
        .split(['-', '.', '@', ':', '_'])
        .any(|t| t == token)
}

/// Gemini 2.5 and earlier take a thinking budget and no level.
fn takes_budget_only(model: &str) -> bool {
    gemini_version(model).is_some_and(|(major, _)| major < 3)
}

/// Thinking levels by model (checked 2026-12-23).
fn effort_levels(model: &str) -> Vec<ReasoningEffort> {
    use ReasoningEffort::{High, Low, Medium, Minimal};
    let model = base_name(model);
    if takes_budget_only(model) {
        vec![]
    } else if gemini_version(model) == Some((3, 0)) && has_token(model, "pro") {
        vec![Low, High]
    } else if has_token(model, "flash") && gemini_version(model) != Some((3, 8)) {
        vec![Minimal, Low, Medium, High]
    } else {
        vec![Low, Medium, High]
    }
}
