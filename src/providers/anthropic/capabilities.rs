//! What Anthropic models support for caching and reasoning.

use crate::l0::ProviderTarget;
use crate::profile::{TargetCapabilities, ThinkingMode};
use crate::reasoning::ReasoningEffort;

/// Defaults for `model`, a lowercased model ID.
pub(crate) fn capabilities(model: &str) -> TargetCapabilities {
    TargetCapabilities {
        provider: ProviderTarget::Anthropic,
        max_cache_breakpoints: 4,
        reserved_tail_breakpoints: 1,
        cache_lookback_blocks: 20,
        min_cacheable_tokens: anthropic_min_cacheable(model),
        cache_key_param: false,
        replays_reasoning: true,
        thinking: if anthropic_model_uses_budget_thinking(model) {
            ThinkingMode::Budgeted
        } else {
            ThinkingMode::Adaptive
        },
        effort_levels: effort_levels(model),
        can_disable_reasoning: !always_thinks(model),
        use_max_tokens_field: false,
        omit_false_tool_strict: false,
        omit_model_field: false,
        anthropic_version_body: None,
    }
}

/// Anthropic's minimum cacheable prompt length by model family.
fn anthropic_min_cacheable(model: &str) -> u32 {
    let family = anthropic_family(model);
    let version = anthropic_version(model);
    match (family, version) {
        (Some("opus"), Some((4, 5) | (4, 6))) | (Some("haiku"), Some((4, 5))) => 4_096,
        (Some("opus"), Some((4, 7))) => 2_048,
        (Some("mythos"), None)
            if normalize_anthropic_id(model)
                .split(['-', '.'])
                .any(|t| t == "preview") =>
        {
            2_048
        }
        (Some("sonnet"), Some(v)) if v >= (5, 5) => 512,
        (Some("haiku" | "opus" | "fable" | "mythos"), Some((major, _))) if major >= 5 => 512,
        _ => {
            // Sonnet 5, Opus 4.8, Sonnet 4.6, Opus 4.1, Opus 4, Sonnet 4, and unknown models.
            1_024
        }
    }
}

/// Normalizes an Anthropic model ID across first-party, Bedrock, Vertex, and path-style forms.
fn normalize_anthropic_id(model_id: &str) -> String {
    let lower = model_id.to_ascii_lowercase();
    let mut id = lower.as_str();
    if let Some(pos) = id.rfind('/') {
        id = &id[pos + 1..];
    }
    if let Some(pos) = id.rfind("anthropic.") {
        id = &id[pos + "anthropic.".len()..];
    }
    id.split(['@', ':']).next().unwrap_or(id).to_string()
}

/// Extracts the Claude family token (`opus`, `sonnet`, `haiku`, `fable`, `mythos`).
fn anthropic_family(model_id: &str) -> Option<&'static str> {
    let id = normalize_anthropic_id(model_id);
    let rest = id.strip_prefix("claude-")?;
    rest.split(['-', '.']).find_map(|t| match t {
        "opus" => Some("opus"),
        "sonnet" => Some("sonnet"),
        "haiku" => Some("haiku"),
        "fable" => Some("fable"),
        "mythos" => Some("mythos"),
        _ => None,
    })
}

/// Effort levels by model (checked 2026-12-23). Claude 4.5 and earlier get a token budget:
/// of those only Opus 4.5 takes effort at all, and it is deprecated.
fn effort_levels(model: &str) -> Vec<ReasoningEffort> {
    use ReasoningEffort::{High, Low, Max, Medium, XHigh};
    if anthropic_model_uses_budget_thinking(model) {
        vec![]
    } else if anthropic_version(model) == Some((4, 6)) || model.contains("mythos-preview") {
        vec![Low, Medium, High, Max]
    } else {
        vec![Low, Medium, High, XHigh, Max]
    }
}

/// Models that return a 400 for `thinking: {"type": "disabled"}` (checked 2026-12-23):
/// every Fable and Mythos, and Opus and Sonnet from 5.5.
fn always_thinks(model: &str) -> bool {
    let has = |s: &str| model.contains(s);
    has("fable")
        || has("mythos")
        || ((has("opus") || has("sonnet"))
            && anthropic_version(model).is_some_and(|version| version >= (5, 5)))
}

/// Whether an Anthropic model ID predates adaptive thinking (Claude 4.5 and earlier), and
/// so still takes `thinking: {type: "enabled", budget_tokens}`. Accepts first-party IDs
/// (`claude-sonnet-4-5-20250929`, `claude-3-7-sonnet-latest`), Bedrock IDs with or without
/// a regional prefix (`us.anthropic.claude-3-5-sonnet-20240620-v1:0`), Vertex IDs
/// (`claude-opus-4@20250514`) and path-style IDs. Unrecognised IDs are treated as current
/// models (adaptive thinking).
pub(crate) fn anthropic_model_uses_budget_thinking(model_id: &str) -> bool {
    anthropic_version(model_id).is_some_and(|version| version < (4, 6))
}

/// The `(major, minor)` version in an Anthropic model ID, in any of the forms
/// [`anthropic_model_uses_budget_thinking`] accepts.
fn anthropic_version(model_id: &str) -> Option<(u32, u32)> {
    let id = normalize_anthropic_id(model_id);
    let rest = id.strip_prefix("claude-")?;
    let is_version =
        |t: &str| !t.is_empty() && t.len() <= 2 && t.bytes().all(|b| b.is_ascii_digit());
    let tokens: Vec<&str> = rest.split(['-', '.']).collect();
    let first_num = tokens.iter().position(|t| is_version(t))?;
    let major: u32 = tokens[first_num].parse().unwrap_or(0);
    let minor: u32 = tokens
        .get(first_num + 1)
        .filter(|t| is_version(t))
        .and_then(|t| t.parse().ok())
        .unwrap_or(0);
    Some((major, minor))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anthropic_model_classifier_covers_platform_id_forms() {
        for id in [
            "claude-3-opus-20240229",
            "claude-3-7-sonnet-latest",
            "claude-sonnet-4-5-20250929",
            "claude-opus-4-20250514",
            "CLAUDE-HAIKU-4-5",
            "us.anthropic.claude-3-5-sonnet-20240620-v1:0",
            "apac.anthropic.claude-sonnet-4-20250514-v1:0",
            "claude-opus-4-1@20250805",
            "publishers/anthropic/models/claude-3-5-haiku",
            "claude-instant-1.2",
        ] {
            assert!(anthropic_model_uses_budget_thinking(id), "{id}");
        }
        for id in [
            "claude-sonnet-4-6",
            "claude-opus-5-5",
            "eu.anthropic.claude-opus-5-5-v1:0",
            "claude-fable-5-2",
            "my-custom-model",
        ] {
            assert!(!anthropic_model_uses_budget_thinking(id), "{id}");
        }
    }
}
