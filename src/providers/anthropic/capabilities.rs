//! What Anthropic models support for caching and reasoning.

use crate::l0::ProviderTarget;
use crate::profile::{TargetCapabilities, ThinkingMode};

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
    }
}

/// Anthropic's minimum cacheable prompt length by model family.
fn anthropic_min_cacheable(model: &str) -> u32 {
    let has = |s: &str| model.contains(s);
    // Most specific first: "sonnet-5-5" before "sonnet-5", "opus-4-8" before "opus-4".
    if has("opus-4-5") || has("opus-4-6") || has("haiku-4-5") {
        4_096
    } else if has("opus-4-7") || has("mythos-preview") {
        2_048
    } else if has("sonnet-5-5")
        || has("haiku-5")
        || has("opus-5")
        || has("fable-5")
        || has("mythos-5")
    {
        512
    } else {
        // Sonnet 5, Opus 4.8, Sonnet 4.6, Opus 4.1, Opus 4, Sonnet 4, and unknown models.
        1_024
    }
}

/// Whether an Anthropic model ID predates adaptive thinking (Claude 4.5 and earlier), and
/// so still takes `thinking: {type: "enabled", budget_tokens}`. Accepts first-party IDs
/// (`claude-sonnet-4-5-20250929`, `claude-3-7-sonnet-latest`), Bedrock IDs with or without
/// a regional prefix (`us.anthropic.claude-3-5-sonnet-20240620-v1:0`), Vertex IDs
/// (`claude-opus-4@20250514`) and path-style IDs. Unrecognised IDs are treated as current
/// models (adaptive thinking).
pub(crate) fn anthropic_model_uses_budget_thinking(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    let mut id = lower.as_str();
    if let Some(pos) = id.rfind('/') {
        id = &id[pos + 1..];
    }
    if let Some(pos) = id.rfind("anthropic.") {
        id = &id[pos + "anthropic.".len()..];
    }
    let id = id.split(['@', ':']).next().unwrap_or(id);
    let Some(rest) = id.strip_prefix("claude-") else {
        return false;
    };
    let is_version =
        |t: &str| !t.is_empty() && t.len() <= 2 && t.bytes().all(|b| b.is_ascii_digit());
    let tokens: Vec<&str> = rest.split(['-', '.']).collect();
    let Some(first_num) = tokens.iter().position(|t| is_version(t)) else {
        return false;
    };
    let major: u32 = tokens[first_num].parse().unwrap_or(0);
    let minor: u32 = tokens
        .get(first_num + 1)
        .filter(|t| is_version(t))
        .and_then(|t| t.parse().ok())
        .unwrap_or(0);
    major < 4 || (major == 4 && minor < 6)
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
