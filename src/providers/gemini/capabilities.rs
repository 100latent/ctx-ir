//! What Gemini models support for caching and reasoning.

use crate::l0::ProviderTarget;
use crate::profile::{TargetCapabilities, ThinkingMode};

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
    }
}
