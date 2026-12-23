//! What OpenAI models support for caching and reasoning.

use crate::l0::ProviderTarget;
use crate::profile::{TargetCapabilities, ThinkingMode};

/// Defaults for `provider` (`OpenAI` or `OpenAiResponses`); the same for every model.
pub(crate) fn capabilities(provider: ProviderTarget) -> TargetCapabilities {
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
    }
}
