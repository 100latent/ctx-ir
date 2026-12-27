//! Target capability profiles and context profiles.
//!
//! A [`TargetCapabilities`] says what a provider and model support for caching and
//! reasoning: how many explicit cache breakpoints, how far a cache lookup looks back,
//! the shortest prompt that is cached at all, whether the request takes a cache routing
//! key, and how extended thinking is requested. [`TargetCapabilities::for_target`]
//! fills it in from the target model; every field is public so a caller can change a
//! value and set the result as [`TargetModelSpec::capabilities`], which lowering uses in
//! place of the defaults.
//!
//! A [`ContextProfile`] says how the six layout zones group into cache segments and in
//! which order those segments get breakpoints. The zone order itself is fixed: trusted
//! content comes first (Zones 0-3), then data (Zone 4), then history (Zone 5), because
//! that order is what keeps retrieved text out of the system prompt. A profile chooses
//! only where the cacheable prefix is cut and which part of it identifies a cache
//! group. [`crate::cache::plan_cache`] turns a profile and a capability profile into
//! breakpoints and a reuse key.

use crate::l0::{ProviderTarget, TargetModelSpec};
use crate::l1::CompileError;
use serde::{Deserialize, Serialize};

/// How a target takes extended thinking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ThinkingMode {
    /// A fixed `budget_tokens` (Anthropic models before Claude 4.6).
    Budgeted,
    /// `{"type": "adaptive"}`; the budget only reserves output room (Claude 4.6+).
    Adaptive,
    /// A reasoning-effort level derived from the budget (OpenAI).
    Effort,
    /// A thinking budget in the generation config (Gemini).
    GenerationConfig,
}

/// What a provider and model support, as far as context layout is concerned.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TargetCapabilities {
    pub provider: ProviderTarget,
    /// Explicit cache breakpoints allowed per request (0 when caching is implicit).
    pub max_cache_breakpoints: u8,
    /// Breakpoints held back for the rolling history breakpoint.
    pub reserved_tail_breakpoints: u8,
    /// Blocks a cache lookup walks back from a breakpoint.
    pub cache_lookback_blocks: u16,
    /// Shortest prompt the provider caches; shorter prompts run uncached, silently.
    pub min_cacheable_tokens: u32,
    /// The request takes a cache routing key (`prompt_cache_key`).
    pub cache_key_param: bool,
    /// Signed reasoning from earlier turns is replayed to this provider.
    pub replays_reasoning: bool,
    pub thinking: ThinkingMode,
    /// Reasoning effort levels the model takes. Empty when it takes only a token budget.
    #[serde(default)]
    pub effort_levels: Vec<crate::reasoning::ReasoningEffort>,
    /// Reasoning can be turned off.
    #[serde(default = "enabled")]
    pub can_disable_reasoning: bool,
}

fn enabled() -> bool {
    true
}

impl TargetCapabilities {
    /// Defaults for `target`, from the providers' published limits (checked 2026-12-04).
    /// Unknown model IDs get the provider's most common value.
    pub fn for_target(target: &TargetModelSpec) -> Self {
        crate::providers::capabilities(target)
    }

    /// Breakpoints available for the static prefix.
    pub fn static_breakpoints(&self) -> usize {
        usize::from(
            self.max_cache_breakpoints
                .saturating_sub(self.reserved_tail_breakpoints),
        )
    }
}

/// One cache segment: a run of consecutive zones that is cached, or not, as a unit.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CacheSegment {
    pub name: String,
    pub first_zone: u8,
    pub last_zone: u8,
    /// Order in which segments get the available breakpoints (1 first). `None` never
    /// gets a static breakpoint.
    pub breakpoint_rank: Option<u8>,
    /// Part of the cache group's identity: the reuse key is derived from the stable
    /// segments, so requests that differ only in later segments share a key.
    pub stable: bool,
}

/// Prompt-cache TTL / retention policy for providers that support extended durations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CacheTtl {
    #[default]
    Default,
    /// Anthropic extended 1-hour ephemeral cache (`"ttl": "1h"`).
    Anthropic1h,
    /// OpenAI extended 24-hour prompt cache retention (`"prompt_cache_retention": "24h"`).
    OpenAi24h,
}

impl CacheTtl {
    pub fn is_default(&self) -> bool {
        *self == Self::Default
    }
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// How the six layout zones group into cache segments.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ContextProfile {
    pub name: String,
    pub segments: Vec<CacheSegment>,
    /// When true, Zone 0 tools are canonically sorted by `tool.name` so registration
    /// order (e.g. across MCP servers) never breaks the prompt cache.
    #[serde(default, skip_serializing_if = "is_false")]
    pub sort_tools: bool,
    /// Extended prompt-cache TTL/retention where the provider supports it.
    #[serde(default, skip_serializing_if = "CacheTtl::is_default")]
    pub cache_ttl: CacheTtl,
}

impl Default for ContextProfile {
    fn default() -> Self {
        Self::standard()
    }
}

impl CacheSegment {
    /// Zones `first_zone` to `last_zone`, without a breakpoint and not stable.
    pub fn new(name: impl Into<String>, first_zone: u8, last_zone: u8) -> Self {
        Self {
            name: name.into(),
            first_zone,
            last_zone,
            breakpoint_rank: None,
            stable: false,
        }
    }
}

fn seg(name: &str, first: u8, last: u8, rank: Option<u8>, stable: bool) -> CacheSegment {
    CacheSegment {
        breakpoint_rank: rank,
        stable,
        ..CacheSegment::new(name, first, last)
    }
}

impl ContextProfile {
    /// A profile of your own; [`ContextProfile::validate`] says what the segments must meet.
    pub fn new(name: impl Into<String>, segments: Vec<CacheSegment>) -> Self {
        Self {
            name: name.into(),
            segments,
            sort_tools: false,
            cache_ttl: CacheTtl::Default,
        }
    }

    /// Sets canonical alphabetical sorting for Zone 0 tool definitions.
    pub fn with_sort_tools(mut self, on: bool) -> Self {
        self.sort_tools = on;
        self
    }

    /// Sets the extended prompt-cache TTL/retention directive.
    pub fn with_cache_ttl(mut self, ttl: CacheTtl) -> Self {
        self.cache_ttl = ttl;
        self
    }

    /// Standard segment layout with canonical Zone 0 tool sorting for MCP stability.
    pub fn mcp_stable() -> Self {
        Self::standard().with_sort_tools(true)
    }

    /// The default: breakpoints at the end of the system prompt (facts when present,
    /// otherwise instructions), then the end of the instructions (so a facts change
    /// keeps them cached), then the end of the data zone, then the tools. Tools and
    /// instructions identify the cache group.
    pub fn standard() -> Self {
        Self {
            name: "standard".into(),
            segments: vec![
                seg("tools", 0, 0, Some(4), true),
                seg("instructions", 1, 2, Some(2), true),
                seg("facts", 3, 3, Some(1), false),
                seg("data", 4, 4, Some(3), false),
                seg("history", 5, 5, None, false),
            ],
            sort_tools: false,
            cache_ttl: CacheTtl::Default,
        }
    }

    /// A two-segment baseline: the whole prefix is one cache segment and identifies
    /// the cache group. Useful to measure what the finer segments buy.
    pub fn two_segment() -> Self {
        Self {
            name: "two-segment".into(),
            segments: vec![
                seg("prefix", 0, 4, Some(1), true),
                seg("history", 5, 5, None, false),
            ],
            sort_tools: false,
            cache_ttl: CacheTtl::Default,
        }
    }

    /// True for [`ContextProfile::standard`]; such a profile is left out of serialized
    /// inputs and layouts, so their digests are unchanged from before profiles existed.
    pub fn is_standard(&self) -> bool {
        *self == Self::standard()
    }

    /// Checks the segments cover Zones 0-5 in order without gaps or overlap, history
    /// (Zone 5) takes no static breakpoint and is not stable, ranks are distinct, and
    /// the stable segments form a prefix starting at Zone 0.
    pub fn validate(&self) -> Result<(), CompileError> {
        let bad = |why: &str| {
            Err(CompileError::InconsistentState(format!(
                "context profile '{}': {why}",
                self.name
            )))
        };
        let mut next = 0u8;
        let mut ranks = std::collections::BTreeSet::new();
        let mut stable_open = true;
        for s in &self.segments {
            if s.first_zone != next || s.last_zone < s.first_zone || s.last_zone > 5 {
                return bad("segments must cover zones 0-5 in order");
            }
            if s.last_zone == 5 && (s.breakpoint_rank.is_some() || s.stable) {
                return bad("the history segment cannot take a static breakpoint or be stable");
            }
            if let Some(r) = s.breakpoint_rank {
                if !ranks.insert(r) {
                    return bad("breakpoint ranks must be distinct");
                }
            }
            if s.stable && !stable_open {
                return bad("stable segments must form a prefix from zone 0");
            }
            stable_open &= s.stable;
            next = s.last_zone + 1;
        }
        if next != 6 {
            return bad("segments must cover zones 0-5");
        }
        Ok(())
    }
}
