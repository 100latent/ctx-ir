//! How much a model reasons before it answers.
//!
//! Providers have moved from token budgets to effort levels, and models differ in which
//! levels they take and whether reasoning can be turned off. [`Reasoning`] says what the
//! caller wants; the target's [`TargetCapabilities`] decide how that reaches the wire:
//!
//! | Setting | Anthropic | OpenAI | Gemini |
//! |---|---|---|---|
//! | `ProviderDefault` | nothing sent | nothing sent | nothing sent |
//! | `Off` | `thinking: disabled` | effort `none` | `thinkingBudget: 0` |
//! | `Effort` | `output_config.effort` with adaptive thinking | `reasoning_effort` or `reasoning.effort` | `thinkingLevel` |
//! | `Budget` | `budget_tokens`, or adaptive thinking on Claude 4.6+ | the nearest of `low`, `medium`, `high` | `thinkingBudget` |
//!
//! A model that cannot turn reasoning off refuses `Off` with
//! [`L3Error::UnsupportedReasoning`](crate::l3::L3Error::UnsupportedReasoning) rather
//! than reasoning anyway. An effort level the model lacks is rounded down to the closest
//! one it has, or up to its lowest. A model without levels gets a token budget instead.
//!
//! Every provider counts reasoning against the request's output limit, so
//! [`TargetModelSpec::reasoning_reserve`](crate::l0::TargetModelSpec::reasoning_reserve)
//! tokens are added to that limit and taken out of the input budget. Nothing is reserved
//! under `ProviderDefault`: many current models still reason then, so leave room for it in
//! `output_headroom` or choose a level.

use crate::profile::TargetCapabilities;
use serde::{Deserialize, Deserializer, Serialize};

/// What the caller asks of the model's reasoning. See the [module docs](self).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Reasoning {
    /// Send no setting, so the provider's default for the model applies.
    #[default]
    ProviderDefault,
    /// No reasoning. Refused for a model that always reasons.
    Off,
    /// An effort level.
    Effort(ReasoningEffort),
    /// A token budget. Zero means [`Reasoning::ProviderDefault`].
    Budget(u32),
}

impl Reasoning {
    /// True for [`Reasoning::ProviderDefault`] and a zero budget.
    pub fn is_provider_default(&self) -> bool {
        matches!(self, Self::ProviderDefault | Self::Budget(0))
    }
}

/// How hard a model reasons, from least to most.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ReasoningEffort {
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl ReasoningEffort {
    /// Output tokens set aside for reasoning at this level. These are starting points, not
    /// provider limits: raise `output_headroom` when answers are cut off.
    pub fn reserved_tokens(self) -> u32 {
        match self {
            Self::Minimal => 1_024,
            Self::Low => 2_048,
            Self::Medium => 8_192,
            Self::High => 24_576,
            Self::XHigh => 49_152,
            Self::Max => 65_536,
        }
    }

    /// The name every provider uses for the level.
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }
}

/// A [`Reasoning`] setting fitted to what one model supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReasoningPlan {
    ProviderDefault,
    Off,
    Effort(ReasoningEffort),
    Budget(u32),
}

impl ReasoningPlan {
    pub(crate) fn new(reasoning: Reasoning, caps: &TargetCapabilities) -> Self {
        match reasoning {
            Reasoning::ProviderDefault | Reasoning::Budget(0) => Self::ProviderDefault,
            Reasoning::Off => Self::Off,
            Reasoning::Budget(tokens) => Self::Budget(tokens),
            Reasoning::Effort(want) => {
                let levels = &caps.effort_levels;
                let below = levels.iter().copied().filter(|l| *l <= want).max();
                match below.or_else(|| levels.iter().copied().min()) {
                    Some(level) => Self::Effort(level),
                    // Models that take only a budget also cap it near this level.
                    None => Self::Budget(want.min(ReasoningEffort::High).reserved_tokens()),
                }
            }
        }
    }

    /// Tokens to add to the output limit.
    pub(crate) fn reserve(self) -> u32 {
        match self {
            Self::ProviderDefault | Self::Off => 0,
            Self::Effort(level) => level.reserved_tokens(),
            Self::Budget(tokens) => tokens,
        }
    }
}

/// Reads a [`Reasoning`], or the token count stored under `thinking_budget` before this
/// setting replaced it.
pub(crate) fn deserialize_reasoning<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Reasoning, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Stored {
        Tokens(u32),
        Setting(Reasoning),
    }
    Ok(match Stored::deserialize(deserializer)? {
        Stored::Tokens(0) => Reasoning::ProviderDefault,
        Stored::Tokens(tokens) => Reasoning::Budget(tokens),
        Stored::Setting(setting) => setting,
    })
}
