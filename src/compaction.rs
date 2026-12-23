//! Compaction guidance: when to call [`compact_turns`](crate::l2::compact_turns), and
//! how many turns to pass it.
//!
//! [`compaction_advice`] reads a layout and answers both questions from the same token
//! counts [`append_delta`](crate::l2::append_delta) checks, so a loop can compact before
//! an append runs out of budget. It only reports: writing the summary and compacting stay
//! with the caller.
//!
//! ```rust
//! use ctx_ir::{
//!     builder::ContextBuilder,
//!     compaction::{compaction_advice, CompactionSettings, CompactionUrgency},
//!     compile_to_l2,
//!     l0::ProviderTarget,
//!     l1::FramingAwareOracle,
//! };
//!
//! let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
//! let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
//!     .tenant("acme")
//!     .execution("run-1")
//!     .system("sys", "You are a support agent.")
//!     .user("Where is order 7?")
//!     .build()?;
//! let layout = compile_to_l2(&input, &oracle)?;
//!
//! // `oracle.measure_turn(&turn)` gives the last-but-one argument for a turn you hold.
//! let advice = compaction_advice(&layout, &CompactionSettings::default(), 500, &oracle)?;
//! assert_eq!(advice.urgency, CompactionUrgency::NotNeeded);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::ifc::{evaluate_ifc, project_atom, AtomClass, IfcDecision, RetentionClass};
use crate::l0::{
    ContentAtom, SecurityLabel, TargetModelSpec, TurnGroup, TurnPartNode, TurnPartRole,
};
use crate::l1::{CompileError, MeasureOracle};
use crate::l2::{L2Layout, TailEntry};
use crate::profile::{TargetCapabilities, ThinkingMode};
use serde::{Deserialize, Serialize};

/// Basis points in a whole.
const FULL_BP: u16 = 10_000;

/// Stand-in for the caller's summary ID, as long as an opaque handle.
const SUMMARY_ID_PLACEHOLDER: &str = "h-0123456789abcdef0123456789abcdef";

/// Allowance for a redacted summary, which holds up to three opaque handles. A handle's
/// token count depends on its random digits, by up to 10 tokens above the placeholder's.
const REDACTED_SUMMARY_MARGIN: u64 = 32;

/// When to compact and how far. Start from `Default` and change the public fields.
/// Shares are basis points (1/100 of a percent) of the layout's usable input budget.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CompactionSettings {
    /// Compaction is recommended once the layout plus the incoming content reaches this
    /// share. Default 8,000 (80%), which also leaves room for the final request to
    /// measure above its estimate.
    pub trigger_bp: u16,
    /// Compact enough to get down to this share. Default 5,000 (50%). Each compaction
    /// rewrites the history and so loses its prompt cache; a lower target compacts less
    /// often.
    pub target_bp: u16,
    /// Newest turns to leave as they are. Default 4, at least 1. When compaction is
    /// [`Required`](CompactionUrgency::Required) and keeping this many leaves too little
    /// room, only the newest turn is kept.
    pub keep_recent_turns: usize,
    /// Tokens to set aside for the summary text. Default 1,024.
    pub summary_tokens: u32,
    /// Over the trigger, compaction is only suggested if it frees at least this share.
    /// Default 500 (5%). Without it, a layout whose prefix alone is near the trigger
    /// would be told to compact on every turn. Ignored when compaction is required.
    pub min_saving_bp: u16,
}

impl Default for CompactionSettings {
    fn default() -> Self {
        Self {
            trigger_bp: 8_000,
            target_bp: 5_000,
            keep_recent_turns: 4,
            summary_tokens: 1_024,
            min_saving_bp: 500,
        }
    }
}

impl CompactionSettings {
    fn validate(&self) -> Result<(), CompileError> {
        let bad = |msg: &str| Err(CompileError::CompactionError(msg.into()));
        if self.trigger_bp > FULL_BP || self.target_bp >= self.trigger_bp {
            return bad("compaction settings need target_bp < trigger_bp <= 10000");
        }
        if self.min_saving_bp > FULL_BP {
            return bad("compaction settings need min_saving_bp <= 10000");
        }
        if self.keep_recent_turns == 0 {
            return bad("compaction settings need keep_recent_turns >= 1");
        }
        Ok(())
    }
}

/// Whether to compact now.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CompactionUrgency {
    /// Below the trigger.
    NotNeeded,
    /// At or over the trigger, but the incoming content still fits.
    Recommended,
    /// The incoming content does not fit: appending it would exceed the budget.
    Required,
}

/// What policy will do with the summary's text.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SummaryOutcome {
    /// The model will read the summary.
    Readable,
    /// The compacted turns carry web content and the policy allows irreversible actions,
    /// so the summary is replaced by a redacted stub: the model loses those turns.
    Redacted,
}

/// A compaction to carry out.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionPlan {
    /// The `compact_count` to pass to [`compact_turns`](crate::l2::compact_turns): this
    /// many of the oldest turns, with the state deltas between them.
    pub compact_count: usize,
    /// Tokens those turns and deltas use now.
    pub compacted_tokens: u32,
    /// The most tokens the summary text may use for `projected_tokens` to hold, from
    /// [`CompactionSettings::summary_tokens`].
    pub summary_max_tokens: u32,
    /// Layout size after compaction with a summary of that length, before the incoming
    /// content and any reconciled facts.
    pub projected_tokens: u32,
    /// The size after compaction plus the incoming content is within the target.
    pub reaches_target: bool,
    /// The incoming content fits after compaction. When false, compaction alone is not
    /// enough: shorten the incoming content or the summary, or raise the budget.
    pub makes_room: bool,
    /// What policy will do with the summary.
    pub summary: SummaryOutcome,
    /// The compacted turns include the latest one that opens with user text, usually the
    /// request being worked on, so the summary has to restate it. Expected in a long tool
    /// loop that answers a single message.
    pub covers_latest_user_turn: bool,
    /// Compacting removes thinking blocks from the kept turns, because this model refuses
    /// them once the history before them has changed (see
    /// [`compact_turns`](crate::l2::compact_turns)). Inside an open tool loop the model
    /// continues without that reasoning, so prefer to compact between user requests.
    pub drops_reasoning: bool,
}

/// The answer from [`compaction_advice`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionAdvice {
    pub urgency: CompactionUrgency,
    /// Tokens the layout may use.
    pub usable_input_budget: u32,
    /// Tokens the layout uses now.
    pub used_tokens: u32,
    /// The caller's figure for what is about to be appended.
    pub incoming_tokens: u32,
    /// What to compact. `None` when compaction is not needed, and also when it is but
    /// would not free enough to be worth doing.
    pub plan: Option<CompactionPlan>,
}

/// Reports whether `layout` should be compacted before `incoming_tokens` more are
/// appended, and how many turns to compact.
///
/// For a turn already in hand, `incoming_tokens` is
/// [`oracle.measure_turn(&turn)`](MeasureOracle::measure_turn); otherwise pass an
/// allowance for the next one, or 0. Use the oracle the layout was compiled with.
///
/// The count is the smallest that reaches the target. If that would make policy redact
/// the summary, a smaller count whose summary stays readable is used instead, provided it
/// is enough to get below the trigger (or, when compaction is required, to make room).
///
/// Only an existing layout is covered. A full compile drops old turns that exceed the
/// history share by itself and records them as omissions.
///
/// Errors only on invalid `settings`.
pub fn compaction_advice(
    layout: &L2Layout,
    settings: &CompactionSettings,
    incoming_tokens: u32,
    oracle: &dyn MeasureOracle,
) -> Result<CompactionAdvice, CompileError> {
    settings.validate()?;
    let entries = &layout.zone5_history_and_deltas().entries;
    let costs: Vec<u64> = entries.iter().map(|e| entry_tokens(e, oracle)).collect();
    let usable = u64::from(layout.usable_input_budget());
    let used = u64::from(layout.prefix_tokens_used()) + costs.iter().sum::<u64>();
    let incoming = u64::from(incoming_tokens);
    let share = |bp: u16| usable * u64::from(bp) / u64::from(FULL_BP);

    let urgency = if used + incoming > usable {
        CompactionUrgency::Required
    } else if used + incoming >= share(settings.trigger_bp) {
        CompactionUrgency::Recommended
    } else {
        CompactionUrgency::NotNeeded
    };
    let goal = Goal {
        used,
        incoming,
        target: share(settings.target_bp),
        // The most the layout and incoming content may use for a compaction to have
        // solved the problem that prompted it.
        enough: match urgency {
            CompactionUrgency::Required => usable,
            _ => share(settings.trigger_bp).saturating_sub(1),
        },
        min_saving: match urgency {
            CompactionUrgency::Required => 1,
            _ => share(settings.min_saving_bp).max(1),
        },
    };

    let plan = if urgency == CompactionUrgency::NotNeeded {
        None
    } else {
        let options = compaction_options(layout, &costs, used, settings.summary_tokens, oracle);
        let turns = layout.zone5_history_and_deltas().turn_count();
        let within = |keep: usize| {
            let max_count = turns.saturating_sub(keep);
            goal.choose(&options[..options.len().min(max_count)])
        };
        let mut chosen = within(settings.keep_recent_turns);
        if urgency == CompactionUrgency::Required
            && !chosen.is_some_and(|o| o.projected + incoming <= usable)
        {
            chosen = within(1);
        }
        let latest_user_turn = layout
            .zone5_history_and_deltas()
            .turns()
            .enumerate()
            .filter(|(_, t)| t.original_turn.starts_with_user())
            .map(|(idx, _)| idx)
            .last();
        chosen.map(|o| CompactionPlan {
            compact_count: o.count,
            compacted_tokens: clamp(o.compacted),
            summary_max_tokens: settings.summary_tokens,
            projected_tokens: clamp(o.projected),
            reaches_target: o.projected + incoming <= goal.target,
            makes_room: o.projected + incoming <= usable,
            summary: o.summary,
            covers_latest_user_turn: latest_user_turn.is_some_and(|idx| idx < o.count),
            drops_reasoning: o.dropped_reasoning > 0,
        })
    };

    Ok(CompactionAdvice {
        urgency,
        usable_input_budget: layout.usable_input_budget(),
        used_tokens: clamp(used),
        incoming_tokens,
        plan,
    })
}

/// The effect of compacting the first `count` turns.
#[derive(Clone, Copy)]
struct CompactionOption {
    count: usize,
    compacted: u64,
    projected: u64,
    /// Tokens of reasoning removed from the turns that are kept.
    dropped_reasoning: u64,
    summary: SummaryOutcome,
}

struct Goal {
    used: u64,
    incoming: u64,
    target: u64,
    enough: u64,
    min_saving: u64,
}

impl Goal {
    fn choose(&self, options: &[CompactionOption]) -> Option<CompactionOption> {
        let worthwhile = |o: &&CompactionOption| o.projected + self.min_saving <= self.used;
        let best = options
            .iter()
            .filter(worthwhile)
            .find(|o| o.projected + self.incoming <= self.target)
            .or_else(|| {
                options
                    .iter()
                    .filter(worthwhile)
                    .min_by_key(|o| o.projected)
            })?;
        if best.summary == SummaryOutcome::Readable {
            return Some(*best);
        }
        let readable = options
            .iter()
            .filter(worthwhile)
            .filter(|o| o.summary == SummaryOutcome::Readable)
            .filter(|o| o.projected + self.incoming <= self.enough)
            .min_by_key(|o| o.projected);
        Some(*readable.unwrap_or(best))
    }
}

/// Every compaction policy allows, by ascending count.
fn compaction_options(
    layout: &L2Layout,
    costs: &[u64],
    used: u64,
    summary_tokens: u32,
    oracle: &dyn MeasureOracle,
) -> Vec<CompactionOption> {
    let mut options = Vec::new();
    let mut label = SecurityLabel::bottom();
    let mut compacted = 0u64;
    let entries = &layout.zone5_history_and_deltas().entries;
    let drops = drops_reasoning(layout.target_model());
    let reasoning: Vec<u64> = entries
        .iter()
        .zip(costs)
        .map(|(entry, cost)| match entry {
            TailEntry::Turn(t) if drops => match without_reasoning(&t.original_turn) {
                None => 0,
                Some(turn) if turn.parts.is_empty() => *cost,
                Some(turn) => cost.saturating_sub(u64::from(oracle.measure_turn(&turn))),
            },
            _ => 0,
        })
        .collect();
    let mut kept_reasoning: u64 = reasoning.iter().sum();
    let notice = u64::from(crate::lineage::compaction_notice_tokens(layout, oracle));
    for ((entry, cost), reasoning) in entries.iter().zip(costs).zip(&reasoning) {
        compacted += cost;
        kept_reasoning -= reasoning;
        match entry {
            TailEntry::Delta(d) => {
                label = label.join(&d.label);
                continue;
            }
            TailEntry::Turn(t) => label = label.join(&t.aggregated_label),
        }
        // The verdict `compact_turns` will reach on the summary.
        let decision = evaluate_ifc(
            layout.policy(),
            &label,
            AtomClass::FreeText,
            RetentionClass::Required,
        );
        let (summary, extra_tokens) = match decision {
            IfcDecision::AdmitFull { .. } => (SummaryOutcome::Readable, u64::from(summary_tokens)),
            IfcDecision::AdmitRedactedProjection { .. } => {
                (SummaryOutcome::Redacted, REDACTED_SUMMARY_MARGIN)
            }
            // Labels only grow as more turns are added, so no longer run is allowed.
            IfcDecision::Omit(_) | IfcDecision::RefuseRequired(_) => break,
        };
        let empty_summary = project_atom(
            &ContentAtom::Text(String::new()),
            SUMMARY_ID_PLACEHOLDER,
            SUMMARY_ID_PLACEHOLDER,
            decision,
        );
        let summary_cost = u64::from(oracle.measure_turn(&summary_turn(empty_summary, &label)))
            .saturating_add(extra_tokens);
        options.push(CompactionOption {
            count: options.len() + 1,
            compacted,
            projected: used - compacted - kept_reasoning + summary_cost + notice,
            dropped_reasoning: kept_reasoning,
            summary,
        });
    }
    options
}

/// True when compaction has to drop the reasoning blocks of the turns it keeps.
///
/// Recent Claude models bind each thinking block to everything before it and answer with a
/// 400 once a summary has replaced that. Anthropic's fix for a summary the caller writes
/// is to remove the kept turns' thinking, and an assistant message without thinking is
/// valid in adaptive mode. Fixed-budget Claude models do not check the prefix and need the
/// thinking of an open tool loop, so theirs stays.
pub(crate) fn drops_reasoning(target: &TargetModelSpec) -> bool {
    let capabilities = TargetCapabilities::for_target(target);
    capabilities.replays_reasoning && capabilities.thinking == ThinkingMode::Adaptive
}

/// `turn` without its reasoning parts, or `None` when it has none.
pub(crate) fn without_reasoning(turn: &TurnGroup) -> Option<TurnGroup> {
    let mut stripped = turn.clone();
    stripped
        .parts
        .retain(|p| !matches!(p.role, TurnPartRole::AssistantReasoning { .. }));
    (stripped.parts.len() < turn.parts.len()).then_some(stripped)
}

fn summary_turn(atom: ContentAtom, label: &SecurityLabel) -> TurnGroup {
    TurnGroup {
        turn_index: 0,
        parts: vec![TurnPartNode {
            id: SUMMARY_ID_PLACEHOLDER.into(),
            role: TurnPartRole::UserText,
            label: label.clone(),
            atom,
        }],
        aggregated_label: label.clone(),
    }
}

/// An entry's cost as `append_delta` and `compact_turns` count it.
fn entry_tokens(entry: &TailEntry, oracle: &dyn MeasureOracle) -> u64 {
    u64::from(match entry {
        TailEntry::Turn(t) => oracle.measure_turn(&t.original_turn),
        TailEntry::Delta(d) => {
            oracle.measure_unit(&d.atom, &d.display_name, None, d.label.provenance)
        }
    })
}

fn clamp(tokens: u64) -> u32 {
    u32::try_from(tokens).unwrap_or(u32::MAX)
}
