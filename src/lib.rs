#![cfg_attr(docsrs, feature(doc_cfg))]
//! `ctx-ir`: Pure, zero-I/O multi-level Context Compiler IR
//! (`L0 -> IFC -> L1 -> L2 -> L3`) with invertible wire envelope verification.
//!
//! # Quickstart
//!
//! ```rust
//! use ctx_ir::{builder::ContextBuilder, l0::ProviderTarget, FramingAwareOracle, Session};
//!
//! let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
//!     .tenant("tenant-acme")
//!     .execution("exec-1")
//!     .irreversible_actions(true)
//!     .system("sys", "Follow policy strictly.")
//!     .user("Summarize status.")
//!     .build()?;
//!
//! let oracle = FramingAwareOracle::for_target(&input.target_model);
//! let (mut session, first, _receipt) = Session::start(&input, oracle)?;
//! assert!(!first.request().body.is_empty()); // send it
//!
//! let reply = session.next_turn().assistant("All green.").user("And yesterday?").build();
//! session.append(reply, vec![])?;
//! let (_second, receipt) = session.render()?;
//! assert_eq!(receipt.turns, 2);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Stability
//!
//! Everything public without a cargo feature is the stable interface. The compiler stages
//! (`audit`, `ifc`, `l1`, `l2`, `l3`) need the `unstable-internals` feature and can change
//! in any release. See `STABILITY.md` in the repository.
//!
//! For a multi-turn agent loop, use [`session::Session`].

// The stable interface; see STABILITY.md.
pub mod builder;
pub mod cache;
pub mod compaction;
pub mod import;
pub mod l0;
pub mod lineage;
pub mod media;
pub mod permissions;
pub mod profile;
pub mod reasoning;
pub mod receipt;
pub mod replay;
pub mod response;
pub mod session;
pub mod stored;
pub mod tokens;

pub use ifc::{IfcRefusalReason, OmissionReason};
pub use l1::{CompileError, FramingAwareOracle, MeasureOracle};
pub use l2::{
    fork_subagent, FactSegmentInput, KeptPrefixReport, L2Layout, LiveErasureReport,
    SubagentForkSpec, TailDeltaInput,
};
pub use l3::{
    compile_l2_to_gemini_cached_split, compile_l2_to_gemini_cached_split_checked,
    GeminiCachedSplitArtifact, L3Error, L3WireArtifact, WireRequest,
};
pub use session::Session;

/// Commonly used stable types for building and running agent loops.
pub mod prelude {
    pub use crate::builder::{ContextBuilder, TurnBuilder};
    pub use crate::compaction::CompactionSettings;
    pub use crate::l0::{
        DisclosureScope, FactStatus, PriorityTier, ProvenanceOrigin, ProviderTarget, SecurityLabel,
    };
    pub use crate::lineage::Lineage;
    pub use crate::permissions::{MixedToolRule, ToolPermissions};
    pub use crate::reasoning::{Reasoning, ReasoningEffort};
    pub use crate::response::{ResponseContext, StopReason, StreamDelta, ToolOutput};
    pub use crate::session::Session;
    pub use crate::stored::SessionSnapshot;
    pub use crate::{CompilePipelineError, FramingAwareOracle, WireRequest};
}

/// Declares the compiler stages: public with the `unstable-internals` feature, private
/// without it.
macro_rules! internals {
    ($($name:ident),* $(,)?) => {$(
        #[cfg(feature = "unstable-internals")]
        #[cfg_attr(docsrs, doc(cfg(feature = "unstable-internals")))]
        pub mod $name;
        #[cfg(not(feature = "unstable-internals"))]
        #[allow(dead_code, unused_imports)] // Reached only through the feature.
        mod $name;
    )*};
}
internals!(audit, ifc, l1, l2, l3);

mod providers;
mod render;
mod text_bytes;

use l0::L0ContextInput;
use l1::compile_l0_to_l1;
use l2::compile_l1_to_l2;
use l3::compile_l2_to_l3_checked;
use receipt::{CompilationReceipt, CompilationResult};
use response::ResponseError;
use std::fmt;

/// Unified error type for end-to-end compilation helpers.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CompilePipelineError {
    Compile(CompileError),
    Lower(L3Error),
    /// A model's reply could not be made into a turn (see
    /// [`session::Session::append_response`]).
    Response(ResponseError),
}

/// How far a request is over budget (see [`CompilePipelineError::budget_shortfall`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct BudgetShortfall {
    pub required_tokens: u32,
    pub usable_budget: u32,
}

impl CompileError {
    /// The shortfall, when this error means the content does not fit the budget.
    pub fn budget_shortfall(&self) -> Option<BudgetShortfall> {
        match *self {
            Self::MandatoryBudgetExceeded {
                required_tokens,
                usable_budget,
            }
            | Self::TailBudgetExceeded {
                required_tokens,
                usable_budget,
            } => Some(BudgetShortfall {
                required_tokens,
                usable_budget,
            }),
            _ => None,
        }
    }
}

impl CompilePipelineError {
    /// The shortfall, when this error means the request does not fit the budget, at
    /// whichever stage it was found. An agent loop compacts on `Some` and treats every
    /// other error as a failure.
    pub fn budget_shortfall(&self) -> Option<BudgetShortfall> {
        match self {
            Self::Compile(e) => e.budget_shortfall(),
            Self::Lower(L3Error::FinalBudgetExceeded {
                measured_tokens,
                usable_budget,
            }) => Some(BudgetShortfall {
                required_tokens: *measured_tokens,
                usable_budget: *usable_budget,
            }),
            Self::Lower(_) | Self::Response(_) => None,
        }
    }
}

impl fmt::Display for CompilePipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compile(e) => write!(f, "{e}"),
            Self::Lower(e) => write!(f, "{e}"),
            Self::Response(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CompilePipelineError {}

impl From<CompileError> for CompilePipelineError {
    fn from(value: CompileError) -> Self {
        Self::Compile(value)
    }
}

impl From<L3Error> for CompilePipelineError {
    fn from(value: L3Error) -> Self {
        Self::Lower(value)
    }
}

impl From<ResponseError> for CompilePipelineError {
    fn from(value: ResponseError) -> Self {
        Self::Response(value)
    }
}

/// Compiles `L0ContextInput` through `IFC -> L1 -> L2`.
pub fn compile_to_l2(
    input: &L0ContextInput,
    oracle: &dyn MeasureOracle,
) -> Result<L2Layout, CompilePipelineError> {
    let l1 = compile_l0_to_l1(input, oracle)?;
    let l2 = compile_l1_to_l2(&l1)?;
    Ok(l2)
}

/// Compiles `L0ContextInput` end-to-end through `IFC -> L1 -> L2 -> L3`, then checks the
/// final request body against the usable input budget (see `l3::compile_l2_to_l3_checked`
/// with `unstable-internals`).
///
/// Per-unit estimates can undercount the lowered request. When the final body measures
/// over budget, the plan is recompiled with part of the budget reserved as extra fixed
/// overhead (the usable budget itself is unchanged), so optional content is dropped to
/// make room. The reserve scales the estimate by how far it undercounted. This retries at
/// most [`MAX_BUDGET_RETRIES`] times, then returns the `FinalBudgetExceeded` error.
pub fn compile_to_l3(
    input: &L0ContextInput,
    oracle: &dyn MeasureOracle,
) -> Result<L3WireArtifact, CompilePipelineError> {
    compile(input, oracle).map(|result| result.artifact)
}

/// Compiles like [`compile_to_l3`] and also returns the layout (for `l2::append_delta` /
/// [`Session::append`] on the next turn) and a [`CompilationReceipt`]: what was kept,
/// redacted and omitted, the budget split, the measured request size, how many budget
/// retries ran, and a [`receipt::CacheFingerprint`] for prompt-cache diagnostics.
pub fn compile(
    input: &L0ContextInput,
    oracle: &dyn MeasureOracle,
) -> Result<CompilationResult, CompilePipelineError> {
    let mut reserved: u32 = 0;
    let mut attempt = 0;
    let mut base_mandatory: Option<u32> = None;
    loop {
        let reserving = ReservingOracle {
            inner: oracle,
            reserved,
        };
        let plan = compile_l0_to_l1(input, &reserving)?;
        let usable_budget = plan.budget().usable_input_budget;
        let base = *base_mandatory.get_or_insert_with(|| {
            plan.budget()
                .fixed_overhead
                .saturating_sub(reserved)
                .saturating_add(plan.budget().mandatory_used)
        });
        let max_reserve = usable_budget.saturating_sub(base);
        let mut layout = compile_l1_to_l2(&plan)?;
        match compile_l2_to_l3_checked(&layout, oracle) {
            Err(L3Error::FinalBudgetExceeded {
                measured_tokens,
                usable_budget,
            }) if attempt < MAX_BUDGET_RETRIES && reserved < max_reserve => {
                // Estimated content (excluding the current reserve) that measured as
                // `measured_tokens`. Shrink the estimated room by the same ratio, with 5%
                // slack so a near miss converges.
                let estimated = u128::from(layout.prefix_tokens_used)
                    .saturating_add(u128::from(layout.tail_tokens_used))
                    .saturating_sub(u128::from(reserved))
                    .max(1);
                let target = estimated
                    .saturating_mul(u128::from(usable_budget))
                    .saturating_mul(95)
                    / (u128::from(measured_tokens.max(1)) * 100);
                let target_reserve = u128::from(usable_budget).saturating_sub(target);
                let next = u32::try_from(target_reserve).unwrap_or(u32::MAX);
                reserved = next
                    .max(reserved.saturating_add(usable_budget / 50).max(1))
                    .min(max_reserve);
                attempt += 1;
            }
            Err(e) => return Err(e.into()),
            Ok(artifact) => {
                layout.prefix_tokens_used = layout.prefix_tokens_used.saturating_sub(reserved);
                let measured = l3::measure_artifact(&artifact, oracle);
                let mut receipt = CompilationReceipt::build(
                    &plan, &layout, &artifact, measured, attempt, reserved,
                )?;
                receipt.l0_digest = l0::digest_l0(input).ok();
                return Ok(CompilationResult {
                    artifact,
                    layout,
                    receipt,
                });
            }
        }
    }
}

/// How many times [`compile_to_l3`] recompiles after the final request runs over budget.
pub const MAX_BUDGET_RETRIES: u32 = 3;

/// Wraps an oracle and adds `reserved` tokens to the fixed overhead.
struct ReservingOracle<'a> {
    inner: &'a dyn MeasureOracle,
    reserved: u32,
}

impl MeasureOracle for ReservingOracle<'_> {
    fn measure_unit(
        &self,
        atom: &l0::ContentAtom,
        display_name: &str,
        tool: Option<&l0::ToolDefinition>,
        provenance: l0::ProvenanceOrigin,
    ) -> u32 {
        self.inner
            .measure_unit(atom, display_name, tool, provenance)
    }
    fn measure_turn(&self, turn: &l0::TurnGroup) -> u32 {
        self.inner.measure_turn(turn)
    }
    fn measure_fixed_overhead(&self, target: &l0::TargetModelSpec) -> u32 {
        self.inner
            .measure_fixed_overhead(target)
            .saturating_add(self.reserved)
    }
    fn measure_tool_catalog(&self, target: &l0::TargetModelSpec, tool_count: usize) -> u32 {
        self.inner.measure_tool_catalog(target, tool_count)
    }
    fn measure_wire(&self, wire_body: &[u8]) -> u32 {
        self.inner.measure_wire(wire_body)
    }
}

/// Compiles the README's Rust examples as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
