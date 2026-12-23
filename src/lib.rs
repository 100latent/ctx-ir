//! `ctx-ir`: Pure, zero-I/O multi-level Context Compiler IR
//! (`L0 -> IFC -> L1 -> L2 -> L3`) with invertible wire envelope verification.
//!
//! # Quickstart
//!
//! ```rust
//! use ctx_ir::{
//!     compile_to_l3,
//!     l0::{
//!         AttemptPolicy, AuthorityTier, ConsumerProfile, ContentAtom, L0ContextInput,
//!         ProviderTarget, RequiredReason, Retention, RiskTier, SecurityLabel, SourceUnit,
//!         TargetModelSpec, TurnGroup, TurnPartNode, TurnPartRole,
//!     },
//!     l1::FramingAwareOracle,
//!     l3::{lift_envelope, materialize, validate_wire_artifact},
//! };
//!
//! let input = L0ContextInput {
//!     request_params: Default::default(),
//!     context_profile: Default::default(),
//!     opening_turn: None,
//!     schema_version: 1,
//!     tenant_id: "tenant-acme".into(),
//!     execution_id: "exec-1".into(),
//!     target_model: TargetModelSpec {
//!         provider: ProviderTarget::Anthropic,
//!         model_id: "claude-sonnet-5-5".into(),
//!         capabilities: None,
//!         context_window: 128_000,
//!         requested_budget: Some(32_000),
//!         output_headroom: 4_096,
//!         thinking_budget: 1_024,
//!         durable_zone_quantum: 4_096,
//!         instruction_role: Default::default(),
//!     },
//!     consumer: ConsumerProfile::AgentExecution,
//!     policy: AttemptPolicy {
//!         irreversible_actions: true,
//!         risk_level: RiskTier::High,
//!         disclosure_caveats: vec![],
//!         blind_evaluation: false,
//!         hired_delegation: false,
//!         tool_permissions: None,
//!     },
//!     state_revision: 1,
//!     units: vec![SourceUnit {
//!         id: "sys".into(),
//!         display_name: "System".into(),
//!         authority: AuthorityTier::SystemInstruction,
//!         label: SecurityLabel::bottom(),
//!         retention: Retention::Required(RequiredReason::SystemLayer),
//!         verifiable_claim: true,
//!         atom: ContentAtom::Text("Follow policy strictly.".into()),
//!         alternates: vec![],
//!         tool_definition: None,
//!     }],
//!     history: vec![TurnGroup {
//!         turn_index: 0,
//!         parts: vec![TurnPartNode {
//!             id: "u0".into(),
//!             role: TurnPartRole::UserText,
//!             label: SecurityLabel::bottom(),
//!             atom: ContentAtom::Text("Summarize status.".into()),
//!         }],
//!         aggregated_label: SecurityLabel::bottom(),
//!     }],
//! };
//!
//! let oracle = FramingAwareOracle::default();
//! let artifact = compile_to_l3(&input, &oracle)?;
//! let report = validate_wire_artifact(&artifact)?;
//! assert!(report.byte_exact_rebuild);
//!
//! let seg_refs: Vec<&[u8]> = artifact.decoded_segments.iter().map(Vec::as_slice).collect();
//! assert_eq!(materialize(&artifact.envelope, &seg_refs)?, artifact.wire_body);
//! let lifted = lift_envelope(&artifact.envelope, &artifact.wire_body)?;
//! assert_eq!(lifted.spans, artifact.segment_map);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod builder;
pub mod cache;
pub mod compaction;
pub mod ifc;
pub mod import;
pub mod l0;
pub mod l1;
pub mod l2;
pub mod l3;
pub mod media;
pub mod permissions;
pub mod profile;
mod providers;
pub mod receipt;
mod render;
pub mod tokens;

use l0::L0ContextInput;
use l1::{compile_l0_to_l1, CompileError, MeasureOracle};
use l2::{compile_l1_to_l2, L2Layout};
use l3::{compile_l2_to_l3_checked, L3Error, L3WireArtifact};
use receipt::{CompilationReceipt, CompilationResult};
use std::fmt;

/// Unified error type for end-to-end compilation helpers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompilePipelineError {
    Compile(CompileError),
    Lower(L3Error),
}

impl fmt::Display for CompilePipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compile(e) => write!(f, "{e}"),
            Self::Lower(e) => write!(f, "{e}"),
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
/// final request body against the usable input budget (see
/// [`l3::compile_l2_to_l3_checked`]).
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

/// Compiles like [`compile_to_l3`] and also returns the layout (for
/// [`l2::append_delta`] on the next turn) and a [`CompilationReceipt`]: what was kept,
/// redacted and omitted, the budget split, the measured request size, how many budget
/// retries ran, and a [`receipt::CacheFingerprint`] for prompt-cache diagnostics.
pub fn compile(
    input: &L0ContextInput,
    oracle: &dyn MeasureOracle,
) -> Result<CompilationResult, CompilePipelineError> {
    let mut reserved: u32 = 0;
    let mut attempt = 0;
    loop {
        let reserving = ReservingOracle {
            inner: oracle,
            reserved,
        };
        let plan = compile_l0_to_l1(input, &reserving)?;
        let layout = compile_l1_to_l2(&plan)?;
        match compile_l2_to_l3_checked(&layout, oracle) {
            Err(L3Error::FinalBudgetExceeded {
                measured_tokens,
                usable_budget,
            }) if attempt < MAX_BUDGET_RETRIES => {
                // Estimated content (excluding the current reserve) that measured as
                // `measured_tokens`. Shrink the estimated room by the same ratio, with 5%
                // slack so a near miss converges.
                let estimated = u64::from(layout.prefix_tokens_used)
                    .saturating_add(u64::from(layout.tail_tokens_used))
                    .saturating_sub(u64::from(reserved))
                    .max(1);
                let target = estimated * u64::from(usable_budget) * 95
                    / (u64::from(measured_tokens.max(1)) * 100);
                let target_reserve = u64::from(usable_budget).saturating_sub(target);
                let next = u32::try_from(target_reserve).unwrap_or(u32::MAX);
                reserved = next.max(reserved.saturating_add(usable_budget / 50).max(1));
                attempt += 1;
            }
            Err(e) => return Err(e.into()),
            Ok(artifact) => {
                let measured = l3::measure_artifact(&artifact, oracle);
                let receipt = CompilationReceipt::build(
                    &plan, &layout, &artifact, measured, attempt, reserved,
                )?;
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
