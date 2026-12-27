//! `ctx-ir`: Pure, zero-I/O multi-level Context Compiler IR
//! (`L0 -> IFC -> L1 -> L2 -> L3`) with invertible wire envelope verification.
//!
//! # Quickstart
//!
//! ```rust
//! use ctx_ir::{
//!     compile_to_l3,
//!     l0::{
//!         AttemptPolicy, AuthorityTier, BudgetWeights, ConsumerProfile, ContentAtom,
//!         InferenceConfig, L0ContextInput, ProviderTarget, RequiredReason, Retention, RiskTier,
//!         SecurityLabel, SourceUnit, TargetModelSpec, TurnGroup, TurnPartNode, TurnPartRole,
//!     },
//!     l1::FramingAwareOracle,
//!     l3::{lift_envelope, materialize, validate_wire_artifact},
//! };
//!
//! let input = L0ContextInput {
//!     schema_version: 1,
//!     tenant_id: "tenant-acme".into(),
//!     execution_id: "exec-1".into(),
//!     target_model: TargetModelSpec {
//!         provider: ProviderTarget::Anthropic,
//!         model_id: "claude-sonnet-5-5".into(),
//!         context_window: 128_000,
//!         requested_budget: Some(32_000),
//!         output_headroom: 4_096,
//!         thinking_budget: 1_024,
//!         durable_zone_quantum: 4_096,
//!     },
//!     consumer: ConsumerProfile::AgentExecution,
//!     policy: AttemptPolicy {
//!         irreversible_actions: true,
//!         risk_level: RiskTier::High,
//!         disclosure_caveats: vec![],
//!         blind_evaluation: false,
//!         hired_delegation: false,
//!     },
//!     state_revision: 1,
//!     inference: InferenceConfig::default(),
//!     budget_weights: BudgetWeights::default(),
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

pub mod audit;
pub mod diagnostics;
pub mod ifc;
pub mod l0;
pub mod l1;
pub mod l2;
pub mod l3;
pub mod response;
pub mod session;

use audit::{build_audit_manifest, CompiledBundle};
use l0::{digest_l0, L0ContextInput};
use l1::{compile_l0_to_l1, CompileError, MeasureOracle};
use l2::{compile_l1_to_l2, L2Layout};
use l3::{compile_l2_to_l3, L3Error, L3WireArtifact};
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

/// Compiles `L0ContextInput` end-to-end through `IFC -> L1 -> L2 -> L3`.
pub fn compile_to_l3(
    input: &L0ContextInput,
    oracle: &dyn MeasureOracle,
) -> Result<L3WireArtifact, CompilePipelineError> {
    let l2 = compile_to_l2(input, oracle)?;
    let l3 = compile_l2_to_l3(&l2)?;
    Ok(l3)
}

/// Compiles `L0ContextInput` end-to-end while retaining `L0` digest, `L1Plan`, `L2Layout`,
/// `L3WireArtifact`, and an independently verifiable `AuditManifest`.
pub fn compile_with_trace(
    input: &L0ContextInput,
    oracle: &dyn MeasureOracle,
) -> Result<CompiledBundle, CompilePipelineError> {
    let l0_digest = digest_l0(input).map_err(|e| CompilePipelineError::Compile(e.into()))?;
    let l1_plan = compile_l0_to_l1(input, oracle)?;
    let l2_layout = compile_l1_to_l2(&l1_plan)?;
    let l3_artifact = compile_l2_to_l3(&l2_layout)?;
    let manifest = build_audit_manifest(
        l0_digest.clone(),
        input.consumer.clone(),
        l2_layout.state_revision,
        &l1_plan,
        &l2_layout,
        &l3_artifact,
    );
    Ok(CompiledBundle {
        l0_digest,
        l1_plan,
        l2_layout,
        l3_artifact,
        manifest,
    })
}
