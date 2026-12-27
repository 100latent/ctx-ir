//! Ergonomic fluent builders (`L0Builder`, `SourceUnitBuilder`) and pure functional
//! `CompiledSession` orchestrating compile -> wire -> lift response -> calibrate -> append -> compact -> fork.

use crate::audit::{build_audit_manifest, build_audit_manifest_from_parts, AuditManifest};
use crate::diagnostics::{analyze_prefix_reuse, PrefixReuseReport};
use crate::l0::{
    digest_l0, AttemptPolicy, AuthorityTier, BudgetWeights, ConsumerProfile, ContentAtom,
    DisclosureScope, EncryptionScope, InferenceConfig, L0ContextInput, L0Error, OptionalZone,
    PriorityTier, ProvenanceOrigin, RequiredReason, Retention, RiskTier, SecurityLabel, SourceUnit,
    TargetModelSpec, ToolDefinition, TurnGroup,
};
use crate::l1::{
    compile_l0_to_l1, BudgetAllocation, CalibratedOracle, CompileError, MeasureOracle,
    OmissionRecord, OracleCalibrator,
};
use crate::l2::{
    append_delta, compact_turns_with_report, compile_l1_to_l2, fork_subagent,
    measure_prefix_tokens, measure_tail_tokens, CompactionReport, FactSegmentInput,
    KeptPrefixReport, L2Layout, SubagentForkSpec, TailDeltaInput,
};
use crate::l3::{
    compile_l2_to_l3, compile_l2_to_l3_with_media, L3Error, L3WireArtifact, MediaBindingMap,
};
use crate::response::{
    lift_provider_response, LiftedResponse, PendingAssistantTurn, ProviderUsage, ResponseLiftError,
};
use crate::CompilePipelineError;

/// Fluent builder for `SourceUnit` with safe defaults.
#[derive(Clone, Debug)]
pub struct SourceUnitBuilder {
    unit: SourceUnit,
}

impl SourceUnitBuilder {
    pub fn new(id: impl Into<String>, authority: AuthorityTier, atom: ContentAtom) -> Self {
        let id_s = id.into();
        let provenance = match authority {
            AuthorityTier::SystemInstruction
            | AuthorityTier::OrgPolicy
            | AuthorityTier::RolePlaybook
            | AuthorityTier::AuthoritativeFact => ProvenanceOrigin::TrustedDeterministic,
            AuthorityTier::MissionSpec | AuthorityTier::MemoryItem | AuthorityTier::UserInput => {
                ProvenanceOrigin::SenderSupplied
            }
            AuthorityTier::ToolOutput => ProvenanceOrigin::ToolSupplied,
            AuthorityTier::ExternalObservation => ProvenanceOrigin::ExternalWeb,
        };
        let label = SecurityLabel {
            authority,
            disclosure: DisclosureScope::Public,
            provenance,
            content_key_ids: Vec::new(),
            encryption_scope: EncryptionScope::Tenant,
        };
        Self {
            unit: SourceUnit {
                display_name: id_s.clone(),
                id: id_s,
                authority,
                label,
                retention: Retention::Optional {
                    tier: PriorityTier::P2Normal,
                    score_bp: 500,
                    zone_hint: OptionalZone::MissionMemory,
                },
                verifiable_claim: false,
                atom,
                alternates: Vec::new(),
                tool_definition: None,
            },
        }
    }

    pub fn display_name(mut self, name: impl Into<String>) -> Self {
        self.unit.display_name = name.into();
        self
    }

    pub fn provenance(mut self, provenance: ProvenanceOrigin) -> Self {
        self.unit.label.provenance = provenance;
        self
    }

    pub fn disclosure(mut self, disclosure: DisclosureScope) -> Self {
        self.unit.label.disclosure = disclosure;
        self
    }

    pub fn key_ids(mut self, keys: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.unit.label.content_key_ids = keys.into_iter().map(Into::into).collect();
        self
    }

    pub fn encryption_scope(mut self, scope: EncryptionScope) -> Self {
        self.unit.label.encryption_scope = scope;
        self
    }

    pub fn required(mut self, reason: RequiredReason) -> Self {
        self.unit.retention = Retention::Required(reason);
        self.unit.verifiable_claim = true;
        self
    }

    pub fn optional(mut self, tier: PriorityTier, score_bp: u16, zone_hint: OptionalZone) -> Self {
        self.unit.retention = Retention::Optional {
            tier,
            score_bp,
            zone_hint,
        };
        self
    }

    pub fn verifiable_claim(mut self, verifiable: bool) -> Self {
        self.unit.verifiable_claim = verifiable;
        self
    }

    pub fn tool(mut self, tool: ToolDefinition) -> Self {
        self.unit.tool_definition = Some(tool);
        self
    }

    pub fn build(self) -> SourceUnit {
        self.unit
    }
}

/// Fluent builder for `L0ContextInput` with safe defaults (`schema_version = 1`, `store_response = false`).
#[derive(Clone, Debug)]
pub struct L0Builder {
    input: L0ContextInput,
}

impl L0Builder {
    pub fn new(
        tenant_id: impl Into<String>,
        execution_id: impl Into<String>,
        target_model: TargetModelSpec,
    ) -> Self {
        Self {
            input: L0ContextInput {
                schema_version: 1,
                tenant_id: tenant_id.into(),
                execution_id: execution_id.into(),
                target_model,
                consumer: ConsumerProfile::AgentExecution,
                policy: AttemptPolicy {
                    irreversible_actions: false,
                    risk_level: RiskTier::Medium,
                    disclosure_caveats: Vec::new(),
                    blind_evaluation: false,
                    hired_delegation: false,
                },
                state_revision: 1,
                inference: InferenceConfig::default(),
                budget_weights: BudgetWeights::default(),
                units: Vec::new(),
                history: Vec::new(),
            },
        }
    }

    pub fn consumer(mut self, consumer: ConsumerProfile) -> Self {
        self.input.consumer = consumer;
        self
    }

    pub fn policy(mut self, policy: AttemptPolicy) -> Self {
        self.input.policy = policy;
        self
    }

    pub fn inference(mut self, inference: InferenceConfig) -> Self {
        self.input.inference = inference;
        self
    }

    pub fn budget_weights(mut self, weights: BudgetWeights) -> Self {
        self.input.budget_weights = weights;
        self
    }

    pub fn state_revision(mut self, revision: u64) -> Self {
        self.input.state_revision = revision;
        self
    }

    pub fn add_unit(mut self, unit: SourceUnit) -> Self {
        self.input.units.push(unit);
        self
    }

    pub fn add_turn(mut self, turn: TurnGroup) -> Self {
        self.input.history.push(turn);
        self
    }

    pub fn build(self) -> L0ContextInput {
        self.input
    }
}

/// Pure, immutable multi-turn session wrapper combining `L2Layout`, closed-loop
/// `OracleCalibrator`, audit manifest chain, and last lowered `L3WireArtifact`.
#[derive(Clone, Debug)]
pub struct CompiledSession {
    l0_digest: String,
    consumer: ConsumerProfile,
    last_budget: BudgetAllocation,
    last_omissions: Vec<OmissionRecord>,
    last_raw_estimated_tokens: u32,
    layout: L2Layout,
    calibrator: OracleCalibrator,
    last_artifact: Option<L3WireArtifact>,
    audit_chain: Vec<AuditManifest>,
}

impl CompiledSession {
    /// Initializes a new `CompiledSession` from an `L0ContextInput` and `MeasureOracle`.
    /// Allows sessions with empty Zone 4+5 to start cleanly with `last_artifact: None`.
    pub fn start(
        input: &L0ContextInput,
        oracle: &dyn MeasureOracle,
    ) -> Result<Self, CompilePipelineError> {
        let l0_digest = digest_l0(input).map_err(|e| CompilePipelineError::Compile(e.into()))?;
        let l1 = compile_l0_to_l1(input, oracle)?;
        let l2 = compile_l1_to_l2(&l1)?;
        let last_raw_estimated_tokens = l2.prefix_tokens_used.saturating_add(l2.tail_tokens_used);
        let (last_artifact, audit_chain) = match compile_l2_to_l3(&l2) {
            Ok(l3) => {
                let manifest = build_audit_manifest(
                    l0_digest.clone(),
                    input.consumer.clone(),
                    l2.state_revision,
                    &l1,
                    &l2,
                    &l3,
                );
                (Some(l3), vec![manifest])
            }
            Err(L3Error::EmptyConversation) => (None, Vec::new()),
            Err(e) => return Err(e.into()),
        };
        Ok(Self {
            l0_digest,
            consumer: input.consumer.clone(),
            last_budget: l1.budget,
            last_omissions: l1.omissions,
            last_raw_estimated_tokens,
            layout: l2,
            calibrator: OracleCalibrator::default(),
            last_artifact,
            audit_chain,
        })
    }

    pub fn layout(&self) -> &L2Layout {
        &self.layout
    }

    pub fn calibrator(&self) -> OracleCalibrator {
        self.calibrator
    }

    pub fn last_artifact(&self) -> Option<&L3WireArtifact> {
        self.last_artifact.as_ref()
    }

    pub fn audit_chain(&self) -> &[AuditManifest] {
        &self.audit_chain
    }

    /// Lowers the current `L2Layout` to L3 wire bytes and returns the artifact.
    pub fn compile_wire(&self) -> Result<L3WireArtifact, L3Error> {
        compile_l2_to_l3(&self.layout)
    }

    /// Lowers the current `L2Layout` to L3 wire bytes with external content-addressed media bindings.
    pub fn compile_wire_with_media(
        &self,
        media: &MediaBindingMap,
    ) -> Result<L3WireArtifact, L3Error> {
        compile_l2_to_l3_with_media(&self.layout, media)
    }

    /// Lifts a raw provider JSON response, updates the closed-loop `OracleCalibrator`
    /// from observed `ProviderUsage.input_tokens`, and returns the pending turn & usage.
    pub fn ingest_response(
        mut self,
        raw_response_json: &[u8],
        assistant_label: SecurityLabel,
    ) -> Result<(Self, PendingAssistantTurn, ProviderUsage), ResponseLiftError> {
        let next_turn_index = self
            .layout
            .zone5_history_and_deltas
            .turns()
            .last()
            .map_or(0, |t| t.turn_index.saturating_add(1));
        let LiftedResponse {
            pending_turn,
            usage,
        } = lift_provider_response(
            self.layout.target_model.provider,
            raw_response_json,
            next_turn_index,
            assistant_label,
        )?;
        let estimated = self.last_raw_estimated_tokens;
        self.calibrator = self.calibrator.observe(estimated, usage.input_tokens);
        Ok((self, pending_turn, usage))
    }

    /// Appends a completed turn and/or state deltas using the calibrated oracle,
    /// returning the updated session, `KeptPrefixReport`, and new `L3WireArtifact`.
    pub fn append_turn(
        self,
        new_turn: Option<TurnGroup>,
        deltas: Vec<TailDeltaInput>,
        oracle: &dyn MeasureOracle,
    ) -> Result<(Self, KeptPrefixReport, L3WireArtifact), CompilePipelineError> {
        self.append_turn_with_media(new_turn, deltas, oracle, &MediaBindingMap::new())
    }

    /// Appends a completed turn and/or state deltas with external media bindings,
    /// updating `last_raw_estimated_tokens` and appending a new `AuditManifest` to `audit_chain`.
    pub fn append_turn_with_media(
        mut self,
        new_turn: Option<TurnGroup>,
        deltas: Vec<TailDeltaInput>,
        oracle: &dyn MeasureOracle,
        media: &MediaBindingMap,
    ) -> Result<(Self, KeptPrefixReport, L3WireArtifact), CompilePipelineError> {
        let calibrated = CalibratedOracle {
            inner: oracle,
            calibrator: self.calibrator,
        };
        let (next_l2, report) = append_delta(&self.layout, new_turn, deltas, &calibrated)?;
        let raw_prefix = measure_prefix_tokens(&next_l2, oracle)?;
        let raw_tail = measure_tail_tokens(
            &next_l2.target_model,
            &next_l2.zone5_history_and_deltas.entries,
            oracle,
        )?;
        let next_l3 = compile_l2_to_l3_with_media(&next_l2, media)?;
        let mut next_budget = self.last_budget.clone();
        next_budget.total_used = next_l2
            .prefix_tokens_used
            .saturating_add(next_l2.tail_tokens_used);
        let manifest = build_audit_manifest_from_parts(
            self.l0_digest.clone(),
            self.consumer.clone(),
            next_l2.state_revision,
            next_budget.clone(),
            self.last_omissions.clone(),
            &next_l2,
            &next_l3,
        );
        self.last_budget = next_budget;
        self.last_raw_estimated_tokens = raw_prefix.saturating_add(raw_tail);
        self.layout = next_l2;
        self.last_artifact = Some(next_l3.clone());
        self.audit_chain.push(manifest);
        Ok((self, report, next_l3))
    }

    /// Compacts leading turns with full policy re-evaluation using the calibrated oracle.
    pub fn compact(
        self,
        compact_count: usize,
        summary_id: String,
        summary_text: String,
        reconciled_facts: Vec<FactSegmentInput>,
        policy: &AttemptPolicy,
        oracle: &dyn MeasureOracle,
    ) -> Result<(Self, CompactionReport, L3WireArtifact), CompilePipelineError> {
        self.compact_with_media(
            compact_count,
            summary_id,
            summary_text,
            reconciled_facts,
            policy,
            oracle,
            &MediaBindingMap::new(),
        )
    }

    /// Compacts leading turns with full policy re-evaluation and external media bindings,
    /// updating `last_raw_estimated_tokens` and appending a new `AuditManifest` to `audit_chain`.
    #[allow(clippy::too_many_arguments)]
    pub fn compact_with_media(
        mut self,
        compact_count: usize,
        summary_id: String,
        summary_text: String,
        reconciled_facts: Vec<FactSegmentInput>,
        policy: &AttemptPolicy,
        oracle: &dyn MeasureOracle,
        media: &MediaBindingMap,
    ) -> Result<(Self, CompactionReport, L3WireArtifact), CompilePipelineError> {
        let calibrated = CalibratedOracle {
            inner: oracle,
            calibrator: self.calibrator,
        };
        let (next_l2, report) = compact_turns_with_report(
            &self.layout,
            compact_count,
            summary_id,
            summary_text,
            reconciled_facts,
            policy,
            &calibrated,
        )?;
        let raw_prefix = measure_prefix_tokens(&next_l2, oracle)?;
        let raw_tail = measure_tail_tokens(
            &next_l2.target_model,
            &next_l2.zone5_history_and_deltas.entries,
            oracle,
        )?;
        let next_l3 = compile_l2_to_l3_with_media(&next_l2, media)?;
        let mut next_budget = self.last_budget.clone();
        next_budget.total_used = next_l2
            .prefix_tokens_used
            .saturating_add(next_l2.tail_tokens_used);
        let mut next_omissions = self.last_omissions.clone();
        next_omissions.extend(report.omissions.iter().cloned());
        let manifest = build_audit_manifest_from_parts(
            self.l0_digest.clone(),
            self.consumer.clone(),
            next_l2.state_revision,
            next_budget.clone(),
            next_omissions.clone(),
            &next_l2,
            &next_l3,
        );
        self.last_budget = next_budget;
        self.last_omissions = next_omissions;
        self.last_raw_estimated_tokens = raw_prefix.saturating_add(raw_tail);
        self.layout = next_l2;
        self.last_artifact = Some(next_l3.clone());
        self.audit_chain.push(manifest);
        Ok((self, report, next_l3))
    }

    /// Spawns a privilege-attenuated child `L0ContextInput` from the current session layout.
    pub fn fork_subagent(&self, spec: &SubagentForkSpec) -> Result<L0ContextInput, CompileError> {
        fork_subagent(&self.layout, spec)
    }

    /// Diagnoses prompt-cache wire prefix reuse between the last compiled artifact and `curr`.
    pub fn diagnose_against(&self, curr: &L3WireArtifact) -> Option<PrefixReuseReport> {
        self.last_artifact
            .as_ref()
            .map(|prev| analyze_prefix_reuse(prev, curr))
    }

    pub fn l0_digest(&self) -> &str {
        &self.l0_digest
    }

    pub fn verify_current_turn(&self, turn: &TurnGroup) -> Result<(), L0Error> {
        crate::l0::validate_turn_group(turn)
    }
}
