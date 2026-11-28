//! L1: Headroom deduction, fail-closed required budgeting, strict monotonic integer
//! water-filling, and narrow boxes-and-glue for non-verifiable producer spans.

use crate::ifc::{
    evaluate_ifc, project_atom, AtomClass, IfcDecision, IfcRefusalReason, OmissionReason,
    RetentionClass,
};
use crate::l0::{
    validate_l0_input, AlternateForm, AttemptPolicy, ContentAtom, L0ContextInput, L0Error,
    OptionalZone, PriorityTier, RepresentationForm, Retention, SecurityLabel, SourceUnit,
    TargetModelSpec, TurnGroup,
};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::fmt;

/// Compilation errors across L0 -> L1 -> L2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    InvalidL0(L0Error),
    HeadroomExceedsWindow {
        effective_window: u32,
        output_headroom: u32,
        thinking_budget: u32,
    },
    RequiredRefusedByPolicy {
        unit_id: String,
        reason: IfcRefusalReason,
    },
    MandatoryBudgetExceeded {
        required_tokens: u32,
        usable_budget: u32,
    },
    InvalidAlternateForm {
        unit_id: String,
        detail: String,
    },
    DeltaError(String),
    CompactionError(String),
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidL0(e) => write!(f, "invalid L0 input: {e}"),
            Self::HeadroomExceedsWindow {
                effective_window,
                output_headroom,
                thinking_budget,
            } => write!(
                f,
                "output_headroom ({output_headroom}) + thinking_budget ({thinking_budget}) >= effective_window ({effective_window})"
            ),
            Self::RequiredRefusedByPolicy { unit_id, reason } => {
                write!(f, "required unit '{unit_id}' refused by IFC policy: {reason:?}")
            }
            Self::MandatoryBudgetExceeded {
                required_tokens,
                usable_budget,
            } => write!(
                f,
                "mandatory units require {required_tokens} tokens, exceeding usable input budget {usable_budget}"
            ),
            Self::InvalidAlternateForm { unit_id, detail } => {
                write!(f, "invalid alternate form on unit '{unit_id}': {detail}")
            }
            Self::DeltaError(msg) => write!(f, "delta transition error: {msg}"),
            Self::CompactionError(msg) => write!(f, "compaction error: {msg}"),
        }
    }
}

impl std::error::Error for CompileError {}

impl From<L0Error> for CompileError {
    fn from(value: L0Error) -> Self {
        Self::InvalidL0(value)
    }
}

/// Pure, injectable token/cost measurement oracle accounting for framing overhead.
pub trait MeasureOracle {
    fn measure_atom(&self, atom: &ContentAtom, display_name: &str, has_tool: bool) -> u32;
    fn measure_turn(&self, turn: &TurnGroup) -> u32;
    fn measure_fixed_overhead(&self, target: &TargetModelSpec) -> u32;
}

/// Default deterministic framing-aware token estimator (`bytes / 4` + framing tags).
#[derive(Clone, Debug)]
pub struct FramingAwareOracle {
    pub bytes_per_token: u32,
    pub per_unit_framing_tokens: u32,
    pub per_turn_framing_tokens: u32,
    pub base_envelope_tokens: u32,
}

impl Default for FramingAwareOracle {
    fn default() -> Self {
        Self {
            bytes_per_token: 4,
            per_unit_framing_tokens: 12,
            per_turn_framing_tokens: 8,
            base_envelope_tokens: 32,
        }
    }
}

impl FramingAwareOracle {
    fn bytes_to_tokens(&self, bytes: usize) -> u32 {
        let div = self.bytes_per_token.max(1) as usize;
        bytes.div_ceil(div) as u32
    }

    fn atom_bytes(atom: &ContentAtom) -> usize {
        match atom {
            ContentAtom::Text(s) => s.len(),
            ContentAtom::TypedJson(v) => v.to_string().len(),
            ContentAtom::Fact(fb) => {
                fb.fact_id.len() + fb.statement.len() + fb.metadata.to_string().len() + 24
            }
            ContentAtom::MediaRef { .. } => 64,
            ContentAtom::DigestOnlyRef {
                digest_sha256,
                summary_hint,
                ..
            } => digest_sha256.len() + summary_hint.as_ref().map_or(0, String::len) + 32,
        }
    }
}

impl MeasureOracle for FramingAwareOracle {
    fn measure_atom(&self, atom: &ContentAtom, display_name: &str, has_tool: bool) -> u32 {
        let media_extra = match atom {
            ContentAtom::MediaRef {
                media_tokens_estimate,
                ..
            } => *media_tokens_estimate,
            _ => 0,
        };
        let tool_extra = if has_tool { 16 } else { 0 };
        let payload_tokens = self.bytes_to_tokens(Self::atom_bytes(atom) + display_name.len());
        self.per_unit_framing_tokens + payload_tokens + media_extra + tool_extra
    }

    fn measure_turn(&self, turn: &TurnGroup) -> u32 {
        let mut total = self.per_turn_framing_tokens;
        for part in &turn.parts {
            total = total.saturating_add(self.measure_atom(&part.atom, &part.id, false));
        }
        total
    }

    fn measure_fixed_overhead(&self, _target: &TargetModelSpec) -> u32 {
        self.base_envelope_tokens
    }
}

/// An IFC-admitted unit selected into L1.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmittedUnit {
    pub unit: SourceUnit,
    pub selected_form: RepresentationForm,
    pub effective_atom: ContentAtom,
    pub token_cost: u32,
    pub redacted: bool,
    pub elided_standing: bool,
}

/// An atomic `TurnGroup` admitted into L1 with IFC projection applied to every part.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmittedTurn {
    pub group: TurnGroup,
    pub token_cost: u32,
    pub redacted_parts: usize,
}

/// Record of an optional unit omitted during IFC or water-filling budgeting.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OmissionRecord {
    pub unit_id: String,
    pub zone: OptionalZone,
    pub tier: PriorityTier,
    pub score_bp: u16,
    pub reason: OmissionReason,
}

/// Summary of headroom deduction and zone-level budget allocation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetAllocation {
    pub usable_input_budget: u32,
    pub fixed_overhead: u32,
    pub mandatory_used: u32,
    pub optional_allocated_by_zone: [u32; 3],
    pub optional_used_by_zone: [u32; 3],
    pub total_used: u32,
}

/// Policy-admitted and budgeted L1 plan ready for L2 6-zone placement.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct L1Plan {
    pub target_model: TargetModelSpec,
    pub tenant_id: String,
    pub execution_id: String,
    pub state_revision: u64,
    pub policy: AttemptPolicy,
    pub attempt_taint: SecurityLabel,
    pub admitted_units: Vec<AdmittedUnit>,
    pub admitted_turns: Vec<AdmittedTurn>,
    pub omissions: Vec<OmissionRecord>,
    pub budget: BudgetAllocation,
}

/// Computes usable input budget after deducting `output_headroom + thinking_budget`.
/// Fails closed if headroom leaves zero or negative usable budget.
pub fn compute_usable_budget(spec: &TargetModelSpec) -> Result<u32, CompileError> {
    let effective_window = if spec.requested_budget == 0 {
        spec.context_window
    } else {
        spec.requested_budget.min(spec.context_window)
    };
    let reserved = spec.output_headroom.saturating_add(spec.thinking_budget);
    if reserved >= effective_window {
        return Err(CompileError::HeadroomExceedsWindow {
            effective_window,
            output_headroom: spec.output_headroom,
            thinking_budget: spec.thinking_budget,
        });
    }
    Ok(effective_window - reserved)
}

/// Strictly monotonic weighted integer water-filling over 3 optional zones.
///
/// Guarantees `alloc(B1)[z] <= alloc(B2)[z]` for all `B1 < B2` and all zones `z`,
/// redistributing capacity only when a zone's full demand is satisfied.
pub fn water_fill_integer(remaining: u32, demands: [u32; 3], weights: [u32; 3]) -> [u32; 3] {
    let mut alloc = [0u32; 3];
    let mut rem = remaining;

    loop {
        let mut active = [false; 3];
        let mut active_weight_sum = 0u32;
        for z in 0..3 {
            if alloc[z] < demands[z] && weights[z] > 0 {
                active[z] = true;
                active_weight_sum = active_weight_sum.saturating_add(weights[z]);
            }
        }
        if rem == 0 || active_weight_sum == 0 {
            break;
        }

        // Fast-forward full weighted rounds until within one round of a zone saturating.
        let mut min_full_rounds = rem / active_weight_sum;
        for z in 0..3 {
            if active[z] {
                let rounds_to_cap = (demands[z] - alloc[z]) / weights[z];
                min_full_rounds = min_full_rounds.min(rounds_to_cap);
            }
        }

        if min_full_rounds > 0 {
            for z in 0..3 {
                if active[z] {
                    let add = min_full_rounds * weights[z];
                    alloc[z] += add;
                    rem -= add;
                }
            }
            continue;
        }

        // Within one weighted cycle of saturation or exhaustion: step unit-by-unit in fixed
        // weighted order so B1 < B2 always executes an exact prefix of B2's steps.
        let mut progressed = false;
        'cycle: for z in 0..3 {
            if !active[z] {
                continue;
            }
            for _ in 0..weights[z] {
                if rem == 0 {
                    break 'cycle;
                }
                if alloc[z] < demands[z] {
                    alloc[z] += 1;
                    rem -= 1;
                    progressed = true;
                } else {
                    break;
                }
            }
        }
        if !progressed {
            break;
        }
    }

    alloc
}

fn validate_unit_alternates(unit: &SourceUnit) -> Result<(), CompileError> {
    if unit.verifiable_claim && !unit.alternates.is_empty() {
        return Err(CompileError::InvalidAlternateForm {
            unit_id: unit.id.clone(),
            detail: "verifiable claims must remain single-form (alternates forbidden)".into(),
        });
    }
    for alt in &unit.alternates {
        if alt.producer_digest_sha256.trim().is_empty() {
            return Err(CompileError::InvalidAlternateForm {
                unit_id: unit.id.clone(),
                detail: format!("alternate form {:?} lacks producer_digest_sha256", alt.form),
            });
        }
    }
    Ok(())
}

/// Evaluates `TurnGroup` history under IFC, redacting untrusted web parts when required.
fn evaluate_turn_group_ifc(
    group: &TurnGroup,
    policy: &AttemptPolicy,
    oracle: &dyn MeasureOracle,
) -> Result<AdmittedTurn, CompileError> {
    let mut updated_parts = Vec::with_capacity(group.parts.len());
    let mut redacted_parts = 0usize;
    let mut joined_label = group.aggregated_label.normalized();

    for part in &group.parts {
        let decision = evaluate_ifc(
            policy,
            &part.label,
            AtomClass::from_atom(&part.atom),
            RetentionClass::Required,
        );
        match decision {
            IfcDecision::RefuseRequired(reason) => {
                return Err(CompileError::RequiredRefusedByPolicy {
                    unit_id: part.id.clone(),
                    reason,
                });
            }
            IfcDecision::Omit(_) => {
                return Err(CompileError::RequiredRefusedByPolicy {
                    unit_id: part.id.clone(),
                    reason: IfcRefusalReason::NoExternalContentCaveat,
                });
            }
            IfcDecision::AdmitFull { .. } => {
                joined_label = joined_label.join(&part.label);
                updated_parts.push(part.clone());
            }
            IfcDecision::AdmitRedactedProjection { .. } => {
                redacted_parts += 1;
                joined_label = joined_label.join(&part.label);
                let mut cloned = part.clone();
                cloned.atom = project_atom(&part.atom, &part.id, &part.id, decision);
                updated_parts.push(cloned);
            }
        }
    }

    let projected_group = TurnGroup {
        turn_index: group.turn_index,
        parts: updated_parts,
        aggregated_label: joined_label,
    };
    let token_cost = oracle.measure_turn(&projected_group);
    Ok(AdmittedTurn {
        group: projected_group,
        token_cost,
        redacted_parts,
    })
}

struct OptionalCandidate {
    unit: SourceUnit,
    effective_atom: ContentAtom,
    full_cost: u32,
    redacted: bool,
    elided_standing: bool,
}

/// Lowers `L0ContextInput` through IFC admission, headroom reservation, fail-closed
/// mandatory checks, and strictly monotonic integer water-filling into `L1Plan`.
pub fn compile_l0_to_l1(
    input: &L0ContextInput,
    oracle: &dyn MeasureOracle,
) -> Result<L1Plan, CompileError> {
    validate_l0_input(input)?;
    let usable_input_budget = compute_usable_budget(&input.target_model)?;
    let fixed_overhead = oracle.measure_fixed_overhead(&input.target_model);

    let mut attempt_taint = SecurityLabel::bottom();
    let mut mandatory_units = Vec::new();
    let mut optional_by_zone: [Vec<OptionalCandidate>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut omissions = Vec::new();

    for unit in &input.units {
        validate_unit_alternates(unit)?;
        let ret_class = RetentionClass::from_retention(&unit.retention);
        let atom_class = AtomClass::from_atom(&unit.atom);
        let decision = evaluate_ifc(&input.policy, &unit.label, atom_class, ret_class);

        match (&unit.retention, decision) {
            (Retention::Required(_), IfcDecision::RefuseRequired(reason)) => {
                return Err(CompileError::RequiredRefusedByPolicy {
                    unit_id: unit.id.clone(),
                    reason,
                });
            }
            (Retention::Required(_), IfcDecision::Omit(_)) => {
                return Err(CompileError::RequiredRefusedByPolicy {
                    unit_id: unit.id.clone(),
                    reason: IfcRefusalReason::NoExternalContentCaveat,
                });
            }
            (
                Retention::Optional {
                    tier,
                    score_bp,
                    zone_hint,
                },
                IfcDecision::Omit(reason),
            ) => {
                omissions.push(OmissionRecord {
                    unit_id: unit.id.clone(),
                    zone: *zone_hint,
                    tier: *tier,
                    score_bp: *score_bp,
                    reason,
                });
            }
            (Retention::Optional { .. }, IfcDecision::RefuseRequired(_)) => {
                unreachable!("optional units never yield RefuseRequired");
            }
            (Retention::Required(_), d) => {
                let effective_atom = project_atom(&unit.atom, &unit.id, &unit.display_name, d);
                let token_cost = oracle.measure_atom(
                    &effective_atom,
                    &unit.display_name,
                    unit.tool_definition.is_some(),
                );
                let redacted = matches!(d, IfcDecision::AdmitRedactedProjection { .. });
                let elided_standing = matches!(
                    d,
                    IfcDecision::AdmitFull {
                        elide_standing: true
                    } | IfcDecision::AdmitRedactedProjection {
                        elide_standing: true,
                        ..
                    }
                );
                attempt_taint = attempt_taint.join(&unit.label);
                mandatory_units.push(AdmittedUnit {
                    unit: unit.clone(),
                    selected_form: RepresentationForm::Full,
                    effective_atom,
                    token_cost,
                    redacted,
                    elided_standing,
                });
            }
            (Retention::Optional { zone_hint, .. }, d) => {
                let effective_atom = project_atom(&unit.atom, &unit.id, &unit.display_name, d);
                let token_cost = oracle.measure_atom(
                    &effective_atom,
                    &unit.display_name,
                    unit.tool_definition.is_some(),
                );
                let redacted = matches!(d, IfcDecision::AdmitRedactedProjection { .. });
                let elided_standing = matches!(
                    d,
                    IfcDecision::AdmitFull {
                        elide_standing: true
                    } | IfcDecision::AdmitRedactedProjection {
                        elide_standing: true,
                        ..
                    }
                );
                optional_by_zone[zone_hint.index()].push(OptionalCandidate {
                    unit: unit.clone(),
                    effective_atom,
                    full_cost: token_cost,
                    redacted,
                    elided_standing,
                });
            }
        }
    }

    // Fail-closed mandatory check (required units only; history competes in SupplementalHistory)
    let mandatory_units_cost: u32 = mandatory_units.iter().map(|u| u.token_cost).sum();
    let mandatory_total = fixed_overhead.saturating_add(mandatory_units_cost);
    if mandatory_total > usable_input_budget {
        return Err(CompileError::MandatoryBudgetExceeded {
            required_tokens: mandatory_total,
            usable_budget: usable_input_budget,
        });
    }

    let remaining_after_mandatory = usable_input_budget - mandatory_total;

    // Sort optional units within each zone deterministically by (Reverse(tier), Reverse(score_bp), id)
    for zone_items in &mut optional_by_zone {
        zone_items.sort_by(|a, b| {
            let key_a = match a.unit.retention {
                Retention::Optional { tier, score_bp, .. } => {
                    (Reverse(tier), Reverse(score_bp), a.unit.id.as_str())
                }
                Retention::Required(_) => unreachable!(),
            };
            let key_b = match b.unit.retention {
                Retention::Optional { tier, score_bp, .. } => {
                    (Reverse(tier), Reverse(score_bp), b.unit.id.as_str())
                }
                Retention::Required(_) => unreachable!(),
            };
            key_a.cmp(&key_b)
        });
    }

    // Evaluate all TurnGroups through IFC; keep chronological order in history
    let mut candidate_turns = Vec::with_capacity(input.history.len());
    for group in &input.history {
        candidate_turns.push(evaluate_turn_group_ifc(group, &input.policy, oracle)?);
    }

    // Compute per-zone demands (history demand is added to SupplementalHistory zone 2)
    let turn_demand: u32 = candidate_turns.iter().map(|t| t.token_cost).sum();
    let mut demands = [0u32; 3];
    for z in 0..3 {
        demands[z] = optional_by_zone[z].iter().map(|c| c.full_cost).sum();
    }
    demands[OptionalZone::SupplementalHistory.index()] =
        demands[OptionalZone::SupplementalHistory.index()].saturating_add(turn_demand);

    // Weighted water-filling across optional zones: DurableFacts=4, MissionMemory=3, SupplementalHistory=3
    let weights = [4u32, 3u32, 3u32];
    let zone_caps = water_fill_integer(remaining_after_mandatory, demands, weights);

    let mut admitted_units = mandatory_units;
    let mut optional_used_by_zone = [0u32; 3];

    // Strict prefix admission per optional zone with narrow frontier boxes-and-glue
    for z in 0..3 {
        let zone = OptionalZone::ALL[z];
        let mut cap_left = zone_caps[z];
        let mut stopped = false;

        for OptionalCandidate {
            unit,
            effective_atom,
            full_cost,
            redacted,
            elided_standing,
        } in optional_by_zone[z].drain(..)
        {
            let (tier, score_bp) = match unit.retention {
                Retention::Optional { tier, score_bp, .. } => (tier, score_bp),
                Retention::Required(_) => unreachable!(),
            };

            if stopped {
                omissions.push(OmissionRecord {
                    unit_id: unit.id,
                    zone,
                    tier,
                    score_bp,
                    reason: OmissionReason::BudgetExceeded,
                });
                continue;
            }

            if full_cost <= cap_left {
                cap_left -= full_cost;
                optional_used_by_zone[z] += full_cost;
                attempt_taint = attempt_taint.join(&unit.label);
                admitted_units.push(AdmittedUnit {
                    unit,
                    selected_form: RepresentationForm::Full,
                    effective_atom,
                    token_cost: full_cost,
                    redacted,
                    elided_standing,
                });
                continue;
            }

            // Narrow boxes-and-glue: ONLY allowed when verifiable_claim == false and alternates exist.
            // To preserve strict monotonicity across all B1 < B2, downgrading to an alternate form
            // marks the zone frontier and halts admission of any lower-priority items.
            if !unit.verifiable_claim && !unit.alternates.is_empty() && !redacted {
                if let Some((alt_form, alt_atom, alt_cost)) =
                    select_richest_fitting_alternate(&unit, &input.policy, oracle, cap_left)
                {
                    cap_left -= alt_cost;
                    optional_used_by_zone[z] += alt_cost;
                    attempt_taint = attempt_taint.join(&unit.label);
                    admitted_units.push(AdmittedUnit {
                        unit,
                        selected_form: alt_form,
                        effective_atom: alt_atom,
                        token_cost: alt_cost,
                        redacted,
                        elided_standing,
                    });
                    stopped = true;
                    continue;
                }
            }

            // Strict monotonic prefix stop: never skip an oversized higher-priority item
            stopped = true;
            omissions.push(OmissionRecord {
                unit_id: unit.id,
                zone,
                tier,
                score_bp,
                reason: OmissionReason::BudgetExceeded,
            });
        }
    }

    // Admit newest suffix of atomic TurnGroups from remaining SupplementalHistory budget
    let hist_idx = OptionalZone::SupplementalHistory.index();
    let mut hist_cap_left = zone_caps[hist_idx].saturating_sub(optional_used_by_zone[hist_idx]);
    let mut kept_rev = Vec::new();
    for turn in candidate_turns.into_iter().rev() {
        if turn.token_cost <= hist_cap_left {
            hist_cap_left -= turn.token_cost;
            optional_used_by_zone[hist_idx] += turn.token_cost;
            attempt_taint = attempt_taint.join(&turn.group.aggregated_label);
            kept_rev.push(turn);
        } else {
            // Strict contiguous suffix stop: never drop an intermediate turn leaving older turns
            break;
        }
    }
    kept_rev.reverse();
    let admitted_turns = kept_rev;

    let optional_total_used: u32 = optional_used_by_zone.iter().sum();
    let total_used = mandatory_total.saturating_add(optional_total_used);

    Ok(L1Plan {
        target_model: input.target_model.clone(),
        tenant_id: input.tenant_id.clone(),
        execution_id: input.execution_id.clone(),
        state_revision: input.state_revision,
        policy: input.policy.clone(),
        attempt_taint,
        admitted_units,
        admitted_turns,
        omissions,
        budget: BudgetAllocation {
            usable_input_budget,
            fixed_overhead,
            mandatory_used: mandatory_units_cost,
            optional_allocated_by_zone: zone_caps,
            optional_used_by_zone,
            total_used,
        },
    })
}

fn select_richest_fitting_alternate(
    unit: &SourceUnit,
    policy: &AttemptPolicy,
    oracle: &dyn MeasureOracle,
    cap_left: u32,
) -> Option<(RepresentationForm, ContentAtom, u32)> {
    let mut alts: Vec<&AlternateForm> = unit.alternates.iter().collect();
    alts.sort_by_key(|a| Reverse(a.form));
    for alt in alts {
        let decision = evaluate_ifc(
            policy,
            &unit.label,
            AtomClass::from_atom(&alt.atom),
            RetentionClass::Optional,
        );
        let projected = project_atom(&alt.atom, &unit.id, &unit.display_name, decision);
        let cost = oracle.measure_atom(&projected, &unit.display_name, unit.tool_definition.is_some());
        if cost <= cap_left {
            return Some((alt.form, projected, cost));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l0::{
        AuthorityTier, ConsumerProfile, DisclosureScope, EncryptionScope, FactBlock, FactStatus,
        ProvenanceOrigin, ProviderTarget, RequiredReason, RiskTier,
    };
    use std::collections::BTreeSet;

    fn sample_model(requested_budget: u32) -> TargetModelSpec {
        TargetModelSpec {
            provider: ProviderTarget::Anthropic,
            model_id: "claude-sonnet-4-5".into(),
            context_window: 100_000,
            requested_budget,
            output_headroom: 4_000,
            thinking_budget: 2_000,
            durable_zone_quantum: 4_096,
        }
    }

    fn clean_label() -> SecurityLabel {
        SecurityLabel {
            authority: AuthorityTier::AuthoritativeFact,
            disclosure: DisclosureScope::Internal,
            provenance: ProvenanceOrigin::TrustedDeterministic,
            content_key_ids: vec!["k-1".into()],
            encryption_scope: EncryptionScope::Tenant,
        }
    }

    fn make_optional_unit(id: &str, tier: PriorityTier, score_bp: u16, zone: OptionalZone, text_len: usize) -> SourceUnit {
        SourceUnit {
            id: id.into(),
            display_name: id.into(),
            authority: AuthorityTier::MemoryItem,
            label: clean_label(),
            retention: Retention::Optional {
                tier,
                score_bp,
                zone_hint: zone,
            },
            verifiable_claim: false,
            atom: ContentAtom::Text("x".repeat(text_len)),
            alternates: vec![],
            tool_definition: None,
        }
    }

    #[test]
    fn headroom_reservation_fails_closed() {
        let mut model = sample_model(5_000);
        model.output_headroom = 4_000;
        model.thinking_budget = 1_000;
        let err = compute_usable_budget(&model).unwrap_err();
        assert!(matches!(err, CompileError::HeadroomExceedsWindow { .. }));
    }

    #[test]
    fn mandatory_over_budget_fails_closed() {
        let input = L0ContextInput {
            schema_version: 1,
            tenant_id: "t1".into(),
            execution_id: "e1".into(),
            target_model: sample_model(6_100), // usable = 100
            consumer: ConsumerProfile::AgentExecution,
            policy: AttemptPolicy {
                irreversible_actions: false,
                risk_level: RiskTier::Low,
                disclosure_caveats: vec![],
                blind_evaluation: false,
                hired_delegation: false,
            },
            state_revision: 1,
            units: vec![SourceUnit {
                id: "sys".into(),
                display_name: "System".into(),
                authority: AuthorityTier::SystemInstruction,
                label: SecurityLabel::bottom(),
                retention: Retention::Required(RequiredReason::SystemLayer),
                verifiable_claim: true,
                atom: ContentAtom::Text("A".repeat(1200)),
                alternates: vec![],
                tool_definition: None,
            }],
            history: vec![],
        };
        let err = compile_l0_to_l1(&input, &FramingAwareOracle::default()).unwrap_err();
        assert!(matches!(err, CompileError::MandatoryBudgetExceeded { .. }));
    }

    #[test]
    fn strict_budget_monotonicity_across_hundreds_of_budgets() {
        let mut units = vec![SourceUnit {
            id: "req-sys".into(),
            display_name: "System".into(),
            authority: AuthorityTier::SystemInstruction,
            label: SecurityLabel::bottom(),
            retention: Retention::Required(RequiredReason::SystemLayer),
            verifiable_claim: true,
            atom: ContentAtom::Text("Follow policy.".into()),
            alternates: vec![],
            tool_definition: None,
        }];

        // Create heterogeneous optional units including oversized high-priority items and alternates
        let mut u_alt = make_optional_unit("alt-doc", PriorityTier::P1High, 700, OptionalZone::MissionMemory, 800);
        u_alt.alternates = vec![
            AlternateForm {
                form: RepresentationForm::Compact,
                atom: ContentAtom::Text("short".into()),
                producer_digest_sha256: "deadbeef".into(),
            },
            AlternateForm {
                form: RepresentationForm::Medium,
                atom: ContentAtom::Text("medium summary text".repeat(10)),
                producer_digest_sha256: "cafebabe".into(),
            },
        ];
        units.push(u_alt);

        units.push(make_optional_unit("f-1", PriorityTier::P0Critical, 900, OptionalZone::DurableFacts, 200));
        units.push(make_optional_unit("f-2", PriorityTier::P1High, 800, OptionalZone::DurableFacts, 600));
        units.push(make_optional_unit("f-3", PriorityTier::P2Normal, 500, OptionalZone::DurableFacts, 40));
        units.push(make_optional_unit("m-1", PriorityTier::P0Critical, 950, OptionalZone::MissionMemory, 180));
        units.push(make_optional_unit("m-2", PriorityTier::P2Normal, 400, OptionalZone::MissionMemory, 120));
        units.push(make_optional_unit("h-1", PriorityTier::P1High, 600, OptionalZone::SupplementalHistory, 160));

        struct BudgetSnapshot {
            budget: u32,
            ids: BTreeSet<String>,
            forms: Vec<(String, RepresentationForm)>,
        }

        let oracle = FramingAwareOracle::default();
        let mut prev_selected: Option<BudgetSnapshot> = None;

        for extra in (60..=1600).step_by(17) {
            let input = L0ContextInput {
                schema_version: 1,
                tenant_id: "t1".into(),
                execution_id: "e1".into(),
                target_model: sample_model(6_000 + extra),
                consumer: ConsumerProfile::AgentExecution,
                policy: AttemptPolicy {
                    irreversible_actions: false,
                    risk_level: RiskTier::Low,
                    disclosure_caveats: vec![],
                    blind_evaluation: false,
                    hired_delegation: false,
                },
                state_revision: 1,
                units: units.clone(),
                history: vec![],
            };

            let plan = compile_l0_to_l1(&input, &oracle).unwrap();
            let current_ids: BTreeSet<String> = plan
                .admitted_units
                .iter()
                .map(|u| u.unit.id.clone())
                .collect();
            let current_forms: Vec<(String, RepresentationForm)> = plan
                .admitted_units
                .iter()
                .map(|u| (u.unit.id.clone(), u.selected_form))
                .collect();

            if let Some(prev) = &prev_selected {
                assert!(
                    prev.ids.is_subset(&current_ids),
                    "monotonicity violated from B1={} to B2={}: {:?} not subset of {:?}",
                    prev.budget,
                    6_000 + extra,
                    prev.ids,
                    current_ids
                );
                for (id, prev_form) in &prev.forms {
                    let cur_form = current_forms
                        .iter()
                        .find(|(cid, _)| cid == id)
                        .map(|(_, f)| *f)
                        .unwrap();
                    assert!(
                        cur_form >= *prev_form,
                        "representation downgraded as budget grew for {id}: {prev_form:?} -> {cur_form:?}"
                    );
                }
            }
            prev_selected = Some(BudgetSnapshot {
                budget: 6_000 + extra,
                ids: current_ids,
                forms: current_forms,
            });
        }
    }

    #[test]
    fn verifiable_claim_forbids_alternate_forms() {
        let input = L0ContextInput {
            schema_version: 1,
            tenant_id: "t1".into(),
            execution_id: "e1".into(),
            target_model: sample_model(16_000),
            consumer: ConsumerProfile::AgentExecution,
            policy: AttemptPolicy {
                irreversible_actions: false,
                risk_level: RiskTier::Low,
                disclosure_caveats: vec![],
                blind_evaluation: false,
                hired_delegation: false,
            },
            state_revision: 1,
            units: vec![SourceUnit {
                id: "claim-1".into(),
                display_name: "Verified Claim".into(),
                authority: AuthorityTier::AuthoritativeFact,
                label: clean_label(),
                retention: Retention::Optional {
                    tier: PriorityTier::P0Critical,
                    score_bp: 900,
                    zone_hint: OptionalZone::DurableFacts,
                },
                verifiable_claim: true,
                atom: ContentAtom::Fact(FactBlock {
                    fact_id: "f1".into(),
                    statement: "Immutable claim".into(),
                    status: FactStatus::Verified,
                    standing_score_bp: None,
                    metadata: serde_json::json!({}),
                }),
                alternates: vec![AlternateForm {
                    form: RepresentationForm::Compact,
                    atom: ContentAtom::Text("short".into()),
                    producer_digest_sha256: "abc".into(),
                }],
                tool_definition: None,
            }],
            history: vec![],
        };
        let err = compile_l0_to_l1(&input, &FramingAwareOracle::default()).unwrap_err();
        assert!(matches!(err, CompileError::InvalidAlternateForm { .. }));
    }
}
