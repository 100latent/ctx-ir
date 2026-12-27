//! Admission: which units and history turns IFC lets into the plan, and in what form.
//! Budget is not considered here.

use super::{AdmittedTurn, AdmittedUnit, CompileError, MeasureOracle, OmissionRecord};
use crate::ifc::{
    evaluate_ifc, project_atom, project_turn_group, AtomClass, IfcDecision, IfcRefusalReason,
    OmissionReason, RetentionClass,
};
use crate::l0::{
    canonical_atom_digest, AlternateForm, AttemptPolicy, L0ContextInput, OptionalZone,
    PriorityTier, ProvenanceOrigin, ProviderTarget, RepresentationForm, Retention, SecurityLabel,
    SourceUnit, TurnGroup,
};
use std::collections::HashSet;

/// Everything IFC admitted, split by whether the budget may drop it.
pub(super) struct Admission {
    pub(super) mandatory_units: Vec<AdmittedUnit>,
    /// Optional units by [`OptionalZone::index`], in input order.
    pub(super) optional_by_zone: [Vec<OptionalCandidate>; 3],
    pub(super) history: AdmittedHistory,
    /// Optional units policy omitted.
    pub(super) omissions: Vec<OmissionRecord>,
    /// Join of the mandatory units' labels.
    pub(super) mandatory_taint: SecurityLabel,
}

/// An optional unit admitted in full form, with the alternates it may degrade to. The
/// unit's producer digest is filled in only if it is selected.
pub(super) struct OptionalCandidate {
    pub(super) unit: AdmittedUnit,
    pub(super) alternates: Vec<AlternateForm>,
}

/// Projected history, oldest first within each list.
pub(super) struct AdmittedHistory {
    /// The newest turns, always kept.
    pub(super) pinned: Vec<AdmittedTurn>,
    /// Older turns the budget may drop.
    pub(super) candidates: Vec<AdmittedTurn>,
    /// Turns policy omitted, all older than `candidates`.
    pub(super) refused: Vec<OmissionRecord>,
}

/// Runs IFC over every unit, then over history.
pub(super) fn admit(
    input: &L0ContextInput,
    oracle: &dyn MeasureOracle,
) -> Result<Admission, CompileError> {
    let mut mandatory_taint = SecurityLabel::bottom();
    let mut mandatory_units = Vec::new();
    let mut optional_by_zone: [Vec<OptionalCandidate>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut omissions = Vec::new();

    for unit in &input.units {
        validate_unit_alternates(unit)?;
        let ret_class = RetentionClass::from_retention(&unit.retention);
        let atom_class = AtomClass::from_atom(&unit.atom, unit.tool_definition.is_some());
        let decision = evaluate_ifc(&input.policy, &unit.label, atom_class, ret_class);

        match unit.retention {
            Retention::Required(_) => {
                let refusal = match decision {
                    IfcDecision::RefuseRequired(reason) => Some(reason),
                    IfcDecision::Omit(_) => Some(IfcRefusalReason::NoExternalContentCaveat),
                    IfcDecision::AdmitFull { .. } | IfcDecision::AdmitRedactedProjection { .. } => {
                        None
                    }
                };
                if let Some(reason) = refusal {
                    return Err(CompileError::RequiredRefusedByPolicy {
                        unit_id: unit.id.clone(),
                        reason,
                    });
                }
                let mut admitted = project_unit(unit, decision, oracle);
                admitted.producer_digest_sha256 =
                    Some(canonical_atom_digest(&admitted.effective_atom)?);
                mandatory_taint = mandatory_taint.join(&unit.label);
                mandatory_units.push(admitted);
            }
            Retention::Optional {
                tier,
                score_bp,
                zone_hint,
            } => {
                let omitted = match decision {
                    IfcDecision::Omit(reason) => Some(reason),
                    // `evaluate_ifc` never refuses an optional unit, but if it ever did, the
                    // safe outcome is to omit it rather than abort the library caller.
                    IfcDecision::RefuseRequired(_) => Some(OmissionReason::CaveatRefused),
                    IfcDecision::AdmitFull { .. } | IfcDecision::AdmitRedactedProjection { .. } => {
                        None
                    }
                };
                if let Some(reason) = omitted {
                    omissions.push(OmissionRecord {
                        unit_id: unit.id.clone(),
                        zone: zone_hint,
                        tier,
                        score_bp,
                        reason,
                    });
                } else {
                    optional_by_zone[zone_hint.index()].push(OptionalCandidate {
                        unit: project_unit(unit, decision, oracle),
                        alternates: unit.alternates.clone(),
                    });
                }
            }
        }
    }

    Ok(Admission {
        mandatory_units,
        optional_by_zone,
        history: admit_history(input, oracle)?,
        omissions,
        mandatory_taint,
    })
}

/// Projects a unit IFC admitted into its full form and measures it. Leaves
/// `producer_digest_sha256` empty.
fn project_unit(
    unit: &SourceUnit,
    decision: IfcDecision,
    oracle: &dyn MeasureOracle,
) -> AdmittedUnit {
    let effective_atom = project_atom(&unit.atom, &unit.id, &unit.display_name, decision);
    let effective_tool = if matches!(decision, IfcDecision::AdmitFull { .. }) {
        unit.tool_definition.clone()
    } else {
        None
    };
    let token_cost = oracle.measure_unit(
        &effective_atom,
        &unit.display_name,
        effective_tool.as_ref(),
        unit.label.provenance,
    );
    AdmittedUnit {
        unit_id: unit.id.clone(),
        display_name: unit.display_name.clone(),
        authority: unit.authority,
        label: unit.label.normalized(),
        retention: unit.retention,
        verifiable_claim: unit.verifiable_claim,
        producer_digest_sha256: None,
        selected_form: RepresentationForm::Full,
        effective_atom,
        effective_tool,
        token_cost,
        redacted: matches!(decision, IfcDecision::AdmitRedactedProjection { .. }),
        elided_standing: matches!(
            decision,
            IfcDecision::AdmitFull {
                elide_standing: true
            } | IfcDecision::AdmitRedactedProjection {
                elide_standing: true,
                ..
            }
        ),
    }
}

/// Runs IFC over history and splits it into pinned, optional and refused turns.
fn admit_history(
    input: &L0ContextInput,
    oracle: &dyn MeasureOracle,
) -> Result<AdmittedHistory, CompileError> {
    // Tool names declared by trusted catalog entries are not attacker-controlled, so a
    // redacted tool call may keep its name when it matches one of them.
    let known_tools: HashSet<String> = input
        .units
        .iter()
        .filter(|u| u.label.provenance == ProvenanceOrigin::TrustedDeterministic)
        .filter_map(|u| u.tool_definition.as_ref().map(|t| t.name.clone()))
        .collect();
    let projected_turns: Vec<Result<AdmittedTurn, CompileError>> = input
        .history
        .iter()
        .map(|group| {
            evaluate_turn_group_ifc(
                group,
                &input.policy,
                &known_tools,
                input.target_model.provider,
                oracle,
            )
        })
        .collect();
    // The newest TurnGroup is the request being answered (the latest user turn or tool
    // results). It is always required: dropping it would yield a request with no question.
    // When it opens on the assistant side (for example a tool call with its results), the
    // pin reaches back to the nearest group that opens with user text, so the kept
    // history never starts with an assistant message.
    let pin_start = projected_turns
        .iter()
        .zip(&input.history)
        .rposition(|(projected, raw)| match projected {
            Ok(t) => t.group.starts_with_user(),
            Err(_) => raw.starts_with_user(),
        })
        .unwrap_or(projected_turns.len().saturating_sub(1));
    // Policy refusing a pinned turn fails the compile. An older turn is optional, so a
    // refused one is omitted instead, along with everything before it: kept history is
    // always a contiguous run, never a conversation with a hole in it.
    let mut candidate_turns = Vec::with_capacity(projected_turns.len());
    let mut refused_turns = Vec::new();
    let mut pin_offset = pin_start;
    for (idx, projected) in projected_turns.into_iter().enumerate() {
        match projected {
            Ok(turn) if turn.group.parts.is_empty() => {
                // Reasoning-only turn whose parts were all dropped (cross-provider or redacted).
                if idx < pin_start {
                    pin_offset = pin_offset.saturating_sub(1);
                }
            }
            Ok(turn) => candidate_turns.push(turn),
            Err(CompileError::RequiredRefusedByPolicy { reason, .. }) if idx < pin_start => {
                let reason = match reason {
                    IfcRefusalReason::HiredDelegationConfidential => {
                        OmissionReason::ConfidentialDelegationBlocked
                    }
                    IfcRefusalReason::HiredDelegationPrivateWithOutside => {
                        OmissionReason::HiredDelegationMixBlocked
                    }
                    IfcRefusalReason::SecretContent => OmissionReason::SecretExcluded,
                    _ => OmissionReason::CaveatRefused,
                };
                candidate_turns.clear();
                refused_turns.clear();
                refused_turns.extend(
                    input.history[..=idx]
                        .iter()
                        .map(|g| omitted_turn(g.turn_index, reason)),
                );
                pin_offset = pin_start - (idx + 1);
            }
            Err(e) => return Err(e),
        }
    }
    let pin_start = pin_offset.min(candidate_turns.len());
    let mut pinned_turns: Vec<AdmittedTurn> = if candidate_turns.is_empty() {
        Vec::new()
    } else {
        candidate_turns.split_off(pin_start)
    };
    if pinned_turns.is_empty() {
        if let Some(last) = candidate_turns.pop() {
            pinned_turns.push(last);
        }
    }
    Ok(AdmittedHistory {
        pinned: pinned_turns,
        candidates: candidate_turns,
        refused: refused_turns,
    })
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
        let actual_digest = canonical_atom_digest(&alt.atom)?;
        if actual_digest != alt.producer_digest_sha256 {
            return Err(CompileError::InvalidAlternateForm {
                unit_id: unit.id.clone(),
                detail: format!(
                    "alternate form {:?} producer_digest_sha256 mismatch: expected {actual_digest}, got {}",
                    alt.form, alt.producer_digest_sha256
                ),
            });
        }
    }
    Ok(())
}

/// Evaluates `TurnGroup` history under IFC. Each part is judged under the group's
/// aggregated label joined with its own, and redacted tool-call pairs keep matching
/// opaque call IDs (see [`project_turn_group`]).
fn evaluate_turn_group_ifc(
    group: &TurnGroup,
    policy: &AttemptPolicy,
    known_tools: &HashSet<String>,
    target: ProviderTarget,
    oracle: &dyn MeasureOracle,
) -> Result<AdmittedTurn, CompileError> {
    let projected = project_turn_group(group, policy, known_tools, target)
        .map_err(|(unit_id, reason)| CompileError::RequiredRefusedByPolicy { unit_id, reason })?;
    let token_cost = oracle.measure_turn(&projected.group);
    Ok(AdmittedTurn {
        group: projected.group,
        token_cost,
        redacted_parts: projected.redacted_parts,
    })
}

/// The omission record of a history turn.
pub(super) fn omitted_turn(turn_index: u32, reason: OmissionReason) -> OmissionRecord {
    OmissionRecord {
        unit_id: format!("turn:{turn_index}"),
        zone: OptionalZone::SupplementalHistory,
        tier: PriorityTier::P0Critical,
        score_bp: turn_index.min(u32::from(u16::MAX)) as u16,
        reason,
    }
}
