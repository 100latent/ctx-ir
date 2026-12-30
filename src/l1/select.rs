//! Selection: which admitted optional units and turns fit their zone's cap.

use super::admit::{omitted_turn, Admission, OptionalCandidate};
use super::pinned::PinnedSelection;
use super::{AdmittedTurn, AdmittedUnit, CompileError, MeasureOracle, OmissionRecord};
use crate::compaction::without_reasoning;
use crate::ifc::{
    evaluate_ifc, project_atom, AtomClass, IfcDecision, OmissionReason, RetentionClass,
};
use crate::l0::{
    canonical_atom_digest, AlternateForm, AttemptPolicy, L0ContextInput, OptionalZone,
    PriorityTier, Retention, SecurityLabel,
};
use std::cmp::Reverse;

/// What goes in the plan, and what was left out.
pub(super) struct Selection {
    pub(super) units: Vec<AdmittedUnit>,
    pub(super) turns: Vec<AdmittedTurn>,
    pub(super) omissions: Vec<OmissionRecord>,
    pub(super) attempt_taint: SecurityLabel,
    pub(super) used_by_zone: [u32; 4],
}

/// Fills each zone up to its cap in priority order, then history from the newest turn
/// back. Mandatory units, pinned turns and what the pinned group kept stay as they are.
pub(super) fn select(
    input: &L0ContextInput,
    oracle: &dyn MeasureOracle,
    admission: Admission,
    pinned: PinnedSelection,
    zone_caps: [u32; 4],
) -> Result<Selection, CompileError> {
    let Admission {
        mandatory_units: mut units,
        mut optional_by_zone,
        history,
        mut omissions,
        mandatory_taint: mut attempt_taint,
    } = admission;
    let mut used_by_zone = [0u32; 4];

    for unit in &pinned.units {
        attempt_taint = attempt_taint.join(&unit.label);
    }
    units.extend(pinned.units);
    omissions.extend(pinned.omissions);

    // Sort optional units within each zone deterministically by (Reverse(tier), Reverse(score_bp), unit_id)
    for zone_items in &mut optional_by_zone {
        zone_items.sort_by(|a, b| {
            let (tier_a, score_a) = optional_rank(&a.unit.retention);
            let (tier_b, score_b) = optional_rank(&b.unit.retention);
            (Reverse(tier_a), Reverse(score_a), a.unit.unit_id.as_str()).cmp(&(
                Reverse(tier_b),
                Reverse(score_b),
                b.unit.unit_id.as_str(),
            ))
        });
    }

    for (z, candidates) in optional_by_zone.into_iter().enumerate() {
        let mut cap_left = zone_caps[z];
        // The first unit that does not fit in full ends its zone, even if a later one
        // would fit: a larger budget then never drops a unit a smaller one kept.
        let mut stopped = false;
        for OptionalCandidate {
            mut unit,
            alternates,
        } in candidates
        {
            let fits = if stopped {
                false
            } else if unit.token_cost <= cap_left {
                unit.producer_digest_sha256 = Some(canonical_atom_digest(&unit.effective_atom)?);
                true
            } else {
                stopped = true;
                degrade_to_alternate(&mut unit, &alternates, &input.policy, oracle, cap_left)?
            };
            if fits {
                cap_left -= unit.token_cost;
                used_by_zone[z] += unit.token_cost;
                attempt_taint = attempt_taint.join(&unit.label);
                units.push(unit);
            } else {
                let (tier, score_bp) = optional_rank(&unit.retention);
                omissions.push(OmissionRecord {
                    unit_id: unit.unit_id,
                    zone: OptionalZone::ALL[z],
                    tier,
                    score_bp,
                    reason: OmissionReason::BudgetExceeded,
                });
            }
        }
    }

    // Admit newest contiguous suffix of atomic TurnGroups using independent TurnHistory slot [3],
    // always ending with the pinned latest turn (already paid for as mandatory).
    let mut hist_cap_left = zone_caps[3];
    let mut kept_rev = Vec::new();
    let pinned_count = history.pinned.len();
    for pinned in history.pinned.into_iter().rev() {
        kept_rev.push(pinned);
    }
    let mut dropped_turns = history.refused;
    let mut stopped_history = false;
    for turn in history.candidates.into_iter().rev() {
        if !stopped_history && turn.token_cost <= hist_cap_left {
            hist_cap_left -= turn.token_cost;
            used_by_zone[3] += turn.token_cost;
            kept_rev.push(turn);
        } else {
            stopped_history = true;
            dropped_turns.push(omitted_turn(
                turn.group.turn_index,
                OmissionReason::BudgetExceeded,
            ));
        }
    }
    kept_rev.reverse();
    // The oldest kept turn must open with user text. Drop leading assistant-opening
    // turns from the optional part of the suffix (pinned turns already start on a user
    // group when one exists). This keeps admission monotone in the budget: a larger
    // budget keeps a longer suffix, whose first user-opening group is no later.
    let mut leading_trim = 0usize;
    while leading_trim < kept_rev.len().saturating_sub(pinned_count)
        && !kept_rev[leading_trim].group.starts_with_user()
    {
        leading_trim += 1;
    }
    for trimmed in kept_rev.drain(..leading_trim) {
        used_by_zone[3] -= trimmed.token_cost;
        dropped_turns.push(omitted_turn(
            trimmed.group.turn_index,
            OmissionReason::BudgetExceeded,
        ));
    }
    for kept in &kept_rev {
        attempt_taint = attempt_taint.join(&kept.group.aggregated_label);
    }
    if !dropped_turns.is_empty() && crate::replay::needs_unchanged_history(&input.target_model) {
        // The budget keeps counting what is removed here, so what is kept never depends on
        // how much reasoning a dropped turn takes with it.
        kept_rev.retain_mut(|turn| {
            if let Some(stripped) = without_reasoning(&turn.group) {
                if stripped.parts.is_empty() {
                    dropped_turns.push(omitted_turn(
                        turn.group.turn_index,
                        OmissionReason::BudgetExceeded,
                    ));
                    return false;
                }
                turn.group = stripped;
            }
            true
        });
    }
    dropped_turns.sort_by_key(|o| o.score_bp);
    omissions.extend(dropped_turns);

    Ok(Selection {
        units,
        turns: kept_rev,
        omissions,
        attempt_taint,
        used_by_zone,
    })
}

/// Priority rank of an optional candidate. Only optional units become candidates, so the
/// `Required` arm is defensive: it ranks first instead of panicking.
fn optional_rank(retention: &Retention) -> (PriorityTier, u16) {
    match retention {
        Retention::Optional { tier, score_bp, .. } => (*tier, *score_bp),
        Retention::Required(_) => (PriorityTier::P0Critical, u16::MAX),
    }
}

/// Switches `unit` to its richest alternate form that costs at most `cap_left`. Returns
/// whether it did. Verifiable claims and redacted units are never degraded.
fn degrade_to_alternate(
    unit: &mut AdmittedUnit,
    alternates: &[AlternateForm],
    policy: &AttemptPolicy,
    oracle: &dyn MeasureOracle,
    cap_left: u32,
) -> Result<bool, CompileError> {
    if unit.verifiable_claim || unit.redacted {
        return Ok(false);
    }
    let mut richest_first: Vec<&AlternateForm> = alternates.iter().collect();
    richest_first.sort_by_key(|a| Reverse(a.form));
    for alt in richest_first {
        let decision = evaluate_ifc(
            policy,
            &unit.label,
            AtomClass::from_atom(&alt.atom, unit.effective_tool.is_some()),
            RetentionClass::Optional,
        );
        // An alternate is a degraded copy of the same content under the same label, so it
        // gets the same verdict as the unit: admitted in full. Should a rule ever judge it
        // differently, the alternate is skipped rather than passed through unprojected.
        let IfcDecision::AdmitFull { elide_standing } = decision else {
            continue;
        };
        let projected = project_atom(&alt.atom, &unit.unit_id, &unit.display_name, decision);
        let cost = oracle.measure_unit(
            &projected,
            &unit.display_name,
            unit.effective_tool.as_ref(),
            unit.label.provenance,
        );
        if cost <= cap_left {
            unit.selected_form = alt.form;
            unit.producer_digest_sha256 = Some(canonical_atom_digest(&projected)?);
            unit.effective_atom = projected;
            unit.token_cost = cost;
            unit.elided_standing = elide_standing;
            return Ok(true);
        }
    }
    Ok(false)
}
