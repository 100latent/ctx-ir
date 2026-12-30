//! The pinned group: units that share a cap of their own and are each kept whole or left
//! out, before the ordinary filling (see [`crate::l0::PinnedGroup`]).

use super::admit::{Admission, OptionalCandidate};
use super::budget::checked_sum_u32;
use super::{AdmittedUnit, CompileError, OmissionRecord};
use crate::ifc::OmissionReason;
use crate::l0::{canonical_atom_digest, OptionalZone, PinnedGroup, Retention};

/// What the group's optional units came to.
#[derive(Default)]
pub(super) struct PinnedSelection {
    /// The units kept, in the group's order.
    pub(super) units: Vec<AdmittedUnit>,
    pub(super) omissions: Vec<OmissionRecord>,
    /// Tokens of `units`.
    pub(super) used: u32,
}

/// Takes the group's optional units out of `admission` and keeps, in the group's order,
/// each one that still fits whole in both the group's cap and `room`, the budget left
/// after mandatory content. One that does not fit is left out and the next is tried.
///
/// The group's required units are kept whatever happens here; they use up the cap first,
/// and measuring over it fails closed. A unit policy or lineage already left out is
/// passed over.
pub(super) fn select_pinned(
    group: Option<&PinnedGroup>,
    admission: &mut Admission,
    room: u32,
) -> Result<PinnedSelection, CompileError> {
    let mut out = PinnedSelection::default();
    let Some(group) = group else {
        return Ok(out);
    };
    let in_group = |unit: &&AdmittedUnit| group.unit_ids.contains(&unit.unit_id);
    let required = admission.mandatory_units.iter().filter(in_group);
    let required_tokens =
        checked_sum_u32(required.map(|u| u.token_cost)).unwrap_or(u32::MAX);
    let mut left = group
        .max_tokens
        .checked_sub(required_tokens)
        .ok_or(CompileError::PinnedGroupOverCap {
            required_tokens,
            max_tokens: group.max_tokens,
        })?
        .min(room);

    for id in &group.unit_ids {
        let Some((zone, OptionalCandidate { mut unit, .. })) = take(admission, id) else {
            continue;
        };
        if unit.token_cost <= left {
            left -= unit.token_cost;
            out.used += unit.token_cost;
            unit.producer_digest_sha256 = Some(canonical_atom_digest(&unit.effective_atom)?);
            out.units.push(unit);
        } else if let Retention::Optional { tier, score_bp, .. } = unit.retention {
            out.omissions.push(OmissionRecord {
                unit_id: unit.unit_id,
                zone,
                tier,
                score_bp,
                reason: OmissionReason::BudgetExceeded,
            });
        }
    }
    Ok(out)
}

/// Removes the optional candidate `id` from its zone.
fn take(admission: &mut Admission, id: &str) -> Option<(OptionalZone, OptionalCandidate)> {
    let zones = OptionalZone::ALL.iter().zip(&mut admission.optional_by_zone);
    for (zone, candidates) in zones {
        if let Some(at) = candidates.iter().position(|c| c.unit.unit_id == id) {
            return Some((*zone, candidates.remove(at)));
        }
    }
    None
}
