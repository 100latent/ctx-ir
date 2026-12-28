//! Budgeting: the usable input budget, the fail-closed mandatory check, and the split of
//! what remains between the optional zones.

use super::admit::Admission;
use super::{CompileError, MeasureOracle};
use crate::l0::{ContentAtom, L0ContextInput, ProvenanceOrigin, TargetModelSpec};

/// Water-filling weights of `[DurableFacts, MissionMemory, SupplementalHistoryUnits, TurnHistory]`.
const ZONE_WEIGHTS: [u32; 4] = [4, 3, 2, 3];

/// The budget split that selection works within.
pub(super) struct Budget {
    /// Tokens of mandatory units and pinned turns.
    pub(super) mandatory_used: u32,
    /// `mandatory_used` plus the fixed overhead.
    pub(super) mandatory_total: u32,
    /// Cap per slot: `[DurableFacts, MissionMemory, SupplementalHistoryUnits, TurnHistory]`.
    pub(super) zone_caps: [u32; 4],
}

/// Tokens every request to this target pays, whatever is selected.
pub(super) fn measure_fixed(input: &L0ContextInput, oracle: &dyn MeasureOracle) -> u32 {
    let tool_count = input
        .units
        .iter()
        .filter(|u| u.tool_definition.is_some())
        .count();
    // The opening turn is reserved whether or not it is sent: whether the conversation
    // ends up empty is only known after budgeting.
    let opening_turn_cost = input.opening_turn.as_ref().map_or(0, |text| {
        oracle.measure_unit(
            &ContentAtom::Text(text.clone()),
            "opening_turn",
            None,
            ProvenanceOrigin::TrustedDeterministic,
        )
    });
    let server_tools_cost = if input.server_tools.is_empty() {
        0
    } else {
        let mut cost = input.server_tools.iter().fold(0u32, |acc, st| {
            let json = serde_json::to_string(st).unwrap_or_default();
            acc.saturating_add(oracle.measure_unit(
                &ContentAtom::Text(json),
                "server_tool",
                None,
                ProvenanceOrigin::TrustedDeterministic,
            ))
        });
        if tool_count == 0 {
            cost = cost.saturating_add(oracle.measure_tool_catalog(&input.target_model, 1));
        }
        cost
    };
    oracle
        .measure_fixed_overhead(&input.target_model)
        .saturating_add(oracle.measure_tool_catalog(&input.target_model, tool_count))
        .saturating_add(server_tools_cost)
        .saturating_add(opening_turn_cost)
}

/// Fails closed if the mandatory content does not fit, then water-fills the rest of the
/// budget over the optional slots.
pub(super) fn allocate(
    usable_input_budget: u32,
    fixed_overhead: u32,
    admission: &Admission,
) -> Result<Budget, CompileError> {
    let over_budget = |required_tokens| CompileError::MandatoryBudgetExceeded {
        required_tokens,
        usable_budget: usable_input_budget,
    };
    let unit_costs = admission.mandatory_units.iter().map(|u| u.token_cost);
    let pinned_costs = admission.history.pinned.iter().map(|t| t.token_cost);
    let mandatory_used =
        checked_sum_u32(unit_costs.chain(pinned_costs)).ok_or_else(|| over_budget(u32::MAX))?;
    let mandatory_total = fixed_overhead
        .checked_add(mandatory_used)
        .ok_or_else(|| over_budget(u32::MAX))?;
    if mandatory_total > usable_input_budget {
        return Err(over_budget(mandatory_total));
    }

    let mut demands = [0u32; 4];
    for (demand, zone) in demands.iter_mut().zip(&admission.optional_by_zone) {
        *demand = saturating_sum_u32(zone.iter().map(|c| c.unit.token_cost));
    }
    demands[3] = saturating_sum_u32(admission.history.candidates.iter().map(|t| t.token_cost));

    Ok(Budget {
        mandatory_used,
        mandatory_total,
        zone_caps: water_fill_integer(usable_input_budget - mandatory_total, demands, ZONE_WEIGHTS),
    })
}

/// Computes usable input budget after deducting `output_headroom` and the reasoning reserve.
/// Fails closed if headroom leaves zero or negative usable budget.
///
/// # Examples
///
/// ```rust
/// use ctx_ir::l0::{ProviderTarget, TargetModelSpec};
/// use ctx_ir::l1::compute_usable_budget;
/// use ctx_ir::reasoning::Reasoning;
///
/// let mut spec = TargetModelSpec::new(ProviderTarget::OpenAI, "gpt-6.2-sol");
/// spec.requested_budget = Some(32_000);
/// spec.output_headroom = 4_096;
/// spec.reasoning = Reasoning::Budget(1_024);
/// assert_eq!(compute_usable_budget(&spec)?, 26_880);
/// # Ok::<(), ctx_ir::l1::CompileError>(())
/// ```
pub fn compute_usable_budget(spec: &TargetModelSpec) -> Result<u32, CompileError> {
    let effective_window = match spec.requested_budget {
        Some(cap) => cap.min(spec.context_window),
        None => spec.context_window,
    };
    let reasoning_reserve = spec.reasoning_reserve();
    let reserved = u64::from(spec.output_headroom) + u64::from(reasoning_reserve);
    if reserved >= u64::from(effective_window) {
        return Err(CompileError::HeadroomExceedsWindow {
            effective_window,
            output_headroom: spec.output_headroom,
            reasoning_reserve,
        });
    }
    Ok(effective_window - (reserved as u32))
}

/// Strictly monotonic weighted integer water-filling over 4 independent slots:
/// `[DurableFacts, MissionMemory, SupplementalHistoryUnits, TurnHistory]`.
///
/// Guarantees `alloc(B1)[z] <= alloc(B2)[z]` for all `B1 < B2` and all `z`.
///
/// # Examples
///
/// ```rust
/// use ctx_ir::l1::water_fill_integer;
///
/// let a = water_fill_integer(50, [100, 100, 100, 100], [4, 3, 2, 3]);
/// let b = water_fill_integer(80, [100, 100, 100, 100], [4, 3, 2, 3]);
/// for z in 0..4 {
///     assert!(a[z] <= b[z]);
/// }
/// ```
pub fn water_fill_integer(remaining: u32, demands: [u32; 4], weights: [u32; 4]) -> [u32; 4] {
    let mut alloc = [0u32; 4];
    let mut rem = remaining;

    loop {
        let mut active = [false; 4];
        let mut active_weight_sum = 0u64;
        for z in 0..4 {
            if alloc[z] < demands[z] && weights[z] > 0 {
                active[z] = true;
                active_weight_sum = active_weight_sum.saturating_add(u64::from(weights[z]));
            }
        }
        if rem == 0 || active_weight_sum == 0 {
            break;
        }

        let mut min_full_rounds = (u64::from(rem) / active_weight_sum) as u32;
        for z in 0..4 {
            if active[z] {
                let rounds_to_cap = (demands[z] - alloc[z]) / weights[z];
                min_full_rounds = min_full_rounds.min(rounds_to_cap);
            }
        }

        if min_full_rounds > 0 {
            for z in 0..4 {
                if active[z] {
                    let add = min_full_rounds * weights[z];
                    alloc[z] += add;
                    rem -= add;
                }
            }
            continue;
        }

        let mut progressed = false;
        for z in 0..4 {
            if !active[z] || rem == 0 {
                continue;
            }
            let take = weights[z].min(demands[z] - alloc[z]).min(rem);
            if take > 0 {
                alloc[z] += take;
                rem -= take;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }

    alloc
}

pub(super) fn checked_sum_u32<I: Iterator<Item = u32>>(iter: I) -> Option<u32> {
    let mut acc = 0u64;
    for v in iter {
        acc = acc.checked_add(u64::from(v))?;
    }
    u32::try_from(acc).ok()
}

fn saturating_sum_u32<I: Iterator<Item = u32>>(iter: I) -> u32 {
    let sum = iter.fold(0u64, |acc, v| acc.saturating_add(u64::from(v)));
    u32::try_from(sum).unwrap_or(u32::MAX)
}
