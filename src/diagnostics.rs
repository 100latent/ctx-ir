//! Offline evaluation, JCS replay verification, structural IR diffs,
//! L1-to-L3 budget reconciliation, and prompt-cache prefix divergence diagnostics.

use crate::compile_to_l3;
use crate::l0::{canonical_atom_digest, digest_l0, L0ContextInput};
use crate::l1::{L1Plan, MeasureOracle};
use crate::l3::{L3WireArtifact, SlotZone};
use crate::CompilePipelineError;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Structural diff between two `L0ContextInput` snapshots.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct L0Diff {
    pub digest_unchanged: bool,
    pub added_units: Vec<String>,
    pub removed_units: Vec<String>,
    pub modified_units: Vec<String>,
    pub policy_changed: bool,
    pub model_changed: bool,
    pub history_turn_delta: i64,
}

/// Computes a deterministic structural diff between two `L0ContextInput`s.
pub fn diff_l0(prev: &L0ContextInput, curr: &L0ContextInput) -> L0Diff {
    let digest_unchanged = matches!((digest_l0(prev), digest_l0(curr)), (Ok(a), Ok(b)) if a == b);
    let prev_map: BTreeMap<&str, _> = prev.units.iter().map(|u| (u.id.as_str(), u)).collect();
    let curr_map: BTreeMap<&str, _> = curr.units.iter().map(|u| (u.id.as_str(), u)).collect();

    let mut added_units = Vec::new();
    let mut removed_units = Vec::new();
    let mut modified_units = Vec::new();

    for id in curr_map.keys() {
        if !prev_map.contains_key(id) {
            added_units.push((*id).to_string());
        }
    }
    for (id, prev_u) in &prev_map {
        match curr_map.get(id) {
            None => removed_units.push((*id).to_string()),
            Some(curr_u) => {
                if *prev_u != *curr_u
                    || canonical_atom_digest(&prev_u.atom).ok()
                        != canonical_atom_digest(&curr_u.atom).ok()
                {
                    modified_units.push((*id).to_string());
                }
            }
        }
    }

    L0Diff {
        digest_unchanged,
        added_units,
        removed_units,
        modified_units,
        policy_changed: prev.policy != curr.policy,
        model_changed: prev.target_model != curr.target_model,
        history_turn_delta: (curr.history.len() as i64) - (prev.history.len() as i64),
    }
}

/// Structural diff between two compiled `L1Plan`s.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct L1Diff {
    pub newly_admitted_units: Vec<String>,
    pub dropped_units: Vec<String>,
    pub form_changes: Vec<(String, String, String)>,
    pub newly_omitted_units: Vec<String>,
    pub taint_changed: bool,
    pub total_used_delta: i64,
}

/// Computes a deterministic structural diff between two `L1Plan`s.
pub fn diff_l1(prev: &L1Plan, curr: &L1Plan) -> L1Diff {
    let prev_units: BTreeMap<&str, _> = prev
        .admitted_units
        .iter()
        .map(|u| (u.unit_id.as_str(), u))
        .collect();
    let curr_units: BTreeMap<&str, _> = curr
        .admitted_units
        .iter()
        .map(|u| (u.unit_id.as_str(), u))
        .collect();

    let mut newly_admitted_units = Vec::new();
    let mut dropped_units = Vec::new();
    let mut form_changes = Vec::new();

    for id in curr_units.keys() {
        if !prev_units.contains_key(id) {
            newly_admitted_units.push((*id).to_string());
        }
    }
    for (id, pu) in &prev_units {
        match curr_units.get(id) {
            None => dropped_units.push((*id).to_string()),
            Some(cu) => {
                if pu.selected_form != cu.selected_form {
                    form_changes.push((
                        (*id).to_string(),
                        format!("{:?}", pu.selected_form),
                        format!("{:?}", cu.selected_form),
                    ));
                }
            }
        }
    }

    let prev_omitted: BTreeSet<&str> = prev.omissions.iter().map(|o| o.unit_id.as_str()).collect();
    let newly_omitted_units: Vec<String> = curr
        .omissions
        .iter()
        .filter(|o| !prev_omitted.contains(o.unit_id.as_str()))
        .map(|o| o.unit_id.clone())
        .collect();

    L1Diff {
        newly_admitted_units,
        dropped_units,
        form_changes,
        newly_omitted_units,
        taint_changed: prev.attempt_taint != curr.attempt_taint,
        total_used_delta: i64::from(curr.budget.total_used) - i64::from(prev.budget.total_used),
    }
}

/// Classified root cause of prompt-cache prefix divergence between two wire artifacts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CacheDivergenceCause {
    Identical,
    TailOnlyAppended,
    ToolCatalogDrift,
    SystemOrPolicyDrift,
    FrozenFactDrift,
    MissionMemoryDrift,
    ModelOrInferenceDrift,
    EnvelopeFormatDrift,
}

/// Detailed prompt-cache prefix reuse diagnostic comparing two `L3WireArtifact`s.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefixReuseReport {
    pub common_prefix_bytes: usize,
    pub prev_wire_bytes: usize,
    pub curr_wire_bytes: usize,
    pub reuse_ratio_bp: u16,
    pub first_diverging_byte: Option<usize>,
    pub first_diverging_slot: Option<usize>,
    pub first_diverging_producer: Option<String>,
    pub cause: CacheDivergenceCause,
}

fn zone_to_cause(zone: SlotZone) -> CacheDivergenceCause {
    match zone {
        SlotZone::ToolCatalog => CacheDivergenceCause::ToolCatalogDrift,
        SlotZone::SystemPolicy => CacheDivergenceCause::SystemOrPolicyDrift,
        SlotZone::FrozenFact => CacheDivergenceCause::FrozenFactDrift,
        SlotZone::MissionMemory => CacheDivergenceCause::MissionMemoryDrift,
        SlotZone::TailHistory => CacheDivergenceCause::TailOnlyAppended,
        SlotZone::ModelOrInference => CacheDivergenceCause::ModelOrInferenceDrift,
    }
}

/// Analyzes exact wire byte prefix reuse between two compiled `L3WireArtifact`s
/// and diagnoses the first diverging slot, producer ref, and root cause in
/// provider cache-hierarchy order (`ToolCatalog -> SystemPolicy -> FrozenFact ->
/// MissionMemory -> TailHistory -> ModelOrInference`).
pub fn analyze_prefix_reuse(prev: &L3WireArtifact, curr: &L3WireArtifact) -> PrefixReuseReport {
    let prev_bytes = &prev.wire_body;
    let curr_bytes = &curr.wire_body;
    let min_len = prev_bytes.len().min(curr_bytes.len());
    let common_prefix_bytes = prev_bytes
        .iter()
        .zip(curr_bytes.iter())
        .take_while(|(a, b)| a == b)
        .count();

    let denom = prev_bytes.len().max(1);
    let reuse_ratio_bp =
        u16::try_from(((common_prefix_bytes as u64) * 10_000) / (denom as u64)).unwrap_or(10_000);

    if prev_bytes == curr_bytes {
        return PrefixReuseReport {
            common_prefix_bytes,
            prev_wire_bytes: prev_bytes.len(),
            curr_wire_bytes: curr_bytes.len(),
            reuse_ratio_bp: 10_000,
            first_diverging_byte: None,
            first_diverging_slot: None,
            first_diverging_producer: None,
            cause: CacheDivergenceCause::Identical,
        };
    }

    let first_diverging_byte = Some(common_prefix_bytes.min(min_len));

    let mut first_diverging_slot = None;
    let mut first_diverging_producer = None;
    let mut cause = if prev.provider != curr.provider || prev.model_id != curr.model_id {
        CacheDivergenceCause::ModelOrInferenceDrift
    } else {
        CacheDivergenceCause::EnvelopeFormatDrift
    };

    const ZONE_ORDER: [SlotZone; 6] = [
        SlotZone::ToolCatalog,
        SlotZone::SystemPolicy,
        SlotZone::FrozenFact,
        SlotZone::MissionMemory,
        SlotZone::TailHistory,
        SlotZone::ModelOrInference,
    ];

    for zone in ZONE_ORDER {
        let p_zone: Vec<_> = prev.segment_map.iter().filter(|s| s.zone == zone).collect();
        let c_zone: Vec<_> = curr.segment_map.iter().filter(|s| s.zone == zone).collect();
        let shared = p_zone.len().min(c_zone.len());
        let mut diverged = false;
        for i in 0..shared {
            if p_zone[i].decoded_digest != c_zone[i].decoded_digest
                || p_zone[i].producer_ref != c_zone[i].producer_ref
            {
                first_diverging_slot = Some(c_zone[i].slot_index);
                first_diverging_producer = Some(c_zone[i].producer_ref.clone());
                cause = zone_to_cause(zone);
                diverged = true;
                break;
            }
        }
        if !diverged && p_zone.len() != c_zone.len() {
            let span = c_zone.get(shared).or_else(|| p_zone.get(shared));
            first_diverging_slot = span.map(|s| s.slot_index);
            first_diverging_producer = span.map(|s| s.producer_ref.clone());
            cause = zone_to_cause(zone);
            diverged = true;
        }
        if diverged {
            break;
        }
    }

    PrefixReuseReport {
        common_prefix_bytes,
        prev_wire_bytes: prev_bytes.len(),
        curr_wire_bytes: curr_bytes.len(),
        reuse_ratio_bp,
        first_diverging_byte,
        first_diverging_slot,
        first_diverging_producer,
        cause,
    }
}

/// Reconciliation comparing L1 estimated token usage against actual L3 wire bytes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct L3BudgetReconciliation {
    pub l1_estimated_tokens: u32,
    pub l1_usable_budget: u32,
    pub l3_wire_bytes: usize,
    pub l3_chunk_bytes: usize,
    pub l3_slot_bytes: usize,
    pub approx_wire_tokens_at_4bpt: u32,
    pub estimated_minus_approx: i64,
}

/// Reconciles an `L1Plan` budget against its lowered `L3WireArtifact` byte footprint.
pub fn reconcile_l3_budget(plan: &L1Plan, artifact: &L3WireArtifact) -> L3BudgetReconciliation {
    let l3_chunk_bytes: usize = artifact.envelope.chunks.iter().map(Vec::len).sum();
    let l3_slot_bytes: usize = artifact.decoded_segments.iter().map(Vec::len).sum();
    let approx_wire_tokens_at_4bpt =
        u32::try_from((artifact.wire_body.len() as u64).div_ceil(4)).unwrap_or(u32::MAX);
    let estimated_minus_approx =
        i64::from(plan.budget.total_used) - i64::from(approx_wire_tokens_at_4bpt);

    L3BudgetReconciliation {
        l1_estimated_tokens: plan.budget.total_used,
        l1_usable_budget: plan.budget.usable_input_budget,
        l3_wire_bytes: artifact.wire_body.len(),
        l3_chunk_bytes,
        l3_slot_bytes,
        approx_wire_tokens_at_4bpt,
        estimated_minus_approx,
    }
}

/// Deterministic JCS replay verification report.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayReport {
    pub l0_digest: String,
    pub expected_whole_request_digest: String,
    pub replayed_whole_request_digest: String,
    pub matched: bool,
}

/// Replays an `L0ContextInput` through the full pure compiler and verifies exact digest reproduction.
pub fn verify_jcs_replay(
    l0: &L0ContextInput,
    oracle: &dyn MeasureOracle,
    expected_whole_request_digest: &str,
) -> Result<ReplayReport, CompilePipelineError> {
    let l0_digest = digest_l0(l0).map_err(|e| CompilePipelineError::Compile(e.into()))?;
    let artifact = compile_to_l3(l0, oracle)?;
    let matched = artifact.whole_request_digest == expected_whole_request_digest;
    Ok(ReplayReport {
        l0_digest,
        expected_whole_request_digest: expected_whole_request_digest.to_string(),
        replayed_whole_request_digest: artifact.whole_request_digest,
        matched,
    })
}
