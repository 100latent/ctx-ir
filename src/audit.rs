//! Independent audit manifest, gateway attestation, trust-boundary verifier,
//! and crypto-shredding post-erasure verification over `EnvelopeTemplate` / `SegmentSpan`.

use crate::l0::{
    canonicalize_json_value, sha256_hex, AttemptPolicy, ConsumerProfile, EncryptionScope,
    ProvenanceOrigin, ProviderTarget, SecurityLabel,
};
use crate::l1::{BudgetAllocation, L1Plan, OmissionRecord};
use crate::l2::L2Layout;
use crate::l3::{
    lift_envelope, materialize, EnvelopeTemplate, L3Error, L3WireArtifact, SegmentSpan,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Errors returned by audit attestation, independent verification, and crypto-shredding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AuditError {
    Serialization(String),
    ForwardedDigestMismatch {
        expected: String,
        actual: String,
    },
    PolicyMismatch,
    AttemptTaintMismatch,
    NonCanonicalWireEncoding,
    WireTrustBoundaryViolation {
        slot_index: usize,
        producer_ref: String,
        origin: ProvenanceOrigin,
    },
    Lens(L3Error),
    SlotCountMismatch {
        expected: usize,
        actual: usize,
    },
    SlotDigestMismatch {
        slot_index: usize,
        expected: String,
        actual: String,
    },
    ErasureReceiptMismatch {
        expected: String,
        actual: String,
    },
    InvalidErasurePlan(String),
}

impl fmt::Display for AuditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Serialization(e) => write!(f, "audit serialization error: {e}"),
            Self::ForwardedDigestMismatch { expected, actual } => write!(
                f,
                "forwarded wire digest mismatch: expected {expected}, got {actual}"
            ),
            Self::PolicyMismatch => write!(f, "manifest policy does not match expected policy"),
            Self::AttemptTaintMismatch => {
                write!(f, "manifest attempt_taint does not equal join of segment labels")
            }
            Self::NonCanonicalWireEncoding => {
                write!(f, "forwarded wire body is not byte-exact canonical materialization")
            }
            Self::WireTrustBoundaryViolation {
                slot_index,
                producer_ref,
                origin,
            } => write!(
                f,
                "untrusted slot {slot_index} ('{producer_ref}', origin={origin:?}) inside system/developer boundary"
            ),
            Self::Lens(e) => write!(f, "envelope lens error: {e}"),
            Self::SlotCountMismatch { expected, actual } => {
                write!(f, "slot count mismatch: expected {expected}, got {actual}")
            }
            Self::SlotDigestMismatch {
                slot_index,
                expected,
                actual,
            } => write!(
                f,
                "slot {slot_index} digest mismatch: expected {expected}, got {actual}"
            ),
            Self::ErasureReceiptMismatch { expected, actual } => write!(
                f,
                "erasure receipt digest mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidErasurePlan(msg) => write!(f, "invalid erasure plan: {msg}"),
        }
    }
}

impl std::error::Error for AuditError {}

impl From<L3Error> for AuditError {
    fn from(value: L3Error) -> Self {
        Self::Lens(value)
    }
}

/// Complete, JCS-digestible compilation audit manifest binding `L0 -> L1 -> L2 -> L3`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditManifest {
    pub l0_digest: String,
    pub state_revision: u64,
    pub provider: ProviderTarget,
    pub model_id: String,
    pub policy: AttemptPolicy,
    pub consumer: ConsumerProfile,
    pub attempt_taint: SecurityLabel,
    pub l1_budget: BudgetAllocation,
    pub l1_omissions: Vec<OmissionRecord>,
    pub l2_frozen_prefix_digest: String,
    pub whole_request_digest: String,
    pub actual_forwarded_digest: Option<String>,
    pub envelope: EnvelopeTemplate,
    pub segment_map: Vec<SegmentSpan>,
    pub key_slot_index: BTreeMap<String, Vec<usize>>,
}

impl AuditManifest {
    /// Computes the canonical RFC 8785 JCS SHA-256 digest of this manifest.
    pub fn digest(&self) -> Result<String, AuditError> {
        let val =
            serde_json::to_value(self).map_err(|e| AuditError::Serialization(e.to_string()))?;
        let canonical =
            canonicalize_json_value(&val).map_err(|e| AuditError::Serialization(e.to_string()))?;
        Ok(sha256_hex(canonical.as_bytes()))
    }
}

/// End-to-end compilation bundle preserving all intermediate IR layers and audit manifest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledBundle {
    pub l0_digest: String,
    pub l1_plan: L1Plan,
    pub l2_layout: L2Layout,
    pub l3_artifact: L3WireArtifact,
    pub manifest: AuditManifest,
}

/// Builds an `AuditManifest` from the compiled `L0` digest, `L1Plan`, `L2Layout`, and `L3WireArtifact`.
pub fn build_audit_manifest(
    l0_digest: String,
    consumer: ConsumerProfile,
    state_revision: u64,
    l1_plan: &L1Plan,
    l2_layout: &L2Layout,
    l3_artifact: &L3WireArtifact,
) -> AuditManifest {
    build_audit_manifest_from_parts(
        l0_digest,
        consumer,
        state_revision,
        l1_plan.budget.clone(),
        l1_plan.omissions.clone(),
        l2_layout,
        l3_artifact,
    )
}

/// Builds an `AuditManifest` from incremental `L2Layout`/`L3WireArtifact` state (e.g. session updates).
pub fn build_audit_manifest_from_parts(
    l0_digest: String,
    consumer: ConsumerProfile,
    state_revision: u64,
    l1_budget: BudgetAllocation,
    l1_omissions: Vec<OmissionRecord>,
    l2_layout: &L2Layout,
    l3_artifact: &L3WireArtifact,
) -> AuditManifest {
    let mut key_slot_index: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for span in &l3_artifact.segment_map {
        for key in &span.content_key_ids {
            key_slot_index
                .entry(key.clone())
                .or_default()
                .push(span.slot_index);
        }
    }
    for indices in key_slot_index.values_mut() {
        indices.sort_unstable();
        indices.dedup();
    }

    AuditManifest {
        l0_digest,
        state_revision,
        provider: l3_artifact.provider,
        model_id: l3_artifact.model_id.clone(),
        policy: l2_layout.policy.clone(),
        consumer,
        attempt_taint: l3_artifact.attempt_taint.normalized(),
        l1_budget,
        l1_omissions,
        l2_frozen_prefix_digest: l2_layout.frozen_prefix_digest.clone(),
        whole_request_digest: l3_artifact.whole_request_digest.clone(),
        actual_forwarded_digest: None,
        envelope: l3_artifact.envelope.clone(),
        segment_map: l3_artifact.segment_map.clone(),
        key_slot_index,
    }
}

/// Receipt emitted by a model gateway attesting the exact bytes forwarded on the wire.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GatewayAttestation {
    pub manifest_digest: String,
    pub expected_whole_request_digest: String,
    pub actual_forwarded_digest: String,
    pub forwarded_byte_len: usize,
    pub matched: bool,
}

/// Attests that gateway-forwarded wire bytes match the compiled `AuditManifest`.
pub fn attest_gateway_forwarding(
    manifest: &AuditManifest,
    forwarded_wire_bytes: &[u8],
) -> Result<GatewayAttestation, AuditError> {
    let actual_forwarded_digest = sha256_hex(forwarded_wire_bytes);
    if actual_forwarded_digest != manifest.whole_request_digest {
        return Err(AuditError::ForwardedDigestMismatch {
            expected: manifest.whole_request_digest.clone(),
            actual: actual_forwarded_digest,
        });
    }
    Ok(GatewayAttestation {
        manifest_digest: manifest.digest()?,
        expected_whole_request_digest: manifest.whole_request_digest.clone(),
        actual_forwarded_digest,
        forwarded_byte_len: forwarded_wire_bytes.len(),
        matched: true,
    })
}

/// Report returned by `verify_independent_audit`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndependentAuditReport {
    pub forwarded_digest_matched: bool,
    pub canonical_rebuild_verified: bool,
    pub attempt_taint_verified: bool,
    pub trust_boundaries_verified: bool,
    pub policy_matched: bool,
    pub verified_slot_count: usize,
    pub system_boundary_slot_count: usize,
}

/// Independently verifies forwarded wire bytes against an `AuditManifest` and expected policy:
/// 1. Matches `sha256(forwarded_wire_bytes) == manifest.whole_request_digest`.
/// 2. Lifts via `lift_envelope` and re-materializes via `materialize`, proving canonical encoding
///    (catching non-canonical JSON escape tampering such as `\u0061`).
/// 3. Recomputes `SecurityLabel::join` over all `segment_map` entries and checks equality with
///    `manifest.attempt_taint`.
/// 4. Scans the actual wire JSON to locate provider system/developer/`systemInstruction` byte
///    ranges and proves every slot inside those ranges has `ProvenanceOrigin::TrustedDeterministic`.
/// 5. Confirms `manifest.policy == *expected_policy`.
pub fn verify_independent_audit(
    forwarded_wire_bytes: &[u8],
    manifest: &AuditManifest,
    expected_policy: &AttemptPolicy,
) -> Result<IndependentAuditReport, AuditError> {
    if &manifest.policy != expected_policy {
        return Err(AuditError::PolicyMismatch);
    }
    if manifest.envelope.provider != manifest.provider {
        return Err(AuditError::Lens(L3Error::ValidationFailed(
            "manifest.envelope.provider != manifest.provider".into(),
        )));
    }

    let actual_digest = sha256_hex(forwarded_wire_bytes);
    if actual_digest != manifest.whole_request_digest {
        return Err(AuditError::ForwardedDigestMismatch {
            expected: manifest.whole_request_digest.clone(),
            actual: actual_digest,
        });
    }
    if let Some(logged_fwd) = &manifest.actual_forwarded_digest {
        if logged_fwd != &actual_digest {
            return Err(AuditError::ForwardedDigestMismatch {
                expected: logged_fwd.clone(),
                actual: actual_digest,
            });
        }
    }

    let lifted = lift_envelope(&manifest.envelope, forwarded_wire_bytes)?;
    let refs: Vec<&[u8]> = lifted.decoded_segments.iter().map(Vec::as_slice).collect();
    let rebuilt = materialize(&manifest.envelope, &refs)?;
    if rebuilt != forwarded_wire_bytes {
        return Err(AuditError::NonCanonicalWireEncoding);
    }

    // Prevent manifest-downgrade attacks: manifest.segment_map must exactly match lifted.spans.
    if lifted.spans != manifest.segment_map {
        return Err(AuditError::AttemptTaintMismatch);
    }

    let mut recomputed_taint = SecurityLabel::bottom();
    let mut rebuilt_key_index: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for span in &lifted.spans {
        if span.origin != span.security_label.provenance {
            return Err(AuditError::WireTrustBoundaryViolation {
                slot_index: span.slot_index,
                producer_ref: span.producer_ref.clone(),
                origin: span.origin,
            });
        }
        recomputed_taint = recomputed_taint.join(&span.security_label);
        for key in &span.content_key_ids {
            rebuilt_key_index
                .entry(key.clone())
                .or_default()
                .push(span.slot_index);
        }
    }
    for indices in rebuilt_key_index.values_mut() {
        indices.sort_unstable();
        indices.dedup();
    }
    if recomputed_taint != manifest.attempt_taint.normalized()
        || rebuilt_key_index != manifest.key_slot_index
    {
        return Err(AuditError::AttemptTaintMismatch);
    }

    let trusted_ranges = find_system_boundary_ranges(manifest.provider, forwarded_wire_bytes);
    let mut system_boundary_slot_count = 0usize;
    for span in &lifted.spans {
        // Use interval overlap (not just containment) to catch boundary-straddling slots.
        let in_system = trusted_ranges
            .iter()
            .any(|&(start, end)| span.wire_start < end && span.wire_end > start);
        if in_system {
            system_boundary_slot_count += 1;
            if span.origin != ProvenanceOrigin::TrustedDeterministic
                || span.security_label.provenance != ProvenanceOrigin::TrustedDeterministic
            {
                return Err(AuditError::WireTrustBoundaryViolation {
                    slot_index: span.slot_index,
                    producer_ref: span.producer_ref.clone(),
                    origin: span.origin,
                });
            }
        }
    }

    Ok(IndependentAuditReport {
        forwarded_digest_matched: true,
        canonical_rebuild_verified: true,
        attempt_taint_verified: true,
        trust_boundaries_verified: true,
        policy_matched: true,
        verified_slot_count: lifted.spans.len(),
        system_boundary_slot_count,
    })
}

/// Selector describing which encrypted/scoped slots must be crypto-shredded.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErasureSelector {
    pub key_ids: BTreeSet<String>,
    pub subjects: BTreeSet<String>,
    pub erase_execution_scoped: bool,
    pub reason: String,
}

/// Computed deterministic erasure plan referencing exact affected slots and keys.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErasurePlan {
    pub affected_slots: Vec<usize>,
    pub affected_key_ids: BTreeSet<String>,
    pub reason: String,
}

fn scope_matches(scope: &EncryptionScope, selector: &ErasureSelector) -> bool {
    match scope {
        EncryptionScope::Tenant => false,
        EncryptionScope::Execution => selector.erase_execution_scoped,
        EncryptionScope::Subjects(subjs) => !subjs.is_disjoint(&selector.subjects),
        EncryptionScope::ExecutionAndSubjects(subjs) => {
            selector.erase_execution_scoped || !subjs.is_disjoint(&selector.subjects)
        }
    }
}

/// Determines all slots impacted by a key-destruction, subject-erasure, or execution-purge event,
/// transitively expanding all discovered `affected_key_ids` back through `key_slot_index` to a fixed point.
pub fn plan_erasure(manifest: &AuditManifest, selector: &ErasureSelector) -> ErasurePlan {
    let mut affected_slots = BTreeSet::new();
    let mut affected_key_ids = BTreeSet::new();

    for key in &selector.key_ids {
        affected_key_ids.insert(key.clone());
    }
    for span in &manifest.segment_map {
        if scope_matches(&span.security_label.encryption_scope, selector) {
            affected_slots.insert(span.slot_index);
            affected_key_ids.extend(span.content_key_ids.iter().cloned());
        }
    }

    // Transitively expand any key marked for destruction to every slot sharing that key.
    loop {
        let prev_slots = affected_slots.len();
        let prev_keys = affected_key_ids.len();
        let keys_snapshot: Vec<String> = affected_key_ids.iter().cloned().collect();
        for key in keys_snapshot {
            if let Some(indices) = manifest.key_slot_index.get(&key) {
                for &idx in indices {
                    affected_slots.insert(idx);
                    if let Some(span) = manifest.segment_map.get(idx) {
                        affected_key_ids.extend(span.content_key_ids.iter().cloned());
                    }
                }
            }
        }
        if affected_slots.len() == prev_slots && affected_key_ids.len() == prev_keys {
            break;
        }
    }

    ErasurePlan {
        affected_slots: affected_slots.into_iter().collect(),
        affected_key_ids,
        reason: selector.reason.clone(),
    }
}

/// Per-slot state in a post-erasure audit store.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SlotState {
    Intact(Vec<u8>),
    Tombstoned {
        expected_decoded_digest: String,
        erased_key_ids: Vec<String>,
        reason: String,
    },
}

/// Post-erasure segment store allowing independent verification of surviving slots
/// without retaining erased plaintext.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShreddedSegmentStore {
    pub slots: Vec<SlotState>,
    pub erasure_receipt_digest: String,
}

fn compute_erasure_receipt_digest(
    manifest_digest: &str,
    slots: &[SlotState],
) -> Result<String, AuditError> {
    let val = serde_json::json!({
        "manifest_digest": manifest_digest,
        "slots": slots.iter().enumerate().map(|(idx, s)| match s {
            SlotState::Intact(bytes) => serde_json::json!({
                "slot_index": idx,
                "state": "intact",
                "digest": sha256_hex(bytes),
            }),
            SlotState::Tombstoned {
                expected_decoded_digest,
                erased_key_ids,
                reason,
            } => serde_json::json!({
                "slot_index": idx,
                "state": "tombstoned",
                "expected_decoded_digest": expected_decoded_digest,
                "erased_key_ids": erased_key_ids,
                "reason": reason,
            }),
        }).collect::<Vec<_>>(),
    });
    let canonical =
        canonicalize_json_value(&val).map_err(|e| AuditError::Serialization(e.to_string()))?;
    Ok(sha256_hex(canonical.as_bytes()))
}

/// Executes crypto-shredding against decoded segment payloads using an `ErasurePlan`.
pub fn shred_bundle(
    decoded_segments: &[Vec<u8>],
    manifest: &AuditManifest,
    plan: &ErasurePlan,
) -> Result<ShreddedSegmentStore, AuditError> {
    if decoded_segments.len() != manifest.envelope.slots.len() {
        return Err(AuditError::SlotCountMismatch {
            expected: manifest.envelope.slots.len(),
            actual: decoded_segments.len(),
        });
    }

    let affected: BTreeSet<usize> = plan.affected_slots.iter().copied().collect();
    for &idx in &affected {
        if idx >= decoded_segments.len() {
            return Err(AuditError::InvalidErasurePlan(format!(
                "slot index {idx} out of bounds ({})",
                decoded_segments.len()
            )));
        }
    }

    let mut slots = Vec::with_capacity(decoded_segments.len());
    for (idx, payload) in decoded_segments.iter().enumerate() {
        let env_slot = &manifest.envelope.slots[idx];
        let actual_digest = sha256_hex(payload);
        if actual_digest != env_slot.expected_decoded_digest {
            return Err(AuditError::SlotDigestMismatch {
                slot_index: idx,
                expected: env_slot.expected_decoded_digest.clone(),
                actual: actual_digest,
            });
        }

        if affected.contains(&idx) {
            let mut erased_key_ids: Vec<String> = env_slot
                .content_key_ids
                .iter()
                .filter(|k| plan.affected_key_ids.contains(*k))
                .cloned()
                .collect();
            erased_key_ids.sort();
            erased_key_ids.dedup();
            slots.push(SlotState::Tombstoned {
                expected_decoded_digest: env_slot.expected_decoded_digest.clone(),
                erased_key_ids,
                reason: plan.reason.clone(),
            });
        } else {
            slots.push(SlotState::Intact(payload.clone()));
        }
    }

    let manifest_digest = manifest.digest()?;
    let erasure_receipt_digest = compute_erasure_receipt_digest(&manifest_digest, &slots)?;

    Ok(ShreddedSegmentStore {
        slots,
        erasure_receipt_digest,
    })
}

/// Result of verifying a post-erasure `ShreddedSegmentStore` against an `AuditManifest`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShreddedAuditReport {
    pub intact_slots: usize,
    pub tombstoned_slots: usize,
    pub total_slots: usize,
    pub erasure_receipt_digest: String,
    pub all_surviving_digests_valid: bool,
}

fn validate_intact_slot_encoding(
    slot_index: usize,
    encoding: crate::l3::SlotEncoding,
    bytes: &[u8],
) -> Result<(), AuditError> {
    match encoding {
        crate::l3::SlotEncoding::JsonString => {
            std::str::from_utf8(bytes)
                .map_err(|_| AuditError::Lens(L3Error::InvalidUtf8Segment { slot_index }))?;
        }
        crate::l3::SlotEncoding::RawJson => {
            let _: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| {
                AuditError::Lens(L3Error::InvalidJsonSegment {
                    slot_index,
                    detail: e.to_string(),
                })
            })?;
        }
        crate::l3::SlotEncoding::Base64Media => {}
    }
    Ok(())
}

/// Independently verifies surviving plaintext slots (including encoding validity) and
/// tombstoned slot receipts after erasure.
pub fn verify_shredded_audit(
    manifest: &AuditManifest,
    store: &ShreddedSegmentStore,
) -> Result<ShreddedAuditReport, AuditError> {
    verify_shredded_audit_internal(manifest, store, None)
}

/// Verifies a post-erasure `ShreddedSegmentStore` strictly against an authorized `ErasurePlan`,
/// preventing unauthorized tombstoning of surviving slots.
pub fn verify_shredded_audit_against_plan(
    manifest: &AuditManifest,
    store: &ShreddedSegmentStore,
    plan: &ErasurePlan,
) -> Result<ShreddedAuditReport, AuditError> {
    verify_shredded_audit_internal(manifest, store, Some(plan))
}

fn verify_shredded_audit_internal(
    manifest: &AuditManifest,
    store: &ShreddedSegmentStore,
    authorized_plan: Option<&ErasurePlan>,
) -> Result<ShreddedAuditReport, AuditError> {
    if store.slots.len() != manifest.envelope.slots.len() {
        return Err(AuditError::SlotCountMismatch {
            expected: manifest.envelope.slots.len(),
            actual: store.slots.len(),
        });
    }

    let expected_tombstoned: Option<BTreeSet<usize>> =
        authorized_plan.map(|p| p.affected_slots.iter().copied().collect());
    let mut intact_slots = 0usize;
    let mut tombstoned_slots = 0usize;

    for (idx, state) in store.slots.iter().enumerate() {
        let env_slot = &manifest.envelope.slots[idx];
        match state {
            SlotState::Intact(bytes) => {
                if let Some(ref req) = expected_tombstoned {
                    if req.contains(&idx) {
                        return Err(AuditError::InvalidErasurePlan(format!(
                            "slot {idx} was required to be tombstoned by plan but remains intact"
                        )));
                    }
                }
                let actual = sha256_hex(bytes);
                if actual != env_slot.expected_decoded_digest {
                    return Err(AuditError::SlotDigestMismatch {
                        slot_index: idx,
                        expected: env_slot.expected_decoded_digest.clone(),
                        actual,
                    });
                }
                validate_intact_slot_encoding(idx, env_slot.encoding, bytes)?;
                intact_slots += 1;
            }
            SlotState::Tombstoned {
                expected_decoded_digest,
                erased_key_ids,
                ..
            } => {
                if let Some(ref req) = expected_tombstoned {
                    if !req.contains(&idx) {
                        return Err(AuditError::InvalidErasurePlan(format!(
                            "slot {idx} was tombstoned without authorization from erasure plan"
                        )));
                    }
                }
                if expected_decoded_digest != &env_slot.expected_decoded_digest {
                    return Err(AuditError::SlotDigestMismatch {
                        slot_index: idx,
                        expected: env_slot.expected_decoded_digest.clone(),
                        actual: expected_decoded_digest.clone(),
                    });
                }
                let slot_keys: BTreeSet<&str> = env_slot
                    .content_key_ids
                    .iter()
                    .map(String::as_str)
                    .collect();
                let mut prev_k: Option<&str> = None;
                for k in erased_key_ids {
                    if !slot_keys.contains(k.as_str()) {
                        return Err(AuditError::InvalidErasurePlan(format!(
                            "tombstone slot {idx} references unknown key_id '{k}'"
                        )));
                    }
                    if let Some(pk) = prev_k {
                        if k.as_str() <= pk {
                            return Err(AuditError::InvalidErasurePlan(format!(
                                "tombstone slot {idx} erased_key_ids must be sorted and unique"
                            )));
                        }
                    }
                    prev_k = Some(k.as_str());
                }
                tombstoned_slots += 1;
            }
        }
    }

    let manifest_digest = manifest.digest()?;
    let expected_receipt = compute_erasure_receipt_digest(&manifest_digest, &store.slots)?;
    if store.erasure_receipt_digest != expected_receipt {
        return Err(AuditError::ErasureReceiptMismatch {
            expected: expected_receipt,
            actual: store.erasure_receipt_digest.clone(),
        });
    }

    Ok(ShreddedAuditReport {
        intact_slots,
        tombstoned_slots,
        total_slots: store.slots.len(),
        erasure_receipt_digest: store.erasure_receipt_digest.clone(),
        all_surviving_digests_valid: true,
    })
}

/// Scans a JSON value starting at `start` and returns the exclusive end byte offset.
fn skip_json_value(bytes: &[u8], start: usize) -> Option<usize> {
    let mut i = start;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    match bytes[i] {
        b'"' => {
            i += 1;
            while i < bytes.len() {
                match bytes[i] {
                    b'\\' => i += 2,
                    b'"' => return Some(i + 1),
                    _ => i += 1,
                }
            }
            None
        }
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut in_str = false;
            let mut esc = false;
            while i < bytes.len() {
                let b = bytes[i];
                if in_str {
                    if esc {
                        esc = false;
                    } else if b == b'\\' {
                        esc = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth -= 1;
                            if depth == 0 {
                                return Some(i + 1);
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            None
        }
        _ => {
            while i < bytes.len()
                && !matches!(bytes[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
            {
                i += 1;
            }
            Some(i)
        }
    }
}

/// Returns ALL top-level occurrences of `target_key` (defeating duplicate-key bypasses).
fn find_all_top_level_key_spans(bytes: &[u8], target_key: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if bytes.get(i) != Some(&b'{') {
        return spans;
    }
    i += 1;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes.get(i) == Some(&b'}') {
            break;
        }
        if bytes.get(i) != Some(&b'"') {
            break;
        }
        let key_start = i;
        let Some(key_end) = skip_json_value(bytes, key_start) else {
            break;
        };
        let Ok(key_str) = serde_json::from_slice::<String>(&bytes[key_start..key_end]) else {
            break;
        };
        i = key_end;
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b':') {
            i += 1;
        }
        let val_start = i;
        let Some(val_end) = skip_json_value(bytes, val_start) else {
            break;
        };
        if key_str == target_key {
            spans.push((val_start, val_end));
        }
        i = val_end;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes.get(i) == Some(&b',') {
            i += 1;
        }
    }
    spans
}

fn find_developer_message_ranges(bytes: &[u8], array_key: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (arr_start, arr_end) in find_all_top_level_key_spans(bytes, array_key) {
        if bytes.get(arr_start) != Some(&b'[') {
            continue;
        }
        let mut i = arr_start + 1;
        while i < arr_end {
            while i < arr_end && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
                i += 1;
            }
            if i >= arr_end || bytes[i] == b']' {
                break;
            }
            let elem_start = i;
            let Some(elem_end) = skip_json_value(bytes, elem_start) else {
                break;
            };
            // Parse the element object and inspect ONLY its top-level `role` field.
            if let Ok(serde_json::Value::Object(map)) =
                serde_json::from_slice::<serde_json::Value>(&bytes[elem_start..elem_end])
            {
                if matches!(
                    map.get("role").and_then(serde_json::Value::as_str),
                    Some("developer" | "system")
                ) {
                    out.push((elem_start, elem_end));
                }
            }
            i = elem_end;
        }
    }
    out
}

fn find_system_boundary_ranges(provider: ProviderTarget, bytes: &[u8]) -> Vec<(usize, usize)> {
    match provider {
        ProviderTarget::Anthropic => find_all_top_level_key_spans(bytes, "system"),
        ProviderTarget::Gemini => find_all_top_level_key_spans(bytes, "systemInstruction"),
        ProviderTarget::OpenAI => find_developer_message_ranges(bytes, "messages"),
        ProviderTarget::OpenAiResponses => {
            let mut ranges = find_developer_message_ranges(bytes, "input");
            ranges.extend(find_all_top_level_key_spans(bytes, "instructions"));
            ranges
        }
    }
}
