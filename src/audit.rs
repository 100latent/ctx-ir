//! Independent audit manifest, gateway attestation, trust-boundary verifier,
//! and crypto-shredding post-erasure verification over `EnvelopeTemplate` / `SegmentSpan`.
//!
//! Exposed behind the `unstable-internals` feature because [`AuditManifest`] carries
//! [`EnvelopeTemplate`] and [`SegmentSpan`] from [`crate::l3`]. See `STABILITY.md`.

use crate::l0::{
    canonicalize_json_value, sha256_hex, AttemptPolicy, EncryptionScope, ProvenanceOrigin,
    ProviderTarget, SecurityLabel,
};
use crate::l2::L2Layout;
use crate::l3::{
    lift_envelope, materialize, EnvelopeTemplate, L3Error, L3WireArtifact, SegmentSpan,
    SlotEncoding,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Errors returned by audit attestation, independent verification, and crypto-shredding.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AuditError {
    Serialization(String),
    #[non_exhaustive]
    ForwardedDigestMismatch {
        expected: String,
        actual: String,
    },
    PolicyMismatch,
    AttemptTaintMismatch,
    NonCanonicalWireEncoding,
    #[non_exhaustive]
    WireTrustBoundaryViolation {
        slot_index: usize,
        producer_ref: String,
        origin: ProvenanceOrigin,
    },
    Lens(L3Error),
    #[non_exhaustive]
    SlotCountMismatch {
        expected: usize,
        actual: usize,
    },
    #[non_exhaustive]
    SlotDigestMismatch {
        slot_index: usize,
        expected: String,
        actual: String,
    },
    #[non_exhaustive]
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

/// Complete, JCS-digestible compilation audit manifest binding `L0 -> L2 -> L3`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AuditManifest {
    pub l0_digest: String,
    pub provider: ProviderTarget,
    pub model_id: String,
    pub policy: AttemptPolicy,
    /// Join of the security labels across all emitted wire slots in `segment_map`.
    pub attempt_taint: SecurityLabel,
    /// Whole-layout attempt taint recorded at L2 (may exceed `attempt_taint` if slots were dropped).
    pub layout_attempt_taint: SecurityLabel,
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

/// Builds an [`AuditManifest`] from the canonical L0 digest, [`L2Layout`], and [`L3WireArtifact`].
pub fn build_audit_manifest(
    l0_digest: String,
    layout: &L2Layout,
    artifact: &L3WireArtifact,
) -> AuditManifest {
    let mut key_slot_index: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut attempt_taint = SecurityLabel::bottom();
    for span in &artifact.segment_map {
        attempt_taint = attempt_taint.join(&span.security_label);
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
        provider: artifact.provider,
        model_id: layout.target_model().model_id.clone(),
        policy: layout.policy().clone(),
        attempt_taint,
        layout_attempt_taint: layout.attempt_taint().normalized(),
        l2_frozen_prefix_digest: layout.frozen_prefix_digest().to_string(),
        whole_request_digest: artifact.whole_request_digest.clone(),
        actual_forwarded_digest: None,
        envelope: artifact.envelope.clone(),
        segment_map: artifact.segment_map.clone(),
        key_slot_index,
    }
}

/// Receipt emitted by a model gateway attesting the exact bytes forwarded on the wire.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GatewayAttestation {
    pub manifest_digest: String,
    pub expected_whole_request_digest: String,
    pub actual_forwarded_digest: String,
    pub forwarded_byte_len: usize,
    pub matched: bool,
}

/// Attests that gateway-forwarded wire bytes match the compiled [`AuditManifest`].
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

/// Report returned by [`verify_independent_audit`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct IndependentAuditReport {
    pub forwarded_digest_matched: bool,
    pub canonical_rebuild_verified: bool,
    pub attempt_taint_verified: bool,
    pub trust_boundaries_verified: bool,
    pub policy_matched: bool,
    pub verified_slot_count: usize,
    pub system_boundary_slot_count: usize,
}

/// Independently verifies forwarded wire bytes against an [`AuditManifest`] and expected policy:
/// 1. Matches `sha256(forwarded_wire_bytes) == manifest.whole_request_digest` (and
///    `manifest.actual_forwarded_digest` when present).
/// 2. Lifts via [`lift_envelope`] and re-materializes via [`materialize`], proving canonical
///    encoding (catching non-canonical JSON escape tampering such as `\u0061`).
/// 3. Confirms `lifted.spans == manifest.segment_map`, `span.origin == span.security_label.provenance`,
///    rebuilt `key_slot_index == manifest.key_slot_index`, and joined labels equal
///    `manifest.attempt_taint`.
/// 4. Scans the actual wire JSON (including duplicate top-level keys) to locate provider
///    system/developer/`systemInstruction`/`instructions` byte ranges and proves no untrusted
///    slot overlaps those ranges.
/// 5. Confirms `manifest.policy == *expected_policy`.
pub fn verify_independent_audit(
    forwarded_wire_bytes: &[u8],
    manifest: &AuditManifest,
    expected_policy: &AttemptPolicy,
) -> Result<IndependentAuditReport, AuditError> {
    if &manifest.policy != expected_policy {
        return Err(AuditError::PolicyMismatch);
    }
    crate::l0::validate_policy(&manifest.policy).map_err(|_| AuditError::PolicyMismatch)?;
    crate::ifc::check_attempt_taint(&manifest.policy, &manifest.attempt_taint)
        .map_err(|_| AuditError::AttemptTaintMismatch)?;
    crate::ifc::check_attempt_taint(&manifest.policy, &manifest.layout_attempt_taint)
        .map_err(|_| AuditError::AttemptTaintMismatch)?;
    let norm_layout_taint = manifest.layout_attempt_taint.normalized();
    let norm_attempt_taint = manifest.attempt_taint.normalized();
    if norm_layout_taint.join(&norm_attempt_taint) != norm_layout_taint {
        return Err(AuditError::AttemptTaintMismatch);
    }
    if manifest.envelope.provider != manifest.provider {
        return Err(AuditError::Lens(L3Error::ValidationFailed(
            "manifest.envelope.provider != manifest.provider".into(),
        )));
    }
    if manifest.envelope.model_id != manifest.model_id {
        return Err(AuditError::Lens(L3Error::ValidationFailed(
            "manifest.envelope.model_id != manifest.model_id".into(),
        )));
    }

    if forwarded_wire_bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return Err(AuditError::NonCanonicalWireEncoding);
    }
    let wire_val: serde_json::Value = serde_json::from_slice(forwarded_wire_bytes)
        .map_err(|_| AuditError::NonCanonicalWireEncoding)?;
    if !wire_val.is_object() {
        return Err(AuditError::NonCanonicalWireEncoding);
    }
    let known_wire_tools = collect_known_wire_tools(&wire_val);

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
    for (span, decoded) in lifted.spans.iter().zip(&lifted.decoded_segments) {
        if span.origin != span.security_label.provenance {
            return Err(AuditError::WireTrustBoundaryViolation {
                slot_index: span.slot_index,
                producer_ref: span.producer_ref.clone(),
                origin: span.origin,
            });
        }
        let norm_label = span.security_label.normalized();
        let mut sorted_keys = span.content_key_ids.clone();
        sorted_keys.sort();
        sorted_keys.dedup();
        if sorted_keys != norm_label.content_key_ids {
            return Err(AuditError::AttemptTaintMismatch);
        }
        if span.origin != ProvenanceOrigin::TrustedDeterministic
            && manifest
                .policy
                .redaction_for(span.security_label.provenance)
                .is_some()
        {
            verify_redacted_slot(span, decoded, &known_wire_tools)?;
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
    if recomputed_taint != norm_attempt_taint || rebuilt_key_index != manifest.key_slot_index {
        return Err(AuditError::AttemptTaintMismatch);
    }

    let trusted_ranges = find_system_boundary_ranges(manifest.provider, forwarded_wire_bytes)?;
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
#[non_exhaustive]
pub struct ErasureSelector {
    pub key_ids: BTreeSet<String>,
    pub subjects: BTreeSet<String>,
    pub erase_execution_scoped: bool,
    pub reason: String,
}

impl ErasureSelector {
    /// Creates a new [`ErasureSelector`].
    pub fn new(
        key_ids: BTreeSet<String>,
        subjects: BTreeSet<String>,
        erase_execution_scoped: bool,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            key_ids,
            subjects,
            erase_execution_scoped,
            reason: reason.into(),
        }
    }
}

/// Computed deterministic erasure plan referencing exact affected slots and keys.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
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
    let by_slot: BTreeMap<usize, &SegmentSpan> = manifest
        .segment_map
        .iter()
        .map(|s| (s.slot_index, s))
        .collect();

    for key in &selector.key_ids {
        affected_key_ids.insert(key.clone());
    }
    for span in &manifest.segment_map {
        if scope_matches(&span.security_label.encryption_scope, selector) {
            affected_slots.insert(span.slot_index);
            affected_key_ids.extend(span.content_key_ids.iter().cloned());
            affected_key_ids.extend(span.security_label.content_key_ids.iter().cloned());
        }
    }

    // Transitively expand any key marked for destruction to every slot sharing that key.
    loop {
        let prev_slots = affected_slots.len();
        let prev_keys = affected_key_ids.len();
        let keys_snapshot: Vec<String> = affected_key_ids.iter().cloned().collect();
        for key in &keys_snapshot {
            if let Some(indices) = manifest.key_slot_index.get(key) {
                for &idx in indices {
                    affected_slots.insert(idx);
                    if let Some(span) = by_slot.get(&idx) {
                        affected_key_ids.extend(span.content_key_ids.iter().cloned());
                        affected_key_ids.extend(span.security_label.content_key_ids.iter().cloned());
                    }
                }
            }
        }
        for span in &manifest.segment_map {
            if span
                .content_key_ids
                .iter()
                .chain(span.security_label.content_key_ids.iter())
                .any(|k| affected_key_ids.contains(k))
            {
                affected_slots.insert(span.slot_index);
                affected_key_ids.extend(span.content_key_ids.iter().cloned());
                affected_key_ids.extend(span.security_label.content_key_ids.iter().cloned());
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
#[non_exhaustive]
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
#[non_exhaustive]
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

/// Executes crypto-shredding against decoded segment payloads using an [`ErasurePlan`].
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
        if env_slot.slot_index != idx {
            return Err(AuditError::Lens(L3Error::SlotIndexMismatch {
                expected: idx,
                actual: env_slot.slot_index,
            }));
        }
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
            if env_slot
                .content_key_ids
                .iter()
                .any(|k| plan.affected_key_ids.contains(k))
            {
                return Err(AuditError::InvalidErasurePlan(format!(
                    "non-transitive erasure plan leaves slot {idx} intact with an erased key"
                )));
            }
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

/// Result of verifying a post-erasure [`ShreddedSegmentStore`] against an [`AuditManifest`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ShreddedAuditReport {
    pub intact_slots: usize,
    pub tombstoned_slots: usize,
    pub total_slots: usize,
    pub erasure_receipt_digest: String,
    pub all_surviving_digests_valid: bool,
}

fn validate_intact_slot_encoding(
    slot_index: usize,
    encoding: SlotEncoding,
    bytes: &[u8],
) -> Result<(), AuditError> {
    match encoding {
        SlotEncoding::JsonString => {
            std::str::from_utf8(bytes)
                .map_err(|_| AuditError::Lens(L3Error::InvalidUtf8Segment { slot_index }))?;
        }
        SlotEncoding::RawJson => {
            let _: serde_json::Value = serde_json::from_slice(bytes).map_err(|e| {
                AuditError::Lens(L3Error::InvalidJsonSegment {
                    slot_index,
                    detail: e.to_string(),
                })
            })?;
        }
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

/// Verifies a post-erasure [`ShreddedSegmentStore`] strictly against an authorized [`ErasurePlan`],
/// preventing unauthorized tombstoning of surviving slots or omitted tombstones.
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

    for (idx, env_slot) in manifest.envelope.slots.iter().enumerate() {
        if env_slot.slot_index != idx {
            return Err(AuditError::Lens(L3Error::ValidationFailed(format!(
                "manifest.envelope.slots[{idx}].slot_index ({}) != {idx}",
                env_slot.slot_index
            ))));
        }
    }

    let expected_tombstoned: Option<BTreeSet<usize>> = if let Some(plan) = authorized_plan {
        let mut set = BTreeSet::new();
        for &slot_idx in &plan.affected_slots {
            if slot_idx >= manifest.envelope.slots.len() {
                return Err(AuditError::InvalidErasurePlan(format!(
                    "slot index {slot_idx} out of bounds ({})",
                    manifest.envelope.slots.len()
                )));
            }
            set.insert(slot_idx);
        }
        Some(set)
    } else {
        None
    };
    let mut all_erased_keys: BTreeSet<String> = authorized_plan
        .map(|p| p.affected_key_ids.clone())
        .unwrap_or_default();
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
                reason,
            } => {
                if let Some(plan) = authorized_plan {
                    if let Some(ref req) = expected_tombstoned {
                        if !req.contains(&idx) {
                            return Err(AuditError::InvalidErasurePlan(format!(
                                "slot {idx} was tombstoned without authorization from erasure plan"
                            )));
                        }
                    }
                    let mut expected_keys: Vec<String> = env_slot
                        .content_key_ids
                        .iter()
                        .filter(|k| plan.affected_key_ids.contains(*k))
                        .cloned()
                        .collect();
                    expected_keys.sort();
                    expected_keys.dedup();
                    if erased_key_ids != &expected_keys {
                        return Err(AuditError::InvalidErasurePlan(format!(
                            "tombstone slot {idx} erased_key_ids do not match plan intersection"
                        )));
                    }
                    if reason != &plan.reason {
                        return Err(AuditError::InvalidErasurePlan(format!(
                            "tombstone slot {idx} reason does not match authorized plan"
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
                all_erased_keys.extend(erased_key_ids.iter().cloned());
                tombstoned_slots += 1;
            }
        }
    }

    if !all_erased_keys.is_empty() {
        for (idx, state) in store.slots.iter().enumerate() {
            if matches!(state, SlotState::Intact(_)) {
                let env_slot = &manifest.envelope.slots[idx];
                if env_slot
                    .content_key_ids
                    .iter()
                    .chain(env_slot.security_label.content_key_ids.iter())
                    .any(|k| all_erased_keys.contains(k))
                {
                    return Err(AuditError::InvalidErasurePlan(format!(
                        "intact slot {idx} still references an erased key"
                    )));
                }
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

fn is_opaque_handle(s: &str) -> bool {
    s.len() == 34 && s.starts_with("h-") && s[2..].bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn unescape_xml_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        let tail = &rest[pos..];
        if let Some(after) = tail.strip_prefix("&lt;") {
            out.push('<');
            rest = after;
        } else if let Some(after) = tail.strip_prefix("&gt;") {
            out.push('>');
            rest = after;
        } else if let Some(after) = tail.strip_prefix("&amp;") {
            out.push('&');
            rest = after;
        } else {
            out.push('&');
            rest = &tail[1..];
        }
    }
    out.push_str(rest);
    out
}

fn unwrap_redacted_retrieved_data(s: &str) -> Option<&str> {
    let rest = s.strip_prefix("<retrieved-data id=\"")?;
    let (id, after_id) = rest.split_once("\" provenance=\"")?;
    if !is_opaque_handle(id) {
        return None;
    }
    let (_prov, after_prov) = after_id.split_once("\">")?;
    after_prov.strip_suffix("</retrieved-data>")
}

fn is_redacted_wire_value(val: &serde_json::Value) -> bool {
    if crate::ifc::is_redacted_json(val) {
        return true;
    }
    let Some(map) = val.as_object() else {
        return false;
    };
    // Redacted DigestOnlyRef projection
    if map.len() == 3
        && map.get("byte_len").is_some_and(serde_json::Value::is_u64)
        && map
            .get("digest_sha256")
            .and_then(serde_json::Value::as_str)
            .is_some_and(is_hex64)
        && map.get("summary_hint") == Some(&serde_json::Value::Null)
    {
        return true;
    }
    // Redacted FactBlock projection
    let valid_fact_keys = map.keys().all(|k| {
        matches!(
            k.as_str(),
            "fact_id" | "metadata" | "standing_score_bp" | "statement" | "status"
        )
    });
    valid_fact_keys
        && map
            .get("fact_id")
            .and_then(serde_json::Value::as_str)
            .is_some_and(is_opaque_handle)
        && map
            .get("statement")
            .and_then(serde_json::Value::as_str)
            .and_then(|s| s.strip_prefix("[REDACTED: "))
            .and_then(|s| s.strip_suffix(']'))
            .is_some_and(is_opaque_handle)
        && map
            .get("metadata")
            .is_some_and(crate::ifc::is_redacted_json)
        && map.get("status").is_some_and(serde_json::Value::is_string)
        && map
            .get("standing_score_bp")
            .map_or(true, |v| v.is_null() || v.is_u64())
}

fn collect_known_wire_tools(wire_val: &serde_json::Value) -> BTreeSet<String> {
    let mut tools = BTreeSet::new();
    let Some(arr) = wire_val.get("tools").and_then(serde_json::Value::as_array) else {
        return tools;
    };
    for entry in arr {
        if let Some(name) = entry.get("name").and_then(serde_json::Value::as_str) {
            tools.insert(name.to_string());
        }
        if let Some(name) = entry
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(serde_json::Value::as_str)
        {
            tools.insert(name.to_string());
        }
        if let Some(decls) = entry
            .get("functionDeclarations")
            .and_then(serde_json::Value::as_array)
        {
            for d in decls {
                if let Some(name) = d.get("name").and_then(serde_json::Value::as_str) {
                    tools.insert(name.to_string());
                }
            }
        }
    }
    tools
}

fn verify_redacted_slot(
    span: &SegmentSpan,
    decoded: &[u8],
    known_wire_tools: &BTreeSet<String>,
) -> Result<(), AuditError> {
    let violation = || AuditError::WireTrustBoundaryViolation {
        slot_index: span.slot_index,
        producer_ref: span.producer_ref.clone(),
        origin: span.origin,
    };
    match span.encoding {
        SlotEncoding::RawJson => {
            let val: serde_json::Value = serde_json::from_slice(decoded).map_err(|_| violation())?;
            if !is_redacted_wire_value(&val) {
                return Err(violation());
            }
        }
        SlotEncoding::JsonString => {
            let text = std::str::from_utf8(decoded).map_err(|_| violation())?;
            if span.producer_ref.ends_with(":call_id")
                || span.producer_ref.ends_with(":tool_use_id")
                || span.producer_ref.ends_with(":tool_call_id")
            {
                if !is_opaque_handle(text) {
                    return Err(violation());
                }
                return Ok(());
            }
            if span.producer_ref.ends_with(":tool_name") {
                if !is_opaque_handle(text) && !known_wire_tools.contains(text) {
                    return Err(violation());
                }
                return Ok(());
            }
            let inner = if let Some(wrapped_body) = unwrap_redacted_retrieved_data(text) {
                unescape_xml_text(wrapped_body)
            } else {
                text.to_string()
            };
            let val: serde_json::Value = serde_json::from_str(&inner).map_err(|_| violation())?;
            if !is_redacted_wire_value(&val) {
                return Err(violation());
            }
        }
    }
    Ok(())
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
                    b'\\' => {
                        if i + 1 >= bytes.len() {
                            return None;
                        }
                        i += 2;
                    }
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
                            if depth == 0 {
                                return None;
                            }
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
            let token_start = i;
            while i < bytes.len()
                && !matches!(bytes[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n')
            {
                i += 1;
            }
            (i > token_start).then_some(i)
        }
    }
}

/// Returns ALL top-level occurrences of `target_key` (defeating duplicate-key bypasses).
/// Fails closed on malformed object syntax or trailing garbage.
fn find_all_top_level_key_spans(
    bytes: &[u8],
    target_key: &str,
) -> Result<Vec<(usize, usize)>, AuditError> {
    let mut spans = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if bytes.get(i) != Some(&b'{') {
        return Err(AuditError::NonCanonicalWireEncoding);
    }
    i += 1;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if bytes.get(i) == Some(&b'}') {
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        return if i == bytes.len() {
            Ok(spans)
        } else {
            Err(AuditError::NonCanonicalWireEncoding)
        };
    }
    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes.get(i) != Some(&b'"') {
            return Err(AuditError::NonCanonicalWireEncoding);
        }
        let key_start = i;
        let key_end =
            skip_json_value(bytes, key_start).ok_or(AuditError::NonCanonicalWireEncoding)?;
        let key_str = serde_json::from_slice::<String>(&bytes[key_start..key_end])
            .map_err(|_| AuditError::NonCanonicalWireEncoding)?;
        i = key_end;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes.get(i) != Some(&b':') {
            return Err(AuditError::NonCanonicalWireEncoding);
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let val_start = i;
        let val_end =
            skip_json_value(bytes, val_start).ok_or(AuditError::NonCanonicalWireEncoding)?;
        if key_str == target_key {
            spans.push((val_start, val_end));
        }
        i = val_end;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        match bytes.get(i) {
            Some(b',') => {
                i += 1;
            }
            Some(b'}') => {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                return if i == bytes.len() {
                    Ok(spans)
                } else {
                    Err(AuditError::NonCanonicalWireEncoding)
                };
            }
            _ => return Err(AuditError::NonCanonicalWireEncoding),
        }
    }
}

fn find_developer_message_ranges(
    bytes: &[u8],
    array_key: &str,
) -> Result<Vec<(usize, usize)>, AuditError> {
    let mut out = Vec::new();
    for (arr_start, arr_end) in find_all_top_level_key_spans(bytes, array_key)? {
        if bytes.get(arr_start) != Some(&b'[') {
            continue;
        }
        let mut i = arr_start + 1;
        while i < arr_end && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < arr_end && bytes[i] == b']' {
            continue;
        }
        while i < arr_end {
            while i < arr_end && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            let elem_start = i;
            let elem_end =
                skip_json_value(bytes, elem_start).ok_or(AuditError::NonCanonicalWireEncoding)?;
            if elem_end > arr_end {
                return Err(AuditError::NonCanonicalWireEncoding);
            }
            // Scan ALL top-level `role` occurrences inside the element object to defeat
            // duplicate-key JSON collapsing (`serde_json::from_slice` keeps only the last key).
            let elem_bytes = &bytes[elem_start..elem_end];
            if elem_bytes.first() == Some(&b'{') {
                let has_trusted_role = find_all_top_level_key_spans(elem_bytes, "role")?
                    .into_iter()
                    .any(|(rs, re)| {
                        serde_json::from_slice::<String>(&elem_bytes[rs..re])
                            .is_ok_and(|role| role == "developer" || role == "system")
                    });
                if has_trusted_role {
                    out.push((elem_start, elem_end));
                }
            }
            i = elem_end;
            while i < arr_end && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            match bytes.get(i) {
                Some(b',') => i += 1,
                Some(b']') => break,
                _ => return Err(AuditError::NonCanonicalWireEncoding),
            }
        }
    }
    Ok(out)
}

fn find_system_boundary_ranges(
    provider: ProviderTarget,
    bytes: &[u8],
) -> Result<Vec<(usize, usize)>, AuditError> {
    let mut ranges = match provider {
        ProviderTarget::Anthropic => {
            let mut r = find_all_top_level_key_spans(bytes, "system")?;
            for key in ["mcp_servers", "tool_choice", "output_config"] {
                r.extend(find_all_top_level_key_spans(bytes, key)?);
            }
            r
        }
        ProviderTarget::Gemini => {
            let mut r = Vec::new();
            for key in [
                "systemInstruction",
                "system_instruction",
                "toolConfig",
                "tool_config",
                "cachedContent",
                "cached_content",
                "generationConfig",
            ] {
                r.extend(find_all_top_level_key_spans(bytes, key)?);
            }
            r
        }
        ProviderTarget::OpenAI => {
            let mut r = find_developer_message_ranges(bytes, "messages")?;
            for key in ["tool_choice", "response_format"] {
                r.extend(find_all_top_level_key_spans(bytes, key)?);
            }
            r
        }
        ProviderTarget::OpenAiResponses => {
            let mut r = find_developer_message_ranges(bytes, "input")?;
            for key in ["instructions", "tool_choice", "text"] {
                r.extend(find_all_top_level_key_spans(bytes, key)?);
            }
            r
        }
    };
    // Zone 0 (`tools`) and `model` are strictly TrustedDeterministic across every provider.
    ranges.extend(find_all_top_level_key_spans(bytes, "tools")?);
    ranges.extend(find_all_top_level_key_spans(bytes, "model")?);
    Ok(ranges)
}
