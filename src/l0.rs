//! L0: Canonical semantic context inputs, security labels, and RFC 8785 JCS-style digests.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashSet};
use std::fmt;

/// Target LLM wire family supported by L3 lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ProviderTarget {
    Anthropic,
    OpenAI,
    Gemini,
}

/// Target model capacity and token-headroom configuration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetModelSpec {
    pub provider: ProviderTarget,
    pub model_id: String,
    pub context_window: u32,
    pub requested_budget: u32,
    pub output_headroom: u32,
    pub thinking_budget: u32,
    pub durable_zone_quantum: u32,
}

/// Trust/authority tier of a source unit.
/// Ordered from highest authority (`SystemInstruction`) to lowest (`ExternalObservation`)
/// so lattice joins take `max` to preserve the weakest authority bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AuthorityTier {
    SystemInstruction,
    OrgPolicy,
    RolePlaybook,
    AuthoritativeFact,
    MissionSpec,
    MemoryItem,
    ToolOutput,
    UserInput,
    ExternalObservation,
}

/// Confidentiality / disclosure tier.
/// Ordered from least restrictive (`Public`) to most restrictive (`Confidential`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum DisclosureScope {
    Public,
    Internal,
    TenantRestricted,
    Confidential,
}

/// Origin class for information-flow provenance tracking.
/// Ordered from cleanest (`TrustedDeterministic`) to most tainted (`ExternalWeb`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ProvenanceOrigin {
    TrustedDeterministic,
    SenderSupplied,
    ToolSupplied,
    ExternalWeb,
}

/// Key-destruction / cryptographic erasure scope.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EncryptionScope {
    Tenant,
    Execution,
    Subjects(BTreeSet<String>),
}

impl EncryptionScope {
    /// Joins two encryption scopes while preserving all subject erasure scopes.
    pub fn join(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Subjects(a), Self::Subjects(b)) => {
                let mut merged = a.clone();
                merged.extend(b.iter().cloned());
                Self::Subjects(merged)
            }
            (Self::Subjects(a), _) | (_, Self::Subjects(a)) => Self::Subjects(a.clone()),
            (Self::Execution, _) | (_, Self::Execution) => Self::Execution,
            (Self::Tenant, Self::Tenant) => Self::Tenant,
        }
    }
}

/// Information-flow security label attached to every context unit and turn group.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SecurityLabel {
    pub authority: AuthorityTier,
    pub disclosure: DisclosureScope,
    pub provenance: ProvenanceOrigin,
    pub content_key_ids: Vec<String>,
    pub encryption_scope: EncryptionScope,
}

impl SecurityLabel {
    /// Bottom element of the security label lattice.
    pub fn bottom() -> Self {
        Self {
            authority: AuthorityTier::SystemInstruction,
            disclosure: DisclosureScope::Public,
            provenance: ProvenanceOrigin::TrustedDeterministic,
            content_key_ids: Vec::new(),
            encryption_scope: EncryptionScope::Tenant,
        }
    }

    /// Returns a normalized copy with sorted, deduplicated `content_key_ids`.
    pub fn normalized(&self) -> Self {
        let keys: BTreeSet<String> = self.content_key_ids.iter().cloned().collect();
        Self {
            authority: self.authority,
            disclosure: self.disclosure,
            provenance: self.provenance,
            content_key_ids: keys.into_iter().collect(),
            encryption_scope: self.encryption_scope.clone(),
        }
    }

    /// Lattice least-upper-bound join. Associative, commutative, and idempotent.
    pub fn join(&self, other: &Self) -> Self {
        let mut keys: BTreeSet<String> = self.content_key_ids.iter().cloned().collect();
        keys.extend(other.content_key_ids.iter().cloned());
        Self {
            authority: self.authority.max(other.authority),
            disclosure: self.disclosure.max(other.disclosure),
            provenance: self.provenance.max(other.provenance),
            content_key_ids: keys.into_iter().collect(),
            encryption_scope: self.encryption_scope.join(&other.encryption_scope),
        }
    }
}

/// Risk level of the current execution attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RiskTier {
    Low,
    Medium,
    High,
    Critical,
}

/// Disclosure and content-admission caveats enforced at L0 -> L1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Caveat {
    DisclosableOnly,
    NoExternalContent,
    MaxDisclosure(DisclosureScope),
}

/// Security and evaluation policy governing a compilation attempt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptPolicy {
    pub irreversible_actions: bool,
    pub risk_level: RiskTier,
    pub disclosure_caveats: Vec<Caveat>,
    pub blind_evaluation: bool,
    pub hired_delegation: bool,
}

/// Consumer profile for compilation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConsumerProfile {
    AgentExecution,
    DiscoveryOnly,
    JudgeEvaluation,
    SubagentFork { allow_narrowed_tools: bool },
}

/// Reason a unit is marked as required (fail-closed if refused or over budget).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RequiredReason {
    SystemLayer,
    OrgPolicy,
    SafetyConstraint,
    DisputedFact,
    ScopeAnchoredFact,
    ToolCatalog,
}

/// Priority tier for optional context units.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PriorityTier {
    P3Low,
    P2Normal,
    P1High,
    P0Critical,
}

/// Target optional zone for water-filling budget distribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum OptionalZone {
    DurableFacts,
    MissionMemory,
    SupplementalHistory,
}

impl OptionalZone {
    pub const ALL: [OptionalZone; 3] = [
        OptionalZone::DurableFacts,
        OptionalZone::MissionMemory,
        OptionalZone::SupplementalHistory,
    ];

    pub fn index(self) -> usize {
        match self {
            OptionalZone::DurableFacts => 0,
            OptionalZone::MissionMemory => 1,
            OptionalZone::SupplementalHistory => 2,
        }
    }
}

/// Retention requirement for a `SourceUnit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Retention {
    Required(RequiredReason),
    Optional {
        tier: PriorityTier,
        score_bp: u16,
        zone_hint: OptionalZone,
    },
}

/// Verification status for structured domain facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FactStatus {
    Verified,
    Disputed,
    Provisional,
}

/// Structured authoritative fact or claim block.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FactBlock {
    pub fact_id: String,
    pub statement: String,
    pub status: FactStatus,
    pub standing_score_bp: Option<u16>,
    pub metadata: serde_json::Value,
}

/// Typed payload atom carried by a `SourceUnit` or `TurnPartNode`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContentAtom {
    Text(String),
    TypedJson(serde_json::Value),
    Fact(FactBlock),
    MediaRef {
        mime_type: String,
        digest_sha256: String,
        byte_len: u64,
        image_dims: Option<(u32, u32)>,
        media_tokens_estimate: u32,
    },
    DigestOnlyRef {
        digest_sha256: String,
        byte_len: u64,
        summary_hint: Option<String>,
    },
}

/// Deterministic representation form for narrow boxes-and-glue degradation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RepresentationForm {
    Pointer,
    ByteRangeExcerpt { offset: u64, len: u64 },
    CompressedSchema,
    Compact,
    Medium,
    Full,
}

/// Pre-computed or producer-backed alternate representation for non-verifiable spans.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AlternateForm {
    pub form: RepresentationForm,
    pub atom: ContentAtom,
    pub producer_digest_sha256: String,
}

/// Tool schema definition placed in Zone 0.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: serde_json::Value,
    pub strict: bool,
}

/// A single semantic input unit entering L0.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceUnit {
    pub id: String,
    pub display_name: String,
    pub authority: AuthorityTier,
    pub label: SecurityLabel,
    pub retention: Retention,
    pub verifiable_claim: bool,
    pub atom: ContentAtom,
    pub alternates: Vec<AlternateForm>,
    pub tool_definition: Option<ToolDefinition>,
}

/// Role of an individual part within an atomic `TurnGroup`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TurnPartRole {
    UserText,
    AssistantText,
    AssistantToolUse {
        call_id: String,
        tool_name: String,
        arguments: serde_json::Value,
    },
    ToolResult {
        call_id: String,
        tool_name: String,
        is_error: bool,
    },
}

/// A part inside a `TurnGroup`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnPartNode {
    pub id: String,
    pub role: TurnPartRole,
    pub label: SecurityLabel,
    pub atom: ContentAtom,
}

/// Atomic conversation turn keeping assistant tool calls paired with their results.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnGroup {
    pub turn_index: u32,
    pub parts: Vec<TurnPartNode>,
    pub aggregated_label: SecurityLabel,
}

impl TurnGroup {
    /// Computes the lattice join of all part labels in this group.
    pub fn recompute_aggregated_label(&self) -> SecurityLabel {
        let mut acc = self.aggregated_label.normalized();
        for part in &self.parts {
            acc = acc.join(&part.label);
        }
        acc
    }
}

/// Complete L0 semantic input structure before IFC, budgeting, and layout.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct L0ContextInput {
    pub schema_version: u32,
    pub tenant_id: String,
    pub execution_id: String,
    pub target_model: TargetModelSpec,
    pub consumer: ConsumerProfile,
    pub policy: AttemptPolicy,
    pub state_revision: u64,
    pub units: Vec<SourceUnit>,
    pub history: Vec<TurnGroup>,
}

/// Errors arising during L0 validation or canonical digest computation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum L0Error {
    DuplicateUnitId(String),
    NonFiniteFloat,
    SerializationFailed(String),
    UnpairedToolCalls { turn_index: u32, detail: String },
}

impl fmt::Display for L0Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateUnitId(id) => write!(f, "duplicate L0 unit id: {id}"),
            Self::NonFiniteFloat => write!(f, "JSON contains non-finite float"),
            Self::SerializationFailed(msg) => write!(f, "canonical JSON error: {msg}"),
            Self::UnpairedToolCalls { turn_index, detail } => {
                write!(f, "turn {turn_index} violates tool-call/result pairing: {detail}")
            }
        }
    }
}

impl std::error::Error for L0Error {}

/// Lowercase hex SHA-256 digest helper used across L0-L3.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Validates structural L0 invariants (unique unit IDs and atomic tool pairing).
pub fn validate_l0_input(input: &L0ContextInput) -> Result<(), L0Error> {
    let mut seen = HashSet::new();
    for unit in &input.units {
        if !seen.insert(unit.id.as_str()) {
            return Err(L0Error::DuplicateUnitId(unit.id.clone()));
        }
    }
    for group in &input.history {
        validate_turn_group(group)?;
    }
    Ok(())
}

/// Verifies that every `AssistantToolUse` and `ToolResult` inside `group` is paired by `call_id`.
pub fn validate_turn_group(group: &TurnGroup) -> Result<(), L0Error> {
    let mut expected_calls = Vec::new();
    let mut seen_results = HashSet::new();
    for part in &group.parts {
        match &part.role {
            TurnPartRole::AssistantToolUse { call_id, .. } => {
                expected_calls.push(call_id.as_str());
            }
            TurnPartRole::ToolResult { call_id, .. } => {
                if !expected_calls.contains(&call_id.as_str()) {
                    return Err(L0Error::UnpairedToolCalls {
                        turn_index: group.turn_index,
                        detail: format!("tool_result '{call_id}' has no preceding tool_use"),
                    });
                }
                seen_results.insert(call_id.as_str());
            }
            TurnPartRole::UserText | TurnPartRole::AssistantText => {}
        }
    }
    for call_id in expected_calls {
        if !seen_results.contains(call_id) {
            return Err(L0Error::UnpairedToolCalls {
                turn_index: group.turn_index,
                detail: format!("tool_use '{call_id}' is missing matching tool_result"),
            });
        }
    }
    Ok(())
}

/// Compares two strings by UTF-16 code unit sequence per RFC 8785 Section 3.2.3.
fn cmp_utf16_code_units(a: &str, b: &str) -> std::cmp::Ordering {
    a.encode_utf16().cmp(b.encode_utf16())
}

fn write_canonical_json_value(value: &serde_json::Value, out: &mut String) -> Result<(), L0Error> {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    return Err(L0Error::NonFiniteFloat);
                }
            }
            let encoded =
                serde_json::to_string(n).map_err(|e| L0Error::SerializationFailed(e.to_string()))?;
            out.push_str(&encoded);
        }
        serde_json::Value::String(s) => {
            let encoded =
                serde_json::to_string(s).map_err(|e| L0Error::SerializationFailed(e.to_string()))?;
            out.push_str(&encoded);
        }
        serde_json::Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_json_value(item, out)?;
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
            entries.sort_by(|(ka, _), (kb, _)| cmp_utf16_code_units(ka, kb));
            out.push('{');
            for (idx, (k, v)) in entries.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let encoded_key = serde_json::to_string(k)
                    .map_err(|e| L0Error::SerializationFailed(e.to_string()))?;
                out.push_str(&encoded_key);
                out.push(':');
                write_canonical_json_value(v, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Serializes any `serde_json::Value` to strict RFC 8785 JCS-style canonical UTF-8 JSON.
pub fn canonicalize_json_value(value: &serde_json::Value) -> Result<String, L0Error> {
    let mut out = String::new();
    write_canonical_json_value(value, &mut out)?;
    Ok(out)
}

/// Produces a normalized L0 clone with sorted key IDs and canonicalized unit/turn ordering
/// for deterministic JSON replay.
fn normalize_l0_for_digest(input: &L0ContextInput) -> L0ContextInput {
    let mut normalized = input.clone();
    normalized.policy.disclosure_caveats.sort();
    normalized.policy.disclosure_caveats.dedup();
    for unit in &mut normalized.units {
        unit.label = unit.label.normalized();
    }
    for group in &mut normalized.history {
        group.aggregated_label = group.recompute_aggregated_label();
        for part in &mut group.parts {
            part.label = part.label.normalized();
        }
    }
    normalized
}

/// Produces deterministic RFC 8785 JCS-style canonical JSON for an `L0ContextInput`.
pub fn canonical_json_l0(input: &L0ContextInput) -> Result<String, L0Error> {
    let normalized = normalize_l0_for_digest(input);
    let value =
        serde_json::to_value(&normalized).map_err(|e| L0Error::SerializationFailed(e.to_string()))?;
    canonicalize_json_value(&value)
}

/// Computes the deterministic SHA-256 hex digest of an `L0ContextInput`.
pub fn digest_l0(input: &L0ContextInput) -> Result<String, L0Error> {
    let canonical = canonical_json_l0(input)?;
    Ok(sha256_hex(canonical.as_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_json_sorts_nested_object_keys_deterministically() {
        let a: serde_json::Value = serde_json::json!({
            "z": 1,
            "a": { "d": true, "b": "hello", "c": [3, 2, 1] }
        });
        let b: serde_json::Value = serde_json::json!({
            "a": { "b": "hello", "c": [3, 2, 1], "d": true },
            "z": 1
        });
        assert_eq!(
            canonicalize_json_value(&a).unwrap(),
            canonicalize_json_value(&b).unwrap()
        );
        assert_eq!(
            canonicalize_json_value(&a).unwrap(),
            r#"{"a":{"b":"hello","c":[3,2,1],"d":true},"z":1}"#
        );
    }

    #[test]
    fn security_label_join_is_associative_commutative_idempotent() {
        let l1 = SecurityLabel {
            authority: AuthorityTier::RolePlaybook,
            disclosure: DisclosureScope::Internal,
            provenance: ProvenanceOrigin::SenderSupplied,
            content_key_ids: vec!["k2".into(), "k1".into()],
            encryption_scope: EncryptionScope::Subjects(["alice".into()].into()),
        };
        let l2 = SecurityLabel {
            authority: AuthorityTier::ToolOutput,
            disclosure: DisclosureScope::Confidential,
            provenance: ProvenanceOrigin::ExternalWeb,
            content_key_ids: vec!["k3".into(), "k1".into()],
            encryption_scope: EncryptionScope::Subjects(["bob".into()].into()),
        };
        let l3 = SecurityLabel {
            authority: AuthorityTier::AuthoritativeFact,
            disclosure: DisclosureScope::TenantRestricted,
            provenance: ProvenanceOrigin::ToolSupplied,
            content_key_ids: vec!["k4".into()],
            encryption_scope: EncryptionScope::Execution,
        };

        assert_eq!(l1.join(&l2), l2.join(&l1));
        assert_eq!(l1.join(&l2).join(&l3), l1.join(&l2.join(&l3)));
        assert_eq!(l1.join(&l1), l1.normalized());
    }
}
