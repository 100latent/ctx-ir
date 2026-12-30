//! L0: Canonical semantic context inputs, security labels, and strict RFC 8785 JCS digests.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;

/// Target LLM wire family supported by L3 lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ProviderTarget {
    Anthropic,
    OpenAI,
    OpenAiResponses,
    Gemini,
}

/// The message role that carries trusted instructions (Zones 1-3) on the OpenAI wire
/// formats (Chat Completions and Responses). Anthropic and Gemini have one dedicated
/// instruction field each, so this setting does not apply to them.
///
/// OpenAI's own API takes either role. Servers that speak the OpenAI format for other
/// models (vLLM, SGLang, llama.cpp, gateways in front of them) render the messages
/// through the model's chat template, and most templates know only `system`: Qwen and
/// GLM templates skip a `developer` message without an error, and Gemma, Mistral and
/// Qwen 3.5+ templates accept `system` only as the first message. Choose
/// [`InstructionRole::System`] for those servers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum InstructionRole {
    /// One `developer` message per trusted block, each its own envelope slot. OpenAI's
    /// recommended role for its own models; the default.
    #[default]
    Developer,
    /// A single leading `system` message holding every trusted block, separated by a
    /// blank line, as one envelope slot. Works with chat templates that require the
    /// system message to come first and to appear at most once.
    System,
}

impl InstructionRole {
    /// True for the default, [`InstructionRole::Developer`].
    pub fn is_default(&self) -> bool {
        *self == Self::Developer
    }
}

/// Target model capacity and token-headroom configuration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TargetModelSpec {
    pub provider: ProviderTarget,
    pub model_id: String,
    /// Overrides the built-in capability defaults for this target, for a limit the
    /// provider has changed or an OpenAI-compatible server that lacks a feature. `None`
    /// uses [`crate::profile::TargetCapabilities::for_target`]. Lowering, the cache plan
    /// and the receipt all read it through [`TargetModelSpec::effective_capabilities`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<crate::profile::TargetCapabilities>,
    pub context_window: u32,
    pub requested_budget: Option<u32>,
    pub output_headroom: u32,
    /// How much the model reasons (default: whatever the provider does for the model).
    /// JSON written before this setting existed held a token count in `thinking_budget`,
    /// which still loads.
    #[serde(
        default,
        alias = "thinking_budget",
        deserialize_with = "crate::reasoning::deserialize_reasoning",
        skip_serializing_if = "crate::reasoning::Reasoning::is_provider_default"
    )]
    pub reasoning: crate::reasoning::Reasoning,
    /// Role of the trusted instruction messages on the OpenAI wire formats
    /// (default [`InstructionRole::Developer`]). Ignored for Anthropic and Gemini.
    #[serde(default, skip_serializing_if = "InstructionRole::is_default")]
    pub instruction_role: InstructionRole,
}

/// Trust/authority tier of a source unit.
/// Ordered from highest authority (`SystemInstruction`) to lowest (`ExternalObservation`)
/// so lattice joins take `max` to preserve the weakest authority bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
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

impl AuthorityTier {
    pub const ALL: &'static [AuthorityTier] = &[
        AuthorityTier::SystemInstruction,
        AuthorityTier::OrgPolicy,
        AuthorityTier::RolePlaybook,
        AuthorityTier::AuthoritativeFact,
        AuthorityTier::MissionSpec,
        AuthorityTier::MemoryItem,
        AuthorityTier::ToolOutput,
        AuthorityTier::UserInput,
        AuthorityTier::ExternalObservation,
    ];
}

/// Confidentiality / disclosure tier (sensitivity).
/// Ordered from least restrictive (`Public`) to most restrictive (`Secret`).
///
/// - `Public`: may be shown to anyone, outside the organization included. The only tier
///   [`Caveat::DisclosableOnly`] admits.
/// - `Internal`: private to the organization.
/// - `TenantRestricted`: limited to some people or teams inside the tenant.
/// - `Confidential`: the most sensitive content a model may still see, such as personal
///   data. Never given to a hired delegate (see [`AttemptPolicy::hired_delegation`]).
/// - `Secret`: never reaches any model under any policy, in any form: not in full, not
///   as a redacted projection, a digest or an alternate form, and not through compaction
///   or an incremental delta. Use it for credentials, keys and anything else whose mere
///   digest could matter. An optional `Secret` unit or delta is omitted, and so is an
///   older history turn, with everything before it. A required unit, the newest history
///   turn or a compaction summary carrying `Secret` refuses the compile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum DisclosureScope {
    Public,
    Internal,
    TenantRestricted,
    Confidential,
    Secret,
}

impl DisclosureScope {
    /// Every tier, in lattice order.
    pub const ALL: &'static [DisclosureScope] = &[
        DisclosureScope::Public,
        DisclosureScope::Internal,
        DisclosureScope::TenantRestricted,
        DisclosureScope::Confidential,
        DisclosureScope::Secret,
    ];

    /// True above `Public`: content that must not leave the organization.
    pub fn is_private(self) -> bool {
        self > DisclosureScope::Public
    }
}

/// Origin class for information-flow provenance tracking.
/// Ordered from cleanest (`TrustedDeterministic`) to most tainted (`ExternalWeb`).
///
/// - `TrustedDeterministic`: produced by the application itself.
/// - `SenderSupplied`: typed by the person the application serves.
/// - `ToolSupplied`: output of the application's own tools.
/// - `OutsideSupplied`: supplied by a party outside the application's trust boundary
///   that is not the open web, such as a vendor, partner, contractor or hired agent, or a
///   document one of them uploaded.
/// - `ExternalWeb`: fetched from the open web or another untrusted source.
///
/// `OutsideSupplied` and `ExternalWeb` are *outside* content (see [`Self::is_outside`]):
/// [`Caveat::NoExternalContent`] excludes both.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ProvenanceOrigin {
    TrustedDeterministic,
    SenderSupplied,
    ToolSupplied,
    OutsideSupplied,
    ExternalWeb,
}

impl ProvenanceOrigin {
    /// Every origin, in lattice order.
    pub const ALL: &'static [ProvenanceOrigin] = &[
        ProvenanceOrigin::TrustedDeterministic,
        ProvenanceOrigin::SenderSupplied,
        ProvenanceOrigin::ToolSupplied,
        ProvenanceOrigin::OutsideSupplied,
        ProvenanceOrigin::ExternalWeb,
    ];

    /// True for content from outside the trust boundary (`OutsideSupplied`, `ExternalWeb`).
    pub fn is_outside(self) -> bool {
        self >= ProvenanceOrigin::OutsideSupplied
    }

    /// True for content rendered as data in a `<retrieved-data>` wrapper rather than as
    /// plain text: tool output and outside content.
    pub fn is_wrapped_data(self) -> bool {
        self >= ProvenanceOrigin::ToolSupplied
    }
}

/// Key-destruction / cryptographic erasure scope.
/// Forms a join-semilattice isomorphic to `(execution_scoped: bool, subjects: BTreeSet<String>)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum EncryptionScope {
    Tenant,
    Execution,
    Subjects(BTreeSet<String>),
    ExecutionAndSubjects(BTreeSet<String>),
}

impl EncryptionScope {
    /// Joins two encryption scopes while preserving both execution retention and all subject scopes.
    pub fn join(&self, other: &Self) -> Self {
        let (exec_a, subj_a) = self.decompose();
        let (exec_b, subj_b) = other.decompose();
        let exec = exec_a || exec_b;
        let mut subjects = subj_a;
        subjects.extend(subj_b);

        match (exec, subjects.is_empty()) {
            (false, true) => Self::Tenant,
            (true, true) => Self::Execution,
            (false, false) => Self::Subjects(subjects),
            (true, false) => Self::ExecutionAndSubjects(subjects),
        }
    }

    /// Collapses empty subject sets to their canonical scope (`Tenant` / `Execution`).
    pub fn normalized(&self) -> Self {
        match self {
            Self::Subjects(s) if s.is_empty() => Self::Tenant,
            Self::ExecutionAndSubjects(s) if s.is_empty() => Self::Execution,
            other => other.clone(),
        }
    }

    fn decompose(&self) -> (bool, BTreeSet<String>) {
        match self {
            Self::Tenant => (false, BTreeSet::new()),
            Self::Execution => (true, BTreeSet::new()),
            Self::Subjects(s) => (false, s.clone()),
            Self::ExecutionAndSubjects(s) => (true, s.clone()),
        }
    }
}

/// Information-flow security label attached to every context unit and turn group.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SecurityLabel {
    pub authority: AuthorityTier,
    pub disclosure: DisclosureScope,
    pub provenance: ProvenanceOrigin,
    pub content_key_ids: Vec<String>,
    pub encryption_scope: EncryptionScope,
}

impl SecurityLabel {
    /// A label for content the application itself produced (system prompts, policies,
    /// tool catalogs, verified facts). Only this provenance may enter Zones 0-3.
    pub fn trusted(authority: AuthorityTier) -> Self {
        Self::with(authority, ProvenanceOrigin::TrustedDeterministic)
    }

    /// A label for content a person typed (user messages), and by convention earlier
    /// assistant output.
    pub fn sender_supplied(authority: AuthorityTier) -> Self {
        Self::with(authority, ProvenanceOrigin::SenderSupplied)
    }

    /// A label for tool output.
    pub fn tool_output() -> Self {
        Self::with(AuthorityTier::ToolOutput, ProvenanceOrigin::ToolSupplied)
    }

    /// A label for content supplied by a party outside the trust boundary that is not the
    /// open web (a vendor, partner or hired agent). [`Caveat::NoExternalContent`]
    /// excludes it.
    pub fn outside_supplied() -> Self {
        Self::with(
            AuthorityTier::ExternalObservation,
            ProvenanceOrigin::OutsideSupplied,
        )
    }

    /// A label for content fetched from the web or another untrusted source. Under
    /// `irreversible_actions` such content is redacted.
    pub fn external_web() -> Self {
        Self::with(
            AuthorityTier::ExternalObservation,
            ProvenanceOrigin::ExternalWeb,
        )
    }

    /// An `Internal`, tenant-scoped label with the given authority and provenance.
    pub fn with(authority: AuthorityTier, provenance: ProvenanceOrigin) -> Self {
        Self {
            authority,
            disclosure: DisclosureScope::Internal,
            provenance,
            content_key_ids: Vec::new(),
            encryption_scope: EncryptionScope::Tenant,
        }
    }

    /// Creates a label with all fields specified.
    pub fn new(
        authority: AuthorityTier,
        disclosure: DisclosureScope,
        provenance: ProvenanceOrigin,
        content_key_ids: Vec<String>,
        encryption_scope: EncryptionScope,
    ) -> Self {
        Self {
            authority,
            disclosure,
            provenance,
            content_key_ids,
            encryption_scope,
        }
    }

    /// Sets the disclosure tier on this label.
    pub fn with_disclosure(mut self, disclosure: DisclosureScope) -> Self {
        self.disclosure = disclosure;
        self
    }

    /// Sets the provenance origin on this label.
    pub fn with_provenance(mut self, provenance: ProvenanceOrigin) -> Self {
        self.provenance = provenance;
        self
    }

    /// Sets the authority tier on this label.
    pub fn with_authority(mut self, authority: AuthorityTier) -> Self {
        self.authority = authority;
        self
    }

    /// Sets the content encryption key IDs on this label.
    pub fn with_key_ids(mut self, content_key_ids: Vec<String>) -> Self {
        self.content_key_ids = content_key_ids;
        self
    }

    /// Sets the encryption scope on this label.
    pub fn with_encryption_scope(mut self, encryption_scope: EncryptionScope) -> Self {
        self.encryption_scope = encryption_scope;
        self
    }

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
            encryption_scope: self.encryption_scope.normalized(),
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

/// Disclosure and content-admission caveats.
///
/// A caveat holds for the whole attempt: every unit, history part, incremental delta,
/// alternate form, compaction summary and reconciled fact is judged against it, and
/// `l1::L1Plan::verify` and `l2::L2Layout::verify` judge stored plans
/// and layouts again before they are lowered. A refused required item fails the
/// compile; a refused optional item is omitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Caveat {
    /// Admit only content that may leave the organization: `Public` only. Same as
    /// `MaxDisclosure(Public)`.
    DisclosableOnly,
    /// Admit no outside content: excludes `OutsideSupplied` and `ExternalWeb`
    /// provenance. Same as `MaxProvenance(ToolSupplied)`.
    NoExternalContent,
    /// Admit only content at or below this disclosure tier.
    MaxDisclosure(DisclosureScope),
    /// Admit only content at or below this provenance origin.
    MaxProvenance(ProvenanceOrigin),
}

/// Security and evaluation policy governing a compilation attempt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct AttemptPolicy {
    pub irreversible_actions: bool,
    pub disclosure_caveats: Vec<Caveat>,
    pub blind_evaluation: bool,
    /// The request goes to a recipient outside the trust boundary (a hired model, vendor
    /// or contractor agent). Such a recipient is never given `Confidential` content, and
    /// may be given private content (above `Public`) or outside content, never both: an
    /// outside party's text must not steer a model that also holds private data. The
    /// policy must choose the side up front with a caveat: `NoExternalContent` (or a
    /// `MaxProvenance` below `OutsideSupplied`) for the private side, or
    /// `DisclosableOnly` (or `MaxDisclosure(Public)`) for the outside side. A hired
    /// policy that chooses neither is rejected by [`validate_policy`].
    pub hired_delegation: bool,
    /// Limits on which content each tool may act on, for requests that offer both safe
    /// and risky tools. `None` sets no per-tool limits. They add to
    /// `irreversible_actions` and never loosen it. See [`crate::permissions`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_permissions: Option<crate::permissions::ToolPermissions>,
}

impl AttemptPolicy {
    /// The highest disclosure tier any caveat admits (`Confidential` when uncapped;
    /// `Secret` is never admitted).
    pub fn disclosure_ceiling(&self) -> DisclosureScope {
        let mut ceiling = DisclosureScope::Confidential;
        for c in &self.disclosure_caveats {
            match c {
                Caveat::DisclosableOnly => ceiling = ceiling.min(DisclosureScope::Public),
                Caveat::MaxDisclosure(cap) => ceiling = ceiling.min(*cap),
                Caveat::NoExternalContent | Caveat::MaxProvenance(_) => {}
            }
        }
        if self.hired_delegation {
            ceiling = ceiling.min(DisclosureScope::TenantRestricted);
        }
        ceiling
    }

    /// The most tainted provenance any caveat admits (`ExternalWeb` when uncapped).
    pub fn provenance_ceiling(&self) -> ProvenanceOrigin {
        let mut ceiling = ProvenanceOrigin::ExternalWeb;
        for c in &self.disclosure_caveats {
            match c {
                Caveat::NoExternalContent => ceiling = ceiling.min(ProvenanceOrigin::ToolSupplied),
                Caveat::MaxProvenance(cap) => ceiling = ceiling.min(*cap),
                Caveat::DisclosableOnly | Caveat::MaxDisclosure(_) => {}
            }
        }
        ceiling
    }
}

/// Checks that a policy is coherent. Today that means a hired delegation chooses a side:
/// its caveats must exclude either all private content (above `Public`) or all outside
/// content (see [`AttemptPolicy::hired_delegation`]). [`validate_l0_input`] runs this.
pub fn validate_policy(policy: &AttemptPolicy) -> Result<(), L0Error> {
    if policy.hired_delegation
        && policy.disclosure_ceiling().is_private()
        && policy.provenance_ceiling().is_outside()
    {
        return Err(L0Error::HiredDelegationSideUnchosen);
    }
    if let Some(ref perms) = policy.tool_permissions {
        for tool in perms.max_disclosure.keys() {
            if !perms.max_provenance.contains_key(tool) {
                return Err(L0Error::ToolWithoutPermission(tool.clone()));
            }
        }
    }
    Ok(())
}

/// Reason a unit is marked as required (fail-closed if refused or over budget).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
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
#[non_exhaustive]
pub enum PriorityTier {
    P3Low,
    P2Normal,
    P1High,
    P0Critical,
}

/// Target optional zone for water-filling budget distribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum OptionalZone {
    DurableFacts,
    MissionMemory,
    SupplementalHistory,
}

impl OptionalZone {
    pub const ALL: &'static [OptionalZone] = &[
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
#[non_exhaustive]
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
#[non_exhaustive]
pub enum FactStatus {
    Verified,
    Disputed,
    Provisional,
}

/// Structured authoritative fact or claim block.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FactBlock {
    pub fact_id: String,
    pub statement: String,
    pub status: FactStatus,
    pub standing_score_bp: Option<u16>,
    pub metadata: serde_json::Value,
}

/// Typed payload atom carried by a `SourceUnit` or `TurnPartNode`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ContentAtom {
    Text(String),
    TypedJson(serde_json::Value),
    Fact(FactBlock),
    #[non_exhaustive]
    MediaRef {
        mime_type: String,
        digest_sha256: String,
        byte_len: u64,
        image_dims: Option<(u32, u32)>,
        media_tokens_estimate: u32,
        /// The pixels, when the image should reach the model. `None` keeps the old
        /// behaviour: the model sees only this descriptor. See [`crate::media`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        source: Option<crate::media::MediaSource>,
    },
    #[non_exhaustive]
    DigestOnlyRef {
        digest_sha256: String,
        byte_len: u64,
        summary_hint: Option<String>,
    },
}

impl ContentAtom {
    /// Creates a [`ContentAtom::MediaRef`] atom.
    pub fn media_ref(
        mime_type: impl Into<String>,
        digest_sha256: impl Into<String>,
        byte_len: u64,
        image_dims: Option<(u32, u32)>,
        media_tokens_estimate: u32,
        source: Option<crate::media::MediaSource>,
    ) -> Self {
        Self::MediaRef {
            mime_type: mime_type.into(),
            digest_sha256: digest_sha256.into(),
            byte_len,
            image_dims,
            media_tokens_estimate,
            source,
        }
    }

    /// Creates a [`ContentAtom::DigestOnlyRef`] atom.
    pub fn digest_only_ref(
        digest_sha256: impl Into<String>,
        byte_len: u64,
        summary_hint: Option<String>,
    ) -> Self {
        Self::DigestOnlyRef {
            digest_sha256: digest_sha256.into(),
            byte_len,
            summary_hint,
        }
    }
}

/// Deterministic representation form for narrow boxes-and-glue degradation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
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
#[non_exhaustive]
pub struct AlternateForm {
    pub form: RepresentationForm,
    pub atom: ContentAtom,
    pub producer_digest_sha256: String,
}

/// Tool schema definition placed in Zone 0.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub input_schema: serde_json::Value,
    pub strict: bool,
}

/// A single semantic input unit entering L0.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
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
#[non_exhaustive]
pub enum TurnPartRole {
    UserText,
    AssistantText,
    #[non_exhaustive]
    AssistantToolUse {
        call_id: String,
        tool_name: String,
        arguments: serde_json::Value,
    },
    #[non_exhaustive]
    ToolResult {
        call_id: String,
        tool_name: String,
        is_error: bool,
    },
    /// Model reasoning from an earlier assistant turn, kept so it can be replayed to the
    /// provider that produced it. The part's atom holds the reasoning text or, when
    /// `redacted`, the provider's opaque payload. Reasoning is checked by the provider, so
    /// it is never rewritten: it is replayed verbatim to a target whose provider equals
    /// `origin`, and dropped for any other target or when IFC would redact it. See
    /// [`crate::replay`] for the shape each provider uses.
    #[non_exhaustive]
    AssistantReasoning {
        origin: ProviderTarget,
        signature: Option<String>,
        redacted: bool,
    },
}

impl TurnPartRole {
    /// Creates an [`TurnPartRole::AssistantToolUse`] role.
    pub fn assistant_tool_use(
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        arguments: serde_json::Value,
    ) -> Self {
        Self::AssistantToolUse {
            call_id: call_id.into(),
            tool_name: tool_name.into(),
            arguments,
        }
    }

    /// Creates a [`TurnPartRole::ToolResult`] role.
    pub fn tool_result(
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        is_error: bool,
    ) -> Self {
        Self::ToolResult {
            call_id: call_id.into(),
            tool_name: tool_name.into(),
            is_error,
        }
    }

    /// Creates an [`TurnPartRole::AssistantReasoning`] role.
    pub fn assistant_reasoning(
        origin: ProviderTarget,
        signature: Option<String>,
        redacted: bool,
    ) -> Self {
        Self::AssistantReasoning {
            origin,
            signature,
            redacted,
        }
    }

    /// Whether a part's text is sent inside a `<retrieved-data>` wrapper: tool results,
    /// and other text from tools or outside. Reasoning goes back exactly as it came. So
    /// does the assistant's own text, whatever the model had read when it wrote it: the
    /// wrapper would teach the model to write wrappers, and providers that check their
    /// reasoning against the conversation reject history that changed.
    pub(crate) fn wraps_as_data(&self, provenance: ProvenanceOrigin, atom: &ContentAtom) -> bool {
        match self {
            Self::ToolResult { .. } => true,
            Self::AssistantReasoning { .. } => false,
            Self::AssistantText if matches!(atom, ContentAtom::Text(_)) => false,
            _ => provenance.is_wrapped_data(),
        }
    }

    /// True for parts the provider renders on the assistant side.
    pub fn is_assistant(&self) -> bool {
        matches!(
            self,
            Self::AssistantText | Self::AssistantToolUse { .. } | Self::AssistantReasoning { .. }
        )
    }
}

/// A part inside a `TurnGroup`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TurnPartNode {
    pub id: String,
    pub role: TurnPartRole,
    pub label: SecurityLabel,
    pub atom: ContentAtom,
}

/// Atomic conversation turn keeping assistant tool calls paired with their results.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TurnGroup {
    pub turn_index: u32,
    pub parts: Vec<TurnPartNode>,
    pub aggregated_label: SecurityLabel,
}

impl TurnGroup {
    /// True when the group opens with user text. Providers require a conversation to
    /// start on the user side, so only such a group can be the oldest kept turn.
    pub fn starts_with_user(&self) -> bool {
        matches!(
            self.parts.first().map(|p| &p.role),
            Some(TurnPartRole::UserText)
        )
    }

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
#[non_exhaustive]
pub struct L0ContextInput {
    /// Always [`L0_SCHEMA_VERSION`]; any other value is refused.
    pub schema_version: u32,
    pub tenant_id: String,
    pub execution_id: String,
    pub target_model: TargetModelSpec,
    pub policy: AttemptPolicy,
    pub state_revision: u64,
    pub units: Vec<SourceUnit>,
    pub history: Vec<TurnGroup>,
    /// Sampling settings and extra request fields passed through to the provider.
    #[serde(default)]
    pub request_params: RequestParams,
    /// How the zones group into cache segments (default: [`crate::profile::ContextProfile::standard`]).
    #[serde(
        default,
        skip_serializing_if = "crate::profile::ContextProfile::is_standard"
    )]
    pub context_profile: crate::profile::ContextProfile,
    /// A trusted user message to send when the request would otherwise hold no
    /// conversation: no Zone 4 data and no Zone 5 history, only instructions, facts and
    /// tools. Every provider needs a user turn to answer (Anthropic and Gemini reject a
    /// request without one; many open-model chat templates raise an error or drop the
    /// system prompt), so without this such a request fails with
    /// `L3Error::EmptyConversation`. Not sent when the request holds any conversation.
    /// Counted in the fixed overhead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opening_turn: Option<String>,
    /// Which source versions the units and history parts were read from, what was derived
    /// from what, and what to do with items that are out of date (see [`crate::lineage`]).
    #[serde(default, skip_serializing_if = "crate::lineage::Lineage::is_empty")]
    pub lineage: crate::lineage::Lineage,
    /// Provider-executed server tools (web search, code execution, remote MCP, etc.).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub server_tools: Vec<ServerTool>,
    /// Units that share a cap of their own and are each kept whole or left out, before the
    /// other optional content is fitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_group: Option<PinnedGroup>,
}

/// Units fitted together, ahead of the other optional content, under a cap of their own.
///
/// Use it for a small, ordered selection made elsewhere, such as the brief, handover notes
/// and memory an agent starts with, where one long item should not cost the shorter ones
/// after it their place.
///
/// The group's required units take up the cap first; if they measure over it, the compile
/// fails with [`crate::CompileError::PinnedGroupOverCap`]. Then each optional unit, in the
/// order of `unit_ids`, is kept whole if it fits what is left of both the cap and the
/// budget. If it does not, it is left out and the next one is tried. A unit of the group is
/// never cut to an alternate form, and its tier and score do not matter. Policy still comes
/// first: it can refuse a unit or replace it with a redacted stub, which then counts at the
/// stub's size. What the group does not use goes to the rest.
///
/// **A larger budget can leave a unit out.** Fitting without a group keeps, at a larger
/// budget, everything it kept at a smaller one. With a group that holds only where the
/// smaller budget still has room for the whole cap once overhead and required content are
/// counted. Below that, more room can admit a long unit early in the group and leave none
/// for a shorter one after it, or for content outside the group. A budget retry
/// ([`crate::receipt::CompilationReceipt::budget_retries`]) fits again in less room, so it
/// can bring a compile below that point.
///
/// ctx-ir 0.3.0 and older ignore the group when they read a stored input that has one.
///
/// The group applies to one compile from L0. A layout does not remember it, so
/// [`crate::Session::tighten_policy`] fits what was kept by the ordinary rules.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PinnedGroup {
    /// IDs of units in [`L0ContextInput::units`], each named once, in the order to try them.
    pub unit_ids: Vec<String>,
    /// Most tokens the group's units may take together, required ones included, as the
    /// size oracle measures them.
    pub max_tokens: u32,
}

// Constructors for the input types. The types are `#[non_exhaustive]`, so callers build
// them here and set anything else by field; a field added later then breaks no one.

impl PinnedGroup {
    /// A group of `unit_ids`, in this order, that may take `max_tokens` together.
    pub fn new<I, S>(unit_ids: I, max_tokens: u32) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            unit_ids: unit_ids.into_iter().map(Into::into).collect(),
            max_tokens,
        }
    }
}

impl FactBlock {
    /// A fact with no standing score and no metadata.
    pub fn new(
        fact_id: impl Into<String>,
        statement: impl Into<String>,
        status: FactStatus,
    ) -> Self {
        Self {
            fact_id: fact_id.into(),
            statement: statement.into(),
            status,
            standing_score_bp: None,
            metadata: serde_json::json!({}),
        }
    }
}

impl AlternateForm {
    /// An alternate form of `atom`, with the digest the compiler checks it against.
    pub fn new(form: RepresentationForm, atom: ContentAtom) -> Result<Self, L0Error> {
        Ok(Self {
            form,
            producer_digest_sha256: canonical_atom_digest(&atom)?,
            atom,
        })
    }
}

impl ToolDefinition {
    /// A tool whose arguments follow the JSON Schema `input_schema`, not in strict mode.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        input_schema: serde_json::Value,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema,
            strict: false,
        }
    }
}

impl SourceUnit {
    /// A unit shown under its ID, with the authority its label carries, no alternate forms
    /// and no tool definition. It is not marked as a verifiable claim.
    pub fn new(
        id: impl Into<String>,
        label: SecurityLabel,
        retention: Retention,
        atom: impl Into<ContentAtom>,
    ) -> Self {
        let id = id.into();
        Self {
            display_name: id.clone(),
            id,
            authority: label.authority,
            label,
            retention,
            verifiable_claim: false,
            atom: atom.into(),
            alternates: Vec::new(),
            tool_definition: None,
        }
    }
}

impl TurnPartNode {
    pub fn new(
        id: impl Into<String>,
        role: TurnPartRole,
        label: SecurityLabel,
        atom: impl Into<ContentAtom>,
    ) -> Self {
        Self {
            id: id.into(),
            role,
            label,
            atom: atom.into(),
        }
    }
}

impl TurnGroup {
    /// A turn whose parts keep their own labels (`aggregated_label` is at its floor).
    /// [`crate::builder::TurnBuilder`] is shorter for the usual kinds of part.
    pub fn new(turn_index: u32, parts: Vec<TurnPartNode>) -> Self {
        Self {
            turn_index,
            parts,
            aggregated_label: SecurityLabel::bottom(),
        }
    }
}

impl L0ContextInput {
    /// An empty input for `target_model` under the default policy, with tenant and
    /// execution `"default"`.
    pub fn new(target_model: TargetModelSpec) -> Self {
        Self {
            schema_version: L0_SCHEMA_VERSION,
            tenant_id: "default".into(),
            execution_id: "default".into(),
            target_model,
            policy: AttemptPolicy::default(),
            state_revision: 0,
            units: Vec::new(),
            history: Vec::new(),
            request_params: RequestParams::default(),
            context_profile: Default::default(),
            opening_turn: None,
            pinned_group: None,
            lineage: Default::default(),
            server_tools: Vec::new(),
        }
    }
}

impl TargetModelSpec {
    /// A target with a 200k-token window, 4096 output tokens, the provider's
    /// default reasoning and no requested budget cap. Adjust the fields or
    /// use [`crate::builder::ContextBuilder`].
    pub fn new(provider: ProviderTarget, model_id: impl Into<String>) -> Self {
        Self {
            provider,
            model_id: model_id.into(),
            capabilities: None,
            context_window: 200_000,
            requested_budget: None,
            output_headroom: 4_096,
            reasoning: Default::default(),
            instruction_role: InstructionRole::Developer,
        }
    }
}

impl TargetModelSpec {
    /// The capabilities requests are planned and lowered with: the caller's override when
    /// set, otherwise [`crate::profile::TargetCapabilities::for_target`].
    pub fn effective_capabilities(&self) -> crate::profile::TargetCapabilities {
        self.capabilities
            .clone()
            .unwrap_or_else(|| crate::profile::TargetCapabilities::for_target(self))
    }

    /// Output tokens reserved for reasoning on top of `output_headroom`: the token budget,
    /// or [`ReasoningEffort::reserved_tokens`](crate::reasoning::ReasoningEffort::reserved_tokens)
    /// for the level this model gets. Zero under the provider's default and when off.
    pub fn reasoning_reserve(&self) -> u32 {
        self.reasoning_plan().reserve()
    }

    pub(crate) fn reasoning_plan(&self) -> crate::reasoning::ReasoningPlan {
        crate::reasoning::ReasoningPlan::new(self.reasoning, &self.effective_capabilities())
    }
}

impl Default for AttemptPolicy {
    /// Reversible actions, no caveats.
    fn default() -> Self {
        Self {
            irreversible_actions: false,
            disclosure_caveats: Vec::new(),
            blind_evaluation: false,
            hired_delegation: false,
            tool_permissions: None,
        }
    }
}

impl From<&str> for ContentAtom {
    fn from(value: &str) -> Self {
        Self::Text(value.to_string())
    }
}

impl From<String> for ContentAtom {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<serde_json::Value> for ContentAtom {
    fn from(value: serde_json::Value) -> Self {
        Self::TypedJson(value)
    }
}

/// Provider-executed server tool (web search, code execution, file search, remote MCP,
/// or URL context).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ServerTool {
    /// Provider-hosted web search tool.
    #[non_exhaustive]
    WebSearch {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        allowed_domains: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        blocked_domains: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_uses: Option<u32>,
    },
    /// Provider-hosted sandboxed code execution / interpreter.
    CodeExecution,
    /// Provider-hosted vector store / file search.
    #[non_exhaustive]
    FileSearch {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        vector_store_ids: Vec<String>,
    },
    /// Remote MCP server invoked directly by the provider.
    #[non_exhaustive]
    RemoteMcp {
        server_label: String,
        server_url: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        allowed_tools: Vec<String>,
        /// Approval policy for remote MCP calls (e.g., `"never"` or `"always"` on OpenAI
        /// Responses). When `None`, the provider's default applies.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        require_approval: Option<String>,
    },
    /// Provider-hosted URL fetching/grounding.
    UrlContext,
}

impl ServerTool {
    pub fn web_search() -> Self {
        Self::WebSearch {
            allowed_domains: Vec::new(),
            blocked_domains: Vec::new(),
            max_uses: None,
        }
    }

    /// Sets `allowed_domains` when this tool is [`ServerTool::WebSearch`].
    pub fn with_allowed_domains(mut self, domains: Vec<String>) -> Self {
        if let Self::WebSearch {
            allowed_domains, ..
        } = &mut self
        {
            *allowed_domains = domains;
        }
        self
    }

    /// Sets `blocked_domains` when this tool is [`ServerTool::WebSearch`].
    pub fn with_blocked_domains(mut self, domains: Vec<String>) -> Self {
        if let Self::WebSearch {
            blocked_domains, ..
        } = &mut self
        {
            *blocked_domains = domains;
        }
        self
    }

    /// Sets `max_uses` when this tool is [`ServerTool::WebSearch`].
    pub fn with_max_uses(mut self, max_uses: u32) -> Self {
        if let Self::WebSearch { max_uses: m, .. } = &mut self {
            *m = Some(max_uses);
        }
        self
    }

    pub fn code_execution() -> Self {
        Self::CodeExecution
    }

    pub fn file_search(vector_store_ids: Vec<String>) -> Self {
        Self::FileSearch { vector_store_ids }
    }

    pub fn remote_mcp(
        server_label: impl Into<String>,
        server_url: impl Into<String>,
        allowed_tools: Vec<String>,
    ) -> Self {
        Self::RemoteMcp {
            server_label: server_label.into(),
            server_url: server_url.into(),
            allowed_tools,
            require_approval: None,
        }
    }

    /// Sets `require_approval` (e.g., `"never"` or `"always"`) when this tool is
    /// [`ServerTool::RemoteMcp`].
    pub fn with_require_approval(mut self, mode: impl Into<String>) -> Self {
        if let Self::RemoteMcp {
            require_approval, ..
        } = &mut self
        {
            *require_approval = Some(mode.into());
        }
        self
    }

    pub fn url_context() -> Self {
        Self::UrlContext
    }

    /// True for server tools that can fetch external/web/MCP content outside the caller's
    /// direct authorization gate.
    pub fn touches_external_web(&self) -> bool {
        matches!(
            self,
            Self::WebSearch { .. } | Self::UrlContext | Self::RemoteMcp { .. }
        )
    }
}

fn default_true() -> bool {
    true
}

/// Structured JSON Schema output constraint lowered across all 4 providers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StructuredOutput {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub schema: serde_json::Value,
    #[serde(default = "default_true")]
    pub strict: bool,
}

impl StructuredOutput {
    /// Creates a new strict [`StructuredOutput`] schema constraint.
    pub fn new(name: impl Into<String>, schema: serde_json::Value) -> Self {
        Self {
            name: name.into(),
            description: None,
            schema,
            strict: true,
        }
    }
}

/// Portable tool-selection control lowered across all 4 providers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ToolChoice {
    Auto,
    Any,
    None,
    Tool(String),
}

/// Portable reasoning-summary verbosity for OpenAI Responses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum ReasoningSummary {
    Auto,
    Concise,
    Detailed,
}

impl ReasoningSummary {
    pub fn wire_name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Concise => "concise",
            Self::Detailed => "detailed",
        }
    }
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// Request settings ctx-ir does not plan around but passes through to the provider.
///
/// `temperature`, `top_p` and `stop_sequences` are mapped to each provider's field names
/// (Gemini puts them inside `generationConfig`). `extra` holds top-level request fields
/// sent verbatim, such as `metadata`, `service_tier` or `user`; a key the lowering owns
/// (`model`, `messages`, `tools`, token limits, thinking settings and so on) is rejected
/// at lowering time so passthrough cannot override a planned field.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct RequestParams {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<serde_json::Number>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<serde_json::Number>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured_output: Option<StructuredOutput>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub include_encrypted_reasoning: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_summary: Option<ReasoningSummary>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub include_thoughts: bool,
    /// Opt-in Gemini 3 native `functionResponse.parts` for tool-result media.
    #[serde(default, skip_serializing_if = "is_false")]
    pub multimodal_tool_responses: bool,
    /// Portable streaming flag. Emits `"stream": true` for Anthropic and OpenAI (plus
    /// `"stream_options": {"include_usage": true}` on OpenAI Chat Completions unless
    /// overridden via `extra`). Ignored in the body on Gemini, where streaming is selected
    /// via the `:streamGenerateContent?alt=sse` URL.
    #[serde(default, skip_serializing_if = "is_false")]
    pub stream: bool,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl RequestParams {
    /// True when nothing is set.
    pub fn is_empty(&self) -> bool {
        self.temperature.is_none()
            && self.top_p.is_none()
            && self.stop_sequences.is_empty()
            && self.structured_output.is_none()
            && self.tool_choice.is_none()
            && self.parallel_tool_calls.is_none()
            && !self.include_encrypted_reasoning
            && self.reasoning_summary.is_none()
            && !self.include_thoughts
            && !self.multimodal_tool_responses
            && !self.stream
            && self.extra.is_empty()
    }
}

/// The oldest [`L0ContextInput::schema_version`] this release reads.
pub const OLDEST_L0_SCHEMA_VERSION: u32 = 1;

/// The [`L0ContextInput::schema_version`] this release writes. It goes up when a field changes
/// meaning or when new security/wire fields are added that older readers could silently ignore.
pub const L0_SCHEMA_VERSION: u32 = 2;

/// Errors arising during L0 validation or canonical digest computation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum L0Error {
    /// `schema_version` is not [`L0_SCHEMA_VERSION`].
    UnsupportedSchemaVersion(u32),
    DuplicateUnitId(String),
    #[non_exhaustive]
    AuthorityMismatch {
        unit_id: String,
        unit_authority: AuthorityTier,
        label_authority: AuthorityTier,
    },
    NonFiniteFloat,
    SerializationFailed(String),
    #[non_exhaustive]
    DuplicateCallId {
        turn_index: u32,
        call_id: String,
    },
    #[non_exhaustive]
    UnpairedToolCalls {
        turn_index: u32,
        detail: String,
    },
    /// A `TurnGroup` with no parts lowers to an empty provider message, which every
    /// provider rejects.
    #[non_exhaustive]
    EmptyTurnGroup {
        turn_index: u32,
    },
    /// An image attached to a unit, part or alternate failed its checks (see
    /// [`crate::media::validate_media_atom`]). `id` names the unit or part.
    #[non_exhaustive]
    InvalidMedia {
        id: String,
        detail: String,
    },
    /// `opening_turn` is set but empty or whitespace, which providers reject as a user
    /// message.
    BlankOpeningTurn,
    /// A hired-delegation policy admits both private and outside content; it must
    /// exclude one of them (see [`AttemptPolicy::hired_delegation`]).
    HiredDelegationSideUnchosen,
    /// `ContextBuilder::read_from` or `derived_from` was called with no single item before
    /// it to describe. Use `ContextBuilder::lineage` with the item's ID instead.
    UnattachedLineage,
    /// The policy sets [`AttemptPolicy::tool_permissions`] but does not list this tool.
    ToolWithoutPermission(String),
    /// The [`PinnedGroup`] is empty, names a unit twice, or names one that is not in the
    /// input.
    InvalidPinnedGroup(String),
}

impl fmt::Display for L0Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedSchemaVersion(v) => write!(
                f,
                "L0 schema_version {v} is not supported; this release reads {OLDEST_L0_SCHEMA_VERSION} to {L0_SCHEMA_VERSION}"
            ),
            Self::DuplicateUnitId(id) => write!(f, "duplicate L0 unit id: {id}"),
            Self::AuthorityMismatch {
                unit_id,
                unit_authority,
                label_authority,
            } => write!(
                f,
                "unit '{unit_id}' authority mismatch: unit.authority={unit_authority:?}, label.authority={label_authority:?}"
            ),
            Self::NonFiniteFloat => write!(f, "JSON contains non-finite float"),
            Self::SerializationFailed(msg) => write!(f, "canonical JSON error: {msg}"),
            Self::DuplicateCallId {
                turn_index,
                call_id,
            } => write!(
                f,
                "duplicate tool call_id '{call_id}' encountered in turn {turn_index}"
            ),
            Self::UnpairedToolCalls { turn_index, detail } => {
                write!(f, "turn {turn_index} violates tool-call/result pairing: {detail}")
            }
            Self::EmptyTurnGroup { turn_index } => {
                write!(f, "turn {turn_index} has no parts")
            }
            Self::InvalidMedia { id, detail } => write!(f, "image in '{id}': {detail}"),
            Self::UnattachedLineage => write!(
                f,
                "read_from or derived_from does not follow a single unit or history part"
            ),
            Self::BlankOpeningTurn => write!(f, "opening_turn is empty or whitespace"),
            Self::HiredDelegationSideUnchosen => write!(
                f,
                "hired delegation must exclude either private content (DisclosableOnly or \
                 MaxDisclosure(Public)) or outside content (NoExternalContent or a \
                 MaxProvenance below OutsideSupplied)"
            ),
            Self::ToolWithoutPermission(tool) => {
                write!(f, "tool '{tool}' is offered but tool_permissions does not list it")
            }
            Self::InvalidPinnedGroup(detail) => write!(f, "pinned group: {detail}"),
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

/// Computes the deterministic canonical SHA-256 hex digest of a `ContentAtom`.
pub fn canonical_atom_digest(atom: &ContentAtom) -> Result<String, L0Error> {
    let val =
        serde_json::to_value(atom).map_err(|e| L0Error::SerializationFailed(e.to_string()))?;
    let canonical = canonicalize_json_value(&val)?;
    Ok(sha256_hex(canonical.as_bytes()))
}

/// Validates structural L0 invariants:
/// - a `schema_version` this release reads
/// - unique unit IDs
/// - a coherent policy ([`validate_policy`]) that lists every tool when it sets
///   `tool_permissions`
/// - consistent `unit.authority == unit.label.authority`
/// - strict ordered 1:1 tool exchanges with globally unique `call_id`s across `history`
/// - a non-blank `opening_turn` when one is set
/// - a `pinned_group` that names units of this input, each once, when one is set.
pub fn validate_l0_input(input: &L0ContextInput) -> Result<(), L0Error> {
    if !(OLDEST_L0_SCHEMA_VERSION..=L0_SCHEMA_VERSION).contains(&input.schema_version) {
        return Err(L0Error::UnsupportedSchemaVersion(input.schema_version));
    }
    if input
        .opening_turn
        .as_deref()
        .is_some_and(|t| t.trim().is_empty())
    {
        return Err(L0Error::BlankOpeningTurn);
    }
    validate_policy(&input.policy)?;
    let tools = input
        .units
        .iter()
        .filter_map(|u| u.tool_definition.as_ref());
    if let Some(tool) = input.policy.unlisted_tool(tools.map(|t| t.name.as_str())) {
        return Err(L0Error::ToolWithoutPermission(tool.to_string()));
    }
    let mut seen_units = HashSet::new();
    for unit in &input.units {
        if !seen_units.insert(unit.id.as_str()) {
            return Err(L0Error::DuplicateUnitId(unit.id.clone()));
        }
        if unit.authority != unit.label.authority {
            return Err(L0Error::AuthorityMismatch {
                unit_id: unit.id.clone(),
                unit_authority: unit.authority,
                label_authority: unit.label.authority,
            });
        }
        validate_media(&unit.id, &unit.atom)?;
        for alt in &unit.alternates {
            validate_media(&unit.id, &alt.atom)?;
        }
    }

    if let Some(group) = &input.pinned_group {
        if group.unit_ids.is_empty() {
            return Err(L0Error::InvalidPinnedGroup("it names no units".into()));
        }
        let mut in_group = HashSet::new();
        for id in &group.unit_ids {
            if !seen_units.contains(id.as_str()) {
                return Err(L0Error::InvalidPinnedGroup(format!(
                    "no unit has the id '{id}'"
                )));
            }
            if !in_group.insert(id.as_str()) {
                return Err(L0Error::InvalidPinnedGroup(format!(
                    "it names '{id}' twice"
                )));
            }
        }
    }

    if let Some(so) = &input.request_params.structured_output {
        if so.name.trim().is_empty() || !so.schema.is_object() {
            return Err(L0Error::SerializationFailed(
                "structured_output requires a non-empty name and object schema".into(),
            ));
        }
    }
    if let Some(ToolChoice::Tool(ref name)) = input.request_params.tool_choice {
        let declared = input
            .units
            .iter()
            .filter_map(|u| u.tool_definition.as_ref())
            .any(|t| t.name == *name);
        if !declared {
            return Err(L0Error::SerializationFailed(format!(
                "tool_choice names undeclared tool '{name}'"
            )));
        }
    }
    let mut global_call_ids = HashSet::new();
    for group in &input.history {
        validate_turn_group_with_seen(group, &mut global_call_ids)?;
    }
    Ok(())
}

/// Runs [`crate::media::validate_media_atom`] on `atom`, naming `id` in the error.
pub fn validate_media(id: &str, atom: &ContentAtom) -> Result<(), L0Error> {
    crate::media::validate_media_atom(atom).map_err(|e| L0Error::InvalidMedia {
        id: id.to_string(),
        detail: e.to_string(),
    })
}

/// Validates a standalone `TurnGroup` (strict ordered 1:1 tool-call/result exchanges).
pub fn validate_turn_group(group: &TurnGroup) -> Result<(), L0Error> {
    let mut seen = HashSet::new();
    validate_turn_group_with_seen(group, &mut seen)
}

/// Validates a `TurnGroup` against an already-seen global set of `call_id`s.
pub fn validate_turn_group_with_seen(
    group: &TurnGroup,
    seen_call_ids: &mut HashSet<String>,
) -> Result<(), L0Error> {
    if group.parts.is_empty() {
        return Err(L0Error::EmptyTurnGroup {
            turn_index: group.turn_index,
        });
    }
    let mut pending_calls: Vec<(String, String)> = Vec::new();
    let mut receiving_results = false;

    for part in &group.parts {
        validate_media(&part.id, &part.atom)?;
        match &part.role {
            TurnPartRole::AssistantToolUse {
                call_id, tool_name, ..
            } => {
                if receiving_results && !pending_calls.is_empty() {
                    return Err(L0Error::UnpairedToolCalls {
                        turn_index: group.turn_index,
                        detail: format!(
                            "tool_use '{call_id}' started before all prior pending tool_results arrived"
                        ),
                    });
                }
                if !seen_call_ids.insert(call_id.clone()) {
                    return Err(L0Error::DuplicateCallId {
                        turn_index: group.turn_index,
                        call_id: call_id.clone(),
                    });
                }
                receiving_results = false;
                pending_calls.push((call_id.clone(), tool_name.clone()));
            }
            TurnPartRole::ToolResult {
                call_id, tool_name, ..
            } => {
                let Some((idx, _)) = pending_calls
                    .iter()
                    .enumerate()
                    .find(|(_, (id, _))| id == call_id)
                else {
                    return Err(L0Error::UnpairedToolCalls {
                        turn_index: group.turn_index,
                        detail: format!("tool_result '{call_id}' has no active pending tool_use"),
                    });
                };
                if pending_calls[idx].1 != *tool_name {
                    return Err(L0Error::UnpairedToolCalls {
                        turn_index: group.turn_index,
                        detail: format!(
                            "tool_result '{call_id}' tool_name '{}' does not match tool_use '{}'",
                            tool_name, pending_calls[idx].1
                        ),
                    });
                }
                pending_calls.remove(idx);
                receiving_results = true;
                if pending_calls.is_empty() {
                    receiving_results = false;
                }
            }
            // A model may write text or reason between and after parallel calls. That is
            // still its own message; only the results must not be interrupted.
            TurnPartRole::AssistantText | TurnPartRole::AssistantReasoning { .. }
                if !receiving_results => {}
            TurnPartRole::UserText
            | TurnPartRole::AssistantText
            | TurnPartRole::AssistantReasoning { .. } => {
                if !pending_calls.is_empty() {
                    return Err(L0Error::UnpairedToolCalls {
                        turn_index: group.turn_index,
                        detail: "text part cannot interrupt active tool_use/tool_result exchange"
                            .into(),
                    });
                }
            }
        }
    }

    if !pending_calls.is_empty() {
        let missing: Vec<&str> = pending_calls.iter().map(|(id, _)| id.as_str()).collect();
        return Err(L0Error::UnpairedToolCalls {
            turn_index: group.turn_index,
            detail: format!("unreturned tool_use call_id(s): {}", missing.join(", ")),
        });
    }

    Ok(())
}

/// Compares two strings by UTF-16 code unit sequence per RFC 8785 Section 3.2.3.
fn cmp_utf16_code_units(a: &str, b: &str) -> std::cmp::Ordering {
    a.encode_utf16().cmp(b.encode_utf16())
}

/// Formats a finite IEEE 754 `f64` according to ECMAScript `Number::toString()` / RFC 8785 §3.2.2.3.
fn format_es_number(f: f64) -> Result<String, L0Error> {
    if !f.is_finite() {
        return Err(L0Error::NonFiniteFloat);
    }
    if f == 0.0 {
        return Ok("0".to_string());
    }

    let raw = serde_json::to_string(&f).map_err(|e| L0Error::SerializationFailed(e.to_string()))?;
    let (negative, rest) = match raw.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, raw.as_str()),
    };

    let (mantissa_str, explicit_exp) = match rest.split_once(['e', 'E']) {
        Some((m, e)) => {
            let parsed_exp: i32 = e
                .parse()
                .map_err(|err| L0Error::SerializationFailed(format!("exponent parse: {err}")))?;
            (m, parsed_exp)
        }
        None => (rest, 0),
    };

    let (int_part, frac_part) = match mantissa_str.split_once('.') {
        Some((i, fr)) => (i, fr),
        None => (mantissa_str, ""),
    };

    let mut combined = String::with_capacity(int_part.len() + frac_part.len());
    combined.push_str(int_part);
    combined.push_str(frac_part);

    let first_nonzero = combined
        .bytes()
        .enumerate()
        .find(|&(_, b)| b != b'0')
        .map_or(0, |(idx, _)| idx);
    let trimmed = combined[first_nonzero..].trim_end_matches('0');
    let k = trimmed.len() as i32;
    let trailing_removed = (combined.len() - first_nonzero - trimmed.len()) as i32;
    let power_of_10 = explicit_exp - (frac_part.len() as i32) + trailing_removed;
    let n = k + power_of_10;

    let mut out = String::new();
    if negative {
        out.push('-');
    }

    if k <= n && n <= 21 {
        out.push_str(trimmed);
        for _ in 0..(n - k) {
            out.push('0');
        }
    } else if 0 < n && n < k {
        let split = n as usize;
        out.push_str(&trimmed[..split]);
        out.push('.');
        out.push_str(&trimmed[split..]);
    } else if -6 < n && n <= 0 {
        out.push_str("0.");
        for _ in 0..(-n) {
            out.push('0');
        }
        out.push_str(trimmed);
    } else if k == 1 {
        out.push_str(trimmed);
        out.push('e');
        if n > 0 {
            out.push('+');
        }
        out.push_str(&(n - 1).to_string());
    } else {
        out.push_str(&trimmed[..1]);
        out.push('.');
        out.push_str(&trimmed[1..]);
        out.push('e');
        if n > 0 {
            out.push('+');
        }
        out.push_str(&(n - 1).to_string());
    }

    Ok(out)
}

fn write_canonical_json_value(value: &serde_json::Value, out: &mut String) -> Result<(), L0Error> {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(f) = n.as_f64() {
                out.push_str(&format_es_number(f)?);
            } else {
                return Err(L0Error::NonFiniteFloat);
            }
        }
        serde_json::Value::String(s) => {
            let encoded = serde_json::to_string(s)
                .map_err(|e| L0Error::SerializationFailed(e.to_string()))?;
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

/// Serializes any `serde_json::Value` to strict RFC 8785 JCS canonical UTF-8 JSON.
///
/// # Examples
///
/// ```rust
/// use ctx_ir::l0::canonicalize_json_value;
///
/// let a = serde_json::json!({"b": -0.0, "a": 1.0});
/// let b = serde_json::json!({"a": 1, "b": 0});
/// assert_eq!(canonicalize_json_value(&a)?, canonicalize_json_value(&b)?);
/// assert_eq!(canonicalize_json_value(&a)?, r#"{"a":1,"b":0}"#);
/// # Ok::<(), ctx_ir::l0::L0Error>(())
/// ```
pub fn canonicalize_json_value(value: &serde_json::Value) -> Result<String, L0Error> {
    let mut out = String::new();
    write_canonical_json_value(value, &mut out)?;
    Ok(out)
}

/// Produces a normalized L0 clone with sorted key IDs and caveats for deterministic replay.
fn normalize_l0_for_digest(input: &L0ContextInput) -> L0ContextInput {
    let mut normalized = input.clone();
    normalized.policy.disclosure_caveats.sort();
    normalized.policy.disclosure_caveats.dedup();
    for unit in &mut normalized.units {
        unit.label = unit.label.normalized();
    }
    for group in &mut normalized.history {
        group.aggregated_label = group.aggregated_label.normalized();
        for part in &mut group.parts {
            part.label = part.label.normalized();
        }
    }
    normalized
}

/// Produces deterministic RFC 8785 JCS canonical JSON for an `L0ContextInput`.
pub fn canonical_json_l0(input: &L0ContextInput) -> Result<String, L0Error> {
    let normalized = normalize_l0_for_digest(input);
    let value = serde_json::to_value(&normalized)
        .map_err(|e| L0Error::SerializationFailed(e.to_string()))?;
    canonicalize_json_value(&value)
}

/// SHA-256 over the canonical JSON of an `AttemptPolicy`, with caveats sorted and
/// deduplicated so equivalent policies digest the same.
pub fn policy_digest(policy: &AttemptPolicy) -> Result<String, L0Error> {
    let mut normalized = policy.clone();
    normalized.disclosure_caveats.sort();
    normalized.disclosure_caveats.dedup();
    let value = serde_json::to_value(&normalized)
        .map_err(|e| L0Error::SerializationFailed(e.to_string()))?;
    Ok(sha256_hex(canonicalize_json_value(&value)?.as_bytes()))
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
    fn rfc8785_float_and_negative_zero_formatting() {
        let v = serde_json::json!({
            "neg_zero": -0.0_f64,
            "int_float": 1.0_f64,
            "small": 0.000001_f64,
            "tiny": 1e-7_f64,
            "large_int": 1e20_f64,
            "exp_large": 1e21_f64,
            "pi_ish": 3.5_f64,
        });
        assert_eq!(
            canonicalize_json_value(&v).unwrap(),
            r#"{"exp_large":1e+21,"int_float":1,"large_int":100000000000000000000,"neg_zero":0,"pi_ish":3.5,"small":0.000001,"tiny":1e-7}"#
        );
    }

    #[test]
    fn security_label_and_encryption_scope_join_preserves_execution_and_subjects() {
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

        let joined = l1.join(&l3);
        assert_eq!(
            joined.encryption_scope,
            EncryptionScope::ExecutionAndSubjects(["alice".into()].into())
        );
    }

    #[test]
    fn turn_group_rejects_duplicate_call_ids_and_interleaved_text() {
        let bad_interleave = TurnGroup {
            turn_index: 0,
            parts: vec![
                TurnPartNode {
                    id: "p0".into(),
                    role: TurnPartRole::AssistantToolUse {
                        call_id: "c1".into(),
                        tool_name: "fetch".into(),
                        arguments: serde_json::json!({}),
                    },
                    label: SecurityLabel::bottom(),
                    atom: ContentAtom::Text("call".into()),
                },
                TurnPartNode {
                    id: "p1".into(),
                    role: TurnPartRole::UserText,
                    label: SecurityLabel::bottom(),
                    atom: ContentAtom::Text("interrupt".into()),
                },
                TurnPartNode {
                    id: "p2".into(),
                    role: TurnPartRole::ToolResult {
                        call_id: "c1".into(),
                        tool_name: "fetch".into(),
                        is_error: false,
                    },
                    label: SecurityLabel::bottom(),
                    atom: ContentAtom::Text("res".into()),
                },
            ],
            aggregated_label: SecurityLabel::bottom(),
        };
        assert!(matches!(
            validate_turn_group(&bad_interleave),
            Err(L0Error::UnpairedToolCalls { .. })
        ));

        let dup_calls = TurnGroup {
            turn_index: 1,
            parts: vec![
                TurnPartNode {
                    id: "a".into(),
                    role: TurnPartRole::AssistantToolUse {
                        call_id: "dup".into(),
                        tool_name: "t".into(),
                        arguments: serde_json::json!({}),
                    },
                    label: SecurityLabel::bottom(),
                    atom: ContentAtom::Text("a".into()),
                },
                TurnPartNode {
                    id: "b".into(),
                    role: TurnPartRole::ToolResult {
                        call_id: "dup".into(),
                        tool_name: "t".into(),
                        is_error: false,
                    },
                    label: SecurityLabel::bottom(),
                    atom: ContentAtom::Text("b".into()),
                },
                TurnPartNode {
                    id: "c".into(),
                    role: TurnPartRole::AssistantToolUse {
                        call_id: "dup".into(),
                        tool_name: "t".into(),
                        arguments: serde_json::json!({}),
                    },
                    label: SecurityLabel::bottom(),
                    atom: ContentAtom::Text("c".into()),
                },
            ],
            aggregated_label: SecurityLabel::bottom(),
        };
        assert!(matches!(
            validate_turn_group(&dup_calls),
            Err(L0Error::DuplicateCallId { .. })
        ));
    }
}
