//! Compile receipts and prompt-cache diagnostics.
//!
//! [`crate::compile`] returns a [`CompilationResult`]: the request to send, the layout to
//! keep for the next turn, and a [`CompilationReceipt`] that records what went in, what was
//! left out and why, how the budget was spent, and a [`CacheFingerprint`] of the layout.
//!
//! A receipt is serializable, so it can be logged or stored next to the provider's
//! response. Comparing two fingerprints with [`explain_cache`] tells you which part of the
//! layout changed between two requests, which is the usual reason a provider prompt cache
//! stops hitting.

use crate::l0::{
    canonicalize_json_value, sha256_hex, ProviderTarget, RepresentationForm, SecurityLabel,
};
pub use crate::l1::{BudgetAllocation, OmissionRecord};
use crate::l1::{CompileError, L1Plan};
use crate::l2::{L2Layout, TailEntry};
use crate::l3::L3WireArtifact;
use crate::reasoning::Reasoning;
use serde::{Deserialize, Serialize};

/// Everything [`crate::compile`] produces for one request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CompilationResult {
    /// The validated provider request. Send `artifact.wire_body`.
    pub artifact: L3WireArtifact,
    /// The layout the request was lowered from. Keep it to add the next turn with
    /// `l2::append_delta` / `Session::append` without disturbing the cached prefix.
    pub layout: L2Layout,
    /// What was compiled and why.
    pub receipt: CompilationReceipt,
}

/// The layout zone a kept unit was placed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum LayoutZone {
    /// Zone 0: tool definitions.
    Tools,
    /// Zone 1: tenant or organization policy.
    TenantPolicy,
    /// Zone 2: role and playbook instructions.
    RolePlaybook,
    /// Zone 3: verified facts.
    Facts,
    /// Zone 4: memory and retrieved or untrusted data.
    MissionData,
    /// Zone 5: history and tail deltas.
    History,
}

impl LayoutZone {
    /// The zone's index in the six-zone layout (0-5).
    pub fn index(self) -> u8 {
        match self {
            Self::Tools => 0,
            Self::TenantPolicy => 1,
            Self::RolePlaybook => 2,
            Self::Facts => 3,
            Self::MissionData => 4,
            Self::History => 5,
        }
    }

    const PREFIX: [LayoutZone; 5] = [
        Self::Tools,
        Self::TenantPolicy,
        Self::RolePlaybook,
        Self::Facts,
        Self::MissionData,
    ];
}

/// One source unit that made it into the request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct KeptUnit {
    pub unit_id: String,
    pub zone: LayoutZone,
    /// Estimated tokens, from the oracle used to compile.
    pub token_cost: u32,
    /// True when IFC replaced the content with a redacted stub.
    pub redacted: bool,
    pub form: RepresentationForm,
}

/// A record of one compilation: inputs, decisions and the resulting request.
///
/// Everything here is derived from the compiler's own output. It is a record, not an
/// attestation: it is not signed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CompilationReceipt {
    pub provider: ProviderTarget,
    pub model_id: String,
    pub tenant_id: String,
    pub execution_id: String,
    pub state_revision: u64,
    /// Digest of the attempt policy the request was compiled under.
    pub policy_digest: String,
    /// Digest of Zones 0-4 (see [`L2Layout::frozen_prefix_digest`]).
    pub frozen_prefix_digest: String,
    /// Digest of the exact request body.
    pub whole_request_digest: String,
    /// Join of every label in the request.
    pub attempt_taint: SecurityLabel,
    /// Units placed in Zones 0-4, in layout order.
    pub kept_units: Vec<KeptUnit>,
    /// History turn groups kept.
    pub kept_turns: usize,
    /// History parts IFC replaced with redacted stubs.
    pub redacted_turn_parts: usize,
    /// Every optional unit or turn left out, with its reason.
    pub omissions: Vec<OmissionRecord>,
    /// Items that were out of date: dropped (units also appear in `omissions`) or flagged
    /// to the model, with the reasons.
    #[serde(default, skip_serializing_if = "crate::lineage::StaleReport::is_empty")]
    pub stale: crate::lineage::StaleReport,
    /// The L1 budget split, from the final (successful) compile.
    pub budget: BudgetAllocation,
    /// The final request body measured with the oracle's `measure_wire`.
    pub measured_wire_tokens: u32,
    /// Recompiles needed because the final request measured over budget.
    pub budget_retries: u32,
    /// Tokens held back from the budget on the final compile (0 without a retry).
    pub reserved_tokens: u32,
    pub cache_breakpoints_used: usize,
    pub cache: CacheFingerprint,
    /// Where the cache breakpoints went, the reuse key, and whether the prefix is long
    /// enough for the provider to cache.
    pub cache_plan: crate::cache::CachePlan,
    /// SHA-256 digest of the L0 input that produced this compilation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l0_digest: Option<String>,
    /// Join of labels of content the model can actually read in this request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visible_label: Option<SecurityLabel>,
}

impl CompilationReceipt {
    pub(crate) fn build(
        plan: &L1Plan,
        layout: &L2Layout,
        artifact: &L3WireArtifact,
        measured_wire_tokens: u32,
        budget_retries: u32,
        reserved_tokens: u32,
    ) -> Result<Self, CompileError> {
        let zone_of = |unit_id: &str| -> LayoutZone {
            if layout
                .zone0_tool_catalog()
                .iter()
                .any(|s| s.unit_id == unit_id)
            {
                LayoutZone::Tools
            } else if layout
                .zone1_tenant_policy()
                .iter()
                .any(|s| s.unit_id == unit_id)
            {
                LayoutZone::TenantPolicy
            } else if layout
                .zone2_role_playbook()
                .iter()
                .any(|s| s.unit_id == unit_id)
            {
                LayoutZone::RolePlaybook
            } else if layout
                .zone3_frozen_facts()
                .iter()
                .any(|s| s.unit_id == unit_id)
            {
                LayoutZone::Facts
            } else if layout
                .zone4_mission_memory()
                .iter()
                .any(|s| s.unit_id == unit_id)
            {
                LayoutZone::MissionData
            } else {
                LayoutZone::History
            }
        };
        let mut kept_units: Vec<KeptUnit> = plan
            .admitted_units()
            .iter()
            .map(|u| KeptUnit {
                unit_id: u.unit_id.clone(),
                zone: zone_of(&u.unit_id),
                token_cost: u.token_cost,
                redacted: u.redacted,
                form: u.selected_form,
            })
            .collect();
        // Stable sort keeps the plan's order within a zone.
        kept_units.sort_by_key(|u| u.zone);
        Ok(Self {
            provider: artifact.provider,
            model_id: layout.target_model().model_id.clone(),
            tenant_id: layout.tenant_id().to_owned(),
            execution_id: layout.execution_id().to_owned(),
            state_revision: plan.state_revision(),
            policy_digest: layout.policy_digest().to_owned(),
            frozen_prefix_digest: layout.frozen_prefix_digest().to_owned(),
            whole_request_digest: artifact.whole_request_digest.clone(),
            attempt_taint: artifact.attempt_taint.clone(),
            kept_units,
            kept_turns: layout.zone5_history_and_deltas().turn_count(),
            redacted_turn_parts: plan.admitted_turns().iter().map(|t| t.redacted_parts).sum(),
            omissions: plan.omissions().to_vec(),
            stale: layout.stale_report(),
            budget: plan.budget().clone(),
            measured_wire_tokens,
            budget_retries,
            reserved_tokens,
            cache_breakpoints_used: artifact.cache_breakpoints_used,
            cache: CacheFingerprint::of(layout)?,
            cache_plan: crate::cache::plan_cache(
                layout,
                &layout.target_model().effective_capabilities(),
            )?,
            l0_digest: None,
            visible_label: Some(layout.visible_label()),
        })
    }
}

/// Digests of each part of a layout that a provider prompt cache depends on, in the order
/// they appear in the request.
///
/// Provider caches match on an exact byte prefix, so the first part that differs between
/// two requests is where reuse ends. Compare two fingerprints with [`explain_cache`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CacheFingerprint {
    pub provider: ProviderTarget,
    pub model_id: String,
    /// Request settings that change the request ahead of the cached content: thinking and
    /// output budgets and the mapped request parameters.
    pub settings_digest: String,
    /// One digest per prefix zone, Zones 0-4.
    pub zone_digests: [String; 5],
    /// One digest per history entry (turn group or tail delta), oldest first.
    pub history_digests: Vec<String>,
}

impl CacheFingerprint {
    /// Fingerprints a layout.
    pub fn of(layout: &L2Layout) -> Result<Self, CompileError> {
        let spec = layout.target_model();
        let mut settings = serde_json::json!({
            "output_headroom": spec.output_headroom,
            "thinking_budget": match spec.reasoning {
                Reasoning::Budget(tokens) => tokens,
                _ => 0,
            },
            "request_params": layout.request_params(),
        });
        // Added only when set, so fingerprints of requests that use neither keep their
        // earlier value.
        if matches!(spec.reasoning, Reasoning::Off | Reasoning::Effort(_)) {
            settings["reasoning"] = serde_json::json!(spec.reasoning);
        }
        if !spec.instruction_role.is_default() {
            settings["instruction_role"] = serde_json::json!(spec.instruction_role);
        }
        if let Some(opening) = crate::providers::wire::opening_turn_to_send(layout) {
            settings["opening_turn"] = serde_json::json!(opening);
        }
        if !layout.context_profile().is_standard() {
            settings["context_profile"] = serde_json::json!(layout.context_profile());
        }
        if spec.capabilities.is_some() {
            settings["capabilities"] = serde_json::json!(spec.capabilities);
        }
        if !layout.server_tools().is_empty() {
            settings["server_tools"] = serde_json::json!(layout.server_tools());
        }
        let zones = [
            serde_json::json!(layout.zone0_tool_catalog()),
            serde_json::json!({
                "header": layout.zone1_tenant_header(),
                "policy": layout.zone1_tenant_policy(),
            }),
            serde_json::json!(layout.zone2_role_playbook()),
            serde_json::json!(layout.zone3_frozen_facts()),
            serde_json::json!(layout.zone4_mission_memory()),
        ];
        let mut zone_digests: [String; 5] = Default::default();
        for (slot, value) in zone_digests.iter_mut().zip(zones.iter()) {
            *slot = digest_value(value)?;
        }
        let history_digests = layout
            .zone5_history_and_deltas()
            .entries
            .iter()
            .map(|entry| match entry {
                TailEntry::Turn(t) => digest_value(&serde_json::json!({ "turn": t.parts })),
                TailEntry::Delta(d) => digest_value(&serde_json::json!({ "delta": d })),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            provider: spec.provider,
            model_id: spec.model_id.clone(),
            settings_digest: digest_value(&settings)?,
            zone_digests,
            history_digests,
        })
    }
}

fn digest_value(value: &serde_json::Value) -> Result<String, CompileError> {
    Ok(sha256_hex(canonicalize_json_value(value)?.as_bytes()))
}

/// Where two requests first differ, in request order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum CacheBreak {
    /// A different provider or model: nothing is shared.
    Target,
    /// Output or thinking budget, or a mapped request parameter, changed.
    Settings,
    /// A prefix zone's content changed.
    Zone(LayoutZone),
    /// History entry `index` (0-based, turns and deltas together) differs or was removed.
    #[non_exhaustive]
    History { index: usize },
}

/// The result of comparing the cache fingerprints of two requests.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CacheExplanation {
    /// Prefix zones (0-6) identical in both, counted from Zone 0 up to the first change
    /// (6 when all zones including history match the previous prefix).
    pub unchanged_prefix_zones: u8,
    /// History entries identical in both, counted from the oldest.
    pub unchanged_history_entries: usize,
    /// History entries the new request adds after the shared ones.
    pub appended_history_entries: usize,
    /// The first difference, or `None` when the new request only appends history.
    pub first_break: Option<CacheBreak>,
}

impl CacheExplanation {
    /// True when the new request extends the old one, so everything the old request
    /// could have cached is still a prefix of the new one.
    pub fn prefix_preserved(&self) -> bool {
        self.first_break.is_none()
    }

    /// A one-line explanation for logs.
    pub fn summary(&self) -> String {
        match &self.first_break {
            None => format!(
                "prefix preserved: {} history entries reused, {} appended",
                self.unchanged_history_entries, self.appended_history_entries
            ),
            Some(CacheBreak::Target) => "provider or model changed; nothing reusable".into(),
            Some(CacheBreak::Settings) => {
                "request settings changed (budgets or parameters); cache likely lost".into()
            }
            Some(CacheBreak::Zone(zone)) => format!(
                "zone {} ({zone:?}) changed; zones before it are reusable",
                zone.index()
            ),
            Some(CacheBreak::History { index }) => format!(
                "history entry {index} changed or was removed; the prefix and {index} earlier entries are reusable"
            ),
        }
    }
}

/// Explains which part of `previous` is still a prefix of `next`.
///
/// This works on ctx-ir's layout, which fixes the order of everything ahead of history, so
/// the first changed part bounds what a provider cache can reuse. Providers also apply
/// their own rules (minimum cacheable length, breakpoint placement, expiry), so a preserved
/// prefix is necessary for a hit, not a guarantee of one.
pub fn explain_cache(previous: &CacheFingerprint, next: &CacheFingerprint) -> CacheExplanation {
    let mut out = CacheExplanation {
        unchanged_prefix_zones: 0,
        unchanged_history_entries: 0,
        appended_history_entries: 0,
        first_break: None,
    };
    if previous.provider != next.provider || previous.model_id != next.model_id {
        out.first_break = Some(CacheBreak::Target);
        return out;
    }
    if previous.settings_digest != next.settings_digest {
        out.first_break = Some(CacheBreak::Settings);
        return out;
    }
    for (zone, (a, b)) in LayoutZone::PREFIX
        .iter()
        .zip(previous.zone_digests.iter().zip(next.zone_digests.iter()))
    {
        if a != b {
            out.first_break = Some(CacheBreak::Zone(*zone));
            return out;
        }
        out.unchanged_prefix_zones += 1;
    }
    let shared = previous
        .history_digests
        .iter()
        .zip(next.history_digests.iter())
        .take_while(|(a, b)| a == b)
        .count();
    out.unchanged_history_entries = shared;
    if shared < previous.history_digests.len() {
        out.first_break = Some(CacheBreak::History { index: shared });
    } else {
        out.unchanged_prefix_zones = 6;
        out.appended_history_entries = next.history_digests.len() - shared;
    }
    out
}
