//! Per-tool action permissions: which tools may act on which content.
//!
//! [`AttemptPolicy::irreversible_actions`] is one switch for a whole request.
//! [`ToolPermissions`] sets a limit per tool instead: the most tainted provenance the
//! model may have read when it calls that tool.
//!
//! # Where the boundary is
//!
//! One model reads the whole request, so web text placed there for a safe tool can also
//! steer a call to a risky one. Nothing written in a prompt prevents that. When safe and
//! risky tools share a request, one of two things has to give, and [`MixedToolRule`]
//! picks which:
//!
//! - [`MixedToolRule::RedactContent`] (the default): content above the strictest tool's
//!   provenance limit is redacted, as under `irreversible_actions`, and content above the
//!   strictest tool's [`max_disclosure`](ToolPermissions::max_disclosure) limit is excluded
//!   (omitted when optional, refused when required) because redaction does not remove
//!   disclosure sensitivity. The compiler enforces this alone.
//! - [`MixedToolRule::RefuseCalls`]: the content stays readable, safe tools may use it, and
//!   [`L2Layout::authorize_tool_call`] refuses the risky tools (for both provenance and
//!   `max_disclosure` limits). ctx-ir does not run tools, so **this holds only if the
//!   application asks before running every call**.
//!
//! To act with a risky tool after reading the web under `RefuseCalls`, compile a new
//! request in which that content is absent or redacted, or get a person's approval.
//!
//! # What this does not protect against
//!
//! - An application that does not call [`L2Layout::authorize_tool_call`], or asks a layout
//!   other than the one that produced the response. A later, cleaner layout says nothing
//!   about a call the model made after reading web text.
//! - Wrong labels. Model output must be labelled as [`L2Layout::visible_label`] describes,
//!   and a tool result with the tool's own label joined with that. Otherwise a summary of a web
//!   page counts as clean in the next compile.
//! - A tool marked safe that is not. Limits cover what may *influence* a call, not what the
//!   call sends out: a "safe" fetch can still leak private data in its URL.
//! - Tools the provider runs itself, such as those enabled through `extra` request
//!   fields. They run before the application sees a response.
//! - The answer text. Web content may still mislead a person who reads it.
//! - What a redacted stub keeps: digests, sizes, field counts and the names of listed
//!   tools.

use crate::ifc::{evaluate_ifc, is_redacted_atom, is_redacted_json, AtomClass, IfcDecision};
use crate::ifc::{RedactionReason, RetentionClass};
use crate::l0::{
    AttemptPolicy, AuthorityTier, ContentAtom, DisclosureScope, EncryptionScope, ProvenanceOrigin,
    SecurityLabel, TurnPartRole,
};
use crate::l1::CompileError;
use crate::l2::{L2Layout, TailEntry};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// What happens when a request holds content that some of its tools may not act on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum MixedToolRule {
    /// Redact the content, so every tool stays callable. Enforced by the compiler.
    #[default]
    RedactContent,
    /// Keep the content and refuse the calls. Enforced only where the application asks
    /// [`L2Layout::authorize_tool_call`] before it runs a tool.
    RefuseCalls,
}

/// Per-tool limits for one attempt (see the [module docs](self)).
///
/// Every tool the request offers must be listed; an unlisted one fails validation with
/// [`crate::l0::L0Error::ToolWithoutPermission`]. List only tools the request offers:
/// under [`MixedToolRule::RedactContent`] every listed tool counts towards the limit.
///
/// ```rust
/// use ctx_ir::permissions::{MixedToolRule, ToolPermissions};
///
/// let permissions = ToolPermissions::new()
///     .safe("search_docs")
///     .risky("send_email")
///     .when_mixed(MixedToolRule::RefuseCalls);
/// assert_eq!(permissions.max_provenance.len(), 2);
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ToolPermissions {
    /// Tool name to the most tainted provenance the model may have read when calling it.
    pub max_provenance: BTreeMap<String, ProvenanceOrigin>,
    /// Tool name to the highest disclosure tier that may be visible when calling it.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub max_disclosure: BTreeMap<String, DisclosureScope>,
    #[serde(default)]
    pub when_mixed: MixedToolRule,
}

impl ToolPermissions {
    /// No tools listed, [`MixedToolRule::RedactContent`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Lists `tool` with a limit. Listing a tool twice keeps the stricter limit.
    ///
    /// A limit below `SenderSupplied` under [`MixedToolRule::RedactContent`] redacts what
    /// the user typed too.
    pub fn limit(mut self, tool: impl Into<String>, max: ProvenanceOrigin) -> Self {
        self.max_provenance
            .entry(tool.into())
            .and_modify(|cur| *cur = (*cur).min(max))
            .or_insert(max);
        self
    }

    /// A tool that may act on anything, web content included.
    pub fn safe(self, tool: impl Into<String>) -> Self {
        self.limit(tool, ProvenanceOrigin::ExternalWeb)
    }

    /// A tool that may not act on outside content (`OutsideSupplied` or `ExternalWeb`).
    pub fn risky(self, tool: impl Into<String>) -> Self {
        self.limit(tool, ProvenanceOrigin::ToolSupplied)
    }

    /// Sets the rule for requests that mix content and tools that may not act on it.
    pub fn when_mixed(mut self, rule: MixedToolRule) -> Self {
        self.when_mixed = rule;
        self
    }

    /// Limits the highest [`DisclosureScope`] visible to the model when calling `tool`.
    /// Listing a tool twice keeps the stricter (lower) limit.
    ///
    /// Under [`MixedToolRule::RedactContent`] content above the strictest listed limit is
    /// excluded fail-closed (omitted when optional, refused when required); under
    /// [`MixedToolRule::RefuseCalls`] the content stays readable and
    /// [`L2Layout::authorize_tool_call`] refuses the call.
    pub fn max_disclosure(mut self, tool: impl Into<String>, scope: DisclosureScope) -> Self {
        self.max_disclosure
            .entry(tool.into())
            .and_modify(|cur| *cur = (*cur).min(scope))
            .or_insert(scope);
        self
    }
}

/// Why [`L2Layout::authorize_tool_call`] refused a call.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolCallRefusal {
    /// The request did not offer this tool.
    #[non_exhaustive]
    NotOffered { tool: String },
    /// The model had read content more tainted than the tool may act on.
    #[non_exhaustive]
    ContentAboveLimit {
        tool: String,
        max: ProvenanceOrigin,
        visible: ProvenanceOrigin,
    },
    /// The model had read content at a higher disclosure tier than the tool may send.
    #[non_exhaustive]
    DisclosureAboveLimit {
        tool: String,
        max: DisclosureScope,
        visible: DisclosureScope,
    },
    /// The layout failed [`L2Layout::verify`], so nothing can be concluded from it.
    InvalidLayout(CompileError),
}

impl fmt::Display for ToolCallRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotOffered { tool } => write!(f, "tool '{tool}' was not offered"),
            Self::ContentAboveLimit { tool, max, visible } => write!(
                f,
                "tool '{tool}' may act on content up to {max:?}, but the model read {visible:?} content"
            ),
            Self::DisclosureAboveLimit { tool, max, visible } => write!(
                f,
                "tool '{tool}' may handle disclosure up to {max:?}, but the model read {visible:?} content"
            ),
            Self::InvalidLayout(e) => write!(f, "cannot authorize from this layout: {e}"),
        }
    }
}

impl std::error::Error for ToolCallRefusal {}

impl AttemptPolicy {
    /// Strictest per-tool disclosure ceiling when [`MixedToolRule::RedactContent`] is active.
    pub(crate) fn effective_max_disclosure_for_redact(&self) -> Option<DisclosureScope> {
        let tp = self.tool_permissions.as_ref()?;
        if tp.when_mixed != MixedToolRule::RedactContent || tp.max_disclosure.is_empty() {
            return None;
        }
        tp.max_disclosure.values().copied().min()
    }

    /// Why content of this provenance must be redacted, or `None` when it may be shown.
    pub(crate) fn redaction_for(&self, provenance: ProvenanceOrigin) -> Option<RedactionReason> {
        if self.irreversible_actions && provenance == ProvenanceOrigin::ExternalWeb {
            return Some(RedactionReason::IrreversibleWebTaint);
        }
        let permissions = self.tool_permissions.as_ref()?;
        if permissions.when_mixed != MixedToolRule::RedactContent {
            return None;
        }
        let strictest = permissions.max_provenance.values().min()?;
        (provenance > *strictest).then_some(RedactionReason::ToolPermission)
    }

    /// The most tainted provenance `tool` may act under, or `None` when it is not listed.
    pub(crate) fn tool_limit(&self, tool: &str) -> Option<ProvenanceOrigin> {
        let listed = match &self.tool_permissions {
            Some(p) => *p.max_provenance.get(tool)?,
            None => ProvenanceOrigin::ExternalWeb,
        };
        Some(if self.irreversible_actions {
            listed.min(ProvenanceOrigin::OutsideSupplied)
        } else {
            listed
        })
    }

    /// The first of `tools` that has no permission entry, when permissions are set.
    pub(crate) fn unlisted_tool<'a>(
        &self,
        mut tools: impl Iterator<Item = &'a str>,
    ) -> Option<&'a str> {
        let permissions = self.tool_permissions.as_ref()?;
        tools.find(|t| !permissions.max_provenance.contains_key(*t))
    }
}

impl L2Layout {
    /// The join of the labels of everything the model can read in this request.
    ///
    /// Label the model's reply with [`output_label`](crate::response::output_label), which
    /// adds an untrusted floor: a request holding only trusted content has a trusted label,
    /// but model output is never trusted. The response parser does this, and joins the
    /// reply's label into each tool result. Unlike [`L2Layout::attempt_taint`], redacted
    /// content does not count towards the provenance, because the model sees only a stub
    /// the compiler wrote. Its disclosure tier and key IDs still count.
    pub fn visible_label(&self) -> SecurityLabel {
        let label_of = |label: &SecurityLabel, class: AtomClass, stored_redacted: bool| {
            // Both must hold: untrusted JSON can imitate a stub.
            let hidden = stored_redacted
                && matches!(
                    evaluate_ifc(&self.policy, label, class, RetentionClass::Optional),
                    IfcDecision::AdmitRedactedProjection { .. }
                );
            let mut label = label.clone();
            if hidden {
                label.provenance = ProvenanceOrigin::TrustedDeterministic;
            }
            label
        };
        let atom_label = |label: &SecurityLabel, atom: &ContentAtom| {
            label_of(
                label,
                AtomClass::from_atom(atom, false),
                is_redacted_atom(atom),
            )
        };

        let mut seen = SecurityLabel::bottom();
        for label in self
            .zone0_tool_catalog
            .iter()
            .map(|s| &s.label)
            .chain(self.zone1_tenant_policy.iter().map(|s| &s.label))
            .chain(self.zone2_role_playbook.iter().map(|s| &s.label))
            .chain(self.zone3_frozen_facts.iter().map(|s| &s.label))
        {
            seen = seen.join(label);
        }
        for d in &self.zone4_mission_memory {
            seen = seen.join(&atom_label(&d.label, &d.atom));
        }
        for entry in &self.zone5_history_and_deltas.entries {
            match entry {
                TailEntry::Delta(d) => seen = seen.join(&atom_label(&d.label, &d.atom)),
                TailEntry::Turn(turn) => {
                    for part in &turn.parts {
                        let label = match &part.role {
                            // A call's content is its arguments; its atom is empty text.
                            TurnPartRole::AssistantToolUse { arguments, .. } => {
                                let empty =
                                    matches!(&part.atom, ContentAtom::Text(t) if t.is_empty());
                                label_of(
                                    &part.label,
                                    AtomClass::TypedJson,
                                    is_redacted_json(arguments)
                                        && (empty || is_redacted_atom(&part.atom)),
                                )
                            }
                            _ => atom_label(&part.label, &part.atom),
                        };
                        seen = seen.join(&label);
                    }
                }
            }
        }
        if self
            .server_tools
            .iter()
            .any(crate::l0::ServerTool::touches_external_web)
        {
            seen = seen.join(&SecurityLabel {
                authority: AuthorityTier::ExternalObservation,
                disclosure: DisclosureScope::Public,
                provenance: ProvenanceOrigin::ExternalWeb,
                content_key_ids: Vec::new(),
                encryption_scope: EncryptionScope::Tenant,
            });
        }
        seen
    }

    /// Whether a call to `tool` may run, when the model made it in response to the request
    /// lowered from this layout.
    ///
    /// Ask before running every tool call, on the layout that produced the response (a
    /// layout extended from it with `l2::append_delta` is never more permissive).
    /// It refuses a tool the request did not offer, and a tool whose limit is below the
    /// provenance in [`L2Layout::visible_label`]. See the [module docs](crate::permissions)
    /// for what this does not cover.
    pub fn authorize_tool_call(&self, tool: &str) -> Result<(), ToolCallRefusal> {
        self.verify().map_err(ToolCallRefusal::InvalidLayout)?;
        let offered = self.zone0_tool_catalog.iter().any(|t| t.tool.name == tool);
        let max = match self.policy.tool_limit(tool) {
            Some(max) if offered => max,
            _ => return Err(ToolCallRefusal::NotOffered { tool: tool.into() }),
        };
        let visible_label = self.visible_label();
        let visible = visible_label.provenance;
        if visible > max {
            return Err(ToolCallRefusal::ContentAboveLimit {
                tool: tool.into(),
                max,
                visible,
            });
        }
        if let Some(max_disc) = self
            .policy
            .tool_permissions
            .as_ref()
            .and_then(|p| p.max_disclosure.get(tool))
            .copied()
        {
            let visible_disc = visible_label.disclosure;
            if visible_disc > max_disc {
                return Err(ToolCallRefusal::DisclosureAboveLimit {
                    tool: tool.into(),
                    max: max_disc,
                    visible: visible_disc,
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l0::AuthorityTier;

    /// Every pair of limits, rule, `irreversible_actions` and content provenance, against
    /// an independent statement of the redaction rule. Adding permissions never shows
    /// content the policy would otherwise redact.
    #[test]
    fn redaction_matches_the_strictest_listed_tool() {
        for &a in ProvenanceOrigin::ALL {
            for &b in ProvenanceOrigin::ALL {
                for rule in [MixedToolRule::RedactContent, MixedToolRule::RefuseCalls] {
                    for irreversible_actions in [false, true] {
                        for &provenance in ProvenanceOrigin::ALL {
                            let policy = AttemptPolicy {
                                irreversible_actions,
                                tool_permissions: Some(
                                    ToolPermissions::new()
                                        .limit("a", a)
                                        .limit("b", b)
                                        .when_mixed(rule),
                                ),
                                ..AttemptPolicy::default()
                            };
                            let web =
                                irreversible_actions && provenance == ProvenanceOrigin::ExternalWeb;
                            let above = rule == MixedToolRule::RedactContent
                                && (provenance > a || provenance > b);
                            let redacted = matches!(
                                evaluate_ifc(
                                    &policy,
                                    &SecurityLabel::with(AuthorityTier::ToolOutput, provenance),
                                    AtomClass::FreeText,
                                    RetentionClass::Required,
                                ),
                                IfcDecision::AdmitRedactedProjection { .. }
                            );
                            assert_eq!(redacted, web || above, "{policy:?} {provenance:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn listing_a_tool_twice_keeps_the_stricter_limit() {
        let p = ToolPermissions::new().risky("t").safe("t");
        assert_eq!(p.max_provenance["t"], ProvenanceOrigin::ToolSupplied);
    }

    #[test]
    fn absent_permissions_leave_the_serialized_policy_unchanged() {
        let json = serde_json::to_string(&AttemptPolicy::default()).unwrap();
        assert!(!json.contains("tool_permissions"));
    }
}
