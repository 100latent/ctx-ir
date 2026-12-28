//! Source versions and dependencies: which version of which source each item was read
//! from, and which items were derived from which others.
//!
//! A [`Lineage`] is keyed by item ID: a [`crate::l0::SourceUnit`] ID, a history part ID or
//! a tail delta ID. An item is *stale* when
//!
//! - it was read from a source version that is no longer current, or the source is gone,
//! - it was invalidated by hand, or
//! - it was derived, directly or through other items, from an item that is stale.
//!
//! What happens to stale items is [`StaleAction`]. `Drop` (the default) removes them.
//! `Flag` keeps them and tells the model, in a notice at the end of the request, that they
//! are out of date; the prefix stays byte-identical, so the provider's cache still hits.
//!
//! Versions are opaque strings compared for equality: a content hash, an ETag, a commit or
//! a revision number all work. ctx-ir does no I/O, so the caller says which version is
//! current. A source with no known current version is assumed unchanged. ctx-ir does not
//! guess dependencies either: an assistant message is only tied to the tool result it was
//! based on when the caller says so. The one exception is a compaction summary, which is
//! always derived from the entries it replaces.
//!
//! An ID should name one piece of content. Reuse it only for a newer version of the same
//! item, and record its new reads when you do.
//!
//! # Examples
//!
//! ```rust
//! use ctx_ir::lineage::Lineage;
//!
//! let lineage = Lineage::new()
//!     .read("readme-excerpt", "README.md", "sha-1")
//!     .derived("project-summary", ["readme-excerpt"])
//!     .current("README.md", "sha-2");
//! let stale: Vec<String> = lineage.stale_items().into_iter().collect();
//! assert_eq!(stale, ["project-summary", "readme-excerpt"]);
//! ```

use crate::ifc::{is_redacted_atom, opaque_handle, safe_identifier, OmissionReason};
use crate::l0::{
    AuthorityTier, ContentAtom, L0ContextInput, OptionalZone, PriorityTier, ProvenanceOrigin,
    RequiredReason, Retention, SecurityLabel, SourceUnit, TurnGroup, TurnPartNode, TurnPartRole,
};
use crate::l1::{CompileError, MeasureOracle, OmissionRecord};
use crate::l2::{L2Layout, TailDelta, TailEntry};
use crate::render::{escape_marked_data, render_atom_payload};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

/// Text that replaces a stale history part under [`StaleAction::Drop`]. A turn cannot lose
/// a part outright without breaking tool-call pairing.
pub const STALE_STUB: &str =
    "[Removed: the source of this content changed after it was read, so it is out of date.]";

/// Delta ID of the notice that lists flagged items under [`StaleAction::Flag`].
pub const STALE_NOTICE_ID: &str = "stale-notice";

/// A source at one version, as an item read it.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SourceVersion {
    pub source: String,
    pub version: String,
}

/// The state of a source now.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum SourceState {
    Version(String),
    /// The source no longer exists; everything read from it is stale.
    Removed,
}

/// What to do with stale items.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum StaleAction {
    /// Remove them. Stale units and deltas are left out and stale history parts are
    /// replaced with [`STALE_STUB`] (signed reasoning, which cannot be rewritten, is
    /// removed). Claude models with adaptive thinking refuse thinking blocks once anything
    /// before them has changed, so for them the later ones are removed too. A stale fact is dropped even if it was required, because a required fact
    /// must not be sent when it is known to be out of date. Any other stale required unit
    /// (instructions, policy, tools, safety constraints) fails with
    /// [`CompileError::StaleRequired`].
    #[default]
    Drop,
    /// Keep them and append a notice naming the stale items.
    Flag,
}

/// Where one item came from.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ItemLineage {
    /// Every source version the item was read from.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub sources: BTreeSet<SourceVersion>,
    /// IDs of the items it was derived from.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub derived_from: BTreeSet<String>,
}

/// Source versions and dependencies of a request's items. See the [module docs](self).
///
/// The same type declares lineage up front ([`L0ContextInput::lineage`]) and updates it
/// later ([`L2Layout::refresh_sources`]).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Lineage {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub items: BTreeMap<String, ItemLineage>,
    /// What each source is now.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub current: BTreeMap<String, SourceState>,
    /// Items known to be out of date for a reason other than a source version.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub invalidated: BTreeSet<String>,
    /// `None` means [`StaleAction::Drop`] in an input, and "unchanged" in an update.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub on_stale: Option<StaleAction>,
}

impl Lineage {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records that `item` was read from `source` at `version`. An item may have several
    /// sources; it is stale as soon as one of them changes.
    pub fn read(
        mut self,
        item: impl Into<String>,
        source: impl Into<String>,
        version: impl Into<String>,
    ) -> Self {
        let entry = self.items.entry(item.into()).or_default();
        entry.sources.insert(SourceVersion {
            source: source.into(),
            version: version.into(),
        });
        self
    }

    /// Records that `item` was derived from `parents`.
    pub fn derived<I, S>(mut self, item: impl Into<String>, parents: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let entry = self.items.entry(item.into()).or_default();
        entry
            .derived_from
            .extend(parents.into_iter().map(Into::into));
        self
    }

    /// Sets the version `source` has now.
    pub fn current(mut self, source: impl Into<String>, version: impl Into<String>) -> Self {
        self.current
            .insert(source.into(), SourceState::Version(version.into()));
        self
    }

    /// Records that `source` no longer exists.
    pub fn removed(mut self, source: impl Into<String>) -> Self {
        self.current.insert(source.into(), SourceState::Removed);
        self
    }

    /// Marks `item`, and so whatever was derived from it, as out of date.
    pub fn invalidate(mut self, item: impl Into<String>) -> Self {
        self.invalidated.insert(item.into());
        self
    }

    /// Sets what happens to stale items.
    pub fn on_stale(mut self, action: StaleAction) -> Self {
        self.on_stale = Some(action);
        self
    }

    /// Adds everything `other` records; `other` wins for a source's current version and
    /// the stale action.
    pub fn merge(mut self, other: Self) -> Self {
        for (id, l) in other.items {
            let entry = self.items.entry(id).or_default();
            entry.sources.extend(l.sources);
            entry.derived_from.extend(l.derived_from);
        }
        self.current.extend(other.current);
        self.invalidated.extend(other.invalidated);
        self.on_stale = other.on_stale.or(self.on_stale);
        self
    }

    /// True when nothing is recorded.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Every stale item, whether or not it is still in a request.
    pub fn stale_items(&self) -> BTreeSet<String> {
        let own = self
            .items
            .iter()
            .filter(|(_, l)| l.sources.iter().any(|s| self.source_changed(s)))
            .map(|(id, _)| id.clone());
        self.with_dependents(self.invalidated.iter().cloned().chain(own))
    }

    /// Why `item` is stale: every direct reason, or nothing if it is not.
    pub fn stale_causes(&self, item: &str) -> Vec<StaleCause> {
        self.causes_given(item, &self.stale_items())
    }

    fn causes_given(&self, item: &str, stale: &BTreeSet<String>) -> Vec<StaleCause> {
        let mut causes = Vec::new();
        if self.invalidated.contains(item) {
            causes.push(StaleCause::Invalidated);
        }
        if let Some(l) = self.items.get(item) {
            for s in &l.sources {
                if let (true, Some(now)) = (self.source_changed(s), self.current.get(&s.source)) {
                    causes.push(StaleCause::SourceChanged {
                        read: s.clone(),
                        now: now.clone(),
                    });
                }
            }
            causes.extend(
                l.derived_from
                    .iter()
                    .filter(|p| stale.contains(*p))
                    .map(|p| StaleCause::DerivedFrom(p.clone())),
            );
        }
        causes
    }

    fn source_changed(&self, read: &SourceVersion) -> bool {
        match self.current.get(&read.source) {
            None => false,
            Some(SourceState::Removed) => true,
            Some(SourceState::Version(v)) => *v != read.version,
        }
    }

    /// `seeds` and everything derived from them.
    fn with_dependents(&self, seeds: impl Iterator<Item = String>) -> BTreeSet<String> {
        let mut out: BTreeSet<String> = seeds.collect();
        if out.is_empty() {
            return out;
        }
        let mut children: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
        for (id, l) in &self.items {
            for parent in &l.derived_from {
                children.entry(parent).or_default().push(id);
            }
        }
        let mut queue: Vec<String> = out.iter().cloned().collect();
        while let Some(id) = queue.pop() {
            for child in children.get(id.as_str()).into_iter().flatten() {
                if out.insert((*child).to_string()) {
                    queue.push((*child).to_string());
                }
            }
        }
        out
    }

    /// Everything derived from `item`, without `item` itself.
    fn dependents_of(&self, item: &str) -> BTreeSet<String> {
        let mut out = self.with_dependents(std::iter::once(item.to_string()));
        out.remove(item);
        out
    }

    fn action(&self) -> StaleAction {
        self.on_stale.unwrap_or_default()
    }
}

/// Why an item is stale.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum StaleCause {
    /// It was read from a version of a source that is not the current one.
    #[non_exhaustive]
    SourceChanged {
        read: SourceVersion,
        now: SourceState,
    },
    /// It was derived from this stale item.
    DerivedFrom(String),
    /// It was invalidated by hand, or was derived from an earlier version of an item that
    /// has since been replaced.
    Invalidated,
}

/// A stale item and why it is stale.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StaleItem {
    pub id: String,
    pub causes: Vec<StaleCause>,
}

/// Stale items, by what was done with them.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StaleReport {
    /// Removed from the request.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dropped: Vec<StaleItem>,
    /// Kept and named in the notice to the model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flagged: Vec<StaleItem>,
    /// Flagged earlier and current again; the notice says so.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub current_again: Vec<String>,
}

impl StaleReport {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// Lineage as a plan or layout carries it: what the caller declared, plus what has already
/// been done about stale items.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct LineageState {
    #[serde(default, skip_serializing_if = "Lineage::is_empty")]
    pub(crate) declared: Lineage,
    /// Items whose stale content was removed.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    dropped: BTreeSet<String>,
    /// Items a notice in the tail currently names as stale.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    flagged: BTreeSet<String>,
    /// Required units in Zones 3-4 that may not be dropped. (Nothing in Zones 0-2 may.)
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub(crate) required: BTreeSet<String>,
}

impl LineageState {
    pub(crate) fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// The first turn index from `index` on whose generated part IDs (`t<index>-p1` from
    /// the builder, `r<index>-p1` from a parsed reply) are not in use here. Compaction removes turns from the layout but not from lineage,
    /// so a new part that took over an old ID would take over its sources too.
    pub(crate) fn unused_turn_index(&self, index: u32) -> u32 {
        let l = &self.declared;
        let known = l
            .items
            .iter()
            .flat_map(|(id, item)| std::iter::once(id).chain(&item.derived_from))
            .chain(&l.invalidated)
            .chain(&self.dropped);
        known
            .filter_map(|id| id.strip_prefix(['t', 'r'])?.split_once("-p"))
            .filter(|(_, part)| part.parse::<u32>().is_ok())
            .filter_map(|(turn, _)| turn.parse::<u32>().ok())
            .map(|turn| turn.saturating_add(1))
            .fold(index, u32::max)
    }

    fn describe<'a>(&self, ids: impl IntoIterator<Item = &'a String>) -> Vec<StaleItem> {
        let stale = self.declared.stale_items();
        ids.into_iter()
            .map(|id| StaleItem {
                id: id.clone(),
                causes: self.declared.causes_given(id, &stale),
            })
            .collect()
    }

    /// Merges `update`. Recording new lineage for a known item means it has a new version,
    /// so whatever was derived from the old one becomes stale unless it is re-recorded too.
    fn apply(&mut self, update: &Lineage) {
        for (id, entry) in &update.items {
            if self.declared.items.get(id).is_some_and(|old| old != entry) {
                let outdated = self.declared.dependents_of(id);
                self.declared.invalidated.extend(outdated);
            }
        }
        for (id, entry) in &update.items {
            self.declared.items.insert(id.clone(), entry.clone());
            self.declared.invalidated.remove(id);
            self.dropped.remove(id);
        }
        self.declared.current.extend(update.current.clone());
        self.declared.invalidated.extend(update.invalidated.clone());
        if update.on_stale.is_some() {
            self.declared.on_stale = update.on_stale;
        }
    }

    /// Maps `opaque_handle(id)` back to every known logical ID in this lineage state so
    /// redacted history parts and compaction summaries stay traceable.
    fn known_id_handles(&self) -> BTreeMap<String, Vec<String>> {
        let mut by_handle: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for id in self
            .declared
            .items
            .keys()
            .chain(self.declared.items.values().flat_map(|l| &l.derived_from))
            .chain(&self.declared.invalidated)
            .chain(&self.flagged)
            .chain(&self.dropped)
        {
            let ids = by_handle.entry(opaque_handle(id)).or_default();
            if !ids.iter().any(|existing| existing == id) {
                ids.push(id.clone());
            }
        }
        by_handle
    }

    /// Updates lineage for a compaction that replaced `replaced` (units whose content a
    /// reconciled fact changed) and turned `compacted` items into the summary `summary_id`.
    ///
    /// Items derived from a replaced fact become stale. The summary does not: it was
    /// written together with the reconciled facts. It does inherit everything else its
    /// entries depended on, so it goes stale when one of their sources changes.
    pub(crate) fn compact(
        &mut self,
        reconciled: &BTreeSet<String>,
        replaced: &BTreeSet<String>,
        compacted: &BTreeSet<String>,
        summary_id: &str,
        notice_compacted: bool,
    ) {
        let by_handle = self.known_id_handles();
        let mut resolved_compacted = BTreeSet::new();
        for id in compacted {
            let is_direct = self.declared.items.contains_key(id)
                || self.declared.invalidated.contains(id)
                || self.flagged.contains(id)
                || self.dropped.contains(id);
            if !is_direct {
                if let Some(origs) = by_handle.get(id) {
                    resolved_compacted.extend(origs.iter().cloned());
                    continue;
                }
            }
            resolved_compacted.insert(id.clone());
        }
        let compacted = &resolved_compacted;

        let summary_was_stale = compacted.contains(summary_id)
            && self.declared.invalidated.contains(summary_id)
            && !self.dropped.contains(summary_id);

        let before = self.declared.invalidated.clone();
        for id in replaced {
            let outdated = self.declared.dependents_of(id);
            self.declared.invalidated.extend(outdated);
        }
        // What was recorded about a replaced unit described its old content.
        for id in reconciled {
            if replaced.contains(id) || self.dropped.remove(id) {
                self.declared.items.remove(id);
                self.declared.invalidated.remove(id);
            }
        }
        let newly_stale: BTreeSet<String> = self
            .declared
            .invalidated
            .difference(&before)
            .cloned()
            .collect();

        let mut summary = ItemLineage::default();
        let mut seen = BTreeSet::new();
        let mut queue: Vec<String> = compacted.difference(&self.dropped).cloned().collect();
        while let Some(id) = queue.pop() {
            if !seen.insert(id.clone()) {
                continue;
            }
            // An older summary under the same ID is about to be overwritten, and an edge
            // to a newly stale item would make the summary stale: take over what those
            // depended on instead of pointing at them.
            if id == summary_id || newly_stale.contains(&id) {
                if let Some(l) = self.declared.items.get(&id) {
                    summary.sources.extend(l.sources.iter().cloned());
                    queue.extend(l.derived_from.iter().cloned());
                }
            } else {
                summary.derived_from.insert(id);
            }
        }
        self.declared.items.insert(summary_id.to_string(), summary);
        self.dropped.remove(summary_id);
        if summary_was_stale {
            self.declared.invalidated.insert(summary_id.to_string());
        } else {
            self.declared.invalidated.remove(summary_id);
        }
        // Without its notice, a flagged item that remains has to be announced again.
        if notice_compacted {
            self.flagged.clear();
        } else {
            self.flagged.retain(|id| !compacted.contains(id));
        }
    }
}

/// The input with stale content dealt with, ready for admission and budgeting.
pub(crate) struct PreparedInput<'a> {
    pub(crate) input: Cow<'a, L0ContextInput>,
    pub(crate) state: LineageState,
    pub(crate) omissions: Vec<OmissionRecord>,
    /// Tokens held back for the notice under [`StaleAction::Flag`].
    pub(crate) notice_reserve: u32,
}

/// Applies `input.lineage`: removes stale content under [`StaleAction::Drop`], or reserves
/// room for the notice under [`StaleAction::Flag`].
pub(crate) fn prepare_input<'a>(
    input: &'a L0ContextInput,
    oracle: &dyn MeasureOracle,
) -> Result<PreparedInput<'a>, CompileError> {
    let mut out = PreparedInput {
        input: Cow::Borrowed(input),
        state: LineageState {
            declared: input.lineage.clone(),
            ..LineageState::default()
        },
        omissions: Vec::new(),
        notice_reserve: 0,
    };
    let stale = input.lineage.stale_items();
    let stale_handles: BTreeSet<String> = stale.iter().map(|s| opaque_handle(s)).collect();
    let is_stale = |id: &str| stale.contains(id) || stale_handles.contains(id);
    let any = input.units.iter().any(|u| is_stale(&u.id))
        || input
            .history
            .iter()
            .any(|t| t.parts.iter().any(|p| is_stale(&p.id)));
    if !any {
        return Ok(out);
    }

    if input.lineage.action() == StaleAction::Flag {
        // Room for every stale item, though budgeting may leave some out. Which ones are
        // kept is not known yet, and a fixed reserve keeps admission monotone in the budget.
        let units = input.units.iter().filter(|u| is_stale(&u.id)).map(|u| {
            if let Some(ref tool) = u.tool_definition {
                json!({ "tool": tool.name })
            } else if let ContentAtom::Fact(ref fact) = u.atom {
                if u.label.provenance == ProvenanceOrigin::TrustedDeterministic
                    && matches!(
                        u.retention,
                        Retention::Required(_)
                            | Retention::Optional {
                                zone_hint: OptionalZone::DurableFacts,
                                ..
                            }
                    )
                {
                    json!({ "fact": fact.fact_id })
                } else {
                    json!({ "id": longest_name(&u.id) })
                }
            } else {
                json!({ "id": longest_name(&u.id) })
            }
        });
        let parts = input.history.iter().flat_map(|t| {
            t.parts
                .iter()
                .filter(|p| is_stale(&p.id))
                .map(|p| part_name(t.turn_index, p, longest_name(&p.id)))
        });
        let notice = notice_atom(units.chain(parts).collect(), Vec::new());
        out.notice_reserve = oracle.measure_unit(
            &notice,
            STALE_NOTICE_ID,
            None,
            ProvenanceOrigin::TrustedDeterministic,
        );
        return Ok(out);
    }

    let mut fresh = input.clone();
    let mut kept = Vec::with_capacity(fresh.units.len());
    for unit in fresh.units {
        if !is_stale(&unit.id) {
            kept.push(unit);
            continue;
        }
        out.omissions.push(omit_stale_unit(&unit)?);
        out.state.dropped.insert(unit.id);
    }
    fresh.units = kept;
    let mut editor = HistoryEditor::new(
        &stale,
        &input.policy,
        crate::replay::needs_unchanged_history(&input.target_model),
        // Units come before all history.
        !out.omissions.is_empty(),
    );
    fresh.history.retain_mut(|turn| {
        let edited = editor.edit(turn);
        out.state.dropped.extend(edited.found);
        // A turn that held nothing but refused reasoning goes with it.
        !(edited.modified && turn.parts.is_empty())
    });
    out.input = Cow::Owned(fresh);
    Ok(out)
}

/// True for a required unit that [`StaleAction::Drop`] may not remove.
pub(crate) fn is_undroppable(retention: &Retention) -> bool {
    matches!(
        retention,
        Retention::Required(
            RequiredReason::SystemLayer
                | RequiredReason::OrgPolicy
                | RequiredReason::SafetyConstraint
                | RequiredReason::ToolCatalog
        )
    )
}

fn omit_stale_unit(unit: &SourceUnit) -> Result<OmissionRecord, CompileError> {
    if is_undroppable(&unit.retention) {
        return Err(CompileError::StaleRequired {
            unit_id: unit.id.clone(),
        });
    }
    let (zone, tier, score_bp) = match unit.retention {
        Retention::Optional {
            tier,
            score_bp,
            zone_hint,
        } => (zone_hint, tier, score_bp),
        Retention::Required(_) => (
            OptionalZone::DurableFacts,
            PriorityTier::P0Critical,
            u16::MAX,
        ),
    };
    Ok(OmissionRecord {
        unit_id: unit.id.clone(),
        zone,
        tier,
        score_bp,
        reason: OmissionReason::StaleSource,
    })
}

/// Removes stale content from history, oldest turn first.
struct HistoryEditor<'a> {
    stale: &'a BTreeSet<String>,
    stale_by_handle: BTreeMap<String, Vec<&'a str>>,
    policy: &'a crate::l0::AttemptPolicy,
    /// The target refuses thinking blocks once anything before them has changed (see
    /// [`crate::replay::needs_unchanged_history`]).
    binds_reasoning: bool,
    /// Something before the current position was removed or replaced.
    changed: bool,
}

struct Edited {
    /// The stale parts found.
    found: Vec<String>,
    /// The turn is not what it was. It may have no parts left.
    modified: bool,
}

impl<'a> HistoryEditor<'a> {
    fn new(
        stale: &'a BTreeSet<String>,
        policy: &'a crate::l0::AttemptPolicy,
        binds_reasoning: bool,
        changed: bool,
    ) -> Self {
        let mut stale_by_handle: BTreeMap<String, Vec<&'a str>> = BTreeMap::new();
        for id in stale {
            stale_by_handle
                .entry(opaque_handle(id))
                .or_default()
                .push(id.as_str());
        }
        Self {
            stale,
            stale_by_handle,
            policy,
            binds_reasoning,
            changed,
        }
    }

    fn is_stale(&self, part_id: &str) -> bool {
        self.stale.contains(part_id) || self.stale_by_handle.contains_key(part_id)
    }

    fn matching_stale(&self, part_id: &str) -> Vec<String> {
        let mut matched = Vec::new();
        if self.stale.contains(part_id) {
            matched.push(part_id.to_string());
        }
        if let Some(origs) = self.stale_by_handle.get(part_id) {
            for orig in origs {
                if *orig != part_id {
                    matched.push((*orig).to_string());
                }
            }
        }
        matched
    }

    /// Replaces the content of stale parts, and removes reasoning that the target would
    /// refuse because of an earlier change.
    fn edit(&mut self, turn: &mut TurnGroup) -> Edited {
        let mut out = Edited {
            found: Vec::new(),
            modified: false,
        };
        let only_reasoning = turn
            .parts
            .iter()
            .all(|p| matches!(p.role, TurnPartRole::AssistantReasoning { .. }));
        // A signature or argument text that belongs to a stale part goes with it.
        let mut orphaned: Vec<bool> = turn
            .parts
            .windows(2)
            .map(|w| crate::replay::bound_state(&w[0].role).is_some() && self.is_stale(&w[1].id))
            .collect();
        orphaned.push(false);
        let mut orphaned = orphaned.into_iter();
        turn.parts.retain_mut(|part| {
            let is_reasoning = matches!(part.role, TurnPartRole::AssistantReasoning { .. });
            let orphan = orphaned.next().unwrap_or(false);
            let matching_stale = self.matching_stale(&part.id);
            if matching_stale.is_empty() {
                let refused = orphan || (is_reasoning && self.binds_reasoning && self.changed);
                out.modified |= refused;
                return !refused;
            }
            out.found.extend(matching_stale);
            out.modified = true;
            self.changed = true;
            let decision = crate::ifc::evaluate_ifc(
                self.policy,
                &part.label,
                crate::ifc::AtomClass::from_atom(&ContentAtom::Text(STALE_STUB.into()), false),
                crate::ifc::RetentionClass::Optional,
            );
            let needs_redaction = matches!(
                decision,
                crate::ifc::IfcDecision::AdmitRedactedProjection { .. }
            );
            match &mut part.role {
                TurnPartRole::AssistantReasoning { .. } if !only_reasoning => return false,
                // A turn needs at least one part, so here the reasoning gives way to a stub.
                role @ TurnPartRole::AssistantReasoning { .. } => {
                    *role = TurnPartRole::AssistantText;
                }
                TurnPartRole::AssistantToolUse { arguments, .. } => {
                    let stub_args = json!({ "removed": STALE_STUB });
                    *arguments = if needs_redaction {
                        let mut redacted = crate::ifc::redact_json_value(&stub_args);
                        if let (
                            crate::ifc::IfcDecision::AdmitRedactedProjection { reason, .. },
                            Some(map),
                        ) = (decision, redacted.as_object_mut())
                        {
                            map.insert(
                                "redaction_reason".into(),
                                serde_json::Value::String(reason.marker().into()),
                            );
                        }
                        redacted
                    } else {
                        stub_args
                    };
                    part.atom = if needs_redaction {
                        redacted_stale_atom(&part.id, &ContentAtom::Text(String::new()), decision)
                    } else {
                        ContentAtom::Text(String::new())
                    };
                    return true;
                }
                _ => {}
            }
            let stub = ContentAtom::Text(STALE_STUB.into());
            part.atom = if needs_redaction {
                redacted_stale_atom(&part.id, &stub, decision)
            } else {
                stub
            };
            true
        });
        out
    }
}

fn is_opaque_handle_str(s: &str) -> bool {
    s.len() == 34
        && s.starts_with("h-")
        && s.as_bytes()[2..]
            .iter()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
}

fn redacted_stale_atom(
    part_id: &str,
    stub: &ContentAtom,
    decision: crate::ifc::IfcDecision,
) -> ContentAtom {
    if is_opaque_handle_str(part_id) {
        if let crate::ifc::IfcDecision::AdmitRedactedProjection { reason, .. } = decision {
            return ContentAtom::TypedJson(json!({
                "display_name": part_id,
                "redacted": true,
                "redaction_reason": reason.marker(),
                "unit_id": part_id,
            }));
        }
    }
    crate::ifc::project_atom(stub, part_id, part_id, decision)
}

/// The longer of an ID and its opaque handle, as an upper bound for the notice reserve.
fn longest_name(id: &str) -> String {
    let handle = opaque_handle(id);
    if id.len() > handle.len() {
        id.to_string()
    } else {
        handle
    }
}

/// How the notice names a history part: by the ID the model sees on the wire where there is
/// one, and otherwise by its turn and speaker.
fn part_name(turn_index: u32, part: &TurnPartNode, wire_id: String) -> serde_json::Value {
    match &part.role {
        TurnPartRole::ToolResult { .. } => json!({ "id": wire_id }),
        _ if part.role.wraps_as_data(part.label.provenance, &part.atom) => json!({ "id": wire_id }),
        TurnPartRole::AssistantToolUse { call_id, .. } => {
            json!({ "tool_call": safe_identifier(call_id) })
        }
        TurnPartRole::UserText => json!({ "turn": turn_index, "role": "user" }),
        TurnPartRole::AssistantText | TurnPartRole::AssistantReasoning { .. } => {
            json!({ "turn": turn_index, "role": "assistant" })
        }
    }
}

fn notice_atom(stale: Vec<serde_json::Value>, again: Vec<serde_json::Value>) -> ContentAtom {
    let mut body = serde_json::Map::new();
    if !stale.is_empty() {
        body.insert("out_of_date".into(), json!(stale));
        body.insert(
            "note".into(),
            json!("The sources of the items listed under out_of_date changed after they were read. Do not rely on their content; read the source again if you need it."),
        );
    }
    if !again.is_empty() {
        body.insert("current_again".into(), json!(again));
    }
    ContentAtom::TypedJson(serde_json::Value::Object(body))
}

/// Tokens a compaction may add for a notice. When anything is flagged, the summary can
/// need flagging too, and compacting the old notice away means announcing every flagged
/// item again. Zero when nothing is flagged.
pub(crate) fn compaction_notice_tokens(layout: &L2Layout, oracle: &dyn MeasureOracle) -> u32 {
    let flagged = &layout.lineage.flagged;
    if flagged.is_empty() {
        return 0;
    }
    let here = present(layout);
    let mut names: Vec<serde_json::Value> = flagged
        .iter()
        .filter_map(|id| here.get(id))
        .flatten()
        .map(|(name, _)| name.clone())
        .collect();
    names.push(json!({ "id": opaque_handle("summary") }));
    oracle.measure_unit(
        &notice_atom(names, Vec::new()),
        STALE_NOTICE_ID,
        None,
        ProvenanceOrigin::TrustedDeterministic,
    )
}

/// True for the notice [`StaleAction::Flag`] appends.
pub(crate) fn is_notice(entry: &TailEntry) -> bool {
    matches!(entry, TailEntry::Delta(d) if d.delta_id == STALE_NOTICE_ID)
}

/// IDs of the history parts and deltas in `entries`.
pub(crate) fn entry_ids(entries: &[TailEntry]) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    for entry in entries {
        match entry {
            TailEntry::Turn(t) => ids.extend(t.parts.iter().map(|p| p.part_id.clone())),
            TailEntry::Delta(d) if d.delta_id != STALE_NOTICE_ID => {
                ids.insert(d.delta_id.clone());
            }
            TailEntry::Delta(_) => {}
        }
    }
    ids
}

/// The items of a layout, each with the name the notice uses and its label.
///
/// IDs in Zones 0-3 belong to trusted content and are used as they are; elsewhere an ID
/// goes through the same reduction as in the `<retrieved-data id=...>` attribute, so the
/// notice cannot carry text that IFC keeps off the wire.
fn present(layout: &L2Layout) -> BTreeMap<String, Vec<(serde_json::Value, &SecurityLabel)>> {
    let by_handle = layout.lineage.known_id_handles();
    let mut out: BTreeMap<String, Vec<(serde_json::Value, &SecurityLabel)>> = BTreeMap::new();
    let mut add = |id: &str, name: serde_json::Value, label| {
        out.entry(id.to_string()).or_default().push((name, label));
    };
    let data_name = |id: &str, atom: &ContentAtom| json!({ "id": if is_redacted_atom(atom) { opaque_handle(id) } else { safe_identifier(id) } });
    for t in &layout.zone0_tool_catalog {
        add(&t.unit_id, json!({ "tool": t.tool.name }), &t.label);
    }
    for p in &layout.zone1_tenant_policy {
        add(&p.unit_id, json!({ "id": p.unit_id }), &p.label);
    }
    for r in &layout.zone2_role_playbook {
        add(&r.unit_id, json!({ "id": r.unit_id }), &r.label);
    }
    for f in &layout.zone3_frozen_facts {
        add(&f.unit_id, json!({ "fact": f.fact_id }), &f.label);
    }
    for d in &layout.zone4_mission_memory {
        add(&d.unit_id, data_name(&d.unit_id, &d.atom), &d.label);
    }
    for entry in &layout.zone5_history_and_deltas.entries {
        match entry {
            TailEntry::Turn(t) => {
                for p in &t.original_turn.parts {
                    let name = part_name(t.turn_index, p, safe_identifier(&p.id));
                    add(&p.id, name.clone(), &p.label);
                    if let Some(origs) = by_handle.get(&p.id) {
                        for orig in origs {
                            if orig != &p.id {
                                add(orig, name.clone(), &p.label);
                            }
                        }
                    }
                }
            }
            TailEntry::Delta(d) if d.delta_id != STALE_NOTICE_ID => {
                add(&d.delta_id, data_name(&d.delta_id, &d.atom), &d.label);
            }
            TailEntry::Delta(_) => {}
        }
    }
    out
}

/// Stale items in the layout that have been neither dropped nor flagged.
fn pending(layout: &L2Layout) -> BTreeSet<String> {
    let state = &layout.lineage;
    let mut stale = state.declared.stale_items();
    stale.retain(|id| !state.dropped.contains(id));
    if state.declared.action() == StaleAction::Flag {
        stale.retain(|id| !state.flagged.contains(id));
    }
    if !stale.is_empty() {
        let here = present(layout);
        stale.retain(|id| here.contains_key(id));
    }
    stale
}

/// Fails when a layout holds stale content that has not been dealt with, so a stored or
/// hand-edited layout cannot send it. Part of [`L2Layout::verify`].
pub(crate) fn verify_settled(layout: &L2Layout) -> Result<(), CompileError> {
    match pending(layout).into_iter().next() {
        None => Ok(()),
        Some(id) => Err(CompileError::InconsistentState(format!(
            "'{id}' is stale but was neither dropped nor flagged"
        ))),
    }
}

/// What [`settle`] changed.
pub(crate) struct Settled {
    pub(crate) report: StaleReport,
    /// Zones 3-4 lost a segment, so prefix digests and token counts must be recomputed.
    pub(crate) prefix_changed: bool,
}

/// Drops or flags the stale items of a layout. The caller re-measures it afterwards.
pub(crate) fn settle(layout: &mut L2Layout) -> Result<Settled, CompileError> {
    let mut out = Settled {
        report: StaleReport::default(),
        prefix_changed: false,
    };
    if layout.lineage.is_empty() {
        return Ok(out);
    }
    let stale = pending(layout);
    if layout.lineage.declared.action() == StaleAction::Drop {
        if stale.is_empty() {
            return Ok(out);
        }
        out.report.dropped = layout.lineage.describe(&stale);
        out.prefix_changed = drop_items(layout, &stale)?;
        layout.lineage.flagged.retain(|id| !stale.contains(id));
        layout.lineage.dropped.extend(stale);
        return Ok(out);
    }

    let all_stale = layout.lineage.declared.stale_items();
    let mut recovered: BTreeSet<String> = layout
        .lineage
        .flagged
        .difference(&all_stale)
        .cloned()
        .collect();
    layout.lineage.flagged.retain(|id| all_stale.contains(id));
    let mut label = SecurityLabel::bottom();
    let (names, again_names) = {
        let here = present(layout);
        recovered.retain(|id| here.contains_key(id));
        let mut collect = |ids: &BTreeSet<String>| {
            let mut names = Vec::new();
            for (name, l) in ids.iter().filter_map(|id| here.get(id)).flatten() {
                if !names.contains(name) {
                    names.push(name.clone());
                }
                label = label.join(l);
            }
            names
        };
        (collect(&stale), collect(&recovered))
    };
    if names.is_empty() && again_names.is_empty() {
        return Ok(out);
    }
    out.report.flagged = layout.lineage.describe(&stale);
    out.report.current_again = recovered.into_iter().collect();
    layout.lineage.flagged.extend(stale);

    // The notice is the application's own text and holds only reduced IDs, so it is
    // trusted; it stays as confidential as the items it names.
    let label = SecurityLabel {
        authority: AuthorityTier::MissionSpec,
        provenance: ProvenanceOrigin::TrustedDeterministic,
        ..label
    };
    let atom = notice_atom(names, again_names);
    let rendered_content = escape_marked_data(
        STALE_NOTICE_ID,
        label.provenance,
        &render_atom_payload(&atom)?.0,
    );
    layout.attempt_taint = layout.attempt_taint.join(&label);
    layout
        .zone5_history_and_deltas
        .entries
        .push(TailEntry::Delta(TailDelta {
            delta_id: STALE_NOTICE_ID.into(),
            display_name: STALE_NOTICE_ID.into(),
            rendered_content,
            label,
            atom,
        }));
    Ok(out)
}

/// Removes `ids` from the layout. Returns whether Zones 3-4 changed.
fn drop_items(layout: &mut L2Layout, ids: &BTreeSet<String>) -> Result<bool, CompileError> {
    let fixed = layout
        .zone0_tool_catalog
        .iter()
        .map(|t| &t.unit_id)
        .chain(layout.zone1_tenant_policy.iter().map(|p| &p.unit_id))
        .chain(layout.zone2_role_playbook.iter().map(|r| &r.unit_id))
        .chain(&layout.lineage.required);
    if let Some(unit_id) = fixed.into_iter().find(|id| ids.contains(*id)) {
        return Err(CompileError::StaleRequired {
            unit_id: unit_id.clone(),
        });
    }
    let before = layout.zone3_frozen_facts.len() + layout.zone4_mission_memory.len();
    layout
        .zone3_frozen_facts
        .retain(|f| !ids.contains(&f.unit_id));
    layout
        .zone4_mission_memory
        .retain(|d| !ids.contains(&d.unit_id));
    let after = layout.zone3_frozen_facts.len() + layout.zone4_mission_memory.len();

    let mut editor = HistoryEditor::new(
        ids,
        &layout.policy,
        crate::replay::needs_unchanged_history(&layout.target_model),
        before != after,
    );
    let old = std::mem::take(&mut layout.zone5_history_and_deltas.entries);
    let mut entries = Vec::with_capacity(old.len());
    for entry in old {
        match entry {
            TailEntry::Delta(d) if ids.contains(&d.delta_id) => editor.changed = true,
            TailEntry::Delta(_) => entries.push(entry),
            TailEntry::Turn(ref turn) => {
                let mut source = turn.original_turn.clone();
                if !editor.edit(&mut source).modified {
                    entries.push(entry);
                } else if !source.parts.is_empty() {
                    entries.push(TailEntry::Turn(crate::l2::relower_turn(&source)?));
                }
            }
        }
    }
    layout.zone5_history_and_deltas.entries = entries;
    Ok(before != after)
}

/// Applies `update` to a layout's lineage and settles it. The caller re-measures.
pub(crate) fn update_and_settle(
    layout: &mut L2Layout,
    update: &Lineage,
) -> Result<Settled, CompileError> {
    layout.lineage.apply(update);
    settle(layout)
}

/// Every item of `layout` that is dropped or flagged now, with its causes.
pub(crate) fn report(layout: &L2Layout) -> StaleReport {
    let state = &layout.lineage;
    StaleReport {
        dropped: state.describe(&state.dropped),
        flagged: state.describe(&state.flagged),
        current_again: Vec::new(),
    }
}
