//! An agent loop's context: compile once, append each turn, compact when it gets long,
//! and render the next request.
//!
//! [`Session`] holds the current [`L2Layout`] and the token oracle, and wraps
//! [`crate::compile`], `l2::append_delta`, `l2::compact_turns_with_sources` and
//! `l3::compile_l2_to_l3_checked`. It does no I/O: you send the request and append the reply.
//!
//! ```rust
//! use ctx_ir::{
//!     builder::ContextBuilder, l0::ProviderTarget, response::ToolOutput,
//!     session::Session, FramingAwareOracle,
//! };
//! use serde_json::json;
//!
//! let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
//!     .system("sys", "You are a support agent.")
//!     .tool("lookup_order", "Fetch an order by ID.", json!({"type": "object"}))
//!     .user("Where is order 7?")
//!     .build()?;
//! let oracle = FramingAwareOracle::for_target(&input.target_model);
//! let (mut session, first, _receipt) = Session::start(&input, oracle)?;
//! assert!(!first.wire_body.is_empty()); // send it
//!
//! // The provider answers with a tool call. Run it, record both, then ask again.
//! let body = json!({
//!     "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
//!     "content": [{"type": "tool_use", "id": "call_1", "name": "lookup_order", "input": {"id": "7"}}],
//!     "stop_reason": "tool_use",
//!     "usage": {"input_tokens": 420, "output_tokens": 31}
//! });
//! let response = session.response_context().parse(&body)?;
//! let outputs: Vec<_> = response
//!     .tool_calls()
//!     .map(|call| ToolOutput::new(call.call_id, json!({"status": "shipped"})))
//!     .collect();
//! session.append_response(&response, &outputs)?;
//! let (_second, receipt) = session.render()?;
//! assert!(receipt.cache_change.unwrap().prefix_preserved());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Running out of room
//!
//! [`Session::append`], [`Session::append_response`] and [`Session::render`] fail when the conversation no longer fits,
//! and [`CompilePipelineError::budget_shortfall`] tells that apart from every other error:
//! compact on `Some`, then try again. **A step that fails leaves the session as it was.**
//! So after a failed `append` the turn is not in the session and must be appended again;
//! after a failed `render` it is.

use crate::builder::TurnBuilder;
use crate::cache::{plan_cache, CachePlan};
use crate::compaction::{
    compaction_advice, without_reasoning, CompactionAdvice, CompactionSettings,
};
use crate::l0::{
    AttemptPolicy, L0ContextInput, ProvenanceOrigin, ProviderTarget, SecurityLabel, TurnGroup,
};
use crate::l1::{CompileError, FramingAwareOracle, MeasureOracle};
use crate::l2::{
    append_delta, compact_turns_with_sources, fork_subagent, FactSegmentInput, KeptPrefixReport,
    L2Layout, LiveErasureReport, SubagentForkSpec, TailDeltaInput,
};
use crate::l3::{
    compile_l2_to_gemini_cached_split_checked, compile_l2_to_l3_checked, measure_artifact,
    GeminiCachedSplitArtifact, L3WireArtifact,
};
use crate::lineage::{Lineage, StaleReport};
use crate::permissions::ToolCallRefusal;
use crate::receipt::{explain_cache, CacheExplanation, CacheFingerprint, CompilationReceipt};
use crate::response::{Calibration, ModelResponse, ResponseContext, TokenUsage, ToolOutput};
use crate::stored::SessionSnapshot;
use crate::{compile, CompilePipelineError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Snapshot of the last rendered request used to enforce TOCTOU-free tool authorization.
#[derive(Clone, Debug)]
struct RenderedSnapshot {
    layout: L2Layout,
}

/// The context of one agent loop. See the [module docs](self).
#[derive(Clone, Debug)]
pub struct Session<O> {
    layout: L2Layout,
    oracle: O,
    base_oracle: Option<O>,
    /// Fingerprint of the last request rendered, to explain the next one's cache use.
    last_request: Option<CacheFingerprint>,
    /// For the reply to the last request rendered.
    response_context: ResponseContext,
    /// Layout snapshot from the last render so `authorize_tool_call` is TOCTOU-free.
    rendered_snapshot: RenderedSnapshot,
    /// Pre-erasure visible label floor from the last rendered layout so `authorize_tool_call`
    /// never weakens after `Session::erase` scrubs plaintext from `rendered_snapshot`.
    rendered_visible_floor: Option<SecurityLabel>,
    /// Observed provider token usage calibration.
    calibration: Calibration,
    /// SHA-256 digest of the initial L0 input, when known.
    l0_digest: Option<String>,
    /// Whether the layout has changed since that request.
    changed_since_request: bool,
}

/// What one [`Session::render`] sent.
///
/// The [`CompilationReceipt`] from [`Session::start`] says which units were kept, redacted
/// and left out. Later steps change that selection only by dropping units that go stale or
/// reconciling facts, so this records what they can change: the history, stale items, the
/// size, the taint and the cache.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct StepReceipt {
    pub provider: ProviderTarget,
    pub model_id: String,
    pub tenant_id: String,
    pub execution_id: String,
    /// Digest of the attempt policy the request was compiled under.
    pub policy_digest: String,
    /// Digest of Zones 0-4 (see [`L2Layout::frozen_prefix_digest`]).
    pub frozen_prefix_digest: String,
    /// Digest of the exact request body.
    pub whole_request_digest: String,
    /// Join of every label in the request.
    pub attempt_taint: SecurityLabel,
    /// History turn groups in the request.
    pub turns: usize,
    /// Tail deltas in the request.
    pub deltas: usize,
    /// Every item dropped or flagged as out of date up to now, with the reasons.
    #[serde(default, skip_serializing_if = "StaleReport::is_empty")]
    pub stale: StaleReport,
    /// Estimated tokens in Zones 0-4 and the fixed overhead.
    pub prefix_tokens: u32,
    /// Estimated tokens in Zone 5.
    pub tail_tokens: u32,
    pub usable_input_budget: u32,
    /// The request body measured with the oracle's `measure_wire`.
    pub measured_wire_tokens: u32,
    pub cache_breakpoints_used: usize,
    pub cache: CacheFingerprint,
    pub cache_plan: CachePlan,
    /// What the provider's cache can reuse from the previous request of this session.
    /// `None` for the first request after [`Session::from_layout`].
    pub cache_change: Option<CacheExplanation>,
    /// Join of labels of content the model can actually read in this request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visible_label: Option<SecurityLabel>,
}

impl<O: MeasureOracle> Session<O> {
    /// Compiles `input` and returns the session with its first request and receipt.
    pub fn start(
        input: &L0ContextInput,
        oracle: O,
    ) -> Result<(Self, L3WireArtifact, CompilationReceipt), CompilePipelineError> {
        let result = compile(input, &oracle)?;
        let session = Self {
            response_context: ResponseContext::from_layout(&result.layout),
            rendered_snapshot: RenderedSnapshot {
                layout: result.layout.clone(),
            },
            rendered_visible_floor: None,
            calibration: Calibration::new(),
            l0_digest: result.receipt.l0_digest.clone(),
            changed_since_request: false,
            layout: result.layout,
            oracle,
            base_oracle: None,
            last_request: Some(result.receipt.cache.clone()),
        };
        Ok((session, result.artifact, result.receipt))
    }

    /// Continues from a stored layout, after [`L2Layout::verify`]. The layout counts as the
    /// last request rendered, so a layout stored after [`Session::render`] can take the
    /// reply to that request.
    pub fn from_layout(layout: L2Layout, oracle: O) -> Result<Self, CompilePipelineError> {
        layout.verify()?;
        Ok(Self {
            response_context: ResponseContext::from_layout(&layout),
            rendered_snapshot: RenderedSnapshot {
                layout: layout.clone(),
            },
            rendered_visible_floor: None,
            calibration: Calibration::new(),
            l0_digest: None,
            changed_since_request: false,
            layout,
            oracle,
            base_oracle: None,
            last_request: None,
        })
    }

    /// Restores a session from a [`SessionSnapshot`] written via [`crate::stored::to_session_json`].
    pub fn from_snapshot(
        snapshot: SessionSnapshot,
        oracle: O,
    ) -> Result<Self, CompilePipelineError> {
        snapshot.layout.verify()?;
        let rendered_layout = match snapshot.rendered_layout {
            Some(r) => {
                r.verify()?;
                r
            }
            None => snapshot.layout.clone(),
        };
        let mut response_context = ResponseContext::from_layout(&rendered_layout);
        if let Some(ref floor) = snapshot.rendered_visible_floor {
            response_context.join_label_floor(floor);
        }
        Ok(Self {
            response_context,
            rendered_snapshot: RenderedSnapshot {
                layout: rendered_layout,
            },
            rendered_visible_floor: snapshot.rendered_visible_floor,
            calibration: snapshot.calibration,
            l0_digest: snapshot.l0_digest,
            changed_since_request: snapshot.changed_since_request,
            layout: snapshot.layout,
            oracle,
            base_oracle: None,
            last_request: snapshot.last_request,
        })
    }

    /// Captures the current session state as a serializable [`SessionSnapshot`].
    pub fn snapshot(&self) -> SessionSnapshot {
        let mut snap = SessionSnapshot::new(self.layout.clone());
        snap.last_request = self.last_request.clone();
        snap.calibration = self.calibration;
        snap.l0_digest = self.l0_digest.clone();
        snap.rendered_layout = Some(self.rendered_snapshot.layout.clone());
        snap.rendered_visible_floor = self.rendered_visible_floor.clone();
        snap.changed_since_request = self.changed_since_request;
        snap
    }

    /// Number of history turn groups currently in the session.
    pub fn turn_count(&self) -> usize {
        self.layout.zone5_history_and_deltas().turn_count()
    }

    /// Clones the history turn groups currently in the session, in order.
    pub fn turns(&self) -> Vec<TurnGroup> {
        self.layout
            .zone5_history_and_deltas()
            .entries
            .iter()
            .filter_map(|e| match e {
                crate::l2::TailEntry::Turn(t) => Some(t.original_turn.clone()),
                crate::l2::TailEntry::Delta(_) => None,
            })
            .collect()
    }

    /// Returns the oldest `count` history turn groups (useful for building a compaction summary).
    pub fn turns_to_compact(&self, count: usize) -> Vec<TurnGroup> {
        self.turns().into_iter().take(count).collect()
    }

    /// The current layout, to store or inspect.
    pub fn layout(&self) -> &L2Layout {
        &self.layout
    }

    /// Ends the session and returns its layout.
    pub fn into_layout(self) -> L2Layout {
        self.layout
    }

    pub fn oracle(&self) -> &O {
        &self.oracle
    }

    /// Mutable access to the session's token oracle.
    pub fn oracle_mut(&mut self) -> &mut O {
        &mut self.oracle
    }

    /// Accumulated provider token usage calibration.
    pub fn calibration(&self) -> &Calibration {
        &self.calibration
    }

    /// Records observed provider token usage against the request artifact.
    pub fn observe_usage(&mut self, artifact: &L3WireArtifact, usage: &TokenUsage) {
        let measure_with: &O = self.base_oracle.as_ref().unwrap_or(&self.oracle);
        self.calibration.observe(artifact, measure_with, usage);
    }

    /// Authorizes a tool call against the exact layout snapshot from the last render
    /// (preventing TOCTOU drift if `self.layout` was mutated after rendering).
    pub fn authorize_tool_call(&self, tool: &str) -> Result<(), ToolCallRefusal> {
        self.rendered_snapshot.layout.authorize_tool_call(tool)?;
        if let Some(floor) = &self.rendered_visible_floor {
            let policy = &self.rendered_snapshot.layout.policy;
            if let Some(tp) = &policy.tool_permissions {
                if let Some(&listed_max) = tp.max_provenance.get(tool) {
                    let max = if policy.irreversible_actions {
                        listed_max.min(ProvenanceOrigin::OutsideSupplied)
                    } else {
                        listed_max
                    };
                    if floor.provenance > max {
                        return Err(ToolCallRefusal::ContentAboveLimit {
                            tool: tool.into(),
                            max,
                            visible: floor.provenance,
                        });
                    }
                }
                if let Some(&max_disc) = tp.max_disclosure.get(tool) {
                    if floor.disclosure > max_disc {
                        return Err(ToolCallRefusal::DisclosureAboveLimit {
                            tool: tool.into(),
                            max: max_disc,
                            visible: floor.disclosure,
                        });
                    }
                }
            } else if policy.irreversible_actions {
                let max = ProvenanceOrigin::OutsideSupplied;
                if floor.provenance > max {
                    return Err(ToolCallRefusal::ContentAboveLimit {
                        tool: tool.into(),
                        max,
                        visible: floor.provenance,
                    });
                }
            }
        }
        // Apply current policy (e.g. from tighten_policy) immediately, still evaluated
        // against the rendered visible label/floor so unrendered appends stay TOCTOU-free.
        self.layout
            .verify()
            .map_err(ToolCallRefusal::InvalidLayout)?;
        let rendered_vis = self.rendered_snapshot.layout.visible_label();
        let eff_vis = match &self.rendered_visible_floor {
            Some(floor) => rendered_vis.join(floor).normalized(),
            None => rendered_vis,
        };
        let eff_policy = &self.layout.policy;
        let offered_now = self
            .layout
            .zone0_tool_catalog()
            .iter()
            .any(|t| t.tool.name == tool);
        let max_now = match eff_policy.tool_limit(tool) {
            Some(max) if offered_now => max,
            _ => return Err(ToolCallRefusal::NotOffered { tool: tool.into() }),
        };
        let touches_web = self
            .rendered_snapshot
            .layout
            .server_tools()
            .iter()
            .chain(self.layout.server_tools().iter())
            .any(|s| s.touches_external_web());
        let vis_prov = if touches_web {
            eff_vis.provenance.max(ProvenanceOrigin::ExternalWeb)
        } else {
            eff_vis.provenance
        };
        if vis_prov > max_now {
            return Err(ToolCallRefusal::ContentAboveLimit {
                tool: tool.into(),
                max: max_now,
                visible: vis_prov,
            });
        }
        if let Some(max_disc) = eff_policy
            .tool_permissions
            .as_ref()
            .and_then(|p| p.max_disclosure.get(tool))
            .copied()
        {
            if eff_vis.disclosure > max_disc {
                return Err(ToolCallRefusal::DisclosureAboveLimit {
                    tool: tool.into(),
                    max: max_disc,
                    visible: eff_vis.disclosure,
                });
            }
        }
        Ok(())
    }

    /// Partitions all tool calls in `response` into `(authorized, refused)` against the
    /// last rendered layout snapshot (TOCTOU-free).
    pub fn authorized_tool_calls<'a>(
        &self,
        response: &'a ModelResponse,
    ) -> (
        Vec<crate::response::ToolCall<'a>>,
        Vec<(crate::response::ToolCall<'a>, ToolCallRefusal)>,
    ) {
        let mut authorized = Vec::new();
        let mut refused = Vec::new();
        for call in response.tool_calls() {
            match self.authorize_tool_call(call.tool_name) {
                Ok(()) => authorized.push(call),
                Err(err) => refused.push((call, err)),
            }
        }
        (authorized, refused)
    }

    /// Spawns a privilege-attenuated subagent input from the current layout.
    pub fn fork(&self, spec: &SubagentForkSpec) -> Result<L0ContextInput, CompileError> {
        fork_subagent(&self.layout, spec)
    }

    /// Erases content matching `key_ids` or `subjects` (transitively) from this session.
    pub fn erase(
        &mut self,
        key_ids: &BTreeSet<String>,
        subjects: &BTreeSet<String>,
    ) -> Result<LiveErasureReport, CompilePipelineError> {
        let (next, report) = self.layout.erase(key_ids, subjects, &self.oracle)?;
        let pre_floor = self.rendered_snapshot.layout.visible_label();
        let (erased_rendered, _) =
            self.rendered_snapshot
                .layout
                .erase(key_ids, subjects, &self.oracle)?;
        let mut merged_floor = match &self.rendered_visible_floor {
            Some(existing) => existing.join(&pre_floor).normalized(),
            None => pre_floor.normalized(),
        };
        // Strip erased key IDs and subjects from the floor label so erased identifiers
        // cannot persist in SessionSnapshot JSON.
        merged_floor
            .content_key_ids
            .retain(|k| !report.erased_keys.contains(k));
        match &mut merged_floor.encryption_scope {
            crate::l0::EncryptionScope::Subjects(ss) => {
                ss.retain(|s| !subjects.contains(s));
                if ss.is_empty() {
                    merged_floor.encryption_scope = crate::l0::EncryptionScope::Tenant;
                }
            }
            crate::l0::EncryptionScope::ExecutionAndSubjects(ss) => {
                ss.retain(|s| !subjects.contains(s));
                if ss.is_empty() {
                    merged_floor.encryption_scope = crate::l0::EncryptionScope::Execution;
                }
            }
            _ => {}
        }
        let mut response_context = ResponseContext::from_layout(&erased_rendered);
        response_context.join_label_floor(&merged_floor);
        self.layout = next;
        self.rendered_snapshot.layout = erased_rendered;
        self.rendered_visible_floor = Some(merged_floor);
        self.response_context = response_context;
        self.changed_since_request = true;
        Ok(report)
    }

    /// Monotonically tightens the session's policy and recompiles from the current layout.
    /// Rejects any attempt to loosen flags, drop caveats, or widen tool permissions.
    pub fn tighten_policy(&mut self, tighter: AttemptPolicy) -> Result<(), CompilePipelineError> {
        let cur = &self.layout.policy;
        if (cur.irreversible_actions && !tighter.irreversible_actions)
            || (cur.blind_evaluation && !tighter.blind_evaluation)
            || (cur.hired_delegation && !tighter.hired_delegation)
        {
            return Err(CompileError::InconsistentState(
                "tighten_policy cannot clear irreversible_actions, blind_evaluation, or hired_delegation".into(),
            )
            .into());
        }
        for c in &cur.disclosure_caveats {
            if !tighter.disclosure_caveats.contains(c) {
                return Err(CompileError::InconsistentState(format!(
                    "tighten_policy cannot remove caveat {c:?}"
                ))
                .into());
            }
        }
        if let Some(old_tp) = &cur.tool_permissions {
            let new_tp = tighter.tool_permissions.as_ref().ok_or_else(|| {
                CompileError::InconsistentState(
                    "tighten_policy cannot remove tool_permissions".into(),
                )
            })?;
            if old_tp.when_mixed == crate::permissions::MixedToolRule::RedactContent
                && new_tp.when_mixed == crate::permissions::MixedToolRule::RefuseCalls
            {
                return Err(CompileError::InconsistentState(
                    "tighten_policy cannot loosen MixedToolRule from RedactContent to RefuseCalls"
                        .into(),
                )
                .into());
            }
            for (tool, old_max) in &old_tp.max_provenance {
                let Some(new_max) = new_tp.max_provenance.get(tool) else {
                    return Err(CompileError::InconsistentState(format!(
                        "tighten_policy cannot remove max_provenance entry for tool '{tool}'"
                    ))
                    .into());
                };
                if new_max > old_max {
                    return Err(CompileError::InconsistentState(format!(
                        "tighten_policy cannot widen max_provenance for tool '{tool}'"
                    ))
                    .into());
                }
            }
            if old_tp.when_mixed == crate::permissions::MixedToolRule::RedactContent {
                if let Some(old_strictest) = old_tp.max_provenance.values().min() {
                    match new_tp.max_provenance.values().min() {
                        Some(new_strictest) if new_strictest <= old_strictest => {}
                        _ => {
                            return Err(CompileError::InconsistentState(
                                "tighten_policy cannot loosen strictest RedactContent max_provenance"
                                    .into(),
                            )
                            .into());
                        }
                    }
                }
            }
            for (tool, old_disc) in &old_tp.max_disclosure {
                let Some(new_disc) = new_tp.max_disclosure.get(tool) else {
                    return Err(CompileError::InconsistentState(format!(
                        "tighten_policy cannot remove max_disclosure entry for tool '{tool}'"
                    ))
                    .into());
                };
                if new_disc > old_disc {
                    return Err(CompileError::InconsistentState(format!(
                        "tighten_policy cannot widen max_disclosure for tool '{tool}'"
                    ))
                    .into());
                }
            }
        }
        let mut l0 = self.layout.to_l0_input()?;
        l0.policy = tighter;
        let res = compile(&l0, &self.oracle)?;
        self.layout = res.layout;
        self.l0_digest = res.receipt.l0_digest.clone();
        self.changed_since_request = true;
        Ok(())
    }

    /// Builds an independent audit manifest for `artifact` produced by the last rendered request.
    #[cfg(feature = "unstable-internals")]
    #[cfg_attr(docsrs, doc(cfg(feature = "unstable-internals")))]
    pub fn audit_manifest(&self, artifact: &L3WireArtifact) -> crate::audit::AuditManifest {
        let digest = self.l0_digest.clone().unwrap_or_else(|| {
            self.rendered_snapshot
                .layout
                .frozen_prefix_digest()
                .to_owned()
        });
        crate::audit::build_audit_manifest(digest, &self.rendered_snapshot.layout, artifact)
    }

    /// Starts building the turn that follows the last one, with its index and part IDs
    /// filled in. IDs of compacted parts that lineage still knows are not used again.
    /// Nothing changes until it is passed to [`Session::append`].
    pub fn next_turn(&self) -> TurnBuilder {
        TurnBuilder::new(self.layout.next_turn_index())
    }

    /// Adds a turn, state deltas or both, leaving Zones 0-4 as they were (see
    /// `l2::append_delta`). It does not render, because a conversation that ends with the
    /// model's own reply is not one to send: call [`Session::render`] when the model
    /// should answer next.
    ///
    /// The report lists deltas the policy left out. A turn the policy refuses is an error.
    pub fn append(
        &mut self,
        turn: impl Into<Option<TurnGroup>>,
        deltas: Vec<TailDeltaInput>,
    ) -> Result<KeptPrefixReport, CompilePipelineError> {
        let (next, report) = append_delta(&self.layout, turn.into(), deltas, &self.oracle)?;
        self.layout = next;
        self.changed_since_request = true;
        Ok(report)
    }

    /// Adds a turn built with [`TurnBuilder`] and atomically applies any lineage attached
    /// via [`TurnBuilder::read_from`] or [`TurnBuilder::derived_from`].
    pub fn append_turn(
        &mut self,
        turn: TurnBuilder,
    ) -> Result<(KeptPrefixReport, StaleReport), CompilePipelineError> {
        let (group, lineage) = turn.into_turn_and_lineage();
        let report = self.append(group, vec![])?;
        let stale = if lineage.is_empty() {
            StaleReport::default()
        } else {
            self.refresh_sources(&lineage)?
        };
        Ok((report, stale))
    }

    /// Parses the reply to the last request rendered, whole
    /// ([`ResponseContext::parse`]) or streamed ([`ResponseContext::stream`]). It stays
    /// tied to that request, so content appended since does not affect the reply's label.
    pub fn response_context(&self) -> &ResponseContext {
        &self.response_context
    }

    /// Adds the model's reply as a turn, with the output of every tool it called (see
    /// [`ModelResponse::into_turn`]). `response` must come from this session's
    /// [`Session::response_context`].
    ///
    /// Both are borrowed so that they are still there when the turn does not fit:
    /// [`Session::compact`], then append them again. Where the provider rejects reasoning
    /// whose earlier history changed (see [`crate::replay`]), a reply appended after such a
    /// change goes in without its reasoning.
    pub fn append_response(
        &mut self,
        response: &ModelResponse,
        outputs: &[ToolOutput],
    ) -> Result<KeptPrefixReport, CompilePipelineError> {
        self.append_response_with_deltas(response, outputs, vec![])
    }

    /// Like [`Session::append_response`], also appending Zone 5 tail deltas atomically.
    pub fn append_response_with_deltas(
        &mut self,
        response: &ModelResponse,
        outputs: &[ToolOutput],
        deltas: Vec<TailDeltaInput>,
    ) -> Result<KeptPrefixReport, CompilePipelineError> {
        let mut turn = response.clone().into_turn(outputs.to_vec())?;
        if self.changed_since_request
            && crate::replay::needs_unchanged_history(self.layout.target_model())
        {
            turn = without_reasoning(&turn).unwrap_or(turn);
        }
        self.append(turn, deltas)
    }

    /// Whether to compact before appending `incoming_tokens` more, and how (see
    /// [`compaction_advice`]). Pass `session.oracle().measure_turn(&turn)`, or an allowance
    /// for the next turn, then give the plan's `compact_count` to [`Session::compact`].
    pub fn compaction_advice(
        &self,
        settings: &CompactionSettings,
        incoming_tokens: u32,
    ) -> Result<CompactionAdvice, CompilePipelineError> {
        Ok(compaction_advice(
            &self.layout,
            settings,
            incoming_tokens,
            &self.oracle,
        )?)
    }

    /// Replaces the oldest `turn_count` turns with a summary you wrote, and adds or
    /// updates `facts` (see `l2::compact_turns_with_sources`).
    ///
    /// The summary inherits the labels of the turns it replaces. `other_sources` is the
    /// label of anything else its writer read; pass [`SecurityLabel::bottom`] when there
    /// was nothing else.
    pub fn compact(
        &mut self,
        turn_count: usize,
        summary_id: impl Into<String>,
        summary: impl Into<String>,
        other_sources: &SecurityLabel,
        facts: Vec<FactSegmentInput>,
    ) -> Result<(), CompilePipelineError> {
        self.layout = compact_turns_with_sources(
            &self.layout,
            turn_count,
            summary_id.into(),
            summary.into(),
            other_sources,
            facts,
            &self.oracle,
        )?;
        self.changed_since_request = true;
        Ok(())
    }

    /// Records source versions and dependencies, and drops or flags what is out of date
    /// now (see [`L2Layout::refresh_sources`]). The report lists what this call changed.
    pub fn refresh_sources(
        &mut self,
        update: &Lineage,
    ) -> Result<StaleReport, CompilePipelineError> {
        let (next, report) = self.layout.refresh_sources(update, &self.oracle)?;
        self.layout = next;
        self.changed_since_request |= report != StaleReport::default();
        Ok(report)
    }

    /// Lowers the current layout to a validated request that fits the budget, with a
    /// receipt that compares it to the previous one.
    pub fn render(&mut self) -> Result<(L3WireArtifact, StepReceipt), CompilePipelineError> {
        let artifact = compile_l2_to_l3_checked(&self.layout, &self.oracle)?;
        let receipt = self.step_receipt(&artifact)?;
        self.last_request = Some(receipt.cache.clone());
        self.response_context = ResponseContext::from_layout(&self.layout);
        self.rendered_snapshot = RenderedSnapshot {
            layout: self.layout.clone(),
        };
        self.rendered_visible_floor = None;
        self.changed_since_request = false;
        Ok((artifact, receipt))
    }

    /// Lowers the current layout as a validated Gemini explicit cached-content split.
    pub fn render_gemini_cached_split(
        &mut self,
        cached_content_name: &str,
        ttl_seconds: Option<u32>,
    ) -> Result<(GeminiCachedSplitArtifact, StepReceipt), CompilePipelineError> {
        let split = compile_l2_to_gemini_cached_split_checked(
            &self.layout,
            cached_content_name,
            ttl_seconds,
            &self.oracle,
        )?;
        let receipt = self.step_receipt(&split.generate_content_suffix)?;
        self.last_request = Some(receipt.cache.clone());
        self.response_context = ResponseContext::from_layout(&self.layout);
        self.rendered_snapshot = RenderedSnapshot {
            layout: self.layout.clone(),
        };
        self.rendered_visible_floor = None;
        self.changed_since_request = false;
        Ok((split, receipt))
    }

    fn step_receipt(&self, artifact: &L3WireArtifact) -> Result<StepReceipt, CompileError> {
        let layout = &self.layout;
        let target = layout.target_model();
        let history = layout.zone5_history_and_deltas();
        let cache = CacheFingerprint::of(layout)?;
        Ok(StepReceipt {
            provider: artifact.provider,
            model_id: target.model_id.clone(),
            tenant_id: layout.tenant_id().to_owned(),
            execution_id: layout.execution_id().to_owned(),
            policy_digest: layout.policy_digest().to_owned(),
            frozen_prefix_digest: layout.frozen_prefix_digest().to_owned(),
            whole_request_digest: artifact.whole_request_digest.clone(),
            attempt_taint: artifact.attempt_taint.clone(),
            turns: history.turn_count(),
            deltas: history.delta_count(),
            stale: layout.stale_report(),
            prefix_tokens: layout.prefix_tokens_used(),
            tail_tokens: layout.tail_tokens_used(),
            usable_input_budget: layout.usable_input_budget(),
            measured_wire_tokens: measure_artifact(artifact, &self.oracle),
            cache_breakpoints_used: artifact.cache_breakpoints_used,
            cache_plan: plan_cache(layout, &target.effective_capabilities())?,
            cache_change: self
                .last_request
                .as_ref()
                .map(|previous| explain_cache(previous, &cache)),
            cache,
            visible_label: Some(layout.visible_label()),
        })
    }
}

impl Session<FramingAwareOracle> {
    /// Restores a session from a [`SessionSnapshot`] and immediately applies its stored
    /// [`Calibration`] (clamped to `>= 1000` permille so short turns never under-scale).
    pub fn from_snapshot_calibrated(
        snapshot: SessionSnapshot,
        oracle: FramingAwareOracle,
    ) -> Result<Self, CompilePipelineError> {
        let mut session = Self::from_snapshot(snapshot, oracle)?;
        session.apply_calibration();
        Ok(session)
    }

    /// Applies the accumulated usage [`Calibration`] to this session's oracle without
    /// compound scaling across repeated calls. Clamped to a floor of `1000` permille so
    /// an optimistic single sample cannot under-scale budgets below the conservative baseline.
    pub fn apply_calibration(&mut self) {
        let base = self
            .base_oracle
            .get_or_insert_with(|| self.oracle.clone())
            .clone();
        let scale = self.calibration.permille().max(1_000);
        self.oracle = base.scaled(scale);
    }
}
