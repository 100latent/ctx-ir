//! An agent loop's context: compile once, append each turn, compact when it gets long,
//! and render the next request.
//!
//! [`Session`] holds the current [`L2Layout`] and the token oracle, and wraps
//! [`crate::compile`], [`append_delta`], [`compact_turns_with_sources`] and
//! [`compile_l2_to_l3_checked`]. It does no I/O: you send the request and append the reply.
//!
//! ```rust
//! use ctx_ir::{
//!     builder::ContextBuilder, l0::ProviderTarget, l1::FramingAwareOracle,
//!     response::ToolOutput, session::Session,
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
use crate::l0::{L0ContextInput, ProviderTarget, SecurityLabel, TurnGroup};
use crate::l1::{CompileError, MeasureOracle};
use crate::l2::{
    append_delta, compact_turns_with_sources, FactSegmentInput, KeptPrefixReport, L2Layout,
    TailDeltaInput,
};
use crate::l3::{compile_l2_to_l3_checked, measure_artifact, L3WireArtifact};
use crate::lineage::{Lineage, StaleReport};
use crate::receipt::{explain_cache, CacheExplanation, CacheFingerprint, CompilationReceipt};
use crate::response::{ModelResponse, ResponseContext, ToolOutput};
use crate::{compile, CompilePipelineError};
use serde::{Deserialize, Serialize};

/// The context of one agent loop. See the [module docs](self).
#[derive(Clone, Debug)]
pub struct Session<O> {
    layout: L2Layout,
    oracle: O,
    /// Fingerprint of the last request rendered, to explain the next one's cache use.
    last_request: Option<CacheFingerprint>,
    /// For the reply to the last request rendered.
    response_context: ResponseContext,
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
            changed_since_request: false,
            layout: result.layout,
            oracle,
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
            changed_since_request: false,
            layout,
            oracle,
            last_request: None,
        })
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

    /// Starts building the turn that follows the last one, with its index and part IDs
    /// filled in. IDs of compacted parts that lineage still knows are not used again.
    /// Nothing changes until it is passed to [`Session::append`].
    pub fn next_turn(&self) -> TurnBuilder {
        TurnBuilder::new(self.layout.next_turn_index())
    }

    /// Adds a turn, state deltas or both, leaving Zones 0-4 as they were (see
    /// [`append_delta`]). It does not render, because a conversation that ends with the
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
        let mut turn = response.clone().into_turn(outputs.to_vec())?;
        if self.changed_since_request
            && crate::replay::needs_unchanged_history(self.layout.target_model())
        {
            turn = without_reasoning(&turn).unwrap_or(turn);
        }
        self.append(turn, vec![])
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
    /// updates `facts` (see [`compact_turns_with_sources`]).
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
        self.changed_since_request = false;
        Ok((artifact, receipt))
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
        })
    }
}
