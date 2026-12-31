//! JSON facade over `ctx-ir`, shared by all the language bindings.
//!
//! [`handle`] takes one JSON request and returns one JSON response. It holds no state: a
//! layout leaves as an opaque JSON string ([`StoredLayoutJson`]) and is passed back to add the
//! next turn, and ctx-ir verifies it each time. The host languages only record what the
//! caller asked for; every default label, limit and check comes from the Rust
//! [`ContextBuilder`](ctx_ir::builder::ContextBuilder), so the bindings cannot drift from
//! the library.
//!
//! This crate uses only ctx-ir's stable interface (it does not turn on
//! `unstable-internals`), so building it also checks that the interface is enough.
//!
//! Unknown fields are errors everywhere. A misspelled `irreversible_actions` must not
//! silently turn redaction off.

mod reply;
mod spec;

use ctx_ir::{
    compaction::compaction_advice,
    import::ImportError,
    l0::{
        AuthorityTier, DisclosureScope, L0Error, ProviderTarget, SecurityLabel, TargetModelSpec,
        TurnGroup,
    },
    lineage::{Lineage, StaleItem, StaleReport},
    media::MediaError,
    permissions::ToolCallRefusal,
    receipt::{explain_cache, CacheFingerprint},
    response::{output_label, stream_deltas, ResponseError, StreamDelta},
    session::Session,
    stored,
    tokens::calibration_permille,
    CompileError, CompilePipelineError, FactSegmentInput, FramingAwareOracle, L3Error,
    SubagentForkSpec, WireRequest,
};
use reply::{OutputSpec, ReplyJson};
use serde::{Deserialize, Serialize};
use serde_json::{json, value::RawValue, Value};
use spec::{CompactionSettingsDto, ContextSpec, DeltaSpec, FactSpec, HistoryOp, LineageOp};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct BudgetShortfallJson {
    pub required_tokens: u32,
    pub usable_budget: u32,
}

/// A failure, with a stable `kind` that callers can branch on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BindingError {
    /// One of `request`, `input`, `import`, `policy`, `budget`, `compaction`, `state`,
    /// `lowering`, `tool_refused`, `stale`, `reply`, `incomplete_stream` or `provider`.
    pub kind: &'static str,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget_shortfall: Option<BudgetShortfallJson>,
}

impl BindingError {
    fn new(kind: &'static str, message: impl fmt::Display) -> Self {
        Self {
            kind,
            message: message.to_string(),
            detail: None,
            budget_shortfall: None,
        }
    }

    fn with_detail(kind: &'static str, message: impl fmt::Display, detail: String) -> Self {
        Self {
            kind,
            message: message.to_string(),
            detail: Some(detail),
            budget_shortfall: None,
        }
    }

    fn with_shortfall(
        kind: &'static str,
        message: impl fmt::Display,
        shortfall: ctx_ir::BudgetShortfall,
    ) -> Self {
        Self {
            kind,
            message: message.to_string(),
            detail: None,
            budget_shortfall: Some(BudgetShortfallJson {
                required_tokens: shortfall.required_tokens,
                usable_budget: shortfall.usable_budget,
            }),
        }
    }

    pub(crate) fn request(message: impl fmt::Display) -> Self {
        Self::new("request", message)
    }
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}

impl std::error::Error for BindingError {}

impl From<L0Error> for BindingError {
    fn from(e: L0Error) -> Self {
        Self::new("input", e)
    }
}

impl From<MediaError> for BindingError {
    fn from(e: MediaError) -> Self {
        Self::new("input", e)
    }
}

impl From<ImportError> for BindingError {
    fn from(e: ImportError) -> Self {
        Self::new("import", e)
    }
}

impl From<CompileError> for BindingError {
    fn from(e: CompileError) -> Self {
        if let Some(shortfall) = e.budget_shortfall() {
            return Self::with_shortfall("budget", e, shortfall);
        }
        let kind = match &e {
            CompileError::HeadroomExceedsWindow { .. } => "budget",
            CompileError::RequiredRefusedByPolicy { .. }
            | CompileError::AttemptRefusedByPolicy(_) => "policy",
            CompileError::StaleRequired { .. } => "stale",
            CompileError::CompactionError(_) => "compaction",
            CompileError::DeltaError(_) | CompileError::InconsistentState(_) => "state",
            // Not "budget": compacting or a larger budget does not help, a new cap does.
            CompileError::PinnedGroupOverCap { .. } => "input",
            _ => "input",
        };
        Self::new(kind, e)
    }
}

impl From<CompilePipelineError> for BindingError {
    fn from(e: CompilePipelineError) -> Self {
        match e {
            CompilePipelineError::Compile(e) => e.into(),
            CompilePipelineError::Response(e) => e.into(),
            _ if e.budget_shortfall().is_some() => {
                let shortfall = e.budget_shortfall().expect("checked");
                Self::with_shortfall("budget", e, shortfall)
            }
            CompilePipelineError::Lower(L3Error::InvalidGenerationBudget(_)) => {
                Self::new("budget", e)
            }
            _ => Self::new("lowering", e),
        }
    }
}

impl From<ResponseError> for BindingError {
    fn from(e: ResponseError) -> Self {
        let kind = match &e {
            ResponseError::Provider { .. } => "provider",
            ResponseError::IncompleteStream => "incomplete_stream",
            ResponseError::UnknownToolCall { .. }
            | ResponseError::MissingToolOutput { .. }
            | ResponseError::Invalid(_) => "input",
            _ => "reply",
        };
        Self::new(kind, e)
    }
}

#[derive(Deserialize)]
#[serde(tag = "call", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    /// Compile a whole context.
    Compile {
        context: Box<ContextSpec>,
        #[serde(default)]
        token_scale: Option<u32>,
    },
    /// Compile a raw `L0ContextInput` JSON object (e.g. returned by `fork_subagent`).
    CompileL0 {
        input: Box<Value>,
        #[serde(default)]
        token_scale: Option<u32>,
        #[serde(default)]
        disclosure: Option<DisclosureScope>,
    },
    /// Add turns, then state deltas, to a layout.
    Append {
        layout: String,
        #[serde(default)]
        ops: Vec<HistoryOp>,
        #[serde(default)]
        deltas: Vec<DeltaSpec>,
    },
    /// Replace the oldest turns with a summary.
    Compact {
        layout: String,
        turns: usize,
        summary_id: String,
        summary: String,
        /// Labels of whatever the summarizer read beyond the compacted turns.
        #[serde(default)]
        sources: Vec<Value>,
        #[serde(default)]
        facts: Vec<FactSpec>,
    },
    /// Read the model's reply to the request of this layout.
    ParseReply {
        layout: String,
        /// The response body, or everything a stream sent.
        body: String,
        #[serde(default)]
        stream: bool,
    },
    /// The provider a layout is for, which [`Request::StreamDeltas`] needs.
    Provider {
        layout: String,
    },
    /// The text to show from a piece of a stream. The host passes what is left after
    /// `consumed` bytes again with the next piece.
    StreamDeltas {
        provider: ProviderTarget,
        data: String,
    },
    /// Read a stored reply again.
    LoadReply {
        reply: String,
    },
    /// Add a parsed reply and the outputs of its tool calls, then turns and deltas.
    AppendReply {
        layout: String,
        reply: String,
        #[serde(default)]
        outputs: Vec<OutputSpec>,
        /// IDs of the items the reply is based on.
        #[serde(default)]
        derived_from: Vec<String>,
        #[serde(default)]
        ops: Vec<HistoryOp>,
        #[serde(default)]
        deltas: Vec<DeltaSpec>,
    },
    /// Record source versions, and drop or flag what is out of date.
    RefreshSources {
        layout: String,
        lineage: Vec<LineageOp>,
    },
    /// Lower a stored layout again.
    Lower {
        layout: String,
    },
    /// Ask whether a tool call the model made from this layout may run. A refusal is an
    /// error, so that a host that ignores the answer does not run the tool.
    AuthorizeToolCall {
        layout: String,
        tool: String,
    },
    /// The label of the model's reply to this layout, joined with `sources`.
    ReplyLabel {
        layout: String,
        #[serde(default)]
        sources: Vec<Value>,
    },
    /// Change the token scale a layout carries.
    SetTokenScale {
        layout: String,
        token_scale: u32,
    },
    ExplainCache {
        previous: Box<CacheFingerprint>,
        next: Box<CacheFingerprint>,
    },
    CalibrationPermille {
        estimated: u64,
        actual: u64,
    },
    /// Compute compaction advice before appending `incoming_tokens`.
    CompactionAdvice {
        layout: String,
        settings: CompactionSettingsDto,
        incoming_tokens: u32,
    },
    /// Spawn a privilege-attenuated child L0 input from `layout`.
    ForkSubagent {
        layout: String,
        child_execution_id: String,
        #[serde(default)]
        allow_narrowed_tools: bool,
        #[serde(default)]
        allowed_tool_names: Vec<String>,
        #[serde(default)]
        force_irreversible_actions: bool,
        #[serde(default)]
        force_blind_evaluation: bool,
        #[serde(default)]
        extra_caveats: Vec<Value>,
        #[serde(default)]
        handover_units: Vec<Value>,
        #[serde(default)]
        target_model_override: Option<Value>,
    },
    /// Fork a privilege-attenuated child session, optionally append history/deltas, and
    /// compile it while preserving the parent's `token_scale` and `disclosure`.
    ForkAndCompile {
        layout: String,
        child_execution_id: String,
        #[serde(default)]
        allow_narrowed_tools: bool,
        #[serde(default)]
        allowed_tool_names: Vec<String>,
        #[serde(default)]
        force_irreversible_actions: bool,
        #[serde(default)]
        force_blind_evaluation: bool,
        #[serde(default)]
        extra_caveats: Vec<Value>,
        #[serde(default)]
        handover_units: Vec<Value>,
        #[serde(default)]
        target_model_override: Option<Value>,
        #[serde(default)]
        ops: Vec<HistoryOp>,
        #[serde(default)]
        deltas: Vec<DeltaSpec>,
    },
    /// Monotonically tighten a layout's `AttemptPolicy` and re-render.
    TightenPolicy {
        layout: String,
        policy: Value,
    },
    /// Sign a stored layout JSON string using HMAC-SHA256 (HS256).
    SignLayout {
        layout: String,
        key_b64: String,
        #[serde(default)]
        key_id: Option<String>,
    },
    /// Verify an HMAC-SHA256 signed layout envelope and return the inner layout string.
    VerifySignedLayout {
        envelope: String,
        key_b64: String,
    },
    /// Lower a Gemini layout as an explicit cachedContent split.
    GeminiCachedSplit {
        layout: String,
        cached_content_name: String,
        #[serde(default)]
        ttl_seconds: Option<u32>,
    },
    /// Estimate the tokens for candidate history ops against `layout`'s oracle.
    MeasureTurn {
        layout: String,
        ops: Vec<HistoryOp>,
    },
    /// Transitive erasure of matching key IDs / subjects from `layout`.
    Erase {
        layout: String,
        #[serde(default)]
        key_ids: std::collections::BTreeSet<String>,
        #[serde(default)]
        subjects: std::collections::BTreeSet<String>,
    },
}

/// Outer version of [`StoredLayoutJson`].
const WRAPPER_VERSION: u32 = 1;

fn default_wrapper_version() -> u32 {
    WRAPPER_VERSION
}

#[derive(Deserialize)]
struct StoredLayoutVersionHeader {
    #[serde(default = "default_wrapper_version")]
    version: u32,
}

/// The JSON form of [`Stored`].
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredLayoutJson {
    #[serde(default = "default_wrapper_version")]
    version: u32,
    /// Written and read by [`ctx_ir::stored`], which versions it.
    saved: Box<RawValue>,
    token_scale: Option<u32>,
    disclosure: Option<DisclosureScope>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_request: Option<CacheFingerprint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rendered_layout: Option<Box<RawValue>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rendered_visible_floor: Option<SecurityLabel>,
    #[serde(default)]
    changed_since_request: bool,
}

fn binding_hmac_input(alg: &str, version: u32, kid: Option<&str>, payload: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + alg.len() + 48);
    out.extend_from_slice(b"ctx-ir-binding-hmac-v2\0");
    out.extend_from_slice(&(alg.len() as u64).to_be_bytes());
    out.extend_from_slice(alg.as_bytes());
    out.extend_from_slice(&version.to_be_bytes());
    match kid {
        Some(k) => {
            out.push(1);
            out.extend_from_slice(&(k.len() as u64).to_be_bytes());
            out.extend_from_slice(k.as_bytes());
        }
        None => out.push(0),
    }
    out.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    out.extend_from_slice(payload.as_bytes());
    out
}

/// A session with the caller's settings that later calls need and `L2Layout` does not hold.
struct Stored {
    session: Session<FramingAwareOracle>,
    /// Correction to token estimates, in thousandths.
    token_scale: Option<u32>,
    /// Disclosure tier of content added without an explicit label.
    disclosure: Option<DisclosureScope>,
    last_request: Option<CacheFingerprint>,
}

impl Stored {
    fn parse(text: &str) -> Result<Self, BindingError> {
        let state = |e: &dyn fmt::Display| BindingError::new("state", e);
        // Check outer wrapper version BEFORE strict `deny_unknown_fields` deserialization
        // so future wrapper versions report a clear unsupported-version error.
        let header: StoredLayoutVersionHeader =
            serde_json::from_str(text).map_err(|e| state(&format!("not a ctx-ir layout: {e}")))?;
        if header.version != WRAPPER_VERSION {
            return Err(state(&format!(
                "unsupported layout wrapper version {} (this release reads {WRAPPER_VERSION})",
                header.version
            )));
        }
        let json: StoredLayoutJson =
            serde_json::from_str(text).map_err(|e| state(&format!("not a ctx-ir layout: {e}")))?;
        let layout = stored::from_json(json.saved.get()).map_err(|e| state(&e))?;
        let oracle = oracle(layout.target_model(), json.token_scale)?;
        let mut snap = stored::SessionSnapshot::new(layout);
        snap.last_request = json.last_request.clone();
        snap.changed_since_request = json.changed_since_request;
        snap.rendered_visible_floor = json.rendered_visible_floor;
        if let Some(rendered) = json.rendered_layout {
            snap.rendered_layout = Some(stored::from_json(rendered.get()).map_err(|e| state(&e))?);
        }
        Ok(Self {
            session: Session::from_snapshot(snap, oracle)?,
            token_scale: json.token_scale,
            disclosure: json.disclosure,
            last_request: json.last_request,
        })
    }

    fn to_text(&self) -> Result<String, BindingError> {
        let state = |e: &dyn fmt::Display| BindingError::new("state", e);
        let snap = self.session.snapshot();
        let saved = stored::to_json(&snap.layout).map_err(|e| state(&e))?;
        let rendered_layout = match snap.rendered_layout {
            Some(ref r) => {
                let s = stored::to_json(r).map_err(|e| state(&e))?;
                Some(RawValue::from_string(s).map_err(|e| state(&e))?)
            }
            None => None,
        };
        to_json(&StoredLayoutJson {
            version: WRAPPER_VERSION,
            saved: RawValue::from_string(saved).map_err(|e| state(&e))?,
            token_scale: self.token_scale,
            disclosure: self.disclosure,
            last_request: self.last_request.clone(),
            rendered_layout,
            rendered_visible_floor: snap.rendered_visible_floor,
            changed_since_request: snap.changed_since_request,
        })
    }

    fn render(mut self, step: Step) -> Result<String, BindingError> {
        let (artifact, receipt) = self.session.render()?;
        self.last_request = Some(receipt.cache.clone());
        self.compiled(
            artifact.into_request(),
            receipt.measured_wire_tokens,
            &receipt.cache,
            &receipt,
            step,
        )
    }

    fn append_turn(&mut self, turn: TurnGroup, step: &mut Step) -> Result<(), BindingError> {
        step.part_ids
            .extend(turn.parts.iter().map(|p| p.id.clone()));
        self.session.append(turn, Vec::new())?;
        Ok(())
    }

    /// Adds turns and deltas, and records `lineage` together with that of the turns.
    fn append(
        &mut self,
        ops: Vec<HistoryOp>,
        deltas: Vec<DeltaSpec>,
        mut lineage: Lineage,
        step: &mut Step,
    ) -> Result<(), BindingError> {
        let first_index = self.session.next_turn().build().turn_index;
        let (turns, sources) = spec::turns(ops, first_index, self.disclosure)?;
        lineage = lineage.merge(sources);
        for turn in turns {
            self.append_turn(turn, step)?;
        }
        if !deltas.is_empty() {
            let deltas = deltas
                .into_iter()
                .map(DeltaSpec::into_input)
                .collect::<Result<Vec<_>, _>>()?;
            step.omitted_deltas = self.session.append(None, deltas)?.omitted_deltas;
        }
        if !lineage.is_empty() {
            step.stale = self.session.refresh_sources(&lineage)?;
        }
        Ok(())
    }

    fn compiled<R: Serialize>(
        &self,
        request: WireRequest,
        measured_tokens: u32,
        cache: &CacheFingerprint,
        receipt: &R,
        step: Step,
    ) -> Result<String, BindingError> {
        to_json(&Compiled {
            body: String::from_utf8(request.body).map_err(|e| BindingError::new("lowering", e))?,
            digest: request.digest,
            measured_tokens,
            layout: self.to_text()?,
            cache,
            receipt,
            omitted_deltas: step.omitted_deltas,
            part_ids: step.part_ids,
            stale: StaleJson {
                dropped: step.stale.dropped,
                flagged: step.stale.flagged,
                current_again: step.stale.current_again,
            },
        })
    }
}

/// What one call changed.
#[derive(Default)]
struct Step {
    omitted_deltas: Vec<String>,
    part_ids: Vec<String>,
    stale: StaleReport,
}

/// [`StaleReport`] with every list present, so hosts need no defaults.
#[derive(Serialize)]
struct StaleJson {
    dropped: Vec<StaleItem>,
    flagged: Vec<StaleItem>,
    current_again: Vec<String>,
}

/// [`stream_deltas`] for a host.
#[derive(Serialize)]
struct DeltasJson {
    deltas: Vec<DeltaJson>,
    tool_deltas: Vec<ToolDeltaJson>,
    /// Bytes of UTF-8 used.
    consumed: usize,
}

#[derive(Serialize)]
struct DeltaJson {
    /// `text` or `reasoning`.
    kind: &'static str,
    text: String,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum ToolDeltaJson {
    ToolCallStart { id: String, name: String },
    ToolCallArguments { id: String, arguments_delta: String },
}

/// A provider request and what is needed to continue from it.
#[derive(Serialize)]
struct Compiled<'a, R> {
    /// The exact request body. Hosts must send it as is, not re-serialize it.
    body: String,
    digest: String,
    measured_tokens: u32,
    /// [`StoredLayoutJson`], kept as a string so no host JSON parser rewrites its numbers.
    layout: String,
    cache: &'a CacheFingerprint,
    /// `CompilationReceipt` from a full compile, `StepReceipt` from every other call.
    receipt: &'a R,
    omitted_deltas: Vec<String>,
    /// IDs of the history parts this call added, for naming them in lineage.
    part_ids: Vec<String>,
    /// What this call dropped or flagged as out of date.
    stale: StaleJson,
}

/// Runs one JSON request and returns the JSON response.
pub fn handle(request: &str) -> Result<String, BindingError> {
    let request: Request = serde_json::from_str(request).map_err(BindingError::request)?;
    match request {
        Request::Compile {
            context,
            token_scale,
        } => {
            let disclosure = context.disclosure;
            let input = context.into_input()?;
            let oracle = oracle(&input.target_model, token_scale)?;
            let (session, artifact, receipt) = Session::start(&input, oracle)?;
            let step = Step {
                part_ids: input
                    .history
                    .iter()
                    .flat_map(|t| t.parts.iter().map(|p| p.id.clone()))
                    .collect(),
                stale: receipt.stale.clone(),
                ..Step::default()
            };
            let stored = Stored {
                session,
                token_scale,
                disclosure,
                last_request: Some(receipt.cache.clone()),
            };
            stored.compiled(
                artifact.into_request(),
                receipt.measured_wire_tokens,
                &receipt.cache,
                &receipt,
                step,
            )
        }
        Request::CompileL0 {
            input,
            token_scale,
            disclosure,
        } => {
            let input: ctx_ir::l0::L0ContextInput =
                serde_json::from_value(*input).map_err(BindingError::request)?;
            let oracle = oracle(&input.target_model, token_scale)?;
            let (session, artifact, receipt) = Session::start(&input, oracle)?;
            let step = Step {
                part_ids: input
                    .history
                    .iter()
                    .flat_map(|t| t.parts.iter().map(|p| p.id.clone()))
                    .collect(),
                stale: receipt.stale.clone(),
                ..Step::default()
            };
            let stored = Stored {
                session,
                token_scale,
                disclosure,
                last_request: Some(receipt.cache.clone()),
            };
            stored.compiled(
                artifact.into_request(),
                receipt.measured_wire_tokens,
                &receipt.cache,
                &receipt,
                step,
            )
        }
        Request::Append {
            layout,
            ops,
            deltas,
        } => {
            if ops.is_empty() && deltas.is_empty() {
                return Err(BindingError::request("nothing to append"));
            }
            let mut stored = Stored::parse(&layout)?;
            let first_index = stored.session.next_turn().build().turn_index;
            let (turns, sources) = spec::turns(ops, first_index, stored.disclosure)?;
            if turns.is_empty() && deltas.is_empty() {
                return Err(BindingError::request("nothing to append"));
            }
            let mut step = Step::default();
            for turn in turns {
                stored.append_turn(turn, &mut step)?;
            }
            if !deltas.is_empty() {
                let deltas = deltas
                    .into_iter()
                    .map(DeltaSpec::into_input)
                    .collect::<Result<Vec<_>, _>>()?;
                step.omitted_deltas = stored.session.append(None, deltas)?.omitted_deltas;
            }
            if !sources.is_empty() {
                step.stale = stored.session.refresh_sources(&sources)?;
            }
            stored.render(step)
        }
        Request::Compact {
            layout,
            turns,
            summary_id,
            summary,
            sources,
            facts,
        } => {
            let mut stored = Stored::parse(&layout)?;
            let read = join_labels(SecurityLabel::bottom(), sources)?;
            let facts = facts
                .into_iter()
                .map(|f| fact_segment(f, stored.disclosure))
                .collect();
            stored
                .session
                .compact(turns, summary_id, summary, &read, facts)?;
            stored.render(Step::default())
        }
        Request::ParseReply {
            layout,
            body,
            stream,
        } => to_json(&ReplyJson::parse(
            &Stored::parse(&layout)?.session,
            &body,
            stream,
        )?),
        Request::Provider { layout } => to_json(
            &Stored::parse(&layout)?
                .session
                .layout()
                .target_model()
                .provider,
        ),
        Request::StreamDeltas { provider, data } => {
            let decoded = stream_deltas(provider, data.as_bytes())?;
            let mut deltas = Vec::new();
            let mut tool_deltas = Vec::new();
            for delta in decoded.deltas {
                match delta {
                    StreamDelta::Text(text) if !text.is_empty() => {
                        deltas.push(DeltaJson { kind: "text", text });
                    }
                    StreamDelta::Reasoning(text) if !text.is_empty() => {
                        deltas.push(DeltaJson {
                            kind: "reasoning",
                            text,
                        });
                    }
                    StreamDelta::ToolCallStart { id, name, .. } => {
                        tool_deltas.push(ToolDeltaJson::ToolCallStart { id, name });
                    }
                    StreamDelta::ToolCallArguments {
                        id,
                        arguments_delta,
                        ..
                    } => {
                        tool_deltas.push(ToolDeltaJson::ToolCallArguments {
                            id,
                            arguments_delta,
                        });
                    }
                    _ => {}
                }
            }
            to_json(&DeltasJson {
                deltas,
                tool_deltas,
                consumed: decoded.consumed,
            })
        }
        Request::LoadReply { reply } => to_json(&ReplyJson::load(&reply)?),
        Request::AppendReply {
            layout,
            reply,
            outputs,
            derived_from,
            ops,
            deltas,
        } => {
            let mut stored = Stored::parse(&layout)?;
            let mut step = Step::default();
            let (turn, lineage) = reply::into_turn(
                &reply,
                stored.session.layout(),
                outputs,
                derived_from,
                stored.disclosure,
            )?;
            stored.append_turn(turn, &mut step)?;
            stored.append(ops, deltas, lineage, &mut step)?;
            stored.render(step)
        }
        Request::RefreshSources { layout, lineage } => {
            let mut stored = Stored::parse(&layout)?;
            let step = Step {
                stale: stored.session.refresh_sources(&spec::lineage(lineage))?,
                ..Step::default()
            };
            stored.render(step)
        }
        Request::Lower { layout } => Stored::parse(&layout)?.render(Step::default()),
        Request::AuthorizeToolCall { layout, tool } => {
            match Stored::parse(&layout)?.session.authorize_tool_call(&tool) {
                Ok(()) => to_json(&()),
                Err(ToolCallRefusal::InvalidLayout(e)) => Err(BindingError::new("state", e)),
                Err(refusal) => Err(BindingError::with_detail(
                    "tool_refused",
                    &refusal,
                    format!("{refusal:?}"),
                )),
            }
        }
        Request::ReplyLabel { layout, sources } => {
            let label = output_label(Stored::parse(&layout)?.session.layout());
            to_json(&join_labels(label, sources)?)
        }
        Request::SetTokenScale {
            layout,
            token_scale,
        } => {
            let mut stored = Stored::parse(&layout)?;
            oracle(stored.session.layout().target_model(), Some(token_scale))?; // checks it
            stored.token_scale = Some(token_scale);
            to_json(&stored.to_text()?)
        }
        Request::ExplainCache { previous, next } => {
            let explanation = explain_cache(&previous, &next);
            to_json(&json!({
                "prefix_preserved": explanation.prefix_preserved(),
                "summary": explanation.summary(),
                "unchanged_prefix_zones": explanation.unchanged_prefix_zones,
                "unchanged_history_entries": explanation.unchanged_history_entries,
                "appended_history_entries": explanation.appended_history_entries,
                "first_break": explanation.first_break,
            }))
        }
        Request::CalibrationPermille { estimated, actual } => {
            to_json(&calibration_permille(estimated, actual))
        }
        Request::CompactionAdvice {
            layout,
            settings,
            incoming_tokens,
        } => {
            let stored = Stored::parse(&layout)?;
            let settings = settings.into();
            let advice = compaction_advice(
                stored.session.layout(),
                &settings,
                incoming_tokens,
                stored.session.oracle(),
            )?;
            to_json(&advice)
        }
        Request::ForkSubagent {
            layout,
            child_execution_id,
            allow_narrowed_tools,
            allowed_tool_names,
            force_irreversible_actions,
            force_blind_evaluation,
            extra_caveats,
            handover_units,
            target_model_override,
        } => {
            let stored = Stored::parse(&layout)?;
            let spec = build_fork_spec(
                child_execution_id,
                allow_narrowed_tools,
                allowed_tool_names,
                force_irreversible_actions,
                force_blind_evaluation,
                extra_caveats,
                handover_units,
                target_model_override,
            )?;
            let child = stored.session.fork(&spec)?;
            to_json(&child)
        }
        Request::ForkAndCompile {
            layout,
            child_execution_id,
            allow_narrowed_tools,
            allowed_tool_names,
            force_irreversible_actions,
            force_blind_evaluation,
            extra_caveats,
            handover_units,
            target_model_override,
            ops,
            deltas,
        } => {
            let parent = Stored::parse(&layout)?;
            let spec = build_fork_spec(
                child_execution_id,
                allow_narrowed_tools,
                allowed_tool_names,
                force_irreversible_actions,
                force_blind_evaluation,
                extra_caveats,
                handover_units,
                target_model_override,
            )?;
            let mut child_input = parent.session.fork(&spec)?;
            if !ops.is_empty() {
                let first_index = child_input
                    .history
                    .iter()
                    .map(|t| t.turn_index + 1)
                    .max()
                    .unwrap_or(0);
                let (turns, sources) = spec::turns(ops, first_index, parent.disclosure)?;
                child_input.history.extend(turns);
                if !sources.is_empty() {
                    child_input.lineage = child_input.lineage.merge(sources);
                }
            }
            let child_oracle = oracle(&child_input.target_model, parent.token_scale)?;
            let (child_session, artifact, receipt) = Session::start(&child_input, child_oracle)?;
            let mut step = Step {
                part_ids: child_input
                    .history
                    .iter()
                    .flat_map(|t| t.parts.iter().map(|p| p.id.clone()))
                    .collect(),
                stale: receipt.stale.clone(),
                ..Step::default()
            };
            let mut child = Stored {
                session: child_session,
                token_scale: parent.token_scale,
                disclosure: parent.disclosure,
                last_request: Some(receipt.cache.clone()),
            };
            if deltas.is_empty() {
                child.compiled(
                    artifact.into_request(),
                    receipt.measured_wire_tokens,
                    &receipt.cache,
                    &receipt,
                    step,
                )
            } else {
                child.append(Vec::new(), deltas, Lineage::new(), &mut step)?;
                child.render(step)
            }
        }
        Request::TightenPolicy { layout, policy } => {
            let mut stored = Stored::parse(&layout)?;
            let base = stored.session.layout().to_l0_input()?.policy;
            let tighter = overlay(base, policy, "policy")?;
            stored.session.tighten_policy(tighter)?;
            stored.render(Step::default())
        }
        Request::SignLayout {
            layout,
            key_b64,
            key_id,
        } => {
            let key = ctx_ir::media::base64_decode(&key_b64).map_err(BindingError::request)?;
            let version = WRAPPER_VERSION;
            let signing_input = binding_hmac_input("HS256", version, key_id.as_deref(), &layout);
            let signature = stored::hmac_sha256_hex(&key, &signing_input);
            to_json(&json!({
                "version": version,
                "alg": "HS256",
                "kid": key_id,
                "payload": layout,
                "signature": signature,
            }))
        }
        Request::VerifySignedLayout { envelope, key_b64 } => {
            #[derive(Deserialize)]
            struct Env {
                version: u32,
                alg: String,
                #[serde(default)]
                kid: Option<String>,
                payload: String,
                signature: String,
            }
            let env: Env = serde_json::from_str(&envelope)
                .map_err(|e| BindingError::new("state", format!("invalid signed envelope: {e}")))?;
            if env.alg != "HS256" {
                return Err(BindingError::new(
                    "state",
                    "unsupported signature algorithm",
                ));
            }
            let key = ctx_ir::media::base64_decode(&key_b64).map_err(BindingError::request)?;
            let signing_input =
                binding_hmac_input(&env.alg, env.version, env.kid.as_deref(), &env.payload);
            if !stored::verify_hmac_sha256_hex(&key, &signing_input, &env.signature) {
                return Err(BindingError::new("state", "invalid layout signature"));
            }
            if env.version != WRAPPER_VERSION {
                return Err(BindingError::new(
                    "state",
                    format!(
                        "unsupported signed envelope version {} (this release reads {WRAPPER_VERSION})",
                        env.version
                    ),
                ));
            }
            // Validate inner layout parses cleanly.
            let _ = Stored::parse(&env.payload)?;
            to_json(&env.payload)
        }
        Request::GeminiCachedSplit {
            layout,
            cached_content_name,
            ttl_seconds,
        } => {
            let mut stored = Stored::parse(&layout)?;
            let (split, receipt) = stored
                .session
                .render_gemini_cached_split(&cached_content_name, ttl_seconds)?;
            stored.last_request = Some(receipt.cache.clone());
            to_json(&json!({
                "create_cached_content": String::from_utf8(split.create_cached_content.wire_body)
                    .map_err(|e| BindingError::new("lowering", e))?,
                "generate_content_suffix": String::from_utf8(split.generate_content_suffix.wire_body)
                    .map_err(|e| BindingError::new("lowering", e))?,
                "cached_prefix_digest": split.cached_prefix_digest,
                "layout": stored.to_text()?,
                "receipt": receipt,
            }))
        }
        Request::MeasureTurn { layout, ops } => {
            use ctx_ir::MeasureOracle;
            let stored = Stored::parse(&layout)?;
            let first_index = stored.session.next_turn().build().turn_index;
            let (turns, _) = spec::turns(ops, first_index, stored.disclosure)?;
            let tokens: u32 = turns
                .iter()
                .map(|t| stored.session.oracle().measure_turn(t))
                .fold(0u32, u32::saturating_add);
            to_json(&json!({ "tokens": tokens }))
        }
        Request::Erase {
            layout,
            key_ids,
            subjects,
        } => {
            let mut stored = Stored::parse(&layout)?;
            let report = stored.session.erase(&key_ids, &subjects)?;
            to_json(&json!({
                "layout": stored.to_text()?,
                "report": report,
            }))
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_fork_spec(
    child_execution_id: String,
    allow_narrowed_tools: bool,
    allowed_tool_names: Vec<String>,
    force_irreversible_actions: bool,
    force_blind_evaluation: bool,
    extra_caveats: Vec<Value>,
    handover_units: Vec<Value>,
    target_model_override: Option<Value>,
) -> Result<SubagentForkSpec, BindingError> {
    let mut spec = SubagentForkSpec::new(child_execution_id);
    spec.allow_narrowed_tools = allow_narrowed_tools;
    spec.allowed_tool_names = allowed_tool_names;
    spec.force_irreversible_actions = force_irreversible_actions;
    spec.force_blind_evaluation = force_blind_evaluation;
    spec.extra_caveats = extra_caveats
        .into_iter()
        .map(|v| serde_json::from_value::<ctx_ir::l0::Caveat>(v).map_err(BindingError::request))
        .collect::<Result<Vec<_>, _>>()?;
    spec.handover_units = handover_units
        .into_iter()
        .map(|v| serde_json::from_value::<ctx_ir::l0::SourceUnit>(v).map_err(BindingError::request))
        .collect::<Result<Vec<_>, _>>()?;
    spec.target_model_override = target_model_override
        .map(|v| {
            serde_json::from_value::<ctx_ir::l0::TargetModelSpec>(v).map_err(BindingError::request)
        })
        .transpose()?;
    Ok(spec)
}

/// Serializes a [`BindingError`] as JSON for hosts that cannot pass structured tuples directly.
pub fn error_to_json(error: &BindingError) -> String {
    serde_json::to_string(error).unwrap_or_else(|_| {
        format!(
            r#"{{"kind":"{}","message":"internal serialization error"}}"#,
            error.kind
        )
    })
}

/// Like [`handle`], for hosts without native exceptions: `{"ok": ..}` or `{"error": ..}`.
pub fn handle_enveloped(request: &str) -> String {
    match handle(request) {
        Ok(response) => format!("{{\"ok\":{response}}}"),
        Err(e) => json!({ "error": e }).to_string(),
    }
}

fn oracle(
    target: &TargetModelSpec,
    token_scale: Option<u32>,
) -> Result<FramingAwareOracle, BindingError> {
    let oracle = FramingAwareOracle::for_target(target);
    match token_scale {
        None => Ok(oracle),
        // Zero would count every request as free and disable the budget.
        Some(0) => Err(BindingError::request("token_scale must be at least 1")),
        Some(permille) => Ok(oracle.scaled(permille)),
    }
}

fn join_labels(base: SecurityLabel, labels: Vec<Value>) -> Result<SecurityLabel, BindingError> {
    labels
        .into_iter()
        .try_fold(base, |acc, spec| Ok(acc.join(&spec::label(spec)?)))
}

fn fact_segment(fact: FactSpec, disclosure: Option<DisclosureScope>) -> FactSegmentInput {
    let mut label = SecurityLabel::trusted(AuthorityTier::AuthoritativeFact);
    if let Some(scope) = disclosure {
        label.disclosure = scope;
    }
    let mut segment = FactSegmentInput::new(fact.into_block(), label);
    // A fact the caller asked to keep is refused loudly rather than left out.
    segment.required = true;
    segment
}

fn to_json<T: Serialize>(value: &T) -> Result<String, BindingError> {
    serde_json::to_string(value).map_err(|e| BindingError::new("lowering", e))
}

/// Applies `overrides` to the JSON form of `base`, refusing keys `base` does not have.
pub(crate) fn overlay<T>(base: T, overrides: Value, what: &str) -> Result<T, BindingError>
where
    T: Serialize + serde::de::DeserializeOwned,
{
    let Value::Object(overrides) = overrides else {
        return Err(BindingError::request(format!("{what} must be an object")));
    };
    let mut merged = serde_json::to_value(base).map_err(BindingError::request)?;
    for (key, value) in overrides {
        match merged.get_mut(&key) {
            Some(slot) => *slot = value,
            None => {
                return Err(BindingError::request(format!(
                    "{what} has no field `{key}`"
                )))
            }
        }
    }
    serde_json::from_value(merged).map_err(|e| BindingError::request(format!("{what}: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bindings_core_adoption_readiness_fixes() {
        let req = json!({
            "call": "compile",
            "context": {
                "provider": "Anthropic",
                "model": "claude-sonnet-5-5",
                "stream": true,
                "units": [
                    { "op": "system", "id": "sys", "text": "Be concise." }
                ],
                "history": [
                    { "op": "user", "text": "Hello" }
                ]
            }
        });
        let compiled: Value = serde_json::from_str(&handle(&req.to_string()).unwrap()).unwrap();
        let body: Value = serde_json::from_str(compiled["body"].as_str().unwrap()).unwrap();
        assert_eq!(body["stream"], true);
        let layout = compiled["layout"].as_str().unwrap();

        // Append -> StepReceipt.cache_change must now be populated (not null!).
        let appended_req = json!({
            "call": "append",
            "layout": layout,
            "ops": [{ "op": "user", "text": "Follow up" }]
        });
        let appended: Value =
            serde_json::from_str(&handle(&appended_req.to_string()).unwrap()).unwrap();
        assert!(!appended["receipt"]["cache_change"].is_null());
        assert!(appended["receipt"]["cache_change"]["first_break"].is_null());

        // max_disclosure without tool_permissions must fail closed.
        let bad_disc = json!({
            "call": "compile",
            "context": {
                "provider": "Anthropic",
                "model": "claude-sonnet-5-5",
                "max_disclosure": { "search": "Public" },
                "history": [{ "op": "user", "text": "Hi" }]
            }
        });
        assert_eq!(handle(&bad_disc.to_string()).unwrap_err().kind, "request");

        // budget_shortfall must be populated on budget errors.
        let over_budget = json!({
            "call": "compile",
            "context": {
                "provider": "Anthropic",
                "model": "claude-sonnet-5-5",
                "context_window": 5_000,
                "max_output_tokens": 4_900,
                "history": [{ "op": "user", "text": "Hi" }]
            }
        });
        let err = handle(&over_budget.to_string()).unwrap_err();
        assert_eq!(err.kind, "budget");
        assert!(err.budget_shortfall.is_some());

        // ForkSubagent accepts structured Caveat objects + CompileL0 runs the child.
        let fork_req = json!({
            "call": "fork_subagent",
            "layout": layout,
            "child_execution_id": "child-1",
            "extra_caveats": ["NoExternalContent", { "MaxDisclosure": "Internal" }]
        });
        let mut child_l0: Value =
            serde_json::from_str(&handle(&fork_req.to_string()).unwrap()).unwrap();
        child_l0["history"] = json!([{
            "turn_index": 0,
            "aggregated_label": {
                "authority": "UserInput",
                "disclosure": "Internal",
                "provenance": "SenderSupplied",
                "content_key_ids": [],
                "encryption_scope": "Tenant"
            },
            "parts": [{
                "id": "u0",
                "role": "UserText",
                "label": {
                    "authority": "UserInput",
                    "disclosure": "Internal",
                    "provenance": "SenderSupplied",
                    "content_key_ids": [],
                    "encryption_scope": "Tenant"
                },
                "atom": { "Text": "Child task" }
            }]
        }]);
        let child_compile = json!({ "call": "compile_l0", "input": child_l0 });
        let child_res: Value =
            serde_json::from_str(&handle(&child_compile.to_string()).unwrap()).unwrap();
        assert!(child_res["body"].as_str().unwrap().contains("Child task"));

        // TightenPolicy monotonically enables irreversible_actions.
        let tighten = json!({
            "call": "tighten_policy",
            "layout": layout,
            "policy": { "irreversible_actions": true }
        });
        assert!(handle(&tighten.to_string()).is_ok());

        // SignLayout / VerifySignedLayout round-trip with HS256.
        let key_b64 = "c3VwZXItc2VjcmV0LWtleQ==";
        let sign_req = json!({
            "call": "sign_layout",
            "layout": layout,
            "key_b64": key_b64,
            "key_id": "k1"
        });
        let envelope = handle(&sign_req.to_string()).unwrap();
        let verify_req = json!({
            "call": "verify_signed_layout",
            "envelope": envelope,
            "key_b64": key_b64
        });
        let verified: String =
            serde_json::from_str(&handle(&verify_req.to_string()).unwrap()).unwrap();
        assert_eq!(verified, layout);

        // Wrong key fails verification.
        let bad_verify = json!({
            "call": "verify_signed_layout",
            "envelope": envelope,
            "key_b64": "d3Jvbmcta2V5"
        });
        assert_eq!(handle(&bad_verify.to_string()).unwrap_err().kind, "state");

        // ReplyJson surfaces citations and server_tool_exchanges.
        let parse_req = json!({
            "call": "parse_reply",
            "layout": layout,
            "body": json!({
                "type": "message",
                "role": "assistant",
                "content": [{
                    "type": "text",
                    "text": "Cited fact.",
                    "citations": [{
                        "type": "web_search_result_location",
                        "url": "https://example.com",
                        "title": "Ex",
                        "cited_text": "Cited fact."
                    }]
                }],
                "stop_reason": "end_turn"
            }).to_string()
        });
        let parsed: Value = serde_json::from_str(&handle(&parse_req.to_string()).unwrap()).unwrap();
        assert_eq!(parsed["citations"].as_array().unwrap().len(), 1);
    }
}
