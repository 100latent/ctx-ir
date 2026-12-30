//! Provider replies back into L0: whole response bodies and streams.
//!
//! [`ResponseContext`] is taken from the [`L2Layout`] a request was lowered from. It turns
//! the provider's reply into a [`ModelResponse`]: the assistant's text, tool calls and
//! reasoning as turn parts, why the model stopped, and the tokens the provider billed.
//! [`ModelResponse::into_turn`] adds the tool results and gives a [`TurnGroup`] for
//! `l2::append_delta` / `Session::append`.
//!
//! Every part is labelled with [`output_label`], the join of everything the model could
//! read in that request. Text the model wrote after reading a web page therefore stays web
//! content, and a later request with irreversible actions on redacts the summary as well
//! as the page.
//!
//! ```rust
//! use ctx_ir::{
//!     builder::ContextBuilder, l0::ProviderTarget, FramingAwareOracle,
//!     response::{StopReason, ToolOutput}, Session,
//! };
//! use serde_json::json;
//!
//! let oracle = FramingAwareOracle::default();
//! let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
//!     .system("sys", "Use tools when needed.")
//!     .tool("lookup_order", "Fetch an order.", json!({"type": "object", "properties": {}}))
//!     .user("Where is order 7?")
//!     .build()?;
//! let (mut session, _first, _receipt) = Session::start(&input, oracle)?;
//!
//! // Send `_first.wire_body`; the provider answers:
//! let body = json!({
//!     "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
//!     "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup_order", "input": {"id": "7"}}],
//!     "stop_reason": "tool_use",
//!     "usage": {"input_tokens": 420, "output_tokens": 31}
//! });
//! let response = session.response_context().parse(&body)?;
//! assert_eq!(response.stop_reason, StopReason::ToolUse);
//!
//! let outputs: Vec<ToolOutput> = response
//!     .tool_calls()
//!     .map(|call| ToolOutput::new(call.call_id, json!({"status": "shipped"})))
//!     .collect();
//! session.append_response(&response, &outputs)?;
//! assert_eq!(session.turn_count(), 2);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! For a streamed reply, feed the bytes to [`ResponseContext::stream`] as they arrive.
//! The result is the same as parsing the whole body.
//!
//! Provider-executed server-tool exchanges ([`ServerToolExchange`]) and grounding/search
//! citations ([`Citation`]) are captured on [`ModelResponse`] and taint the reply
//! [`SecurityLabel::external_web`] when they can read external web or remote MCP content.
//! Content ctx-ir does not model (such as generated images and audio) is refused with
//! [`ResponseError::UnsupportedContent`] rather than dropped, because the next request
//! would then misstate the conversation.

mod sse;

use crate::l0::{
    validate_turn_group_with_seen, AuthorityTier, ContentAtom, DisclosureScope, L0Error,
    ProviderTarget, SecurityLabel, TurnGroup, TurnPartNode, TurnPartRole,
};
use crate::l1::MeasureOracle;
use crate::l2::L2Layout;
use crate::l3::{measure_artifact, L3WireArtifact};
use crate::providers::{self, anthropic, gemini, openai};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::fmt;

/// Why the model stopped.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum StopReason {
    /// The answer is complete.
    EndTurn,
    /// The model asks for tools to be run. The only reason that comes with tool calls.
    ToolUse,
    /// A stop sequence was reached.
    StopSequence,
    /// The output limit cut the answer short.
    MaxTokens,
    /// The context window filled up and cut the answer short.
    ContextWindowExceeded,
    /// The model or a provider filter declined to answer.
    Refusal,
    /// Any other reason, in the provider's own word.
    Other(String),
}

/// Tokens billed for one request, with every provider's fields mapped to the same meaning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TokenUsage {
    /// The whole prompt, cached or not. Anthropic reports the cached part separately; it
    /// is added in here.
    pub input_tokens: u64,
    /// The part of `input_tokens` read from the provider's cache.
    pub cached_input_tokens: u64,
    /// The part of `input_tokens` written to the cache, where the provider reports it.
    pub cache_write_tokens: u64,
    /// Everything generated, reasoning included. Gemini reports reasoning separately; it
    /// is added in here.
    pub output_tokens: u64,
    /// The part of `output_tokens` spent on reasoning, where the provider reports it.
    pub reasoning_tokens: u64,
}

/// Why a reply could not be turned into a turn.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResponseError {
    /// The JSON does not have the provider's shape. `path` points at the value.
    #[non_exhaustive]
    Malformed { path: String, detail: String },
    /// A content type ctx-ir does not model.
    #[non_exhaustive]
    UnsupportedContent { path: String, kind: String },
    /// The provider answered with an error, as a body or in the middle of a stream.
    #[non_exhaustive]
    Provider { kind: String, message: String },
    /// The stream ended before the provider's closing event.
    IncompleteStream,
    /// The reply holds no text and no tool call, so there is no turn to append.
    EmptyTurn,
    /// A tool output names a call the model did not make, or answers one twice.
    #[non_exhaustive]
    UnknownToolCall { call_id: String },
    /// A tool call has no output. Providers reject a history with an unanswered call.
    #[non_exhaustive]
    MissingToolOutput { call_id: String },
    /// The finished turn failed L0 validation.
    Invalid(L0Error),
}

impl fmt::Display for ResponseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed { path, detail } => write!(f, "malformed response at {path}: {detail}"),
            Self::UnsupportedContent { path, kind } => {
                write!(f, "unsupported content `{kind}` at {path}")
            }
            Self::Provider { kind, message } => write!(f, "provider error `{kind}`: {message}"),
            Self::IncompleteStream => write!(f, "the stream ended before the reply was complete"),
            Self::EmptyTurn => write!(f, "the reply holds no text and no tool call"),
            Self::UnknownToolCall { call_id } => {
                write!(f, "tool output `{call_id}` answers no open tool call")
            }
            Self::MissingToolOutput { call_id } => {
                write!(f, "tool call `{call_id}` has no output")
            }
            Self::Invalid(e) => write!(f, "the reply is not a valid turn: {e}"),
        }
    }
}

impl std::error::Error for ResponseError {}

impl From<L0Error> for ResponseError {
    fn from(value: L0Error) -> Self {
        Self::Invalid(value)
    }
}

pub(crate) fn malformed(path: impl Into<String>, detail: impl Into<String>) -> ResponseError {
    ResponseError::Malformed {
        path: path.into(),
        detail: detail.into(),
    }
}

pub(crate) fn unsupported(path: impl Into<String>, kind: impl Into<String>) -> ResponseError {
    ResponseError::UnsupportedContent {
        path: path.into(),
        kind: kind.into(),
    }
}

/// A provider's `error` object, for a body or a stream event that is one.
pub(crate) fn provider_error(error: &Value) -> ResponseError {
    let word = |v: &Value| match v {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    };
    ResponseError::Provider {
        kind: ["type", "status", "code"]
            .iter()
            .find_map(|k| word(&error[*k]).filter(|w| w != "error"))
            .unwrap_or_else(|| "unknown".into()),
        message: word(&error["message"])
            .or_else(|| word(error))
            .unwrap_or_default(),
    }
}

// ----- What the provider modules produce ------------------------------------------------

/// One reasoning part as it will be stored (see [`crate::replay`]).
pub(crate) struct Reasoning {
    pub atom: ContentAtom,
    pub signature: Option<String>,
    pub redacted: bool,
}

impl Reasoning {
    /// State bound to the part it is attached to.
    pub fn bound(state: &str) -> Self {
        Self {
            atom: ContentAtom::Text(String::new()),
            signature: Some(state.to_string()),
            redacted: false,
        }
    }

    /// A provider item to send back whole.
    pub fn verbatim(item: &Value) -> Self {
        Self {
            atom: ContentAtom::TypedJson(item.clone()),
            signature: None,
            redacted: true,
        }
    }

    /// Readable reasoning with nothing to send back.
    pub fn summary(text: impl Into<String>) -> Self {
        Self {
            atom: ContentAtom::Text(text.into()),
            signature: None,
            redacted: false,
        }
    }
}

pub(crate) enum ReplyPart {
    Text {
        text: String,
        bound: Option<Reasoning>,
    },
    Call {
        /// `None` when the provider gave no ID (Gemini before version 3).
        id: Option<String>,
        name: String,
        /// `Err` holds why the arguments are not JSON.
        arguments: Result<Value, String>,
        bound: Option<Reasoning>,
    },
    Reasoning(Reasoning),
}

/// A web or document citation returned by a provider's grounding/search tool.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Citation {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cited_text: Option<String>,
}

impl Citation {
    /// Creates a new [`Citation`] with optional title, URL, and cited snippet.
    pub fn new(title: Option<String>, url: Option<String>, cited_text: Option<String>) -> Self {
        Self {
            title,
            url,
            cited_text,
        }
    }
}

/// A provider-executed server-tool invocation or result captured from a reply.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ServerToolExchange {
    pub kind: String,
    pub raw: Value,
}

impl ServerToolExchange {
    pub fn new(kind: impl Into<String>, raw: Value) -> Self {
        Self {
            kind: kind.into(),
            raw,
        }
    }

    /// True for server tool exchanges that can read external web or remote MCP content.
    pub fn taints_external_web(&self) -> bool {
        matches!(
            self.kind.as_str(),
            "server_tool_use"
                | "web_search_tool_result"
                | "web_search_call"
                | "mcp_call"
                | "mcp_list_tools"
                | "mcp_approval_request"
                | "mcp_tool_use"
                | "mcp_tool_result"
                | "grounding"
                | "url_context"
                | "url_citation"
        )
    }
}

pub(crate) struct Reply {
    pub id: Option<String>,
    pub model: Option<String>,
    pub parts: Vec<ReplyPart>,
    pub stop_reason: StopReason,
    pub usage: Option<TokenUsage>,
    pub citations: Vec<Citation>,
    pub server_tool_exchanges: Vec<ServerToolExchange>,
}

impl Reply {
    /// Providers differ on whether a reply with tool calls ends in a "tool use" reason or
    /// a plain stop. Call this with the plain-stop case mapped to `EndTurn`.
    pub fn normalize_tool_use(mut self) -> Self {
        let calls = self
            .parts
            .iter()
            .any(|p| matches!(p, ReplyPart::Call { .. }));
        if calls && self.stop_reason == StopReason::EndTurn {
            self.stop_reason = StopReason::ToolUse;
        }
        self
    }
}

/// Tool arguments sent as a JSON string. An empty string means no arguments.
pub(crate) fn parse_arguments(raw: &str) -> Result<Value, String> {
    if raw.trim().is_empty() {
        return Ok(Value::Object(Default::default()));
    }
    match serde_json::from_str::<Value>(raw) {
        Ok(v @ Value::Object(_)) => Ok(v),
        Ok(_) => Err("tool arguments must be a JSON object".into()),
        Err(e) => Err(format!("tool arguments are not JSON: {e}")),
    }
}

// ----- Labels ----------------------------------------------------------------------------

/// The label for anything a model writes after reading `layout`:
/// [`L2Layout::visible_label`] with at least user-level authority and provenance, because
/// a model's words are never trusted instructions.
pub fn output_label(layout: &L2Layout) -> SecurityLabel {
    layout.visible_label().join(&SecurityLabel {
        disclosure: DisclosureScope::Public,
        ..SecurityLabel::sender_supplied(AuthorityTier::UserInput)
    })
}

/// Raises the label of every assistant part in a stored conversation to the join of all
/// parts before it. Use it on history that was imported or built by hand, where model
/// output otherwise counts as user input whatever the model had read:
///
/// ```rust
/// # use ctx_ir::{import::*, l0::*, response::label_model_output};
/// # use serde_json::json;
/// # let messages = json!([
/// #   {"role": "user", "content": "Summarize the page."},
/// #   {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function",
/// #     "function": {"name": "fetch", "arguments": "{}"}}]},
/// #   {"role": "tool", "tool_call_id": "c1", "content": "page text"},
/// #   {"role": "assistant", "content": "The page says so."}
/// # ]);
/// let labels = ImportLabels::default().with_tool_label("fetch", SecurityLabel::external_web());
/// let mut conversation = import_openai_chat(&messages, &labels)?;
/// label_model_output(&mut conversation.history);
/// let summary = conversation.history[0].parts.last().unwrap();
/// assert_eq!(summary.label.provenance, ProvenanceOrigin::ExternalWeb);
/// # Ok::<(), ImportError>(())
/// ```
///
/// Only the history is known here: join the labels of retrieved units into the first
/// turn's `aggregated_label` if the model read those too.
pub fn label_model_output(history: &mut [TurnGroup]) {
    let mut read: Option<SecurityLabel> = None;
    for group in history {
        for part in &mut group.parts {
            if part.role.is_assistant() || matches!(part.role, TurnPartRole::ToolResult { .. }) {
                if let Some(read) = &read {
                    part.label = part.label.join(read);
                }
            }
            let effective = group.aggregated_label.join(&part.label);
            read = Some(match read {
                Some(r) => r.join(&effective),
                None => effective,
            });
        }
    }
}

// ----- Parsing ---------------------------------------------------------------------------

/// What parsing needs to know about the request a reply answers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseContext {
    provider: ProviderTarget,
    label: SecurityLabel,
    turn_index: u32,
}

impl ResponseContext {
    /// The context for the reply to the request lowered from `layout`. Take it from that
    /// exact layout: a later one may hold content the model had not read yet, and an
    /// earlier one may miss content it had.
    pub fn from_layout(layout: &L2Layout) -> Self {
        Self {
            provider: layout.target_model().provider,
            label: output_label(layout),
            turn_index: layout.next_turn_index(),
        }
    }

    /// The label parsed parts get.
    pub fn label(&self) -> &SecurityLabel {
        &self.label
    }

    /// Raises the label floor applied to parsed replies.
    pub(crate) fn join_label_floor(&mut self, floor: &SecurityLabel) {
        self.label = self.label.join(floor).normalized();
    }

    /// Parses a whole (non-streamed) response body.
    pub fn parse(&self, body: &Value) -> Result<ModelResponse, ResponseError> {
        self.assemble(providers::parse_response(self.provider, body)?)
    }

    /// A parser for a streamed reply.
    pub fn stream(&self) -> StreamParser {
        StreamParser {
            context: self.clone(),
            decoder: sse::Decoder::default(),
            state: StreamState::new(self.provider),
        }
    }

    fn assemble(&self, reply: Reply) -> Result<ModelResponse, ResponseError> {
        let run_tools = reply.stop_reason == StopReason::ToolUse;
        let web_tainted = !reply.citations.is_empty()
            || reply
                .server_tool_exchanges
                .iter()
                .any(ServerToolExchange::taints_external_web);
        let label = if web_tainted {
            self.label.join(&SecurityLabel::external_web())
        } else {
            self.label.clone()
        };
        let mut out = ModelResponse {
            id: reply.id,
            model: reply.model,
            stop_reason: reply.stop_reason,
            usage: reply.usage,
            discarded_tool_calls: 0,
            parts: Vec::new(),
            turn_index: self.turn_index,
            label,
            citations: reply.citations,
            server_tool_exchanges: reply.server_tool_exchanges,
        };
        for part in reply.parts {
            match part {
                ReplyPart::Reasoning(r) => out.push_reasoning(self.provider, r),
                // Providers reject empty text in history.
                ReplyPart::Text { text, .. } if text.is_empty() => {}
                ReplyPart::Text { text, bound } => {
                    if let Some(r) = bound {
                        out.push_reasoning(self.provider, r);
                    }
                    out.push(TurnPartRole::AssistantText, text.into());
                }
                ReplyPart::Call { .. } if !run_tools => out.discarded_tool_calls += 1,
                ReplyPart::Call {
                    id,
                    name,
                    arguments,
                    bound,
                } => {
                    if name.is_empty() {
                        return Err(malformed("tool call", "the call has no tool name"));
                    }
                    let arguments = arguments.map_err(|e| malformed(format!("call {name}"), e))?;
                    if let Some(r) = bound {
                        out.push_reasoning(self.provider, r);
                    }
                    let call_id = id.filter(|id| !id.is_empty()).unwrap_or_else(|| {
                        format!("call-{}-{}", self.turn_index, out.parts.len() + 1)
                    });
                    out.push(
                        TurnPartRole::AssistantToolUse {
                            call_id,
                            tool_name: name,
                            arguments,
                        },
                        ContentAtom::Text(String::new()),
                    );
                }
            }
        }
        Ok(out)
    }
}

/// A tool call the model made.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ToolCall<'a> {
    pub call_id: &'a str,
    pub tool_name: &'a str,
    pub arguments: &'a Value,
}

/// The result of running one [`ToolCall`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ToolOutput {
    pub call_id: String,
    pub content: ContentAtom,
    pub is_error: bool,
    /// What the tool itself returns: [`SecurityLabel::tool_output`] by default,
    /// [`SecurityLabel::external_web`] for a fetch or search tool.
    pub label: SecurityLabel,
}

impl ToolOutput {
    pub fn new(call_id: impl Into<String>, content: impl Into<ContentAtom>) -> Self {
        Self {
            call_id: call_id.into(),
            content: content.into(),
            is_error: false,
            label: SecurityLabel::tool_output(),
        }
    }

    pub fn with_label(mut self, label: SecurityLabel) -> Self {
        self.label = label;
        self
    }

    /// Marks the output as the tool's error message.
    pub fn failed(mut self) -> Self {
        self.is_error = true;
        self
    }
}

/// A parsed reply.
///
/// It can be stored while its tools run, and appended after a restart. Its label is part of
/// the stored form, so keep that where only you can write.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelResponse {
    /// The provider's ID for the reply.
    pub id: Option<String>,
    /// The model that answered, as the provider names it.
    pub model: Option<String>,
    pub stop_reason: StopReason,
    pub usage: Option<TokenUsage>,
    /// Tool calls left out because the reply did not end in [`StopReason::ToolUse`]. A
    /// call in a reply that was cut short or refused may be incomplete and must not run.
    pub discarded_tool_calls: usize,
    /// Assistant text, tool calls and reasoning, in the order the model gave them.
    pub parts: Vec<TurnPartNode>,
    turn_index: u32,
    label: SecurityLabel,
    /// Citations attached to assistant text (grounding, web search, URL context).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub citations: Vec<Citation>,
    /// Provider-executed server-tool exchanges captured from the reply.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub server_tool_exchanges: Vec<ServerToolExchange>,
}

impl ModelResponse {
    fn push(&mut self, role: TurnPartRole, atom: ContentAtom) {
        self.parts.push(TurnPartNode {
            id: format!("r{}-p{}", self.turn_index, self.parts.len() + 1),
            role,
            label: self.label.clone(),
            atom,
        });
    }

    fn push_reasoning(&mut self, origin: ProviderTarget, r: Reasoning) {
        self.push(
            TurnPartRole::AssistantReasoning {
                origin,
                signature: r.signature,
                redacted: r.redacted,
            },
            r.atom,
        );
    }

    /// The label of everything in this reply (see [`output_label`]).
    pub fn label(&self) -> &SecurityLabel {
        &self.label
    }

    /// The assistant's text, without reasoning.
    pub fn text(&self) -> String {
        self.parts
            .iter()
            .filter_map(|p| match (&p.role, &p.atom) {
                (TurnPartRole::AssistantText, ContentAtom::Text(t)) => Some(t.as_str()),
                _ => None,
            })
            .collect()
    }

    /// The tool calls to run, in order.
    ///
    /// They are not checked against [`crate::permissions`]: call
    /// [`L2Layout::authorize_tool_call`] on the layout the request was lowered from just
    /// before running each one.
    pub fn tool_calls(&self) -> impl Iterator<Item = ToolCall<'_>> {
        self.parts.iter().filter_map(|p| match &p.role {
            TurnPartRole::AssistantToolUse {
                call_id,
                tool_name,
                arguments,
            } => Some(ToolCall {
                call_id,
                tool_name,
                arguments,
            }),
            _ => None,
        })
    }

    /// Finishes the turn with the output of every tool call, in any order.
    ///
    /// Each output's label is joined with the reply's own label: whatever the model had
    /// read may have chosen the call and its arguments, and so shaped the result.
    pub fn into_turn(self, outputs: Vec<ToolOutput>) -> Result<TurnGroup, ResponseError> {
        let calls: Vec<(String, String)> = self
            .tool_calls()
            .map(|c| (c.call_id.to_string(), c.tool_name.to_string()))
            .collect();
        let mut outputs: Vec<Option<ToolOutput>> = outputs.into_iter().map(Some).collect();
        let turn_index = self.turn_index;
        let label = self.label;
        let mut parts = self.parts;
        let says_something = parts
            .iter()
            .any(|p| !matches!(p.role, TurnPartRole::AssistantReasoning { .. }));
        if !says_something {
            return Err(ResponseError::EmptyTurn);
        }
        for (call_id, tool_name) in calls {
            let output = outputs
                .iter_mut()
                .find(|o| o.as_ref().is_some_and(|o| o.call_id == call_id))
                .and_then(Option::take)
                .ok_or_else(|| ResponseError::MissingToolOutput {
                    call_id: call_id.clone(),
                })?;
            parts.push(TurnPartNode {
                id: format!("r{turn_index}-p{}", parts.len() + 1),
                role: TurnPartRole::ToolResult {
                    call_id,
                    tool_name,
                    is_error: output.is_error,
                },
                label: output.label.join(&label),
                atom: output.content,
            });
        }
        if let Some(extra) = outputs.into_iter().flatten().next() {
            return Err(ResponseError::UnknownToolCall {
                call_id: extra.call_id,
            });
        }
        let group = TurnGroup {
            turn_index,
            parts,
            aggregated_label: SecurityLabel::bottom(),
        };
        validate_turn_group_with_seen(&group, &mut HashSet::new())?;
        Ok(group)
    }
}

// ----- Streams ---------------------------------------------------------------------------

/// Text or tool-call progress to show while a reply is still arriving.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StreamDelta {
    /// More of the answer.
    Text(String),
    /// More of the readable reasoning or its summary.
    Reasoning(String),
    /// A tool call started arriving.
    #[non_exhaustive]
    ToolCallStart { id: String, name: String },
    /// More JSON arguments for an in-flight tool call.
    #[non_exhaustive]
    ToolCallArguments { id: String, arguments_delta: String },
}

impl StreamDelta {
    /// Creates a [`StreamDelta::ToolCallStart`] event.
    pub fn tool_call_start(id: impl Into<String>, name: impl Into<String>) -> Self {
        Self::ToolCallStart {
            id: id.into(),
            name: name.into(),
        }
    }

    /// Creates a [`StreamDelta::ToolCallArguments`] event.
    pub fn tool_call_arguments(id: impl Into<String>, arguments_delta: impl Into<String>) -> Self {
        Self::ToolCallArguments {
            id: id.into(),
            arguments_delta: arguments_delta.into(),
        }
    }
}

/// What [`stream_deltas`] found in a piece of a stream.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct DecodedDeltas {
    /// The text the piece completed.
    pub deltas: Vec<StreamDelta>,
    /// How many bytes were used, up to the end of the last whole event. Pass the rest
    /// again, in front of the next bytes.
    pub consumed: usize,
}

/// The text to show from a piece of an event stream, without keeping a [`StreamParser`].
///
/// For hosts that cannot hold Rust state between calls, such as the language bindings: keep
/// all the bytes, show these deltas as they arrive, and at the end pass everything to one
/// [`StreamParser`], which also checks what a single piece cannot show.
pub fn stream_deltas(
    provider: ProviderTarget,
    bytes: &[u8],
) -> Result<DecodedDeltas, ResponseError> {
    let consumed = sse::whole_events(bytes);
    let mut state = StreamState::new(provider);
    let mut deltas = Vec::new();
    for data in sse::Decoder::default().push(&bytes[..consumed]) {
        if let Some(event) = parse_event(&data)? {
            state.join_midway(&event);
            state.event(&event, &mut deltas)?;
        }
    }
    Ok(DecodedDeltas { deltas, consumed })
}

/// One event's JSON, or `None` for OpenAI's end marker.
fn parse_event(data: &[u8]) -> Result<Option<Value>, ResponseError> {
    if data.starts_with(b"[DONE]") {
        return Ok(None);
    }
    serde_json::from_slice(data)
        .map(Some)
        .map_err(|e| malformed("stream", format!("event data is not JSON: {e}")))
}

enum StreamState {
    Anthropic(anthropic::StreamAccumulator),
    Chat(openai::ChatAccumulator),
    Responses(openai::ResponsesAccumulator),
    Gemini(gemini::StreamAccumulator),
}

impl StreamState {
    fn new(provider: ProviderTarget) -> Self {
        match provider {
            ProviderTarget::Anthropic => Self::Anthropic(Default::default()),
            ProviderTarget::OpenAI => Self::Chat(Default::default()),
            ProviderTarget::OpenAiResponses => Self::Responses(Default::default()),
            ProviderTarget::Gemini => Self::Gemini(Default::default()),
        }
    }

    /// Accepts an event whose predecessors were not seen.
    fn join_midway(&mut self, event: &Value) {
        if let Self::Anthropic(a) = self {
            a.join_midway(event);
        }
    }

    fn event(&mut self, event: &Value, out: &mut Vec<StreamDelta>) -> Result<(), ResponseError> {
        match self {
            Self::Anthropic(a) => a.event(event, out),
            Self::Chat(a) => a.event(event, out),
            Self::Responses(a) => a.event(event, out),
            Self::Gemini(a) => a.event(event, out),
        }
    }
}

/// Parses a server-sent event stream. ctx-ir does no I/O: pass in the bytes the HTTP
/// client reads, in pieces of any size, then call [`StreamParser::finish`].
///
/// Gemini streams events only with `?alt=sse`. OpenAI Chat Completions reports usage only
/// when the request sets `stream_options: {"include_usage": true}`.
pub struct StreamParser {
    context: ResponseContext,
    decoder: sse::Decoder,
    state: StreamState,
}

impl StreamParser {
    /// Takes the next bytes and returns the text they completed.
    pub fn push(&mut self, bytes: &[u8]) -> Result<Vec<StreamDelta>, ResponseError> {
        let mut deltas = Vec::new();
        for data in self.decoder.push(bytes) {
            self.data(&data, &mut deltas)?;
        }
        Ok(deltas)
    }

    /// Takes one event that a client library has already decoded.
    pub fn push_event(&mut self, event: &Value) -> Result<Vec<StreamDelta>, ResponseError> {
        let mut deltas = Vec::new();
        self.state.event(event, &mut deltas)?;
        Ok(deltas)
    }

    /// Ends the stream. Fails with [`ResponseError::IncompleteStream`] when the connection
    /// closed before the provider's closing event; such a reply must not be kept.
    pub fn finish(mut self) -> Result<ModelResponse, ResponseError> {
        if let Some(data) = self.decoder.finish() {
            self.data(&data, &mut Vec::new())?;
        }
        let body = match self.state {
            StreamState::Anthropic(a) => a.finish(),
            StreamState::Chat(a) => a.finish(),
            StreamState::Responses(a) => a.finish(),
            StreamState::Gemini(a) => a.finish(),
        }
        .ok_or(ResponseError::IncompleteStream)?;
        self.context.parse(&body)
    }

    fn data(&mut self, data: &[u8], out: &mut Vec<StreamDelta>) -> Result<(), ResponseError> {
        match parse_event(data)? {
            Some(event) => self.state.event(&event, out),
            None => Ok(()),
        }
    }
}

// ----- Calibration -----------------------------------------------------------------------

/// Learns how far token estimates are from what the provider bills.
///
/// Feed it each request with the usage of its reply, then scale the oracle:
/// `oracle.scaled(calibration.permille())`. Always measure with the same unscaled oracle.
/// The largest ratio seen wins, so a scaled budget stays an upper bound for requests like
/// the ones observed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Calibration {
    max_permille: u32,
    observations: u32,
}

impl Calibration {
    pub fn new() -> Self {
        Self::default()
    }

    /// Records one request. Ignored when the provider reported no input tokens.
    pub fn observe(
        &mut self,
        request: &L3WireArtifact,
        oracle: &dyn MeasureOracle,
        usage: &TokenUsage,
    ) {
        if usage.input_tokens == 0 {
            return;
        }
        let estimated = u64::from(measure_artifact(request, oracle));
        let ratio = crate::tokens::calibration_permille(
            estimated,
            usage.input_tokens.min(u64::from(u32::MAX)),
        );
        self.max_permille = self.max_permille.max(ratio);
        self.observations = self.observations.saturating_add(1);
    }

    /// The scale in thousandths; 1000 (unchanged) before the first observation.
    pub fn permille(&self) -> u32 {
        if self.observations == 0 {
            1_000
        } else {
            self.max_permille.max(1)
        }
    }

    pub(crate) fn has_zero_permille(&self) -> bool {
        self.observations > 0 && self.max_permille == 0
    }

    /// How many requests were recorded.
    pub fn observations(&self) -> u32 {
        self.observations
    }
}
