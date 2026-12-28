//! Model replies between calls: parsed by one, appended by another.

use crate::{
    spec::{self, Content},
    to_json, BindingError,
};
use ctx_ir::{
    l0::{ContentAtom, DisclosureScope, SecurityLabel, TurnGroup, TurnPartRole},
    lineage::Lineage,
    receipt::CacheFingerprint,
    replay::needs_unchanged_history,
    response::{Citation, ModelResponse, ServerToolExchange, StopReason, TokenUsage, ToolOutput},
    FramingAwareOracle, L2Layout, Session,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

const VERSION: u32 = 1;

/// A reply as the host keeps it.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredReply {
    version: u32,
    /// The request it answers, to notice when the history before it has changed since.
    request: CacheFingerprint,
    response: ModelResponse,
}

impl StoredReply {
    fn parse(text: &str) -> Result<Self, BindingError> {
        #[derive(Deserialize)]
        struct Version {
            version: u32,
        }
        let state = |e| BindingError::new("state", format!("not a ctx-ir reply: {e}"));
        let Version { version } = serde_json::from_str(text).map_err(state)?;
        if version != VERSION {
            return Err(BindingError::new(
                "state",
                format!("this reply has version {version}; this release reads version {VERSION}"),
            ));
        }
        serde_json::from_str(text).map_err(state)
    }
}

/// What a host can read from a reply.
#[derive(Serialize)]
pub(crate) struct ReplyJson {
    id: Option<String>,
    model: Option<String>,
    text: String,
    /// Readable reasoning, where the provider returns any.
    reasoning: String,
    tool_calls: Vec<ToolCallJson>,
    /// A [`StopReason`] name.
    stop_reason: String,
    /// The provider's word, when `stop_reason` is `Other`.
    other_stop_reason: Option<String>,
    usage: Option<TokenUsage>,
    discarded_tool_calls: usize,
    citations: Vec<Citation>,
    server_tool_exchanges: Vec<ServerToolExchange>,
    label: SecurityLabel,
    /// [`StoredReply`], kept as a string so no host JSON parser rewrites its numbers.
    reply: String,
}

#[derive(Serialize)]
struct ToolCallJson {
    call_id: String,
    tool_name: String,
    arguments: Value,
}

impl ReplyJson {
    pub(crate) fn parse(
        session: &Session<FramingAwareOracle>,
        body: &str,
        stream: bool,
    ) -> Result<Self, BindingError> {
        let context = session.response_context();
        let response = if stream {
            let mut parser = context.stream();
            parser.push(body.as_bytes())?;
            parser.finish()?
        } else {
            let body = serde_json::from_str(body)
                .map_err(|e| BindingError::new("reply", format!("the body is not JSON: {e}")))?;
            context.parse(&body)?
        };
        Self::new(StoredReply {
            version: VERSION,
            request: CacheFingerprint::of(session.layout())?,
            response,
        })
    }

    pub(crate) fn load(text: &str) -> Result<Self, BindingError> {
        Self::new(StoredReply::parse(text)?)
    }

    fn new(stored: StoredReply) -> Result<Self, BindingError> {
        let response = &stored.response;
        let reasoning = response
            .parts
            .iter()
            .filter_map(|p| match (&p.role, &p.atom) {
                (
                    TurnPartRole::AssistantReasoning {
                        redacted: false, ..
                    },
                    ContentAtom::Text(text),
                ) if !text.is_empty() => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let (stop_reason, other_stop_reason) = match &response.stop_reason {
            StopReason::Other(word) => ("Other".to_string(), Some(word.clone())),
            // Every other variant is a bare name.
            named => (format!("{named:?}"), None),
        };
        Ok(Self {
            id: response.id.clone(),
            model: response.model.clone(),
            text: response.text(),
            reasoning,
            tool_calls: response
                .tool_calls()
                .map(|call| ToolCallJson {
                    call_id: call.call_id.to_string(),
                    tool_name: call.tool_name.to_string(),
                    arguments: call.arguments.clone(),
                })
                .collect(),
            stop_reason,
            other_stop_reason,
            usage: response.usage,
            discarded_tool_calls: response.discarded_tool_calls,
            citations: response.citations.clone(),
            server_tool_exchanges: response.server_tool_exchanges.clone(),
            label: response.label().clone(),
            reply: to_json(&stored)?,
        })
    }
}

/// The result of one tool call.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OutputSpec {
    call_id: String,
    content: Content,
    #[serde(default)]
    is_error: bool,
    #[serde(default)]
    label: Option<Value>,
    /// Version of each source the tool read.
    #[serde(default)]
    sources: BTreeMap<String, String>,
}

/// The turn a reply adds to `layout`, and where its parts came from.
pub(crate) fn into_turn(
    reply: &str,
    layout: &L2Layout,
    outputs: Vec<OutputSpec>,
    derived_from: Vec<String>,
    default_disclosure: Option<DisclosureScope>,
) -> Result<(TurnGroup, Lineage), BindingError> {
    let StoredReply {
        request,
        mut response,
        ..
    } = StoredReply::parse(reply)?;
    // The same rule as `Session::append_response`, which only knows of changes made in one
    // session.
    if needs_unchanged_history(layout.target_model()) && request != CacheFingerprint::of(layout)? {
        response
            .parts
            .retain(|p| !matches!(p.role, TurnPartRole::AssistantReasoning { .. }));
    }

    let mut lineage = Lineage::new();
    if !derived_from.is_empty() {
        for part in &response.parts {
            lineage = lineage.derived(&part.id, &derived_from);
        }
    }
    let mut sources = BTreeMap::new();
    let mut tool_outputs = Vec::with_capacity(outputs.len());
    for spec in outputs {
        let mut output = ToolOutput::new(spec.call_id.clone(), spec.content.into_atom()?);
        output.is_error = spec.is_error;
        if let Some(label) = spec.label {
            output = output.with_label(spec::label(label)?);
        } else if let Some(disclosure) = default_disclosure {
            output = output.with_label(SecurityLabel::tool_output().with_disclosure(disclosure));
        }
        tool_outputs.push(output);
        sources.insert(spec.call_id, spec.sources);
    }
    let turn = response.into_turn(tool_outputs)?;
    for part in &turn.parts {
        if let TurnPartRole::ToolResult { call_id, .. } = &part.role {
            for (source, version) in sources.remove(call_id).unwrap_or_default() {
                lineage = lineage.read(&part.id, source, version);
            }
        }
    }
    Ok((turn, lineage))
}
