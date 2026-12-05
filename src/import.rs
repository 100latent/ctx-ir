//! Importers from provider message formats into L0 history.
//!
//! Applications that already keep conversations as Anthropic Messages or OpenAI Chat
//! Completions JSON can hand them to ctx-ir without rewriting their storage. The importers
//! turn a message list into [`TurnGroup`]s (a new group starts at each user message that
//! carries text; tool results join the group of the call they answer) and label each part
//! with [`ImportLabels`].
//!
//! ```rust
//! use ctx_ir::{builder::ContextBuilder, import::{import_openai_chat, ImportLabels}, l0::ProviderTarget};
//! use serde_json::json;
//!
//! let messages = json!([
//!     {"role": "system", "content": "Be brief."},
//!     {"role": "user", "content": "Weather in Oslo?"},
//!     {"role": "assistant", "content": null, "tool_calls": [{
//!         "id": "call_1", "type": "function",
//!         "function": {"name": "weather", "arguments": "{\"city\":\"Oslo\"}"}
//!     }]},
//!     {"role": "tool", "tool_call_id": "call_1", "content": "4°C, rain"}
//! ]);
//! let conversation = import_openai_chat(&messages, &ImportLabels::default())?;
//! assert_eq!(conversation.system, vec!["Be brief.".to_string()]);
//! assert_eq!(conversation.history.len(), 1);
//!
//! let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
//!     .tool("weather", "Current weather.", json!({"type": "object", "properties": {}}))
//!     .import(conversation)
//!     .build()?;
//! assert_eq!(input.history[0].parts.len(), 3);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Images become [`ContentAtom::MediaRef`] atoms that keep their pixels: base64 data
//! (including `data:` URLs) is decoded and checked, and an `https://` URL is kept for the
//! provider to fetch, so the image reaches the target model as its native image block (see
//! [`crate::media`]). An OpenAI `detail` setting is not kept; ctx-ir always asks for
//! `"high"`. Other block types it does not model
//! (documents, audio, server tool results) are refused with
//! [`ImportError::UnsupportedContent`] rather than silently dropped.

use crate::l0::{
    validate_turn_group_with_seen, AuthorityTier, ContentAtom, L0Error, ProviderTarget,
    SecurityLabel, TurnGroup, TurnPartNode, TurnPartRole,
};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

/// Labels applied to imported parts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportLabels {
    /// User text and images. Default: `UserInput`, sender-supplied.
    pub user: SecurityLabel,
    /// Assistant text, tool calls and reasoning. Default: `UserInput`, sender-supplied.
    pub assistant: SecurityLabel,
    /// Tool results. Default: [`SecurityLabel::tool_output`].
    pub tool_result: SecurityLabel,
    /// Per-tool overrides for tool results, by tool name. Map a fetch or search tool to
    /// [`SecurityLabel::external_web`] so IFC treats its output as web content.
    pub tool_result_by_tool: BTreeMap<String, SecurityLabel>,
}

impl Default for ImportLabels {
    fn default() -> Self {
        Self {
            user: SecurityLabel::sender_supplied(AuthorityTier::UserInput),
            assistant: SecurityLabel::sender_supplied(AuthorityTier::UserInput),
            tool_result: SecurityLabel::tool_output(),
            tool_result_by_tool: BTreeMap::new(),
        }
    }
}

impl ImportLabels {
    /// Labels results of `tool_name` with `label`.
    pub fn with_tool_label(mut self, tool_name: impl Into<String>, label: SecurityLabel) -> Self {
        self.tool_result_by_tool.insert(tool_name.into(), label);
        self
    }

    fn for_tool_result(&self, tool_name: &str) -> SecurityLabel {
        self.tool_result_by_tool
            .get(tool_name)
            .unwrap_or(&self.tool_result)
            .clone()
    }
}

/// An imported conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedConversation {
    /// System or developer instructions found in the messages, in order.
    pub system: Vec<String>,
    pub history: Vec<TurnGroup>,
}

/// Why a message list could not be imported.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImportError {
    /// The JSON does not have the expected shape. `path` points at the offending value.
    Malformed { path: String, detail: String },
    /// A content type ctx-ir does not model yet.
    UnsupportedContent { path: String, kind: String },
    /// A tool result names a call that no earlier tool call made.
    UnknownToolCall { path: String, call_id: String },
    /// The imported history failed L0 validation (for example an unanswered tool call).
    Invalid(L0Error),
}

impl fmt::Display for ImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed { path, detail } => write!(f, "malformed message at {path}: {detail}"),
            Self::UnsupportedContent { path, kind } => {
                write!(f, "unsupported content `{kind}` at {path}")
            }
            Self::UnknownToolCall { path, call_id } => {
                write!(f, "tool result at {path} answers unknown call `{call_id}`")
            }
            Self::Invalid(e) => write!(f, "imported history is invalid: {e}"),
        }
    }
}

impl std::error::Error for ImportError {}

impl From<L0Error> for ImportError {
    fn from(value: L0Error) -> Self {
        Self::Invalid(value)
    }
}

fn malformed(path: &str, detail: impl Into<String>) -> ImportError {
    ImportError::Malformed {
        path: path.to_string(),
        detail: detail.into(),
    }
}

/// Accumulates parts into turn groups.
struct Grouper<'a> {
    labels: &'a ImportLabels,
    groups: Vec<TurnGroup>,
    current: Option<TurnGroup>,
    call_names: HashMap<String, String>,
    seq: u32,
}

impl<'a> Grouper<'a> {
    fn new(labels: &'a ImportLabels) -> Self {
        Self {
            labels,
            groups: Vec::new(),
            current: None,
            call_names: HashMap::new(),
            seq: 0,
        }
    }

    fn start_turn(&mut self) {
        // Aggregated labels stay at bottom (no extra floor); see `ContextBuilder`.
        if let Some(g) = self.current.take() {
            self.groups.push(g);
        }
    }

    fn push(&mut self, role: TurnPartRole, label: SecurityLabel, atom: ContentAtom) {
        let next_index = self.groups.len() as u32;
        let group = self.current.get_or_insert_with(|| TurnGroup {
            turn_index: next_index,
            parts: Vec::new(),
            aggregated_label: SecurityLabel::bottom(),
        });
        self.seq += 1;
        group.parts.push(TurnPartNode {
            id: format!("imp-{}-{}", group.turn_index, self.seq),
            role,
            label,
            atom,
        });
    }

    fn tool_call(&mut self, call_id: String, name: String, arguments: Value) {
        self.call_names.insert(call_id.clone(), name.clone());
        let label = self.labels.assistant.clone();
        self.push(
            TurnPartRole::AssistantToolUse {
                call_id,
                tool_name: name,
                arguments,
            },
            label,
            ContentAtom::Text(String::new()),
        );
    }

    fn tool_result(
        &mut self,
        path: &str,
        call_id: String,
        atom: ContentAtom,
        is_error: bool,
    ) -> Result<(), ImportError> {
        let name =
            self.call_names
                .get(&call_id)
                .cloned()
                .ok_or_else(|| ImportError::UnknownToolCall {
                    path: path.to_string(),
                    call_id: call_id.clone(),
                })?;
        let label = self.labels.for_tool_result(&name);
        self.push(
            TurnPartRole::ToolResult {
                call_id,
                tool_name: name,
                is_error,
            },
            label,
            atom,
        );
        Ok(())
    }

    fn finish(mut self, system: Vec<String>) -> Result<ImportedConversation, ImportError> {
        self.start_turn();
        let mut seen = HashSet::new();
        for g in &self.groups {
            validate_turn_group_with_seen(g, &mut seen)?;
        }
        Ok(ImportedConversation {
            system,
            history: self.groups,
        })
    }
}

/// An image block as an atom that carries its pixels: base64 data is decoded and checked
/// (format, digest, dimensions); a URL is kept for the provider to fetch.
fn image_from_base64(path: &str, mime_type: &str, data: &str) -> Result<ContentAtom, ImportError> {
    ContentAtom::image_base64(mime_type, data).map_err(|e| image_error(path, e))
}

fn image_from_url(path: &str, url: &str) -> Result<ContentAtom, ImportError> {
    if let Some((mime, data)) = crate::media::parse_data_url(url) {
        return image_from_base64(path, mime, data);
    }
    ContentAtom::image_url(url, mime_from_extension(url), None).map_err(|e| image_error(path, e))
}

fn image_error(path: &str, e: crate::media::MediaError) -> ImportError {
    match e {
        crate::media::MediaError::UnsupportedMimeType(kind) => ImportError::UnsupportedContent {
            path: path.to_string(),
            kind,
        },
        other => malformed(path, other.to_string()),
    }
}

/// The image type a URL's file extension names, if any (query and fragment ignored).
fn mime_from_extension(url: &str) -> Option<&'static str> {
    let path = url.split(['?', '#']).next().unwrap_or("");
    let ext = path.rsplit_once('.')?.1.to_ascii_lowercase();
    match ext.as_str() {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "gif" => Some("image/gif"),
        "webp" => Some("image/webp"),
        _ => None,
    }
}

fn text_of(value: &Value, path: &str) -> Result<String, ImportError> {
    value
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| malformed(path, "expected a string"))
}

// ----- Anthropic -----------------------------------------------------------------------

/// Imports an Anthropic Messages API `messages` array, plus its top-level `system`
/// (a string or an array of text blocks) when given.
///
/// `thinking` and `redacted_thinking` blocks become
/// [`TurnPartRole::AssistantReasoning`] parts with origin `Anthropic`, which are replayed
/// verbatim when the target is Anthropic and dropped otherwise.
pub fn import_anthropic_messages(
    messages: &Value,
    system: Option<&Value>,
    labels: &ImportLabels,
) -> Result<ImportedConversation, ImportError> {
    let mut system_texts = Vec::new();
    match system {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => system_texts.push(s.clone()),
        Some(Value::Array(blocks)) => {
            for (i, b) in blocks.iter().enumerate() {
                let path = format!("system[{i}]");
                system_texts.push(text_of(&b["text"], &format!("{path}.text"))?);
            }
        }
        Some(_) => return Err(malformed("system", "expected a string or an array")),
    }

    let list = messages
        .as_array()
        .ok_or_else(|| malformed("messages", "expected an array"))?;
    let mut g = Grouper::new(labels);
    for (mi, msg) in list.iter().enumerate() {
        let path = format!("messages[{mi}]");
        let role = msg["role"].as_str().unwrap_or("");
        let blocks: Vec<Value> = match &msg["content"] {
            Value::String(s) => vec![serde_json::json!({"type": "text", "text": s})],
            Value::Array(a) => a.clone(),
            _ => {
                return Err(malformed(
                    &format!("{path}.content"),
                    "expected a string or an array",
                ))
            }
        };
        match role {
            "user" => {
                let opens_with_result = blocks.first().is_some_and(|b| b["type"] == "tool_result");
                if !opens_with_result {
                    g.start_turn();
                }
                for (bi, block) in blocks.iter().enumerate() {
                    let bpath = format!("{path}.content[{bi}]");
                    match block["type"].as_str().unwrap_or("") {
                        "text" => {
                            let text = text_of(&block["text"], &bpath)?;
                            g.push(TurnPartRole::UserText, labels.user.clone(), text.into());
                        }
                        "image" => {
                            let src = &block["source"];
                            let atom = match src["type"].as_str() {
                                Some("base64") => image_from_base64(
                                    &bpath,
                                    src["media_type"].as_str().unwrap_or(""),
                                    src["data"].as_str().unwrap_or(""),
                                )?,
                                Some("url") => {
                                    image_from_url(&bpath, src["url"].as_str().unwrap_or(""))?
                                }
                                _ => return Err(malformed(&bpath, "unknown image source")),
                            };
                            g.push(TurnPartRole::UserText, labels.user.clone(), atom);
                        }
                        "tool_result" => {
                            let call_id =
                                text_of(&block["tool_use_id"], &format!("{bpath}.tool_use_id"))?;
                            let atom = anthropic_tool_result_content(&block["content"], &bpath)?;
                            let is_error = block["is_error"].as_bool().unwrap_or(false);
                            g.tool_result(&bpath, call_id, atom, is_error)?;
                        }
                        other => {
                            return Err(ImportError::UnsupportedContent {
                                path: bpath,
                                kind: other.to_string(),
                            })
                        }
                    }
                }
            }
            "assistant" => {
                for (bi, block) in blocks.iter().enumerate() {
                    let bpath = format!("{path}.content[{bi}]");
                    match block["type"].as_str().unwrap_or("") {
                        "text" => {
                            let text = text_of(&block["text"], &bpath)?;
                            g.push(
                                TurnPartRole::AssistantText,
                                labels.assistant.clone(),
                                text.into(),
                            );
                        }
                        "tool_use" => {
                            let id = text_of(&block["id"], &format!("{bpath}.id"))?;
                            let name = text_of(&block["name"], &format!("{bpath}.name"))?;
                            g.tool_call(id, name, block["input"].clone());
                        }
                        "thinking" => {
                            let text = text_of(&block["thinking"], &format!("{bpath}.thinking"))?;
                            g.push(
                                TurnPartRole::AssistantReasoning {
                                    origin: ProviderTarget::Anthropic,
                                    signature: block["signature"].as_str().map(str::to_string),
                                    redacted: false,
                                },
                                labels.assistant.clone(),
                                text.into(),
                            );
                        }
                        "redacted_thinking" => {
                            let data = text_of(&block["data"], &format!("{bpath}.data"))?;
                            g.push(
                                TurnPartRole::AssistantReasoning {
                                    origin: ProviderTarget::Anthropic,
                                    signature: None,
                                    redacted: true,
                                },
                                labels.assistant.clone(),
                                data.into(),
                            );
                        }
                        other => {
                            return Err(ImportError::UnsupportedContent {
                                path: bpath,
                                kind: other.to_string(),
                            })
                        }
                    }
                }
            }
            other => {
                return Err(malformed(
                    &format!("{path}.role"),
                    format!("unknown role `{other}`"),
                ))
            }
        }
    }
    g.finish(system_texts)
}

fn anthropic_tool_result_content(content: &Value, path: &str) -> Result<ContentAtom, ImportError> {
    match content {
        Value::Null => Ok(ContentAtom::Text(String::new())),
        Value::String(s) => Ok(ContentAtom::Text(s.clone())),
        Value::Array(blocks) => {
            let mut texts = Vec::new();
            for (i, b) in blocks.iter().enumerate() {
                match b["type"].as_str() {
                    Some("text") => {
                        texts.push(text_of(&b["text"], &format!("{path}.content[{i}]"))?)
                    }
                    other => {
                        return Err(ImportError::UnsupportedContent {
                            path: format!("{path}.content[{i}]"),
                            kind: format!("tool_result {}", other.unwrap_or("?")),
                        })
                    }
                }
            }
            Ok(ContentAtom::Text(texts.join("\n")))
        }
        _ => Err(malformed(
            path,
            "tool_result content must be a string or an array",
        )),
    }
}

// ----- OpenAI Chat Completions ---------------------------------------------------------

/// Imports an OpenAI Chat Completions `messages` array. `system` and `developer`
/// messages are returned in [`ImportedConversation::system`]; tool-call `arguments`
/// strings are parsed as JSON.
pub fn import_openai_chat(
    messages: &Value,
    labels: &ImportLabels,
) -> Result<ImportedConversation, ImportError> {
    let list = messages
        .as_array()
        .ok_or_else(|| malformed("messages", "expected an array"))?;
    let mut system = Vec::new();
    let mut g = Grouper::new(labels);
    for (mi, msg) in list.iter().enumerate() {
        let path = format!("messages[{mi}]");
        match msg["role"].as_str().unwrap_or("") {
            "system" | "developer" => {
                system.push(openai_text(&msg["content"], &format!("{path}.content"))?);
            }
            "user" => {
                g.start_turn();
                match &msg["content"] {
                    Value::String(s) => g.push(
                        TurnPartRole::UserText,
                        labels.user.clone(),
                        s.clone().into(),
                    ),
                    Value::Array(parts) => {
                        for (pi, part) in parts.iter().enumerate() {
                            let ppath = format!("{path}.content[{pi}]");
                            match part["type"].as_str().unwrap_or("") {
                                "text" => {
                                    let t = text_of(&part["text"], &ppath)?;
                                    g.push(TurnPartRole::UserText, labels.user.clone(), t.into());
                                }
                                "image_url" => {
                                    let url = part["image_url"]["url"].as_str().unwrap_or("");
                                    let atom = image_from_url(&ppath, url)?;
                                    g.push(TurnPartRole::UserText, labels.user.clone(), atom);
                                }
                                other => {
                                    return Err(ImportError::UnsupportedContent {
                                        path: ppath,
                                        kind: other.to_string(),
                                    })
                                }
                            }
                        }
                    }
                    _ => {
                        return Err(malformed(
                            &format!("{path}.content"),
                            "expected a string or an array",
                        ))
                    }
                }
            }
            "assistant" => {
                if !msg["content"].is_null() {
                    let text = openai_text(&msg["content"], &format!("{path}.content"))?;
                    if !text.is_empty() {
                        g.push(
                            TurnPartRole::AssistantText,
                            labels.assistant.clone(),
                            text.into(),
                        );
                    }
                }
                if let Some(calls) = msg.get("tool_calls").filter(|v| !v.is_null()) {
                    let calls = calls.as_array().ok_or_else(|| {
                        malformed(&format!("{path}.tool_calls"), "expected an array")
                    })?;
                    for (ci, call) in calls.iter().enumerate() {
                        let cpath = format!("{path}.tool_calls[{ci}]");
                        let id = text_of(&call["id"], &format!("{cpath}.id"))?;
                        let name =
                            text_of(&call["function"]["name"], &format!("{cpath}.function.name"))?;
                        let raw = call["function"]["arguments"].as_str().unwrap_or("{}");
                        let args: Value =
                            serde_json::from_str(if raw.trim().is_empty() { "{}" } else { raw })
                                .map_err(|e| {
                                    malformed(&format!("{cpath}.function.arguments"), e.to_string())
                                })?;
                        g.tool_call(id, name, args);
                    }
                }
            }
            "tool" => {
                let call_id = text_of(&msg["tool_call_id"], &format!("{path}.tool_call_id"))?;
                let content = openai_text(&msg["content"], &format!("{path}.content"))?;
                g.tool_result(&path, call_id, ContentAtom::Text(content), false)?;
            }
            other => {
                return Err(malformed(
                    &format!("{path}.role"),
                    format!("unknown role `{other}`"),
                ))
            }
        }
    }
    g.finish(system)
}

/// Text content of an OpenAI message: a string or an array of `text` parts.
fn openai_text(content: &Value, path: &str) -> Result<String, ImportError> {
    match content {
        Value::String(s) => Ok(s.clone()),
        Value::Array(parts) => {
            let mut out = Vec::new();
            for (i, p) in parts.iter().enumerate() {
                match p["type"].as_str() {
                    Some("text") | Some("output_text") | Some("input_text") => {
                        out.push(text_of(&p["text"], &format!("{path}[{i}].text"))?)
                    }
                    other => {
                        return Err(ImportError::UnsupportedContent {
                            path: format!("{path}[{i}]"),
                            kind: other.unwrap_or("?").to_string(),
                        })
                    }
                }
            }
            Ok(out.join("\n"))
        }
        _ => Err(malformed(
            path,
            "expected a string or an array of text parts",
        )),
    }
}
