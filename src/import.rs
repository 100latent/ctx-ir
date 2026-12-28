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
//! [`crate::media`]). PDFs and audio blocks supported by a provider importer are also kept
//! as validated [`ContentAtom::MediaRef`] atoms. Other block types the importer does not
//! model are refused with [`ImportError::UnsupportedContent`] rather than silently dropped.

pub use crate::providers::anthropic::import_anthropic_messages;
pub use crate::providers::gemini::import_gemini_contents;
pub use crate::providers::openai::{import_openai_chat, import_openai_responses};

use crate::l0::{
    validate_turn_group_with_seen, AuthorityTier, ContentAtom, L0Error, SecurityLabel, TurnGroup,
    TurnPartNode, TurnPartRole,
};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;

/// Labels applied to imported parts.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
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
#[non_exhaustive]
pub struct ImportedConversation {
    /// System or developer instructions found in the messages, in order.
    pub system: Vec<String>,
    pub history: Vec<TurnGroup>,
}

/// Why a message list could not be imported.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImportError {
    /// The JSON does not have the expected shape. `path` points at the offending value.
    #[non_exhaustive]
    Malformed { path: String, detail: String },
    /// A content type ctx-ir does not model yet.
    #[non_exhaustive]
    UnsupportedContent { path: String, kind: String },
    /// A tool result names a call that no earlier tool call made.
    #[non_exhaustive]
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

pub(crate) fn malformed(path: &str, detail: impl Into<String>) -> ImportError {
    ImportError::Malformed {
        path: path.to_string(),
        detail: detail.into(),
    }
}

/// Accumulates parts into turn groups.
pub(crate) struct Grouper<'a> {
    labels: &'a ImportLabels,
    groups: Vec<TurnGroup>,
    current: Option<TurnGroup>,
    call_names: HashMap<String, String>,
    seq: u32,
}

impl<'a> Grouper<'a> {
    pub(crate) fn new(labels: &'a ImportLabels) -> Self {
        Self {
            labels,
            groups: Vec::new(),
            current: None,
            call_names: HashMap::new(),
            seq: 0,
        }
    }

    pub(crate) fn start_turn(&mut self) {
        // Aggregated labels stay at bottom (no extra floor); see `ContextBuilder`.
        if let Some(g) = self.current.take() {
            self.groups.push(g);
        }
    }

    pub(crate) fn push(&mut self, role: TurnPartRole, label: SecurityLabel, atom: ContentAtom) {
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

    pub(crate) fn tool_call(&mut self, call_id: String, name: String, arguments: Value) {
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

    pub(crate) fn tool_result(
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

    pub(crate) fn finish(
        mut self,
        system: Vec<String>,
    ) -> Result<ImportedConversation, ImportError> {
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
pub(crate) fn image_from_base64(
    path: &str,
    mime_type: &str,
    data: &str,
) -> Result<ContentAtom, ImportError> {
    ContentAtom::image_base64(mime_type, data).map_err(|e| image_error(path, e))
}

pub(crate) fn image_from_url(path: &str, url: &str) -> Result<ContentAtom, ImportError> {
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

pub(crate) fn text_of(value: &Value, path: &str) -> Result<String, ImportError> {
    value
        .as_str()
        .map(str::to_string)
        .ok_or_else(|| malformed(path, "expected a string"))
}
