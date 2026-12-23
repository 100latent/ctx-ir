//! Imports OpenAI Chat Completions conversations.

use crate::import::{
    image_from_url, malformed, text_of, Grouper, ImportError, ImportLabels, ImportedConversation,
};
use crate::l0::{ContentAtom, TurnPartRole};
use serde_json::Value;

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
