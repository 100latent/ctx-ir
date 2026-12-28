//! Imports Anthropic Messages API conversations.

use crate::import::{
    image_from_base64, image_from_url, malformed, text_of, Grouper, ImportError, ImportLabels,
    ImportedConversation,
};
use crate::l0::{ContentAtom, ProviderTarget, TurnPartRole};
use serde_json::Value;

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
                            let atom = anthropic_image(&block["source"], &bpath)?;
                            g.push(TurnPartRole::UserText, labels.user.clone(), atom);
                        }
                        "document" => {
                            let atom = anthropic_document(&block["source"], &bpath)?;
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
                            if !block["input"].is_object() {
                                return Err(malformed(
                                    &format!("{bpath}.input"),
                                    "expected a JSON object",
                                ));
                            }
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

fn anthropic_image(src: &Value, path: &str) -> Result<ContentAtom, ImportError> {
    match src["type"].as_str() {
        Some("base64") => image_from_base64(
            path,
            src["media_type"].as_str().unwrap_or(""),
            src["data"].as_str().unwrap_or(""),
        ),
        Some("url") => image_from_url(path, src["url"].as_str().unwrap_or("")),
        _ => Err(malformed(path, "unknown image source")),
    }
}

fn anthropic_document(src: &Value, path: &str) -> Result<ContentAtom, ImportError> {
    match src["type"].as_str() {
        Some("base64") => {
            let mime = src["media_type"].as_str().unwrap_or("");
            if mime != "application/pdf" {
                return Err(malformed(
                    &format!("{path}.media_type"),
                    format!("expected application/pdf, got `{mime}`"),
                ));
            }
            let data = src["data"].as_str().unwrap_or("");
            if data.len() > crate::media::MAX_PDF_BASE64_LEN {
                return Err(malformed(
                    path,
                    format!(
                        "{} base64 bytes; the limit is {}",
                        data.len(),
                        crate::media::MAX_PDF_BASE64_LEN
                    ),
                ));
            }
            let bytes =
                crate::media::base64_decode(data).map_err(|e| malformed(path, e.to_string()))?;
            ContentAtom::pdf_bytes(&bytes, None).map_err(|e| malformed(path, e.to_string()))
        }
        Some("url") => {
            if let Some(mime) = src.get("media_type").filter(|v| !v.is_null()) {
                if mime.as_str() != Some("application/pdf") {
                    return Err(malformed(
                        &format!("{path}.media_type"),
                        "expected application/pdf",
                    ));
                }
            }
            let url = src["url"].as_str().unwrap_or("");
            ContentAtom::pdf_url(url, None).map_err(|e| malformed(path, e.to_string()))
        }
        _ => Err(malformed(path, "unknown document source")),
    }
}

fn anthropic_tool_result_content(content: &Value, path: &str) -> Result<ContentAtom, ImportError> {
    match content {
        Value::Null => Ok(ContentAtom::Text(String::new())),
        Value::String(s) => Ok(ContentAtom::Text(s.clone())),
        Value::Array(blocks) => {
            if blocks.len() == 1 && blocks[0]["type"].as_str() == Some("image") {
                return anthropic_image(&blocks[0]["source"], &format!("{path}.content[0]"));
            }
            if blocks.len() == 1 && blocks[0]["type"].as_str() == Some("document") {
                return anthropic_document(&blocks[0]["source"], &format!("{path}.content[0]"));
            }
            let mut texts = Vec::new();
            let mut first_media: Option<ContentAtom> = None;
            for (i, b) in blocks.iter().enumerate() {
                let ipath = format!("{path}.content[{i}]");
                match b["type"].as_str() {
                    Some("text") => texts.push(text_of(&b["text"], &ipath)?),
                    Some("image") if first_media.is_none() => {
                        first_media = Some(anthropic_image(&b["source"], &ipath)?);
                    }
                    Some("document") if first_media.is_none() => {
                        first_media = Some(anthropic_document(&b["source"], &ipath)?);
                    }
                    Some("image" | "document") => {
                        return Err(ImportError::UnsupportedContent {
                            path: ipath,
                            kind: "multiple media blocks in a single tool_result".to_string(),
                        })
                    }
                    other => {
                        return Err(ImportError::UnsupportedContent {
                            path: ipath,
                            kind: format!("tool_result {}", other.unwrap_or("?")),
                        })
                    }
                }
            }
            if let Some(media) = first_media {
                if !texts.is_empty() {
                    return Err(ImportError::UnsupportedContent {
                        path: path.to_string(),
                        kind: "mixed text and media in a single tool_result".to_string(),
                    });
                }
                return Ok(media);
            }
            Ok(ContentAtom::Text(texts.join("\n")))
        }
        _ => Err(malformed(
            path,
            "tool_result content must be a string or an array",
        )),
    }
}
