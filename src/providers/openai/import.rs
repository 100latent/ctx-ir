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
                                "file" => {
                                    let data = part["file"]["file_data"].as_str().unwrap_or("");
                                    let b64 = data
                                        .strip_prefix("data:application/pdf;base64,")
                                        .unwrap_or(data);
                                    if b64.len() > crate::media::MAX_PDF_BASE64_LEN {
                                        return Err(malformed(
                                            &ppath,
                                            format!(
                                                "{} base64 bytes; the limit is {}",
                                                b64.len(),
                                                crate::media::MAX_PDF_BASE64_LEN
                                            ),
                                        ));
                                    }
                                    let bytes = crate::media::base64_decode(b64)
                                        .map_err(|e| malformed(&ppath, e.to_string()))?;
                                    let atom = ContentAtom::pdf_bytes(&bytes, None)
                                        .map_err(|e| malformed(&ppath, e.to_string()))?;
                                    g.push(TurnPartRole::UserText, labels.user.clone(), atom);
                                }
                                "input_audio" => {
                                    let data = part["input_audio"]["data"].as_str().unwrap_or("");
                                    let mime = match part["input_audio"]["format"].as_str() {
                                        Some("wav") => "audio/wav",
                                        Some("mp3") => "audio/mpeg",
                                        _ => {
                                            return Err(malformed(
                                                &ppath,
                                                "input_audio format must be wav or mp3",
                                            ))
                                        }
                                    };
                                    if data.len() > crate::media::MAX_AUDIO_BASE64_LEN {
                                        return Err(malformed(
                                            &ppath,
                                            format!(
                                                "{} base64 bytes; the limit is {}",
                                                data.len(),
                                                crate::media::MAX_AUDIO_BASE64_LEN
                                            ),
                                        ));
                                    }
                                    let bytes = crate::media::base64_decode(data)
                                        .map_err(|e| malformed(&ppath, e.to_string()))?;
                                    let atom = ContentAtom::audio_bytes(mime, &bytes)
                                        .map_err(|e| malformed(&ppath, e.to_string()))?;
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
                if let Some(reasoning) = msg
                    .get("reasoning_content")
                    .or_else(|| msg.get("reasoning"))
                    .and_then(Value::as_str)
                {
                    if !reasoning.is_empty() {
                        g.push(
                            TurnPartRole::AssistantReasoning {
                                origin: crate::l0::ProviderTarget::OpenAI,
                                redacted: false,
                                signature: None,
                            },
                            labels.assistant.clone(),
                            reasoning.to_string().into(),
                        );
                    }
                }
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
                if let Some(refusal) = msg.get("refusal").and_then(Value::as_str) {
                    if !refusal.is_empty() {
                        g.push(
                            TurnPartRole::AssistantText,
                            labels.assistant.clone(),
                            refusal.to_string().into(),
                        );
                    }
                }
                if let Some(calls) = msg.get("tool_calls").filter(|v| !v.is_null()) {
                    let calls = calls.as_array().ok_or_else(|| {
                        malformed(&format!("{path}.tool_calls"), "expected an array")
                    })?;
                    for (ci, call) in calls.iter().enumerate() {
                        let cpath = format!("{path}.tool_calls[{ci}]");
                        match call["type"].as_str() {
                            Some("function") => {}
                            Some(other) => {
                                return Err(ImportError::UnsupportedContent {
                                    path: format!("{cpath}.type"),
                                    kind: other.to_string(),
                                })
                            }
                            None => {
                                return Err(malformed(
                                    &format!("{cpath}.type"),
                                    "expected `function`",
                                ))
                            }
                        }
                        let id = text_of(&call["id"], &format!("{cpath}.id"))?;
                        let name =
                            text_of(&call["function"]["name"], &format!("{cpath}.function.name"))?;
                        let args = parse_openai_tool_args(
                            &call["function"]["arguments"],
                            &format!("{cpath}.function.arguments"),
                        )?;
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

fn parse_openai_tool_args(val: &Value, path: &str) -> Result<Value, ImportError> {
    let raw = match val {
        Value::Null => "",
        Value::String(s) => s.as_str(),
        _ => return Err(malformed(path, "expected a JSON string")),
    };
    let text = if raw.trim().is_empty() { "{}" } else { raw };
    match serde_json::from_str::<Value>(text) {
        Ok(v @ Value::Object(_)) => Ok(v),
        Ok(_) => Err(malformed(path, "tool arguments must be a JSON object")),
        Err(e) => Err(malformed(path, e.to_string())),
    }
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

fn openai_responses_input_file(p: &Value, path: &str) -> Result<ContentAtom, ImportError> {
    if let Some(url) = p["file_url"].as_str() {
        ContentAtom::pdf_url(url, None).map_err(|e| malformed(path, e.to_string()))
    } else {
        let data = p["file_data"].as_str().unwrap_or("");
        let b64 = data
            .strip_prefix("data:application/pdf;base64,")
            .unwrap_or(data);
        if b64.len() > crate::media::MAX_PDF_BASE64_LEN {
            return Err(malformed(
                path,
                format!(
                    "{} base64 bytes; the limit is {}",
                    b64.len(),
                    crate::media::MAX_PDF_BASE64_LEN
                ),
            ));
        }
        let bytes = crate::media::base64_decode(b64).map_err(|e| malformed(path, e.to_string()))?;
        ContentAtom::pdf_bytes(&bytes, None).map_err(|e| malformed(path, e.to_string()))
    }
}

/// Imports an OpenAI Responses API `input` (or `output`) item array into [`ImportedConversation`].
/// `developer`/`system` items and optional `instructions` land in [`ImportedConversation::system`].
pub fn import_openai_responses(
    items: &Value,
    instructions: Option<&Value>,
    labels: &ImportLabels,
) -> Result<ImportedConversation, ImportError> {
    let list = items
        .as_array()
        .ok_or_else(|| malformed("items", "expected an array"))?;
    let mut system = Vec::new();
    if let Some(instr) = instructions {
        if !instr.is_null() {
            system.push(text_of(instr, "instructions")?);
        }
    }
    let mut g = Grouper::new(labels);
    for (idx, item) in list.iter().enumerate() {
        let path = format!("items[{idx}]");
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
        match item_type {
            "reasoning" => {
                g.push(
                    TurnPartRole::AssistantReasoning {
                        origin: crate::l0::ProviderTarget::OpenAiResponses,
                        redacted: true,
                        signature: None,
                    },
                    labels.assistant.clone(),
                    ContentAtom::TypedJson(item.clone()),
                );
            }
            "function_call" => {
                let call_id = text_of(&item["call_id"], &format!("{path}.call_id"))?;
                let name = text_of(&item["name"], &format!("{path}.name"))?;
                let args =
                    parse_openai_tool_args(&item["arguments"], &format!("{path}.arguments"))?;
                g.tool_call(call_id, name, args);
            }
            "function_call_output" => {
                let call_id = text_of(&item["call_id"], &format!("{path}.call_id"))?;
                let atom = match &item["output"] {
                    Value::String(s) => ContentAtom::Text(s.clone()),
                    Value::Array(parts) => {
                        let mut texts = Vec::new();
                        let mut first_media = None;
                        for (pi, p) in parts.iter().enumerate() {
                            let ppath = format!("{path}.output[{pi}]");
                            match p["type"].as_str().unwrap_or("") {
                                "input_text" | "output_text" | "text" => {
                                    texts.push(text_of(&p["text"], &ppath)?)
                                }
                                "input_image" if first_media.is_none() => {
                                    let url = p["image_url"].as_str().unwrap_or("");
                                    first_media = Some(image_from_url(&ppath, url)?);
                                }
                                "input_file" if first_media.is_none() => {
                                    first_media = Some(openai_responses_input_file(p, &ppath)?);
                                }
                                other => {
                                    return Err(ImportError::UnsupportedContent {
                                        path: ppath,
                                        kind: other.to_string(),
                                    })
                                }
                            }
                        }
                        if let Some(media) = first_media {
                            if !texts.is_empty() {
                                return Err(ImportError::UnsupportedContent {
                                    path: format!("{path}.output"),
                                    kind: "mixed text and media in function_call_output"
                                        .to_string(),
                                });
                            }
                            media
                        } else {
                            ContentAtom::Text(texts.join("\n"))
                        }
                    }
                    _ => {
                        return Err(malformed(
                            &format!("{path}.output"),
                            "expected string or array",
                        ))
                    }
                };
                g.tool_result(&path, call_id, atom, false)?;
            }
            "message" | "" => {
                let role = item.get("role").and_then(Value::as_str).unwrap_or("");
                match role {
                    "system" | "developer" => {
                        system.push(openai_text(&item["content"], &format!("{path}.content"))?);
                    }
                    "user" => {
                        g.start_turn();
                        match &item["content"] {
                            Value::String(s) => g.push(
                                TurnPartRole::UserText,
                                labels.user.clone(),
                                s.clone().into(),
                            ),
                            Value::Array(parts) => {
                                for (pi, p) in parts.iter().enumerate() {
                                    let ppath = format!("{path}.content[{pi}]");
                                    match p["type"].as_str().unwrap_or("") {
                                        "input_text" | "text" => {
                                            let t = text_of(&p["text"], &ppath)?;
                                            g.push(
                                                TurnPartRole::UserText,
                                                labels.user.clone(),
                                                t.into(),
                                            );
                                        }
                                        "input_image" => {
                                            let url = p["image_url"].as_str().unwrap_or("");
                                            let atom = image_from_url(&ppath, url)?;
                                            g.push(
                                                TurnPartRole::UserText,
                                                labels.user.clone(),
                                                atom,
                                            );
                                        }
                                        "input_file" => {
                                            let atom = openai_responses_input_file(p, &ppath)?;
                                            g.push(
                                                TurnPartRole::UserText,
                                                labels.user.clone(),
                                                atom,
                                            );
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
                    "assistant" => match &item["content"] {
                        Value::String(s) if !s.is_empty() => g.push(
                            TurnPartRole::AssistantText,
                            labels.assistant.clone(),
                            s.clone().into(),
                        ),
                        Value::Array(parts) => {
                            for (pi, p) in parts.iter().enumerate() {
                                let ppath = format!("{path}.content[{pi}]");
                                match p["type"].as_str().unwrap_or("") {
                                    "output_text" | "text" => {
                                        let t = text_of(&p["text"], &ppath)?;
                                        g.push(
                                            TurnPartRole::AssistantText,
                                            labels.assistant.clone(),
                                            t.into(),
                                        );
                                    }
                                    "refusal" => {
                                        let t = text_of(&p["refusal"], &ppath)?;
                                        g.push(
                                            TurnPartRole::AssistantText,
                                            labels.assistant.clone(),
                                            t.into(),
                                        );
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
                        Value::String(_) | Value::Null => {}
                        _ => {
                            return Err(malformed(
                                &format!("{path}.content"),
                                "expected a string, array, or null",
                            ))
                        }
                    },
                    other => {
                        return Err(malformed(
                            &format!("{path}.role"),
                            format!("unknown role `{other}`"),
                        ))
                    }
                }
            }
            other => {
                return Err(ImportError::UnsupportedContent {
                    path,
                    kind: other.to_string(),
                })
            }
        }
    }
    g.finish(system)
}
