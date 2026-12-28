//! Imports Gemini `generateContent` `contents` arrays into L0 history.

use crate::import::{
    image_from_base64, image_from_url, malformed, text_of, Grouper, ImportError, ImportLabels,
    ImportedConversation,
};
use crate::l0::{ContentAtom, ProviderTarget, TurnPartRole};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};

/// Imports a Gemini `contents` array and optional `systemInstruction` object.
/// Pre-Gemini-3 `functionCall`/`functionResponse` parts without `id` are paired
/// deterministically in FIFO order by tool name.
fn gemini_inline_media(path: &str, mime: &str, data: &str) -> Result<ContentAtom, ImportError> {
    if mime.eq_ignore_ascii_case("application/pdf") {
        let bytes =
            crate::media::base64_decode(data).map_err(|e| malformed(path, e.to_string()))?;
        ContentAtom::pdf_bytes(&bytes, None).map_err(|e| malformed(path, e.to_string()))
    } else if mime.to_ascii_lowercase().starts_with("audio/") {
        let bytes =
            crate::media::base64_decode(data).map_err(|e| malformed(path, e.to_string()))?;
        ContentAtom::audio_bytes(mime, &bytes).map_err(|e| malformed(path, e.to_string()))
    } else {
        image_from_base64(path, mime, data)
    }
}

fn gemini_file_media(
    path: &str,
    uri: &str,
    mime: Option<&str>,
) -> Result<ContentAtom, ImportError> {
    if mime.is_some_and(|m| m.eq_ignore_ascii_case("application/pdf")) {
        ContentAtom::pdf_url(uri, None).map_err(|e| malformed(path, e.to_string()))
    } else if let Some(m) = mime {
        ContentAtom::image_url(uri, Some(m), None).map_err(|e| malformed(path, e.to_string()))
    } else {
        image_from_url(path, uri)
    }
}

pub fn import_gemini_contents(
    contents: &Value,
    system_instruction: Option<&Value>,
    labels: &ImportLabels,
) -> Result<ImportedConversation, ImportError> {
    let list = contents
        .as_array()
        .ok_or_else(|| malformed("contents", "expected an array"))?;
    let mut system = Vec::new();
    if let Some(sys) = system_instruction {
        if let Some(parts) = sys.get("parts").and_then(Value::as_array) {
            for (i, p) in parts.iter().enumerate() {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    system.push(t.to_string());
                } else {
                    return Err(ImportError::UnsupportedContent {
                        path: format!("systemInstruction.parts[{i}]"),
                        kind: "non-text systemInstruction part".into(),
                    });
                }
            }
        }
    }

    let mut g = Grouper::new(labels);
    let mut pending_by_name: HashMap<String, VecDeque<String>> = HashMap::new();
    let mut call_seq = 0u32;

    for (ci, content) in list.iter().enumerate() {
        let path = format!("contents[{ci}]");
        let role = content.get("role").and_then(Value::as_str).unwrap_or("");
        let parts = content
            .get("parts")
            .and_then(Value::as_array)
            .ok_or_else(|| malformed(&format!("{path}.parts"), "expected an array"))?;

        if role == "user" {
            let has_non_func = parts.iter().any(|p| p.get("functionResponse").is_none());
            if has_non_func {
                g.start_turn();
            }
        } else if role != "model" {
            return Err(malformed(
                &format!("{path}.role"),
                format!("unknown role `{role}`"),
            ));
        }

        for (pi, part) in parts.iter().enumerate() {
            let ppath = format!("{path}.parts[{pi}]");
            let sig = part
                .get("thoughtSignature")
                .or_else(|| part.get("thought_signature"))
                .and_then(Value::as_str)
                .map(str::to_string);
            let is_thought = part
                .get("thought")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            if is_thought {
                let text = part
                    .get("text")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                if let Some(s) = sig {
                    g.push(
                        TurnPartRole::AssistantReasoning {
                            origin: ProviderTarget::Gemini,
                            redacted: false,
                            signature: Some(s),
                        },
                        labels.assistant.clone(),
                        text.into(),
                    );
                } else if !text.is_empty() {
                    g.push(
                        TurnPartRole::AssistantReasoning {
                            origin: ProviderTarget::Gemini,
                            redacted: false,
                            signature: None,
                        },
                        labels.assistant.clone(),
                        text.into(),
                    );
                }
                continue;
            }

            if let Some(fc) = part.get("functionCall") {
                if let Some(s) = sig {
                    g.push(
                        TurnPartRole::AssistantReasoning {
                            origin: ProviderTarget::Gemini,
                            redacted: false,
                            signature: Some(s),
                        },
                        labels.assistant.clone(),
                        ContentAtom::Text(String::new()),
                    );
                }
                let name = text_of(&fc["name"], &format!("{ppath}.functionCall.name"))?;
                let id = fc
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| {
                        call_seq += 1;
                        format!("gemini-call-{call_seq}")
                    });
                let args = fc
                    .get("args")
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                pending_by_name
                    .entry(name.clone())
                    .or_default()
                    .push_back(id.clone());
                g.tool_call(id, name, args);
                continue;
            }

            if let Some(fr) = part.get("functionResponse") {
                let name = text_of(&fr["name"], &format!("{ppath}.functionResponse.name"))?;
                let id = fr
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| pending_by_name.get_mut(&name).and_then(VecDeque::pop_front))
                    .ok_or_else(|| ImportError::UnknownToolCall {
                        path: ppath.clone(),
                        call_id: name.clone(),
                    })?;
                let resp = fr.get("response").unwrap_or(&Value::Null);
                let is_error = resp
                    .get("is_error")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let atom = if let Some(media_part) = fr
                    .get("parts")
                    .and_then(Value::as_array)
                    .and_then(|arr| arr.first())
                {
                    if let Some(inline) = media_part.get("inlineData") {
                        let mime = text_of(
                            &inline["mimeType"],
                            &format!("{ppath}.functionResponse.parts[0].inlineData.mimeType"),
                        )?;
                        let data = text_of(
                            &inline["data"],
                            &format!("{ppath}.functionResponse.parts[0].inlineData.data"),
                        )?;
                        gemini_inline_media(&ppath, &mime, &data)?
                    } else if let Some(file) = media_part.get("fileData") {
                        let uri = text_of(
                            &file["fileUri"],
                            &format!("{ppath}.functionResponse.parts[0].fileData.fileUri"),
                        )?;
                        let mime = file.get("mimeType").and_then(Value::as_str);
                        gemini_file_media(&ppath, &uri, mime)?
                    } else {
                        match resp.get("content") {
                            Some(Value::String(s)) => ContentAtom::Text(s.clone()),
                            Some(other) => ContentAtom::TypedJson(other.clone()),
                            None => ContentAtom::TypedJson(resp.clone()),
                        }
                    }
                } else {
                    match resp.get("content") {
                        Some(Value::String(s)) => ContentAtom::Text(s.clone()),
                        Some(other) => ContentAtom::TypedJson(other.clone()),
                        None => ContentAtom::TypedJson(resp.clone()),
                    }
                };
                g.tool_result(&ppath, id, atom, is_error)?;
                continue;
            }

            if let Some(inline) = part.get("inlineData") {
                let mime = text_of(&inline["mimeType"], &format!("{ppath}.inlineData.mimeType"))?;
                let data = text_of(&inline["data"], &format!("{ppath}.inlineData.data"))?;
                let atom = gemini_inline_media(&ppath, &mime, &data)?;
                g.push(TurnPartRole::UserText, labels.user.clone(), atom);
                continue;
            }

            if let Some(file) = part.get("fileData") {
                let uri = text_of(&file["fileUri"], &format!("{ppath}.fileData.fileUri"))?;
                let mime = file.get("mimeType").and_then(Value::as_str);
                let atom = gemini_file_media(&ppath, &uri, mime)?;
                g.push(TurnPartRole::UserText, labels.user.clone(), atom);
                continue;
            }

            if let Some(t) = part.get("text").and_then(Value::as_str) {
                if role == "model" {
                    if let Some(s) = sig {
                        g.push(
                            TurnPartRole::AssistantReasoning {
                                origin: ProviderTarget::Gemini,
                                redacted: false,
                                signature: Some(s),
                            },
                            labels.assistant.clone(),
                            ContentAtom::Text(String::new()),
                        );
                    }
                    g.push(
                        TurnPartRole::AssistantText,
                        labels.assistant.clone(),
                        t.to_string().into(),
                    );
                } else {
                    g.push(
                        TurnPartRole::UserText,
                        labels.user.clone(),
                        t.to_string().into(),
                    );
                }
                continue;
            }

            return Err(ImportError::UnsupportedContent {
                path: ppath,
                kind: "unrecognized Gemini part".into(),
            });
        }
    }

    g.finish(system)
}
