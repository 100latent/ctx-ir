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
    } else if mime.to_ascii_lowercase().starts_with("audio/") {
        if data.len() > crate::media::MAX_AUDIO_BASE64_LEN {
            return Err(malformed(
                path,
                format!(
                    "{} base64 bytes; the limit is {}",
                    data.len(),
                    crate::media::MAX_AUDIO_BASE64_LEN
                ),
            ));
        }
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
    match mime {
        Some(m) if m.eq_ignore_ascii_case("application/pdf") => {
            ContentAtom::pdf_url(uri, None).map_err(|e| malformed(path, e.to_string()))
        }
        Some(m) if m.to_ascii_lowercase().starts_with("image/") => {
            let m_lower = m.to_ascii_lowercase();
            ContentAtom::image_url(uri, Some(&m_lower), None).map_err(|e| match e {
                crate::media::MediaError::UnsupportedMimeType(kind) => {
                    ImportError::UnsupportedContent {
                        path: path.to_string(),
                        kind,
                    }
                }
                other => malformed(path, other.to_string()),
            })
        }
        Some(other) => Err(ImportError::UnsupportedContent {
            path: path.to_string(),
            kind: other.to_string(),
        }),
        None => image_from_url(path, uri),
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
    if let Some(sys) = system_instruction.filter(|v| !v.is_null()) {
        let parts = sys
            .get("parts")
            .and_then(Value::as_array)
            .ok_or_else(|| malformed("systemInstruction.parts", "expected an array"))?;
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

    let mut g = Grouper::new(labels);
    let mut pending_by_name: HashMap<String, VecDeque<String>> = HashMap::new();
    let mut used_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut call_seq = 0u32;

    for (ci, content) in list.iter().enumerate() {
        let path = format!("contents[{ci}]");
        let role = content.get("role").and_then(Value::as_str).unwrap_or("");
        let parts = content
            .get("parts")
            .and_then(Value::as_array)
            .ok_or_else(|| malformed(&format!("{path}.parts"), "expected an array"))?;

        if role == "user" {
            let opens_with_result = parts
                .first()
                .is_some_and(|p| p.get("functionResponse").is_some());
            if !opens_with_result {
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
            let sig = ["thoughtSignature", "thought_signature"]
                .iter()
                .find_map(|k| part[*k].as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let is_thought = part
                .get("thought")
                .and_then(Value::as_bool)
                .unwrap_or(false);

            if is_thought {
                if role != "model" {
                    return Err(malformed(
                        &ppath,
                        "thought part is only valid for role `model`",
                    ));
                }
                let text = match part.get("text") {
                    None | Some(Value::Null) => String::new(),
                    Some(Value::String(s)) => s.clone(),
                    Some(_) => {
                        return Err(malformed(&format!("{ppath}.text"), "expected a string"))
                    }
                };
                if let Some(s) = sig {
                    let item = serde_json::json!({
                        "text": text,
                        "thought": true,
                        "thoughtSignature": s,
                    });
                    g.push(
                        TurnPartRole::AssistantReasoning {
                            origin: ProviderTarget::Gemini,
                            redacted: true,
                            signature: None,
                        },
                        labels.assistant.clone(),
                        ContentAtom::TypedJson(item),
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
                if role != "model" {
                    return Err(malformed(
                        &ppath,
                        "functionCall part is only valid for role `model`",
                    ));
                }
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
                let id = match fc
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    Some(explicit) => explicit.to_string(),
                    None => loop {
                        call_seq += 1;
                        let candidate = format!("gemini-call-{call_seq}");
                        if !used_ids.contains(&candidate) {
                            break candidate;
                        }
                    },
                };
                used_ids.insert(id.clone());
                let args = match fc.get("args") {
                    None | Some(Value::Null) => serde_json::json!({}),
                    Some(v @ Value::Object(_)) => v.clone(),
                    Some(_) => {
                        return Err(malformed(
                            &format!("{ppath}.functionCall.args"),
                            "expected a JSON object",
                        ))
                    }
                };
                pending_by_name
                    .entry(name.clone())
                    .or_default()
                    .push_back(id.clone());
                g.tool_call(id, name, args);
                continue;
            }

            if let Some(fr) = part.get("functionResponse") {
                if role != "user" {
                    return Err(malformed(
                        &ppath,
                        "functionResponse part is only valid for role `user`",
                    ));
                }
                let name = text_of(&fr["name"], &format!("{ppath}.functionResponse.name"))?;
                let explicit_id = fr
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let id = if let Some(eid) = explicit_id {
                    if let Some(q) = pending_by_name.get_mut(&name) {
                        if let Some(pos) = q.iter().position(|x| x == &eid) {
                            q.remove(pos);
                        }
                    }
                    eid
                } else {
                    pending_by_name
                        .get_mut(&name)
                        .and_then(VecDeque::pop_front)
                        .ok_or_else(|| ImportError::UnknownToolCall {
                            path: ppath.clone(),
                            call_id: name.clone(),
                        })?
                };
                let resp = fr.get("response").unwrap_or(&Value::Null);
                let is_error = resp
                    .get("is_error")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let fr_part = match fr.get("parts") {
                    None | Some(Value::Null) => None,
                    Some(Value::Array(arr)) if arr.is_empty() => None,
                    Some(Value::Array(arr)) if arr.len() == 1 => Some(&arr[0]),
                    Some(Value::Array(_)) => {
                        return Err(ImportError::UnsupportedContent {
                            path: format!("{ppath}.functionResponse.parts"),
                            kind: "multiple parts in functionResponse".into(),
                        })
                    }
                    Some(_) => {
                        return Err(malformed(
                            &format!("{ppath}.functionResponse.parts"),
                            "expected an array",
                        ))
                    }
                };
                let atom = if let Some(media_part) = fr_part {
                    let is_wrapper = match resp.get("content") {
                        None | Some(Value::Null) => true,
                        Some(Value::String(s)) => {
                            s.starts_with("<retrieved-data ") && s.ends_with("</retrieved-data>")
                        }
                        Some(_) => false,
                    };
                    if !is_wrapper {
                        return Err(ImportError::UnsupportedContent {
                            path: format!("{ppath}.functionResponse"),
                            kind: "mixed response.content and media parts in functionResponse"
                                .into(),
                        });
                    }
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
                        return Err(ImportError::UnsupportedContent {
                            path: format!("{ppath}.functionResponse.parts[0]"),
                            kind: "unsupported functionResponse part".into(),
                        });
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
                if role != "user" {
                    return Err(malformed(
                        &ppath,
                        "inlineData part is only valid for role `user`",
                    ));
                }
                let mime = text_of(&inline["mimeType"], &format!("{ppath}.inlineData.mimeType"))?;
                let data = text_of(&inline["data"], &format!("{ppath}.inlineData.data"))?;
                let atom = gemini_inline_media(&ppath, &mime, &data)?;
                g.push(TurnPartRole::UserText, labels.user.clone(), atom);
                continue;
            }

            if let Some(file) = part.get("fileData") {
                if role != "user" {
                    return Err(malformed(
                        &ppath,
                        "fileData part is only valid for role `user`",
                    ));
                }
                let uri = text_of(&file["fileUri"], &format!("{ppath}.fileData.fileUri"))?;
                let mime = file.get("mimeType").and_then(Value::as_str);
                let atom = gemini_file_media(&ppath, &uri, mime)?;
                g.push(TurnPartRole::UserText, labels.user.clone(), atom);
                continue;
            }

            if let Some(t) = part.get("text").and_then(Value::as_str) {
                if role == "model" {
                    if let Some(s) = sig {
                        if t.is_empty() {
                            let item = serde_json::json!({
                                "text": "",
                                "thoughtSignature": s,
                            });
                            g.push(
                                TurnPartRole::AssistantReasoning {
                                    origin: ProviderTarget::Gemini,
                                    redacted: true,
                                    signature: None,
                                },
                                labels.assistant.clone(),
                                ContentAtom::TypedJson(item),
                            );
                            continue;
                        }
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
