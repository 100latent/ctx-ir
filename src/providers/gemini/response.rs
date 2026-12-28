//! Gemini `generateContent` replies.

use crate::response::{
    malformed, provider_error, unsupported, Reasoning, Reply, ReplyPart, ResponseError, StopReason,
    StreamDelta, TokenUsage,
};
use serde_json::{json, Value};

pub(crate) fn parse(body: &Value) -> Result<Reply, ResponseError> {
    if !body["error"].is_null() {
        return Err(provider_error(&body["error"]));
    }
    let owned = |v: &Value| v.as_str().map(str::to_string);
    let mut reply = Reply {
        id: owned(&body["responseId"]),
        model: owned(&body["modelVersion"]),
        parts: Vec::new(),
        stop_reason: StopReason::Refusal,
        usage: usage(&body["usageMetadata"]),
        citations: Vec::new(),
        server_tool_exchanges: Vec::new(),
    };
    let candidate = match body["candidates"].as_array().map(Vec::as_slice) {
        Some([one]) => one,
        Some([_, _, ..]) => return Err(unsupported("candidates", "more than one candidate")),
        // A blocked prompt has no candidate.
        _ if body["promptFeedback"]["blockReason"].is_string() => return Ok(reply),
        _ => return Err(malformed("candidates", "expected one candidate")),
    };
    // Absent when the candidate was blocked or ran out of tokens while thinking.
    if let Some(gm) = candidate.get("groundingMetadata").filter(|v| v.is_object()) {
        reply
            .server_tool_exchanges
            .push(crate::response::ServerToolExchange::new(
                "grounding",
                gm.clone(),
            ));
        if let Some(chunks) = gm.get("groundingChunks").and_then(Value::as_array) {
            for ch in chunks {
                if let Some(web) = ch.get("web") {
                    reply.citations.push(crate::response::Citation::new(
                        web["title"].as_str().map(str::to_string),
                        web["uri"].as_str().map(str::to_string),
                        None,
                    ));
                }
            }
        }
    }
    if let Some(ucm) = candidate
        .get("urlContextMetadata")
        .filter(|v| v.is_object())
    {
        reply
            .server_tool_exchanges
            .push(crate::response::ServerToolExchange::new(
                "url_context",
                ucm.clone(),
            ));
        if let Some(urls) = ucm.get("urlMetadata").and_then(Value::as_array) {
            for entry in urls {
                if let Some(url) = entry.get("retrievedUrl").and_then(Value::as_str) {
                    reply.citations.push(crate::response::Citation::new(
                        None,
                        Some(url.to_string()),
                        None,
                    ));
                }
            }
        }
    }
    let parts = candidate["content"]["parts"].as_array();
    for (i, part) in parts.into_iter().flatten().enumerate() {
        if part.get("executableCode").is_some() || part.get("codeExecutionResult").is_some() {
            let kind = if part.get("executableCode").is_some() {
                "executableCode"
            } else {
                "codeExecutionResult"
            };
            reply
                .server_tool_exchanges
                .push(crate::response::ServerToolExchange::new(kind, part.clone()));
            continue;
        }
        reply.parts.push(parse_part(part, i)?);
    }
    reply.stop_reason = match candidate["finishReason"].as_str() {
        Some("STOP") => StopReason::EndTurn,
        Some("MAX_TOKENS") => StopReason::MaxTokens,
        Some(
            "SAFETY" | "RECITATION" | "LANGUAGE" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII"
            | "IMAGE_SAFETY" | "ESCALATION",
        ) => StopReason::Refusal,
        Some(other) => StopReason::Other(other.to_string()),
        None => return Err(malformed("candidates[0].finishReason", "expected a string")),
    };
    // Gemini ends in STOP whether or not it calls a function.
    Ok(reply.normalize_tool_use())
}

fn parse_part(part: &Value, i: usize) -> Result<ReplyPart, ResponseError> {
    let path = format!("candidates[0].content.parts[{i}]");
    let signature = signature(part);
    if let Some(call) = part.get("functionCall") {
        // Arguments in pieces: a stream option ctx-ir does not model.
        if !call["partialArgs"].is_null() || call["willContinue"] == true {
            return Err(unsupported(path, "partial functionCall"));
        }
        return Ok(ReplyPart::Call {
            id: call["id"].as_str().map(str::to_string),
            name: call["name"].as_str().unwrap_or("").to_string(),
            arguments: match &call["args"] {
                Value::Null => Ok(json!({})),
                args @ Value::Object(_) => Ok(args.clone()),
                _ => Err("functionCall.args is not an object".into()),
            },
            bound: signature.map(Reasoning::bound),
        });
    }
    let Some(text) = part["text"].as_str() else {
        let kind = part
            .as_object()
            .and_then(|m| m.keys().find(|k| !k.starts_with("thought")))
            .map_or("empty part", String::as_str);
        return Err(unsupported(path, kind));
    };
    let thought = part["thought"] == true;
    Ok(match signature {
        // A signature on a part with no answer text must go back on a part of its own.
        Some(sig) if thought || text.is_empty() => {
            let mut item = json!({"text": text, "thoughtSignature": sig});
            if thought {
                item["thought"] = true.into();
            }
            ReplyPart::Reasoning(Reasoning::verbatim(&item))
        }
        None if thought => ReplyPart::Reasoning(Reasoning::summary(text)),
        signature => ReplyPart::Text {
            text: text.to_string(),
            bound: signature.map(Reasoning::bound),
        },
    })
}

/// The part's thought signature. Some documented examples spell the field in snake case.
fn signature(part: &Value) -> Option<&str> {
    ["thoughtSignature", "thought_signature"]
        .iter()
        .find_map(|k| part[*k].as_str())
        .filter(|s| !s.is_empty())
}

fn usage(u: &Value) -> Option<TokenUsage> {
    let n = |k: &str| u[k].as_u64().unwrap_or(0);
    u.is_object().then(|| TokenUsage {
        input_tokens: n("promptTokenCount").saturating_add(n("toolUsePromptTokenCount")),
        cached_input_tokens: n("cachedContentTokenCount"),
        cache_write_tokens: 0,
        output_tokens: n("candidatesTokenCount").saturating_add(n("thoughtsTokenCount")),
        reasoning_tokens: n("thoughtsTokenCount"),
    })
}

fn merge_metadata(slot: &mut Option<Value>, incoming: &Value, array_key: &str) {
    if let Some(existing) = slot.as_mut().and_then(Value::as_object_mut) {
        if let Some(inc_obj) = incoming.as_object() {
            for (k, v) in inc_obj {
                if k == array_key {
                    if let Some(inc_arr) = v.as_array() {
                        let entry = existing
                            .entry(k.clone())
                            .or_insert_with(|| Value::Array(Vec::new()));
                        if let Some(dst) = entry.as_array_mut() {
                            dst.extend(inc_arr.iter().cloned());
                        } else {
                            *entry = Value::Array(inc_arr.clone());
                        }
                        continue;
                    }
                }
                existing.insert(k.clone(), v.clone());
            }
        }
    } else {
        *slot = Some(incoming.clone());
    }
}

/// Joins the chunks of a stream, each a partial response, into one body.
#[derive(Default)]
pub(crate) struct StreamAccumulator {
    body: Value,
    parts: Vec<Value>,
    finish_reason: Option<Value>,
    grounding_metadata: Option<Value>,
    url_context_metadata: Option<Value>,
}

impl StreamAccumulator {
    pub fn event(&mut self, e: &Value, out: &mut Vec<StreamDelta>) -> Result<(), ResponseError> {
        if !e["error"].is_null() {
            return Err(provider_error(&e["error"]));
        }
        for key in [
            "responseId",
            "modelVersion",
            "usageMetadata",
            "promptFeedback",
        ] {
            if !e[key].is_null() {
                self.body[key] = e[key].clone();
            }
        }
        let candidates = e["candidates"].as_array().map_or(&[][..], Vec::as_slice);
        for candidate in candidates {
            if candidate["index"].as_u64().unwrap_or(0) != 0 {
                return Err(unsupported("candidates", "more than one candidate"));
            }
            if candidate["finishReason"].is_string() {
                self.finish_reason = Some(candidate["finishReason"].clone());
            }
            if let Some(gm) = candidate.get("groundingMetadata").filter(|v| v.is_object()) {
                merge_metadata(&mut self.grounding_metadata, gm, "groundingChunks");
            }
            if let Some(ucm) = candidate
                .get("urlContextMetadata")
                .filter(|v| v.is_object())
            {
                merge_metadata(&mut self.url_context_metadata, ucm, "urlMetadata");
            }
            let parts = candidate["content"]["parts"].as_array();
            for part in parts.into_iter().flatten() {
                self.part(part, out);
            }
        }
        Ok(())
    }

    fn part(&mut self, part: &Value, out: &mut Vec<StreamDelta>) {
        let plain_text = |p: &Value| p["text"].is_string() && signature(p).is_none();
        if let Some(text) = part["text"].as_str().filter(|t| !t.is_empty()) {
            out.push(if part["thought"] == true {
                StreamDelta::Reasoning(text.to_string())
            } else {
                StreamDelta::Text(text.to_string())
            });
        }
        if let Some(fc) = part.get("functionCall") {
            let id = fc["id"].as_str().unwrap_or("").to_string();
            let name = fc["name"].as_str().unwrap_or("").to_string();
            out.push(StreamDelta::ToolCallStart {
                id: id.clone(),
                name,
            });
            if let Some(args) = fc.get("args") {
                if let Ok(s) = serde_json::to_string(args) {
                    out.push(StreamDelta::ToolCallArguments {
                        id,
                        arguments_delta: s,
                    });
                }
            }
        }
        // Pieces of one text join up. A signed part stays as it came: Google says not to
        // merge a part that has a signature with one that has none.
        if let Some(last) = self.parts.last_mut() {
            if plain_text(last) && plain_text(part) && last["thought"] == part["thought"] {
                if let (Value::String(all), Some(more)) = (&mut last["text"], part["text"].as_str())
                {
                    all.push_str(more);
                    return;
                }
            }
        }
        self.parts.push(part.clone());
    }

    pub fn finish(self) -> Option<Value> {
        let mut body = self.body;
        match self.finish_reason {
            Some(reason) => {
                let mut candidate =
                    json!({"content": {"parts": self.parts}, "finishReason": reason});
                if let Some(gm) = self.grounding_metadata {
                    candidate["groundingMetadata"] = gm;
                }
                if let Some(ucm) = self.url_context_metadata {
                    candidate["urlContextMetadata"] = ucm;
                }
                body["candidates"] = json!([candidate]);
            }
            None if body["promptFeedback"]["blockReason"].is_string() => {}
            None => return None,
        }
        Some(body)
    }
}
