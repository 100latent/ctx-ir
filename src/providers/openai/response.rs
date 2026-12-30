//! OpenAI replies: Chat Completions and Responses.

use crate::l0::canonicalize_json_value;
use crate::replay::is_encrypted_reasoning_item;
use crate::response::{
    malformed, parse_arguments, provider_error, unsupported, Reasoning, Reply, ReplyPart,
    ResponseError, StopReason, StreamDelta, TokenUsage,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn owned(v: &Value) -> Option<String> {
    v.as_str().map(str::to_string)
}

fn text_part(text: &str) -> ReplyPart {
    ReplyPart::Text {
        text: text.to_string(),
        bound: None,
    }
}

// ----- Chat Completions ------------------------------------------------------------------

pub(crate) fn parse_chat(body: &Value) -> Result<Reply, ResponseError> {
    if !body["error"].is_null() {
        return Err(provider_error(&body["error"]));
    }
    let choice = match body["choices"].as_array().map(Vec::as_slice) {
        Some([one]) => one,
        Some([_, _, ..]) => return Err(unsupported("choices", "more than one choice")),
        _ => return Err(malformed("choices", "expected one choice")),
    };
    let message = &choice["message"];
    if !message.is_object() {
        return Err(malformed("choices[0].message", "expected an object"));
    }
    if !message["audio"].is_null() {
        return Err(unsupported("choices[0].message.audio", "audio"));
    }
    let mut parts = Vec::new();
    // Not an OpenAI field: servers for open models return readable reasoning here.
    for key in ["reasoning_content", "reasoning"] {
        if let Some(text) = message[key].as_str().filter(|t| !t.is_empty()) {
            parts.push(ReplyPart::Reasoning(Reasoning::summary(text)));
            break;
        }
    }
    match &message["content"] {
        Value::Null => {}
        Value::String(s) => parts.push(text_part(s)),
        _ => return Err(malformed("choices[0].message.content", "expected a string")),
    }
    let refusal = message["refusal"].as_str().filter(|t| !t.is_empty());
    if let Some(text) = refusal {
        parts.push(text_part(text));
    }
    for (i, call) in message["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
    {
        let path = format!("choices[0].message.tool_calls[{i}]");
        match call["type"].as_str() {
            Some("function") | None => {}
            Some(other) => return Err(unsupported(path, other)),
        }
        let raw = match &call["function"]["arguments"] {
            Value::Null => "",
            Value::String(s) => s.as_str(),
            _ => {
                return Err(malformed(
                    format!("{path}.function.arguments"),
                    "expected a string",
                ))
            }
        };
        parts.push(ReplyPart::Call {
            id: owned(&call["id"]),
            name: owned(&call["function"]["name"]).unwrap_or_default(),
            arguments: parse_arguments(raw),
            bound: None,
        });
    }
    let stop_reason = match choice["finish_reason"].as_str() {
        _ if refusal.is_some() => StopReason::Refusal,
        Some("stop") => StopReason::EndTurn,
        Some("tool_calls") => StopReason::ToolUse,
        Some("length") => StopReason::MaxTokens,
        Some("content_filter") => StopReason::Refusal,
        Some(other) => StopReason::Other(other.to_string()),
        None => return Err(malformed("choices[0].finish_reason", "expected a string")),
    };
    let mut citations = Vec::new();
    let mut server_tool_exchanges = Vec::new();
    for ann in message["annotations"].as_array().into_iter().flatten() {
        if ann["type"].as_str() == Some("url_citation") {
            let uc = ann.get("url_citation").unwrap_or(ann);
            citations.push(crate::response::Citation::new(
                owned(&uc["title"]),
                owned(&uc["url"]),
                None,
            ));
            server_tool_exchanges.push(crate::response::ServerToolExchange::new(
                "url_citation",
                ann.clone(),
            ));
        }
    }
    let u = &body["usage"];
    let n = |v: &Value| v.as_u64().unwrap_or(0);
    Ok(Reply {
        id: owned(&body["id"]),
        model: owned(&body["model"]),
        parts,
        stop_reason,
        usage: u.is_object().then(|| TokenUsage {
            input_tokens: n(&u["prompt_tokens"]),
            cached_input_tokens: n(&u["prompt_tokens_details"]["cached_tokens"]),
            cache_write_tokens: n(&u["prompt_tokens_details"]["cache_write_tokens"]),
            output_tokens: n(&u["completion_tokens"]),
            reasoning_tokens: n(&u["completion_tokens_details"]["reasoning_tokens"]),
        }),
        citations,
        server_tool_exchanges,
    }
    // A forced tool choice ends in `stop`, as do calls from some compatible servers.
    .normalize_tool_use())
}

struct PartialCall {
    id: String,
    kind: String,
    name: String,
    arguments: String,
    started: bool,
}

/// Rebuilds the completion body from its chunks.
#[derive(Default)]
pub(crate) struct ChatAccumulator {
    id: Value,
    model: Value,
    usage: Value,
    finish_reason: Value,
    content: Option<String>,
    refusal: Option<String>,
    reasoning: Option<String>,
    calls: BTreeMap<u64, PartialCall>,
}

impl ChatAccumulator {
    pub fn event(&mut self, e: &Value, out: &mut Vec<StreamDelta>) -> Result<(), ResponseError> {
        if !e["error"].is_null() {
            return Err(provider_error(&e["error"]));
        }
        for (slot, key) in [
            (&mut self.id, "id"),
            (&mut self.model, "model"),
            (&mut self.usage, "usage"),
        ] {
            if !e[key].is_null() {
                *slot = e[key].clone();
            }
        }
        for choice in e["choices"].as_array().into_iter().flatten() {
            if choice["index"].as_u64().unwrap_or(0) != 0 {
                return Err(unsupported("choices", "more than one choice"));
            }
            if !choice["finish_reason"].is_null() {
                self.finish_reason = choice["finish_reason"].clone();
            }
            let delta = &choice["delta"];
            if !delta["audio"].is_null() {
                return Err(unsupported("choices[0].delta.audio", "audio"));
            }
            let mut take = |slot: &mut Option<String>, v: &Value, reasoning: bool| {
                if let Some(t) = v.as_str().filter(|t| !t.is_empty()) {
                    slot.get_or_insert_with(String::new).push_str(t);
                    out.push(if reasoning {
                        StreamDelta::Reasoning(t.to_string())
                    } else {
                        StreamDelta::Text(t.to_string())
                    });
                    true
                } else {
                    false
                }
            };
            if !take(&mut self.reasoning, &delta["reasoning_content"], true) {
                take(&mut self.reasoning, &delta["reasoning"], true);
            }
            take(&mut self.content, &delta["content"], false);
            take(&mut self.refusal, &delta["refusal"], false);
            for call in delta["tool_calls"].as_array().into_iter().flatten() {
                let idx = call["index"].as_u64().unwrap_or(0);
                let slot = self.calls.entry(idx).or_insert_with(|| PartialCall {
                    id: String::new(),
                    kind: "function".to_string(),
                    name: String::new(),
                    arguments: String::new(),
                    started: false,
                });
                if let Some(v) = call["id"].as_str().filter(|v| !v.is_empty()) {
                    slot.id = v.to_string();
                }
                if let Some(v) = call["type"].as_str().filter(|v| !v.is_empty()) {
                    slot.kind = v.to_string();
                }
                if let Some(name_chunk) =
                    call["function"]["name"].as_str().filter(|n| !n.is_empty())
                {
                    if slot.name.is_empty() || name_chunk != slot.name {
                        slot.name.push_str(name_chunk);
                    }
                }
                if !slot.started && !slot.name.is_empty() {
                    out.push(StreamDelta::ToolCallStart {
                        id: slot.id.clone(),
                        name: slot.name.clone(),
                    });
                    slot.started = true;
                }
                if let Some(more) = call["function"]["arguments"].as_str() {
                    slot.arguments.push_str(more);
                    if !more.is_empty() {
                        out.push(StreamDelta::ToolCallArguments {
                            id: slot.id.clone(),
                            arguments_delta: more.to_string(),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    pub fn finish(self) -> Option<Value> {
        if self.finish_reason.is_null() {
            return None;
        }
        let tool_calls: Vec<Value> = self
            .calls
            .into_values()
            .map(|c| {
                let id = if c.id.is_empty() {
                    Value::Null
                } else {
                    Value::String(c.id)
                };
                json!({
                    "id": id,
                    "type": c.kind,
                    "function": {
                        "name": c.name,
                        "arguments": c.arguments,
                    },
                })
            })
            .collect();
        Some(json!({
            "id": self.id,
            "model": self.model,
            "usage": self.usage,
            "choices": [{
                "finish_reason": self.finish_reason,
                "message": {
                    "role": "assistant",
                    "content": self.content,
                    "refusal": self.refusal,
                    "reasoning_content": self.reasoning,
                    "tool_calls": tool_calls,
                },
            }],
        }))
    }
}

// ----- Responses -------------------------------------------------------------------------

pub(crate) fn parse_responses(body: &Value) -> Result<Reply, ResponseError> {
    if !body["error"].is_null() {
        return Err(provider_error(&body["error"]));
    }
    let output = body["output"]
        .as_array()
        .ok_or_else(|| malformed("output", "expected an array"))?;
    let mut parts = Vec::new();
    let mut citations = Vec::new();
    let mut server_tool_exchanges = Vec::new();
    let mut refused = false;
    for (i, item) in output.iter().enumerate() {
        let path = format!("output[{i}]");
        match item["type"].as_str().unwrap_or("") {
            "message" => {
                for (ci, c) in item["content"].as_array().into_iter().flatten().enumerate() {
                    if let Some(anns) = c.get("annotations").and_then(Value::as_array) {
                        for a in anns {
                            if a["type"].as_str() == Some("url_citation") {
                                citations.push(crate::response::Citation::new(
                                    a["title"].as_str().map(str::to_string),
                                    a["url"].as_str().map(str::to_string),
                                    None,
                                ));
                            }
                        }
                    }
                    let text = match c["type"].as_str().unwrap_or("") {
                        "output_text" => &c["text"],
                        "refusal" => {
                            refused = true;
                            &c["refusal"]
                        }
                        other => return Err(unsupported(format!("{path}.content[{ci}]"), other)),
                    };
                    parts.push(ReplyPart::Text {
                        text: owned(text).ok_or_else(|| {
                            malformed(format!("{path}.content[{ci}]"), "expected a string")
                        })?,
                        bound: item["phase"].as_str().map(Reasoning::bound),
                    });
                }
            }
            "reasoning" => {
                if is_encrypted_reasoning_item(item) {
                    parts.push(ReplyPart::Reasoning(Reasoning::verbatim(item)));
                } else {
                    // Without encrypted content only OpenAI's stored copy could be
                    // referred to, so there is just the summary to keep.
                    let summary: Vec<&str> = item["summary"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|s| s["text"].as_str())
                        .collect();
                    if !summary.is_empty() {
                        parts.push(ReplyPart::Reasoning(Reasoning::summary(
                            summary.join("\n\n"),
                        )));
                    }
                }
            }
            "function_call" => {
                if let Some(ns) = item["namespace"].as_str() {
                    return Err(unsupported(
                        path,
                        format!("function_call in namespace {ns}"),
                    ));
                }
                let raw = match &item["arguments"] {
                    Value::Null => "",
                    Value::String(s) => s.as_str(),
                    _ => return Err(malformed(format!("{path}.arguments"), "expected a string")),
                };
                let arguments = parse_arguments(raw);
                // Keep the model's spelling where ctx-ir would write it differently.
                let respelled = arguments
                    .as_ref()
                    .is_ok_and(|v| canonicalize_json_value(v).map_or(true, |c| c != raw));
                parts.push(ReplyPart::Call {
                    id: owned(&item["call_id"]),
                    name: owned(&item["name"]).unwrap_or_default(),
                    arguments,
                    bound: (respelled && !raw.is_empty()).then(|| Reasoning::bound(raw)),
                });
            }
            kind @ ("web_search_call"
            | "file_search_call"
            | "code_interpreter_call"
            | "mcp_call"
            | "mcp_list_tools"
            | "mcp_approval_request") => {
                server_tool_exchanges
                    .push(crate::response::ServerToolExchange::new(kind, item.clone()));
            }
            other => return Err(unsupported(path, other)),
        }
    }
    let stop_reason = match body["status"].as_str() {
        Some("completed") if refused => StopReason::Refusal,
        Some("completed") => StopReason::EndTurn,
        Some("incomplete") => match body["incomplete_details"]["reason"].as_str() {
            Some("max_output_tokens") => StopReason::MaxTokens,
            Some("content_filter") => StopReason::Refusal,
            other => StopReason::Other(other.unwrap_or("incomplete").to_string()),
        },
        Some(other) => StopReason::Other(other.to_string()),
        None => return Err(malformed("status", "expected a string")),
    };
    let u = &body["usage"];
    let n = |v: &Value| v.as_u64().unwrap_or(0);
    Ok(Reply {
        id: owned(&body["id"]),
        model: owned(&body["model"]),
        parts,
        stop_reason,
        usage: u.is_object().then(|| TokenUsage {
            input_tokens: n(&u["input_tokens"]),
            cached_input_tokens: n(&u["input_tokens_details"]["cached_tokens"]),
            cache_write_tokens: n(&u["input_tokens_details"]["cache_write_tokens"]),
            output_tokens: n(&u["output_tokens"]),
            reasoning_tokens: n(&u["output_tokens_details"]["reasoning_tokens"]),
        }),
        citations,
        server_tool_exchanges,
    }
    .normalize_tool_use())
}

/// Collects a Responses stream. The closing event carries the whole response; finished
/// items are kept too, for servers that leave `output` empty there.
#[derive(Default)]
pub(crate) struct ResponsesAccumulator {
    items: BTreeMap<u64, Value>,
    response: Option<Value>,
}

impl ResponsesAccumulator {
    pub fn event(&mut self, e: &Value, out: &mut Vec<StreamDelta>) -> Result<(), ResponseError> {
        let delta = || e["delta"].as_str().unwrap_or("").to_string();
        match e["type"].as_str().unwrap_or("") {
            // The event's own fields are `code` and `message`; some servers nest them.
            "error" => {
                return Err(provider_error(if e["error"].is_object() {
                    &e["error"]
                } else {
                    e
                }))
            }
            "response.failed" => return Err(provider_error(&e["response"]["error"])),
            "response.output_text.delta" | "response.refusal.delta" => {
                out.push(StreamDelta::Text(delta()))
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                out.push(StreamDelta::Reasoning(delta()))
            }
            "response.output_item.added" => {
                let item = &e["item"];
                if item["type"].as_str() == Some("function_call") {
                    let index = e["output_index"]
                        .as_u64()
                        .unwrap_or(self.items.len() as u64);
                    self.items.insert(index, item.clone());
                    let id = item["call_id"]
                        .as_str()
                        .or_else(|| item["id"].as_str())
                        .unwrap_or("")
                        .to_string();
                    let name = item["name"].as_str().unwrap_or("").to_string();
                    out.push(StreamDelta::ToolCallStart { id, name });
                }
            }
            "response.function_call_arguments.delta" => {
                let d = delta();
                if !d.is_empty() {
                    let id = e["call_id"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .or_else(|| {
                            e["output_index"]
                                .as_u64()
                                .and_then(|i| self.items.get(&i))
                                .and_then(|item| item["call_id"].as_str())
                                .filter(|s| !s.is_empty())
                        })
                        .or_else(|| {
                            e["item_id"].as_str().and_then(|iid| {
                                self.items
                                    .values()
                                    .find(|item| item["id"].as_str() == Some(iid))
                                    .and_then(|item| item["call_id"].as_str())
                                    .filter(|s| !s.is_empty())
                            })
                        })
                        .or_else(|| e["item_id"].as_str().filter(|s| !s.is_empty()))
                        .unwrap_or("")
                        .to_string();
                    out.push(StreamDelta::ToolCallArguments {
                        id,
                        arguments_delta: d,
                    });
                }
            }
            "response.output_item.done" => {
                let index = e["output_index"]
                    .as_u64()
                    .unwrap_or(self.items.len() as u64);
                self.items.insert(index, e["item"].clone());
            }
            "response.completed" | "response.incomplete" => {
                self.response = Some(e["response"].clone());
            }
            _ => {}
        }
        Ok(())
    }

    pub fn finish(self) -> Option<Value> {
        let mut response = self.response.filter(Value::is_object)?;
        if response["output"].as_array().is_none_or(Vec::is_empty) {
            response["output"] = self.items.into_values().collect();
        }
        Some(response)
    }
}
