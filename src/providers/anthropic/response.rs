//! Anthropic Messages replies.

use crate::l0::ContentAtom;
use crate::response::{
    malformed, provider_error, unsupported, Reasoning, Reply, ReplyPart, ResponseError, StopReason,
    StreamDelta, TokenUsage,
};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

pub(crate) fn parse(body: &Value) -> Result<Reply, ResponseError> {
    if body["type"] == "error" {
        return Err(provider_error(&body["error"]));
    }
    let content = body["content"]
        .as_array()
        .ok_or_else(|| malformed("content", "expected an array"))?;
    let mut parts = Vec::with_capacity(content.len());
    let mut citations = Vec::new();
    let mut server_tool_exchanges = Vec::new();
    for (i, block) in content.iter().enumerate() {
        let path = format!("content[{i}]");
        let field = |name: &str| {
            block[name]
                .as_str()
                .ok_or_else(|| malformed(format!("{path}.{name}"), "expected a string"))
        };
        match block["type"].as_str().unwrap_or("") {
            "text" => {
                if let Some(cits) = block.get("citations").and_then(Value::as_array) {
                    for c in cits {
                        citations.push(crate::response::Citation::new(
                            c["title"].as_str().map(str::to_string),
                            c["url"].as_str().map(str::to_string),
                            c["cited_text"].as_str().map(str::to_string),
                        ));
                    }
                }
                parts.push(ReplyPart::Text {
                    text: field("text")?.to_string(),
                    bound: None,
                });
            }
            "thinking" => {
                // A thinking block cut off before its signature cannot be sent back.
                if let Some(sig) = block["signature"].as_str().filter(|s| !s.is_empty()) {
                    parts.push(ReplyPart::Reasoning(Reasoning {
                        atom: ContentAtom::Text(field("thinking")?.to_string()),
                        signature: Some(sig.to_string()),
                        redacted: false,
                    }));
                }
            }
            "redacted_thinking" => parts.push(ReplyPart::Reasoning(Reasoning {
                atom: ContentAtom::Text(field("data")?.to_string()),
                signature: None,
                redacted: true,
            })),
            "tool_use" => parts.push(ReplyPart::Call {
                id: Some(field("id")?.to_string()),
                name: field("name")?.to_string(),
                arguments: match &block["input"] {
                    input @ Value::Object(_) => Ok(input.clone()),
                    _ => Err("tool input is not a JSON object".into()),
                },
                bound: None,
            }),
            kind @ ("server_tool_use"
            | "web_search_tool_result"
            | "code_execution_tool_result"
            | "mcp_tool_use"
            | "mcp_tool_result") => {
                server_tool_exchanges.push(crate::response::ServerToolExchange::new(
                    kind,
                    block.clone(),
                ));
            }
            other => return Err(unsupported(path, other)),
        }
    }
    Ok(Reply {
        id: body["id"].as_str().map(str::to_string),
        model: body["model"].as_str().map(str::to_string),
        parts,
        // `end_turn` next to a tool call is not mapped to `ToolUse`: Anthropic says to run
        // calls only when the stop reason is `tool_use`.
        stop_reason: match body["stop_reason"].as_str() {
            Some("end_turn") => StopReason::EndTurn,
            Some("tool_use") => StopReason::ToolUse,
            Some("stop_sequence") => StopReason::StopSequence,
            Some("max_tokens") => StopReason::MaxTokens,
            Some("model_context_window_exceeded") => StopReason::ContextWindowExceeded,
            Some("refusal") => StopReason::Refusal,
            Some(other) => StopReason::Other(other.to_string()),
            None => return Err(malformed("stop_reason", "expected a string")),
        },
        usage: usage(&body["usage"]),
        citations,
        server_tool_exchanges,
    })
}

fn usage(u: &Value) -> Option<TokenUsage> {
    let n = |k: &str| u[k].as_u64().unwrap_or(0);
    u.is_object().then(|| TokenUsage {
        input_tokens: n("input_tokens")
            .saturating_add(n("cache_read_input_tokens"))
            .saturating_add(n("cache_creation_input_tokens")),
        cached_input_tokens: n("cache_read_input_tokens"),
        cache_write_tokens: n("cache_creation_input_tokens"),
        output_tokens: n("output_tokens"),
        reasoning_tokens: u["output_tokens_details"]["thinking_tokens"]
            .as_u64()
            .unwrap_or(0),
    })
}

/// Rebuilds the message body from its stream events.
#[derive(Default)]
pub(crate) struct StreamAccumulator {
    message: Value,
    blocks: BTreeMap<u64, Block>,
    done: bool,
}

struct Block {
    value: Value,
    partial_json: String,
}

fn append(target: &mut Value, more: &str) {
    if let Value::String(s) = target {
        s.push_str(more);
    } else {
        *target = Value::String(more.to_string());
    }
}

impl StreamAccumulator {
    /// Starts the block a delta belongs to, for a reader that did not see it start.
    pub fn join_midway(&mut self, e: &Value) {
        if e["type"] == "content_block_delta" {
            let index = e["index"].as_u64().unwrap_or(0);
            self.blocks.entry(index).or_insert_with(|| Block {
                value: json!({}),
                partial_json: String::new(),
            });
        }
    }

    pub fn event(&mut self, e: &Value, out: &mut Vec<StreamDelta>) -> Result<(), ResponseError> {
        let index = e["index"].as_u64().unwrap_or(0);
        match e["type"].as_str().unwrap_or("") {
            "error" => return Err(provider_error(&e["error"])),
            "message_start" if e["message"].is_object() => self.message = e["message"].clone(),
            "content_block_start" if e["content_block"].is_object() => {
                if let Some(t) = e["content_block"]["text"]
                    .as_str()
                    .filter(|t| !t.is_empty())
                {
                    out.push(StreamDelta::Text(t.to_string()));
                }
                if e["content_block"]["type"].as_str() == Some("tool_use") {
                    let id = e["content_block"]["id"].as_str().unwrap_or("").to_string();
                    let name = e["content_block"]["name"]
                        .as_str()
                        .unwrap_or("")
                        .to_string();
                    out.push(StreamDelta::ToolCallStart { id, name });
                }
                self.blocks.insert(
                    index,
                    Block {
                        value: e["content_block"].clone(),
                        partial_json: String::new(),
                    },
                );
            }
            "content_block_delta" => {
                let block = self.blocks.get_mut(&index).ok_or_else(|| {
                    malformed(
                        "stream",
                        format!("delta for block {index}, which never started"),
                    )
                })?;
                let delta = &e["delta"];
                let s = |k: &str| delta[k].as_str().unwrap_or("");
                match delta["type"].as_str().unwrap_or("") {
                    "text_delta" => {
                        append(&mut block.value["text"], s("text"));
                        out.push(StreamDelta::Text(s("text").to_string()));
                    }
                    "thinking_delta" => {
                        append(&mut block.value["thinking"], s("thinking"));
                        if !s("thinking").is_empty() {
                            out.push(StreamDelta::Reasoning(s("thinking").to_string()));
                        }
                    }
                    "signature_delta" => append(&mut block.value["signature"], s("signature")),
                    "input_json_delta" => {
                        let part = s("partial_json");
                        block.partial_json.push_str(part);
                        let is_tool_use = block.value["type"].as_str() == Some("tool_use")
                            || block.value.as_object().is_some_and(Map::is_empty);
                        if is_tool_use && !part.is_empty() {
                            let id = block.value["id"].as_str().unwrap_or("").to_string();
                            out.push(StreamDelta::ToolCallArguments {
                                id,
                                arguments_delta: part.to_string(),
                            });
                        }
                    }
                    "citations_delta" => {
                        if let Some(citation) = delta.get("citation").filter(|c| !c.is_null()) {
                            if !block.value["citations"].is_array() {
                                block.value["citations"] = json!([]);
                            }
                            if let Some(arr) = block.value["citations"].as_array_mut() {
                                arr.push(citation.clone());
                            }
                        }
                    }
                    _ => {}
                }
            }
            // An interrupted block is not part of the final message.
            "content_block_stop" if e["incomplete"] == true => {
                self.blocks.remove(&index);
            }
            "message_delta" => {
                // Top-level changes; `usage` counts are cumulative.
                for (into, from) in [("", &e["delta"]), ("usage", &e["usage"])] {
                    let target = if into.is_empty() {
                        &mut self.message
                    } else {
                        &mut self.message[into]
                    };
                    if target.is_null() {
                        *target = json!({});
                    }
                    if let (Some(t), Some(f)) = (target.as_object_mut(), from.as_object()) {
                        for (k, v) in f.iter().filter(|(_, v)| !v.is_null()) {
                            t.insert(k.clone(), v.clone());
                        }
                    }
                }
            }
            "message_start" | "content_block_start" => {
                return Err(malformed("stream", "start event without an object"))
            }
            "message_stop" => self.done = true,
            // The API adds event types over time; `ping` lands here too.
            _ => {}
        }
        Ok(())
    }

    pub fn finish(self) -> Option<Value> {
        if !self.done || !self.message.is_object() {
            return None;
        }
        let mut message = self.message;
        message["content"] = self
            .blocks
            .into_values()
            .map(|mut b| {
                if !b.partial_json.is_empty() {
                    // Input cut off by the output limit stays a string, which `parse`
                    // reports as not being an object if the call is to be run.
                    b.value["input"] = serde_json::from_str(&b.partial_json)
                        .unwrap_or(Value::String(b.partial_json));
                }
                b.value
            })
            .collect();
        Some(message)
    }
}
