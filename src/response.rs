//! Bidirectional provider response lifting (`ProviderResponse -> PendingAssistantTurn -> TurnGroup`)
//! and normalized token/cache usage extraction across Anthropic, OpenAI Chat, OpenAI Responses, and Gemini.

use crate::l0::{
    validate_turn_group, ContentAtom, L0Error, ProviderTarget, SecurityLabel, TurnGroup,
    TurnPartNode, TurnPartRole,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// Normalized completion stop reason across providers.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
    StopSequence,
    ContentFilter,
    Other(String),
}

/// Normalized token and cache-hit usage telemetry returned by a provider.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderUsage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub reasoning_tokens: u32,
    pub cache_read_tokens: u32,
    pub cache_creation_tokens: u32,
    pub stop_reason: StopReason,
}

impl Default for StopReason {
    fn default() -> Self {
        Self::Other("unknown".to_string())
    }
}

/// Tool call requested by the model inside an assistant response.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestedToolCall {
    pub call_id: String,
    pub tool_name: String,
    pub arguments: serde_json::Value,
}

/// Intermediate assistant turn holding text, reasoning/signatures, and pending tool calls
/// prior to executing tools and pairing results via `complete_turn`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PendingAssistantTurn {
    pub provider_origin: ProviderTarget,
    pub turn_index: u32,
    pub parts: Vec<TurnPartNode>,
    pub requested_tool_calls: Vec<RequestedToolCall>,
    pub label: SecurityLabel,
}

/// Tool execution result supplied by the host runtime to close a `PendingAssistantTurn`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolResultInput {
    pub call_id: String,
    pub tool_name: String,
    pub is_error: bool,
    pub label: SecurityLabel,
    pub atom: ContentAtom,
}

/// Result of lifting a raw provider JSON response body.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LiftedResponse {
    pub pending_turn: PendingAssistantTurn,
    pub usage: ProviderUsage,
}

/// Errors encountered while lifting provider responses into canonical IR turns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResponseLiftError {
    InvalidJson(String),
    MissingField(&'static str),
    InvalidToolArguments { call_id: String, detail: String },
}

impl fmt::Display for ResponseLiftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidJson(e) => write!(f, "invalid provider response JSON: {e}"),
            Self::MissingField(field) => write!(f, "provider response missing field '{field}'"),
            Self::InvalidToolArguments { call_id, detail } => {
                write!(
                    f,
                    "tool call '{call_id}' has invalid arguments JSON: {detail}"
                )
            }
        }
    }
}

impl std::error::Error for ResponseLiftError {}

fn u32_field(obj: Option<&serde_json::Value>, key: &str) -> u32 {
    obj.and_then(|v| v.get(key))
        .and_then(serde_json::Value::as_u64)
        .map_or(0, |n| u32::try_from(n).unwrap_or(u32::MAX))
}

fn map_stop_reason(raw: Option<&str>) -> StopReason {
    match raw {
        Some("end_turn") | Some("stop") | Some("STOP") | Some("completed") => StopReason::EndTurn,
        Some("tool_use") | Some("tool_calls") | Some("function_call") => StopReason::ToolUse,
        Some("max_tokens") | Some("length") | Some("MAX_TOKENS") | Some("incomplete") => {
            StopReason::MaxTokens
        }
        Some("stop_sequence") => StopReason::StopSequence,
        Some("refusal") | Some("content_filter") | Some("SAFETY") | Some("RECITATION") => {
            StopReason::ContentFilter
        }
        Some(other) => StopReason::Other(other.to_string()),
        None => StopReason::Other("unknown".to_string()),
    }
}

fn parse_arguments_json(
    call_id: &str,
    raw: Option<&serde_json::Value>,
) -> Result<serde_json::Value, ResponseLiftError> {
    match raw {
        Some(serde_json::Value::String(s)) => {
            serde_json::from_str(s).map_err(|e| ResponseLiftError::InvalidToolArguments {
                call_id: call_id.to_string(),
                detail: e.to_string(),
            })
        }
        Some(other) => Ok(other.clone()),
        None => Ok(serde_json::json!({})),
    }
}

/// Purely lifts a raw provider JSON HTTP response body into a `PendingAssistantTurn`
/// (preserving extended-thinking blocks, signatures, and opaque reasoning items) plus
/// normalized `ProviderUsage` telemetry.
pub fn lift_provider_response(
    provider: ProviderTarget,
    raw_json: &[u8],
    turn_index: u32,
    assistant_label: SecurityLabel,
) -> Result<LiftedResponse, ResponseLiftError> {
    let val: serde_json::Value = serde_json::from_slice(raw_json)
        .map_err(|e| ResponseLiftError::InvalidJson(e.to_string()))?;
    let label = assistant_label.normalized();

    match provider {
        ProviderTarget::Anthropic => lift_anthropic(&val, turn_index, label),
        ProviderTarget::OpenAI => lift_openai_chat(&val, turn_index, label),
        ProviderTarget::OpenAiResponses => lift_openai_responses(&val, turn_index, label),
        ProviderTarget::Gemini => lift_gemini(&val, turn_index, label),
    }
}

fn lift_anthropic(
    val: &serde_json::Value,
    turn_index: u32,
    label: SecurityLabel,
) -> Result<LiftedResponse, ResponseLiftError> {
    let content = val
        .get("content")
        .and_then(serde_json::Value::as_array)
        .ok_or(ResponseLiftError::MissingField("content"))?;

    let mut parts = Vec::new();
    let mut requested_tool_calls = Vec::new();
    for (idx, block) in content.iter().enumerate() {
        let block_type = block.get("type").and_then(serde_json::Value::as_str);
        match block_type {
            Some("thinking") => {
                let text = block
                    .get("thinking")
                    .and_then(serde_json::Value::as_str)
                    .map(ToString::to_string);
                let signature = block
                    .get("signature")
                    .and_then(serde_json::Value::as_str)
                    .map(ToString::to_string);
                parts.push(TurnPartNode {
                    id: format!("t{turn_index}-think-{idx}"),
                    role: TurnPartRole::AssistantReasoning {
                        provider_origin: ProviderTarget::Anthropic,
                        summary_text: text.clone(),
                        signature,
                        opaque_payload: None,
                        redacted: false,
                    },
                    label: label.clone(),
                    atom: ContentAtom::Text(text.unwrap_or_default()),
                });
            }
            Some("redacted_thinking") => {
                let data = block
                    .get("data")
                    .and_then(serde_json::Value::as_str)
                    .map(ToString::to_string);
                parts.push(TurnPartNode {
                    id: format!("t{turn_index}-rthink-{idx}"),
                    role: TurnPartRole::AssistantReasoning {
                        provider_origin: ProviderTarget::Anthropic,
                        summary_text: None,
                        signature: None,
                        opaque_payload: data,
                        redacted: true,
                    },
                    label: label.clone(),
                    atom: ContentAtom::Text(String::new()),
                });
            }
            Some("text") => {
                let text = block
                    .get("text")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                parts.push(TurnPartNode {
                    id: format!("t{turn_index}-asst-{idx}"),
                    role: TurnPartRole::AssistantText,
                    label: label.clone(),
                    atom: ContentAtom::Text(text),
                });
            }
            Some("tool_use") => {
                let call_id = block
                    .get("id")
                    .and_then(serde_json::Value::as_str)
                    .ok_or(ResponseLiftError::MissingField("content[].id"))?
                    .to_string();
                let tool_name = block
                    .get("name")
                    .and_then(serde_json::Value::as_str)
                    .ok_or(ResponseLiftError::MissingField("content[].name"))?
                    .to_string();
                let arguments = parse_arguments_json(&call_id, block.get("input"))?;
                requested_tool_calls.push(RequestedToolCall {
                    call_id: call_id.clone(),
                    tool_name: tool_name.clone(),
                    arguments: arguments.clone(),
                });
                parts.push(TurnPartNode {
                    id: format!("t{turn_index}-call-{idx}"),
                    role: TurnPartRole::AssistantToolUse {
                        call_id,
                        tool_name: tool_name.clone(),
                        arguments,
                    },
                    label: label.clone(),
                    atom: ContentAtom::Text(tool_name),
                });
            }
            _ => {}
        }
    }

    let usage_obj = val.get("usage");
    let cache_read_tokens = u32_field(usage_obj, "cache_read_input_tokens");
    let cache_creation_tokens = u32_field(usage_obj, "cache_creation_input_tokens");
    let uncached_input_tokens = u32_field(usage_obj, "input_tokens");
    let usage = ProviderUsage {
        // Anthropic reports `input_tokens` excluding cached read/creation tokens;
        // normalize to total prompt tokens so `OracleCalibrator` doesn't collapse to 0.5x.
        input_tokens: uncached_input_tokens
            .saturating_add(cache_read_tokens)
            .saturating_add(cache_creation_tokens),
        output_tokens: u32_field(usage_obj, "output_tokens"),
        reasoning_tokens: u32_field(usage_obj, "reasoning_tokens"),
        cache_read_tokens,
        cache_creation_tokens,
        stop_reason: map_stop_reason(val.get("stop_reason").and_then(serde_json::Value::as_str)),
    };

    Ok(LiftedResponse {
        pending_turn: PendingAssistantTurn {
            provider_origin: ProviderTarget::Anthropic,
            turn_index,
            parts,
            requested_tool_calls,
            label,
        },
        usage,
    })
}

fn lift_openai_chat(
    val: &serde_json::Value,
    turn_index: u32,
    label: SecurityLabel,
) -> Result<LiftedResponse, ResponseLiftError> {
    let choice = val
        .get("choices")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or(ResponseLiftError::MissingField("choices[0]"))?;
    let message = choice
        .get("message")
        .ok_or(ResponseLiftError::MissingField("choices[0].message"))?;

    let mut parts = Vec::new();
    let mut requested_tool_calls = Vec::new();
    let mut idx = 0usize;

    if let Some(rc) = message
        .get("reasoning_content")
        .and_then(serde_json::Value::as_str)
    {
        parts.push(TurnPartNode {
            id: format!("t{turn_index}-think-{idx}"),
            role: TurnPartRole::AssistantReasoning {
                provider_origin: ProviderTarget::OpenAI,
                summary_text: Some(rc.to_string()),
                signature: None,
                opaque_payload: None,
                redacted: false,
            },
            label: label.clone(),
            atom: ContentAtom::Text(rc.to_string()),
        });
        idx += 1;
    }

    if let Some(text) = message.get("content").and_then(serde_json::Value::as_str) {
        if !text.is_empty() {
            parts.push(TurnPartNode {
                id: format!("t{turn_index}-asst-{idx}"),
                role: TurnPartRole::AssistantText,
                label: label.clone(),
                atom: ContentAtom::Text(text.to_string()),
            });
            idx += 1;
        }
    }

    let mut saw_refusal = false;
    if let Some(refusal) = message.get("refusal").and_then(serde_json::Value::as_str) {
        if !refusal.is_empty() {
            saw_refusal = true;
            parts.push(TurnPartNode {
                id: format!("t{turn_index}-refusal-{idx}"),
                role: TurnPartRole::AssistantText,
                label: label.clone(),
                atom: ContentAtom::Text(refusal.to_string()),
            });
            idx += 1;
        }
    }

    if let Some(calls) = message
        .get("tool_calls")
        .and_then(serde_json::Value::as_array)
    {
        for tc in calls {
            let call_id = tc
                .get("id")
                .and_then(serde_json::Value::as_str)
                .ok_or(ResponseLiftError::MissingField("tool_calls[].id"))?
                .to_string();
            let func = tc
                .get("function")
                .ok_or(ResponseLiftError::MissingField("tool_calls[].function"))?;
            let tool_name = func
                .get("name")
                .and_then(serde_json::Value::as_str)
                .ok_or(ResponseLiftError::MissingField(
                    "tool_calls[].function.name",
                ))?
                .to_string();
            let arguments = parse_arguments_json(&call_id, func.get("arguments"))?;
            requested_tool_calls.push(RequestedToolCall {
                call_id: call_id.clone(),
                tool_name: tool_name.clone(),
                arguments: arguments.clone(),
            });
            parts.push(TurnPartNode {
                id: format!("t{turn_index}-call-{idx}"),
                role: TurnPartRole::AssistantToolUse {
                    call_id,
                    tool_name: tool_name.clone(),
                    arguments,
                },
                label: label.clone(),
                atom: ContentAtom::Text(tool_name),
            });
            idx += 1;
        }
    }

    let usage_obj = val.get("usage");
    let usage = ProviderUsage {
        input_tokens: u32_field(usage_obj, "prompt_tokens"),
        output_tokens: u32_field(usage_obj, "completion_tokens"),
        reasoning_tokens: u32_field(
            usage_obj.and_then(|u| u.get("completion_tokens_details")),
            "reasoning_tokens",
        ),
        cache_read_tokens: u32_field(
            usage_obj.and_then(|u| u.get("prompt_tokens_details")),
            "cached_tokens",
        ),
        cache_creation_tokens: 0,
        stop_reason: if saw_refusal {
            StopReason::ContentFilter
        } else {
            map_stop_reason(
                choice
                    .get("finish_reason")
                    .and_then(serde_json::Value::as_str),
            )
        },
    };

    Ok(LiftedResponse {
        pending_turn: PendingAssistantTurn {
            provider_origin: ProviderTarget::OpenAI,
            turn_index,
            parts,
            requested_tool_calls,
            label,
        },
        usage,
    })
}

fn lift_openai_responses(
    val: &serde_json::Value,
    turn_index: u32,
    label: SecurityLabel,
) -> Result<LiftedResponse, ResponseLiftError> {
    let output = val
        .get("output")
        .and_then(serde_json::Value::as_array)
        .ok_or(ResponseLiftError::MissingField("output"))?;

    let mut parts = Vec::new();
    let mut requested_tool_calls = Vec::new();
    let mut idx = 0usize;
    let mut saw_refusal = false;

    for item in output {
        match item.get("type").and_then(serde_json::Value::as_str) {
            Some("reasoning") => {
                let summary_text = item
                    .get("summary")
                    .and_then(serde_json::Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|s| s.get("text").and_then(serde_json::Value::as_str))
                            .collect::<Vec<_>>()
                            .join("\n")
                    })
                    .filter(|s| !s.is_empty());
                let encrypted_content = item
                    .get("encrypted_content")
                    .and_then(serde_json::Value::as_str)
                    .map(ToString::to_string);
                let reasoning_id = item
                    .get("id")
                    .and_then(serde_json::Value::as_str)
                    .map(ToString::to_string);
                parts.push(TurnPartNode {
                    id: format!("t{turn_index}-think-{idx}"),
                    role: TurnPartRole::AssistantReasoning {
                        provider_origin: ProviderTarget::OpenAiResponses,
                        summary_text: summary_text.clone(),
                        signature: reasoning_id,
                        opaque_payload: encrypted_content,
                        redacted: false,
                    },
                    label: label.clone(),
                    atom: ContentAtom::Text(summary_text.unwrap_or_default()),
                });
                idx += 1;
            }
            Some("message") => {
                if let Some(content) = item.get("content").and_then(serde_json::Value::as_array) {
                    for c in content {
                        match c.get("type").and_then(serde_json::Value::as_str) {
                            Some("output_text") | Some("text") => {
                                let text = c
                                    .get("text")
                                    .and_then(serde_json::Value::as_str)
                                    .unwrap_or_default()
                                    .to_string();
                                parts.push(TurnPartNode {
                                    id: format!("t{turn_index}-asst-{idx}"),
                                    role: TurnPartRole::AssistantText,
                                    label: label.clone(),
                                    atom: ContentAtom::Text(text),
                                });
                                idx += 1;
                            }
                            Some("refusal") => {
                                saw_refusal = true;
                                let text = c
                                    .get("refusal")
                                    .and_then(serde_json::Value::as_str)
                                    .unwrap_or_default()
                                    .to_string();
                                parts.push(TurnPartNode {
                                    id: format!("t{turn_index}-refusal-{idx}"),
                                    role: TurnPartRole::AssistantText,
                                    label: label.clone(),
                                    atom: ContentAtom::Text(text),
                                });
                                idx += 1;
                            }
                            _ => {}
                        }
                    }
                }
            }
            Some("function_call") => {
                let call_id = item
                    .get("call_id")
                    .and_then(serde_json::Value::as_str)
                    .ok_or(ResponseLiftError::MissingField("output[].call_id"))?
                    .to_string();
                let tool_name = item
                    .get("name")
                    .and_then(serde_json::Value::as_str)
                    .ok_or(ResponseLiftError::MissingField("output[].name"))?
                    .to_string();
                let arguments = parse_arguments_json(&call_id, item.get("arguments"))?;
                requested_tool_calls.push(RequestedToolCall {
                    call_id: call_id.clone(),
                    tool_name: tool_name.clone(),
                    arguments: arguments.clone(),
                });
                parts.push(TurnPartNode {
                    id: format!("t{turn_index}-call-{idx}"),
                    role: TurnPartRole::AssistantToolUse {
                        call_id,
                        tool_name: tool_name.clone(),
                        arguments,
                    },
                    label: label.clone(),
                    atom: ContentAtom::Text(tool_name),
                });
                idx += 1;
            }
            _ => {}
        }
    }

    let usage_obj = val.get("usage");
    let stop_reason = if !requested_tool_calls.is_empty() {
        StopReason::ToolUse
    } else if saw_refusal {
        StopReason::ContentFilter
    } else {
        map_stop_reason(val.get("status").and_then(serde_json::Value::as_str))
    };

    let usage = ProviderUsage {
        input_tokens: u32_field(usage_obj, "input_tokens"),
        output_tokens: u32_field(usage_obj, "output_tokens"),
        reasoning_tokens: u32_field(
            usage_obj.and_then(|u| u.get("output_tokens_details")),
            "reasoning_tokens",
        ),
        cache_read_tokens: u32_field(
            usage_obj.and_then(|u| u.get("input_tokens_details")),
            "cached_tokens",
        ),
        cache_creation_tokens: 0,
        stop_reason,
    };

    Ok(LiftedResponse {
        pending_turn: PendingAssistantTurn {
            provider_origin: ProviderTarget::OpenAiResponses,
            turn_index,
            parts,
            requested_tool_calls,
            label,
        },
        usage,
    })
}

fn lift_gemini(
    val: &serde_json::Value,
    turn_index: u32,
    label: SecurityLabel,
) -> Result<LiftedResponse, ResponseLiftError> {
    let candidate = val
        .get("candidates")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
        .ok_or(ResponseLiftError::MissingField("candidates[0]"))?;
    let finish_reason = candidate
        .get("finishReason")
        .and_then(serde_json::Value::as_str);
    let empty_parts: Vec<serde_json::Value> = Vec::new();
    let g_parts = match candidate
        .get("content")
        .and_then(|c| c.get("parts"))
        .and_then(serde_json::Value::as_array)
    {
        Some(arr) => arr.as_slice(),
        None if finish_reason.is_some() => empty_parts.as_slice(),
        None => {
            return Err(ResponseLiftError::MissingField(
                "candidates[0].content.parts",
            ));
        }
    };

    let mut parts = Vec::new();
    let mut requested_tool_calls = Vec::new();
    let mut idx = 0usize;

    for gp in g_parts {
        let thought_sig = gp
            .get("thoughtSignature")
            .and_then(serde_json::Value::as_str)
            .map(ToString::to_string);
        let is_thought = gp
            .get("thought")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);

        if is_thought {
            let text = gp
                .get("text")
                .and_then(serde_json::Value::as_str)
                .map(ToString::to_string);
            parts.push(TurnPartNode {
                id: format!("t{turn_index}-think-{idx}"),
                role: TurnPartRole::AssistantReasoning {
                    provider_origin: ProviderTarget::Gemini,
                    summary_text: text.clone(),
                    signature: thought_sig,
                    opaque_payload: None,
                    redacted: false,
                },
                label: label.clone(),
                atom: ContentAtom::Text(text.unwrap_or_default()),
            });
            idx += 1;
            continue;
        }

        if let Some(fc) = gp.get("functionCall") {
            let tool_name = fc
                .get("name")
                .and_then(serde_json::Value::as_str)
                .ok_or(ResponseLiftError::MissingField("functionCall.name"))?
                .to_string();
            let call_id = fc
                .get("id")
                .and_then(serde_json::Value::as_str)
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("gemini-call-{turn_index}-{idx}"));
            let arguments = parse_arguments_json(&call_id, fc.get("args"))?;

            // Preserve any thoughtSignature attached directly to the functionCall part.
            if let Some(sig) = thought_sig {
                parts.push(TurnPartNode {
                    id: format!("t{turn_index}-fcsig-{idx}"),
                    role: TurnPartRole::AssistantReasoning {
                        provider_origin: ProviderTarget::Gemini,
                        summary_text: None,
                        signature: Some(sig),
                        opaque_payload: None,
                        redacted: false,
                    },
                    label: label.clone(),
                    atom: ContentAtom::Text(String::new()),
                });
                idx += 1;
            }

            requested_tool_calls.push(RequestedToolCall {
                call_id: call_id.clone(),
                tool_name: tool_name.clone(),
                arguments: arguments.clone(),
            });
            parts.push(TurnPartNode {
                id: format!("t{turn_index}-call-{idx}"),
                role: TurnPartRole::AssistantToolUse {
                    call_id,
                    tool_name: tool_name.clone(),
                    arguments,
                },
                label: label.clone(),
                atom: ContentAtom::Text(tool_name),
            });
            idx += 1;
            continue;
        }

        if let Some(text) = gp.get("text").and_then(serde_json::Value::as_str) {
            if let Some(sig) = thought_sig {
                parts.push(TurnPartNode {
                    id: format!("t{turn_index}-tsig-{idx}"),
                    role: TurnPartRole::AssistantReasoning {
                        provider_origin: ProviderTarget::Gemini,
                        summary_text: None,
                        signature: Some(sig),
                        opaque_payload: None,
                        redacted: false,
                    },
                    label: label.clone(),
                    atom: ContentAtom::Text(String::new()),
                });
                idx += 1;
            }
            parts.push(TurnPartNode {
                id: format!("t{turn_index}-asst-{idx}"),
                role: TurnPartRole::AssistantText,
                label: label.clone(),
                atom: ContentAtom::Text(text.to_string()),
            });
            idx += 1;
        }
    }

    let usage_obj = val.get("usageMetadata");
    let stop_reason = if !requested_tool_calls.is_empty() {
        StopReason::ToolUse
    } else {
        map_stop_reason(
            candidate
                .get("finishReason")
                .and_then(serde_json::Value::as_str),
        )
    };
    let usage = ProviderUsage {
        input_tokens: u32_field(usage_obj, "promptTokenCount"),
        output_tokens: u32_field(usage_obj, "candidatesTokenCount"),
        reasoning_tokens: u32_field(usage_obj, "thoughtsTokenCount"),
        cache_read_tokens: u32_field(usage_obj, "cachedContentTokenCount"),
        cache_creation_tokens: 0,
        stop_reason,
    };

    Ok(LiftedResponse {
        pending_turn: PendingAssistantTurn {
            provider_origin: ProviderTarget::Gemini,
            turn_index,
            parts,
            requested_tool_calls,
            label,
        },
        usage,
    })
}

/// Closes a `PendingAssistantTurn` by attaching matching tool execution results
/// in requested `call_id` order and validating the resulting atomic `TurnGroup`.
pub fn complete_turn(
    pending: &PendingAssistantTurn,
    tool_results: Vec<ToolResultInput>,
) -> Result<TurnGroup, L0Error> {
    let mut parts = pending.parts.clone();
    let mut agg = pending.label.normalized();
    for part in &parts {
        agg = agg.join(&part.label);
    }

    if !pending.requested_tool_calls.is_empty() || !tool_results.is_empty() {
        let mut by_id: BTreeMap<String, ToolResultInput> = BTreeMap::new();
        for res in tool_results {
            if by_id.contains_key(&res.call_id) {
                return Err(L0Error::DuplicateCallId {
                    turn_index: pending.turn_index,
                    call_id: res.call_id,
                });
            }
            by_id.insert(res.call_id.clone(), res);
        }

        for req in &pending.requested_tool_calls {
            let Some(res) = by_id.remove(&req.call_id) else {
                return Err(L0Error::UnpairedToolCalls {
                    turn_index: pending.turn_index,
                    detail: format!(
                        "missing tool result for requested call_id '{}'",
                        req.call_id
                    ),
                });
            };
            agg = agg.join(&res.label);
            parts.push(TurnPartNode {
                id: format!("t{}-res-{}", pending.turn_index, res.call_id),
                role: TurnPartRole::ToolResult {
                    call_id: res.call_id,
                    tool_name: res.tool_name,
                    is_error: res.is_error,
                },
                label: res.label.normalized(),
                atom: res.atom,
            });
        }

        // Include any extra unexpected tool results so `validate_turn_group` fails closed cleanly.
        for (_, extra) in by_id {
            agg = agg.join(&extra.label);
            parts.push(TurnPartNode {
                id: format!("t{}-res-{}", pending.turn_index, extra.call_id),
                role: TurnPartRole::ToolResult {
                    call_id: extra.call_id,
                    tool_name: extra.tool_name,
                    is_error: extra.is_error,
                },
                label: extra.label.normalized(),
                atom: extra.atom,
            });
        }
    }

    if parts.is_empty() && pending.requested_tool_calls.is_empty() {
        parts.push(TurnPartNode {
            id: format!("t{}-empty", pending.turn_index),
            role: TurnPartRole::AssistantText,
            label: pending.label.normalized(),
            atom: ContentAtom::Text(String::new()),
        });
    }

    let group = TurnGroup {
        turn_index: pending.turn_index,
        parts,
        aggregated_label: agg,
    };
    validate_turn_group(&group)?;
    Ok(group)
}
