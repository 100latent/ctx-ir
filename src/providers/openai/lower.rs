//! Lowers an `L2Layout` to an OpenAI Chat Completions or Responses request.

use crate::l0::{
    canonicalize_json_value, ContentAtom, InstructionRole, ProvenanceOrigin, ProviderTarget,
    SecurityLabel, TargetModelSpec, TurnPartRole,
};
use crate::l2::{L2Layout, LoweredTurnGroup, LoweredTurnPart, TailEntry};
use crate::l3::{L3Error, L3WireArtifact};
use crate::profile::TargetCapabilities;
use crate::providers::wire::*;
use crate::reasoning::ReasoningPlan;
use crate::replay::{bound_state_for, is_encrypted_reasoning_item, is_replayable};

/// Top-level request keys the Chat Completions lowering writes itself; `RequestParams::extra` may
/// not set them.
const CHAT_RESERVED_REQUEST_KEYS: &[&str] = &[
    "max_completion_tokens",
    "max_tokens",
    "messages",
    "model",
    "prompt_cache_key",
    "reasoning_effort",
    "stop",
    "temperature",
    "tools",
    "top_p",
];

/// The same for Responses.
const RESPONSES_RESERVED_REQUEST_KEYS: &[&str] = &[
    "input",
    "instructions",
    "max_output_tokens",
    "model",
    "prompt_cache_key",
    "reasoning",
    "temperature",
    "tools",
    "top_p",
];

const CHAT_SAMPLING_KEYS: SamplingKeys = SamplingKeys {
    temperature: "temperature",
    top_p: "top_p",
    stop: Some("stop"),
};

const RESPONSES_SAMPLING_KEYS: SamplingKeys = SamplingKeys {
    temperature: "temperature",
    top_p: "top_p",
    stop: None,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum OpenAiWireMode {
    ChatCompletions,
    Responses,
}

/// OpenAI user `content` array for media (images, PDFs, audio) with optional leading text:
/// Chat Completions `text` / `image_url` / `file` / `input_audio`, Responses `input_text`
/// / `input_image` / `input_file`. Image `detail` defaults to `"high"`, preserving existing
/// goldens and bounding cost (see [`crate::media::image_token_floor`]).
fn emit_openai_image_content(
    b: &mut WireJsonBuilder,
    mode: OpenAiWireMode,
    caption: Option<&str>,
    img: &WireImage<'_>,
    meta: SlotMeta,
) -> Result<(), L3Error> {
    let text_type = match mode {
        OpenAiWireMode::ChatCompletions => "text",
        OpenAiWireMode::Responses => "input_text",
    };
    b.push_literal("[");
    if let Some(text) = caption {
        b.push_literal("{\"text\":");
        b.push_json_string_slot(
            text,
            SlotMeta {
                origin: meta.origin,
                producer_ref: meta.producer_ref.clone(),
                security_label: meta.security_label.clone(),
            },
        )?;
        b.push_literal(&format!(",\"type\":\"{text_type}\"}},"));
    }
    if img.is_pdf() {
        match mode {
            OpenAiWireMode::ChatCompletions => {
                if img.source.as_base64().is_none() {
                    return Err(L3Error::ValidationFailed(
                        "OpenAI Chat Completions PDF file parts require base64 data".into(),
                    ));
                }
                let url = img.openai_url();
                b.push_literal("{\"file\":{\"file_data\":");
                b.push_media_slot(&url, image_meta(&meta), img.billed_tokens)?;
                b.push_literal(",\"filename\":\"document.pdf\"},\"type\":\"file\"}");
            }
            OpenAiWireMode::Responses => {
                if img.source.as_base64().is_some() {
                    let url = img.openai_url();
                    b.push_literal("{\"file_data\":");
                    b.push_media_slot(&url, image_meta(&meta), img.billed_tokens)?;
                    b.push_literal(",\"filename\":\"document.pdf\",\"type\":\"input_file\"}");
                } else if let Some(url) = img.source.as_url() {
                    b.push_literal("{\"file_url\":");
                    b.push_media_slot(url, image_meta(&meta), img.billed_tokens)?;
                    b.push_literal(",\"type\":\"input_file\"}");
                }
            }
        }
    } else if img.is_audio() {
        let format = match img.mime_type {
            "audio/wav" => "wav",
            "audio/mpeg" => "mp3",
            other => {
                return Err(L3Error::ValidationFailed(format!(
                    "OpenAI input_audio supports audio/wav and audio/mpeg, got {other}"
                )));
            }
        };
        if mode != OpenAiWireMode::ChatCompletions {
            return Err(L3Error::ValidationFailed(
                "OpenAI Responses API lowering does not support input_audio parts".into(),
            ));
        }
        let data = img.source.as_base64().ok_or_else(|| {
            L3Error::ValidationFailed("OpenAI input_audio requires base64 bytes".into())
        })?;
        b.push_literal("{\"input_audio\":{\"data\":");
        b.push_media_slot(data, image_meta(&meta), img.billed_tokens)?;
        b.push_literal(&format!(
            ",\"format\":\"{format}\"}},\"type\":\"input_audio\"}}"
        ));
    } else {
        let url = img.openai_url();
        let detail = img.detail_str();
        match mode {
            OpenAiWireMode::ChatCompletions => {
                b.push_literal(&format!(
                    "{{\"image_url\":{{\"detail\":\"{detail}\",\"url\":"
                ));
                b.push_media_slot(&url, image_meta(&meta), img.billed_tokens)?;
                b.push_literal("},\"type\":\"image_url\"}");
            }
            OpenAiWireMode::Responses => {
                b.push_literal(&format!("{{\"detail\":\"{detail}\",\"image_url\":"));
                b.push_media_slot(&url, image_meta(&meta), img.billed_tokens)?;
                b.push_literal(",\"type\":\"input_image\"}");
            }
        }
    }
    b.push_literal("]");
    Ok(())
}

/// Strips Anthropic-only directives from an OpenAI tool schema. A non-object schema is
/// passed through unchanged (not replaced with an empty one) so `validate_wire_artifact`
/// reports the caller's error instead of silently sending a tool with no parameters.
fn normalize_openai_tool_schema(schema: &serde_json::Value) -> serde_json::Value {
    strip_cache_control_from_schema(schema)
}

/// The effort value to send, or `None` for the provider's default.
fn openai_reasoning_effort(
    target: &TargetModelSpec,
    caps: &TargetCapabilities,
) -> Result<Option<&'static str>, L3Error> {
    Ok(match target.reasoning_plan() {
        ReasoningPlan::ProviderDefault => None,
        ReasoningPlan::Off => {
            require_reasoning_off(target, caps)?;
            Some("none")
        }
        ReasoningPlan::Effort(level) => Some(level.wire_name()),
        ReasoningPlan::Budget(0..=2_048) => Some("low"),
        ReasoningPlan::Budget(2_049..=8_192) => Some("medium"),
        ReasoningPlan::Budget(_) => Some("high"),
    })
}

/// Separator between trusted blocks joined into one `system` message.
const INSTRUCTION_BLOCK_SEPARATOR: &str = "\n\n";

struct JoinedInstructionSlot {
    text: String,
    meta: SlotMeta,
}

/// Joins the trusted blocks into one slot: the texts separated by a blank line, the
/// producers listed in order (`a+b+c`), the labels joined. Every block is
/// `TrustedDeterministic`, so the joined slot is too. `None` when there are no blocks.
fn joined_instruction_slot(blocks: Vec<TrustedSystemBlock>) -> Option<JoinedInstructionSlot> {
    let mut iter = blocks.into_iter();
    let first = iter.next()?;
    let mut text = first.text;
    let mut producers = vec![first.producer_ref];
    let mut label = first.label;
    let origin = first.origin;
    for blk in iter {
        debug_assert_eq!(blk.origin, origin);
        text.push_str(INSTRUCTION_BLOCK_SEPARATOR);
        text.push_str(&blk.text);
        producers.push(blk.producer_ref);
        label = label.join(&blk.label);
    }
    Some(JoinedInstructionSlot {
        text,
        meta: SlotMeta {
            origin,
            producer_ref: producers.join("+"),
            security_label: label,
        },
    })
}

/// The parts of a turn in the order they go out. Reasoning that is not sent back is left
/// out. Chat Completions wants tool results right after the message with the calls, and
/// has text and calls in one message, so there text the model wrote after a call moves in
/// front of the calls.
fn parts_to_send(
    turn: &LoweredTurnGroup,
    mode: OpenAiWireMode,
    replays_reasoning: bool,
) -> Vec<&LoweredTurnPart> {
    let target = match mode {
        OpenAiWireMode::ChatCompletions => ProviderTarget::OpenAI,
        OpenAiWireMode::Responses => ProviderTarget::OpenAiResponses,
    };
    let replays = replays_reasoning && mode == OpenAiWireMode::Responses;
    let mut out: Vec<&LoweredTurnPart> = Vec::with_capacity(turn.parts.len());
    // Where the current run of calls starts in `out`.
    let mut calls_at: Option<usize> = None;
    for (i, part) in turn.parts.iter().enumerate() {
        match &part.role {
            TurnPartRole::AssistantReasoning { .. } => {
                if replays && sends_reasoning(part, turn.parts.get(i + 1), target) {
                    out.push(part);
                }
                continue;
            }
            TurnPartRole::AssistantToolUse { .. } => {
                calls_at.get_or_insert(out.len());
            }
            TurnPartRole::AssistantText => {
                if let (OpenAiWireMode::ChatCompletions, Some(at)) = (mode, calls_at.as_mut()) {
                    out.insert(*at, part);
                    *at += 1;
                    continue;
                }
            }
            _ => calls_at = None,
        }
        out.push(part);
    }
    out
}

pub(crate) fn lower(layout: &L2Layout, mode: OpenAiWireMode) -> Result<L3WireArtifact, L3Error> {
    if layout.target_model.output_headroom == 0 {
        return Err(L3Error::InvalidGenerationBudget(
            "OpenAI output_headroom must be > 0".into(),
        ));
    }

    let caps = layout.target_model.effective_capabilities();
    let (provider, token_field, items_field) = match mode {
        OpenAiWireMode::ChatCompletions => (
            ProviderTarget::OpenAI,
            if caps.use_max_tokens_field {
                "max_tokens"
            } else {
                "max_completion_tokens"
            },
            "messages",
        ),
        OpenAiWireMode::Responses => (
            ProviderTarget::OpenAiResponses,
            "max_output_tokens",
            "input",
        ),
    };

    let max_tokens = max_generated_tokens(layout)?;
    let mut b = WireJsonBuilder::new(provider, layout.target_model.model_id.clone());
    b.push_literal(&format!("{{\"{token_field}\":"));
    b.push_literal(&max_tokens.to_string());
    b.push_literal(&format!(",\"{items_field}\":["));

    let mut msg_emitted = false;
    // Zones 1-3, strictly TrustedDeterministic, are the only content in the instruction
    // role.
    let system_blocks = collect_trusted_system_blocks(layout)?;
    match layout.target_model.instruction_role {
        InstructionRole::Developer => {
            // One "developer" message per block, each its own slot.
            for blk in system_blocks {
                if msg_emitted {
                    b.push_literal(",");
                }
                msg_emitted = true;
                b.push_literal("{\"content\":");
                b.push_json_string_slot(
                    &blk.text,
                    SlotMeta {
                        origin: blk.origin,
                        producer_ref: blk.producer_ref,
                        security_label: blk.label,
                    },
                )?;
                b.push_literal(",\"role\":\"developer\"}");
            }
        }
        InstructionRole::System => {
            // One leading "system" message: chat templates that take `system` only as
            // the first message, or only once, accept it, and string content is the one
            // shape every template reads. The blocks share one slot, attributed to all
            // of their producers with the join of their labels.
            if let Some(slot) = joined_instruction_slot(system_blocks) {
                msg_emitted = true;
                b.push_literal("{\"content\":");
                b.push_json_string_slot(&slot.text, slot.meta)?;
                b.push_literal(",\"role\":\"system\"}");
            }
        }
    }

    let mut conversation_emitted = false;
    // A trusted opening user message when there is no conversation to send.
    if let Some(text) = opening_turn_to_send(layout) {
        if msg_emitted {
            b.push_literal(",");
        }
        msg_emitted = true;
        conversation_emitted = true;
        b.push_literal("{\"content\":");
        b.push_json_string_slot(
            text,
            SlotMeta {
                origin: ProvenanceOrigin::TrustedDeterministic,
                producer_ref: OPENING_TURN_REF.into(),
                security_label: SecurityLabel::bottom(),
            },
        )?;
        b.push_literal(",\"role\":\"user\"}");
    }

    // Zone 4 (untrusted / retrieved / mission / memory) -> "user" role (never the
    // instruction role)
    for d in &layout.zone4_mission_memory {
        if msg_emitted {
            b.push_literal(",");
        }
        msg_emitted = true;
        conversation_emitted = true;
        let meta = SlotMeta {
            origin: d.label.provenance,
            producer_ref: d.unit_id.clone(),
            security_label: d.label.clone(),
        };
        b.push_literal("{\"content\":");
        if let Some(img) = wire_image(&d.atom, &d.unit_id, provider)? {
            emit_openai_image_content(&mut b, mode, Some(&d.escaped_xml), &img, meta)?;
        } else {
            b.push_json_string_slot(&d.escaped_xml, meta)?;
        }
        b.push_literal(",\"role\":\"user\"}");
    }

    // Zone 5 chronological entries
    for entry in &layout.zone5_history_and_deltas.entries {
        match entry {
            TailEntry::Turn(turn) => {
                let parts = parts_to_send(turn, mode, caps.replays_reasoning);
                // State that belongs on the next part: a message phase, or a call's
                // arguments as the model wrote them.
                let mut state: Option<&str> = None;
                let mut idx = 0;
                while idx < parts.len() {
                    let part = parts[idx];
                    if let Some(s) = bound_state_for(&part.role, provider) {
                        state = Some(s);
                        idx += 1;
                        continue;
                    }
                    let state = state.take();
                    if msg_emitted {
                        b.push_literal(",");
                    }
                    msg_emitted = true;
                    conversation_emitted = true;

                    match &part.role {
                        // A reasoning item goes back whole.
                        TurnPartRole::AssistantReasoning { .. } => {
                            if !is_replayable(&part.role, &part.atom, provider) {
                                return Err(L3Error::ValidationFailed(format!(
                                    "reasoning part '{}' is not replayable for {provider:?}",
                                    part.part_id
                                )));
                            }
                            let ContentAtom::TypedJson(item) = &part.atom else {
                                return Err(L3Error::ValidationFailed(format!(
                                    "reasoning part '{}' has no OpenAI item to replay",
                                    part.part_id
                                )));
                            };
                            if !is_encrypted_reasoning_item(item) {
                                return Err(L3Error::ValidationFailed(format!(
                                    "reasoning part '{}' is not a valid encrypted reasoning item",
                                    part.part_id
                                )));
                            }
                            b.push_raw_json_slot(
                                item,
                                SlotMeta {
                                    origin: part.label.provenance,
                                    producer_ref: part.part_id.clone(),
                                    security_label: part.label.clone(),
                                },
                            )?;
                            idx += 1;
                        }
                        TurnPartRole::UserText => {
                            let meta = SlotMeta {
                                origin: part.label.provenance,
                                producer_ref: part.part_id.clone(),
                                security_label: part.label.clone(),
                            };
                            b.push_literal("{\"content\":");
                            if let Some(img) = wire_image(&part.atom, &part.part_id, provider)? {
                                let caption =
                                    part_is_wrapped(part).then_some(part.rendered_content.as_str());
                                emit_openai_image_content(&mut b, mode, caption, &img, meta)?;
                            } else {
                                b.push_json_string_slot(&part.rendered_content, meta)?;
                            }
                            b.push_literal(",\"role\":\"user\"}");
                            idx += 1;
                        }
                        TurnPartRole::AssistantText => {
                            b.push_literal("{\"content\":");
                            b.push_json_string_slot(
                                &part.rendered_content,
                                SlotMeta {
                                    origin: part.label.provenance,
                                    producer_ref: part.part_id.clone(),
                                    security_label: part.label.clone(),
                                },
                            )?;
                            if let Some(phase) = state {
                                b.push_literal(",\"phase\":");
                                b.push_json_literal(phase)?;
                            }
                            b.push_literal(",\"role\":\"assistant\"}");
                            idx += 1;
                        }
                        TurnPartRole::AssistantToolUse {
                            call_id,
                            tool_name,
                            arguments,
                        } => match mode {
                            OpenAiWireMode::ChatCompletions => {
                                b.push_literal("{\"role\":\"assistant\",\"tool_calls\":[");
                                let mut first_tc = true;
                                while idx < parts.len() {
                                    if let TurnPartRole::AssistantToolUse {
                                        call_id,
                                        tool_name,
                                        arguments,
                                    } = &parts[idx].role
                                    {
                                        if !first_tc {
                                            b.push_literal(",");
                                        }
                                        first_tc = false;
                                        let args_json = canonicalize_json_value(arguments)
                                            .map_err(|e| {
                                                L3Error::SerializationError(e.to_string())
                                            })?;
                                        b.push_literal("{\"function\":{\"arguments\":");
                                        b.push_json_string_slot(
                                            &args_json,
                                            SlotMeta {
                                                origin: parts[idx].label.provenance,
                                                producer_ref: parts[idx].part_id.clone(),
                                                security_label: parts[idx].label.clone(),
                                            },
                                        )?;
                                        b.push_literal(",\"name\":");
                                        b.push_json_string_slot(
                                            tool_name,
                                            SlotMeta {
                                                origin: parts[idx].label.provenance,
                                                producer_ref: format!(
                                                    "{}:tool_name",
                                                    parts[idx].part_id
                                                ),
                                                security_label: parts[idx].label.clone(),
                                            },
                                        )?;
                                        b.push_literal("},\"id\":");
                                        b.push_json_string_slot(
                                            call_id,
                                            SlotMeta {
                                                origin: parts[idx].label.provenance,
                                                producer_ref: format!(
                                                    "{}:call_id",
                                                    parts[idx].part_id
                                                ),
                                                security_label: parts[idx].label.clone(),
                                            },
                                        )?;
                                        b.push_literal(",\"type\":\"function\"}");
                                        idx += 1;
                                    } else {
                                        break;
                                    }
                                }
                                b.push_literal("]}");
                            }
                            OpenAiWireMode::Responses => {
                                // The model's own spelling when it means the same: OpenAI drops
                                // later reasoning when earlier items change.
                                let args_json = match state {
                                    Some(raw)
                                        if serde_json::from_str::<serde_json::Value>(raw)
                                            .is_ok_and(|v| v == *arguments) =>
                                    {
                                        raw.to_string()
                                    }
                                    _ => canonicalize_json_value(arguments)
                                        .map_err(|e| L3Error::SerializationError(e.to_string()))?,
                                };
                                b.push_literal("{\"arguments\":");
                                b.push_json_string_slot(
                                    &args_json,
                                    SlotMeta {
                                        origin: part.label.provenance,
                                        producer_ref: part.part_id.clone(),
                                        security_label: part.label.clone(),
                                    },
                                )?;
                                b.push_literal(",\"call_id\":");
                                b.push_json_string_slot(
                                    call_id,
                                    SlotMeta {
                                        origin: part.label.provenance,
                                        producer_ref: format!("{}:call_id", part.part_id),
                                        security_label: part.label.clone(),
                                    },
                                )?;
                                b.push_literal(",\"name\":");
                                b.push_json_string_slot(
                                    tool_name,
                                    SlotMeta {
                                        origin: part.label.provenance,
                                        producer_ref: format!("{}:tool_name", part.part_id),
                                        security_label: part.label.clone(),
                                    },
                                )?;
                                b.push_literal(",\"type\":\"function_call\"}");
                                idx += 1;
                            }
                        },
                        TurnPartRole::ToolResult { call_id, .. } => {
                            match mode {
                                OpenAiWireMode::ChatCompletions => {
                                    b.push_literal("{\"content\":");
                                    b.push_json_string_slot(
                                        &part.rendered_content,
                                        SlotMeta {
                                            origin: part.label.provenance,
                                            producer_ref: part.part_id.clone(),
                                            security_label: part.label.clone(),
                                        },
                                    )?;
                                    b.push_literal(",\"role\":\"tool\",\"tool_call_id\":");
                                    b.push_json_string_slot(
                                        call_id,
                                        SlotMeta {
                                            origin: part.label.provenance,
                                            producer_ref: format!("{}:tool_call_id", part.part_id),
                                            security_label: part.label.clone(),
                                        },
                                    )?;
                                    b.push_literal("}");
                                }
                                OpenAiWireMode::Responses => {
                                    b.push_literal("{\"call_id\":");
                                    b.push_json_string_slot(
                                        call_id,
                                        SlotMeta {
                                            origin: part.label.provenance,
                                            producer_ref: format!("{}:tool_call_id", part.part_id),
                                            security_label: part.label.clone(),
                                        },
                                    )?;
                                    b.push_literal(",\"output\":");
                                    let meta = SlotMeta {
                                        origin: part.label.provenance,
                                        producer_ref: part.part_id.clone(),
                                        security_label: part.label.clone(),
                                    };
                                    // Responses takes images in a function call's output;
                                    // Chat Completions tool messages take only text, so
                                    // there the model gets the descriptor.
                                    if let Some(img) =
                                        wire_image(&part.atom, &part.part_id, provider)?
                                    {
                                        emit_openai_image_content(
                                            &mut b,
                                            mode,
                                            Some(&part.rendered_content),
                                            &img,
                                            meta,
                                        )?;
                                    } else {
                                        b.push_json_string_slot(&part.rendered_content, meta)?;
                                    }
                                    b.push_literal(",\"type\":\"function_call_output\"}");
                                }
                            }
                            idx += 1;
                        }
                    }
                }
            }
            TailEntry::Delta(delta) => {
                if msg_emitted {
                    b.push_literal(",");
                }
                msg_emitted = true;
                conversation_emitted = true;
                let meta = SlotMeta {
                    origin: delta.label.provenance,
                    producer_ref: delta.delta_id.clone(),
                    security_label: delta.label.clone(),
                };
                b.push_literal("{\"content\":");
                if let Some(img) = wire_image(&delta.atom, &delta.delta_id, provider)? {
                    emit_openai_image_content(
                        &mut b,
                        mode,
                        Some(&delta.rendered_content),
                        &img,
                        meta,
                    )?;
                } else {
                    b.push_json_string_slot(&delta.rendered_content, meta)?;
                }
                b.push_literal(",\"role\":\"user\"}");
            }
        }
    }
    if !conversation_emitted {
        return Err(L3Error::EmptyConversation);
    }

    b.push_literal("],\"model\":");
    b.push_json_string_slot(
        &layout.target_model.model_id,
        SlotMeta {
            origin: ProvenanceOrigin::TrustedDeterministic,
            producer_ref: "target_model:model_id".into(),
            security_label: SecurityLabel::bottom(),
        },
    )?;

    // The cache plan's reuse key: tenant, model and the stable segments (tools and
    // instructions by default), not the full prefix digest, so related requests keep
    // routing to the same cache when their facts or data differ.
    let plan = crate::cache::plan_cache(layout, &caps)
        .map_err(|e| L3Error::ValidationFailed(format!("cache plan: {e}")))?;
    let has_cache_key = plan.reuse_key.is_some();
    // No key when the target's capabilities say it takes none.
    if let Some(cache_key) = plan.reuse_key {
        b.push_literal(",\"prompt_cache_key\":");
        b.push_json_string_slot(
            &cache_key,
            SlotMeta {
                origin: ProvenanceOrigin::TrustedDeterministic,
                producer_ref: "openai:prompt_cache_key".into(),
                security_label: SecurityLabel::bottom(),
            },
        )?;
    }
    if layout.context_profile.cache_ttl == crate::profile::CacheTtl::OpenAi24h {
        if layout
            .request_params
            .extra
            .contains_key("prompt_cache_retention")
        {
            return Err(L3Error::ValidationFailed(
                "request_params.extra may not set `prompt_cache_retention` when CacheTtl::OpenAi24h is set".into(),
            ));
        }
        b.push_literal(",\"prompt_cache_retention\":\"24h\"");
    }

    let effort = openai_reasoning_effort(&layout.target_model, &caps)?;
    let summary = if mode == OpenAiWireMode::Responses {
        layout.request_params.reasoning_summary
    } else {
        None
    };
    if effort.is_some() || summary.is_some() {
        match mode {
            OpenAiWireMode::ChatCompletions => {
                if let Some(e) = effort {
                    b.push_literal(&format!(",\"reasoning_effort\":\"{e}\""));
                }
            }
            OpenAiWireMode::Responses => {
                b.push_literal(",\"reasoning\":{");
                let mut wrote = false;
                if let Some(e) = effort {
                    b.push_literal(&format!("\"effort\":\"{e}\""));
                    wrote = true;
                }
                if let Some(s) = summary {
                    if wrote {
                        b.push_literal(",");
                    }
                    b.push_literal(&format!("\"summary\":\"{}\"", s.wire_name()));
                }
                b.push_literal("}");
            }
        }
    }

    if mode == OpenAiWireMode::Responses && layout.request_params.include_encrypted_reasoning {
        if layout.request_params.extra.contains_key("include") {
            return Err(L3Error::ValidationFailed(
                "request_params.extra may not set `include` when include_encrypted_reasoning is true"
                    .into(),
            ));
        }
        b.push_literal(",\"include\":[\"reasoning.encrypted_content\"]");
    }

    let has_any_tools = !layout.zone0_tool_catalog.is_empty() || !layout.server_tools.is_empty();
    if let Some(par) = layout.request_params.parallel_tool_calls {
        if !has_any_tools {
            return Err(L3Error::ValidationFailed(
                "OpenAI parallel_tool_calls requires at least one declared or server tool".into(),
            ));
        }
        if layout
            .request_params
            .extra
            .contains_key("parallel_tool_calls")
        {
            return Err(L3Error::ValidationFailed(
                "request_params.extra may not set `parallel_tool_calls` when typed field is set"
                    .into(),
            ));
        }
        b.push_literal(if par {
            ",\"parallel_tool_calls\":true"
        } else {
            ",\"parallel_tool_calls\":false"
        });
    }

    if let Some(so) = &layout.request_params.structured_output {
        let format_field = match mode {
            OpenAiWireMode::ChatCompletions => "response_format",
            OpenAiWireMode::Responses => "text",
        };
        if layout.request_params.extra.contains_key(format_field) {
            return Err(L3Error::ValidationFailed(format!(
                "request_params.extra may not set `{format_field}` when structured_output is set"
            )));
        }
        let mut inner = serde_json::json!({
            "name": so.name,
            "schema": so.schema,
            "strict": so.strict,
        });
        if let Some(desc) = &so.description {
            inner["description"] = serde_json::Value::String(desc.clone());
        }
        match mode {
            OpenAiWireMode::ChatCompletions => {
                let obj = serde_json::json!({
                    "type": "json_schema",
                    "json_schema": inner,
                });
                b.push_literal(",\"response_format\":");
                b.push_raw_json_slot(
                    &obj,
                    SlotMeta {
                        origin: ProvenanceOrigin::TrustedDeterministic,
                        producer_ref: "request_params:structured_output".into(),
                        security_label: SecurityLabel::bottom(),
                    },
                )?;
            }
            OpenAiWireMode::Responses => {
                let mut fmt_obj = inner.as_object().cloned().unwrap_or_default();
                fmt_obj.insert(
                    "type".into(),
                    serde_json::Value::String("json_schema".into()),
                );
                let obj = serde_json::json!({ "format": fmt_obj });
                b.push_literal(",\"text\":");
                b.push_raw_json_slot(
                    &obj,
                    SlotMeta {
                        origin: ProvenanceOrigin::TrustedDeterministic,
                        producer_ref: "request_params:structured_output".into(),
                        security_label: SecurityLabel::bottom(),
                    },
                )?;
            }
        }
    }

    if let Some(tc) = &layout.request_params.tool_choice {
        if !has_any_tools {
            return Err(L3Error::ValidationFailed(
                "OpenAI tool_choice requires at least one declared or server tool".into(),
            ));
        }
        if layout.request_params.extra.contains_key("tool_choice") {
            return Err(L3Error::ValidationFailed(
                "request_params.extra may not set `tool_choice` when typed tool_choice is set"
                    .into(),
            ));
        }
        b.push_literal(",\"tool_choice\":");
        match tc {
            crate::l0::ToolChoice::Auto => b.push_literal("\"auto\""),
            crate::l0::ToolChoice::Any => b.push_literal("\"required\""),
            crate::l0::ToolChoice::None => b.push_literal("\"none\""),
            crate::l0::ToolChoice::Tool(name) => match mode {
                OpenAiWireMode::ChatCompletions => {
                    b.push_literal("{\"function\":{\"name\":");
                    b.push_json_string_slot(
                        name,
                        SlotMeta {
                            origin: ProvenanceOrigin::TrustedDeterministic,
                            producer_ref: "request_params:tool_choice".into(),
                            security_label: SecurityLabel::bottom(),
                        },
                    )?;
                    b.push_literal("},\"type\":\"function\"}");
                }
                OpenAiWireMode::Responses => {
                    b.push_literal("{\"name\":");
                    b.push_json_string_slot(
                        name,
                        SlotMeta {
                            origin: ProvenanceOrigin::TrustedDeterministic,
                            producer_ref: "request_params:tool_choice".into(),
                            security_label: SecurityLabel::bottom(),
                        },
                    )?;
                    b.push_literal(",\"type\":\"function\"}");
                }
            },
        }
    }

    if !layout.server_tools.is_empty() && mode == OpenAiWireMode::ChatCompletions {
        return Err(L3Error::ValidationFailed(
            "OpenAI Chat Completions does not support provider-executed server_tools; use OpenAiResponses".into(),
        ));
    }

    if !layout.zone0_tool_catalog.is_empty() || !layout.server_tools.is_empty() {
        let (tool_prefix, tool_suffix) = match mode {
            OpenAiWireMode::ChatCompletions => (
                "{\"function\":{\"description\":",
                "},\"type\":\"function\"}",
            ),
            OpenAiWireMode::Responses => ("{\"description\":", ",\"type\":\"function\"}"),
        };
        b.push_literal(",\"tools\":[");
        let mut emitted = 0usize;
        for t in layout.zone0_tool_catalog.iter() {
            if emitted > 0 {
                b.push_literal(",");
            }
            emitted += 1;
            let sanitized_schema = normalize_openai_tool_schema(&t.tool.input_schema);
            b.push_literal(tool_prefix);
            b.push_json_string_slot(
                &t.tool.description,
                SlotMeta {
                    origin: t.label.provenance,
                    producer_ref: format!("{}:description", t.unit_id),
                    security_label: t.label.clone(),
                },
            )?;
            b.push_literal(",\"name\":");
            b.push_json_string_slot(
                &t.tool.name,
                SlotMeta {
                    origin: t.label.provenance,
                    producer_ref: format!("{}:name", t.unit_id),
                    security_label: t.label.clone(),
                },
            )?;
            b.push_literal(",\"parameters\":");
            b.push_raw_json_slot(
                &sanitized_schema,
                SlotMeta {
                    origin: t.label.provenance,
                    producer_ref: format!("{}:schema", t.unit_id),
                    security_label: t.label.clone(),
                },
            )?;
            if t.tool.strict || !caps.omit_false_tool_strict {
                b.push_literal(",\"strict\":");
                b.push_literal(if t.tool.strict { "true" } else { "false" });
            }
            b.push_literal(tool_suffix);
        }
        for (si, st) in layout.server_tools.iter().enumerate() {
            let entry = match st {
                crate::l0::ServerTool::WebSearch {
                    allowed_domains,
                    blocked_domains,
                    max_uses,
                } => {
                    if !blocked_domains.is_empty() || max_uses.is_some() {
                        return Err(L3Error::ValidationFailed(
                            "OpenAI Responses web_search does not support blocked_domains or max_uses".into(),
                        ));
                    }
                    let mut m = serde_json::Map::new();
                    if !allowed_domains.is_empty() {
                        m.insert(
                            "filters".into(),
                            serde_json::json!({ "allowed_domains": allowed_domains }),
                        );
                    }
                    m.insert("type".into(), serde_json::json!("web_search"));
                    serde_json::Value::Object(m)
                }
                crate::l0::ServerTool::CodeExecution => {
                    serde_json::json!({"container": {"type": "auto"}, "type": "code_interpreter"})
                }
                crate::l0::ServerTool::FileSearch { vector_store_ids } => {
                    serde_json::json!({"type": "file_search", "vector_store_ids": vector_store_ids})
                }
                crate::l0::ServerTool::RemoteMcp {
                    server_label,
                    server_url,
                    allowed_tools,
                    require_approval,
                } => {
                    let mut m = serde_json::Map::new();
                    if !allowed_tools.is_empty() {
                        m.insert("allowed_tools".into(), serde_json::json!(allowed_tools));
                    }
                    if let Some(ra) = require_approval {
                        m.insert("require_approval".into(), serde_json::json!(ra));
                    }
                    m.insert("server_label".into(), serde_json::json!(server_label));
                    m.insert("server_url".into(), serde_json::json!(server_url));
                    m.insert("type".into(), serde_json::json!("mcp"));
                    serde_json::Value::Object(m)
                }
                other => {
                    return Err(L3Error::ValidationFailed(format!(
                        "OpenAI Responses does not support server tool {other:?}"
                    )));
                }
            };
            if emitted > 0 {
                b.push_literal(",");
            }
            emitted += 1;
            b.push_raw_json_slot(
                &entry,
                SlotMeta {
                    origin: ProvenanceOrigin::TrustedDeterministic,
                    producer_ref: format!("server_tool:{si}"),
                    security_label: SecurityLabel::bottom(),
                },
            )?;
        }
        b.push_literal("]");
    }

    if layout.request_params.stream {
        if layout.request_params.extra.contains_key("stream") {
            return Err(L3Error::ValidationFailed(
                "request_params.extra may not set `stream` when RequestParams::stream is true"
                    .into(),
            ));
        }
        b.push_literal(",\"stream\":true");
        if mode == OpenAiWireMode::ChatCompletions
            && !layout.request_params.extra.contains_key("stream_options")
        {
            b.push_literal(",\"stream_options\":{\"include_usage\":true}");
        }
    }

    let (sampling_keys, reserved_keys) = match mode {
        OpenAiWireMode::ChatCompletions => (&CHAT_SAMPLING_KEYS, CHAT_RESERVED_REQUEST_KEYS),
        OpenAiWireMode::Responses => (&RESPONSES_SAMPLING_KEYS, RESPONSES_RESERVED_REQUEST_KEYS),
    };
    emit_sampling_params(&mut b, &layout.request_params, sampling_keys)?;
    emit_extra_params(&mut b, &layout.request_params, provider, reserved_keys)?;
    b.push_literal("}");
    Ok(b.finish(layout.attempt_taint.clone(), usize::from(has_cache_key)))
}
