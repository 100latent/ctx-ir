//! Lowers an `L2Layout` to a Gemini `generateContent` request.

use crate::l0::{ContentAtom, ProvenanceOrigin, ProviderTarget, SecurityLabel, TurnPartRole};
use crate::l2::{L2Layout, LoweredTurnPart, TailEntry};
use crate::l3::{L3Error, L3WireArtifact};
use crate::media::MediaSource;
use crate::providers::wire::*;
use crate::reasoning::ReasoningPlan;
use crate::replay::bound_state;

/// Top-level request keys this lowering writes itself; `RequestParams::extra` may not set
/// them.
const RESERVED_REQUEST_KEYS: &[&str] =
    &["contents", "generationConfig", "systemInstruction", "tools"];

/// Written inside `generationConfig`.
const SAMPLING_KEYS: SamplingKeys = SamplingKeys {
    temperature: "temperature",
    top_p: "topP",
    stop: Some("stopSequences"),
};

/// Gemini image part: `inlineData` for base64, `fileData` for a URL. Gemini takes PNG,
/// JPEG and WebP (and HEIC/HEIF, which ctx-ir does not send); it refuses GIF, and a
/// `fileData` part needs a known MIME type.
fn emit_gemini_image(
    b: &mut WireJsonBuilder,
    img: &WireImage<'_>,
    meta: SlotMeta,
) -> Result<(), L3Error> {
    if !matches!(img.mime_type, "image/png" | "image/jpeg" | "image/webp") {
        return Err(L3Error::ValidationFailed(format!(
            "Gemini does not accept {} images ('{}'); send PNG, JPEG or WebP",
            img.mime_type, meta.producer_ref
        )));
    }
    match img.source {
        MediaSource::Base64 { data } => {
            b.push_literal("{\"inlineData\":{\"data\":");
            b.push_media_slot(data, image_meta(&meta), img.billed_tokens)?;
        }
        MediaSource::Url { url } => {
            b.push_literal("{\"fileData\":{\"fileUri\":");
            b.push_media_slot(url, image_meta(&meta), img.billed_tokens)?;
        }
    }
    b.push_literal(",\"mimeType\":");
    b.push_json_literal(img.mime_type)?;
    b.push_literal("}}");
    Ok(())
}

/// Google's documented stand-in for a function call that has no thought signature because
/// Gemini did not make it, or because it was made for another model.
const NO_SIGNATURE: &str = "skip_thought_signature_validator";

/// True for a versioned model ID below Gemini 3. Those models neither require thought
/// signatures nor match calls by ID. Aliases and tuned models count as current.
fn predates_gemini_3(model_id: &str) -> bool {
    model_id
        .to_ascii_lowercase()
        .rsplit_once("gemini-")
        .and_then(|(_, v)| {
            let end = v.find(|c: char| !c.is_ascii_digit()).unwrap_or(v.len());
            v[..end].parse::<u32>().ok()
        })
        .is_some_and(|major| major < 3)
}

fn part_meta(part: &LoweredTurnPart) -> SlotMeta {
    SlotMeta {
        origin: part.label.provenance,
        producer_ref: part.part_id.clone(),
        security_label: part.label.clone(),
    }
}

fn call_id_meta(part: &LoweredTurnPart) -> SlotMeta {
    SlotMeta {
        producer_ref: format!("{}:call_id", part.part_id),
        ..part_meta(part)
    }
}

fn emit_signature(b: &mut WireJsonBuilder, part: Option<&LoweredTurnPart>) -> Result<(), L3Error> {
    if let Some((part, signature)) = part.and_then(|p| Some((p, bound_state(&p.role)?))) {
        b.push_literal(",\"thoughtSignature\":");
        b.push_json_string_slot(signature, part_meta(part))?;
    }
    Ok(())
}

pub(crate) fn lower(layout: &L2Layout) -> Result<L3WireArtifact, L3Error> {
    if layout.target_model.output_headroom == 0 {
        return Err(L3Error::InvalidGenerationBudget(
            "Gemini output_headroom must be > 0".into(),
        ));
    }

    let max_tokens = max_generated_tokens(layout)?;
    let mut b = WireJsonBuilder::new(ProviderTarget::Gemini, layout.target_model.model_id.clone());
    let replays = layout
        .target_model
        .effective_capabilities()
        .replays_reasoning;
    let gemini_3 = !predates_gemini_3(&layout.target_model.model_id);
    let opening_label = SecurityLabel::bottom();
    // The opening turn is always text, so it never carries an image.
    let opening_atom = ContentAtom::Text(String::new());

    let mut grouped_contents: Vec<(&'static str, Vec<UserOrTurnPart<'_>>)> = Vec::new();

    for d in &layout.zone4_mission_memory {
        push_grouped_part(
            &mut grouped_contents,
            "user",
            UserOrTurnPart::Zone4Data {
                unit_id: &d.unit_id,
                text: &d.escaped_xml,
                label: &d.label,
                atom: &d.atom,
            },
        );
    }
    if let Some(text) = opening_turn_to_send(layout) {
        push_grouped_part(
            &mut grouped_contents,
            "user",
            UserOrTurnPart::Zone4Data {
                unit_id: OPENING_TURN_REF,
                text,
                label: &opening_label,
                atom: &opening_atom,
            },
        );
    }
    for entry in &layout.zone5_history_and_deltas.entries {
        match entry {
            TailEntry::Turn(turn) => {
                for (i, part) in turn.parts.iter().enumerate() {
                    if matches!(part.role, TurnPartRole::AssistantReasoning { .. })
                        && !(replays && sends_reasoning(part, turn.parts.get(i + 1)))
                    {
                        continue;
                    }
                    let role = if part.role.is_assistant() {
                        "model"
                    } else {
                        "user"
                    };
                    push_grouped_part(&mut grouped_contents, role, UserOrTurnPart::TurnPart(part));
                }
            }
            TailEntry::Delta(delta) => {
                push_grouped_part(
                    &mut grouped_contents,
                    "user",
                    UserOrTurnPart::Delta {
                        delta_id: &delta.delta_id,
                        text: &delta.rendered_content,
                        label: &delta.label,
                        atom: &delta.atom,
                    },
                );
            }
        }
    }

    b.push_literal("{\"contents\":[");
    for (c_idx, (role, parts)) in grouped_contents.iter().enumerate() {
        if c_idx > 0 {
            b.push_literal(",");
        }
        b.push_literal("{\"parts\":[");
        // The thought signature that belongs on the next part.
        let mut signature: Option<&LoweredTurnPart> = None;
        let mut first_call = true;
        let mut first_part = true;
        for item in parts {
            if let UserOrTurnPart::TurnPart(part) = item {
                if bound_state(&part.role).is_some() {
                    signature = Some(part);
                    continue;
                }
            }
            if !std::mem::take(&mut first_part) {
                b.push_literal(",");
            }
            if let Some((img, caption)) = user_item_image(item)? {
                let meta = item_meta(item);
                if let Some(text) = caption {
                    b.push_literal("{\"text\":");
                    b.push_json_string_slot(text, meta.clone())?;
                    b.push_literal("},");
                }
                emit_gemini_image(&mut b, &img, meta)?;
                continue;
            }
            match item {
                UserOrTurnPart::Zone4Data {
                    unit_id,
                    text,
                    label,
                    ..
                } => {
                    b.push_literal("{\"text\":");
                    b.push_json_string_slot(
                        text,
                        SlotMeta {
                            origin: label.provenance,
                            producer_ref: (*unit_id).to_string(),
                            security_label: (*label).clone(),
                        },
                    )?;
                    b.push_literal("}");
                }
                UserOrTurnPart::Delta {
                    delta_id,
                    text,
                    label,
                    ..
                } => {
                    b.push_literal("{\"text\":");
                    b.push_json_string_slot(
                        text,
                        SlotMeta {
                            origin: label.provenance,
                            producer_ref: (*delta_id).to_string(),
                            security_label: (*label).clone(),
                        },
                    )?;
                    b.push_literal("}");
                }
                UserOrTurnPart::TurnPart(part) => match &part.role {
                    // A signed part that goes back whole.
                    TurnPartRole::AssistantReasoning { .. } => {
                        let ContentAtom::TypedJson(item) = &part.atom else {
                            return Err(L3Error::ValidationFailed(format!(
                                "reasoning part '{}' has no Gemini part to replay",
                                part.part_id
                            )));
                        };
                        b.push_raw_json_slot(item, part_meta(part))?;
                    }
                    TurnPartRole::UserText | TurnPartRole::AssistantText => {
                        b.push_literal("{\"text\":");
                        b.push_json_string_slot(
                            &part.rendered_content,
                            SlotMeta {
                                origin: part.label.provenance,
                                producer_ref: part.part_id.clone(),
                                security_label: part.label.clone(),
                            },
                        )?;
                        emit_signature(&mut b, signature.take())?;
                        b.push_literal("}");
                    }
                    TurnPartRole::AssistantToolUse {
                        call_id,
                        tool_name,
                        arguments,
                    } => {
                        b.push_literal("{\"functionCall\":{\"args\":");
                        b.push_raw_json_slot(
                            arguments,
                            SlotMeta {
                                origin: part.label.provenance,
                                producer_ref: part.part_id.clone(),
                                security_label: part.label.clone(),
                            },
                        )?;
                        if gemini_3 {
                            b.push_literal(",\"id\":");
                            b.push_json_string_slot(call_id, call_id_meta(part))?;
                        }
                        b.push_literal(",\"name\":");
                        b.push_json_string_slot(
                            tool_name,
                            SlotMeta {
                                origin: part.label.provenance,
                                producer_ref: format!("{}:tool_name", part.part_id),
                                security_label: part.label.clone(),
                            },
                        )?;
                        b.push_literal("}");
                        let is_first = std::mem::take(&mut first_call);
                        match signature.take() {
                            Some(sig) => emit_signature(&mut b, Some(sig))?,
                            None if is_first && gemini_3 => {
                                b.push_literal(",\"thoughtSignature\":");
                                b.push_json_literal(NO_SIGNATURE)?;
                            }
                            None => {}
                        }
                        b.push_literal("}");
                    }
                    TurnPartRole::ToolResult {
                        call_id,
                        tool_name,
                        is_error,
                    } => {
                        b.push_literal("{\"functionResponse\":{");
                        // Gemini 3 pairs a response with its call by ID.
                        if gemini_3 {
                            b.push_literal("\"id\":");
                            b.push_json_string_slot(call_id, call_id_meta(part))?;
                            b.push_literal(",");
                        }
                        b.push_literal("\"name\":");
                        b.push_json_string_slot(
                            tool_name,
                            SlotMeta {
                                origin: part.label.provenance,
                                producer_ref: format!("{}:tool_name", part.part_id),
                                security_label: part.label.clone(),
                            },
                        )?;
                        b.push_literal(",\"response\":{\"content\":");
                        b.push_json_string_slot(
                            &part.rendered_content,
                            SlotMeta {
                                origin: part.label.provenance,
                                producer_ref: part.part_id.clone(),
                                security_label: part.label.clone(),
                            },
                        )?;
                        b.push_literal(",\"is_error\":");
                        b.push_literal(if *is_error { "true" } else { "false" });
                        b.push_literal("}}}");
                    }
                },
            }
        }
        b.push_literal("],\"role\":");
        b.push_json_string_slot(
            role,
            SlotMeta {
                origin: ProvenanceOrigin::TrustedDeterministic,
                producer_ref: format!("gemini:content_role:{c_idx}"),
                security_label: SecurityLabel::bottom(),
            },
        )?;
        b.push_literal("}");
    }
    b.push_literal("]");

    b.push_literal(",\"generationConfig\":{\"maxOutputTokens\":");
    b.push_literal(&max_tokens.to_string());
    match layout.target_model.reasoning_plan() {
        ReasoningPlan::ProviderDefault => {}
        ReasoningPlan::Off => {
            require_reasoning_off(
                &layout.target_model,
                &layout.target_model.effective_capabilities(),
            )?;
            b.push_literal(",\"thinkingConfig\":{\"thinkingBudget\":0}");
        }
        ReasoningPlan::Effort(level) => b.push_literal(&format!(
            ",\"thinkingConfig\":{{\"thinkingLevel\":\"{}\"}}",
            level.wire_name()
        )),
        ReasoningPlan::Budget(tokens) => b.push_literal(&format!(
            ",\"thinkingConfig\":{{\"thinkingBudget\":{tokens}}}"
        )),
    }
    // Gemini sampling settings live inside `generationConfig`.
    emit_sampling_params(&mut b, &layout.request_params, &SAMPLING_KEYS)?;
    b.push_literal("}");

    let system_blocks = collect_trusted_system_blocks(layout)?;
    b.push_literal(",\"systemInstruction\":{\"parts\":[");
    for (idx, blk) in system_blocks.iter().enumerate() {
        if idx > 0 {
            b.push_literal(",");
        }
        b.push_literal("{\"text\":");
        b.push_json_string_slot(
            &blk.text,
            SlotMeta {
                origin: blk.origin,
                producer_ref: blk.producer_ref.clone(),
                security_label: blk.label.clone(),
            },
        )?;
        b.push_literal("}");
    }
    b.push_literal("]}");

    if !layout.zone0_tool_catalog.is_empty() {
        b.push_literal(",\"tools\":[{\"functionDeclarations\":[");
        for (idx, t) in layout.zone0_tool_catalog.iter().enumerate() {
            if idx > 0 {
                b.push_literal(",");
            }
            b.push_literal("{\"description\":");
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
            let sanitized_schema = strip_cache_control_from_schema(&t.tool.input_schema);
            b.push_raw_json_slot(
                &sanitized_schema,
                SlotMeta {
                    origin: t.label.provenance,
                    producer_ref: format!("{}:schema", t.unit_id),
                    security_label: t.label.clone(),
                },
            )?;
            b.push_literal("}");
        }
        b.push_literal("]}]");
    }

    emit_extra_params(
        &mut b,
        &layout.request_params,
        ProviderTarget::Gemini,
        RESERVED_REQUEST_KEYS,
    )?;
    b.push_literal("}");
    Ok(b.finish(layout.attempt_taint.clone(), 0))
}
