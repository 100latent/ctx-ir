//! Lowers an `L2Layout` to a Gemini `generateContent` request.

use crate::l0::{ContentAtom, ProvenanceOrigin, ProviderTarget, SecurityLabel, TurnPartRole};
use crate::l2::{L2Layout, LoweredTurnPart, TailEntry};
use crate::l3::{L3Error, L3WireArtifact};
use crate::providers::wire::*;
use crate::reasoning::ReasoningPlan;
use crate::replay::{bound_state_for, is_replayable, is_signed_text_part};

/// Top-level request keys this lowering writes itself; `RequestParams::extra` may not set
/// them.
const RESERVED_REQUEST_KEYS: &[&str] = &[
    "cachedContent",
    "cached_content",
    "contents",
    "generationConfig",
    "generation_config",
    "systemInstruction",
    "system_instruction",
    "tool_config",
    "tools",
];

/// Written inside `generationConfig`.
const SAMPLING_KEYS: SamplingKeys = SamplingKeys {
    temperature: "temperature",
    top_p: "topP",
    stop: Some("stopSequences"),
};

/// Gemini media part: `inlineData` for base64, `fileData` for a URL. Gemini takes PNG,
/// JPEG, WebP, PDF (`application/pdf`), and supported audio MIME types; it refuses GIF.
fn emit_gemini_image(
    b: &mut WireJsonBuilder,
    img: &WireImage<'_>,
    meta: SlotMeta,
) -> Result<(), L3Error> {
    if !matches!(img.mime_type, "image/png" | "image/jpeg" | "image/webp")
        && !img.is_pdf()
        && !img.is_audio()
    {
        return Err(L3Error::ValidationFailed(format!(
            "Gemini does not accept {} media ('{}'); send PNG, JPEG, WebP, PDF, or audio",
            img.mime_type, meta.producer_ref
        )));
    }
    if let Some(data) = img.source.as_base64() {
        b.push_literal("{\"inlineData\":{\"data\":");
        b.push_media_slot(data, image_meta(&meta), img.billed_tokens)?;
    } else if let Some(url) = img.source.as_url() {
        b.push_literal("{\"fileData\":{\"fileUri\":");
        b.push_media_slot(url, image_meta(&meta), img.billed_tokens)?;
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
    if let Some((part, signature)) =
        part.and_then(|p| Some((p, bound_state_for(&p.role, ProviderTarget::Gemini)?)))
    {
        b.push_literal(",\"thoughtSignature\":");
        b.push_json_string_slot(signature, part_meta(part))?;
    }
    Ok(())
}

pub(crate) fn lower(layout: &L2Layout) -> Result<L3WireArtifact, L3Error> {
    lower_with_cache(layout, None)
}

fn emit_system_instruction(b: &mut WireJsonBuilder, layout: &L2Layout) -> Result<(), L3Error> {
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
    Ok(())
}

fn emit_tools(b: &mut WireJsonBuilder, layout: &L2Layout) -> Result<(), L3Error> {
    if !layout.zone0_tool_catalog.is_empty() || !layout.server_tools.is_empty() {
        b.push_literal(",\"tools\":[");
        let mut emitted = 0usize;
        if !layout.zone0_tool_catalog.is_empty() {
            emitted += 1;
            b.push_literal("{\"functionDeclarations\":[");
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
            b.push_literal("]}");
        }
        for (si, st) in layout.server_tools.iter().enumerate() {
            let entry = match st {
                crate::l0::ServerTool::WebSearch {
                    allowed_domains,
                    blocked_domains,
                    max_uses,
                } => {
                    if !allowed_domains.is_empty()
                        || !blocked_domains.is_empty()
                        || max_uses.is_some()
                    {
                        return Err(L3Error::ValidationFailed(
                            "Gemini googleSearch does not support allowed_domains, blocked_domains, or max_uses".into(),
                        ));
                    }
                    serde_json::json!({"googleSearch": {}})
                }
                crate::l0::ServerTool::CodeExecution => serde_json::json!({"codeExecution": {}}),
                crate::l0::ServerTool::UrlContext => serde_json::json!({"urlContext": {}}),
                other => {
                    return Err(L3Error::ValidationFailed(format!(
                        "Gemini does not support server tool {other:?}"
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
    Ok(())
}

fn emit_tool_config(b: &mut WireJsonBuilder, layout: &L2Layout) -> Result<(), L3Error> {
    if let Some(tc) = &layout.request_params.tool_choice {
        if layout.zone0_tool_catalog.is_empty() && layout.server_tools.is_empty() {
            return Err(L3Error::ValidationFailed(
                "Gemini tool_choice requires at least one declared or server tool".into(),
            ));
        }
        if layout.request_params.extra.contains_key("toolConfig") {
            return Err(L3Error::ValidationFailed(
                "request_params.extra may not set `toolConfig` when typed tool_choice is set"
                    .into(),
            ));
        }
        b.push_literal(",\"toolConfig\":{\"functionCallingConfig\":{");
        match tc {
            crate::l0::ToolChoice::Auto => b.push_literal("\"mode\":\"AUTO\""),
            crate::l0::ToolChoice::Any => b.push_literal("\"mode\":\"ANY\""),
            crate::l0::ToolChoice::None => b.push_literal("\"mode\":\"NONE\""),
            crate::l0::ToolChoice::Tool(name) => {
                b.push_literal("\"allowedFunctionNames\":[");
                b.push_json_string_slot(
                    name,
                    SlotMeta {
                        origin: ProvenanceOrigin::TrustedDeterministic,
                        producer_ref: "request_params:tool_choice".into(),
                        security_label: SecurityLabel::bottom(),
                    },
                )?;
                b.push_literal("],\"mode\":\"ANY\"");
            }
        }
        b.push_literal("}}");
    }
    Ok(())
}

fn zone5_starts_with_user(layout: &L2Layout) -> bool {
    let first_non_notice = layout
        .zone5_history_and_deltas
        .entries
        .iter()
        .find(|e| !crate::lineage::is_notice(e));
    match first_non_notice {
        Some(TailEntry::Delta(_)) => true,
        Some(TailEntry::Turn(turn)) => {
            let replays = layout
                .target_model
                .effective_capabilities()
                .replays_reasoning;
            turn.parts
                .iter()
                .enumerate()
                .find(|(i, part)| {
                    !matches!(part.role, TurnPartRole::AssistantReasoning { .. })
                        || (replays
                            && sends_reasoning(part, turn.parts.get(i + 1), ProviderTarget::Gemini))
                })
                .is_some_and(|(_, part)| !part.role.is_assistant())
        }
        None => false,
    }
}

fn should_cache_zone4(layout: &L2Layout) -> bool {
    let profile_caches_zone4 = layout
        .context_profile
        .segments
        .iter()
        .any(|s| s.stable && s.first_zone <= 4 && s.last_zone >= 4);
    if !profile_caches_zone4 || layout.zone4_mission_memory.is_empty() {
        return false;
    }
    zone5_starts_with_user(layout)
        || (layout
            .zone5_history_and_deltas
            .entries
            .iter()
            .all(crate::lineage::is_notice)
            && layout.opening_turn.is_some())
}
pub(crate) fn lower_cached_split(
    layout: &L2Layout,
    cached_content_name: &str,
    ttl_seconds: Option<u32>,
) -> Result<crate::l3::GeminiCachedSplitArtifact, L3Error> {
    layout
        .verify()
        .map_err(|e| L3Error::ValidationFailed(e.to_string()))?;
    if layout.target_model.provider != ProviderTarget::Gemini {
        return Err(L3Error::ValidationFailed(
            "compile_l2_to_gemini_cached_split requires ProviderTarget::Gemini".into(),
        ));
    }
    if let Some(caps) = &layout.target_model.capabilities {
        if caps.provider != ProviderTarget::Gemini {
            return Err(L3Error::ValidationFailed(format!(
                "target capabilities are for {:?}, but the target is Gemini",
                caps.provider
            )));
        }
    }
    if cached_content_name.trim().is_empty() {
        return Err(L3Error::ValidationFailed(
            "cached_content_name must not be empty".into(),
        ));
    }
    if ttl_seconds == Some(0) {
        return Err(L3Error::ValidationFailed(
            "Gemini cached content ttl_seconds must be greater than 0".into(),
        ));
    }
    if conversation_is_empty(layout) && layout.opening_turn.is_none() {
        return Err(L3Error::EmptyConversation);
    }

    let cache_zone4 = should_cache_zone4(layout);

    let mut b = WireJsonBuilder::new(ProviderTarget::Gemini, layout.target_model.model_id.clone());
    let cache_model = if layout.target_model.model_id.contains('/') {
        layout.target_model.model_id.clone()
    } else {
        format!("models/{}", layout.target_model.model_id)
    };
    b.push_literal("{\"model\":");
    b.push_json_string_slot(
        &cache_model,
        SlotMeta {
            origin: ProvenanceOrigin::TrustedDeterministic,
            producer_ref: "target_model:model_id".into(),
            security_label: SecurityLabel::bottom(),
        },
    )?;
    if cache_zone4 {
        b.push_literal(",\"contents\":[{\"parts\":[");
        for (idx, d) in layout.zone4_mission_memory.iter().enumerate() {
            if idx > 0 {
                b.push_literal(",");
            }
            let meta = SlotMeta {
                origin: d.label.provenance,
                producer_ref: d.unit_id.clone(),
                security_label: d.label.clone(),
            };
            if let Some(img) = wire_image(&d.atom, &d.unit_id, ProviderTarget::Gemini)? {
                b.push_literal("{\"text\":");
                b.push_json_string_slot(&d.escaped_xml, meta.clone())?;
                b.push_literal("},");
                emit_gemini_image(&mut b, &img, meta)?;
            } else {
                b.push_literal("{\"text\":");
                b.push_json_string_slot(&d.escaped_xml, meta)?;
                b.push_literal("}");
            }
        }
        b.push_literal("],\"role\":\"user\"}]");
    }
    emit_system_instruction(&mut b, layout)?;
    emit_tools(&mut b, layout)?;
    emit_tool_config(&mut b, layout)?;
    if let Some(secs) = ttl_seconds {
        b.push_literal(&format!(",\"ttl\":\"{secs}s\""));
    }
    b.push_literal("}");

    let mut prefix_taint = SecurityLabel::bottom();
    for t in &layout.zone0_tool_catalog {
        prefix_taint = prefix_taint.join(&t.label);
    }
    for p in &layout.zone1_tenant_policy {
        prefix_taint = prefix_taint.join(&p.label);
    }
    for r in &layout.zone2_role_playbook {
        prefix_taint = prefix_taint.join(&r.label);
    }
    for f in &layout.zone3_frozen_facts {
        prefix_taint = prefix_taint.join(&f.label);
    }
    if cache_zone4 {
        for d in &layout.zone4_mission_memory {
            prefix_taint = prefix_taint.join(&d.label);
        }
    }
    let create_cached_content = b.finish(prefix_taint, 1);
    let cached_prefix_digest = create_cached_content.whole_request_digest.clone();
    let generate_content_suffix = lower_with_cache(layout, Some(cached_content_name))?;
    Ok(crate::l3::GeminiCachedSplitArtifact {
        create_cached_content,
        generate_content_suffix,
        cached_prefix_digest,
    })
}

fn lower_with_cache(
    layout: &L2Layout,
    cached_content_name: Option<&str>,
) -> Result<L3WireArtifact, L3Error> {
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

    let zone4_already_cached = cached_content_name.is_some() && should_cache_zone4(layout);

    if !zone4_already_cached {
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
    }
    let opening = opening_turn_to_send(layout).or_else(|| {
        if zone4_already_cached
            && layout
                .zone5_history_and_deltas
                .entries
                .iter()
                .all(crate::lineage::is_notice)
        {
            layout.opening_turn.as_deref()
        } else {
            None
        }
    });
    if let Some(text) = opening {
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
                        && !(replays
                            && sends_reasoning(part, turn.parts.get(i + 1), ProviderTarget::Gemini))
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
    if grouped_contents.is_empty() {
        return Err(L3Error::EmptyConversation);
    }

    b.push_literal("{");
    if let Some(cc_name) = cached_content_name {
        b.push_literal("\"cachedContent\":");
        b.push_json_string_slot(
            cc_name,
            SlotMeta {
                origin: ProvenanceOrigin::TrustedDeterministic,
                producer_ref: "gemini:cached_content".into(),
                security_label: SecurityLabel::bottom(),
            },
        )?;
        b.push_literal(",");
    }
    b.push_literal("\"contents\":[");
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
                if bound_state_for(&part.role, ProviderTarget::Gemini).is_some() {
                    signature = Some(part);
                    continue;
                }
            }
            if !std::mem::take(&mut first_part) {
                b.push_literal(",");
            }
            if let Some((img, caption)) = user_item_image(item, ProviderTarget::Gemini)? {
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
                        if !is_replayable(&part.role, &part.atom, ProviderTarget::Gemini) {
                            return Err(L3Error::ValidationFailed(format!(
                                "reasoning part '{}' is not replayable for Gemini",
                                part.part_id
                            )));
                        }
                        let ContentAtom::TypedJson(item) = &part.atom else {
                            return Err(L3Error::ValidationFailed(format!(
                                "reasoning part '{}' has no Gemini part to replay",
                                part.part_id
                            )));
                        };
                        if !is_signed_text_part(item) {
                            return Err(L3Error::ValidationFailed(format!(
                                "reasoning part '{}' is not a valid signed Gemini text part",
                                part.part_id
                            )));
                        }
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
                        let tool_media =
                            if gemini_3 && layout.request_params.multimodal_tool_responses {
                                wire_image(&part.atom, &part.part_id, ProviderTarget::Gemini)?
                            } else {
                                None
                            };
                        if let Some(img) = tool_media {
                            b.push_literal(",\"parts\":[");
                            emit_gemini_image(&mut b, &img, part_meta(part))?;
                            b.push_literal("],\"response\":{\"content\":");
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
                            b.push_literal(if *is_error {
                                ",\"status\":\"error\"}}}"
                            } else {
                                ",\"status\":\"ok\"}}}"
                            });
                        } else {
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
        ReasoningPlan::ProviderDefault if layout.request_params.include_thoughts => {
            b.push_literal(",\"thinkingConfig\":{\"includeThoughts\":true}");
        }
        ReasoningPlan::ProviderDefault => {}
        ReasoningPlan::Off => {
            require_reasoning_off(
                &layout.target_model,
                &layout.target_model.effective_capabilities(),
            )?;
            b.push_literal(",\"thinkingConfig\":{\"thinkingBudget\":0}");
        }
        ReasoningPlan::Effort(level) => {
            if layout.request_params.include_thoughts {
                b.push_literal(&format!(
                    ",\"thinkingConfig\":{{\"includeThoughts\":true,\"thinkingLevel\":\"{}\"}}",
                    level.wire_name()
                ));
            } else {
                b.push_literal(&format!(
                    ",\"thinkingConfig\":{{\"thinkingLevel\":\"{}\"}}",
                    level.wire_name()
                ));
            }
        }
        ReasoningPlan::Budget(tokens) => {
            if layout.request_params.include_thoughts {
                b.push_literal(&format!(
                    ",\"thinkingConfig\":{{\"includeThoughts\":true,\"thinkingBudget\":{tokens}}}"
                ));
            } else {
                b.push_literal(&format!(
                    ",\"thinkingConfig\":{{\"thinkingBudget\":{tokens}}}"
                ));
            }
        }
    }
    if let Some(so) = &layout.request_params.structured_output {
        b.push_literal(",\"responseJsonSchema\":");
        b.push_raw_json_slot(
            &so.schema,
            SlotMeta {
                origin: ProvenanceOrigin::TrustedDeterministic,
                producer_ref: "request_params:structured_output".into(),
                security_label: SecurityLabel::bottom(),
            },
        )?;
        b.push_literal(",\"responseMimeType\":\"application/json\"");
    }
    // Gemini sampling settings live inside `generationConfig`.
    emit_sampling_params(&mut b, &layout.request_params, &SAMPLING_KEYS)?;
    b.push_literal("}");

    if cached_content_name.is_some() {
        if layout.request_params.extra.contains_key("toolConfig") {
            return Err(L3Error::ValidationFailed(
                "request_params.extra may not set `toolConfig` when `cachedContent` is used".into(),
            ));
        }
    } else {
        emit_system_instruction(&mut b, layout)?;
        emit_tool_config(&mut b, layout)?;
        emit_tools(&mut b, layout)?;
    }

    emit_extra_params(
        &mut b,
        &layout.request_params,
        ProviderTarget::Gemini,
        RESERVED_REQUEST_KEYS,
    )?;
    b.push_literal("}");
    Ok(b.finish(
        layout.attempt_taint.clone(),
        usize::from(cached_content_name.is_some()),
    ))
}
