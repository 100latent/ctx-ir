//! Lowers an `L2Layout` to an Anthropic Messages API request.

use crate::l0::{ContentAtom, ProvenanceOrigin, ProviderTarget, SecurityLabel, TurnPartRole};
use crate::l2::{L2Layout, TailEntry};
use crate::l3::{L3Error, L3WireArtifact};
use crate::profile::ThinkingMode;
use crate::providers::wire::*;
use crate::reasoning::ReasoningPlan;
use std::collections::HashSet;

/// Top-level request keys this lowering writes itself; `RequestParams::extra` may not set
/// them.
const RESERVED_REQUEST_KEYS: &[&str] = &[
    "max_tokens",
    "mcp_servers",
    "messages",
    "model",
    "stop_sequences",
    "system",
    "temperature",
    "thinking",
    "tools",
    "top_p",
];

const SAMPLING_KEYS: SamplingKeys = SamplingKeys {
    temperature: "temperature",
    top_p: "top_p",
    stop: Some("stop_sequences"),
};

/// Anthropic `image` or `document` (PDF) block body, after `{` (and any `cache_control`), through `}`.
fn emit_anthropic_image(
    b: &mut WireJsonBuilder,
    img: &WireImage<'_>,
    meta: SlotMeta,
) -> Result<(), L3Error> {
    if img.is_audio() {
        return Err(L3Error::ValidationFailed(format!(
            "Anthropic does not accept audio payloads ('{}', {})",
            meta.producer_ref, img.mime_type
        )));
    }
    let block_type = if img.is_pdf() { "document" } else { "image" };
    if let Some(data) = img.source.as_base64() {
        b.push_literal("\"source\":{\"data\":");
        b.push_media_slot(data, meta, img.billed_tokens)?;
        b.push_literal(",\"media_type\":");
        b.push_json_literal(img.mime_type)?;
        b.push_literal(",\"type\":\"base64\"}");
    } else if let Some(url) = img.source.as_url() {
        b.push_literal("\"source\":{\"type\":\"url\",\"url\":");
        b.push_media_slot(url, meta, img.billed_tokens)?;
        b.push_literal("}");
    }
    b.push_literal(",\"type\":\"");
    b.push_literal(block_type);
    b.push_literal("\"}");
    Ok(())
}

pub(crate) fn lower(layout: &L2Layout) -> Result<L3WireArtifact, L3Error> {
    if layout.target_model.output_headroom == 0 {
        return Err(L3Error::InvalidGenerationBudget(
            "Anthropic output_headroom must be > 0".into(),
        ));
    }
    let max_tokens = max_generated_tokens(layout)?;
    let caps = layout.target_model.effective_capabilities();

    let mut b = WireJsonBuilder::new(
        ProviderTarget::Anthropic,
        layout.target_model.model_id.clone(),
    );
    let mut breakpoints_used = 0usize;
    let opening_label = SecurityLabel::bottom();
    // The opening turn is always text, so it never carries an image.
    let opening_atom = ContentAtom::Text(String::new());

    b.push_literal("{\"max_tokens\":");
    b.push_literal(&max_tokens.to_string());

    let mcp_servers: Vec<(usize, serde_json::Value)> = layout
        .server_tools
        .iter()
        .enumerate()
        .filter_map(|(si, st)| match st {
            crate::l0::ServerTool::RemoteMcp {
                server_label,
                server_url,
                ..
            } => Some((
                si,
                serde_json::json!({
                    "name": server_label,
                    "type": "url",
                    "url": server_url,
                }),
            )),
            _ => None,
        })
        .collect();
    if !mcp_servers.is_empty() {
        b.push_literal(",\"mcp_servers\":[");
        for (i, (si, entry)) in mcp_servers.iter().enumerate() {
            if i > 0 {
                b.push_literal(",");
            }
            b.push_raw_json_slot(
                entry,
                SlotMeta {
                    origin: ProvenanceOrigin::TrustedDeterministic,
                    producer_ref: format!("server_tool:{si}:mcp_server"),
                    security_label: SecurityLabel::bottom(),
                },
            )?;
        }
        b.push_literal("]");
    }

    // Group Zone 4 data (user role) + Zone 5 chronological entries into alternating user/assistant messages.
    let mut grouped_messages: Vec<(&'static str, Vec<UserOrTurnPart<'_>>)> = Vec::new();

    for d in &layout.zone4_mission_memory {
        push_grouped_part(
            &mut grouped_messages,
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
            &mut grouped_messages,
            "user",
            UserOrTurnPart::Zone4Data {
                unit_id: OPENING_TURN_REF,
                text,
                label: &opening_label,
                atom: &opening_atom,
            },
        );
    }
    // (message index, part index, blocks contributed) at the end of each Zone 5 entry.
    let mut zone5_entry_ends: Vec<(usize, usize, usize)> = Vec::new();
    let has_pixels = |atom: &ContentAtom| {
        matches!(
            atom,
            ContentAtom::MediaRef {
                source: Some(_),
                ..
            }
        )
    };
    for entry in &layout.zone5_history_and_deltas.entries {
        let mut emitted_blocks = 0usize;
        let mut emitted_parts = 0usize;
        match entry {
            TailEntry::Turn(turn) => {
                for part in &turn.parts {
                    if matches!(part.role, TurnPartRole::AssistantReasoning { .. })
                        && (!caps.replays_reasoning
                            || !crate::replay::is_replayable(
                                &part.role,
                                &part.atom,
                                ProviderTarget::Anthropic,
                            ))
                    {
                        continue;
                    }
                    let role = if part.role.is_assistant() {
                        "assistant"
                    } else {
                        "user"
                    };
                    push_grouped_part(&mut grouped_messages, role, UserOrTurnPart::TurnPart(part));
                    emitted_parts += 1;
                    emitted_blocks += 1 + usize::from(
                        part.role == TurnPartRole::UserText
                            && has_pixels(&part.atom)
                            && part_is_wrapped(part),
                    );
                }
            }
            TailEntry::Delta(delta) => {
                push_grouped_part(
                    &mut grouped_messages,
                    "user",
                    UserOrTurnPart::Delta {
                        delta_id: &delta.delta_id,
                        text: &delta.rendered_content,
                        label: &delta.label,
                        atom: &delta.atom,
                    },
                );
                emitted_parts += 1;
                emitted_blocks += 1 + usize::from(has_pixels(&delta.atom));
            }
        }
        if emitted_parts > 0 {
            if let Some((_, parts)) = grouped_messages.last() {
                zone5_entry_ends.push((
                    grouped_messages.len() - 1,
                    parts.len() - 1,
                    emitted_blocks,
                ));
            }
        }
    }
    if grouped_messages.is_empty() {
        return Err(L3Error::EmptyConversation);
    }

    let system_blocks = collect_trusted_system_blocks(layout)?;

    // Breakpoints come from the cache plan: the profile ranks its segments, and the
    // target's capabilities say how many static breakpoints there are (Anthropic: 4,
    // one held for the rolling history breakpoint). The plan never looks at Zone 5, so
    // the prefix breakpoints do not move when history first appears. The held slot is
    // the rolling breakpoint on the last block of the conversation, so an agent loop's
    // growing history is read from cache on the next turn. A cache lookup only walks
    // back `cache_lookback_blocks` blocks, so when the newest entry adds more than that
    // and a slot is spare, the end of the previous entry gets a breakpoint too.
    let plan = crate::cache::plan_cache(layout, &caps)
        .map_err(|e| L3Error::ValidationFailed(format!("cache plan: {e}")))?;
    let max_anthropic_breakpoints = usize::from(caps.max_cache_breakpoints);
    let cache_lookback_blocks = usize::from(caps.cache_lookback_blocks);
    let mut sys_bp_indices = HashSet::new();
    let mut place_z4_msg_bp = false;
    let mut place_tool_bp = false;
    for bp in &plan.static_breakpoints {
        match bp.zone {
            0 => place_tool_bp = true,
            1 => {
                if let Some(i) = system_blocks.iter().rposition(|blk| blk.zone <= 1) {
                    sys_bp_indices.insert(i);
                }
            }
            2 => {
                if let Some(i) = system_blocks.iter().rposition(|blk| blk.zone <= 2) {
                    sys_bp_indices.insert(i);
                }
            }
            3 => {
                if let Some(i) = system_blocks.iter().rposition(|blk| blk.zone == 3) {
                    sys_bp_indices.insert(i);
                }
            }
            _ => place_z4_msg_bp = true,
        }
    }
    let static_used = plan.static_breakpoints.len();
    let cc_literal = if layout.context_profile.cache_ttl == crate::profile::CacheTtl::Anthropic1h {
        "\"cache_control\":{\"ttl\":\"1h\",\"type\":\"ephemeral\"},"
    } else {
        "\"cache_control\":{\"type\":\"ephemeral\"},"
    };
    // Thinking blocks cannot carry `cache_control`; fall back to the preceding
    // non-reasoning block inside the same message when present.
    let fallback_non_reasoning = |m: usize, p: usize| -> Option<(usize, usize)> {
        let (_, parts) = grouped_messages.get(m)?;
        let is_reasoning_at = |idx: usize| {
            matches!(
                parts.get(idx),
                Some(UserOrTurnPart::TurnPart(pt))
                    if matches!(pt.role, TurnPartRole::AssistantReasoning { .. })
            )
        };
        if is_reasoning_at(p) {
            (0..p)
                .rev()
                .find(|&idx| !is_reasoning_at(idx))
                .map(|idx| (m, idx))
        } else {
            Some((m, p))
        }
    };
    let tail_bp = if caps.reserved_tail_breakpoints > 0 && static_used < max_anthropic_breakpoints {
        zone5_entry_ends
            .last()
            .and_then(|&(m, p, _)| fallback_non_reasoning(m, p))
    } else {
        None
    };
    let lookback_bp = if caps.reserved_tail_breakpoints > 0 {
        match zone5_entry_ends.as_slice() {
            [.., (pm, pp, _), (_, _, last_blocks)]
                if *last_blocks > cache_lookback_blocks
                    && static_used + 2 <= max_anthropic_breakpoints =>
            {
                fallback_non_reasoning(*pm, *pp)
            }
            _ => None,
        }
    } else {
        None
    };

    // Track last Zone4 part index inside grouped_messages[0] if any
    let z4_bp_part_idx = if place_z4_msg_bp {
        layout.zone4_mission_memory.len().checked_sub(1)
    } else {
        None
    };

    b.push_literal(",\"messages\":[");
    for (msg_idx, (role, parts)) in grouped_messages.iter().enumerate() {
        if msg_idx > 0 {
            b.push_literal(",");
        }
        b.push_literal("{\"content\":[");
        for (p_idx, item) in parts.iter().enumerate() {
            if p_idx > 0 {
                b.push_literal(",");
            }
            let emit_z4_bp = msg_idx == 0 && z4_bp_part_idx == Some(p_idx);
            let emit_tail_bp =
                tail_bp == Some((msg_idx, p_idx)) || lookback_bp == Some((msg_idx, p_idx));
            // An image goes as an `image` block, after its `<retrieved-data>` wrapper text
            // when it has one. A breakpoint goes on the image, the item's last block.
            if let Some((img, caption)) = user_item_image(item, ProviderTarget::Anthropic)? {
                let meta = item_meta(item);
                if let Some(text) = caption {
                    b.push_literal("{\"text\":");
                    b.push_json_string_slot(text, meta.clone())?;
                    b.push_literal(",\"type\":\"text\"},");
                }
                b.push_literal("{");
                if (emit_z4_bp || emit_tail_bp) && breakpoints_used < max_anthropic_breakpoints {
                    b.push_literal(cc_literal);
                    breakpoints_used += 1;
                }
                emit_anthropic_image(&mut b, &img, image_meta(&meta))?;
                continue;
            }
            b.push_literal("{");
            // Thinking blocks cannot carry `cache_control`.
            let is_reasoning = matches!(
                item,
                UserOrTurnPart::TurnPart(p) if matches!(p.role, TurnPartRole::AssistantReasoning { .. })
            );
            if (emit_z4_bp || emit_tail_bp)
                && !is_reasoning
                && breakpoints_used < max_anthropic_breakpoints
            {
                b.push_literal(cc_literal);
                breakpoints_used += 1;
            }
            match item {
                UserOrTurnPart::Zone4Data {
                    unit_id,
                    text,
                    label,
                    ..
                } => {
                    b.push_literal("\"text\":");
                    b.push_json_string_slot(
                        text,
                        SlotMeta {
                            origin: label.provenance,
                            producer_ref: (*unit_id).to_string(),
                            security_label: (*label).clone(),
                        },
                    )?;
                    b.push_literal(",\"type\":\"text\"}");
                }
                UserOrTurnPart::Delta {
                    delta_id,
                    text,
                    label,
                    ..
                } => {
                    b.push_literal("\"text\":");
                    b.push_json_string_slot(
                        text,
                        SlotMeta {
                            origin: label.provenance,
                            producer_ref: (*delta_id).to_string(),
                            security_label: (*label).clone(),
                        },
                    )?;
                    b.push_literal(",\"type\":\"text\"}");
                }
                UserOrTurnPart::TurnPart(part) => match &part.role {
                    TurnPartRole::AssistantReasoning {
                        signature,
                        redacted,
                        ..
                    } => {
                        if *redacted {
                            b.push_literal("\"data\":");
                            b.push_json_string_slot(
                                &part.rendered_content,
                                SlotMeta {
                                    origin: part.label.provenance,
                                    producer_ref: part.part_id.clone(),
                                    security_label: part.label.clone(),
                                },
                            )?;
                            b.push_literal(",\"type\":\"redacted_thinking\"}");
                        } else {
                            b.push_literal("\"signature\":");
                            b.push_json_string_slot(
                                signature.as_deref().unwrap_or(""),
                                SlotMeta {
                                    origin: part.label.provenance,
                                    producer_ref: format!("{}:signature", part.part_id),
                                    security_label: part.label.clone(),
                                },
                            )?;
                            b.push_literal(",\"thinking\":");
                            b.push_json_string_slot(
                                &part.rendered_content,
                                SlotMeta {
                                    origin: part.label.provenance,
                                    producer_ref: part.part_id.clone(),
                                    security_label: part.label.clone(),
                                },
                            )?;
                            b.push_literal(",\"type\":\"thinking\"}");
                        }
                    }
                    TurnPartRole::UserText | TurnPartRole::AssistantText => {
                        b.push_literal("\"text\":");
                        b.push_json_string_slot(
                            &part.rendered_content,
                            SlotMeta {
                                origin: part.label.provenance,
                                producer_ref: part.part_id.clone(),
                                security_label: part.label.clone(),
                            },
                        )?;
                        b.push_literal(",\"type\":\"text\"}");
                    }
                    TurnPartRole::AssistantToolUse {
                        call_id,
                        tool_name,
                        arguments,
                    } => {
                        b.push_literal("\"id\":");
                        b.push_json_string_slot(
                            call_id,
                            SlotMeta {
                                origin: part.label.provenance,
                                producer_ref: format!("{}:call_id", part.part_id),
                                security_label: part.label.clone(),
                            },
                        )?;
                        b.push_literal(",\"input\":");
                        b.push_raw_json_slot(
                            arguments,
                            SlotMeta {
                                origin: part.label.provenance,
                                producer_ref: part.part_id.clone(),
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
                        b.push_literal(",\"type\":\"tool_use\"}");
                    }
                    TurnPartRole::ToolResult {
                        call_id, is_error, ..
                    } => {
                        let meta = SlotMeta {
                            origin: part.label.provenance,
                            producer_ref: part.part_id.clone(),
                            security_label: part.label.clone(),
                        };
                        b.push_literal("\"content\":");
                        // A tool result's image goes inside its content, after the
                        // wrapper text.
                        if let Some(img) =
                            wire_image(&part.atom, &part.part_id, ProviderTarget::Anthropic)?
                        {
                            b.push_literal("[{\"text\":");
                            b.push_json_string_slot(&part.rendered_content, meta.clone())?;
                            b.push_literal(",\"type\":\"text\"},{");
                            emit_anthropic_image(&mut b, &img, image_meta(&meta))?;
                            b.push_literal("]");
                        } else {
                            b.push_json_string_slot(&part.rendered_content, meta)?;
                        }
                        if *is_error {
                            b.push_literal(",\"is_error\":true");
                        }
                        b.push_literal(",\"tool_use_id\":");
                        b.push_json_string_slot(
                            call_id,
                            SlotMeta {
                                origin: part.label.provenance,
                                producer_ref: format!("{}:tool_use_id", part.part_id),
                                security_label: part.label.clone(),
                            },
                        )?;
                        b.push_literal(",\"type\":\"tool_result\"}");
                    }
                },
            }
        }
        b.push_literal("],\"role\":");
        b.push_json_string_slot(
            role,
            SlotMeta {
                origin: ProvenanceOrigin::TrustedDeterministic,
                producer_ref: format!("anthropic:msg_role:{msg_idx}"),
                security_label: SecurityLabel::bottom(),
            },
        )?;
        b.push_literal("}");
    }
    b.push_literal("]");

    if let Some(version) = &caps.anthropic_version_body {
        b.push_literal(",\"anthropic_version\":");
        b.push_json_string_slot(
            version,
            SlotMeta {
                origin: ProvenanceOrigin::TrustedDeterministic,
                producer_ref: "target_model:anthropic_version".into(),
                security_label: SecurityLabel::bottom(),
            },
        )?;
    }

    if !caps.omit_model_field {
        b.push_literal(",\"model\":");
        b.push_json_string_slot(
            &layout.target_model.model_id,
            SlotMeta {
                origin: ProvenanceOrigin::TrustedDeterministic,
                producer_ref: "target_model:model_id".into(),
                security_label: SecurityLabel::bottom(),
            },
        )?;
    }

    if layout.request_params.stream {
        if layout.request_params.extra.contains_key("stream") {
            return Err(L3Error::ValidationFailed(
                "request_params.extra may not set `stream` when RequestParams::stream is true"
                    .into(),
            ));
        }
        b.push_literal(",\"stream\":true");
    }

    b.push_literal(",\"system\":[");
    for (idx, blk) in system_blocks.iter().enumerate() {
        if idx > 0 {
            b.push_literal(",");
        }
        b.push_literal("{");
        if sys_bp_indices.contains(&idx) && breakpoints_used < max_anthropic_breakpoints {
            b.push_literal(cc_literal);
            breakpoints_used += 1;
        }
        b.push_literal("\"text\":");
        b.push_json_string_slot(
            &blk.text,
            SlotMeta {
                origin: blk.origin,
                producer_ref: blk.producer_ref.clone(),
                security_label: blk.label.clone(),
            },
        )?;
        b.push_literal(",\"type\":\"text\"}");
    }
    b.push_literal("]");

    let mut params = layout.request_params.clone();
    let mut output_config_map: Option<serde_json::Map<String, serde_json::Value>> = None;
    let effort_level = match layout.target_model.reasoning_plan() {
        ReasoningPlan::ProviderDefault => None,
        ReasoningPlan::Off => {
            require_reasoning_off(&layout.target_model, &caps)?;
            b.push_literal(",\"thinking\":{\"type\":\"disabled\"}");
            None
        }
        ReasoningPlan::Effort(level) => {
            b.push_literal(",\"thinking\":{\"type\":\"adaptive\"}");
            Some(level)
        }
        ReasoningPlan::Budget(tokens) if caps.thinking == ThinkingMode::Budgeted => {
            if tokens < 1_024 {
                return Err(L3Error::InvalidGenerationBudget(format!(
                    "model '{}' needs thinking budget_tokens >= 1024, got {tokens}",
                    layout.target_model.model_id
                )));
            }
            b.push_literal(&format!(
                ",\"thinking\":{{\"budget_tokens\":{tokens},\"type\":\"enabled\"}}"
            ));
            None
        }
        // Claude 4.6 and later take adaptive thinking; a fixed `budget_tokens` is rejected
        // with a 400 on current models. The budget still reserves output room.
        ReasoningPlan::Budget(_) => {
            b.push_literal(",\"thinking\":{\"type\":\"adaptive\"}");
            None
        }
    };

    if effort_level.is_some() || params.structured_output.is_some() {
        let mut config = match params.extra.remove("output_config") {
            None => serde_json::Map::new(),
            Some(serde_json::Value::Object(map)) => map,
            Some(_) => {
                return Err(L3Error::ValidationFailed(
                    "request_params.extra.output_config must be a JSON object".into(),
                ))
            }
        };
        if let Some(level) = effort_level {
            if config.contains_key("effort") {
                return Err(L3Error::ValidationFailed(
                    "request_params.extra may not set `output_config.effort`, which ctx-ir \
                     writes from the reasoning setting"
                        .into(),
                ));
            }
            config.insert("effort".into(), level.wire_name().into());
        }
        if let Some(so) = &params.structured_output {
            if config.contains_key("format") {
                return Err(L3Error::ValidationFailed(
                    "request_params.extra may not set `output_config.format` when structured_output is set"
                        .into(),
                ));
            }
            config.insert(
                "format".into(),
                serde_json::json!({
                    "type": "json_schema",
                    "schema": so.schema,
                }),
            );
        }
        output_config_map = Some(config);
    }
    if let Some(config) = output_config_map {
        let config = canonical_json(&serde_json::Value::Object(config))?;
        b.push_literal(&format!(",\"output_config\":{config}"));
    }

    let has_any_tools = !layout.zone0_tool_catalog.is_empty() || !layout.server_tools.is_empty();
    if params.tool_choice.is_some() && !has_any_tools {
        return Err(L3Error::ValidationFailed(
            "Anthropic tool_choice requires at least one declared or server tool".into(),
        ));
    }
    if params.tool_choice.is_some() || (params.parallel_tool_calls == Some(false) && has_any_tools)
    {
        if params.extra.contains_key("tool_choice") {
            return Err(L3Error::ValidationFailed(
                "request_params.extra may not set `tool_choice` when typed tool_choice/parallel_tool_calls is set".into(),
            ));
        }
        let tc = params
            .tool_choice
            .as_ref()
            .unwrap_or(&crate::l0::ToolChoice::Auto);
        let disable_par =
            params.parallel_tool_calls == Some(false) && !matches!(tc, crate::l0::ToolChoice::None);
        b.push_literal(",\"tool_choice\":{");
        if disable_par {
            b.push_literal("\"disable_parallel_tool_use\":true,");
        }
        match tc {
            crate::l0::ToolChoice::Auto => b.push_literal("\"type\":\"auto\""),
            crate::l0::ToolChoice::Any => b.push_literal("\"type\":\"any\""),
            crate::l0::ToolChoice::None => b.push_literal("\"type\":\"none\""),
            crate::l0::ToolChoice::Tool(name) => {
                b.push_literal("\"name\":");
                b.push_json_string_slot(
                    name,
                    SlotMeta {
                        origin: ProvenanceOrigin::TrustedDeterministic,
                        producer_ref: "request_params:tool_choice".into(),
                        security_label: SecurityLabel::bottom(),
                    },
                )?;
                b.push_literal(",\"type\":\"tool\"");
            }
        }
        b.push_literal("}");
    }

    if !layout.zone0_tool_catalog.is_empty() || !layout.server_tools.is_empty() {
        b.push_literal(",\"tools\":[");
        let last_idx = layout.zone0_tool_catalog.len().saturating_sub(1);
        let mut emitted = 0usize;
        for (idx, t) in layout.zone0_tool_catalog.iter().enumerate() {
            if emitted > 0 {
                b.push_literal(",");
            }
            emitted += 1;
            b.push_literal("{");
            if place_tool_bp && idx == last_idx && breakpoints_used < max_anthropic_breakpoints {
                b.push_literal(cc_literal);
                breakpoints_used += 1;
            }
            b.push_literal("\"description\":");
            b.push_json_string_slot(
                &t.tool.description,
                SlotMeta {
                    origin: t.label.provenance,
                    producer_ref: format!("{}:description", t.unit_id),
                    security_label: t.label.clone(),
                },
            )?;
            b.push_literal(",\"input_schema\":");
            b.push_raw_json_slot(
                &t.tool.input_schema,
                SlotMeta {
                    origin: t.label.provenance,
                    producer_ref: format!("{}:schema", t.unit_id),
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
            if t.tool.strict {
                b.push_literal(",\"strict\":true");
            }
            b.push_literal("}");
        }
        for (si, st) in layout.server_tools.iter().enumerate() {
            let entry = match st {
                crate::l0::ServerTool::WebSearch {
                    allowed_domains,
                    blocked_domains,
                    max_uses,
                } => {
                    if !allowed_domains.is_empty() && !blocked_domains.is_empty() {
                        return Err(L3Error::ValidationFailed(
                            "Anthropic web_search cannot specify both allowed_domains and blocked_domains".into(),
                        ));
                    }
                    let mut m = serde_json::Map::new();
                    if !allowed_domains.is_empty() {
                        m.insert("allowed_domains".into(), serde_json::json!(allowed_domains));
                    }
                    if !blocked_domains.is_empty() {
                        m.insert("blocked_domains".into(), serde_json::json!(blocked_domains));
                    }
                    if let Some(mu) = max_uses {
                        m.insert("max_uses".into(), serde_json::json!(mu));
                    }
                    m.insert("name".into(), serde_json::json!("web_search"));
                    m.insert("type".into(), serde_json::json!("web_search_20250305"));
                    serde_json::Value::Object(m)
                }
                crate::l0::ServerTool::CodeExecution => serde_json::json!({
                    "name": "code_execution",
                    "type": "code_execution_20250522"
                }),
                crate::l0::ServerTool::RemoteMcp {
                    server_label,
                    allowed_tools,
                    ..
                } => {
                    let mut m = serde_json::Map::new();
                    if !allowed_tools.is_empty() {
                        let mut configs = serde_json::Map::new();
                        for tool in allowed_tools {
                            configs.insert(tool.clone(), serde_json::json!({"enabled": true}));
                        }
                        m.insert("configs".into(), serde_json::Value::Object(configs));
                        m.insert(
                            "default_config".into(),
                            serde_json::json!({"enabled": false}),
                        );
                    }
                    m.insert("mcp_server_name".into(), serde_json::json!(server_label));
                    m.insert("type".into(), serde_json::json!("mcp_toolset"));
                    serde_json::Value::Object(m)
                }
                other => {
                    return Err(L3Error::ValidationFailed(format!(
                        "Anthropic does not support server tool {other:?}"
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

    emit_sampling_params(&mut b, &params, &SAMPLING_KEYS)?;
    emit_extra_params(
        &mut b,
        &params,
        ProviderTarget::Anthropic,
        RESERVED_REQUEST_KEYS,
    )?;
    b.push_literal("}");
    Ok(b.finish(layout.attempt_taint.clone(), breakpoints_used))
}
