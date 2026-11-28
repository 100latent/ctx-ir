//! L3: Provider wire lowering (Anthropic, OpenAI, Gemini) paired with an invertible
//! `EnvelopeTemplate` lens (`materialize()`, `lift_envelope()`) and translation validation.

use crate::l0::{
    canonicalize_json_value, sha256_hex, ProviderTarget, ProvenanceOrigin, SecurityLabel,
    TurnPartRole,
};
use crate::l2::{L2Layout, LoweredTurnPart};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;

/// Encoding strategy for a dynamic slot inside `EnvelopeTemplate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SlotEncoding {
    /// Decoded UTF-8 bytes encoded as a canonical JSON string literal `"..."`.
    JsonString,
    /// Decoded UTF-8 bytes representing a canonical JSON value spliced verbatim.
    RawJson,
}

/// Slot descriptor inside an invertible `EnvelopeTemplate`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvelopeSlot {
    pub slot_index: usize,
    pub encoding: SlotEncoding,
    pub origin: ProvenanceOrigin,
    pub producer_ref: String,
    pub content_key_ids: Vec<String>,
    pub security_label: SecurityLabel,
    pub expected_decoded_digest: String,
}

/// Structural wire skeleton containing static JSON chunks interleaved with typed slots.
/// Invariant: `chunks.len() == slots.len() + 1`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EnvelopeTemplate {
    pub provider: ProviderTarget,
    pub model_id: String,
    pub chunks: Vec<Vec<u8>>,
    pub slots: Vec<EnvelopeSlot>,
}

/// Exact byte-offset span and provenance attribution for one slot on the wire.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentSpan {
    pub slot_index: usize,
    pub encoding: SlotEncoding,
    pub origin: ProvenanceOrigin,
    pub producer_ref: String,
    pub content_key_ids: Vec<String>,
    pub security_label: SecurityLabel,
    pub decoded_digest: String,
    pub wire_start: usize,
    pub wire_end: usize,
}

/// Complete L3 output handed to a model gateway and audit verifier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct L3WireArtifact {
    pub provider: ProviderTarget,
    pub wire_body: Vec<u8>,
    pub whole_request_digest: String,
    pub envelope: EnvelopeTemplate,
    pub decoded_segments: Vec<Vec<u8>>,
    pub segment_map: Vec<SegmentSpan>,
    pub attempt_taint: SecurityLabel,
    pub cache_breakpoints_used: usize,
}

/// Result of lifting an existing `wire_body` back through an `EnvelopeTemplate`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiftedEnvelope {
    pub decoded_segments: Vec<Vec<u8>>,
    pub spans: Vec<SegmentSpan>,
}

/// Translation-validation audit report for an `L3WireArtifact`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationReport {
    pub provider: ProviderTarget,
    pub byte_exact_rebuild: bool,
    pub total_wire_bytes: usize,
    pub accounted_segment_bytes: usize,
    pub unaccounted_bytes: usize,
    pub slot_count: usize,
    pub cache_breakpoints_used: usize,
}

/// Errors arising during L3 lowering, envelope materialization, lifting, or validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum L3Error {
    SerializationError(String),
    TemplateShapeMismatch { chunks: usize, slots: usize },
    SegmentCountMismatch { expected: usize, actual: usize },
    InvalidUtf8Segment { slot_index: usize },
    InvalidJsonSegment { slot_index: usize, detail: String },
    EnvelopeMismatch { detail: String },
    ValidationFailed(String),
}

impl fmt::Display for L3Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SerializationError(msg) => write!(f, "L3 serialization error: {msg}"),
            Self::TemplateShapeMismatch { chunks, slots } => {
                write!(f, "invalid EnvelopeTemplate: chunks ({chunks}) != slots + 1 ({})", slots + 1)
            }
            Self::SegmentCountMismatch { expected, actual } => {
                write!(f, "segment count mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidUtf8Segment { slot_index } => {
                write!(f, "slot {slot_index} decoded bytes are not valid UTF-8")
            }
            Self::InvalidJsonSegment { slot_index, detail } => {
                write!(f, "slot {slot_index} is not valid JSON: {detail}")
            }
            Self::EnvelopeMismatch { detail } => write!(f, "envelope lift mismatch: {detail}"),
            Self::ValidationFailed(msg) => write!(f, "L3 wire validation failed: {msg}"),
        }
    }
}

impl std::error::Error for L3Error {}

struct SlotMeta {
    origin: ProvenanceOrigin,
    producer_ref: String,
    security_label: SecurityLabel,
}

struct WireJsonBuilder {
    provider: ProviderTarget,
    model_id: String,
    wire_body: Vec<u8>,
    current_chunk: Vec<u8>,
    chunks: Vec<Vec<u8>>,
    slots: Vec<EnvelopeSlot>,
    decoded_segments: Vec<Vec<u8>>,
    segment_map: Vec<SegmentSpan>,
}

impl WireJsonBuilder {
    fn new(provider: ProviderTarget, model_id: String) -> Self {
        Self {
            provider,
            model_id,
            wire_body: Vec::new(),
            current_chunk: Vec::new(),
            chunks: Vec::new(),
            slots: Vec::new(),
            decoded_segments: Vec::new(),
            segment_map: Vec::new(),
        }
    }

    fn push_literal(&mut self, s: &str) {
        self.current_chunk.extend_from_slice(s.as_bytes());
        self.wire_body.extend_from_slice(s.as_bytes());
    }

    fn push_json_string_literal(&mut self, s: &str) -> Result<(), L3Error> {
        let encoded =
            serde_json::to_vec(s).map_err(|e| L3Error::SerializationError(e.to_string()))?;
        self.current_chunk.extend_from_slice(&encoded);
        self.wire_body.extend_from_slice(&encoded);
        Ok(())
    }

    fn push_json_string_slot(&mut self, text: &str, meta: SlotMeta) -> Result<(), L3Error> {
        self.chunks.push(std::mem::take(&mut self.current_chunk));
        let wire_encoded =
            serde_json::to_vec(text).map_err(|e| L3Error::SerializationError(e.to_string()))?;
        let decoded = text.as_bytes().to_vec();
        self.record_slot(SlotEncoding::JsonString, decoded, wire_encoded, meta);
        Ok(())
    }

    fn push_raw_json_slot(
        &mut self,
        value: &serde_json::Value,
        meta: SlotMeta,
    ) -> Result<(), L3Error> {
        self.chunks.push(std::mem::take(&mut self.current_chunk));
        let canonical = canonicalize_json_value(value)
            .map_err(|e| L3Error::SerializationError(e.to_string()))?;
        let bytes = canonical.into_bytes();
        self.record_slot(SlotEncoding::RawJson, bytes.clone(), bytes, meta);
        Ok(())
    }

    fn record_slot(
        &mut self,
        encoding: SlotEncoding,
        decoded: Vec<u8>,
        wire_encoded: Vec<u8>,
        meta: SlotMeta,
    ) {
        let slot_index = self.slots.len();
        let wire_start = self.wire_body.len();
        self.wire_body.extend_from_slice(&wire_encoded);
        let wire_end = self.wire_body.len();
        let decoded_digest = sha256_hex(&decoded);
        let label = meta.security_label.normalized();

        self.slots.push(EnvelopeSlot {
            slot_index,
            encoding,
            origin: meta.origin,
            producer_ref: meta.producer_ref.clone(),
            content_key_ids: label.content_key_ids.clone(),
            security_label: label.clone(),
            expected_decoded_digest: decoded_digest.clone(),
        });
        self.segment_map.push(SegmentSpan {
            slot_index,
            encoding,
            origin: meta.origin,
            producer_ref: meta.producer_ref,
            content_key_ids: label.content_key_ids.clone(),
            security_label: label,
            decoded_digest,
            wire_start,
            wire_end,
        });
        self.decoded_segments.push(decoded);
    }

    fn finish(mut self, attempt_taint: SecurityLabel, cache_breakpoints_used: usize) -> L3WireArtifact {
        self.chunks.push(std::mem::take(&mut self.current_chunk));
        let whole_request_digest = sha256_hex(&self.wire_body);
        L3WireArtifact {
            provider: self.provider,
            wire_body: self.wire_body,
            whole_request_digest,
            envelope: EnvelopeTemplate {
                provider: self.provider,
                model_id: self.model_id,
                chunks: self.chunks,
                slots: self.slots,
            },
            decoded_segments: self.decoded_segments,
            segment_map: self.segment_map,
            attempt_taint,
            cache_breakpoints_used,
        }
    }
}

/// Shared non-turn system/context blocks extracted in strict Zone 1 -> Zone 4 order.
struct OrderedSystemBlock {
    zone: u8,
    producer_ref: String,
    origin: ProvenanceOrigin,
    label: SecurityLabel,
    text: String,
}

fn collect_ordered_system_blocks(layout: &L2Layout) -> Vec<OrderedSystemBlock> {
    let mut blocks = Vec::new();
    let hdr = &layout.zone1_tenant_header;
    blocks.push(OrderedSystemBlock {
        zone: 1,
        producer_ref: format!("tenant_header:{}", hdr.tenant_id),
        origin: ProvenanceOrigin::TrustedDeterministic,
        label: SecurityLabel::bottom(),
        text: format!(
            "[TENANT_SCOPE tenant={} execution={} digest={}]",
            hdr.tenant_id, hdr.execution_id, hdr.scope_digest
        ),
    });
    for p in &layout.zone1_tenant_policy {
        blocks.push(OrderedSystemBlock {
            zone: 1,
            producer_ref: p.unit_id.clone(),
            origin: p.label.provenance,
            label: p.label.clone(),
            text: p.content.clone(),
        });
    }
    for r in &layout.zone2_role_playbook {
        blocks.push(OrderedSystemBlock {
            zone: 2,
            producer_ref: r.unit_id.clone(),
            origin: r.label.provenance,
            label: r.label.clone(),
            text: r.content.clone(),
        });
    }
    for f in &layout.zone3_frozen_facts {
        blocks.push(OrderedSystemBlock {
            zone: 3,
            producer_ref: f.unit_id.clone(),
            origin: f.label.provenance,
            label: f.label.clone(),
            text: f.rendered_text.clone(),
        });
    }
    for d in &layout.zone4_mission_memory {
        blocks.push(OrderedSystemBlock {
            zone: 4,
            producer_ref: d.unit_id.clone(),
            origin: d.label.provenance,
            label: d.label.clone(),
            text: d.escaped_xml.clone(),
        });
    }
    blocks
}

/// Lowers `L2Layout` into a provider-specific `L3WireArtifact` with invertible `EnvelopeTemplate`.
pub fn compile_l2_to_l3(layout: &L2Layout) -> Result<L3WireArtifact, L3Error> {
    match layout.target_model.provider {
        ProviderTarget::Anthropic => lower_anthropic(layout),
        ProviderTarget::OpenAI => lower_openai(layout),
        ProviderTarget::Gemini => lower_gemini(layout),
    }
}

fn lower_anthropic(layout: &L2Layout) -> Result<L3WireArtifact, L3Error> {
    let mut b = WireJsonBuilder::new(ProviderTarget::Anthropic, layout.target_model.model_id.clone());
    let mut breakpoints_used = 0usize;
    const MAX_ANTHROPIC_BREAKPOINTS: usize = 4;

    b.push_literal("{\"max_tokens\":");
    b.push_literal(&layout.target_model.output_headroom.to_string());

    // Group turn parts into alternating user/assistant Anthropic messages
    let mut grouped_messages: Vec<(&'static str, Vec<&LoweredTurnPart>)> = Vec::new();
    for turn in &layout.zone5_history_and_deltas.turns {
        for part in &turn.parts {
            let role = match &part.role {
                TurnPartRole::UserText | TurnPartRole::ToolResult { .. } => "user",
                TurnPartRole::AssistantText | TurnPartRole::AssistantToolUse { .. } => "assistant",
            };
            if let Some((last_role, parts)) = grouped_messages.last_mut() {
                if *last_role == role {
                    parts.push(part);
                    continue;
                }
            }
            grouped_messages.push((role, vec![part]));
        }
    }

    b.push_literal(",\"messages\":[");
    let has_deltas = !layout.zone5_history_and_deltas.deltas.is_empty();
    let msg_count = grouped_messages.len();
    for (msg_idx, (role, parts)) in grouped_messages.iter().enumerate() {
        if msg_idx > 0 {
            b.push_literal(",");
        }
        b.push_literal("{\"content\":[");
        for (p_idx, part) in parts.iter().enumerate() {
            if p_idx > 0 {
                b.push_literal(",");
            }
            match &part.role {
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
                    b.push_literal(",\"type\":\"text\"}");
                }
                TurnPartRole::AssistantToolUse {
                    call_id,
                    tool_name,
                    arguments,
                } => {
                    b.push_literal("{\"id\":");
                    b.push_json_string_literal(call_id)?;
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
                    b.push_json_string_literal(tool_name)?;
                    b.push_literal(",\"type\":\"tool_use\"}");
                }
                TurnPartRole::ToolResult {
                    call_id, is_error, ..
                } => {
                    b.push_literal("{\"content\":");
                    b.push_json_string_slot(
                        &part.rendered_content,
                        SlotMeta {
                            origin: part.label.provenance,
                            producer_ref: part.part_id.clone(),
                            security_label: part.label.clone(),
                        },
                    )?;
                    if *is_error {
                        b.push_literal(",\"is_error\":true");
                    }
                    b.push_literal(",\"tool_use_id\":");
                    b.push_json_string_literal(call_id)?;
                    b.push_literal(",\"type\":\"tool_result\"}");
                }
            }
        }
        b.push_literal("],\"role\":");
        b.push_json_string_literal(role)?;
        b.push_literal("}");
    }

    if has_deltas {
        if msg_count > 0 {
            b.push_literal(",");
        }
        b.push_literal("{\"content\":[");
        for (d_idx, delta) in layout.zone5_history_and_deltas.deltas.iter().enumerate() {
            if d_idx > 0 {
                b.push_literal(",");
            }
            b.push_literal("{\"text\":");
            b.push_json_string_slot(
                &delta.rendered_content,
                SlotMeta {
                    origin: delta.label.provenance,
                    producer_ref: delta.delta_id.clone(),
                    security_label: delta.label.clone(),
                },
            )?;
            b.push_literal(",\"type\":\"text\"}");
        }
        b.push_literal("],\"role\":\"user\"}");
    }
    b.push_literal("]");

    b.push_literal(",\"model\":");
    b.push_json_string_literal(&layout.target_model.model_id)?;

    // Determine which system blocks get cache_control breakpoints (up to 4 total across tools + system)
    let system_blocks = collect_ordered_system_blocks(layout);
    let last_zone2_idx = system_blocks.iter().rposition(|blk| blk.zone <= 2);
    let last_zone3_idx = system_blocks.iter().rposition(|blk| blk.zone == 3);
    let last_zone4_idx = system_blocks.iter().rposition(|blk| blk.zone == 4);

    let reserve_tool_bp = if !layout.zone0_tool_catalog.is_empty() { 1 } else { 0 };
    let mut sys_bp_indices = HashSet::new();
    for candidate in [last_zone2_idx, last_zone3_idx, last_zone4_idx].into_iter().flatten() {
        if reserve_tool_bp + sys_bp_indices.len() < MAX_ANTHROPIC_BREAKPOINTS {
            sys_bp_indices.insert(candidate);
        }
    }

    b.push_literal(",\"system\":[");
    for (idx, blk) in system_blocks.iter().enumerate() {
        if idx > 0 {
            b.push_literal(",");
        }
        b.push_literal("{");
        if sys_bp_indices.contains(&idx) {
            b.push_literal("\"cache_control\":{\"type\":\"ephemeral\"},");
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

    if layout.target_model.thinking_budget > 0 {
        b.push_literal(",\"thinking\":{\"budget_tokens\":");
        b.push_literal(&layout.target_model.thinking_budget.to_string());
        b.push_literal(",\"type\":\"enabled\"}");
    }

    if !layout.zone0_tool_catalog.is_empty() {
        b.push_literal(",\"tools\":[");
        let last_idx = layout.zone0_tool_catalog.len() - 1;
        for (idx, t) in layout.zone0_tool_catalog.iter().enumerate() {
            if idx > 0 {
                b.push_literal(",");
            }
            b.push_literal("{");
            if idx == last_idx && breakpoints_used < MAX_ANTHROPIC_BREAKPOINTS {
                b.push_literal("\"cache_control\":{\"type\":\"ephemeral\"},");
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
            b.push_json_string_literal(&t.tool.name)?;
            b.push_literal("}");
        }
        b.push_literal("]");
    }

    b.push_literal("}");
    Ok(b.finish(layout.attempt_taint.clone(), breakpoints_used))
}

fn lower_openai(layout: &L2Layout) -> Result<L3WireArtifact, L3Error> {
    let mut b = WireJsonBuilder::new(ProviderTarget::OpenAI, layout.target_model.model_id.clone());
    b.push_literal("{\"max_completion_tokens\":");
    b.push_literal(&layout.target_model.output_headroom.to_string());
    b.push_literal(",\"messages\":[");

    let mut msg_emitted = false;
    let system_blocks = collect_ordered_system_blocks(layout);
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

    for turn in &layout.zone5_history_and_deltas.turns {
        let mut idx = 0;
        while idx < turn.parts.len() {
            let part = &turn.parts[idx];
            if msg_emitted {
                b.push_literal(",");
            }
            msg_emitted = true;

            match &part.role {
                TurnPartRole::UserText => {
                    b.push_literal("{\"content\":");
                    b.push_json_string_slot(
                        &part.rendered_content,
                        SlotMeta {
                            origin: part.label.provenance,
                            producer_ref: part.part_id.clone(),
                            security_label: part.label.clone(),
                        },
                    )?;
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
                    b.push_literal(",\"role\":\"assistant\"}");
                    idx += 1;
                }
                TurnPartRole::AssistantToolUse { .. } => {
                    b.push_literal("{\"role\":\"assistant\",\"tool_calls\":[");
                    let mut first_tc = true;
                    while idx < turn.parts.len() {
                        if let TurnPartRole::AssistantToolUse {
                            call_id,
                            tool_name,
                            arguments,
                        } = &turn.parts[idx].role
                        {
                            if !first_tc {
                                b.push_literal(",");
                            }
                            first_tc = false;
                            let args_json = canonicalize_json_value(arguments)
                                .map_err(|e| L3Error::SerializationError(e.to_string()))?;
                            b.push_literal("{\"function\":{\"arguments\":");
                            b.push_json_string_slot(
                                &args_json,
                                SlotMeta {
                                    origin: turn.parts[idx].label.provenance,
                                    producer_ref: turn.parts[idx].part_id.clone(),
                                    security_label: turn.parts[idx].label.clone(),
                                },
                            )?;
                            b.push_literal(",\"name\":");
                            b.push_json_string_literal(tool_name)?;
                            b.push_literal("},\"id\":");
                            b.push_json_string_literal(call_id)?;
                            b.push_literal(",\"type\":\"function\"}");
                            idx += 1;
                        } else {
                            break;
                        }
                    }
                    b.push_literal("]}");
                }
                TurnPartRole::ToolResult { call_id, .. } => {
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
                    b.push_json_string_literal(call_id)?;
                    b.push_literal("}");
                    idx += 1;
                }
            }
        }
    }

    for delta in &layout.zone5_history_and_deltas.deltas {
        if msg_emitted {
            b.push_literal(",");
        }
        msg_emitted = true;
        b.push_literal("{\"content\":");
        b.push_json_string_slot(
            &delta.rendered_content,
            SlotMeta {
                origin: delta.label.provenance,
                producer_ref: delta.delta_id.clone(),
                security_label: delta.label.clone(),
            },
        )?;
        b.push_literal(",\"role\":\"developer\"}");
    }

    b.push_literal("],\"model\":");
    b.push_json_string_literal(&layout.target_model.model_id)?;

    let short_digest = &layout.frozen_prefix_digest[..16.min(layout.frozen_prefix_digest.len())];
    let cache_key = format!(
        "tenant:{}:model:{}:prefix:{}",
        layout.zone1_tenant_header.tenant_id, layout.target_model.model_id, short_digest
    );
    b.push_literal(",\"prompt_cache_key\":");
    b.push_json_string_literal(&cache_key)?;

    if !layout.zone0_tool_catalog.is_empty() {
        b.push_literal(",\"tools\":[");
        for (idx, t) in layout.zone0_tool_catalog.iter().enumerate() {
            if idx > 0 {
                b.push_literal(",");
            }
            b.push_literal("{\"function\":{\"description\":");
            b.push_json_string_slot(
                &t.tool.description,
                SlotMeta {
                    origin: t.label.provenance,
                    producer_ref: format!("{}:description", t.unit_id),
                    security_label: t.label.clone(),
                },
            )?;
            b.push_literal(",\"name\":");
            b.push_json_string_literal(&t.tool.name)?;
            b.push_literal(",\"parameters\":");
            b.push_raw_json_slot(
                &t.tool.input_schema,
                SlotMeta {
                    origin: t.label.provenance,
                    producer_ref: format!("{}:schema", t.unit_id),
                    security_label: t.label.clone(),
                },
            )?;
            b.push_literal(",\"strict\":");
            b.push_literal(if t.tool.strict { "true" } else { "false" });
            b.push_literal("},\"type\":\"function\"}");
        }
        b.push_literal("]");
    }

    b.push_literal("}");
    Ok(b.finish(layout.attempt_taint.clone(), 1))
}

fn lower_gemini(layout: &L2Layout) -> Result<L3WireArtifact, L3Error> {
    let mut b = WireJsonBuilder::new(ProviderTarget::Gemini, layout.target_model.model_id.clone());

    // Group turn parts into Gemini `contents` (`user` vs `model`)
    let mut grouped_contents: Vec<(&'static str, Vec<&LoweredTurnPart>)> = Vec::new();
    for turn in &layout.zone5_history_and_deltas.turns {
        for part in &turn.parts {
            let role = match &part.role {
                TurnPartRole::UserText | TurnPartRole::ToolResult { .. } => "user",
                TurnPartRole::AssistantText | TurnPartRole::AssistantToolUse { .. } => "model",
            };
            if let Some((last_role, parts)) = grouped_contents.last_mut() {
                if *last_role == role {
                    parts.push(part);
                    continue;
                }
            }
            grouped_contents.push((role, vec![part]));
        }
    }

    b.push_literal("{\"contents\":[");
    let mut emitted_content = false;
    for (role, parts) in &grouped_contents {
        if emitted_content {
            b.push_literal(",");
        }
        emitted_content = true;
        b.push_literal("{\"parts\":[");
        for (p_idx, part) in parts.iter().enumerate() {
            if p_idx > 0 {
                b.push_literal(",");
            }
            match &part.role {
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
                    b.push_literal("}");
                }
                TurnPartRole::AssistantToolUse {
                    tool_name,
                    arguments,
                    ..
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
                    b.push_literal(",\"name\":");
                    b.push_json_string_literal(tool_name)?;
                    b.push_literal("}}");
                }
                TurnPartRole::ToolResult {
                    tool_name, is_error, ..
                } => {
                    b.push_literal("{\"functionResponse\":{\"name\":");
                    b.push_json_string_literal(tool_name)?;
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
        }
        b.push_literal("],\"role\":");
        b.push_json_string_literal(role)?;
        b.push_literal("}");
    }

    if !layout.zone5_history_and_deltas.deltas.is_empty() {
        if emitted_content {
            b.push_literal(",");
        }
        b.push_literal("{\"parts\":[");
        for (d_idx, delta) in layout.zone5_history_and_deltas.deltas.iter().enumerate() {
            if d_idx > 0 {
                b.push_literal(",");
            }
            b.push_literal("{\"text\":");
            b.push_json_string_slot(
                &delta.rendered_content,
                SlotMeta {
                    origin: delta.label.provenance,
                    producer_ref: delta.delta_id.clone(),
                    security_label: delta.label.clone(),
                },
            )?;
            b.push_literal("}");
        }
        b.push_literal("],\"role\":\"user\"}");
    }
    b.push_literal("]");

    b.push_literal(",\"generationConfig\":{\"maxOutputTokens\":");
    b.push_literal(&layout.target_model.output_headroom.to_string());
    if layout.target_model.thinking_budget > 0 {
        b.push_literal(",\"thinkingConfig\":{\"thinkingBudget\":");
        b.push_literal(&layout.target_model.thinking_budget.to_string());
        b.push_literal("}");
    }
    b.push_literal("}");

    let system_blocks = collect_ordered_system_blocks(layout);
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
            b.push_json_string_literal(&t.tool.name)?;
            b.push_literal(",\"parameters\":");
            b.push_raw_json_slot(
                &t.tool.input_schema,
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

    b.push_literal("}");
    Ok(b.finish(layout.attempt_taint.clone(), 0))
}

/// Pure invertible wire materializer shared between Compiler, Model Gateway, and Verifier.
/// Rebuilds exact provider wire bytes from an `EnvelopeTemplate` and decoded segment payloads.
pub fn materialize(
    envelope: &EnvelopeTemplate,
    decoded_segments: &[&[u8]],
) -> Result<Vec<u8>, L3Error> {
    if envelope.chunks.len() != envelope.slots.len() + 1 {
        return Err(L3Error::TemplateShapeMismatch {
            chunks: envelope.chunks.len(),
            slots: envelope.slots.len(),
        });
    }
    if decoded_segments.len() != envelope.slots.len() {
        return Err(L3Error::SegmentCountMismatch {
            expected: envelope.slots.len(),
            actual: decoded_segments.len(),
        });
    }

    let mut out = Vec::new();
    out.extend_from_slice(&envelope.chunks[0]);

    for (idx, slot) in envelope.slots.iter().enumerate() {
        let raw = decoded_segments[idx];
        match slot.encoding {
            SlotEncoding::JsonString => {
                let s = std::str::from_utf8(raw)
                    .map_err(|_| L3Error::InvalidUtf8Segment { slot_index: idx })?;
                let encoded = serde_json::to_vec(s)
                    .map_err(|e| L3Error::SerializationError(e.to_string()))?;
                out.extend_from_slice(&encoded);
            }
            SlotEncoding::RawJson => {
                let _: serde_json::Value = serde_json::from_slice(raw).map_err(|e| {
                    L3Error::InvalidJsonSegment {
                        slot_index: idx,
                        detail: e.to_string(),
                    }
                })?;
                out.extend_from_slice(raw);
            }
        }
        out.extend_from_slice(&envelope.chunks[idx + 1]);
    }

    Ok(out)
}

/// Scans one RFC 8259 JSON string token at the beginning of `slice` and returns its byte length.
fn scan_json_string_token_len(slice: &[u8]) -> Result<usize, L3Error> {
    if slice.first() != Some(&b'"') {
        return Err(L3Error::EnvelopeMismatch {
            detail: "expected JSON string opening quote".into(),
        });
    }
    let mut i = 1usize;
    let mut escaped = false;
    while i < slice.len() {
        let byte = slice[i];
        if escaped {
            escaped = false;
            i += 1;
            continue;
        }
        match byte {
            b'\\' => {
                escaped = true;
                i += 1;
            }
            b'"' => {
                return Ok(i + 1);
            }
            _ => {
                i += 1;
            }
        }
    }
    Err(L3Error::EnvelopeMismatch {
        detail: "unterminated JSON string token".into(),
    })
}

/// Structurally lifts `wire_body` back into decoded segments and byte-range `SegmentSpan`s
/// using `envelope`, verifying 100% of static chunks and leaving zero unaccounted bytes.
pub fn lift_envelope(
    envelope: &EnvelopeTemplate,
    wire_body: &[u8],
) -> Result<LiftedEnvelope, L3Error> {
    if envelope.chunks.len() != envelope.slots.len() + 1 {
        return Err(L3Error::TemplateShapeMismatch {
            chunks: envelope.chunks.len(),
            slots: envelope.slots.len(),
        });
    }

    let first_chunk = &envelope.chunks[0];
    if !wire_body.starts_with(first_chunk) {
        return Err(L3Error::EnvelopeMismatch {
            detail: "wire_body does not match leading envelope chunk".into(),
        });
    }

    let mut cursor = first_chunk.len();
    let mut decoded_segments = Vec::with_capacity(envelope.slots.len());
    let mut spans = Vec::with_capacity(envelope.slots.len());

    for (idx, slot) in envelope.slots.iter().enumerate() {
        let wire_start = cursor;
        let (wire_end, decoded) = match slot.encoding {
            SlotEncoding::JsonString => {
                let token_len = scan_json_string_token_len(&wire_body[cursor..])?;
                let token_slice = &wire_body[cursor..cursor + token_len];
                let decoded_str: String =
                    serde_json::from_slice(token_slice).map_err(|e| L3Error::InvalidJsonSegment {
                        slot_index: idx,
                        detail: e.to_string(),
                    })?;
                (cursor + token_len, decoded_str.into_bytes())
            }
            SlotEncoding::RawJson => {
                let mut stream =
                    serde_json::Deserializer::from_slice(&wire_body[cursor..]).into_iter::<serde_json::Value>();
                match stream.next() {
                    Some(Ok(_)) => {
                        let consumed = stream.byte_offset();
                        let end = cursor + consumed;
                        (end, wire_body[cursor..end].to_vec())
                    }
                    Some(Err(e)) => {
                        return Err(L3Error::InvalidJsonSegment {
                            slot_index: idx,
                            detail: e.to_string(),
                        });
                    }
                    None => {
                        return Err(L3Error::EnvelopeMismatch {
                            detail: format!("missing JSON value for slot {idx}"),
                        });
                    }
                }
            }
        };

        cursor = wire_end;
        let next_chunk = &envelope.chunks[idx + 1];
        if !wire_body[cursor..].starts_with(next_chunk) {
            return Err(L3Error::EnvelopeMismatch {
                detail: format!("static chunk {} mismatch after slot {idx}", idx + 1),
            });
        }
        cursor += next_chunk.len();

        let decoded_digest = sha256_hex(&decoded);
        spans.push(SegmentSpan {
            slot_index: idx,
            encoding: slot.encoding,
            origin: slot.origin,
            producer_ref: slot.producer_ref.clone(),
            content_key_ids: slot.content_key_ids.clone(),
            security_label: slot.security_label.clone(),
            decoded_digest,
            wire_start,
            wire_end,
        });
        decoded_segments.push(decoded);
    }

    if cursor != wire_body.len() {
        return Err(L3Error::EnvelopeMismatch {
            detail: format!(
                "trailing unaccounted bytes: cursor={cursor}, total={}",
                wire_body.len()
            ),
        });
    }

    Ok(LiftedEnvelope {
        decoded_segments,
        spans,
    })
}

/// Verifies Translation Validation Laws 1-3 and provider-specific wire invariants.
pub fn validate_wire_artifact(artifact: &L3WireArtifact) -> Result<ValidationReport, L3Error> {
    let actual_digest = sha256_hex(&artifact.wire_body);
    if actual_digest != artifact.whole_request_digest {
        return Err(L3Error::ValidationFailed(format!(
            "whole_request_digest mismatch: expected {}, got {actual_digest}",
            artifact.whole_request_digest
        )));
    }

    // Law 1: Byte-exact materialize round-trip
    let seg_refs: Vec<&[u8]> = artifact.decoded_segments.iter().map(Vec::as_slice).collect();
    let rebuilt = materialize(&artifact.envelope, &seg_refs)?;
    if rebuilt != artifact.wire_body {
        return Err(L3Error::ValidationFailed(
            "materialize() output differs from wire_body".into(),
        ));
    }

    // Law 2: Structural lift covers 100% of bytes and matches segment_map
    let lifted = lift_envelope(&artifact.envelope, &artifact.wire_body)?;
    if lifted.decoded_segments != artifact.decoded_segments {
        return Err(L3Error::ValidationFailed(
            "lifted decoded_segments do not match artifact.decoded_segments".into(),
        ));
    }
    if lifted.spans != artifact.segment_map {
        return Err(L3Error::ValidationFailed(
            "lifted SegmentSpans do not match artifact.segment_map".into(),
        ));
    }

    let mut accounted_segment_bytes = 0usize;
    for span in &lifted.spans {
        if span.wire_end < span.wire_start || span.wire_end > artifact.wire_body.len() {
            return Err(L3Error::ValidationFailed(format!(
                "invalid span bounds on slot {}",
                span.slot_index
            )));
        }
        accounted_segment_bytes += span.wire_end - span.wire_start;
    }
    let chunk_bytes: usize = artifact.envelope.chunks.iter().map(Vec::len).sum();
    let unaccounted_bytes = artifact
        .wire_body
        .len()
        .saturating_sub(accounted_segment_bytes + chunk_bytes);
    if unaccounted_bytes != 0 {
        return Err(L3Error::ValidationFailed(format!(
            "unaccounted bytes on wire: {unaccounted_bytes}"
        )));
    }

    // Provider-level parsed JSON checks
    let parsed: serde_json::Value = serde_json::from_slice(&artifact.wire_body)
        .map_err(|e| L3Error::ValidationFailed(format!("wire_body invalid JSON: {e}")))?;
    validate_provider_json(artifact.provider, &parsed)?;

    Ok(ValidationReport {
        provider: artifact.provider,
        byte_exact_rebuild: true,
        total_wire_bytes: artifact.wire_body.len(),
        accounted_segment_bytes,
        unaccounted_bytes,
        slot_count: artifact.envelope.slots.len(),
        cache_breakpoints_used: artifact.cache_breakpoints_used,
    })
}

fn count_anthropic_cache_controls(val: &serde_json::Value) -> usize {
    match val {
        serde_json::Value::Object(map) => {
            let mut count = usize::from(map.contains_key("cache_control"));
            for v in map.values() {
                count += count_anthropic_cache_controls(v);
            }
            count
        }
        serde_json::Value::Array(arr) => arr.iter().map(count_anthropic_cache_controls).sum(),
        _ => 0,
    }
}

fn validate_provider_json(
    provider: ProviderTarget,
    parsed: &serde_json::Value,
) -> Result<(), L3Error> {
    let obj = parsed
        .as_object()
        .ok_or_else(|| L3Error::ValidationFailed("top-level JSON must be an object".into()))?;

    match provider {
        ProviderTarget::Anthropic => {
            if !obj.contains_key("model")
                || !obj.contains_key("max_tokens")
                || !obj.contains_key("system")
                || !obj.contains_key("messages")
            {
                return Err(L3Error::ValidationFailed(
                    "Anthropic payload missing required top-level fields".into(),
                ));
            }
            let bp = count_anthropic_cache_controls(parsed);
            if bp > 4 {
                return Err(L3Error::ValidationFailed(format!(
                    "Anthropic cache_control count ({bp}) exceeds limit of 4"
                )));
            }
        }
        ProviderTarget::OpenAI => {
            if !obj.contains_key("model")
                || !obj.contains_key("messages")
                || !obj.contains_key("prompt_cache_key")
            {
                return Err(L3Error::ValidationFailed(
                    "OpenAI payload missing required top-level fields".into(),
                ));
            }
        }
        ProviderTarget::Gemini => {
            if !obj.contains_key("systemInstruction")
                || !obj.contains_key("contents")
                || !obj.contains_key("generationConfig")
            {
                return Err(L3Error::ValidationFailed(
                    "Gemini GenerateContent payload missing required top-level fields".into(),
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l0::{
        AttemptPolicy, AuthorityTier, ConsumerProfile, ContentAtom, DisclosureScope,
        EncryptionScope, FactBlock, FactStatus, L0ContextInput, OptionalZone, PriorityTier,
        RequiredReason, Retention, RiskTier, SourceUnit, TargetModelSpec, ToolDefinition,
        TurnGroup, TurnPartNode,
    };
    use crate::l1::{compile_l0_to_l1, FramingAwareOracle};
    use crate::l2::compile_l1_to_l2;

    fn sample_input(provider: ProviderTarget) -> L0ContextInput {
        L0ContextInput {
            schema_version: 1,
            tenant_id: "org-acme".into(),
            execution_id: "run-42".into(),
            target_model: TargetModelSpec {
                provider,
                model_id: match provider {
                    ProviderTarget::Anthropic => "claude-sonnet-4-5".into(),
                    ProviderTarget::OpenAI => "gpt-4.1".into(),
                    ProviderTarget::Gemini => "gemini-2.5-pro".into(),
                },
                context_window: 128_000,
                requested_budget: 64_000,
                output_headroom: 4_096,
                thinking_budget: 1_024,
                durable_zone_quantum: 4_096,
            },
            consumer: ConsumerProfile::AgentExecution,
            policy: AttemptPolicy {
                irreversible_actions: false,
                risk_level: RiskTier::Medium,
                disclosure_caveats: vec![],
                blind_evaluation: false,
                hired_delegation: false,
            },
            state_revision: 7,
            units: vec![
                SourceUnit {
                    id: "tool-lookup".into(),
                    display_name: "Lookup Tool".into(),
                    authority: AuthorityTier::SystemInstruction,
                    label: SecurityLabel::bottom(),
                    retention: Retention::Required(RequiredReason::ToolCatalog),
                    verifiable_claim: true,
                    atom: ContentAtom::Text("Lookup schema".into()),
                    alternates: vec![],
                    tool_definition: Some(ToolDefinition {
                        name: "lookup_record".into(),
                        description: "Fetches record status \"approved\" or \"pending\".".into(),
                        input_schema: serde_json::json!({
                            "type": "object",
                            "properties": { "id": { "type": "string" } },
                            "required": ["id"],
                            "additionalProperties": false
                        }),
                        strict: true,
                    }),
                },
                SourceUnit {
                    id: "policy-1".into(),
                    display_name: "Org Policy".into(),
                    authority: AuthorityTier::OrgPolicy,
                    label: SecurityLabel::bottom(),
                    retention: Retention::Required(RequiredReason::OrgPolicy),
                    verifiable_claim: true,
                    atom: ContentAtom::Text("Never auto-approve without evidence.".into()),
                    alternates: vec![],
                    tool_definition: None,
                },
                SourceUnit {
                    id: "role-1".into(),
                    display_name: "Reviewer Role".into(),
                    authority: AuthorityTier::RolePlaybook,
                    label: SecurityLabel::bottom(),
                    retention: Retention::Required(RequiredReason::SystemLayer),
                    verifiable_claim: true,
                    atom: ContentAtom::Text("Respond concisely; café naïve UTF-8 é.".into()),
                    alternates: vec![],
                    tool_definition: None,
                },
                SourceUnit {
                    id: "fact-1".into(),
                    display_name: "Ledger Fact".into(),
                    authority: AuthorityTier::AuthoritativeFact,
                    label: SecurityLabel {
                        authority: AuthorityTier::AuthoritativeFact,
                        disclosure: DisclosureScope::Internal,
                        provenance: ProvenanceOrigin::TrustedDeterministic,
                        content_key_ids: vec!["key-fact-1".into()],
                        encryption_scope: EncryptionScope::Tenant,
                    },
                    retention: Retention::Required(RequiredReason::DisputedFact),
                    verifiable_claim: true,
                    atom: ContentAtom::Fact(FactBlock {
                        fact_id: "F-100".into(),
                        statement: "Balance discrepancy flagged.".into(),
                        status: FactStatus::Disputed,
                        standing_score_bp: Some(8500),
                        metadata: serde_json::json!({"amount": 420}),
                    }),
                    alternates: vec![],
                    tool_definition: None,
                },
                SourceUnit {
                    id: "mem-1".into(),
                    display_name: "Sender Note".into(),
                    authority: AuthorityTier::MemoryItem,
                    label: SecurityLabel {
                        authority: AuthorityTier::MemoryItem,
                        disclosure: DisclosureScope::Internal,
                        provenance: ProvenanceOrigin::SenderSupplied,
                        content_key_ids: vec![],
                        encryption_scope: EncryptionScope::Execution,
                    },
                    retention: Retention::Optional {
                        tier: PriorityTier::P1High,
                        score_bp: 900,
                        zone_hint: OptionalZone::MissionMemory,
                    },
                    verifiable_claim: false,
                    atom: ContentAtom::Text("approved".into()),
                    alternates: vec![],
                    tool_definition: None,
                },
            ],
            history: vec![TurnGroup {
                turn_index: 0,
                parts: vec![
                    TurnPartNode {
                        id: "turn0-call".into(),
                        role: TurnPartRole::AssistantToolUse {
                            call_id: "call_1".into(),
                            tool_name: "lookup_record".into(),
                            arguments: serde_json::json!({"id": "rec-9"}),
                        },
                        label: SecurityLabel::bottom(),
                        atom: ContentAtom::Text("calling lookup".into()),
                    },
                    TurnPartNode {
                        id: "turn0-res".into(),
                        role: TurnPartRole::ToolResult {
                            call_id: "call_1".into(),
                            tool_name: "lookup_record".into(),
                            is_error: false,
                        },
                        label: SecurityLabel {
                            authority: AuthorityTier::ToolOutput,
                            disclosure: DisclosureScope::Internal,
                            provenance: ProvenanceOrigin::ToolSupplied,
                            content_key_ids: vec!["key-tool-7".into()],
                            encryption_scope: EncryptionScope::Execution,
                        },
                        // Identical literal substring "approved" inside tool output!
                        atom: ContentAtom::Text("approved".into()),
                    },
                ],
                aggregated_label: SecurityLabel::bottom(),
            }],
        }
    }

    #[test]
    fn byte_exact_materialize_and_lift_for_all_three_providers() {
        let oracle = FramingAwareOracle::default();
        for provider in [
            ProviderTarget::Anthropic,
            ProviderTarget::OpenAI,
            ProviderTarget::Gemini,
        ] {
            let input = sample_input(provider);
            let l1 = compile_l0_to_l1(&input, &oracle).unwrap();
            let l2 = compile_l1_to_l2(&l1).unwrap();
            let l3 = compile_l2_to_l3(&l2).unwrap();

            let report = validate_wire_artifact(&l3).unwrap();
            assert!(report.byte_exact_rebuild);
            assert_eq!(report.unaccounted_bytes, 0);
        }
    }

    #[test]
    fn adversarial_duplicate_text_attribution_keeps_distinct_spans_and_origins() {
        let oracle = FramingAwareOracle::default();
        let input = sample_input(ProviderTarget::Anthropic);
        let l1 = compile_l0_to_l1(&input, &oracle).unwrap();
        let l2 = compile_l1_to_l2(&l1).unwrap();
        let l3 = compile_l2_to_l3(&l2).unwrap();

        let mem_span = l3
            .segment_map
            .iter()
            .find(|s| s.producer_ref == "mem-1")
            .unwrap();
        let tool_span = l3
            .segment_map
            .iter()
            .find(|s| s.producer_ref == "turn0-res")
            .unwrap();

        assert_ne!(mem_span.wire_start, tool_span.wire_start);
        assert_eq!(mem_span.origin, ProvenanceOrigin::SenderSupplied);
        assert_eq!(tool_span.origin, ProvenanceOrigin::ToolSupplied);
        assert!(tool_span.content_key_ids.contains(&"key-tool-7".to_string()));
    }

    #[test]
    fn cross_provider_translation_validation_preserves_producer_set_and_keys() {
        let oracle = FramingAwareOracle::default();
        let mut producer_sets = Vec::new();

        for provider in [
            ProviderTarget::Anthropic,
            ProviderTarget::OpenAI,
            ProviderTarget::Gemini,
        ] {
            let input = sample_input(provider);
            let l1 = compile_l0_to_l1(&input, &oracle).unwrap();
            let l2 = compile_l1_to_l2(&l1).unwrap();
            let l3 = compile_l2_to_l3(&l2).unwrap();
            validate_wire_artifact(&l3).unwrap();

            let mut refs: Vec<(String, ProvenanceOrigin, Vec<String>)> = l3
                .segment_map
                .iter()
                .map(|s| {
                    (
                        s.producer_ref.clone(),
                        s.origin,
                        s.content_key_ids.clone(),
                    )
                })
                .collect();
            refs.sort();
            producer_sets.push((provider, refs));
        }

        assert_eq!(producer_sets[0].1, producer_sets[1].1);
        assert_eq!(producer_sets[1].1, producer_sets[2].1);
    }
}
