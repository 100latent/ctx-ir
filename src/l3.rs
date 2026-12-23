//! L3: Provider wire lowering (Anthropic, OpenAI Chat Completions, OpenAI Responses,
//! Gemini) paired with an invertible `EnvelopeTemplate` lens (`materialize()`,
//! `lift_envelope()`) and translation validation.

use crate::l0::{
    canonicalize_json_value, sha256_hex, ContentAtom, InstructionRole, ProvenanceOrigin,
    ProviderTarget, RequestParams, SecurityLabel, TurnPartRole,
};
use crate::l1::MeasureOracle;
use crate::l2::{L2Layout, LoweredTurnPart, TailEntry};
use crate::media::MediaSource;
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

/// A slot that carries image pixels (base64 data, a data URL or an image URL) rather than
/// text. The provider bills an image per image, not per byte, so [`measure_artifact`]
/// measures the request with these slots emptied and adds `billed_tokens` for each.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaSlot {
    pub slot_index: usize,
    /// [`crate::media::billed_media_tokens`] of the image.
    pub billed_tokens: u32,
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
    /// Slots that carry image pixels, in slot order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media_slots: Vec<MediaSlot>,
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
    EmptyConversation,
    InvalidGenerationBudget(String),
    TemplateShapeMismatch {
        chunks: usize,
        slots: usize,
    },
    SegmentCountMismatch {
        expected: usize,
        actual: usize,
    },
    SlotIndexMismatch {
        expected: usize,
        actual: usize,
    },
    SlotDigestMismatch {
        slot_index: usize,
        expected: String,
        actual: String,
    },
    InvalidUtf8Segment {
        slot_index: usize,
    },
    InvalidJsonSegment {
        slot_index: usize,
        detail: String,
    },
    EnvelopeMismatch {
        detail: String,
    },
    ValidationFailed(String),
    /// The lowered request, as measured by the oracle, exceeds the usable input budget.
    FinalBudgetExceeded {
        measured_tokens: u32,
        usable_budget: u32,
    },
}

impl fmt::Display for L3Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SerializationError(msg) => write!(f, "L3 serialization error: {msg}"),
            Self::EmptyConversation => {
                write!(
                    f,
                    "conversation requires at least one Zone 4 or Zone 5 user/turn entry"
                )
            }
            Self::InvalidGenerationBudget(msg) => write!(f, "invalid generation budget: {msg}"),
            Self::TemplateShapeMismatch { chunks, slots } => {
                write!(
                    f,
                    "invalid EnvelopeTemplate: chunks ({chunks}) != slots + 1 ({})",
                    slots + 1
                )
            }
            Self::SegmentCountMismatch { expected, actual } => {
                write!(
                    f,
                    "segment count mismatch: expected {expected}, got {actual}"
                )
            }
            Self::SlotIndexMismatch { expected, actual } => {
                write!(f, "slot index mismatch: expected {expected}, got {actual}")
            }
            Self::SlotDigestMismatch {
                slot_index,
                expected,
                actual,
            } => write!(
                f,
                "slot {slot_index} decoded digest mismatch: expected {expected}, got {actual}"
            ),
            Self::InvalidUtf8Segment { slot_index } => {
                write!(f, "slot {slot_index} decoded bytes are not valid UTF-8")
            }
            Self::InvalidJsonSegment { slot_index, detail } => {
                write!(f, "slot {slot_index} is not valid JSON: {detail}")
            }
            Self::EnvelopeMismatch { detail } => write!(f, "envelope lift mismatch: {detail}"),
            Self::ValidationFailed(msg) => write!(f, "L3 wire validation failed: {msg}"),
            Self::FinalBudgetExceeded {
                measured_tokens,
                usable_budget,
            } => write!(
                f,
                "lowered request measures {measured_tokens} tokens, exceeding usable input budget {usable_budget}"
            ),
        }
    }
}

impl std::error::Error for L3Error {}

#[derive(Clone)]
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
    media_slots: Vec<MediaSlot>,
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
            media_slots: Vec::new(),
        }
    }

    /// A JSON string slot holding image pixels (see [`MediaSlot`]).
    fn push_media_slot(
        &mut self,
        value: &str,
        meta: SlotMeta,
        billed_tokens: u32,
    ) -> Result<(), L3Error> {
        let slot_index = self.slots.len();
        self.push_json_string_slot(value, meta)?;
        self.media_slots.push(MediaSlot {
            slot_index,
            billed_tokens,
        });
        Ok(())
    }

    /// A JSON string literal that is not a slot: only for values ctx-ir fixes itself,
    /// such as an allowlisted MIME type.
    fn push_json_literal(&mut self, value: &str) -> Result<(), L3Error> {
        let encoded =
            serde_json::to_string(value).map_err(|e| L3Error::SerializationError(e.to_string()))?;
        self.push_literal(&encoded);
        Ok(())
    }

    fn push_literal(&mut self, s: &str) {
        self.current_chunk.extend_from_slice(s.as_bytes());
        self.wire_body.extend_from_slice(s.as_bytes());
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

    fn finish(
        mut self,
        attempt_taint: SecurityLabel,
        cache_breakpoints_used: usize,
    ) -> L3WireArtifact {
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
            media_slots: self.media_slots,
        }
    }
}

/// An image that goes on the wire as pixels.
struct WireImage<'a> {
    mime_type: &'a str,
    source: &'a MediaSource,
    billed_tokens: u32,
}

impl WireImage<'_> {
    /// The value OpenAI takes as an image URL: a `data:` URL for base64 data.
    fn openai_url(&self) -> String {
        match self.source {
            MediaSource::Base64 { data } => format!("data:{};base64,{data}", self.mime_type),
            MediaSource::Url { url } => url.clone(),
        }
    }
}

/// The image `atom` carries to the wire, if any. Re-runs
/// [`crate::media::validate_media_atom`], so bytes that do not match their descriptor
/// never reach a request, even from a layout loaded from storage.
fn wire_image<'a>(atom: &'a ContentAtom, id: &str) -> Result<Option<WireImage<'a>>, L3Error> {
    match atom {
        ContentAtom::MediaRef {
            mime_type,
            source: Some(source),
            ..
        } => {
            crate::media::validate_media_atom(atom)
                .map_err(|e| L3Error::ValidationFailed(format!("image in '{id}': {e}")))?;
            Ok(Some(WireImage {
                mime_type,
                source,
                billed_tokens: crate::media::billed_media_tokens(atom),
            }))
        }
        _ => Ok(None),
    }
}

/// Whether a lowered turn part is wrapped in `<retrieved-data>` (see
/// `l2::lower_turn_group`). An image in a wrapped part keeps the wrapper as a text block
/// in front of the pixels, so the model sees where the image came from.
fn part_is_wrapped(part: &LoweredTurnPart) -> bool {
    matches!(part.role, TurnPartRole::ToolResult { .. })
        || (!matches!(part.role, TurnPartRole::AssistantReasoning { .. })
            && part.label.provenance.is_wrapped_data())
}

/// The image a user-side item (Zone 4 data, a delta, or a user part) sends, with the text
/// to put in front of it (`None` for a user's own image, which goes alone). Tool results
/// and assistant parts are handled by each lowering.
fn user_item_image<'a>(
    item: &UserOrTurnPart<'a>,
) -> Result<Option<(WireImage<'a>, Option<&'a str>)>, L3Error> {
    match item {
        UserOrTurnPart::Zone4Data {
            unit_id,
            text,
            atom,
            ..
        } => Ok(wire_image(atom, unit_id)?.map(|img| (img, Some(*text)))),
        UserOrTurnPart::Delta {
            delta_id,
            text,
            atom,
            ..
        } => Ok(wire_image(atom, delta_id)?.map(|img| (img, Some(*text)))),
        UserOrTurnPart::TurnPart(part) if part.role == TurnPartRole::UserText => {
            let caption = part_is_wrapped(part).then_some(part.rendered_content.as_str());
            Ok(wire_image(&part.atom, &part.part_id)?.map(|img| (img, caption)))
        }
        UserOrTurnPart::TurnPart(_) => Ok(None),
    }
}

fn item_meta(item: &UserOrTurnPart<'_>) -> SlotMeta {
    match item {
        UserOrTurnPart::Zone4Data { unit_id, label, .. } => SlotMeta {
            origin: label.provenance,
            producer_ref: (*unit_id).to_string(),
            security_label: (*label).clone(),
        },
        UserOrTurnPart::Delta {
            delta_id, label, ..
        } => SlotMeta {
            origin: label.provenance,
            producer_ref: (*delta_id).to_string(),
            security_label: (*label).clone(),
        },
        UserOrTurnPart::TurnPart(part) => SlotMeta {
            origin: part.label.provenance,
            producer_ref: part.part_id.clone(),
            security_label: part.label.clone(),
        },
    }
}

fn image_meta(meta: &SlotMeta) -> SlotMeta {
    SlotMeta {
        origin: meta.origin,
        producer_ref: format!("{}:image", meta.producer_ref),
        security_label: meta.security_label.clone(),
    }
}

/// Anthropic `image` block body, after `{` (and any `cache_control`), through `}`.
fn emit_anthropic_image(
    b: &mut WireJsonBuilder,
    img: &WireImage<'_>,
    meta: SlotMeta,
) -> Result<(), L3Error> {
    match img.source {
        MediaSource::Base64 { data } => {
            b.push_literal("\"source\":{\"data\":");
            b.push_media_slot(data, meta, img.billed_tokens)?;
            b.push_literal(",\"media_type\":");
            b.push_json_literal(img.mime_type)?;
            b.push_literal(",\"type\":\"base64\"}");
        }
        MediaSource::Url { url } => {
            b.push_literal("\"source\":{\"type\":\"url\",\"url\":");
            b.push_media_slot(url, meta, img.billed_tokens)?;
            b.push_literal("}");
        }
    }
    b.push_literal(",\"type\":\"image\"}");
    Ok(())
}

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

/// OpenAI user `content` array for an image with optional leading text:
/// Chat Completions `text` / `image_url` parts, Responses `input_text` / `input_image`.
/// `detail` is always `"high"`, which bounds the cost (see
/// [`crate::media::image_token_floor`]); `auto` lets some models bill the original size.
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
    let url = img.openai_url();
    match mode {
        OpenAiWireMode::ChatCompletions => {
            b.push_literal("{\"image_url\":{\"detail\":\"high\",\"url\":");
            b.push_media_slot(&url, image_meta(&meta), img.billed_tokens)?;
            b.push_literal("},\"type\":\"image_url\"}");
        }
        OpenAiWireMode::Responses => {
            b.push_literal("{\"detail\":\"high\",\"image_url\":");
            b.push_media_slot(&url, image_meta(&meta), img.billed_tokens)?;
            b.push_literal(",\"type\":\"input_image\"}");
        }
    }
    b.push_literal("]");
    Ok(())
}

/// Trusted system/instruction/fact blocks (Zones 1-3 strictly `TrustedDeterministic`).
struct TrustedSystemBlock {
    zone: u8,
    producer_ref: String,
    origin: ProvenanceOrigin,
    label: SecurityLabel,
    text: String,
}

fn collect_trusted_system_blocks(layout: &L2Layout) -> Result<Vec<TrustedSystemBlock>, L3Error> {
    let mut blocks = Vec::new();
    let hdr = &layout.zone1_tenant_header;
    blocks.push(TrustedSystemBlock {
        zone: 1,
        producer_ref: format!("tenant_header:{}", hdr.tenant_hash),
        origin: ProvenanceOrigin::TrustedDeterministic,
        label: SecurityLabel::bottom(),
        text: format!(
            "[TENANT_SCOPE tenant_hash={} digest={}]",
            hdr.tenant_hash, hdr.scope_digest
        ),
    });

    for p in &layout.zone1_tenant_policy {
        if p.label.provenance != ProvenanceOrigin::TrustedDeterministic {
            return Err(L3Error::ValidationFailed(format!(
                "Zone 1 policy '{}' violates TrustedDeterministic invariant",
                p.unit_id
            )));
        }
        blocks.push(TrustedSystemBlock {
            zone: 1,
            producer_ref: p.unit_id.clone(),
            origin: p.label.provenance,
            label: p.label.clone(),
            text: p.content.clone(),
        });
    }

    for r in &layout.zone2_role_playbook {
        if r.label.provenance != ProvenanceOrigin::TrustedDeterministic {
            return Err(L3Error::ValidationFailed(format!(
                "Zone 2 instruction '{}' violates TrustedDeterministic invariant",
                r.unit_id
            )));
        }
        blocks.push(TrustedSystemBlock {
            zone: 2,
            producer_ref: r.unit_id.clone(),
            origin: r.label.provenance,
            label: r.label.clone(),
            text: r.content.clone(),
        });
    }

    for f in &layout.zone3_frozen_facts {
        if f.label.provenance != ProvenanceOrigin::TrustedDeterministic {
            return Err(L3Error::ValidationFailed(format!(
                "Zone 3 fact '{}' violates TrustedDeterministic invariant",
                f.unit_id
            )));
        }
        blocks.push(TrustedSystemBlock {
            zone: 3,
            producer_ref: f.unit_id.clone(),
            origin: f.label.provenance,
            label: f.label.clone(),
            text: f.rendered_text.clone(),
        });
    }

    Ok(blocks)
}

/// Producer reference of the opening-turn slot.
const OPENING_TURN_REF: &str = "opening_turn";

/// True when the layout holds no Zone 4 data and no Zone 5 entries besides a
/// notice about stale items: only tools, instructions and facts.
fn conversation_is_empty(layout: &L2Layout) -> bool {
    // A notice about stale items is not something to answer.
    layout.zone4_mission_memory.is_empty()
        && layout
            .zone5_history_and_deltas
            .entries
            .iter()
            .all(crate::lineage::is_notice)
}

/// The opening turn to send, when the conversation is empty and the caller set one.
fn opening_turn_to_send(layout: &L2Layout) -> Option<&str> {
    if conversation_is_empty(layout) {
        layout.opening_turn.as_deref()
    } else {
        None
    }
}

/// Lowers `L2Layout` into a provider-specific `L3WireArtifact` with invertible `EnvelopeTemplate`.
pub fn compile_l2_to_l3(layout: &L2Layout) -> Result<L3WireArtifact, L3Error> {
    layout
        .verify()
        .map_err(|e| L3Error::ValidationFailed(e.to_string()))?;
    if conversation_is_empty(layout) && layout.opening_turn.is_none() {
        return Err(L3Error::EmptyConversation);
    }

    if let Some(caps) = &layout.target_model.capabilities {
        if caps.provider != layout.target_model.provider {
            return Err(L3Error::ValidationFailed(format!(
                "target capabilities are for {:?}, but the target is {:?}",
                caps.provider, layout.target_model.provider
            )));
        }
    }

    match layout.target_model.provider {
        ProviderTarget::Anthropic => lower_anthropic(layout),
        ProviderTarget::OpenAI => lower_openai_family(layout, OpenAiWireMode::ChatCompletions),
        ProviderTarget::OpenAiResponses => lower_openai_family(layout, OpenAiWireMode::Responses),
        ProviderTarget::Gemini => lower_gemini(layout),
    }
}

/// Lowers `L2Layout` like [`compile_l2_to_l3`], then runs [`validate_wire_artifact`],
/// measures the final request body with `oracle.measure_wire`, and fails closed if it
/// exceeds `layout.usable_input_budget`.
/// Earlier stages budget with per-unit estimates; this checks the bytes actually sent.
pub fn compile_l2_to_l3_checked(
    layout: &L2Layout,
    oracle: &dyn MeasureOracle,
) -> Result<L3WireArtifact, L3Error> {
    let artifact = compile_l2_to_l3(layout)?;
    validate_wire_artifact(&artifact)?;
    let measured_tokens = measure_artifact(&artifact, oracle);
    if measured_tokens > layout.usable_input_budget {
        return Err(L3Error::FinalBudgetExceeded {
            measured_tokens,
            usable_budget: layout.usable_input_budget,
        });
    }
    Ok(artifact)
}

/// Measures a lowered request: `oracle.measure_wire` on the body with every
/// [`MediaSlot`] emptied, plus each image's `billed_tokens`. Providers bill an image by
/// its size in pixels, not by the length of its base64 text, so counting that text would
/// put any real image over budget.
pub fn measure_artifact(artifact: &L3WireArtifact, oracle: &dyn MeasureOracle) -> u32 {
    if artifact.media_slots.is_empty() {
        return oracle.measure_wire(&artifact.wire_body);
    }
    let mut body = Vec::with_capacity(artifact.wire_body.len());
    let mut pos = 0usize;
    let mut images = 0u64;
    for m in &artifact.media_slots {
        let Some(span) = artifact.segment_map.get(m.slot_index) else {
            return u32::MAX;
        };
        if span.wire_start < pos || span.wire_end > artifact.wire_body.len() {
            return u32::MAX;
        }
        body.extend_from_slice(&artifact.wire_body[pos..span.wire_start]);
        body.extend_from_slice(b"\"\"");
        pos = span.wire_end;
        images = images.saturating_add(u64::from(m.billed_tokens));
    }
    body.extend_from_slice(&artifact.wire_body[pos..]);
    let total = u64::from(oracle.measure_wire(&body)).saturating_add(images);
    u32::try_from(total).unwrap_or(u32::MAX)
}

enum UserOrTurnPart<'a> {
    Zone4Data {
        unit_id: &'a str,
        text: &'a str,
        label: &'a SecurityLabel,
        atom: &'a ContentAtom,
    },
    TurnPart(&'a LoweredTurnPart),
    Delta {
        delta_id: &'a str,
        text: &'a str,
        label: &'a SecurityLabel,
        atom: &'a ContentAtom,
    },
}

fn push_grouped_part<'a>(
    grouped: &mut Vec<(&'static str, Vec<UserOrTurnPart<'a>>)>,
    role: &'static str,
    item: UserOrTurnPart<'a>,
) {
    if let Some((last_role, vec)) = grouped.last_mut() {
        if *last_role == role {
            vec.push(item);
            return;
        }
    }
    grouped.push((role, vec![item]));
}

/// The request's output limit: the answer's tokens plus the thinking budget. Every
/// provider counts reasoning against this limit, so without the thinking budget a long
/// chain of thought would leave no room for the answer.
fn max_generated_tokens(layout: &L2Layout) -> Result<u32, L3Error> {
    layout
        .target_model
        .output_headroom
        .checked_add(layout.target_model.thinking_budget)
        .ok_or_else(|| {
            L3Error::InvalidGenerationBudget("output_headroom + thinking_budget overflow".into())
        })
}

fn lower_anthropic(layout: &L2Layout) -> Result<L3WireArtifact, L3Error> {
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
    for entry in &layout.zone5_history_and_deltas.entries {
        match entry {
            TailEntry::Turn(turn) => {
                for part in &turn.parts {
                    if !caps.replays_reasoning
                        && matches!(part.role, TurnPartRole::AssistantReasoning { .. })
                    {
                        continue;
                    }
                    let role = if part.role.is_assistant() {
                        "assistant"
                    } else {
                        "user"
                    };
                    push_grouped_part(&mut grouped_messages, role, UserOrTurnPart::TurnPart(part));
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
            }
        }
        // Content blocks this entry adds: one per part, plus the wrapper text in front of
        // a wrapped user image or a delta image.
        let has_pixels = |atom: &ContentAtom| {
            matches!(
                atom,
                ContentAtom::MediaRef {
                    source: Some(_),
                    ..
                }
            )
        };
        let blocks = match entry {
            TailEntry::Turn(turn) => turn
                .parts
                .iter()
                .map(|p| {
                    1 + usize::from(
                        p.role == TurnPartRole::UserText
                            && has_pixels(&p.atom)
                            && part_is_wrapped(p),
                    )
                })
                .sum(),
            TailEntry::Delta(d) => 1 + usize::from(has_pixels(&d.atom)),
        };
        if let Some((_, parts)) = grouped_messages.last() {
            zone5_entry_ends.push((grouped_messages.len() - 1, parts.len() - 1, blocks));
        }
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
    let tail_bp = zone5_entry_ends.last().map(|&(m, p, _)| (m, p));
    let lookback_bp = match zone5_entry_ends.as_slice() {
        [.., (pm, pp, _), (_, _, last_blocks)]
            if *last_blocks > cache_lookback_blocks
                && static_used + 2 <= max_anthropic_breakpoints =>
        {
            Some((*pm, *pp))
        }
        _ => None,
    };

    // Track last Zone4 part index inside grouped_messages[0] if any
    let z4_bp_part_idx = if place_z4_msg_bp {
        Some(layout.zone4_mission_memory.len() - 1)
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
            if let Some((img, caption)) = user_item_image(item)? {
                let meta = item_meta(item);
                if let Some(text) = caption {
                    b.push_literal("{\"text\":");
                    b.push_json_string_slot(text, meta.clone())?;
                    b.push_literal(",\"type\":\"text\"},");
                }
                b.push_literal("{");
                if (emit_z4_bp || emit_tail_bp) && breakpoints_used < max_anthropic_breakpoints {
                    b.push_literal("\"cache_control\":{\"type\":\"ephemeral\"},");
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
                b.push_literal("\"cache_control\":{\"type\":\"ephemeral\"},");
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
                        if let Some(img) = wire_image(&part.atom, &part.part_id)? {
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

    b.push_literal(",\"model\":");
    b.push_json_string_slot(
        &layout.target_model.model_id,
        SlotMeta {
            origin: ProvenanceOrigin::TrustedDeterministic,
            producer_ref: "target_model:model_id".into(),
            security_label: SecurityLabel::bottom(),
        },
    )?;

    b.push_literal(",\"system\":[");
    for (idx, blk) in system_blocks.iter().enumerate() {
        if idx > 0 {
            b.push_literal(",");
        }
        b.push_literal("{");
        if sys_bp_indices.contains(&idx) && breakpoints_used < max_anthropic_breakpoints {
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
        if caps.thinking == crate::profile::ThinkingMode::Budgeted {
            if layout.target_model.thinking_budget < 1_024 {
                return Err(L3Error::InvalidGenerationBudget(format!(
                    "model '{}' needs thinking budget_tokens >= 1024, got {}",
                    layout.target_model.model_id, layout.target_model.thinking_budget
                )));
            }
            b.push_literal(",\"thinking\":{\"budget_tokens\":");
            b.push_literal(&layout.target_model.thinking_budget.to_string());
            b.push_literal(",\"type\":\"enabled\"}");
        } else {
            // Claude 4.6 and later take adaptive thinking; a fixed `budget_tokens` is
            // rejected with a 400 on current models. `thinking_budget` still reserves
            // output room through `max_tokens`.
            b.push_literal(",\"thinking\":{\"type\":\"adaptive\"}");
        }
    }

    if !layout.zone0_tool_catalog.is_empty() {
        b.push_literal(",\"tools\":[");
        let last_idx = layout.zone0_tool_catalog.len() - 1;
        for (idx, t) in layout.zone0_tool_catalog.iter().enumerate() {
            if idx > 0 {
                b.push_literal(",");
            }
            b.push_literal("{");
            if place_tool_bp && idx == last_idx && breakpoints_used < max_anthropic_breakpoints {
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
            b.push_json_string_slot(
                &t.tool.name,
                SlotMeta {
                    origin: t.label.provenance,
                    producer_ref: format!("{}:name", t.unit_id),
                    security_label: t.label.clone(),
                },
            )?;
            b.push_literal("}");
        }
        b.push_literal("]");
    }

    emit_request_params(
        &mut b,
        &layout.request_params,
        ProviderTarget::Anthropic,
        true,
    )?;
    b.push_literal("}");
    Ok(b.finish(layout.attempt_taint.clone(), breakpoints_used))
}

/// Top-level request keys each lowering writes itself; `RequestParams::extra` may not
/// set them.
fn reserved_request_keys(provider: ProviderTarget) -> &'static [&'static str] {
    match provider {
        ProviderTarget::Anthropic => &[
            "max_tokens",
            "messages",
            "model",
            "stop_sequences",
            "system",
            "temperature",
            "thinking",
            "tools",
            "top_p",
        ],
        ProviderTarget::OpenAI => &[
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
        ],
        ProviderTarget::OpenAiResponses => &[
            "input",
            "instructions",
            "max_output_tokens",
            "model",
            "prompt_cache_key",
            "reasoning",
            "temperature",
            "tools",
            "top_p",
        ],
        ProviderTarget::Gemini => &["contents", "generationConfig", "systemInstruction", "tools"],
    }
}

/// Writes `RequestParams`. With `top_level` the sampling settings (except Gemini's) and
/// `extra` are written as top-level keys; Gemini calls it once inside `generationConfig`
/// (`top_level == false`, sampling only) and once at the top level (`extra` only).
fn emit_request_params(
    b: &mut WireJsonBuilder,
    params: &RequestParams,
    provider: ProviderTarget,
    top_level: bool,
) -> Result<(), L3Error> {
    let gemini = provider == ProviderTarget::Gemini;
    let sampling_here = gemini != top_level;
    let json = |v: &serde_json::Value| {
        canonicalize_json_value(v).map_err(|e| L3Error::SerializationError(e.to_string()))
    };
    if sampling_here {
        let (temperature, top_p, stop) = match provider {
            ProviderTarget::Anthropic => ("temperature", "top_p", Some("stop_sequences")),
            ProviderTarget::OpenAI => ("temperature", "top_p", Some("stop")),
            ProviderTarget::OpenAiResponses => ("temperature", "top_p", None),
            ProviderTarget::Gemini => ("temperature", "topP", Some("stopSequences")),
        };
        if let Some(t) = &params.temperature {
            b.push_literal(&format!(",\"{temperature}\":{t}"));
        }
        if let Some(p) = &params.top_p {
            b.push_literal(&format!(",\"{top_p}\":{p}"));
        }
        if !params.stop_sequences.is_empty() {
            let key = stop.ok_or_else(|| {
                L3Error::ValidationFailed("OpenAI Responses does not accept stop sequences".into())
            })?;
            let list = json(&serde_json::json!(params.stop_sequences))?;
            b.push_literal(&format!(",\"{key}\":{list}"));
        }
    }
    if top_level {
        let reserved = reserved_request_keys(provider);
        for (key, value) in &params.extra {
            if reserved.contains(&key.as_str()) {
                return Err(L3Error::ValidationFailed(format!(
                    "request_params.extra may not set `{key}`, which ctx-ir writes for {provider:?}"
                )));
            }
            let key_json = json(&serde_json::Value::String(key.clone()))?;
            b.push_literal(&format!(",{key_json}:{}", json(value)?));
        }
    }
    Ok(())
}

/// Whether an Anthropic model ID predates adaptive thinking (Claude 4.5 and earlier), and
/// so still takes `thinking: {type: "enabled", budget_tokens}`. Accepts first-party IDs
/// (`claude-sonnet-4-5-20250929`, `claude-3-7-sonnet-latest`), Bedrock IDs with or without
/// a regional prefix (`us.anthropic.claude-3-5-sonnet-20240620-v1:0`), Vertex IDs
/// (`claude-opus-4@20250514`) and path-style IDs. Unrecognised IDs are treated as current
/// models (adaptive thinking).
pub(crate) fn anthropic_model_uses_budget_thinking(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    let mut id = lower.as_str();
    if let Some(pos) = id.rfind('/') {
        id = &id[pos + 1..];
    }
    if let Some(pos) = id.rfind("anthropic.") {
        id = &id[pos + "anthropic.".len()..];
    }
    let id = id.split(['@', ':']).next().unwrap_or(id);
    let Some(rest) = id.strip_prefix("claude-") else {
        return false;
    };
    let is_version =
        |t: &str| !t.is_empty() && t.len() <= 2 && t.bytes().all(|b| b.is_ascii_digit());
    let tokens: Vec<&str> = rest.split(['-', '.']).collect();
    let Some(first_num) = tokens.iter().position(|t| is_version(t)) else {
        return false;
    };
    let major: u32 = tokens[first_num].parse().unwrap_or(0);
    let minor: u32 = tokens
        .get(first_num + 1)
        .filter(|t| is_version(t))
        .and_then(|t| t.parse().ok())
        .unwrap_or(0);
    major < 4 || (major == 4 && minor < 6)
}

fn strip_cache_control_from_schema(node: &serde_json::Value) -> serde_json::Value {
    match node {
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(strip_cache_control_from_schema).collect())
        }
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                if k == "cache_control" {
                    continue;
                }
                if (k == "properties" || k == "$defs" || k == "definitions") && v.is_object() {
                    if let Some(child) = v.as_object() {
                        let mut child_out = serde_json::Map::new();
                        for (prop_name, prop_schema) in child {
                            child_out.insert(
                                prop_name.clone(),
                                strip_cache_control_from_schema(prop_schema),
                            );
                        }
                        out.insert(k.clone(), serde_json::Value::Object(child_out));
                        continue;
                    }
                }
                out.insert(k.clone(), strip_cache_control_from_schema(v));
            }
            serde_json::Value::Object(out)
        }
        other => other.clone(),
    }
}

/// Strips Anthropic-only directives from an OpenAI tool schema. A non-object schema is
/// passed through unchanged (not replaced with an empty one) so `validate_wire_artifact`
/// reports the caller's error instead of silently sending a tool with no parameters.
fn normalize_openai_tool_schema(schema: &serde_json::Value) -> serde_json::Value {
    strip_cache_control_from_schema(schema)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpenAiWireMode {
    ChatCompletions,
    Responses,
}

fn openai_reasoning_effort(thinking_budget: u32) -> Option<&'static str> {
    if thinking_budget == 0 {
        None
    } else if thinking_budget <= 2048 {
        Some("low")
    } else if thinking_budget <= 8192 {
        Some("medium")
    } else {
        Some("high")
    }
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

fn lower_openai_family(layout: &L2Layout, mode: OpenAiWireMode) -> Result<L3WireArtifact, L3Error> {
    if layout.target_model.output_headroom == 0 {
        return Err(L3Error::InvalidGenerationBudget(
            "OpenAI output_headroom must be > 0".into(),
        ));
    }

    let (provider, token_field, items_field) = match mode {
        OpenAiWireMode::ChatCompletions => {
            (ProviderTarget::OpenAI, "max_completion_tokens", "messages")
        }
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

    // A trusted opening user message when there is no conversation to send.
    if let Some(text) = opening_turn_to_send(layout) {
        if msg_emitted {
            b.push_literal(",");
        }
        msg_emitted = true;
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
        let meta = SlotMeta {
            origin: d.label.provenance,
            producer_ref: d.unit_id.clone(),
            security_label: d.label.clone(),
        };
        b.push_literal("{\"content\":");
        if let Some(img) = wire_image(&d.atom, &d.unit_id)? {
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
                let mut idx = 0;
                while idx < turn.parts.len() {
                    let part = &turn.parts[idx];
                    // OpenAI reasoning items are not replayed yet.
                    if matches!(part.role, TurnPartRole::AssistantReasoning { .. }) {
                        idx += 1;
                        continue;
                    }
                    if msg_emitted {
                        b.push_literal(",");
                    }
                    msg_emitted = true;

                    match &part.role {
                        TurnPartRole::AssistantReasoning { .. } => {
                            return Err(L3Error::ValidationFailed(
                                "reasoning parts are not replayed to OpenAI".into(),
                            ));
                        }
                        TurnPartRole::UserText => {
                            let meta = SlotMeta {
                                origin: part.label.provenance,
                                producer_ref: part.part_id.clone(),
                                security_label: part.label.clone(),
                            };
                            b.push_literal("{\"content\":");
                            if let Some(img) = wire_image(&part.atom, &part.part_id)? {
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
                                            .map_err(|e| {
                                                L3Error::SerializationError(e.to_string())
                                            })?;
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
                                        b.push_json_string_slot(
                                            tool_name,
                                            SlotMeta {
                                                origin: turn.parts[idx].label.provenance,
                                                producer_ref: format!(
                                                    "{}:tool_name",
                                                    turn.parts[idx].part_id
                                                ),
                                                security_label: turn.parts[idx].label.clone(),
                                            },
                                        )?;
                                        b.push_literal("},\"id\":");
                                        b.push_json_string_slot(
                                            call_id,
                                            SlotMeta {
                                                origin: turn.parts[idx].label.provenance,
                                                producer_ref: format!(
                                                    "{}:call_id",
                                                    turn.parts[idx].part_id
                                                ),
                                                security_label: turn.parts[idx].label.clone(),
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
                                let args_json = canonicalize_json_value(arguments)
                                    .map_err(|e| L3Error::SerializationError(e.to_string()))?;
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
                                    if let Some(img) = wire_image(&part.atom, &part.part_id)? {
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
                let meta = SlotMeta {
                    origin: delta.label.provenance,
                    producer_ref: delta.delta_id.clone(),
                    security_label: delta.label.clone(),
                };
                b.push_literal("{\"content\":");
                if let Some(img) = wire_image(&delta.atom, &delta.delta_id)? {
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
    let caps = layout.target_model.effective_capabilities();
    let plan = crate::cache::plan_cache(layout, &caps)
        .map_err(|e| L3Error::ValidationFailed(format!("cache plan: {e}")))?;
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

    if let Some(effort) = openai_reasoning_effort(layout.target_model.thinking_budget) {
        b.push_literal(&match mode {
            OpenAiWireMode::ChatCompletions => format!(",\"reasoning_effort\":\"{effort}\""),
            OpenAiWireMode::Responses => {
                format!(",\"reasoning\":{{\"effort\":\"{effort}\"}}")
            }
        });
    }

    if !layout.zone0_tool_catalog.is_empty() {
        let (tool_prefix, tool_suffix) = match mode {
            OpenAiWireMode::ChatCompletions => (
                "{\"function\":{\"description\":",
                "},\"type\":\"function\"}",
            ),
            OpenAiWireMode::Responses => ("{\"description\":", ",\"type\":\"function\"}"),
        };
        b.push_literal(",\"tools\":[");
        for (idx, t) in layout.zone0_tool_catalog.iter().enumerate() {
            if idx > 0 {
                b.push_literal(",");
            }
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
            b.push_literal(",\"strict\":");
            b.push_literal(if t.tool.strict { "true" } else { "false" });
            b.push_literal(tool_suffix);
        }
        b.push_literal("]");
    }

    let provider = match mode {
        OpenAiWireMode::ChatCompletions => ProviderTarget::OpenAI,
        OpenAiWireMode::Responses => ProviderTarget::OpenAiResponses,
    };
    emit_request_params(&mut b, &layout.request_params, provider, true)?;
    b.push_literal("}");
    Ok(b.finish(layout.attempt_taint.clone(), 1))
}

fn lower_gemini(layout: &L2Layout) -> Result<L3WireArtifact, L3Error> {
    if layout.target_model.output_headroom == 0 {
        return Err(L3Error::InvalidGenerationBudget(
            "Gemini output_headroom must be > 0".into(),
        ));
    }

    let max_tokens = max_generated_tokens(layout)?;
    let mut b = WireJsonBuilder::new(ProviderTarget::Gemini, layout.target_model.model_id.clone());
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
                for part in &turn.parts {
                    // Gemini thought signatures are not modelled yet; reasoning from any
                    // provider is dropped (L1 already drops reasoning from other providers).
                    if matches!(part.role, TurnPartRole::AssistantReasoning { .. }) {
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
        for (p_idx, item) in parts.iter().enumerate() {
            if p_idx > 0 {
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
                    TurnPartRole::AssistantReasoning { .. } => {
                        return Err(L3Error::ValidationFailed(
                            "reasoning parts are not replayed to Gemini".into(),
                        ));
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
                        b.push_json_string_slot(
                            tool_name,
                            SlotMeta {
                                origin: part.label.provenance,
                                producer_ref: format!("{}:tool_name", part.part_id),
                                security_label: part.label.clone(),
                            },
                        )?;
                        b.push_literal("}}");
                    }
                    TurnPartRole::ToolResult {
                        tool_name,
                        is_error,
                        ..
                    } => {
                        b.push_literal("{\"functionResponse\":{\"name\":");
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
    if layout.target_model.thinking_budget > 0 {
        b.push_literal(",\"thinkingConfig\":{\"thinkingBudget\":");
        b.push_literal(&layout.target_model.thinking_budget.to_string());
        b.push_literal("}");
    }
    // Gemini sampling settings live inside `generationConfig`.
    emit_request_params(
        &mut b,
        &layout.request_params,
        ProviderTarget::Gemini,
        false,
    )?;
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

    emit_request_params(&mut b, &layout.request_params, ProviderTarget::Gemini, true)?;
    b.push_literal("}");
    Ok(b.finish(layout.attempt_taint.clone(), 0))
}

/// Pure invertible wire materializer shared between Compiler, Model Gateway, and Verifier.
/// Rebuilds exact provider wire bytes from an `EnvelopeTemplate` and decoded segment payloads,
/// enforcing `slot_index` and `expected_decoded_digest` on every slot.
///
/// # Examples
///
/// ```rust
/// use ctx_ir::l0::{sha256_hex, ProvenanceOrigin, ProviderTarget, SecurityLabel};
/// use ctx_ir::l3::{lift_envelope, materialize, EnvelopeSlot, EnvelopeTemplate, SlotEncoding};
///
/// let payload = b"hello world";
/// let env = EnvelopeTemplate {
///     provider: ProviderTarget::OpenAI,
///     model_id: "gpt-6.2-sol".into(),
///     chunks: vec![b"{\"text\":".to_vec(), b"}".to_vec()],
///     slots: vec![EnvelopeSlot {
///         slot_index: 0,
///         encoding: SlotEncoding::JsonString,
///         origin: ProvenanceOrigin::SenderSupplied,
///         producer_ref: "msg-1".into(),
///         content_key_ids: vec![],
///         security_label: SecurityLabel::bottom(),
///         expected_decoded_digest: sha256_hex(payload),
///     }],
/// };
///
/// let wire = materialize(&env, &[payload])?;
/// assert_eq!(wire, br#"{"text":"hello world"}"#);
/// let lifted = lift_envelope(&env, &wire)?;
/// assert_eq!(lifted.decoded_segments, vec![payload.to_vec()]);
/// # Ok::<(), ctx_ir::l3::L3Error>(())
/// ```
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
        if slot.slot_index != idx {
            return Err(L3Error::SlotIndexMismatch {
                expected: idx,
                actual: slot.slot_index,
            });
        }
        let raw = decoded_segments[idx];
        let actual_digest = sha256_hex(raw);
        if actual_digest != slot.expected_decoded_digest {
            return Err(L3Error::SlotDigestMismatch {
                slot_index: idx,
                expected: slot.expected_decoded_digest.clone(),
                actual: actual_digest,
            });
        }

        match slot.encoding {
            SlotEncoding::JsonString => {
                let s = std::str::from_utf8(raw)
                    .map_err(|_| L3Error::InvalidUtf8Segment { slot_index: idx })?;
                let encoded = serde_json::to_vec(s)
                    .map_err(|e| L3Error::SerializationError(e.to_string()))?;
                out.extend_from_slice(&encoded);
            }
            SlotEncoding::RawJson => {
                let _: serde_json::Value =
                    serde_json::from_slice(raw).map_err(|e| L3Error::InvalidJsonSegment {
                        slot_index: idx,
                        detail: e.to_string(),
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
/// using `envelope`, asserting `slot_index`, `expected_decoded_digest`, and 100% static chunk coverage.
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
        if slot.slot_index != idx {
            return Err(L3Error::SlotIndexMismatch {
                expected: idx,
                actual: slot.slot_index,
            });
        }
        let wire_start = cursor;
        let (wire_end, decoded) = match slot.encoding {
            SlotEncoding::JsonString => {
                let token_len = scan_json_string_token_len(&wire_body[cursor..])?;
                let token_slice = &wire_body[cursor..cursor + token_len];
                let decoded_str: String = serde_json::from_slice(token_slice).map_err(|e| {
                    L3Error::InvalidJsonSegment {
                        slot_index: idx,
                        detail: e.to_string(),
                    }
                })?;
                (cursor + token_len, decoded_str.into_bytes())
            }
            SlotEncoding::RawJson => {
                let mut stream = serde_json::Deserializer::from_slice(&wire_body[cursor..])
                    .into_iter::<serde_json::Value>();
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

        let decoded_digest = sha256_hex(&decoded);
        if decoded_digest != slot.expected_decoded_digest {
            return Err(L3Error::SlotDigestMismatch {
                slot_index: idx,
                expected: slot.expected_decoded_digest.clone(),
                actual: decoded_digest,
            });
        }

        cursor = wire_end;
        let next_chunk = &envelope.chunks[idx + 1];
        if !wire_body[cursor..].starts_with(next_chunk) {
            return Err(L3Error::EnvelopeMismatch {
                detail: format!("static chunk {} mismatch after slot {idx}", idx + 1),
            });
        }
        cursor += next_chunk.len();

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

    if artifact.envelope.slots.len() != artifact.segment_map.len() {
        return Err(L3Error::ValidationFailed(format!(
            "slot count ({}) != segment_map count ({})",
            artifact.envelope.slots.len(),
            artifact.segment_map.len()
        )));
    }
    if artifact.decoded_segments.len() != artifact.envelope.slots.len() {
        return Err(L3Error::SegmentCountMismatch {
            expected: artifact.envelope.slots.len(),
            actual: artifact.decoded_segments.len(),
        });
    }

    for (idx, slot) in artifact.envelope.slots.iter().enumerate() {
        if slot.slot_index != idx {
            return Err(L3Error::SlotIndexMismatch {
                expected: idx,
                actual: slot.slot_index,
            });
        }
        let seg_digest = sha256_hex(&artifact.decoded_segments[idx]);
        if seg_digest != slot.expected_decoded_digest {
            return Err(L3Error::SlotDigestMismatch {
                slot_index: idx,
                expected: slot.expected_decoded_digest.clone(),
                actual: seg_digest,
            });
        }
    }

    let seg_refs: Vec<&[u8]> = artifact
        .decoded_segments
        .iter()
        .map(Vec::as_slice)
        .collect();
    let rebuilt = materialize(&artifact.envelope, &seg_refs)?;
    if rebuilt != artifact.wire_body {
        return Err(L3Error::ValidationFailed(
            "materialize() output differs from wire_body".into(),
        ));
    }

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

    let mut prev_media: Option<usize> = None;
    for m in &artifact.media_slots {
        let ok = prev_media.map_or(true, |p| m.slot_index > p)
            && artifact
                .envelope
                .slots
                .get(m.slot_index)
                .is_some_and(|s| s.encoding == SlotEncoding::JsonString);
        if !ok {
            return Err(L3Error::ValidationFailed(format!(
                "media slot {} is not an increasing JSON string slot",
                m.slot_index
            )));
        }
        prev_media = Some(m.slot_index);
    }
    // Gemini caps the whole request at 20 MB when images go inline.
    if artifact.provider == ProviderTarget::Gemini
        && !artifact.media_slots.is_empty()
        && artifact.wire_body.len() > GEMINI_MAX_INLINE_REQUEST_BYTES
    {
        return Err(L3Error::ValidationFailed(format!(
            "Gemini request with inline images is {} bytes; the limit is {GEMINI_MAX_INLINE_REQUEST_BYTES}",
            artifact.wire_body.len()
        )));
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
    let total_accounted = accounted_segment_bytes
        .checked_add(chunk_bytes)
        .ok_or_else(|| L3Error::ValidationFailed("byte count overflow".into()))?;
    let unaccounted_bytes = artifact
        .wire_body
        .len()
        .checked_sub(total_accounted)
        .ok_or_else(|| {
            L3Error::ValidationFailed(format!(
                "accounted bytes ({total_accounted}) exceed wire_body length ({})",
                artifact.wire_body.len()
            ))
        })?;
    if unaccounted_bytes != 0 {
        return Err(L3Error::ValidationFailed(format!(
            "unaccounted bytes on wire: {unaccounted_bytes}"
        )));
    }

    let parsed: serde_json::Value = serde_json::from_slice(&artifact.wire_body)
        .map_err(|e| L3Error::ValidationFailed(format!("wire_body invalid JSON: {e}")))?;
    validate_provider_json(artifact.provider, &parsed, artifact.cache_breakpoints_used)?;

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

/// Gemini's limit on a request that carries inline data.
const GEMINI_MAX_INLINE_REQUEST_BYTES: usize = 20_000_000;

/// Most image blocks one Anthropic request may carry (100 on models with a 200k-token
/// window; the API rejects more).
const ANTHROPIC_MAX_IMAGES: usize = 600;

/// Checks an image block against each provider's shape. `allowed_mime` lists the MIME
/// types the provider takes.
fn check_image_mime(mime: Option<&str>, allowed: &[&str], what: &str) -> Result<(), L3Error> {
    match mime {
        Some(m) if allowed.contains(&m) => Ok(()),
        other => Err(L3Error::ValidationFailed(format!(
            "{what} has unsupported media type {other:?}"
        ))),
    }
}

fn check_image_url(url: Option<&str>, data_url_ok: bool, what: &str) -> Result<(), L3Error> {
    let ok = match url {
        Some(u) if u.starts_with("https://") => true,
        Some(u) if data_url_ok => crate::media::parse_data_url(u).is_some_and(|(m, d)| {
            crate::media::WIRE_IMAGE_MIME_TYPES.contains(&m) && !d.is_empty()
        }),
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(L3Error::ValidationFailed(format!(
            "{what} must be an https:// URL{}",
            if data_url_ok {
                " or a base64 image data: URL"
            } else {
                ""
            }
        )))
    }
}

/// Anthropic `image` block: base64 with an allowed `media_type` and data, or an https URL.
fn validate_anthropic_image(block: &serde_json::Value) -> Result<(), L3Error> {
    let src = &block["source"];
    match src["type"].as_str() {
        Some("base64") => {
            check_image_mime(
                src["media_type"].as_str(),
                &crate::media::WIRE_IMAGE_MIME_TYPES,
                "Anthropic image",
            )?;
            if src["data"].as_str().map_or(true, str::is_empty) {
                return Err(L3Error::ValidationFailed(
                    "Anthropic base64 image has no data".into(),
                ));
            }
            Ok(())
        }
        Some("url") => check_image_url(src["url"].as_str(), false, "Anthropic image url"),
        other => Err(L3Error::ValidationFailed(format!(
            "Anthropic image source type {other:?} is not `base64` or `url`"
        ))),
    }
}

/// Counts Anthropic `cache_control` blocks ONLY at valid top-level provider breakpoint sites:
/// `tools[*].cache_control`, `system[*].cache_control`, and `messages[*].content[*].cache_control`.
fn count_anthropic_breakpoint_sites(obj: &serde_json::Map<String, serde_json::Value>) -> usize {
    let mut count = 0usize;
    if let Some(serde_json::Value::Array(tools)) = obj.get("tools") {
        for tool in tools {
            if tool
                .as_object()
                .is_some_and(|m| m.contains_key("cache_control"))
            {
                count += 1;
            }
        }
    }
    if let Some(serde_json::Value::Array(system)) = obj.get("system") {
        for block in system {
            if block
                .as_object()
                .is_some_and(|m| m.contains_key("cache_control"))
            {
                count += 1;
            }
        }
    }
    if let Some(serde_json::Value::Array(messages)) = obj.get("messages") {
        for msg in messages {
            if let Some(serde_json::Value::Array(content)) = msg.get("content") {
                for block in content {
                    if block
                        .as_object()
                        .is_some_and(|m| m.contains_key("cache_control"))
                    {
                        count += 1;
                    }
                }
            }
        }
    }
    count
}

#[derive(Clone, Copy)]
enum ToolNameRule {
    /// Anthropic and OpenAI: `^[a-zA-Z0-9_-]{1,64}$`.
    Standard,
    /// Gemini: starts with a letter or underscore; `[a-zA-Z0-9_.:-]`, at most 128.
    Gemini,
}

fn validate_tool_names(names: &[&str], rule: ToolNameRule, provider: &str) -> Result<(), L3Error> {
    let mut seen = HashSet::new();
    for name in names {
        let valid = match rule {
            ToolNameRule::Standard => {
                (1..=64).contains(&name.len())
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            }
            ToolNameRule::Gemini => {
                (1..=128).contains(&name.len())
                    && name
                        .bytes()
                        .next()
                        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
                    && name.bytes().all(|b| {
                        b.is_ascii_alphanumeric()
                            || b == b'_'
                            || b == b'.'
                            || b == b':'
                            || b == b'-'
                    })
            }
        };
        if !valid {
            return Err(L3Error::ValidationFailed(format!(
                "{provider} tool name {name:?} is not a valid tool name"
            )));
        }
        if !seen.insert(*name) {
            return Err(L3Error::ValidationFailed(format!(
                "{provider} tool name {name:?} is declared more than once"
            )));
        }
    }
    Ok(())
}

/// How strictly the schema's `type` keyword is compared with `"object"`.
#[derive(Clone, Copy)]
enum SchemaTypeCase {
    /// Anthropic and OpenAI (JSON Schema): exactly `"object"`.
    Exact,
    /// Gemini (OpenAPI subset): `"OBJECT"` and `"object"` are both accepted.
    Insensitive,
}

fn validate_object_schema(
    schema: Option<&serde_json::Value>,
    what: &str,
    case: SchemaTypeCase,
) -> Result<(), L3Error> {
    let obj = schema
        .and_then(|v| v.as_object())
        .ok_or_else(|| L3Error::ValidationFailed(format!("{what} must be a JSON object schema")))?;
    let type_ok = match (obj.get("type").and_then(|v| v.as_str()), case) {
        (Some(t), SchemaTypeCase::Exact) => t == "object",
        (Some(t), SchemaTypeCase::Insensitive) => t.eq_ignore_ascii_case("object"),
        (None, _) => false,
    };
    if !type_ok {
        return Err(L3Error::ValidationFailed(format!(
            "{what} must have `type: \"object\"`, got {:?}",
            obj.get("type")
        )));
    }
    if obj.get("properties").is_some_and(|p| !p.is_object()) {
        return Err(L3Error::ValidationFailed(format!(
            "{what} `properties` must be a JSON object"
        )));
    }
    Ok(())
}

/// Checks that a message list starts with `first` and alternates `first`/`second` roles.
fn validate_alternating_roles(
    messages: Option<&serde_json::Value>,
    role_key: &str,
    first: &str,
    second: &str,
    provider: &str,
) -> Result<(), L3Error> {
    let mut expected = first;
    for msg in messages.and_then(|v| v.as_array()).into_iter().flatten() {
        let role = msg.get(role_key).and_then(|v| v.as_str()).unwrap_or("");
        if role != expected {
            return Err(L3Error::ValidationFailed(format!(
                "{provider} messages must start with `{first}` and alternate roles; found `{role}` where `{expected}` was expected"
            )));
        }
        expected = if expected == first { second } else { first };
    }
    Ok(())
}

/// OpenAI message content: a string, or an array of text and image parts (Chat
/// Completions `text` / `image_url`, Responses `input_text` / `input_image`), images only
/// in user messages and (Responses) `function_call_output` items.
fn validate_openai_content<'a>(
    provider: ProviderTarget,
    items: impl Iterator<Item = &'a serde_json::Value>,
) -> Result<(), L3Error> {
    let (text_type, image_type) = if provider == ProviderTarget::OpenAI {
        ("text", "image_url")
    } else {
        ("input_text", "input_image")
    };
    for item in items {
        let is_output = item["type"] == "function_call_output";
        let field = if is_output { "output" } else { "content" };
        let Some(parts) = item.get(field).and_then(|c| c.as_array()) else {
            continue;
        };
        if is_output && provider == ProviderTarget::OpenAI {
            return Err(L3Error::ValidationFailed(
                "Chat Completions has no function_call_output items".into(),
            ));
        }
        if parts.is_empty() {
            return Err(L3Error::ValidationFailed(
                "OpenAI content arrays must not be empty".into(),
            ));
        }
        for part in parts {
            let ty = part["type"].as_str().unwrap_or("");
            if ty == text_type {
                if part["text"].as_str().is_none() {
                    return Err(L3Error::ValidationFailed(
                        "OpenAI text part has no `text`".into(),
                    ));
                }
            } else if ty == image_type {
                if item["role"] != "user" && !is_output {
                    return Err(L3Error::ValidationFailed(
                        "OpenAI image parts may only appear in user messages and function call outputs".into(),
                    ));
                }
                let (url, detail) = if provider == ProviderTarget::OpenAI {
                    (&part["image_url"]["url"], &part["image_url"]["detail"])
                } else {
                    (&part["image_url"], &part["detail"])
                };
                check_image_url(url.as_str(), true, "OpenAI image url")?;
                if !matches!(
                    detail.as_str(),
                    None | Some("low" | "high" | "auto" | "original")
                ) {
                    return Err(L3Error::ValidationFailed(format!(
                        "OpenAI image detail {detail} is not low, high, auto or original"
                    )));
                }
            } else {
                return Err(L3Error::ValidationFailed(format!(
                    "OpenAI content part type {ty:?} is not `{text_type}` or `{image_type}`"
                )));
            }
        }
    }
    Ok(())
}

fn validate_provider_json(
    provider: ProviderTarget,
    parsed: &serde_json::Value,
    reported_breakpoints: usize,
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
            if obj
                .get("messages")
                .and_then(|v| v.as_array())
                .map_or(true, Vec::is_empty)
            {
                return Err(L3Error::EmptyConversation);
            }
            if let Some(thinking) = obj.get("thinking") {
                match thinking.get("type").and_then(|v| v.as_str()) {
                    Some("adaptive") => {
                        if thinking.get("budget_tokens").is_some() {
                            return Err(L3Error::ValidationFailed(
                                "Anthropic adaptive thinking does not take `budget_tokens`".into(),
                            ));
                        }
                    }
                    Some("enabled") => {
                        let budget = thinking
                            .get("budget_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0);
                        let max_tokens =
                            obj.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                        if budget < 1024 {
                            return Err(L3Error::InvalidGenerationBudget(format!(
                                "Anthropic thinking.budget_tokens ({budget}) must be at least 1024"
                            )));
                        }
                        if max_tokens <= budget {
                            return Err(L3Error::InvalidGenerationBudget(format!(
                                "Anthropic max_tokens ({max_tokens}) must exceed thinking.budget_tokens ({budget})"
                            )));
                        }
                    }
                    other => {
                        return Err(L3Error::ValidationFailed(format!(
                            "Anthropic thinking.type {other:?} is not `adaptive` or `enabled`"
                        )));
                    }
                }
            }
            if obj.contains_key("thinking")
                && obj
                    .get("temperature")
                    .is_some_and(|t| t.as_f64() != Some(1.0))
            {
                return Err(L3Error::ValidationFailed(
                    "Anthropic extended thinking requires temperature to be unset or 1".into(),
                ));
            }
            validate_alternating_roles(
                obj.get("messages"),
                "role",
                "user",
                "assistant",
                "Anthropic",
            )?;
            // Claude 4.6 and later reject a prefilled assistant message with a 400.
            let model = obj["model"].as_str().unwrap_or("");
            let last_role = obj["messages"]
                .as_array()
                .and_then(|m| m.last())
                .and_then(|m| m["role"].as_str());
            if last_role == Some("assistant") && !anthropic_model_uses_budget_thinking(model) {
                return Err(L3Error::ValidationFailed(format!(
                    "Anthropic conversation must end with a user message: '{model}' does not support assistant prefill"
                )));
            }
            let mut image_count = 0usize;
            for msg in obj["messages"].as_array().into_iter().flatten() {
                let content = msg
                    .get("content")
                    .and_then(|v| v.as_array())
                    .filter(|c| !c.is_empty())
                    .ok_or_else(|| {
                        L3Error::ValidationFailed(
                            "Anthropic message content must be a non-empty array".into(),
                        )
                    })?;
                let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
                for block in content {
                    let nested = block
                        .get("content")
                        .and_then(|v| v.as_array())
                        .filter(|_| block["type"] == "tool_result");
                    let images = std::iter::once(block)
                        .chain(nested.into_iter().flatten())
                        .filter(|b| b["type"] == "image");
                    for image in images {
                        if role != "user" {
                            return Err(L3Error::ValidationFailed(
                                "Anthropic image blocks may only appear in user messages".into(),
                            ));
                        }
                        validate_anthropic_image(image)?;
                        image_count += 1;
                    }
                    if let Some(nested) = nested {
                        for inner in nested {
                            match inner["type"].as_str() {
                                Some("image") => {}
                                Some("text")
                                    if inner["text"]
                                        .as_str()
                                        .is_some_and(|t| !t.trim().is_empty()) => {}
                                _ => {
                                    return Err(L3Error::ValidationFailed(
                                        "Anthropic tool_result content holds only non-empty text and image blocks".into(),
                                    ))
                                }
                            }
                        }
                    }
                    if block.get("type").and_then(|v| v.as_str()) == Some("tool_use")
                        && !block.get("input").is_some_and(|v| v.is_object())
                    {
                        return Err(L3Error::ValidationFailed(
                            "Anthropic tool_use `input` must be a JSON object".into(),
                        ));
                    }
                    if block.get("type").and_then(|v| v.as_str()) == Some("text")
                        && block
                            .get("text")
                            .and_then(|v| v.as_str())
                            .map_or(true, |t| t.trim().is_empty())
                    {
                        return Err(L3Error::ValidationFailed(
                            "Anthropic text content blocks must contain non-whitespace text".into(),
                        ));
                    }
                }
            }
            if image_count > ANTHROPIC_MAX_IMAGES {
                return Err(L3Error::ValidationFailed(format!(
                    "Anthropic request carries {image_count} images; the limit is {ANTHROPIC_MAX_IMAGES}"
                )));
            }
            let system_ok = match obj.get("system") {
                Some(serde_json::Value::String(t)) => !t.trim().is_empty(),
                Some(serde_json::Value::Array(blocks)) => blocks.iter().all(|blk| {
                    blk.get("text")
                        .and_then(|v| v.as_str())
                        .is_some_and(|t| !t.trim().is_empty())
                }),
                _ => false,
            };
            if !system_ok {
                return Err(L3Error::ValidationFailed(
                    "Anthropic system blocks must contain non-whitespace text".into(),
                ));
            }
            if let Some(tools_val) = obj.get("tools") {
                let tools = tools_val.as_array().ok_or_else(|| {
                    L3Error::ValidationFailed("Anthropic `tools` must be an array".into())
                })?;
                let mut names = Vec::with_capacity(tools.len());
                for tool in tools {
                    names.push(tool.get("name").and_then(|v| v.as_str()).unwrap_or(""));
                    validate_object_schema(
                        tool.get("input_schema"),
                        "Anthropic input_schema",
                        SchemaTypeCase::Exact,
                    )?;
                }
                validate_tool_names(&names, ToolNameRule::Standard, "Anthropic")?;
            }
            let bp = count_anthropic_breakpoint_sites(obj);
            if bp > 4 {
                return Err(L3Error::ValidationFailed(format!(
                    "Anthropic cache_control count ({bp}) exceeds limit of 4"
                )));
            }
            if bp != reported_breakpoints {
                return Err(L3Error::ValidationFailed(format!(
                    "Anthropic cache_breakpoints_used ({reported_breakpoints}) != actual ({bp})"
                )));
            }
        }
        ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses => {
            let items_key = if provider == ProviderTarget::OpenAI {
                "messages"
            } else {
                "input"
            };
            if !obj.contains_key("model") || !obj.contains_key(items_key) {
                return Err(L3Error::ValidationFailed(
                    "OpenAI payload missing required top-level fields".into(),
                ));
            }
            if provider == ProviderTarget::OpenAiResponses && !obj.contains_key("max_output_tokens")
            {
                return Err(L3Error::ValidationFailed(
                    "OpenAI Responses payload missing `max_output_tokens`".into(),
                ));
            }
            if obj
                .get(items_key)
                .and_then(|v| v.as_array())
                .map_or(true, Vec::is_empty)
            {
                return Err(L3Error::EmptyConversation);
            }
            validate_openai_content(provider, obj[items_key].as_array().into_iter().flatten())?;
            if let Some(tools_val) = obj.get("tools") {
                let tools = tools_val.as_array().ok_or_else(|| {
                    L3Error::ValidationFailed("OpenAI `tools` must be an array".into())
                })?;
                let mut names = Vec::with_capacity(tools.len());
                for tool in tools {
                    let tool_obj = tool.as_object().ok_or_else(|| {
                        L3Error::ValidationFailed("OpenAI tool entry must be a JSON object".into())
                    })?;
                    if tool_obj.get("type").and_then(|v| v.as_str()) != Some("function") {
                        return Err(L3Error::ValidationFailed(
                            "OpenAI tool entry must have `type: \"function\"`".into(),
                        ));
                    }
                    let fn_obj = if provider == ProviderTarget::OpenAI {
                        tool_obj
                            .get("function")
                            .and_then(|v| v.as_object())
                            .ok_or_else(|| {
                                L3Error::ValidationFailed(
                                    "OpenAI tool entry must contain a `function` object".into(),
                                )
                            })?
                    } else {
                        tool_obj
                    };
                    if fn_obj
                        .get("name")
                        .and_then(|v| v.as_str())
                        .map_or(true, |s| s.trim().is_empty())
                    {
                        return Err(L3Error::ValidationFailed(
                            "OpenAI function tool must have non-empty `name`".into(),
                        ));
                    }
                    validate_object_schema(
                        fn_obj.get("parameters"),
                        "OpenAI function parameters",
                        SchemaTypeCase::Exact,
                    )?;
                    names.push(fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or(""));
                }
                validate_tool_names(&names, ToolNameRule::Standard, "OpenAI")?;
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
            if obj
                .get("contents")
                .and_then(|v| v.as_array())
                .map_or(true, Vec::is_empty)
            {
                return Err(L3Error::EmptyConversation);
            }
            validate_alternating_roles(obj.get("contents"), "role", "user", "model", "Gemini")?;
            for content in obj["contents"].as_array().into_iter().flatten() {
                let parts = content
                    .get("parts")
                    .and_then(|v| v.as_array())
                    .filter(|p| !p.is_empty())
                    .ok_or_else(|| {
                        L3Error::ValidationFailed(
                            "Gemini content entries must have non-empty `parts`".into(),
                        )
                    })?;
                for part in parts {
                    let image = part.get("inlineData").or_else(|| part.get("fileData"));
                    let Some(image) = image else { continue };
                    if content["role"] != "user" {
                        return Err(L3Error::ValidationFailed(
                            "Gemini image parts may only appear in user contents".into(),
                        ));
                    }
                    check_image_mime(
                        image["mimeType"].as_str(),
                        &[
                            "image/png",
                            "image/jpeg",
                            "image/webp",
                            "image/heic",
                            "image/heif",
                        ],
                        "Gemini image part",
                    )?;
                    let payload = if part.get("inlineData").is_some() {
                        image["data"].as_str()
                    } else {
                        image["fileUri"].as_str()
                    };
                    if payload.map_or(true, str::is_empty) {
                        return Err(L3Error::ValidationFailed(
                            "Gemini image part has no data or fileUri".into(),
                        ));
                    }
                }
            }
            if let Some(tools_val) = obj.get("tools") {
                let tools = tools_val.as_array().ok_or_else(|| {
                    L3Error::ValidationFailed("Gemini `tools` must be an array".into())
                })?;
                let mut names = Vec::new();
                for tool in tools {
                    let decls = match tool.get("functionDeclarations") {
                        None => None,
                        Some(serde_json::Value::Array(d)) => Some(d),
                        Some(_) => {
                            return Err(L3Error::ValidationFailed(
                                "Gemini `functionDeclarations` must be an array".into(),
                            ))
                        }
                    };
                    for decl in decls.into_iter().flatten() {
                        names.push(decl.get("name").and_then(|v| v.as_str()).unwrap_or(""));
                        if let Some(params) = decl.get("parameters") {
                            validate_object_schema(
                                Some(params),
                                "Gemini function parameters",
                                SchemaTypeCase::Insensitive,
                            )?;
                        }
                    }
                }
                validate_tool_names(&names, ToolNameRule::Gemini, "Gemini")?;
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
            request_params: Default::default(),
            context_profile: Default::default(),
            opening_turn: None,
            lineage: Default::default(),
            schema_version: 1,
            tenant_id: "org-acme".into(),
            execution_id: "run-42".into(),
            target_model: TargetModelSpec {
                provider,
                model_id: match provider {
                    ProviderTarget::Anthropic => "claude-sonnet-5-5".into(),
                    ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses => {
                        "gpt-6.2-sol".into()
                    }
                    ProviderTarget::Gemini => "gemini-4-neon".into(),
                },
                capabilities: None,
                context_window: 128_000,
                requested_budget: Some(64_000),
                output_headroom: 4_096,
                thinking_budget: 1_024,
                durable_zone_quantum: 4_096,
                instruction_role: Default::default(),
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
                            "properties": {
                                "id": { "type": "string" },
                                "cache_control": { "type": "string" }
                            },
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
                    label: SecurityLabel {
                        authority: AuthorityTier::OrgPolicy,
                        disclosure: DisclosureScope::Public,
                        provenance: ProvenanceOrigin::TrustedDeterministic,
                        content_key_ids: vec![],
                        encryption_scope: EncryptionScope::Tenant,
                    },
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
                    label: SecurityLabel {
                        authority: AuthorityTier::RolePlaybook,
                        disclosure: DisclosureScope::Public,
                        provenance: ProvenanceOrigin::TrustedDeterministic,
                        content_key_ids: vec![],
                        encryption_scope: EncryptionScope::Tenant,
                    },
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
            ProviderTarget::OpenAiResponses,
            ProviderTarget::Gemini,
        ] {
            let input = sample_input(provider);
            let l1 = compile_l0_to_l1(&input, &oracle).unwrap();
            let l2 = compile_l1_to_l2(&l1).unwrap();
            let l3 = compile_l2_to_l3(&l2).unwrap();

            let report = validate_wire_artifact(&l3).unwrap();
            assert!(report.byte_exact_rebuild);
            assert_eq!(report.unaccounted_bytes, 0);

            // Verify SenderSupplied Zone 4 ("mem-1") is NOT inside system / developer / systemInstruction
            let parsed: serde_json::Value = serde_json::from_slice(&l3.wire_body).unwrap();
            match provider {
                ProviderTarget::Anthropic => {
                    let sys_str = parsed["system"].to_string();
                    assert!(!sys_str.contains("mem-1"));
                    assert!(parsed["max_tokens"].as_u64().unwrap() > 1024);
                }
                ProviderTarget::OpenAI => {
                    let dev_msgs: Vec<&serde_json::Value> = parsed["messages"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|m| m["role"] == "developer")
                        .collect();
                    let dev_str = serde_json::to_string(&dev_msgs).unwrap();
                    assert!(!dev_str.contains("mem-1"));
                    assert!(!parsed["prompt_cache_key"]
                        .as_str()
                        .unwrap()
                        .contains("org-acme"));
                    assert_eq!(parsed["tools"][0]["type"], "function");
                    assert_eq!(parsed["tools"][0]["function"]["name"], "lookup_record");
                    assert_eq!(
                        parsed["tools"][0]["function"]["parameters"]["properties"]["cache_control"]
                            ["type"],
                        "string"
                    );
                }
                ProviderTarget::OpenAiResponses => {
                    let dev_msgs: Vec<&serde_json::Value> = parsed["input"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|m| m["role"] == "developer")
                        .collect();
                    let dev_str = serde_json::to_string(&dev_msgs).unwrap();
                    assert!(!dev_str.contains("mem-1"));
                    assert!(!parsed["prompt_cache_key"]
                        .as_str()
                        .unwrap()
                        .contains("org-acme"));
                    assert_eq!(parsed["reasoning"]["effort"], "low");
                    assert_eq!(parsed["tools"][0]["type"], "function");
                    assert_eq!(parsed["tools"][0]["name"], "lookup_record");
                    assert!(parsed["tools"][0].get("function").is_none());
                    assert_eq!(
                        parsed["tools"][0]["parameters"]["properties"]["cache_control"]["type"],
                        "string"
                    );
                }
                ProviderTarget::Gemini => {
                    let sys_str = parsed["systemInstruction"].to_string();
                    assert!(!sys_str.contains("mem-1"));
                }
            }
        }
    }

    #[test]
    fn negative_slot_and_chunk_tamper_tests() {
        let oracle = FramingAwareOracle::default();
        let input = sample_input(ProviderTarget::Anthropic);
        let l3 = compile_l2_to_l3(
            &compile_l1_to_l2(&compile_l0_to_l1(&input, &oracle).unwrap()).unwrap(),
        )
        .unwrap();

        // 1. Tamper slot decoded_segments passed to materialize() -> SlotDigestMismatch
        let mut tampered_segs = l3.decoded_segments.clone();
        tampered_segs[0] = b"tampered".to_vec();
        let refs: Vec<&[u8]> = tampered_segs.iter().map(Vec::as_slice).collect();
        assert!(matches!(
            materialize(&l3.envelope, &refs),
            Err(L3Error::SlotDigestMismatch { slot_index: 0, .. })
        ));

        // 2. Tamper wire bytes inside a slot -> lift_envelope returns SlotDigestMismatch
        let mut tampered_wire = l3.wire_body.clone();
        let span = &l3.segment_map[0];
        if span.wire_end > span.wire_start + 2 {
            tampered_wire[span.wire_start + 1] ^= 0x01;
        }
        assert!(matches!(
            lift_envelope(&l3.envelope, &tampered_wire),
            Err(L3Error::SlotDigestMismatch { slot_index: 0, .. })
        ));

        // 3. Tamper static chunk in wire bytes -> lift_envelope returns EnvelopeMismatch
        let mut chunk_tampered = l3.wire_body.clone();
        chunk_tampered[2] = b'X';
        assert!(matches!(
            lift_envelope(&l3.envelope, &chunk_tampered),
            Err(L3Error::EnvelopeMismatch { .. })
        ));

        // 4. Corrupt slot_index -> validate_wire_artifact fails with SlotIndexMismatch
        let mut bad_idx = l3.clone();
        bad_idx.envelope.slots[0].slot_index = 99;
        assert!(matches!(
            validate_wire_artifact(&bad_idx),
            Err(L3Error::SlotIndexMismatch {
                expected: 0,
                actual: 99
            })
        ));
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
        assert!(tool_span
            .content_key_ids
            .contains(&"key-tool-7".to_string()));
    }

    #[test]
    fn cross_provider_translation_validation_preserves_producer_set_and_keys() {
        let oracle = FramingAwareOracle::default();
        let mut producer_sets = Vec::new();

        for provider in [
            ProviderTarget::Anthropic,
            ProviderTarget::OpenAI,
            ProviderTarget::OpenAiResponses,
            ProviderTarget::Gemini,
        ] {
            let input = sample_input(provider);
            let l1 = compile_l0_to_l1(&input, &oracle).unwrap();
            let l2 = compile_l1_to_l2(&l1).unwrap();
            let l3 = compile_l2_to_l3(&l2).unwrap();
            validate_wire_artifact(&l3).unwrap();

            // Exclude provider-specific framing-only metadata slots (model role labels / prompt_cache_key)
            let mut refs: Vec<(String, ProvenanceOrigin, Vec<String>)> = l3
                .segment_map
                .iter()
                .filter(|s| {
                    !s.producer_ref.starts_with("anthropic:")
                        && !s.producer_ref.starts_with("gemini:")
                        && !s.producer_ref.starts_with("openai:")
                        && s.producer_ref != "target_model:model_id"
                        && !s.producer_ref.ends_with(":tool_use_id")
                        && !s.producer_ref.ends_with(":tool_call_id")
                        && !s.producer_ref.ends_with(":call_id")
                        && !s.producer_ref.ends_with(":tool_name")
                })
                .map(|s| (s.producer_ref.clone(), s.origin, s.content_key_ids.clone()))
                .collect();
            refs.sort();
            producer_sets.push((provider, refs));
        }

        assert_eq!(producer_sets[0].1, producer_sets[1].1);
        assert_eq!(producer_sets[1].1, producer_sets[2].1);
        assert_eq!(producer_sets[2].1, producer_sets[3].1);
    }

    #[test]
    fn openai_tool_lowering_strips_cache_control_directives_preserves_property_names_and_lifts() {
        let oracle = FramingAwareOracle::default();
        let mut input = sample_input(ProviderTarget::OpenAI);
        if let Some(tool) = input.units[0].tool_definition.as_mut() {
            tool.input_schema = serde_json::json!({
                "type": "object",
                "cache_control": {"type": "ephemeral"},
                "properties": {
                    "id": {"type": "string"},
                    "cache_control": {"type": "string"}
                },
                "required": ["id"],
                "additionalProperties": false
            });
        }

        let l1 = compile_l0_to_l1(&input, &oracle).unwrap();
        let l2 = compile_l1_to_l2(&l1).unwrap();
        let l3 = compile_l2_to_l3(&l2).unwrap();
        let report = validate_wire_artifact(&l3).unwrap();
        assert!(report.byte_exact_rebuild);

        let parsed: serde_json::Value = serde_json::from_slice(&l3.wire_body).unwrap();
        let tool = &parsed["tools"][0];
        assert_eq!(tool["type"], "function");
        assert_eq!(tool["function"]["name"], "lookup_record");
        assert!(tool["function"]["parameters"]
            .get("cache_control")
            .is_none());
        assert_eq!(
            tool["function"]["parameters"]["properties"]["cache_control"]["type"],
            "string"
        );
        assert!(tool["function"].get("input_schema").is_none());

        let lifted = lift_envelope(&l3.envelope, &l3.wire_body).unwrap();
        let seg_refs: Vec<&[u8]> = lifted.decoded_segments.iter().map(Vec::as_slice).collect();
        assert_eq!(materialize(&l3.envelope, &seg_refs).unwrap(), l3.wire_body);
    }

    #[test]
    fn openai_responses_lowering_emits_flat_tools_input_items_cache_key_and_lifts_invertibly() {
        let oracle = FramingAwareOracle::default();
        let mut input_a = sample_input(ProviderTarget::OpenAiResponses);
        if let Some(tool) = input_a.units[0].tool_definition.as_mut() {
            tool.input_schema = serde_json::json!({
                "type": "object",
                "cache_control": {"type": "ephemeral"},
                "properties": {
                    "id": {"type": "string"},
                    "cache_control": {"type": "string"}
                },
                "required": ["id"],
                "additionalProperties": false
            });
        }

        let l3_a = compile_l2_to_l3(
            &compile_l1_to_l2(&compile_l0_to_l1(&input_a, &oracle).unwrap()).unwrap(),
        )
        .unwrap();
        let report = validate_wire_artifact(&l3_a).unwrap();
        assert!(report.byte_exact_rebuild);
        assert_eq!(report.unaccounted_bytes, 0);

        let parsed: serde_json::Value = serde_json::from_slice(&l3_a.wire_body).unwrap();
        assert_eq!(parsed["model"], "gpt-6.2-sol");
        assert_eq!(parsed["max_output_tokens"], 5_120);
        assert_eq!(parsed["reasoning"]["effort"], "low");
        assert!(parsed.get("messages").is_none());
        assert!(parsed.get("max_completion_tokens").is_none());

        let tool = &parsed["tools"][0];
        assert_eq!(tool["type"], "function");
        assert_eq!(tool["name"], "lookup_record");
        assert!(tool.get("function").is_none());
        assert!(tool["parameters"].get("cache_control").is_none());
        assert_eq!(
            tool["parameters"]["properties"]["cache_control"]["type"],
            "string"
        );

        let input_items = parsed["input"].as_array().unwrap();
        assert!(input_items
            .iter()
            .any(|item| item["type"] == "function_call" && item["call_id"] == "call_1"));
        assert!(input_items
            .iter()
            .any(|item| item["type"] == "function_call_output" && item["call_id"] == "call_1"));

        let lifted = lift_envelope(&l3_a.envelope, &l3_a.wire_body).unwrap();
        let seg_refs: Vec<&[u8]> = lifted.decoded_segments.iter().map(Vec::as_slice).collect();
        assert_eq!(
            materialize(&l3_a.envelope, &seg_refs).unwrap(),
            l3_a.wire_body
        );

        let mut input_b = input_a;
        input_b.tenant_id = "org-beta".into();
        let l3_b = compile_l2_to_l3(
            &compile_l1_to_l2(&compile_l0_to_l1(&input_b, &oracle).unwrap()).unwrap(),
        )
        .unwrap();
        let parsed_b: serde_json::Value = serde_json::from_slice(&l3_b.wire_body).unwrap();
        assert_ne!(parsed["prompt_cache_key"], parsed_b["prompt_cache_key"]);
    }

    #[test]
    fn anthropic_model_classifier_covers_platform_id_forms() {
        for id in [
            "claude-3-opus-20240229",
            "claude-3-7-sonnet-latest",
            "claude-sonnet-4-5-20250929",
            "claude-opus-4-20250514",
            "CLAUDE-HAIKU-4-5",
            "us.anthropic.claude-3-5-sonnet-20240620-v1:0",
            "apac.anthropic.claude-sonnet-4-20250514-v1:0",
            "claude-opus-4-1@20250805",
            "publishers/anthropic/models/claude-3-5-haiku",
            "claude-instant-1.2",
        ] {
            assert!(anthropic_model_uses_budget_thinking(id), "{id}");
        }
        for id in [
            "claude-sonnet-4-6",
            "claude-opus-5-5",
            "eu.anthropic.claude-opus-5-5-v1:0",
            "claude-fable-5-2",
            "my-custom-model",
        ] {
            assert!(!anthropic_model_uses_budget_thinking(id), "{id}");
        }
    }

    fn anthropic_ok() -> serde_json::Value {
        serde_json::json!({
            "max_tokens": 4096,
            "model": "claude-sonnet-5-5",
            "system": [{"text": "Be brief.", "type": "text"}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Hi."}]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "c1", "name": "lookup", "input": {}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "c1", "content": "ok"}
                ]}
            ],
            "thinking": {"type": "adaptive"},
            "tools": [{"name": "lookup", "description": "d",
                       "input_schema": {"type": "object", "properties": {}}}]
        })
    }

    fn gemini_ok() -> serde_json::Value {
        serde_json::json!({
            "systemInstruction": {"parts": [{"text": "Be brief."}]},
            "generationConfig": {"maxOutputTokens": 1024},
            "contents": [
                {"role": "user", "parts": [{"text": "Hi."}]},
                {"role": "model", "parts": [{"text": "Hello."}]},
                {"role": "user", "parts": [{"text": "More."}]}
            ],
            "tools": [{"functionDeclarations": [
                {"name": "lookup", "parameters": {"type": "OBJECT", "properties": {}}}
            ]}]
        })
    }

    #[test]
    fn provider_validator_accepts_valid_and_rejects_invalid_shapes() {
        let anthropic =
            |v: &serde_json::Value| validate_provider_json(ProviderTarget::Anthropic, v, 0);
        let gemini = |v: &serde_json::Value| validate_provider_json(ProviderTarget::Gemini, v, 0);
        anthropic(&anthropic_ok()).unwrap();
        gemini(&gemini_ok()).unwrap();

        let mut v = anthropic_ok();
        v["thinking"] = serde_json::json!({"type": "adaptive", "budget_tokens": 2048});
        assert!(
            anthropic(&v).is_err(),
            "adaptive thinking with budget_tokens"
        );

        let mut v = anthropic_ok();
        v["messages"][1]["content"][0]["input"] = serde_json::json!("not an object");
        assert!(anthropic(&v).is_err(), "tool_use input must be an object");

        let mut v = anthropic_ok();
        v["system"][0]["text"] = serde_json::json!("   ");
        assert!(anthropic(&v).is_err(), "whitespace system text");

        let mut v = anthropic_ok();
        v["tools"][0]["input_schema"]["type"] = serde_json::json!("OBJECT");
        assert!(anthropic(&v).is_err(), "JSON Schema type is case-sensitive");

        let mut v = anthropic_ok();
        v["tools"][0]["input_schema"]["properties"] = serde_json::json!([]);
        assert!(anthropic(&v).is_err(), "properties must be an object");

        let mut v = gemini_ok();
        v["contents"][1]["role"] = serde_json::json!("user");
        assert!(gemini(&v).is_err(), "Gemini roles must alternate");

        let mut v = gemini_ok();
        v["tools"] = serde_json::json!({"functionDeclarations": []});
        assert!(gemini(&v).is_err(), "Gemini tools must be an array");

        let mut v = gemini_ok();
        v["tools"][0]["functionDeclarations"] = serde_json::json!({"name": "x"});
        assert!(gemini(&v).is_err(), "functionDeclarations must be an array");

        let mut v = gemini_ok();
        v["tools"][0]["functionDeclarations"][0]["name"] = serde_json::json!("a".repeat(128));
        gemini(&v).unwrap();
        v["tools"][0]["functionDeclarations"][0]["name"] = serde_json::json!("a".repeat(129));
        assert!(
            gemini(&v).is_err(),
            "Gemini names are at most 128 characters"
        );
    }
}
