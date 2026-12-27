//! L3: Provider wire lowering (Anthropic, OpenAI Chat Completions, OpenAI Responses,
//! Gemini) paired with an invertible `EnvelopeTemplate` lens (`materialize()`,
//! `lift_envelope()`) and translation validation.

use crate::l0::{
    canonicalize_json_value, sha256_hex, AnthropicCacheTtl, ContentAtom, OpenAiCacheRetention,
    OpenAiCacheScope, ProvenanceOrigin, ProviderTarget, SecurityLabel, ToolChoice, TurnPartRole,
};
use crate::l2::{L2Layout, LoweredTurnPart, TailEntry};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fmt;

/// Encoding strategy for a dynamic slot inside `EnvelopeTemplate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SlotEncoding {
    /// Decoded UTF-8 bytes encoded as a canonical JSON string literal `"..."`.
    JsonString,
    /// Decoded UTF-8 bytes representing a canonical JSON value spliced verbatim.
    RawJson,
    /// Raw decoded media bytes encoded as an RFC 4648 standard base64 JSON string literal.
    Base64Media,
}

/// Content-addressed external media binding supplied at L3 lowering time.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MediaSourceBinding {
    InlineBytes(Vec<u8>),
    ExternalUrl(String),
    ProviderFileId(String),
}

/// Map keyed by `MediaRef.digest_sha256` resolving media payloads outside `L0`/`L1`/`L2`.
pub type MediaBindingMap = BTreeMap<String, MediaSourceBinding>;

/// Gemini explicit context-caching split artifact pair (`cachedContents` + suffix `GenerateContent`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeminiCachedSplitArtifact {
    pub create_cached_content: L3WireArtifact,
    pub generate_content_suffix: L3WireArtifact,
    pub cached_prefix_digest: String,
}

/// Pure RFC 4648 standard base64 encoder (zero external dependencies).
pub fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Error returned by `base64_decode` on malformed RFC 4648 base64 input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Base64DecodeError;

impl fmt::Display for Base64DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid RFC 4648 base64")
    }
}

impl std::error::Error for Base64DecodeError {}

/// Pure RFC 4648 standard base64 decoder (zero external dependencies).
pub fn base64_decode(input: &str) -> Result<Vec<u8>, Base64DecodeError> {
    fn val(b: u8) -> Result<u8, Base64DecodeError> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(Base64DecodeError),
        }
    }
    let bytes = input.as_bytes();
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    if bytes.len() % 4 != 0 {
        return Err(Base64DecodeError);
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    let total_chunks = bytes.len() / 4;
    for (chunk_idx, chunk) in bytes.chunks_exact(4).enumerate() {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        let pad_c = chunk[2] == b'=';
        let pad_d = chunk[3] == b'=';
        if (pad_c || pad_d) && chunk_idx + 1 != total_chunks {
            return Err(Base64DecodeError);
        }
        if pad_c && !pad_d {
            return Err(Base64DecodeError);
        }
        if pad_c && (b & 0x0f) != 0 {
            return Err(Base64DecodeError);
        }
        let c = if pad_c { 0 } else { val(chunk[2])? };
        if pad_d && !pad_c && (c & 0x03) != 0 {
            return Err(Base64DecodeError);
        }
        let d = if pad_d { 0 } else { val(chunk[3])? };
        let n = (u32::from(a) << 18) | (u32::from(b) << 12) | (u32::from(c) << 6) | u32::from(d);
        out.push(((n >> 16) & 0xff) as u8);
        if !pad_c {
            out.push(((n >> 8) & 0xff) as u8);
        }
        if !pad_d {
            out.push((n & 0xff) as u8);
        }
    }
    Ok(out)
}

/// Formats integer basis points (`10_000 == 1.0`) as a canonical minimal decimal string.
fn format_bp_decimal(bp: u16) -> String {
    let whole = bp / 10_000;
    let frac = bp % 10_000;
    if frac == 0 {
        whole.to_string()
    } else {
        let s = format!("{whole}.{frac:04}");
        s.trim_end_matches('0').to_string()
    }
}

/// Structural cache-hierarchy zone assigned to every slot by L3 lowering.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub enum SlotZone {
    ToolCatalog,
    SystemPolicy,
    FrozenFact,
    #[default]
    MissionMemory,
    TailHistory,
    ModelOrInference,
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
    #[serde(default)]
    pub zone: SlotZone,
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
    #[serde(default)]
    pub zone: SlotZone,
}

/// Complete L3 output handed to a model gateway and audit verifier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct L3WireArtifact {
    pub provider: ProviderTarget,
    #[serde(default)]
    pub model_id: String,
    #[serde(default)]
    pub stream_requested: bool,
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
    InvalidBase64Segment {
        slot_index: usize,
    },
    InvalidWireMessageOrder(String),
    MediaDigestMismatch {
        expected: String,
        actual: String,
    },
    MediaByteLengthMismatch {
        expected: u64,
        actual: u64,
    },
    EnvelopeMismatch {
        detail: String,
    },
    ValidationFailed(String),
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
            Self::InvalidBase64Segment { slot_index } => {
                write!(f, "slot {slot_index} is not valid RFC 4648 base64")
            }
            Self::InvalidWireMessageOrder(msg) => {
                write!(f, "invalid provider wire message ordering: {msg}")
            }
            Self::MediaDigestMismatch { expected, actual } => {
                write!(
                    f,
                    "media binding sha256 mismatch: expected {expected}, got {actual}"
                )
            }
            Self::MediaByteLengthMismatch { expected, actual } => {
                write!(
                    f,
                    "media binding byte_len mismatch: expected {expected}, got {actual}"
                )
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
    current_zone: SlotZone,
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
            current_zone: SlotZone::ModelOrInference,
            wire_body: Vec::new(),
            current_chunk: Vec::new(),
            chunks: Vec::new(),
            slots: Vec::new(),
            decoded_segments: Vec::new(),
            segment_map: Vec::new(),
        }
    }

    fn set_zone(&mut self, zone: SlotZone) {
        self.current_zone = zone;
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

    fn push_base64_media_slot(&mut self, raw_bytes: &[u8], meta: SlotMeta) -> Result<(), L3Error> {
        self.chunks.push(std::mem::take(&mut self.current_chunk));
        let b64 = base64_encode(raw_bytes);
        let wire_encoded =
            serde_json::to_vec(&b64).map_err(|e| L3Error::SerializationError(e.to_string()))?;
        self.record_slot(
            SlotEncoding::Base64Media,
            raw_bytes.to_vec(),
            wire_encoded,
            meta,
        );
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
            zone: self.current_zone,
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
            zone: self.current_zone,
        });
        self.decoded_segments.push(decoded);
    }

    fn finish(
        mut self,
        _attempt_taint: SecurityLabel,
        cache_breakpoints_used: usize,
        stream_requested: bool,
    ) -> L3WireArtifact {
        self.chunks.push(std::mem::take(&mut self.current_chunk));
        let whole_request_digest = sha256_hex(&self.wire_body);
        let model_id = self.model_id.clone();
        // Always derive `attempt_taint` from emitted `segment_map` slots so skipped
        // reasoning blocks or split Gemini artifacts satisfy `verify_independent_audit`.
        let mut attempt_taint = SecurityLabel::bottom();
        for span in &self.segment_map {
            attempt_taint = attempt_taint.join(&span.security_label);
        }
        L3WireArtifact {
            provider: self.provider,
            model_id,
            stream_requested,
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

/// Lowers `L2Layout` into a provider-specific `L3WireArtifact` with invertible `EnvelopeTemplate`.
pub fn compile_l2_to_l3(layout: &L2Layout) -> Result<L3WireArtifact, L3Error> {
    compile_l2_to_l3_with_media(layout, &MediaBindingMap::new())
}

/// Lowers `L2Layout` with content-addressed external media bindings (`MediaRef.digest_sha256`).
/// Redacted `MediaRef`s were already projected to `TypedJson` at L1/L2, so raw pixels never leak
/// onto the wire under `irreversible_actions`.
pub fn compile_l2_to_l3_with_media(
    layout: &L2Layout,
    media: &MediaBindingMap,
) -> Result<L3WireArtifact, L3Error> {
    if layout.zone4_mission_memory.is_empty() && layout.zone5_history_and_deltas.entries.is_empty()
    {
        return Err(L3Error::EmptyConversation);
    }

    match layout.target_model.provider {
        ProviderTarget::Anthropic => lower_anthropic(layout, media),
        ProviderTarget::OpenAI => {
            lower_openai_family(layout, OpenAiWireMode::ChatCompletions, media)
        }
        ProviderTarget::OpenAiResponses => {
            lower_openai_family(layout, OpenAiWireMode::Responses, media)
        }
        ProviderTarget::Gemini => lower_gemini(layout, media),
    }
}

fn verify_and_resolve_media<'a>(
    atom: &'a ContentAtom,
    media: &'a MediaBindingMap,
) -> Result<Option<(&'a str, &'a MediaSourceBinding)>, L3Error> {
    let ContentAtom::MediaRef {
        mime_type,
        digest_sha256,
        byte_len,
        ..
    } = atom
    else {
        return Ok(None);
    };
    let Some(binding) = media.get(digest_sha256) else {
        return Ok(None);
    };
    if let MediaSourceBinding::InlineBytes(bytes) = binding {
        let actual_digest = sha256_hex(bytes);
        if actual_digest != *digest_sha256 {
            return Err(L3Error::MediaDigestMismatch {
                expected: digest_sha256.clone(),
                actual: actual_digest,
            });
        }
        if bytes.len() as u64 != *byte_len {
            return Err(L3Error::MediaByteLengthMismatch {
                expected: *byte_len,
                actual: bytes.len() as u64,
            });
        }
    }
    Ok(Some((mime_type.as_str(), binding)))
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

fn anthropic_cache_control_literal(ttl: AnthropicCacheTtl) -> &'static str {
    match ttl {
        AnthropicCacheTtl::Ephemeral5m => "{\"type\":\"ephemeral\"}",
        AnthropicCacheTtl::Ephemeral1h => "{\"ttl\":\"1h\",\"type\":\"ephemeral\"}",
    }
}

fn push_anthropic_media_block(
    b: &mut WireJsonBuilder,
    mime_type: &str,
    binding: &MediaSourceBinding,
    meta: SlotMeta,
    cache_control: Option<&str>,
) -> Result<(), L3Error> {
    let block_type = if mime_type == "application/pdf" {
        "document"
    } else {
        "image"
    };
    b.push_literal("{");
    if let Some(cc) = cache_control {
        b.push_literal(&format!("\"cache_control\":{cc},"));
    }
    b.push_literal("\"source\":{");
    match binding {
        MediaSourceBinding::InlineBytes(bytes) => {
            b.push_literal("\"data\":");
            b.push_base64_media_slot(bytes, meta)?;
            b.push_literal(",\"media_type\":");
            let mime_meta = SlotMeta {
                origin: ProvenanceOrigin::TrustedDeterministic,
                producer_ref: "media:mime_type".into(),
                security_label: SecurityLabel::bottom(),
            };
            b.push_json_string_slot(mime_type, mime_meta)?;
            b.push_literal(",\"type\":\"base64\"");
        }
        MediaSourceBinding::ExternalUrl(url) => {
            b.push_literal("\"type\":\"url\",\"url\":");
            b.push_json_string_slot(url, meta)?;
        }
        MediaSourceBinding::ProviderFileId(file_id) => {
            b.push_literal("\"file_id\":");
            b.push_json_string_slot(file_id, meta)?;
            b.push_literal(",\"type\":\"file\"");
        }
    }
    b.push_literal(&format!("}},\"type\":\"{block_type}\"}}"));
    Ok(())
}

fn lower_anthropic(layout: &L2Layout, media: &MediaBindingMap) -> Result<L3WireArtifact, L3Error> {
    if layout.target_model.output_headroom == 0 {
        return Err(L3Error::InvalidGenerationBudget(
            "Anthropic output_headroom must be > 0".into(),
        ));
    }
    if layout.target_model.thinking_budget > 0 && layout.target_model.thinking_budget < 1024 {
        return Err(L3Error::InvalidGenerationBudget(format!(
            "Anthropic thinking_budget ({}) must be 0 or >= 1024",
            layout.target_model.thinking_budget
        )));
    }
    let max_tokens = layout
        .target_model
        .output_headroom
        .checked_add(layout.target_model.thinking_budget)
        .ok_or_else(|| {
            L3Error::InvalidGenerationBudget("output_headroom + thinking_budget overflow".into())
        })?;

    let mut b = WireJsonBuilder::new(
        ProviderTarget::Anthropic,
        layout.target_model.model_id.clone(),
    );
    let mut breakpoints_used = 0usize;
    const MAX_ANTHROPIC_BREAKPOINTS: usize = 4;
    let cc_lit = anthropic_cache_control_literal(layout.inference.anthropic_cache_ttl);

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
    for entry in &layout.zone5_history_and_deltas.entries {
        match entry {
            TailEntry::Turn(turn) => {
                for part in &turn.parts {
                    if let TurnPartRole::AssistantReasoning {
                        provider_origin,
                        summary_text,
                        opaque_payload,
                        redacted,
                        ..
                    } = &part.role
                    {
                        if *provider_origin != ProviderTarget::Anthropic
                            || (*redacted && opaque_payload.is_none())
                            || (!*redacted && summary_text.is_none())
                        {
                            continue;
                        }
                    }
                    let role = match &part.role {
                        TurnPartRole::UserText | TurnPartRole::ToolResult { .. } => "user",
                        TurnPartRole::AssistantText
                        | TurnPartRole::AssistantReasoning { .. }
                        | TurnPartRole::AssistantToolUse { .. } => "assistant",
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
                    },
                );
            }
        }
    }

    if grouped_messages.is_empty() {
        return Err(L3Error::EmptyConversation);
    }
    if let Some((first_role, _)) = grouped_messages.first() {
        if *first_role != "user" {
            return Err(L3Error::InvalidWireMessageOrder(
                "Anthropic messages[0].role must be 'user'".into(),
            ));
        }
    }

    let has_z4_breakpoint = !layout.zone4_mission_memory.is_empty()
        && layout.cache_breakpoints.iter().any(|a| a.zone_index == 4);
    let has_z5_breakpoint =
        grouped_messages.len() > 1 && layout.cache_breakpoints.iter().any(|a| a.zone_index == 5);
    let system_blocks = collect_trusted_system_blocks(layout)?;
    let last_zone2_idx = system_blocks.iter().rposition(|blk| blk.zone <= 2);
    let last_zone3_idx = system_blocks.iter().rposition(|blk| blk.zone == 3);

    // Budget up to 4 breakpoints: Zone 0 tools, Zone 2 system, Zone 3 frozen facts, Zone 4 context, Zone 5 tail prefix.
    let reserve_tool_bp = usize::from(!layout.zone0_tool_catalog.is_empty());
    let mut sys_bp_indices = HashSet::new();
    for candidate in [last_zone2_idx, last_zone3_idx].into_iter().flatten() {
        if reserve_tool_bp + sys_bp_indices.len() < MAX_ANTHROPIC_BREAKPOINTS {
            sys_bp_indices.insert(candidate);
        }
    }
    let place_z4_msg_bp =
        has_z4_breakpoint && (reserve_tool_bp + sys_bp_indices.len() < MAX_ANTHROPIC_BREAKPOINTS);
    let used_before_z5 = reserve_tool_bp + sys_bp_indices.len() + usize::from(place_z4_msg_bp);
    let place_z5_msg_bp = has_z5_breakpoint && used_before_z5 < MAX_ANTHROPIC_BREAKPOINTS;

    // Track last Zone4 part index inside grouped_messages[0] if any
    let z4_bp_part_idx = if place_z4_msg_bp {
        Some(layout.zone4_mission_memory.len() - 1)
    } else {
        None
    };
    let z5_bp_msg_idx = if place_z5_msg_bp {
        Some(grouped_messages.len() - 2)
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
            let emit_z5_bp = z5_bp_msg_idx == Some(msg_idx) && p_idx + 1 == parts.len();
            let emit_bp = emit_z4_bp || emit_z5_bp;
            match item {
                UserOrTurnPart::Zone4Data {
                    unit_id,
                    text,
                    label,
                    atom,
                } => {
                    b.set_zone(SlotZone::MissionMemory);
                    if let Some((mime, binding)) = verify_and_resolve_media(atom, media)? {
                        let cc = if emit_bp && breakpoints_used < MAX_ANTHROPIC_BREAKPOINTS {
                            breakpoints_used += 1;
                            Some(cc_lit)
                        } else {
                            None
                        };
                        push_anthropic_media_block(
                            &mut b,
                            mime,
                            binding,
                            SlotMeta {
                                origin: label.provenance,
                                producer_ref: (*unit_id).to_string(),
                                security_label: (*label).clone(),
                            },
                            cc,
                        )?;
                    } else {
                        b.push_literal("{");
                        if emit_bp && breakpoints_used < MAX_ANTHROPIC_BREAKPOINTS {
                            b.push_literal(&format!("\"cache_control\":{cc_lit},"));
                            breakpoints_used += 1;
                        }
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
                }
                UserOrTurnPart::Delta {
                    delta_id,
                    text,
                    label,
                } => {
                    b.set_zone(SlotZone::TailHistory);
                    b.push_literal("{");
                    if emit_bp && breakpoints_used < MAX_ANTHROPIC_BREAKPOINTS {
                        b.push_literal(&format!("\"cache_control\":{cc_lit},"));
                        breakpoints_used += 1;
                    }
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
                    TurnPartRole::UserText | TurnPartRole::AssistantText => {
                        b.set_zone(SlotZone::TailHistory);
                        if let Some((mime, binding)) = verify_and_resolve_media(&part.atom, media)?
                        {
                            let cc = if emit_bp && breakpoints_used < MAX_ANTHROPIC_BREAKPOINTS {
                                breakpoints_used += 1;
                                Some(cc_lit)
                            } else {
                                None
                            };
                            push_anthropic_media_block(
                                &mut b,
                                mime,
                                binding,
                                SlotMeta {
                                    origin: part.label.provenance,
                                    producer_ref: part.part_id.clone(),
                                    security_label: part.label.clone(),
                                },
                                cc,
                            )?;
                        } else {
                            b.push_literal("{");
                            if emit_bp && breakpoints_used < MAX_ANTHROPIC_BREAKPOINTS {
                                b.push_literal(&format!("\"cache_control\":{cc_lit},"));
                                breakpoints_used += 1;
                            }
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
                    }
                    TurnPartRole::AssistantReasoning {
                        summary_text,
                        signature,
                        opaque_payload,
                        redacted,
                        ..
                    } => {
                        b.set_zone(SlotZone::TailHistory);
                        if *redacted {
                            let data = opaque_payload.as_deref().unwrap_or_default();
                            b.push_literal("{\"data\":");
                            b.push_json_string_slot(
                                data,
                                SlotMeta {
                                    origin: part.label.provenance,
                                    producer_ref: format!("{}:redacted_thinking", part.part_id),
                                    security_label: part.label.clone(),
                                },
                            )?;
                            b.push_literal(",\"type\":\"redacted_thinking\"}");
                        } else {
                            let thinking = summary_text.as_deref().unwrap_or_default();
                            b.push_literal("{");
                            if let Some(sig) = signature {
                                b.push_literal("\"signature\":");
                                b.push_json_string_slot(
                                    sig,
                                    SlotMeta {
                                        origin: part.label.provenance,
                                        producer_ref: format!("{}:signature", part.part_id),
                                        security_label: part.label.clone(),
                                    },
                                )?;
                                b.push_literal(",");
                            }
                            b.push_literal("\"thinking\":");
                            b.push_json_string_slot(
                                thinking,
                                SlotMeta {
                                    origin: part.label.provenance,
                                    producer_ref: part.part_id.clone(),
                                    security_label: part.label.clone(),
                                },
                            )?;
                            b.push_literal(",\"type\":\"thinking\"}");
                        }
                    }
                    TurnPartRole::AssistantToolUse {
                        call_id,
                        tool_name,
                        arguments,
                    } => {
                        b.set_zone(SlotZone::TailHistory);
                        b.push_literal("{");
                        if emit_bp && breakpoints_used < MAX_ANTHROPIC_BREAKPOINTS {
                            b.push_literal(&format!("\"cache_control\":{cc_lit},"));
                            breakpoints_used += 1;
                        }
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
                        b.set_zone(SlotZone::TailHistory);
                        b.push_literal("{");
                        if emit_bp && breakpoints_used < MAX_ANTHROPIC_BREAKPOINTS {
                            b.push_literal(&format!("\"cache_control\":{cc_lit},"));
                            breakpoints_used += 1;
                        }
                        b.push_literal("\"content\":");
                        if let Some((mime, binding)) = verify_and_resolve_media(&part.atom, media)?
                        {
                            b.push_literal("[");
                            push_anthropic_media_block(
                                &mut b,
                                mime,
                                binding,
                                SlotMeta {
                                    origin: part.label.provenance,
                                    producer_ref: part.part_id.clone(),
                                    security_label: part.label.clone(),
                                },
                                None,
                            )?;
                            b.push_literal("]");
                        } else {
                            b.push_json_string_slot(
                                &part.rendered_content,
                                SlotMeta {
                                    origin: part.label.provenance,
                                    producer_ref: part.part_id.clone(),
                                    security_label: part.label.clone(),
                                },
                            )?;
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
        b.set_zone(if msg_idx == 0 && !layout.zone4_mission_memory.is_empty() {
            SlotZone::MissionMemory
        } else {
            SlotZone::TailHistory
        });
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

    b.set_zone(SlotZone::ModelOrInference);
    b.push_literal(",\"model\":");
    b.push_json_string_slot(
        &layout.target_model.model_id,
        SlotMeta {
            origin: ProvenanceOrigin::TrustedDeterministic,
            producer_ref: "target_model:model_id".into(),
            security_label: SecurityLabel::bottom(),
        },
    )?;

    if let Some(rf) = &layout.inference.response_format {
        b.push_literal(",\"output_config\":{\"format\":{\"schema\":");
        b.push_raw_json_slot(
            &rf.schema,
            SlotMeta {
                origin: ProvenanceOrigin::TrustedDeterministic,
                producer_ref: "inference:response_format:schema".into(),
                security_label: SecurityLabel::bottom(),
            },
        )?;
        b.push_literal(",\"type\":\"json_schema\"}}");
    }

    if !layout.inference.stop_sequences.is_empty() {
        b.push_literal(",\"stop_sequences\":[");
        for (i, seq) in layout.inference.stop_sequences.iter().enumerate() {
            if i > 0 {
                b.push_literal(",");
            }
            b.push_json_string_slot(
                seq,
                SlotMeta {
                    origin: ProvenanceOrigin::TrustedDeterministic,
                    producer_ref: format!("inference:stop:{i}"),
                    security_label: SecurityLabel::bottom(),
                },
            )?;
        }
        b.push_literal("]");
    }

    if layout.inference.stream {
        b.push_literal(",\"stream\":true");
    }

    b.push_literal(",\"system\":[");
    for (idx, blk) in system_blocks.iter().enumerate() {
        if idx > 0 {
            b.push_literal(",");
        }
        b.set_zone(if blk.zone == 3 {
            SlotZone::FrozenFact
        } else {
            SlotZone::SystemPolicy
        });
        b.push_literal("{");
        if sys_bp_indices.contains(&idx) && breakpoints_used < MAX_ANTHROPIC_BREAKPOINTS {
            b.push_literal(&format!("\"cache_control\":{cc_lit},"));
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

    if let Some(temp) = layout.inference.temperature_bp {
        b.push_literal(&format!(",\"temperature\":{}", format_bp_decimal(temp)));
    }

    if layout.target_model.thinking_budget > 0 {
        b.push_literal(",\"thinking\":{\"budget_tokens\":");
        b.push_literal(&layout.target_model.thinking_budget.to_string());
        b.push_literal(",\"type\":\"enabled\"}");
    }

    if layout.inference.tool_choice.is_some()
        || (layout.inference.parallel_tool_calls == Some(false)
            && !layout.zone0_tool_catalog.is_empty())
    {
        b.set_zone(SlotZone::ModelOrInference);
        let tc = layout
            .inference
            .tool_choice
            .as_ref()
            .unwrap_or(&ToolChoice::Auto);
        let disable_par =
            layout.inference.parallel_tool_calls == Some(false) && !matches!(tc, ToolChoice::None);
        b.push_literal(",\"tool_choice\":{");
        if disable_par {
            b.push_literal("\"disable_parallel_tool_use\":true,");
        }
        match tc {
            ToolChoice::Auto => b.push_literal("\"type\":\"auto\""),
            ToolChoice::Required => b.push_literal("\"type\":\"any\""),
            ToolChoice::None => b.push_literal("\"type\":\"none\""),
            ToolChoice::Named(name) => {
                b.push_literal("\"name\":");
                b.push_json_string_slot(
                    name,
                    SlotMeta {
                        origin: ProvenanceOrigin::TrustedDeterministic,
                        producer_ref: "inference:tool_choice".into(),
                        security_label: SecurityLabel::bottom(),
                    },
                )?;
                b.push_literal(",\"type\":\"tool\"");
            }
        }
        b.push_literal("}");
    }

    if !layout.zone0_tool_catalog.is_empty() {
        b.set_zone(SlotZone::ToolCatalog);
        b.push_literal(",\"tools\":[");
        let last_idx = layout.zone0_tool_catalog.len() - 1;
        for (idx, t) in layout.zone0_tool_catalog.iter().enumerate() {
            if idx > 0 {
                b.push_literal(",");
            }
            let sanitized_schema = strip_cache_control_from_schema(&t.tool.input_schema);
            b.push_literal("{");
            if idx == last_idx && breakpoints_used < MAX_ANTHROPIC_BREAKPOINTS {
                b.push_literal(&format!("\"cache_control\":{cc_lit},"));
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
                &sanitized_schema,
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

    if let Some(top_p) = layout.inference.top_p_bp {
        b.push_literal(&format!(",\"top_p\":{}", format_bp_decimal(top_p)));
    }

    b.push_literal("}");
    Ok(b.finish(
        layout.attempt_taint.clone(),
        breakpoints_used,
        layout.inference.stream,
    ))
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

fn normalize_tool_schema(schema: &serde_json::Value) -> serde_json::Value {
    let sanitized = strip_cache_control_from_schema(schema);
    if sanitized.is_object() {
        sanitized
    } else {
        serde_json::json!({
            "type": "object",
            "properties": {}
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpenAiWireMode {
    ChatCompletions,
    Responses,
}

fn openai_responses_reasoning_effort(thinking_budget: u32) -> Option<&'static str> {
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

fn push_openai_media_part(
    b: &mut WireJsonBuilder,
    mode: OpenAiWireMode,
    mime_type: &str,
    binding: &MediaSourceBinding,
    meta: SlotMeta,
) -> Result<(), L3Error> {
    let is_image = mime_type.starts_with("image/");
    match mode {
        OpenAiWireMode::ChatCompletions => match binding {
            MediaSourceBinding::InlineBytes(bytes) if is_image => {
                let data_url = format!("data:{mime_type};base64,{}", base64_encode(bytes));
                b.push_literal("{\"image_url\":{\"url\":");
                b.push_json_string_slot(&data_url, meta)?;
                b.push_literal("},\"type\":\"image_url\"}");
            }
            MediaSourceBinding::InlineBytes(bytes) => {
                b.push_literal("{\"file\":{\"file_data\":");
                b.push_base64_media_slot(bytes, meta)?;
                b.push_literal(",\"filename\":\"attachment\"},\"type\":\"file\"}");
            }
            MediaSourceBinding::ExternalUrl(url) => {
                b.push_literal("{\"image_url\":{\"url\":");
                b.push_json_string_slot(url, meta)?;
                b.push_literal("},\"type\":\"image_url\"}");
            }
            MediaSourceBinding::ProviderFileId(file_id) => {
                b.push_literal("{\"file\":{\"file_id\":");
                b.push_json_string_slot(file_id, meta)?;
                b.push_literal("},\"type\":\"file\"}");
            }
        },
        OpenAiWireMode::Responses => match binding {
            MediaSourceBinding::InlineBytes(bytes) if is_image => {
                let data_url = format!("data:{mime_type};base64,{}", base64_encode(bytes));
                b.push_literal("{\"image_url\":");
                b.push_json_string_slot(&data_url, meta)?;
                b.push_literal(",\"type\":\"input_image\"}");
            }
            MediaSourceBinding::InlineBytes(bytes) => {
                b.push_literal("{\"file_data\":");
                b.push_base64_media_slot(bytes, meta)?;
                b.push_literal(",\"filename\":\"attachment\",\"type\":\"input_file\"}");
            }
            MediaSourceBinding::ExternalUrl(url) if is_image => {
                b.push_literal("{\"image_url\":");
                b.push_json_string_slot(url, meta)?;
                b.push_literal(",\"type\":\"input_image\"}");
            }
            MediaSourceBinding::ExternalUrl(url) => {
                b.push_literal("{\"file_url\":");
                b.push_json_string_slot(url, meta)?;
                b.push_literal(",\"type\":\"input_file\"}");
            }
            MediaSourceBinding::ProviderFileId(file_id) => {
                b.push_literal("{\"file_id\":");
                b.push_json_string_slot(file_id, meta)?;
                b.push_literal(",\"type\":\"input_file\"}");
            }
        },
    }
    Ok(())
}

fn openai_tool_result_wire_content(rendered_content: &str, is_error: bool) -> String {
    if is_error {
        let v = serde_json::json!({
            "content": rendered_content,
            "is_error": true,
        });
        canonicalize_json_value(&v).unwrap_or_else(|_| rendered_content.to_string())
    } else {
        rendered_content.to_string()
    }
}

fn lower_openai_family(
    layout: &L2Layout,
    mode: OpenAiWireMode,
    media: &MediaBindingMap,
) -> Result<L3WireArtifact, L3Error> {
    if layout.target_model.output_headroom == 0 {
        return Err(L3Error::InvalidGenerationBudget(
            "OpenAI output_headroom must be > 0".into(),
        ));
    }

    let total_output_tokens = layout
        .target_model
        .output_headroom
        .checked_add(layout.target_model.thinking_budget)
        .ok_or_else(|| {
            L3Error::InvalidGenerationBudget("output_headroom + thinking_budget overflow".into())
        })?;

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

    let mut b = WireJsonBuilder::new(provider, layout.target_model.model_id.clone());
    // Emit top-level keys in alphabetical order for both modes.
    if mode == OpenAiWireMode::Responses {
        b.push_literal("{\"input\":[");
    } else {
        b.push_literal(&format!("{{\"{token_field}\":"));
        b.push_literal(&total_output_tokens.to_string());
        b.push_literal(&format!(",\"{items_field}\":["));
    }

    let mut msg_emitted = false;
    let mut conv_item_emitted = false;
    // Zones 1-3 strictly TrustedDeterministic -> "developer" role
    let system_blocks = collect_trusted_system_blocks(layout)?;
    for blk in system_blocks {
        if msg_emitted {
            b.push_literal(",");
        }
        msg_emitted = true;
        b.set_zone(if blk.zone == 3 {
            SlotZone::FrozenFact
        } else {
            SlotZone::SystemPolicy
        });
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

    // Zone 4 (untrusted / retrieved / mission / memory) -> "user" role (NEVER "developer")
    b.set_zone(SlotZone::MissionMemory);
    for d in &layout.zone4_mission_memory {
        if msg_emitted {
            b.push_literal(",");
        }
        msg_emitted = true;
        conv_item_emitted = true;
        if let Some((mime, binding)) = verify_and_resolve_media(&d.atom, media)? {
            b.push_literal("{\"content\":[");
            push_openai_media_part(
                &mut b,
                mode,
                mime,
                binding,
                SlotMeta {
                    origin: d.label.provenance,
                    producer_ref: d.unit_id.clone(),
                    security_label: d.label.clone(),
                },
            )?;
            b.push_literal("],\"role\":\"user\"}");
        } else {
            b.push_literal("{\"content\":");
            b.push_json_string_slot(
                &d.escaped_xml,
                SlotMeta {
                    origin: d.label.provenance,
                    producer_ref: d.unit_id.clone(),
                    security_label: d.label.clone(),
                },
            )?;
            b.push_literal(",\"role\":\"user\"}");
        }
    }

    // Zone 5 chronological entries
    b.set_zone(SlotZone::TailHistory);
    for entry in &layout.zone5_history_and_deltas.entries {
        match entry {
            TailEntry::Turn(turn) => {
                let mut idx = 0;
                while idx < turn.parts.len() {
                    let part = &turn.parts[idx];
                    match &part.role {
                        TurnPartRole::UserText => {
                            if msg_emitted {
                                b.push_literal(",");
                            }
                            msg_emitted = true;
                            conv_item_emitted = true;
                            if let Some((mime, binding)) =
                                verify_and_resolve_media(&part.atom, media)?
                            {
                                b.push_literal("{\"content\":[");
                                push_openai_media_part(
                                    &mut b,
                                    mode,
                                    mime,
                                    binding,
                                    SlotMeta {
                                        origin: part.label.provenance,
                                        producer_ref: part.part_id.clone(),
                                        security_label: part.label.clone(),
                                    },
                                )?;
                                b.push_literal("],\"role\":\"user\"}");
                            } else {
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
                            }
                            idx += 1;
                        }
                        TurnPartRole::AssistantText => {
                            let next_non_ignored = (idx + 1..turn.parts.len()).find(|&k| {
                                !matches!(
                                    turn.parts[k].role,
                                    TurnPartRole::AssistantReasoning { .. }
                                )
                            });
                            if mode == OpenAiWireMode::ChatCompletions
                                && next_non_ignored.is_some_and(|k| {
                                    matches!(
                                        turn.parts[k].role,
                                        TurnPartRole::AssistantToolUse { .. }
                                    )
                                })
                            {
                                // Coalesce AssistantText + following AssistantToolUse(s) (skipping
                                // ignored AssistantReasoning parts) into a single Chat Completions
                                // assistant message with both `content` and `tool_calls`.
                                if msg_emitted {
                                    b.push_literal(",");
                                }
                                msg_emitted = true;
                                conv_item_emitted = true;
                                b.push_literal("{\"content\":");
                                b.push_json_string_slot(
                                    &part.rendered_content,
                                    SlotMeta {
                                        origin: part.label.provenance,
                                        producer_ref: part.part_id.clone(),
                                        security_label: part.label.clone(),
                                    },
                                )?;
                                b.push_literal(",\"role\":\"assistant\",\"tool_calls\":[");
                                idx += 1;
                                let mut first_tc = true;
                                while idx < turn.parts.len() {
                                    if matches!(
                                        turn.parts[idx].role,
                                        TurnPartRole::AssistantReasoning { .. }
                                    ) {
                                        idx += 1;
                                        continue;
                                    }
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
                            } else {
                                if msg_emitted {
                                    b.push_literal(",");
                                }
                                msg_emitted = true;
                                conv_item_emitted = true;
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
                        }
                        TurnPartRole::AssistantReasoning {
                            provider_origin,
                            summary_text,
                            signature,
                            opaque_payload,
                            redacted,
                        } => {
                            if mode == OpenAiWireMode::Responses
                                && *provider_origin == ProviderTarget::OpenAiResponses
                                && !*redacted
                                && (opaque_payload.is_some() || summary_text.is_some())
                            {
                                if msg_emitted {
                                    b.push_literal(",");
                                }
                                msg_emitted = true;
                                conv_item_emitted = true;
                                b.push_literal("{");
                                if let Some(enc) = opaque_payload {
                                    b.push_literal("\"encrypted_content\":");
                                    b.push_json_string_slot(
                                        enc,
                                        SlotMeta {
                                            origin: part.label.provenance,
                                            producer_ref: format!(
                                                "{}:encrypted_content",
                                                part.part_id
                                            ),
                                            security_label: part.label.clone(),
                                        },
                                    )?;
                                    b.push_literal(",");
                                }
                                if let Some(rid) = signature {
                                    b.push_literal("\"id\":");
                                    b.push_json_string_slot(
                                        rid,
                                        SlotMeta {
                                            origin: part.label.provenance,
                                            producer_ref: format!("{}:reasoning_id", part.part_id),
                                            security_label: part.label.clone(),
                                        },
                                    )?;
                                    b.push_literal(",");
                                }
                                b.push_literal("\"summary\":[");
                                if let Some(sum) = summary_text {
                                    b.push_literal("{\"text\":");
                                    b.push_json_string_slot(
                                        sum,
                                        SlotMeta {
                                            origin: part.label.provenance,
                                            producer_ref: part.part_id.clone(),
                                            security_label: part.label.clone(),
                                        },
                                    )?;
                                    b.push_literal(",\"type\":\"summary_text\"}");
                                }
                                b.push_literal("],\"type\":\"reasoning\"}");
                            }
                            idx += 1;
                        }
                        TurnPartRole::AssistantToolUse {
                            call_id,
                            tool_name,
                            arguments,
                        } => {
                            if msg_emitted {
                                b.push_literal(",");
                            }
                            msg_emitted = true;
                            conv_item_emitted = true;
                            match mode {
                                OpenAiWireMode::ChatCompletions => {
                                    b.push_literal("{\"role\":\"assistant\",\"tool_calls\":[");
                                    let mut first_tc = true;
                                    while idx < turn.parts.len() {
                                        if matches!(
                                            turn.parts[idx].role,
                                            TurnPartRole::AssistantReasoning { .. }
                                        ) {
                                            idx += 1;
                                            continue;
                                        }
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
                            }
                        }
                        TurnPartRole::ToolResult {
                            call_id, is_error, ..
                        } => {
                            if msg_emitted {
                                b.push_literal(",");
                            }
                            msg_emitted = true;
                            conv_item_emitted = true;
                            let wire_text =
                                openai_tool_result_wire_content(&part.rendered_content, *is_error);
                            match mode {
                                OpenAiWireMode::ChatCompletions => {
                                    b.push_literal("{\"content\":");
                                    b.push_json_string_slot(
                                        &wire_text,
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
                                    b.push_json_string_slot(
                                        &wire_text,
                                        SlotMeta {
                                            origin: part.label.provenance,
                                            producer_ref: part.part_id.clone(),
                                            security_label: part.label.clone(),
                                        },
                                    )?;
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
                conv_item_emitted = true;
                b.push_literal("{\"content\":");
                b.push_json_string_slot(
                    &delta.rendered_content,
                    SlotMeta {
                        origin: delta.label.provenance,
                        producer_ref: delta.delta_id.clone(),
                        security_label: delta.label.clone(),
                    },
                )?;
                b.push_literal(",\"role\":\"user\"}");
            }
        }
    }

    if !conv_item_emitted {
        return Err(L3Error::EmptyConversation);
    }

    b.push_literal("]");
    if mode == OpenAiWireMode::Responses {
        b.push_literal(",\"max_output_tokens\":");
        b.push_literal(&total_output_tokens.to_string());
    }

    b.set_zone(SlotZone::ModelOrInference);
    b.push_literal(",\"model\":");
    b.push_json_string_slot(
        &layout.target_model.model_id,
        SlotMeta {
            origin: ProvenanceOrigin::TrustedDeterministic,
            producer_ref: "target_model:model_id".into(),
            security_label: SecurityLabel::bottom(),
        },
    )?;

    if let Some(par) = layout.inference.parallel_tool_calls {
        b.push_literal(if par {
            ",\"parallel_tool_calls\":true"
        } else {
            ",\"parallel_tool_calls\":false"
        });
    }

    let short_tenant = &layout.zone1_tenant_header.tenant_hash
        [..16.min(layout.zone1_tenant_header.tenant_hash.len())];
    let model_hash = sha256_hex(layout.target_model.model_id.as_bytes());
    let short_model = &model_hash[..12.min(model_hash.len())];
    let z0_to_3_digest = match layout.inference.openai_cache_scope {
        OpenAiCacheScope::Zones0To4 => None,
        OpenAiCacheScope::Zones0To3Shared => {
            let v = serde_json::json!({
                "z0": &layout.zone0_tool_catalog,
                "z1_hdr": &layout.zone1_tenant_header,
                "z1_pol": &layout.zone1_tenant_policy,
                "z2": &layout.zone2_role_playbook,
                "z3": &layout.zone3_frozen_facts,
            });
            let canon = canonicalize_json_value(&v)
                .map_err(|e| L3Error::SerializationError(e.to_string()))?;
            Some(sha256_hex(canon.as_bytes()))
        }
    };
    let prefix_source = z0_to_3_digest
        .as_deref()
        .unwrap_or(layout.frozen_prefix_digest.as_str());
    let short_digest = &prefix_source[..16.min(prefix_source.len())];
    // Guaranteed <= 51 chars (well under OpenAI's 64-character prompt_cache_key limit).
    let cache_key = format!("th:{short_tenant}:m:{short_model}:p:{short_digest}");
    b.set_zone(SlotZone::ModelOrInference);
    b.push_literal(",\"prompt_cache_key\":");
    b.push_json_string_slot(
        &cache_key,
        SlotMeta {
            origin: ProvenanceOrigin::TrustedDeterministic,
            producer_ref: "openai:prompt_cache_key".into(),
            security_label: SecurityLabel::bottom(),
        },
    )?;

    match layout.inference.openai_cache_retention {
        OpenAiCacheRetention::Default => {}
        OpenAiCacheRetention::InMemory => {
            b.push_literal(",\"prompt_cache_retention\":\"in_memory\"")
        }
        OpenAiCacheRetention::Hours24 => b.push_literal(",\"prompt_cache_retention\":\"24h\""),
    }

    if mode == OpenAiWireMode::Responses {
        if let Some(effort) = openai_responses_reasoning_effort(layout.target_model.thinking_budget)
        {
            b.push_literal(&format!(",\"reasoning\":{{\"effort\":\"{effort}\"}}"));
        }
    } else if let Some(effort) =
        openai_responses_reasoning_effort(layout.target_model.thinking_budget)
    {
        b.push_literal(&format!(",\"reasoning_effort\":\"{effort}\""));
    }

    if mode == OpenAiWireMode::ChatCompletions {
        if let Some(rf) = &layout.inference.response_format {
            b.push_literal(",\"response_format\":{\"json_schema\":{");
            if let Some(desc) = &rf.description {
                b.push_literal("\"description\":");
                b.push_json_string_slot(
                    desc,
                    SlotMeta {
                        origin: ProvenanceOrigin::TrustedDeterministic,
                        producer_ref: "inference:response_format:description".into(),
                        security_label: SecurityLabel::bottom(),
                    },
                )?;
                b.push_literal(",");
            }
            b.push_literal("\"name\":");
            b.push_json_string_slot(
                &rf.name,
                SlotMeta {
                    origin: ProvenanceOrigin::TrustedDeterministic,
                    producer_ref: "inference:response_format:name".into(),
                    security_label: SecurityLabel::bottom(),
                },
            )?;
            b.push_literal(",\"schema\":");
            b.push_raw_json_slot(
                &rf.schema,
                SlotMeta {
                    origin: ProvenanceOrigin::TrustedDeterministic,
                    producer_ref: "inference:response_format:schema".into(),
                    security_label: SecurityLabel::bottom(),
                },
            )?;
            b.push_literal(if rf.strict {
                ",\"strict\":true"
            } else {
                ",\"strict\":false"
            });
            b.push_literal("},\"type\":\"json_schema\"}");
        }
        if !layout.inference.stop_sequences.is_empty() {
            b.push_literal(",\"stop\":[");
            for (i, seq) in layout.inference.stop_sequences.iter().enumerate() {
                if i > 0 {
                    b.push_literal(",");
                }
                b.push_json_string_slot(
                    seq,
                    SlotMeta {
                        origin: ProvenanceOrigin::TrustedDeterministic,
                        producer_ref: format!("inference:stop:{i}"),
                        security_label: SecurityLabel::bottom(),
                    },
                )?;
            }
            b.push_literal("]");
        }
    }

    if mode == OpenAiWireMode::Responses {
        b.push_literal(if layout.inference.store_response {
            ",\"store\":true"
        } else {
            ",\"store\":false"
        });
    }

    if layout.inference.stream {
        b.push_literal(",\"stream\":true");
    }

    if let Some(temp) = layout.inference.temperature_bp {
        b.push_literal(&format!(",\"temperature\":{}", format_bp_decimal(temp)));
    }

    if mode == OpenAiWireMode::Responses {
        if let Some(rf) = &layout.inference.response_format {
            b.push_literal(",\"text\":{\"format\":{");
            if let Some(desc) = &rf.description {
                b.push_literal("\"description\":");
                b.push_json_string_slot(
                    desc,
                    SlotMeta {
                        origin: ProvenanceOrigin::TrustedDeterministic,
                        producer_ref: "inference:response_format:description".into(),
                        security_label: SecurityLabel::bottom(),
                    },
                )?;
                b.push_literal(",");
            }
            b.push_literal("\"name\":");
            b.push_json_string_slot(
                &rf.name,
                SlotMeta {
                    origin: ProvenanceOrigin::TrustedDeterministic,
                    producer_ref: "inference:response_format:name".into(),
                    security_label: SecurityLabel::bottom(),
                },
            )?;
            b.push_literal(",\"schema\":");
            b.push_raw_json_slot(
                &rf.schema,
                SlotMeta {
                    origin: ProvenanceOrigin::TrustedDeterministic,
                    producer_ref: "inference:response_format:schema".into(),
                    security_label: SecurityLabel::bottom(),
                },
            )?;
            b.push_literal(if rf.strict {
                ",\"strict\":true"
            } else {
                ",\"strict\":false"
            });
            b.push_literal(",\"type\":\"json_schema\"}}");
        }
    }

    if let Some(tc) = &layout.inference.tool_choice {
        b.push_literal(",\"tool_choice\":");
        match tc {
            ToolChoice::Auto => b.push_literal("\"auto\""),
            ToolChoice::Required => b.push_literal("\"required\""),
            ToolChoice::None => b.push_literal("\"none\""),
            ToolChoice::Named(name) => match mode {
                OpenAiWireMode::ChatCompletions => {
                    b.push_literal("{\"function\":{\"name\":");
                    b.push_json_string_slot(
                        name,
                        SlotMeta {
                            origin: ProvenanceOrigin::TrustedDeterministic,
                            producer_ref: "inference:tool_choice".into(),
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
                            producer_ref: "inference:tool_choice".into(),
                            security_label: SecurityLabel::bottom(),
                        },
                    )?;
                    b.push_literal(",\"type\":\"function\"}");
                }
            },
        }
    }

    if !layout.zone0_tool_catalog.is_empty() {
        b.set_zone(SlotZone::ToolCatalog);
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
            let sanitized_schema = normalize_tool_schema(&t.tool.input_schema);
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

    if let Some(top_p) = layout.inference.top_p_bp {
        b.push_literal(&format!(",\"top_p\":{}", format_bp_decimal(top_p)));
    }

    b.push_literal("}");
    Ok(b.finish(layout.attempt_taint.clone(), 1, layout.inference.stream))
}

fn push_gemini_media_part(
    b: &mut WireJsonBuilder,
    mime_type: &str,
    binding: &MediaSourceBinding,
    meta: SlotMeta,
) -> Result<(), L3Error> {
    match binding {
        MediaSourceBinding::InlineBytes(bytes) => {
            b.push_literal("{\"inlineData\":{\"data\":");
            b.push_base64_media_slot(bytes, meta)?;
            b.push_literal(",\"mimeType\":");
            b.push_json_string_slot(
                mime_type,
                SlotMeta {
                    origin: ProvenanceOrigin::TrustedDeterministic,
                    producer_ref: "media:mime_type".into(),
                    security_label: SecurityLabel::bottom(),
                },
            )?;
            b.push_literal("}}");
        }
        MediaSourceBinding::ExternalUrl(uri) | MediaSourceBinding::ProviderFileId(uri) => {
            b.push_literal("{\"fileData\":{\"fileUri\":");
            b.push_json_string_slot(uri, meta)?;
            b.push_literal(",\"mimeType\":");
            b.push_json_string_slot(
                mime_type,
                SlotMeta {
                    origin: ProvenanceOrigin::TrustedDeterministic,
                    producer_ref: "media:mime_type".into(),
                    security_label: SecurityLabel::bottom(),
                },
            )?;
            b.push_literal("}}");
        }
    }
    Ok(())
}

fn lower_gemini(layout: &L2Layout, media: &MediaBindingMap) -> Result<L3WireArtifact, L3Error> {
    lower_gemini_internal(layout, media, None)
}

fn lower_gemini_internal(
    layout: &L2Layout,
    media: &MediaBindingMap,
    cached_content_name: Option<&str>,
) -> Result<L3WireArtifact, L3Error> {
    if layout.target_model.output_headroom == 0 {
        return Err(L3Error::InvalidGenerationBudget(
            "Gemini output_headroom must be > 0".into(),
        ));
    }
    let max_output_tokens = layout
        .target_model
        .output_headroom
        .checked_add(layout.target_model.thinking_budget)
        .ok_or_else(|| {
            L3Error::InvalidGenerationBudget("output_headroom + thinking_budget overflow".into())
        })?;

    let mut b = WireJsonBuilder::new(ProviderTarget::Gemini, layout.target_model.model_id.clone());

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
    for entry in &layout.zone5_history_and_deltas.entries {
        match entry {
            TailEntry::Turn(turn) => {
                for part in &turn.parts {
                    if let TurnPartRole::AssistantReasoning {
                        provider_origin,
                        summary_text,
                        signature,
                        redacted,
                        ..
                    } = &part.role
                    {
                        if *provider_origin != ProviderTarget::Gemini
                            || *redacted
                            || (summary_text.is_none() && signature.is_none())
                        {
                            continue;
                        }
                    }
                    let role = match &part.role {
                        TurnPartRole::UserText | TurnPartRole::ToolResult { .. } => "user",
                        TurnPartRole::AssistantText
                        | TurnPartRole::AssistantReasoning { .. }
                        | TurnPartRole::AssistantToolUse { .. } => "model",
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
                    },
                );
            }
        }
    }

    if grouped_contents.is_empty() {
        return Err(L3Error::EmptyConversation);
    }
    if let Some((first_role, _)) = grouped_contents.first() {
        if *first_role != "user" {
            return Err(L3Error::InvalidWireMessageOrder(
                "Gemini contents[0].role must be 'user'".into(),
            ));
        }
    }

    fn flush_pending_thought_sig(
        b: &mut WireJsonBuilder,
        pending: &mut Option<(&str, &LoweredTurnPart)>,
        emitted_part: &mut bool,
    ) -> Result<(), L3Error> {
        if let Some((sig, sig_part)) = pending.take() {
            if *emitted_part {
                b.push_literal(",");
            }
            *emitted_part = true;
            b.set_zone(SlotZone::TailHistory);
            b.push_literal("{\"text\":\"\",\"thought\":true,\"thoughtSignature\":");
            b.push_json_string_slot(
                sig,
                SlotMeta {
                    origin: sig_part.label.provenance,
                    producer_ref: format!("{}:thought_signature", sig_part.part_id),
                    security_label: sig_part.label.clone(),
                },
            )?;
            b.push_literal("}");
        }
        Ok(())
    }

    b.push_literal("{");
    if let Some(cc_name) = cached_content_name {
        b.set_zone(SlotZone::ModelOrInference);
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
        let mut pending_thought_sig: Option<(&str, &LoweredTurnPart)> = None;
        let mut emitted_part = false;
        for item in parts {
            if let UserOrTurnPart::TurnPart(part) = item {
                if let TurnPartRole::AssistantReasoning {
                    summary_text: None,
                    signature: Some(sig),
                    ..
                } = &part.role
                {
                    flush_pending_thought_sig(&mut b, &mut pending_thought_sig, &mut emitted_part)?;
                    pending_thought_sig = Some((sig.as_str(), part));
                    continue;
                }
            }
            let will_attach_sig = matches!(
                item,
                UserOrTurnPart::TurnPart(part)
                    if matches!(part.role, TurnPartRole::AssistantToolUse { .. })
                        || (matches!(part.role, TurnPartRole::UserText | TurnPartRole::AssistantText)
                            && verify_and_resolve_media(&part.atom, media)?.is_none())
            );
            if !will_attach_sig {
                flush_pending_thought_sig(&mut b, &mut pending_thought_sig, &mut emitted_part)?;
            }
            if emitted_part {
                b.push_literal(",");
            }
            emitted_part = true;
            match item {
                UserOrTurnPart::Zone4Data {
                    unit_id,
                    text,
                    label,
                    atom,
                } => {
                    b.set_zone(SlotZone::MissionMemory);
                    if let Some((mime, binding)) = verify_and_resolve_media(atom, media)? {
                        push_gemini_media_part(
                            &mut b,
                            mime,
                            binding,
                            SlotMeta {
                                origin: label.provenance,
                                producer_ref: (*unit_id).to_string(),
                                security_label: (*label).clone(),
                            },
                        )?;
                    } else {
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
                }
                UserOrTurnPart::Delta {
                    delta_id,
                    text,
                    label,
                } => {
                    b.set_zone(SlotZone::TailHistory);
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
                UserOrTurnPart::TurnPart(part) => {
                    b.set_zone(SlotZone::TailHistory);
                    match &part.role {
                        TurnPartRole::UserText | TurnPartRole::AssistantText => {
                            if let Some((mime, binding)) =
                                verify_and_resolve_media(&part.atom, media)?
                            {
                                push_gemini_media_part(
                                    &mut b,
                                    mime,
                                    binding,
                                    SlotMeta {
                                        origin: part.label.provenance,
                                        producer_ref: part.part_id.clone(),
                                        security_label: part.label.clone(),
                                    },
                                )?;
                            } else {
                                b.push_literal("{\"text\":");
                                b.push_json_string_slot(
                                    &part.rendered_content,
                                    SlotMeta {
                                        origin: part.label.provenance,
                                        producer_ref: part.part_id.clone(),
                                        security_label: part.label.clone(),
                                    },
                                )?;
                                if let Some((sig, sig_part)) = pending_thought_sig.take() {
                                    b.push_literal(",\"thoughtSignature\":");
                                    b.push_json_string_slot(
                                        sig,
                                        SlotMeta {
                                            origin: sig_part.label.provenance,
                                            producer_ref: format!(
                                                "{}:thought_signature",
                                                sig_part.part_id
                                            ),
                                            security_label: sig_part.label.clone(),
                                        },
                                    )?;
                                }
                                b.push_literal("}");
                            }
                        }
                        TurnPartRole::AssistantReasoning {
                            summary_text,
                            signature,
                            ..
                        } => {
                            b.push_literal("{\"text\":");
                            b.push_json_string_slot(
                                summary_text.as_deref().unwrap_or_default(),
                                SlotMeta {
                                    origin: part.label.provenance,
                                    producer_ref: part.part_id.clone(),
                                    security_label: part.label.clone(),
                                },
                            )?;
                            b.push_literal(",\"thought\":true");
                            if let Some(sig) = signature {
                                b.push_literal(",\"thoughtSignature\":");
                                b.push_json_string_slot(
                                    sig,
                                    SlotMeta {
                                        origin: part.label.provenance,
                                        producer_ref: format!("{}:thought_signature", part.part_id),
                                        security_label: part.label.clone(),
                                    },
                                )?;
                            }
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
                            b.push_literal(",\"id\":");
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
                            b.push_literal("}");
                            if let Some((sig, sig_part)) = pending_thought_sig.take() {
                                b.push_literal(",\"thoughtSignature\":");
                                b.push_json_string_slot(
                                    sig,
                                    SlotMeta {
                                        origin: sig_part.label.provenance,
                                        producer_ref: format!(
                                            "{}:thought_signature",
                                            sig_part.part_id
                                        ),
                                        security_label: sig_part.label.clone(),
                                    },
                                )?;
                            }
                            b.push_literal("}");
                        }
                        TurnPartRole::ToolResult {
                            call_id,
                            tool_name,
                            is_error,
                        } => {
                            b.push_literal("{\"functionResponse\":{\"id\":");
                            b.push_json_string_slot(
                                call_id,
                                SlotMeta {
                                    origin: part.label.provenance,
                                    producer_ref: format!("{}:tool_use_id", part.part_id),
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
            }
        }
        flush_pending_thought_sig(&mut b, &mut pending_thought_sig, &mut emitted_part)?;
        b.push_literal("],\"role\":");
        b.set_zone(if c_idx == 0 && !layout.zone4_mission_memory.is_empty() {
            SlotZone::MissionMemory
        } else {
            SlotZone::TailHistory
        });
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

    b.set_zone(SlotZone::ModelOrInference);
    b.push_literal(",\"generationConfig\":{\"maxOutputTokens\":");
    b.push_literal(&max_output_tokens.to_string());
    if let Some(rf) = &layout.inference.response_format {
        b.push_literal(",\"responseJsonSchema\":");
        b.push_raw_json_slot(
            &rf.schema,
            SlotMeta {
                origin: ProvenanceOrigin::TrustedDeterministic,
                producer_ref: "inference:response_format:schema".into(),
                security_label: SecurityLabel::bottom(),
            },
        )?;
        b.push_literal(",\"responseMimeType\":\"application/json\"");
    }
    if !layout.inference.stop_sequences.is_empty() {
        b.push_literal(",\"stopSequences\":[");
        for (i, seq) in layout.inference.stop_sequences.iter().enumerate() {
            if i > 0 {
                b.push_literal(",");
            }
            b.push_json_string_slot(
                seq,
                SlotMeta {
                    origin: ProvenanceOrigin::TrustedDeterministic,
                    producer_ref: format!("inference:stop:{i}"),
                    security_label: SecurityLabel::bottom(),
                },
            )?;
        }
        b.push_literal("]");
    }
    if let Some(temp) = layout.inference.temperature_bp {
        b.push_literal(&format!(",\"temperature\":{}", format_bp_decimal(temp)));
    }
    if layout.target_model.thinking_budget > 0 {
        b.push_literal(",\"thinkingConfig\":{\"thinkingBudget\":");
        b.push_literal(&layout.target_model.thinking_budget.to_string());
        b.push_literal("}");
    }
    if let Some(top_p) = layout.inference.top_p_bp {
        b.push_literal(&format!(",\"topP\":{}", format_bp_decimal(top_p)));
    }
    b.push_literal("}");

    if cached_content_name.is_none() {
        let system_blocks = collect_trusted_system_blocks(layout)?;
        b.push_literal(",\"systemInstruction\":{\"parts\":[");
        for (idx, blk) in system_blocks.iter().enumerate() {
            if idx > 0 {
                b.push_literal(",");
            }
            b.set_zone(if blk.zone == 3 {
                SlotZone::FrozenFact
            } else {
                SlotZone::SystemPolicy
            });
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
    }

    if let Some(tc) = &layout.inference.tool_choice {
        b.set_zone(SlotZone::ModelOrInference);
        b.push_literal(",\"toolConfig\":{\"functionCallingConfig\":{");
        match tc {
            ToolChoice::Auto => b.push_literal("\"mode\":\"AUTO\""),
            ToolChoice::Required => b.push_literal("\"mode\":\"ANY\""),
            ToolChoice::None => b.push_literal("\"mode\":\"NONE\""),
            ToolChoice::Named(name) => {
                b.push_literal("\"allowedFunctionNames\":[");
                b.push_json_string_slot(
                    name,
                    SlotMeta {
                        origin: ProvenanceOrigin::TrustedDeterministic,
                        producer_ref: "inference:tool_choice".into(),
                        security_label: SecurityLabel::bottom(),
                    },
                )?;
                b.push_literal("],\"mode\":\"ANY\"");
            }
        }
        b.push_literal("}}");
    }

    if cached_content_name.is_none() && !layout.zone0_tool_catalog.is_empty() {
        b.set_zone(SlotZone::ToolCatalog);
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
            b.push_literal(",\"parametersJsonSchema\":");
            let sanitized_schema = normalize_tool_schema(&t.tool.input_schema);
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

    b.push_literal("}");
    Ok(b.finish(
        layout.attempt_taint.clone(),
        usize::from(cached_content_name.is_some()),
        layout.inference.stream,
    ))
}

/// Lowers `L2Layout` into a Gemini explicit-caching split pair:
/// - `create_cached_content`: `cachedContents` payload holding Zones 0-3 (`systemInstruction` + `tools`).
/// - `generate_content_suffix`: `GenerateContent` payload referencing `cachedContent` and carrying Zones 4-5.
///
/// Both artifacts retain byte-exact invertible `EnvelopeTemplate`s.
pub fn compile_l2_to_gemini_cached_split(
    layout: &L2Layout,
    cached_content_name: &str,
    ttl_seconds: Option<u32>,
) -> Result<GeminiCachedSplitArtifact, L3Error> {
    if layout.target_model.provider != ProviderTarget::Gemini {
        return Err(L3Error::ValidationFailed(
            "compile_l2_to_gemini_cached_split requires ProviderTarget::Gemini".into(),
        ));
    }
    if layout.zone4_mission_memory.is_empty() && layout.zone5_history_and_deltas.entries.is_empty()
    {
        return Err(L3Error::EmptyConversation);
    }
    let media = MediaBindingMap::new();
    let system_blocks = collect_trusted_system_blocks(layout)?;
    let mut b = WireJsonBuilder::new(ProviderTarget::Gemini, layout.target_model.model_id.clone());
    b.set_zone(SlotZone::ModelOrInference);
    b.push_literal("{\"model\":");
    b.push_json_string_slot(
        &layout.target_model.model_id,
        SlotMeta {
            origin: ProvenanceOrigin::TrustedDeterministic,
            producer_ref: "target_model:model_id".into(),
            security_label: SecurityLabel::bottom(),
        },
    )?;
    b.push_literal(",\"systemInstruction\":{\"parts\":[");
    for (idx, blk) in system_blocks.iter().enumerate() {
        if idx > 0 {
            b.push_literal(",");
        }
        b.set_zone(if blk.zone == 3 {
            SlotZone::FrozenFact
        } else {
            SlotZone::SystemPolicy
        });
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
        b.set_zone(SlotZone::ToolCatalog);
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
            b.push_literal(",\"parametersJsonSchema\":");
            let sanitized = normalize_tool_schema(&t.tool.input_schema);
            b.push_raw_json_slot(
                &sanitized,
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
    if let Some(secs) = ttl_seconds {
        b.push_literal(&format!(",\"ttl\":\"{secs}s\""));
    }
    b.push_literal("}");

    let create_cached_content = b.finish(SecurityLabel::bottom(), 1, false);
    let cached_prefix_digest = create_cached_content.whole_request_digest.clone();
    let generate_content_suffix = lower_gemini_internal(layout, &media, Some(cached_content_name))?;

    Ok(GeminiCachedSplitArtifact {
        create_cached_content,
        generate_content_suffix,
        cached_prefix_digest,
    })
}

/// Pure invertible wire materializer shared between Compiler, Model Gateway, and Verifier.
/// Rebuilds exact provider wire bytes from an `EnvelopeTemplate` and decoded segment payloads,
/// enforcing `slot_index` and `expected_decoded_digest` on every slot.
///
/// # Examples
///
/// ```rust
/// use ctx_ir::l0::{sha256_hex, ProvenanceOrigin, ProviderTarget, SecurityLabel};
/// use ctx_ir::l3::{lift_envelope, materialize, EnvelopeSlot, EnvelopeTemplate, SlotEncoding, SlotZone};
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
///         zone: SlotZone::TailHistory,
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
            SlotEncoding::Base64Media => {
                let b64 = base64_encode(raw);
                let encoded = serde_json::to_vec(&b64)
                    .map_err(|e| L3Error::SerializationError(e.to_string()))?;
                out.extend_from_slice(&encoded);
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
            SlotEncoding::Base64Media => {
                let token_len = scan_json_string_token_len(&wire_body[cursor..])?;
                let token_slice = &wire_body[cursor..cursor + token_len];
                let b64_str: String = serde_json::from_slice(token_slice).map_err(|e| {
                    L3Error::InvalidJsonSegment {
                        slot_index: idx,
                        detail: e.to_string(),
                    }
                })?;
                let raw_media = base64_decode(&b64_str)
                    .map_err(|_| L3Error::InvalidBase64Segment { slot_index: idx })?;
                (cursor + token_len, raw_media)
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
            zone: slot.zone,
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
                let budget = thinking
                    .get("budget_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let max_tokens = obj.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                if max_tokens <= budget {
                    return Err(L3Error::InvalidGenerationBudget(format!(
                        "Anthropic max_tokens ({max_tokens}) must exceed thinking.budget_tokens ({budget})"
                    )));
                }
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
            if !obj.contains_key("model")
                || !obj.contains_key(items_key)
                || !obj.contains_key("prompt_cache_key")
            {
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
            if provider == ProviderTarget::OpenAI && !obj.contains_key("max_completion_tokens") {
                return Err(L3Error::ValidationFailed(
                    "OpenAI Chat Completions payload missing `max_completion_tokens`".into(),
                ));
            }
            if let Some(key) = obj.get("prompt_cache_key").and_then(|v| v.as_str()) {
                if key.len() > 64 {
                    return Err(L3Error::ValidationFailed(format!(
                        "OpenAI prompt_cache_key length ({}) exceeds 64-character limit",
                        key.len()
                    )));
                }
            }
            if reported_breakpoints != 1 {
                return Err(L3Error::ValidationFailed(format!(
                    "OpenAI cache_breakpoints_used ({reported_breakpoints}) must be 1"
                )));
            }
            if obj
                .get(items_key)
                .and_then(|v| v.as_array())
                .map_or(true, Vec::is_empty)
            {
                return Err(L3Error::EmptyConversation);
            }
            if let Some(tools_val) = obj.get("tools") {
                let tools = tools_val.as_array().ok_or_else(|| {
                    L3Error::ValidationFailed("OpenAI `tools` must be an array".into())
                })?;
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
                    if !fn_obj
                        .get("parameters")
                        .is_some_and(serde_json::Value::is_object)
                    {
                        return Err(L3Error::ValidationFailed(
                            "OpenAI function tool must have an object `parameters` schema".into(),
                        ));
                    }
                }
            }
        }
        ProviderTarget::Gemini => {
            let has_cache_ref = obj.contains_key("cachedContent");
            let is_create_cache = obj.contains_key("model")
                && obj.contains_key("systemInstruction")
                && !obj.contains_key("contents")
                && !obj.contains_key("generationConfig");
            if is_create_cache {
                if reported_breakpoints != 1 {
                    return Err(L3Error::ValidationFailed(format!(
                        "Gemini create_cached_content cache_breakpoints_used ({reported_breakpoints}) != 1"
                    )));
                }
            } else {
                if !has_cache_ref && !obj.contains_key("systemInstruction") {
                    return Err(L3Error::ValidationFailed(
                        "Gemini GenerateContent payload missing `systemInstruction` or `cachedContent`"
                            .into(),
                    ));
                }
                if !obj.contains_key("contents") || !obj.contains_key("generationConfig") {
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
                let expected_bp = usize::from(has_cache_ref);
                if reported_breakpoints != expected_bp {
                    return Err(L3Error::ValidationFailed(format!(
                        "Gemini cache_breakpoints_used ({reported_breakpoints}) != expected ({expected_bp})"
                    )));
                }
            }
            if let Some(serde_json::Value::Array(tools)) = obj.get("tools") {
                for group in tools {
                    if let Some(serde_json::Value::Array(decls)) = group.get("functionDeclarations")
                    {
                        for decl in decls {
                            if !decl
                                .get("parametersJsonSchema")
                                .or_else(|| decl.get("parameters"))
                                .is_some_and(serde_json::Value::is_object)
                            {
                                return Err(L3Error::ValidationFailed(
                                    "Gemini functionDeclaration missing object schema".into(),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l0::{
        AttemptPolicy, AuthorityTier, BudgetWeights, ConsumerProfile, ContentAtom, DisclosureScope,
        EncryptionScope, FactBlock, FactStatus, InferenceConfig, L0ContextInput, OptionalZone,
        PriorityTier, RequiredReason, Retention, RiskTier, SourceUnit, TargetModelSpec,
        ToolDefinition, ToolSideEffect, TurnGroup, TurnPartNode,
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
                    ProviderTarget::Anthropic => "claude-sonnet-5-5".into(),
                    ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses => {
                        "gpt-6.2-sol".into()
                    }
                    ProviderTarget::Gemini => "gemini-4-neon".into(),
                },
                context_window: 128_000,
                requested_budget: Some(64_000),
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
            inference: InferenceConfig::default(),
            budget_weights: BudgetWeights::default(),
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
                        side_effect: ToolSideEffect::ReadOnly,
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
        assert_eq!(parsed["max_output_tokens"], 5120);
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
}
