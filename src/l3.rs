//! L3: Provider wire lowering (Anthropic, OpenAI Chat Completions, OpenAI Responses,
//! Gemini) paired with an invertible `EnvelopeTemplate` lens (`materialize()`,
//! `lift_envelope()`) and translation validation.

use crate::l0::{sha256_hex, ProvenanceOrigin, ProviderTarget, SecurityLabel};
use crate::l1::MeasureOracle;
use crate::l2::L2Layout;
use crate::providers::{self, wire::conversation_is_empty};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Encoding strategy for a dynamic slot inside `EnvelopeTemplate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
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
    #[serde(with = "crate::text_bytes::list")]
    pub chunks: Vec<Vec<u8>>,
    pub slots: Vec<EnvelopeSlot>,
}

/// Exact byte-offset span and provenance attribution for one slot on the wire.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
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
#[non_exhaustive]
pub struct MediaSlot {
    pub slot_index: usize,
    /// [`crate::media::billed_media_tokens`] of the image.
    pub billed_tokens: u32,
}

/// Complete L3 output handed to a model gateway and audit verifier.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct L3WireArtifact {
    pub provider: ProviderTarget,
    #[serde(with = "crate::text_bytes")]
    pub wire_body: Vec<u8>,
    pub whole_request_digest: String,
    #[cfg_attr(not(feature = "unstable-internals"), doc(hidden))]
    pub envelope: EnvelopeTemplate,
    #[cfg_attr(not(feature = "unstable-internals"), doc(hidden))]
    #[serde(with = "crate::text_bytes::list")]
    pub decoded_segments: Vec<Vec<u8>>,
    #[cfg_attr(not(feature = "unstable-internals"), doc(hidden))]
    pub segment_map: Vec<SegmentSpan>,
    pub attempt_taint: SecurityLabel,
    pub cache_breakpoints_used: usize,
    /// Slots that carry image pixels, in slot order.
    #[cfg_attr(not(feature = "unstable-internals"), doc(hidden))]
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub media_slots: Vec<MediaSlot>,
}

/// The request on its own, without the audit data an [`L3WireArtifact`] carries: what to
/// send, log or pass across a process boundary. The body serializes as a string.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct WireRequest {
    pub provider: ProviderTarget,
    /// The exact bytes to send. Always UTF-8 JSON.
    #[serde(with = "crate::text_bytes")]
    pub body: Vec<u8>,
    /// SHA-256 of `body`, as in the receipt.
    pub digest: String,
}

impl WireRequest {
    /// Returns the default REST endpoint path for this provider target.
    ///
    /// For Gemini, a leading `"models/"` prefix on `model_id` is stripped so paths are
    /// never double-prefixed.
    pub fn endpoint_path(&self, model_id: &str, streaming: bool) -> String {
        match self.provider {
            ProviderTarget::Anthropic => "/v1/messages".to_owned(),
            ProviderTarget::OpenAI => "/v1/chat/completions".to_owned(),
            ProviderTarget::OpenAiResponses => "/v1/responses".to_owned(),
            ProviderTarget::Gemini => {
                let model = model_id.strip_prefix("models/").unwrap_or(model_id);
                let action = if streaming {
                    "streamGenerateContent?alt=sse"
                } else {
                    "generateContent"
                };
                format!("/v1beta/models/{model}:{action}")
            }
        }
    }

    /// Returns static HTTP headers required by the provider for this serialized request body
    /// (excluding caller-supplied authentication secrets).
    ///
    /// For Anthropic first-party REST requests (i.e. when the body does not carry
    /// `"anthropic_version"` for Bedrock/Vertex), includes `anthropic-version: 2023-06-01`
    /// and any `anthropic-beta` values implied by features present in `self.body`.
    pub fn required_headers(&self) -> Vec<(&'static str, String)> {
        let mut headers = vec![("content-type", "application/json".to_owned())];
        if self.provider == ProviderTarget::Anthropic {
            let text = String::from_utf8_lossy(&self.body);
            if !text.contains("\"anthropic_version\"") {
                headers.push(("anthropic-version", "2023-06-01".to_owned()));
            }
            let mut betas = Vec::new();
            if text.contains("\"ttl\":\"1h\"") {
                betas.push("extended-cache-ttl-2025-04-11");
            }
            if text.contains("\"code_execution_20250522\"") {
                betas.push("code-execution-2025-05-22");
            }
            if text.contains("\"mcp_toolset\"") {
                betas.push("mcp-client-2025-11-20");
            }
            if !betas.is_empty() {
                headers.push(("anthropic-beta", betas.join(",")));
            }
        }
        headers
    }
}

impl L3WireArtifact {
    /// Copies out the request.
    pub fn request(&self) -> WireRequest {
        WireRequest {
            provider: self.provider,
            body: self.wire_body.clone(),
            digest: self.whole_request_digest.clone(),
        }
    }

    /// Keeps the request and drops the audit data.
    pub fn into_request(self) -> WireRequest {
        WireRequest {
            provider: self.provider,
            body: self.wire_body,
            digest: self.whole_request_digest,
        }
    }
}

/// Result of lifting an existing `wire_body` back through an `EnvelopeTemplate`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct LiftedEnvelope {
    pub decoded_segments: Vec<Vec<u8>>,
    pub spans: Vec<SegmentSpan>,
}

/// Translation-validation audit report for an `L3WireArtifact`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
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
#[non_exhaustive]
pub enum L3Error {
    SerializationError(String),
    EmptyConversation,
    InvalidGenerationBudget(String),
    #[non_exhaustive]
    TemplateShapeMismatch {
        chunks: usize,
        slots: usize,
    },
    #[non_exhaustive]
    SegmentCountMismatch {
        expected: usize,
        actual: usize,
    },
    #[non_exhaustive]
    SlotIndexMismatch {
        expected: usize,
        actual: usize,
    },
    #[non_exhaustive]
    SlotDigestMismatch {
        slot_index: usize,
        expected: String,
        actual: String,
    },
    #[non_exhaustive]
    InvalidUtf8Segment {
        slot_index: usize,
    },
    #[non_exhaustive]
    InvalidJsonSegment {
        slot_index: usize,
        detail: String,
    },
    #[non_exhaustive]
    EnvelopeMismatch {
        detail: String,
    },
    ValidationFailed(String),
    /// The model does not support the [`Reasoning`](crate::reasoning::Reasoning) setting.
    #[non_exhaustive]
    UnsupportedReasoning {
        model_id: String,
        detail: String,
    },
    /// The lowered request, as measured by the oracle, exceeds the usable input budget.
    #[non_exhaustive]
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
            Self::UnsupportedReasoning { model_id, detail } => {
                write!(f, "model '{model_id}': {detail}")
            }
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

    providers::lower(layout)
}

/// Gemini explicit context-caching split pair: `cachedContents` creation payload plus
/// `generateContent` suffix referencing `cachedContent`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GeminiCachedSplitArtifact {
    pub create_cached_content: L3WireArtifact,
    pub generate_content_suffix: L3WireArtifact,
    pub cached_prefix_digest: String,
}

/// Lowers a Gemini `L2Layout` into an explicit `cachedContents` creation artifact
/// (Zones 0–3, plus Zone 4 when the [`crate::profile::ContextProfile`] marks Zone 4
/// stable) and a suffix `generateContent` artifact referencing `cached_content_name`.
pub fn compile_l2_to_gemini_cached_split(
    layout: &L2Layout,
    cached_content_name: &str,
    ttl_seconds: Option<u32>,
) -> Result<GeminiCachedSplitArtifact, L3Error> {
    providers::gemini::lower_cached_split(layout, cached_content_name, ttl_seconds)
}

/// Like [`compile_l2_to_gemini_cached_split`], then validates both artifacts and checks
/// that their combined measured tokens fit within `layout.usable_input_budget`.
pub fn compile_l2_to_gemini_cached_split_checked(
    layout: &L2Layout,
    cached_content_name: &str,
    ttl_seconds: Option<u32>,
    oracle: &dyn MeasureOracle,
) -> Result<GeminiCachedSplitArtifact, L3Error> {
    let split = compile_l2_to_gemini_cached_split(layout, cached_content_name, ttl_seconds)?;
    validate_wire_artifact(&split.create_cached_content)?;
    validate_wire_artifact(&split.generate_content_suffix)?;
    let measured_tokens = measure_artifact(&split.create_cached_content, oracle)
        .saturating_add(measure_artifact(&split.generate_content_suffix, oracle));
    if measured_tokens > layout.usable_input_budget {
        return Err(L3Error::FinalBudgetExceeded {
            measured_tokens,
            usable_budget: layout.usable_input_budget,
        });
    }
    Ok(split)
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
        if span.wire_start < pos
            || span.wire_end < span.wire_start
            || span.wire_end > artifact.wire_body.len()
        {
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
                if raw.first().is_some_and(u8::is_ascii_whitespace)
                    || raw.last().is_some_and(u8::is_ascii_whitespace)
                {
                    return Err(L3Error::InvalidJsonSegment {
                        slot_index: idx,
                        detail: "RawJson segment must not have leading or trailing ASCII whitespace"
                            .into(),
                    });
                }
                let raw_str = std::str::from_utf8(raw)
                    .map_err(|_| L3Error::InvalidUtf8Segment { slot_index: idx })?;
                let val: serde_json::Value =
                    serde_json::from_slice(raw).map_err(|e| L3Error::InvalidJsonSegment {
                        slot_index: idx,
                        detail: e.to_string(),
                    })?;
                let canonical = crate::l0::canonicalize_json_value(&val).map_err(|e| {
                    L3Error::InvalidJsonSegment {
                        slot_index: idx,
                        detail: e.to_string(),
                    }
                })?;
                if canonical.as_bytes() != raw_str.as_bytes() {
                    return Err(L3Error::InvalidJsonSegment {
                        slot_index: idx,
                        detail: "RawJson segment is not canonical JSON".into(),
                    });
                }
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
    if artifact.envelope.provider != artifact.provider {
        return Err(L3Error::ValidationFailed(format!(
            "envelope provider ({:?}) does not match artifact provider ({:?})",
            artifact.envelope.provider, artifact.provider
        )));
    }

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

    let taint = artifact.attempt_taint.normalized();
    let mut span_taint = SecurityLabel::bottom();
    for span in &artifact.segment_map {
        span_taint = span_taint.join(&span.security_label);
    }
    if taint.join(&span_taint) != taint {
        return Err(L3Error::ValidationFailed(
            "attempt_taint does not cover the lattice join of all segment security labels".into(),
        ));
    }

    let mut prev_media: Option<usize> = None;
    for m in &artifact.media_slots {
        let ok = prev_media.is_none_or(|p| m.slot_index > p)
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
    providers::validate_size(artifact)?;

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
    providers::validate_body(artifact.provider, &parsed, artifact.cache_breakpoints_used)?;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l0::{
        AttemptPolicy, AuthorityTier, ContentAtom, DisclosureScope, EncryptionScope, FactBlock,
        FactStatus, L0ContextInput, OptionalZone, PriorityTier, RequiredReason, Retention,
        SourceUnit, TargetModelSpec, ToolDefinition, TurnGroup, TurnPartNode, TurnPartRole,
    };
    use crate::l1::{compile_l0_to_l1, FramingAwareOracle};
    use crate::l2::compile_l1_to_l2;

    fn sample_input(provider: ProviderTarget) -> L0ContextInput {
        L0ContextInput {
            request_params: Default::default(),
            context_profile: Default::default(),
            opening_turn: None,
            pinned_group: None,
            lineage: Default::default(),
            server_tools: Vec::new(),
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
                reasoning: crate::reasoning::Reasoning::Budget(1_024),
                instruction_role: Default::default(),
            },
            policy: AttemptPolicy {
                irreversible_actions: false,
                disclosure_caveats: vec![],
                blind_evaluation: false,
                hired_delegation: false,
                tool_permissions: None,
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
            |v: &serde_json::Value| providers::validate_body(ProviderTarget::Anthropic, v, 0);
        let gemini = |v: &serde_json::Value| providers::validate_body(ProviderTarget::Gemini, v, 0);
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
