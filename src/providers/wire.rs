//! Building blocks every provider's lowering uses: the slot-recording JSON writer, images,
//! the trusted instruction blocks, the opening turn, message grouping and request params.

use crate::l0::{
    canonicalize_json_value, sha256_hex, ContentAtom, ProvenanceOrigin, ProviderTarget,
    RequestParams, SecurityLabel, TargetModelSpec, TurnPartRole,
};
use crate::l2::{L2Layout, LoweredTurnPart};
use crate::l3::{
    EnvelopeSlot, EnvelopeTemplate, L3Error, L3WireArtifact, MediaSlot, SegmentSpan, SlotEncoding,
};
use crate::media::MediaSource;
use crate::profile::TargetCapabilities;

#[derive(Clone)]
pub(crate) struct SlotMeta {
    pub(crate) origin: ProvenanceOrigin,
    pub(crate) producer_ref: String,
    pub(crate) security_label: SecurityLabel,
}

pub(crate) struct WireJsonBuilder {
    pub(crate) provider: ProviderTarget,
    pub(crate) model_id: String,
    pub(crate) wire_body: Vec<u8>,
    pub(crate) current_chunk: Vec<u8>,
    pub(crate) chunks: Vec<Vec<u8>>,
    pub(crate) slots: Vec<EnvelopeSlot>,
    pub(crate) decoded_segments: Vec<Vec<u8>>,
    pub(crate) segment_map: Vec<SegmentSpan>,
    pub(crate) media_slots: Vec<MediaSlot>,
}

impl WireJsonBuilder {
    pub(crate) fn new(provider: ProviderTarget, model_id: String) -> Self {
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
    pub(crate) fn push_media_slot(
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
    pub(crate) fn push_json_literal(&mut self, value: &str) -> Result<(), L3Error> {
        let encoded =
            serde_json::to_string(value).map_err(|e| L3Error::SerializationError(e.to_string()))?;
        self.push_literal(&encoded);
        Ok(())
    }

    pub(crate) fn push_literal(&mut self, s: &str) {
        self.current_chunk.extend_from_slice(s.as_bytes());
        self.wire_body.extend_from_slice(s.as_bytes());
    }

    pub(crate) fn push_json_string_slot(
        &mut self,
        text: &str,
        meta: SlotMeta,
    ) -> Result<(), L3Error> {
        self.chunks.push(std::mem::take(&mut self.current_chunk));
        let wire_encoded =
            serde_json::to_vec(text).map_err(|e| L3Error::SerializationError(e.to_string()))?;
        let decoded = text.as_bytes().to_vec();
        self.record_slot(SlotEncoding::JsonString, decoded, wire_encoded, meta);
        Ok(())
    }

    pub(crate) fn push_raw_json_slot(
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

    pub(crate) fn record_slot(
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

    pub(crate) fn finish(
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
pub(crate) struct WireImage<'a> {
    pub(crate) mime_type: &'a str,
    pub(crate) source: &'a MediaSource,
    pub(crate) billed_tokens: u32,
}

impl WireImage<'_> {
    /// The value OpenAI takes as an image URL: a `data:` URL for base64 data.
    pub(crate) fn openai_url(&self) -> String {
        if let Some(data) = self.source.as_base64() {
            format!("data:{};base64,{data}", self.mime_type)
        } else if let Some(url) = self.source.as_url() {
            url.to_string()
        } else {
            String::new()
        }
    }

    pub(crate) fn is_pdf(&self) -> bool {
        crate::media::WIRE_DOCUMENT_MIME_TYPES.contains(&self.mime_type)
    }

    pub(crate) fn is_audio(&self) -> bool {
        crate::media::WIRE_AUDIO_MIME_TYPES.contains(&self.mime_type)
    }

    pub(crate) fn detail_str(&self) -> &'static str {
        match self.source.detail() {
            Some(crate::media::ImageDetail::Low) => "low",
            Some(crate::media::ImageDetail::Auto) => "auto",
            Some(crate::media::ImageDetail::High) | None => "high",
        }
    }
}

/// The image `atom` carries to the wire, if any. Re-runs
/// [`crate::media::validate_media_atom`], so bytes that do not match their descriptor
/// never reach a request, even from a layout loaded from storage.
pub(crate) fn wire_image<'a>(
    atom: &'a ContentAtom,
    id: &str,
    provider: ProviderTarget,
) -> Result<Option<WireImage<'a>>, L3Error> {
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
                billed_tokens: crate::media::billed_media_tokens_for(atom, provider),
            }))
        }
        _ => Ok(None),
    }
}

/// Whether a lowered turn part is wrapped in `<retrieved-data>` (see
/// `l2::lower_turn_group`). An image in a wrapped part keeps the wrapper as a text block
/// in front of the pixels, so the model sees where the image came from.
pub(crate) fn part_is_wrapped(part: &LoweredTurnPart) -> bool {
    part.role.wraps_as_data(part.label.provenance, &part.atom)
}

/// The image a user-side item (Zone 4 data, a delta, or a user part) sends, with the text
/// to put in front of it (`None` for a user's own image, which goes alone). Tool results
/// and assistant parts are handled by each lowering.
pub(crate) fn user_item_image<'a>(
    item: &UserOrTurnPart<'a>,
    provider: ProviderTarget,
) -> Result<Option<(WireImage<'a>, Option<&'a str>)>, L3Error> {
    match item {
        UserOrTurnPart::Zone4Data {
            unit_id,
            text,
            atom,
            ..
        } => Ok(wire_image(atom, unit_id, provider)?.map(|img| (img, Some(*text)))),
        UserOrTurnPart::Delta {
            delta_id,
            text,
            atom,
            ..
        } => Ok(wire_image(atom, delta_id, provider)?.map(|img| (img, Some(*text)))),
        UserOrTurnPart::TurnPart(part) if part.role == TurnPartRole::UserText => {
            let caption = part_is_wrapped(part).then_some(part.rendered_content.as_str());
            Ok(wire_image(&part.atom, &part.part_id, provider)?.map(|img| (img, caption)))
        }
        UserOrTurnPart::TurnPart(_) => Ok(None),
    }
}

pub(crate) fn item_meta(item: &UserOrTurnPart<'_>) -> SlotMeta {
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

pub(crate) fn image_meta(meta: &SlotMeta) -> SlotMeta {
    SlotMeta {
        origin: meta.origin,
        producer_ref: format!("{}:image", meta.producer_ref),
        security_label: meta.security_label.clone(),
    }
}

/// Trusted system/instruction/fact blocks (Zones 1-3 strictly `TrustedDeterministic`).
pub(crate) struct TrustedSystemBlock {
    pub(crate) zone: u8,
    pub(crate) producer_ref: String,
    pub(crate) origin: ProvenanceOrigin,
    pub(crate) label: SecurityLabel,
    pub(crate) text: String,
}

pub(crate) fn collect_trusted_system_blocks(
    layout: &L2Layout,
) -> Result<Vec<TrustedSystemBlock>, L3Error> {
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
pub(crate) const OPENING_TURN_REF: &str = "opening_turn";

/// True when the layout holds no Zone 4 data and no Zone 5 entries besides a
/// notice about stale items: only tools, instructions and facts.
pub(crate) fn conversation_is_empty(layout: &L2Layout) -> bool {
    // A notice about stale items is not something to answer.
    layout.zone4_mission_memory.is_empty()
        && layout
            .zone5_history_and_deltas
            .entries
            .iter()
            .all(crate::lineage::is_notice)
}

/// The opening turn to send, when the conversation is empty and the caller set one.
pub(crate) fn opening_turn_to_send(layout: &L2Layout) -> Option<&str> {
    if conversation_is_empty(layout) {
        layout.opening_turn.as_deref()
    } else {
        None
    }
}

pub(crate) enum UserOrTurnPart<'a> {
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

pub(crate) fn push_grouped_part<'a>(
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

/// The request's output limit: the answer's tokens plus the reasoning reserve.
/// Every provider counts reasoning against this limit, so without the reserve a long
/// chain of thought would leave no room for the answer.
pub(crate) fn max_generated_tokens(layout: &L2Layout) -> Result<u32, L3Error> {
    layout
        .target_model
        .output_headroom
        .checked_add(layout.target_model.reasoning_reserve())
        .ok_or_else(|| {
            L3Error::InvalidGenerationBudget("output_headroom + reasoning reserve overflow".into())
        })
}

/// Refuses `Reasoning::Off` for a model that always reasons.
pub(crate) fn require_reasoning_off(
    target: &TargetModelSpec,
    caps: &TargetCapabilities,
) -> Result<(), L3Error> {
    if caps.can_disable_reasoning {
        return Ok(());
    }
    let instead = match caps.effort_levels.iter().min() {
        Some(level) => format!("use Reasoning::Effort({level:?}), its lowest level"),
        None => "use a small Reasoning::Budget".to_string(),
    };
    Err(L3Error::UnsupportedReasoning {
        model_id: target.model_id.clone(),
        detail: format!("reasoning cannot be turned off; {instead}"),
    })
}

/// Top-level keys the sampling settings go under for one provider.
pub(crate) struct SamplingKeys {
    pub(crate) temperature: &'static str,
    pub(crate) top_p: &'static str,
    /// `None` when the provider takes no stop sequences.
    pub(crate) stop: Option<&'static str>,
}

/// Writes the sampling settings of `RequestParams` under the provider's own `keys`.
pub(crate) fn emit_sampling_params(
    b: &mut WireJsonBuilder,
    params: &RequestParams,
    keys: &SamplingKeys,
) -> Result<(), L3Error> {
    if let Some(t) = &params.temperature {
        b.push_literal(&format!(",\"{}\":{t}", keys.temperature));
    }
    if let Some(p) = &params.top_p {
        b.push_literal(&format!(",\"{}\":{p}", keys.top_p));
    }
    if !params.stop_sequences.is_empty() {
        let key = keys.stop.ok_or_else(|| {
            L3Error::ValidationFailed("OpenAI Responses does not accept stop sequences".into())
        })?;
        let list = canonical_json(&serde_json::json!(params.stop_sequences))?;
        b.push_literal(&format!(",\"{key}\":{list}"));
    }
    Ok(())
}

/// Writes `RequestParams::extra` as top-level keys. `reserved` lists the top-level keys
/// the provider's lowering writes itself, which `extra` may not set.
pub(crate) fn emit_extra_params(
    b: &mut WireJsonBuilder,
    params: &RequestParams,
    provider: ProviderTarget,
    reserved: &[&str],
) -> Result<(), L3Error> {
    for (key, value) in &params.extra {
        if reserved.contains(&key.as_str()) {
            return Err(L3Error::ValidationFailed(format!(
                "request_params.extra may not set `{key}`, which ctx-ir writes for {provider:?}"
            )));
        }
        let key_json = canonical_json(&serde_json::Value::String(key.clone()))?;
        b.push_literal(&format!(",{key_json}:{}", canonical_json(value)?));
    }
    Ok(())
}

pub(crate) fn canonical_json(value: &serde_json::Value) -> Result<String, L3Error> {
    canonicalize_json_value(value).map_err(|e| L3Error::SerializationError(e.to_string()))
}

pub(crate) fn strip_cache_control_from_schema(node: &serde_json::Value) -> serde_json::Value {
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

/// Whether a reasoning part goes into the request, given the part after it in its turn:
/// state bound to the next part needs an assistant part there to carry it.
pub(crate) fn sends_reasoning(
    part: &LoweredTurnPart,
    next: Option<&LoweredTurnPart>,
    target: ProviderTarget,
) -> bool {
    crate::replay::is_replayable(&part.role, &part.atom, target)
        && (crate::replay::bound_state_for(&part.role, target).is_none()
            || next.is_some_and(|n| {
                matches!(
                    n.role,
                    TurnPartRole::AssistantText | TurnPartRole::AssistantToolUse { .. }
                )
            }))
}
