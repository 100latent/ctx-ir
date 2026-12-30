#![no_main]

use ctx_ir::l0::{sha256_hex, ProvenanceOrigin, ProviderTarget, SecurityLabel};
use ctx_ir::l3::{lift_envelope, EnvelopeSlot, EnvelopeTemplate, SlotEncoding};
use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;

fn single_template() -> &'static EnvelopeTemplate {
    static ENV: OnceLock<EnvelopeTemplate> = OnceLock::new();
    ENV.get_or_init(|| EnvelopeTemplate {
        provider: ProviderTarget::Anthropic,
        model_id: "claude-sonnet-5-5".into(),
        chunks: vec![b"{\"text\":".to_vec(), b"}".to_vec()],
        slots: vec![EnvelopeSlot {
            slot_index: 0,
            encoding: SlotEncoding::JsonString,
            origin: ProvenanceOrigin::SenderSupplied,
            producer_ref: "fuzz".into(),
            content_key_ids: vec![],
            security_label: SecurityLabel::bottom(),
            expected_decoded_digest: sha256_hex(b"seed"),
        }],
    })
}

fn multi_slot_template() -> &'static EnvelopeTemplate {
    static ENV: OnceLock<EnvelopeTemplate> = OnceLock::new();
    ENV.get_or_init(|| EnvelopeTemplate {
        provider: ProviderTarget::OpenAI,
        model_id: "gpt-6.2-sol".into(),
        chunks: vec![b"{\"a\":".to_vec(), b",\"b\":".to_vec(), b"}".to_vec()],
        slots: vec![
            EnvelopeSlot {
                slot_index: 0,
                encoding: SlotEncoding::JsonString,
                origin: ProvenanceOrigin::SenderSupplied,
                producer_ref: "fuzz-str".into(),
                content_key_ids: vec![],
                security_label: SecurityLabel::bottom(),
                expected_decoded_digest: sha256_hex(b"seed"),
            },
            EnvelopeSlot {
                slot_index: 1,
                encoding: SlotEncoding::RawJson,
                origin: ProvenanceOrigin::ToolSupplied,
                producer_ref: "fuzz-raw".into(),
                content_key_ids: vec![],
                security_label: SecurityLabel::bottom(),
                expected_decoded_digest: sha256_hex(b"{}"),
            },
        ],
    })
}

fn raw_json_template(payload: &[u8]) -> EnvelopeTemplate {
    EnvelopeTemplate {
        provider: ProviderTarget::Anthropic,
        model_id: "claude-sonnet-5-5".into(),
        chunks: vec![b"{\"v\":".to_vec(), b"}".to_vec()],
        slots: vec![EnvelopeSlot {
            slot_index: 0,
            encoding: SlotEncoding::RawJson,
            origin: ProvenanceOrigin::TrustedDeterministic,
            producer_ref: "fuzz-raw".into(),
            content_key_ids: vec![],
            security_label: SecurityLabel::bottom(),
            expected_decoded_digest: sha256_hex(payload),
        }],
    }
}

fuzz_target!(|data: &[u8]| {
    let _ = lift_envelope(single_template(), data);
    let _ = lift_envelope(multi_slot_template(), data);
    if !data.is_empty() {
        let split = (data[0] as usize) % (data.len() + 1);
        let (payload, tail) = data.split_at(split);
        let env = raw_json_template(payload);
        let mut wire = Vec::with_capacity(6 + payload.len() + tail.len());
        wire.extend_from_slice(b"{\"v\":");
        wire.extend_from_slice(payload);
        wire.extend_from_slice(tail);
        let _ = lift_envelope(&env, &wire);
    }
});
