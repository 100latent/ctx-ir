#![no_main]

use ctx_ir::l0::{sha256_hex, ProvenanceOrigin, ProviderTarget, SecurityLabel};
use ctx_ir::l3::{lift_envelope, EnvelopeSlot, EnvelopeTemplate, SlotEncoding};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let env = EnvelopeTemplate {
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
    };
    let _ = lift_envelope(&env, data);
});
