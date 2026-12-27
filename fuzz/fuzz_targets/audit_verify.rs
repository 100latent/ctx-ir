#![no_main]

use ctx_ir::audit::{
    build_audit_manifest, verify_independent_audit, verify_shredded_audit, AuditManifest,
    ShreddedSegmentStore,
};
use ctx_ir::builder::ContextBuilder;
use ctx_ir::l0::{AttemptPolicy, ProviderTarget};
use ctx_ir::{compile, FramingAwareOracle};
use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;

fn baseline() -> &'static (AuditManifest, AttemptPolicy) {
    static BASE: OnceLock<(AuditManifest, AttemptPolicy)> = OnceLock::new();
    BASE.get_or_init(|| {
        let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
            .tenant("fuzz")
            .execution("fuzz-audit")
            .system("sys", "Be concise.")
            .user("hello")
            .build()
            .unwrap();
        let oracle = FramingAwareOracle::for_target(&input.target_model);
        let compiled = compile(&input, &oracle).unwrap();
        let policy = compiled.layout.policy().clone();
        let digest = compiled
            .receipt
            .l0_digest
            .unwrap_or_else(|| compiled.layout.frozen_prefix_digest().to_owned());
        let manifest = build_audit_manifest(digest, &compiled.layout, &compiled.artifact);
        (manifest, policy)
    })
}

fuzz_target!(|data: &[u8]| {
    let (base_manifest, base_policy) = baseline();
    let _ = verify_independent_audit(data, base_manifest, base_policy);

    if let Ok(store) = serde_json::from_slice::<ShreddedSegmentStore>(data) {
        let _ = verify_shredded_audit(base_manifest, &store);
    }
    if let Ok(manifest) = serde_json::from_slice::<AuditManifest>(data) {
        let _ = verify_independent_audit(data, &manifest, base_policy);
    }
    if let Some(sep) = data.iter().position(|&b| b == 0) {
        let left = &data[..sep];
        let right = &data[sep + 1..];
        if let Ok(manifest) = serde_json::from_slice::<AuditManifest>(right) {
            let _ = verify_independent_audit(left, &manifest, base_policy);
            if let Ok(store) = serde_json::from_slice::<ShreddedSegmentStore>(left) {
                let _ = verify_shredded_audit(&manifest, &store);
            }
        }
    }
});
