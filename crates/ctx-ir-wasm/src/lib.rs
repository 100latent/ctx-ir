//! Thin zero-I/O JSON/bytes WebAssembly bridge for `ctx-ir`.

use ctx_ir::audit::{
    plan_erasure, shred_bundle, verify_shredded_audit, AuditManifest, ErasureSelector,
};
use ctx_ir::diagnostics::analyze_prefix_reuse;
use ctx_ir::l0::{
    digest_l0, AttemptPolicy, L0ContextInput, ProviderTarget, SecurityLabel, TurnGroup,
};
use ctx_ir::l1::FramingAwareOracle;
use ctx_ir::l2::{
    append_delta, compact_turns_with_report, FactSegmentInput, L2Layout, TailDeltaInput,
};
use ctx_ir::l3::{validate_wire_artifact, L3WireArtifact};
use ctx_ir::response::{
    complete_turn, lift_provider_response, PendingAssistantTurn, ToolResultInput,
};
use ctx_ir::{compile_to_l3, compile_with_trace};
use serde::Deserialize;
use wasm_bindgen::prelude::*;

fn err_str<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

pub fn digest_l0_bridge(l0_json: &str) -> Result<String, String> {
    let input: L0ContextInput = serde_json::from_str(l0_json).map_err(err_str)?;
    digest_l0(&input).map_err(err_str)
}

pub fn compile_to_l3_bridge(l0_json: &str) -> Result<String, String> {
    let input: L0ContextInput = serde_json::from_str(l0_json).map_err(err_str)?;
    let art = compile_to_l3(&input, &FramingAwareOracle::default()).map_err(err_str)?;
    serde_json::to_string(&art).map_err(err_str)
}

pub fn compile_with_trace_bridge(l0_json: &str) -> Result<String, String> {
    let input: L0ContextInput = serde_json::from_str(l0_json).map_err(err_str)?;
    let bundle = compile_with_trace(&input, &FramingAwareOracle::default()).map_err(err_str)?;
    serde_json::to_string(&bundle).map_err(err_str)
}

#[derive(Deserialize)]
struct AppendDeltaReq {
    prior: L2Layout,
    new_turn: Option<TurnGroup>,
    state_deltas: Vec<TailDeltaInput>,
}

pub fn append_delta_bridge(req_json: &str) -> Result<String, String> {
    let req: AppendDeltaReq = serde_json::from_str(req_json).map_err(err_str)?;
    let (layout, report) = append_delta(
        &req.prior,
        req.new_turn,
        req.state_deltas,
        &FramingAwareOracle::default(),
    )
    .map_err(err_str)?;
    serde_json::to_string(&serde_json::json!({ "layout": layout, "report": report }))
        .map_err(err_str)
}

#[derive(Deserialize)]
struct CompactTurnsReq {
    prior: L2Layout,
    compact_count: usize,
    summary_id: String,
    summary_text: String,
    reconciled_facts: Vec<FactSegmentInput>,
    policy: AttemptPolicy,
}

pub fn compact_turns_bridge(req_json: &str) -> Result<String, String> {
    let req: CompactTurnsReq = serde_json::from_str(req_json).map_err(err_str)?;
    let (layout, report) = compact_turns_with_report(
        &req.prior,
        req.compact_count,
        req.summary_id,
        req.summary_text,
        req.reconciled_facts,
        &req.policy,
        &FramingAwareOracle::default(),
    )
    .map_err(err_str)?;
    serde_json::to_string(&serde_json::json!({ "layout": layout, "report": report }))
        .map_err(err_str)
}

#[derive(Deserialize)]
struct LiftResponseReq {
    provider: ProviderTarget,
    raw_response_json: String,
    turn_index: u32,
    assistant_label: SecurityLabel,
}

pub fn lift_provider_response_bridge(req_json: &str) -> Result<String, String> {
    let req: LiftResponseReq = serde_json::from_str(req_json).map_err(err_str)?;
    let lifted = lift_provider_response(
        req.provider,
        req.raw_response_json.as_bytes(),
        req.turn_index,
        req.assistant_label,
    )
    .map_err(err_str)?;
    serde_json::to_string(&lifted).map_err(err_str)
}

#[derive(Deserialize)]
struct CompleteTurnReq {
    pending: PendingAssistantTurn,
    tool_results: Vec<ToolResultInput>,
}

pub fn complete_turn_bridge(req_json: &str) -> Result<String, String> {
    let req: CompleteTurnReq = serde_json::from_str(req_json).map_err(err_str)?;
    let turn = complete_turn(&req.pending, req.tool_results).map_err(err_str)?;
    serde_json::to_string(&turn).map_err(err_str)
}

pub fn validate_wire_artifact_bridge(artifact_json: &str) -> Result<String, String> {
    let art: L3WireArtifact = serde_json::from_str(artifact_json).map_err(err_str)?;
    let report = validate_wire_artifact(&art).map_err(err_str)?;
    serde_json::to_string(&report).map_err(err_str)
}

#[derive(Deserialize)]
struct PrefixReuseReq {
    prev: L3WireArtifact,
    curr: L3WireArtifact,
}

pub fn analyze_prefix_reuse_bridge(req_json: &str) -> Result<String, String> {
    let req: PrefixReuseReq = serde_json::from_str(req_json).map_err(err_str)?;
    let report = analyze_prefix_reuse(&req.prev, &req.curr);
    serde_json::to_string(&report).map_err(err_str)
}

#[derive(Deserialize)]
struct ShredVerifyReq {
    manifest: AuditManifest,
    decoded_segments: Vec<Vec<u8>>,
    selector: ErasureSelector,
}

pub fn shred_and_verify_audit_bridge(req_json: &str) -> Result<String, String> {
    let req: ShredVerifyReq = serde_json::from_str(req_json).map_err(err_str)?;
    let plan = plan_erasure(&req.manifest, &req.selector);
    let store = shred_bundle(&req.decoded_segments, &req.manifest, &plan).map_err(err_str)?;
    let report = verify_shredded_audit(&req.manifest, &store).map_err(err_str)?;
    serde_json::to_string(&serde_json::json!({
        "plan": plan,
        "store": store,
        "report": report,
    }))
    .map_err(err_str)
}

#[wasm_bindgen]
pub fn digest_l0_json(l0_json: &str) -> Result<String, JsValue> {
    digest_l0_bridge(l0_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn compile_to_l3_json(l0_json: &str) -> Result<String, JsValue> {
    compile_to_l3_bridge(l0_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn compile_with_trace_json(l0_json: &str) -> Result<String, JsValue> {
    compile_with_trace_bridge(l0_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn append_delta_json(req_json: &str) -> Result<String, JsValue> {
    append_delta_bridge(req_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn compact_turns_json(req_json: &str) -> Result<String, JsValue> {
    compact_turns_bridge(req_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn lift_provider_response_json(req_json: &str) -> Result<String, JsValue> {
    lift_provider_response_bridge(req_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn complete_turn_json(req_json: &str) -> Result<String, JsValue> {
    complete_turn_bridge(req_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn validate_wire_artifact_json(artifact_json: &str) -> Result<String, JsValue> {
    validate_wire_artifact_bridge(artifact_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn analyze_prefix_reuse_json(req_json: &str) -> Result<String, JsValue> {
    analyze_prefix_reuse_bridge(req_json).map_err(|e| JsValue::from_str(&e))
}

#[wasm_bindgen]
pub fn shred_and_verify_audit_json(req_json: &str) -> Result<String, JsValue> {
    shred_and_verify_audit_bridge(req_json).map_err(|e| JsValue::from_str(&e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ctx_ir::l0::{
        AuthorityTier, ContentAtom, DisclosureScope, EncryptionScope, ProvenanceOrigin,
        RequiredReason, TargetModelSpec, TurnPartNode, TurnPartRole,
    };
    use ctx_ir::session::{L0Builder, SourceUnitBuilder};

    fn sample_l0_json() -> String {
        let l0 = L0Builder::new(
            "tenant-wasm",
            "exec-wasm",
            TargetModelSpec {
                provider: ProviderTarget::Anthropic,
                model_id: "claude-sonnet-5-5".into(),
                context_window: 64_000,
                requested_budget: Some(32_000),
                output_headroom: 4_096,
                thinking_budget: 0,
                durable_zone_quantum: 0,
            },
        )
        .add_unit(
            SourceUnitBuilder::new(
                "sys",
                AuthorityTier::SystemInstruction,
                ContentAtom::Text("Be helpful.".into()),
            )
            .required(RequiredReason::SystemLayer)
            .build(),
        )
        .add_turn(TurnGroup {
            turn_index: 0,
            parts: vec![TurnPartNode {
                id: "u0".into(),
                role: TurnPartRole::UserText,
                label: SecurityLabel {
                    authority: AuthorityTier::UserInput,
                    disclosure: DisclosureScope::Internal,
                    provenance: ProvenanceOrigin::SenderSupplied,
                    content_key_ids: vec!["k-subj".into()],
                    encryption_scope: EncryptionScope::Subjects(["alice".into()].into()),
                },
                atom: ContentAtom::Text("Hello from WASM".into()),
            }],
            aggregated_label: SecurityLabel::bottom(),
        })
        .build();
        serde_json::to_string(&l0).unwrap()
    }

    #[test]
    fn wasm_bridge_round_trip() {
        let l0_json = sample_l0_json();
        let digest = digest_l0_bridge(&l0_json).unwrap();
        assert_eq!(digest.len(), 64);

        let art_json = compile_to_l3_bridge(&l0_json).unwrap();
        let val_report = validate_wire_artifact_bridge(&art_json).unwrap();
        assert!(val_report.contains("\"byte_exact_rebuild\":true"));

        let trace_json = compile_with_trace_bridge(&l0_json).unwrap();
        let trace_val: serde_json::Value = serde_json::from_str(&trace_json).unwrap();
        let shred_req = serde_json::json!({
            "manifest": trace_val["manifest"],
            "decoded_segments": trace_val["l3_artifact"]["decoded_segments"],
            "selector": {
                "key_ids": [],
                "subjects": ["alice"],
                "erase_execution_scoped": false,
                "reason": "test"
            }
        });
        let shred_res = shred_and_verify_audit_bridge(&shred_req.to_string()).unwrap();
        assert!(shred_res.contains("\"all_surviving_digests_valid\":true"));
    }
}
