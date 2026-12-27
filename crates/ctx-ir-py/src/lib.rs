//! Thin zero-I/O JSON/bytes Python (PyO3) bridge for `ctx-ir`.

use ctx_ir_core::audit::{
    plan_erasure, shred_bundle, verify_shredded_audit, AuditManifest, ErasureSelector,
};
use ctx_ir_core::diagnostics::analyze_prefix_reuse;
use ctx_ir_core::l0::{
    digest_l0, AttemptPolicy, L0ContextInput, ProviderTarget, SecurityLabel, TurnGroup,
};
use ctx_ir_core::l1::FramingAwareOracle;
use ctx_ir_core::l2::{
    append_delta, compact_turns_with_report, FactSegmentInput, L2Layout, TailDeltaInput,
};
use ctx_ir_core::l3::{validate_wire_artifact, L3WireArtifact};
use ctx_ir_core::response::{
    complete_turn, lift_provider_response, PendingAssistantTurn, ToolResultInput,
};
use ctx_ir_core::{compile_to_l3, compile_with_trace};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Deserialize;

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

#[pyfunction]
fn digest_l0_json(l0_json: &str) -> PyResult<String> {
    digest_l0_bridge(l0_json).map_err(PyValueError::new_err)
}

#[pyfunction]
fn compile_to_l3_json(l0_json: &str) -> PyResult<String> {
    compile_to_l3_bridge(l0_json).map_err(PyValueError::new_err)
}

#[pyfunction]
fn compile_with_trace_json(l0_json: &str) -> PyResult<String> {
    compile_with_trace_bridge(l0_json).map_err(PyValueError::new_err)
}

#[pyfunction]
fn append_delta_json(req_json: &str) -> PyResult<String> {
    append_delta_bridge(req_json).map_err(PyValueError::new_err)
}

#[pyfunction]
fn compact_turns_json(req_json: &str) -> PyResult<String> {
    compact_turns_bridge(req_json).map_err(PyValueError::new_err)
}

#[pyfunction]
fn lift_provider_response_json(req_json: &str) -> PyResult<String> {
    lift_provider_response_bridge(req_json).map_err(PyValueError::new_err)
}

#[pyfunction]
fn complete_turn_json(req_json: &str) -> PyResult<String> {
    complete_turn_bridge(req_json).map_err(PyValueError::new_err)
}

#[pyfunction]
fn validate_wire_artifact_json(artifact_json: &str) -> PyResult<String> {
    validate_wire_artifact_bridge(artifact_json).map_err(PyValueError::new_err)
}

#[pyfunction]
fn analyze_prefix_reuse_json(req_json: &str) -> PyResult<String> {
    analyze_prefix_reuse_bridge(req_json).map_err(PyValueError::new_err)
}

#[pyfunction]
fn shred_and_verify_audit_json(req_json: &str) -> PyResult<String> {
    shred_and_verify_audit_bridge(req_json).map_err(PyValueError::new_err)
}

#[pymodule(name = "ctx_ir")]
fn ctx_ir_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(digest_l0_json, m)?)?;
    m.add_function(wrap_pyfunction!(compile_to_l3_json, m)?)?;
    m.add_function(wrap_pyfunction!(compile_with_trace_json, m)?)?;
    m.add_function(wrap_pyfunction!(append_delta_json, m)?)?;
    m.add_function(wrap_pyfunction!(compact_turns_json, m)?)?;
    m.add_function(wrap_pyfunction!(lift_provider_response_json, m)?)?;
    m.add_function(wrap_pyfunction!(complete_turn_json, m)?)?;
    m.add_function(wrap_pyfunction!(validate_wire_artifact_json, m)?)?;
    m.add_function(wrap_pyfunction!(analyze_prefix_reuse_json, m)?)?;
    m.add_function(wrap_pyfunction!(shred_and_verify_audit_json, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ctx_ir_core::l0::{
        AuthorityTier, ContentAtom, DisclosureScope, EncryptionScope, ProvenanceOrigin,
        RequiredReason, TargetModelSpec, TurnPartNode, TurnPartRole,
    };
    use ctx_ir_core::session::{L0Builder, SourceUnitBuilder};

    #[test]
    fn py_bridge_round_trip() {
        let l0 = L0Builder::new(
            "tenant-py",
            "exec-py",
            TargetModelSpec {
                provider: ProviderTarget::OpenAiResponses,
                model_id: "gpt-6.2-sol".into(),
                context_window: 64_000,
                requested_budget: Some(32_000),
                output_headroom: 4_096,
                thinking_budget: 1_024,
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
                    content_key_ids: vec![],
                    encryption_scope: EncryptionScope::Execution,
                },
                atom: ContentAtom::Text("Hello from Python bridge".into()),
            }],
            aggregated_label: SecurityLabel::bottom(),
        })
        .build();
        let l0_json = serde_json::to_string(&l0).unwrap();
        let digest = digest_l0_bridge(&l0_json).unwrap();
        assert_eq!(digest.len(), 64);

        let art_json = compile_to_l3_bridge(&l0_json).unwrap();
        let val_report = validate_wire_artifact_bridge(&art_json).unwrap();
        assert!(val_report.contains("\"byte_exact_rebuild\":true"));
    }
}
