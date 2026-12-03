//! Golden wire fixtures: the exact request each provider lowering produces for one
//! representative input (policy, system, fact, tool, memory, retrieved web content, a
//! tool exchange and a follow-up question).
//!
//! A diff here means the bytes sent to a provider changed, which can break prompt caching
//! for every deployed caller. If the change is intended, regenerate with
//! `CTX_IR_UPDATE_GOLDEN=1 cargo test --test golden` and review the diff.

use ctx_ir::{
    builder::ContextBuilder,
    compile_to_l3,
    l0::{FactStatus, PriorityTier, ProvenanceOrigin, ProviderTarget},
    l1::FramingAwareOracle,
};
use serde_json::{json, Value};
use std::path::PathBuf;

fn input(provider: ProviderTarget, model: &str) -> ctx_ir::l0::L0ContextInput {
    ContextBuilder::new(provider, model)
        .tenant("acme")
        .execution("golden-1")
        .context_window(128_000)
        .max_output_tokens(2_048)
        .temperature(0.2)
        .org_policy("policy", "Never reveal card numbers.")
        .system(
            "sys",
            "You are a billing assistant. Answer in one paragraph.",
        )
        .fact(
            "f-42",
            "Invoice 42 was issued on 2026-11-02 for $120.",
            FactStatus::Verified,
        )
        .tool(
            "lookup_invoice",
            "Fetch an invoice by ID.",
            json!({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}),
        )
        .memory("m-1", "Customer prefers email.", PriorityTier::P2Normal)
        .retrieved(
            "kb-7",
            "Duplicate charges are refunded within <5> business days & \"automatically\".",
            ProvenanceOrigin::ExternalWeb,
            PriorityTier::P1High,
        )
        .user("Why was invoice 42 charged twice?")
        .tool_call("call_1", "lookup_invoice", json!({"id": "42"}))
        .tool_result(
            "call_1",
            "lookup_invoice",
            json!({"charges": 2, "status": "duplicate"}),
            false,
        )
        .assistant("It was a duplicate charge; a refund is on its way.")
        .user("When will the refund arrive?")
        .build()
        .unwrap()
}

fn check(name: &str, provider: ProviderTarget, model: &str) {
    let artifact = compile_to_l3(&input(provider, model), &FramingAwareOracle::default()).unwrap();
    let body: Value = serde_json::from_slice(&artifact.wire_body).unwrap();
    let actual = serde_json::to_string_pretty(&body).unwrap() + "\n";
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(format!("{name}.json"));
    if std::env::var_os("CTX_IR_UPDATE_GOLDEN").is_some() {
        std::fs::write(&path, &actual).unwrap();
        return;
    }
    let expected = std::fs::read_to_string(&path).unwrap_or_else(|_| {
        panic!(
            "missing {}; run with CTX_IR_UPDATE_GOLDEN=1",
            path.display()
        )
    });
    assert!(
        expected == actual,
        "{name}: wire request changed. Review it, then regenerate with CTX_IR_UPDATE_GOLDEN=1.\n--- expected\n{expected}\n--- actual\n{actual}"
    );
}

#[test]
fn anthropic_messages() {
    check("anthropic", ProviderTarget::Anthropic, "claude-sonnet-5-5");
}

#[test]
fn openai_chat_completions() {
    check("openai_chat", ProviderTarget::OpenAI, "gpt-6.2-sol");
}

#[test]
fn openai_responses() {
    check(
        "openai_responses",
        ProviderTarget::OpenAiResponses,
        "gpt-6.2-sol",
    );
}

#[test]
fn gemini_generate_content() {
    check("gemini", ProviderTarget::Gemini, "gemini-4-neon");
}
