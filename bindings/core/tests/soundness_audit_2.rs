//! Regression tests for Area E bindings fixes (`F30`, `F32`, `F80`).

use ctx_ir_bindings_core::handle;
use serde_json::{json, Value};

fn call(req: Value) -> Value {
    let out = handle(&req.to_string()).expect("binding call should succeed");
    serde_json::from_str(&out).unwrap()
}

#[test]
fn f30_max_disclosure_without_tool_permissions_rejected() {
    let req = json!({
        "call": "compile",
        "context": {
            "provider": "Anthropic",
            "model": "claude-sonnet-5-5",
            "max_disclosure": { "send_email": "Public" },
            "units": [{
                "op": "tool",
                "name": "send_email",
                "description": "Send email.",
                "input_schema": { "type": "object" }
            }],
            "history": [{ "op": "user", "text": "hi" }]
        }
    });
    let err = handle(&req.to_string()).unwrap_err();
    assert_eq!(err.kind, "request");
    assert!(err.message.contains("max_disclosure"));
}

#[test]
fn f32_stored_parse_preserves_last_request_for_cache_change() {
    let compiled = call(json!({
        "call": "compile",
        "context": {
            "provider": "Anthropic",
            "model": "claude-sonnet-5-5",
            "units": [{ "op": "system", "id": "sys", "text": "Be concise." }],
            "history": [{ "op": "user", "text": "Hello" }]
        }
    }));
    let layout = compiled["layout"].as_str().unwrap();
    let appended = call(json!({
        "call": "append",
        "layout": layout,
        "ops": [{ "op": "assistant", "text": "Hi." }, { "op": "user", "text": "Next." }]
    }));
    assert!(appended["receipt"]["cache_change"].is_object());
}

#[test]
fn f80_disclosure_propagates_to_imports() {
    let compiled = call(json!({
        "call": "compile",
        "context": {
            "provider": "Anthropic",
            "model": "claude-sonnet-5-5",
            "disclosure": "Confidential",
            "units": [{ "op": "system", "id": "sys", "text": "Be safe." }],
            "history": [{
                "op": "anthropic_messages",
                "messages": [
                    { "role": "user", "content": "Secret note." }
                ]
            }]
        }
    }));
    assert_eq!(
        compiled["receipt"]["visible_label"]["disclosure"],
        "Confidential"
    );
}
