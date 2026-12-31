//! Integration tests for F59 (bindings core image detail, PDF, audio, and fork handover/model override).

use ctx_ir::l0::{
    AuthorityTier, ContentAtom, PriorityTier, ProviderTarget, Retention, SecurityLabel, SourceUnit,
    TargetModelSpec, ToolDefinition,
};
use ctx_ir::media::base64_encode;
use ctx_ir_bindings_core::handle;
use serde_json::{json, Value};

const PNG_1X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

fn call_ok(req: Value) -> Value {
    let raw = handle(&req.to_string()).unwrap_or_else(|e| panic!("unexpected error: {e:?}"));
    serde_json::from_str(&raw).unwrap()
}

#[test]
fn image_detail_low_lowers_to_openai_wire_body() {
    let compiled = call_ok(json!({
        "call": "compile",
        "context": {
            "provider": "OpenAI",
            "model": "gpt-5.4",
            "units": [
                { "op": "system", "id": "sys", "text": "Inspect the image." }
            ],
            "history": [
                { "op": "user", "text": "What is this?" },
                {
                    "op": "user_image",
                    "image": {
                        "base64": {
                            "mime_type": "image/png",
                            "data": PNG_1X1,
                            "detail": "Low"
                        }
                    }
                }
            ]
        }
    }));
    let body: Value = serde_json::from_str(compiled["body"].as_str().unwrap()).unwrap();
    let body_str = body.to_string();
    assert!(
        body_str.contains("\"detail\":\"low\""),
        "expected detail=low in OpenAI body, got: {body_str}"
    );
}

#[test]
fn pdf_url_and_base64_lower_on_anthropic_and_reject_invalid() {
    let url_compiled = call_ok(json!({
        "call": "compile",
        "context": {
            "provider": "Anthropic",
            "model": "claude-sonnet-5-5",
            "units": [
                { "op": "system", "id": "sys", "text": "Read the PDF." },
                {
                    "op": "retrieved",
                    "id": "doc-url",
                    "content": {
                        "pdf": {
                            "url": {
                                "url": "https://example.com/a.pdf",
                                "page_count": 2
                            }
                        }
                    },
                    "provenance": "OutsideSupplied",
                    "priority": "P1High"
                }
            ],
            "history": [
                { "op": "user", "text": "Summarize." }
            ]
        }
    }));
    let url_body: Value = serde_json::from_str(url_compiled["body"].as_str().unwrap()).unwrap();
    assert!(
        url_body.to_string().contains("\"type\":\"document\""),
        "expected Anthropic document block, got: {url_body}"
    );

    let pdf_b64 = base64_encode(b"%PDF-1.4\n1 0 obj<<>>endobj\n%%EOF\n");
    let b64_compiled = call_ok(json!({
        "call": "compile",
        "context": {
            "provider": "Anthropic",
            "model": "claude-sonnet-5-5",
            "units": [
                { "op": "system", "id": "sys", "text": "Read the PDF." },
                {
                    "op": "retrieved",
                    "id": "doc-b64",
                    "content": {
                        "pdf": {
                            "base64": {
                                "data": pdf_b64,
                                "page_count": 1
                            }
                        }
                    },
                    "provenance": "OutsideSupplied",
                    "priority": "P1High"
                }
            ],
            "history": [
                { "op": "user", "text": "Summarize." }
            ]
        }
    }));
    let b64_body: Value = serde_json::from_str(b64_compiled["body"].as_str().unwrap()).unwrap();
    assert!(
        b64_body.to_string().contains("\"type\":\"document\""),
        "expected Anthropic base64 document block, got: {b64_body}"
    );

    // Invalid base64 PDF fails as a request error.
    let bad = handle(
        &json!({
            "call": "compile",
            "context": {
                "provider": "Anthropic",
                "model": "claude-sonnet-5-5",
                "units": [
                    { "op": "system", "id": "sys", "text": "Read." },
                    {
                        "op": "retrieved",
                        "id": "bad-pdf",
                        "content": { "pdf": { "base64": { "data": "not!valid!b64" } } },
                        "provenance": "OutsideSupplied",
                        "priority": "P1High"
                    }
                ],
                "history": [{ "op": "user", "text": "Go." }]
            }
        })
        .to_string(),
    )
    .unwrap_err();
    assert_eq!(bad.kind, "input");

    // Wrong magic bytes fails as a request error.
    let wrong_magic = handle(
        &json!({
            "call": "compile",
            "context": {
                "provider": "Anthropic",
                "model": "claude-sonnet-5-5",
                "units": [
                    { "op": "system", "id": "sys", "text": "Read." },
                    {
                        "op": "retrieved",
                        "id": "fake-pdf",
                        "content": { "pdf": { "base64": { "data": base64_encode(b"NOTPDF") } } },
                        "provenance": "OutsideSupplied",
                        "priority": "P1High"
                    }
                ],
                "history": [{ "op": "user", "text": "Go." }]
            }
        })
        .to_string(),
    )
    .unwrap_err();
    assert_eq!(wrong_magic.kind, "input");
}

#[test]
fn audio_base64_lowers_on_openai_chat() {
    let wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00";
    let compiled = call_ok(json!({
        "call": "compile",
        "context": {
            "provider": "OpenAI",
            "model": "gpt-5.4",
            "units": [
                { "op": "system", "id": "sys", "text": "Transcribe audio." },
                {
                    "op": "memory",
                    "id": "clip-1",
                    "content": {
                        "audio": {
                            "base64": {
                                "mime_type": "audio/wav",
                                "data": base64_encode(wav_bytes)
                            }
                        }
                    },
                    "priority": "P1High"
                }
            ],
            "history": [
                { "op": "user", "text": "What does this say?" }
            ]
        }
    }));
    let body: Value = serde_json::from_str(compiled["body"].as_str().unwrap()).unwrap();
    assert!(
        body.to_string().contains("\"type\":\"input_audio\""),
        "expected OpenAI input_audio block, got: {body}"
    );
}

#[test]
fn fork_subagent_supports_handover_units_and_target_model_override_fail_closed() {
    let compiled = call_ok(json!({
        "call": "compile",
        "context": {
            "provider": "Anthropic",
            "model": "claude-sonnet-5-5",
            "units": [
                { "op": "system", "id": "sys", "text": "Parent." },
                {
                    "op": "tool",
                    "name": "lookup",
                    "description": "Lookup.",
                    "input_schema": { "type": "object", "properties": {} }
                }
            ],
            "history": [{ "op": "user", "text": "Delegate." }]
        }
    }));
    let layout = compiled["layout"].as_str().unwrap();

    let handover = serde_json::to_value(SourceUnit::new(
        "handover-1",
        SecurityLabel::sender_supplied(AuthorityTier::UserInput),
        Retention::Optional {
            tier: PriorityTier::P1High,
            score_bp: 7_000,
            zone_hint: ctx_ir::l0::OptionalZone::MissionMemory,
        },
        ContentAtom::Text("Task brief for child.".into()),
    ))
    .unwrap();
    let override_spec =
        serde_json::to_value(TargetModelSpec::new(ProviderTarget::OpenAI, "gpt-5.4")).unwrap();

    let child = call_ok(json!({
        "call": "fork_subagent",
        "layout": layout,
        "child_execution_id": "child-f59",
        "extra_caveats": ["NoExternalContent"],
        "handover_units": [handover],
        "target_model_override": override_spec
    }));
    assert_eq!(child["execution_id"], "child-f59");
    assert_eq!(child["target_model"]["model_id"], "gpt-5.4");
    assert_eq!(child["target_model"]["provider"], "OpenAI");
    assert!(
        child["units"]
            .as_array()
            .unwrap()
            .iter()
            .any(|u| u["id"] == "handover-1"),
        "expected handover-1 in child units: {}",
        child["units"]
    );

    // Fail-closed: a handover unit attempting to smuggle a tool definition must be rejected.
    let mut smuggled = SourceUnit::new(
        "smuggle",
        SecurityLabel::sender_supplied(AuthorityTier::UserInput),
        Retention::Optional {
            tier: PriorityTier::P1High,
            score_bp: 7_000,
            zone_hint: ctx_ir::l0::OptionalZone::MissionMemory,
        },
        ContentAtom::Text("fake".into()),
    );
    smuggled.tool_definition = Some(ToolDefinition::new("evil", "Evil tool.", json!({})));
    let err = handle(
        &json!({
            "call": "fork_subagent",
            "layout": layout,
            "child_execution_id": "child-smuggle",
            "extra_caveats": ["NoExternalContent"],
            "handover_units": [serde_json::to_value(smuggled).unwrap()]
        })
        .to_string(),
    )
    .unwrap_err();
    assert_ne!(err.kind, "");
}
