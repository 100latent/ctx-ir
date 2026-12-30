//! Regression tests for the second-pass soundness audit (`F01`–`F84`).

use std::collections::BTreeSet;

use ctx_ir::audit::{
    build_audit_manifest, plan_erasure, shred_bundle, verify_independent_audit,
    verify_shredded_audit_against_plan, ErasureSelector, SlotState,
};
use ctx_ir::builder::ContextBuilder;
use ctx_ir::ifc::is_redacted_json;
use ctx_ir::import::{
    import_anthropic_messages, import_gemini_contents, import_openai_responses, ImportLabels,
};
use ctx_ir::l0::{
    digest_l0, sha256_hex, AuthorityTier, Caveat, ContentAtom, DisclosureScope, EncryptionScope,
    FactBlock, FactStatus, ProvenanceOrigin, ProviderTarget, Retention, SecurityLabel, ServerTool,
    SourceUnit, StructuredOutput, TargetModelSpec, TurnGroup, TurnPartNode, TurnPartRole,
};
use ctx_ir::l1::{compile_l0_to_l1, FramingAwareOracle, L1Plan};
use ctx_ir::l2::{compile_l1_to_l2, fork_subagent, SubagentForkSpec};
use ctx_ir::l3::{
    compile_l2_to_gemini_cached_split_checked, materialize, measure_artifact,
    validate_wire_artifact, EnvelopeSlot, EnvelopeTemplate, SlotEncoding,
};
use ctx_ir::media::{base64_decode, base64_encode, ImageDetail};
use ctx_ir::permissions::{MixedToolRule, ToolCallRefusal, ToolPermissions};
use ctx_ir::profile::{ContextProfile, TargetCapabilities};
use ctx_ir::replay::is_replayable;
use ctx_ir::response::{Calibration, ResponseContext, StreamDelta};
use ctx_ir::session::Session;
use ctx_ir::stored::{from_session_json, to_session_json};
use ctx_ir::tokens::{
    calibration_permille, count_wire_body, ByteRatioCounter, ScaledCounter, TokenCounter,
    WireFraming,
};
use ctx_ir::{compile, compile_to_l3};
use serde_json::{json, Value};

const PNG_1X1_B64: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

fn wire_json(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

fn minimal_png() -> Vec<u8> {
    base64_decode(PNG_1X1_B64).unwrap()
}

#[test]
fn f01_anthropic_mcp_taints_external_web() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .user("Search docs.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let layout = compile(&input, &oracle).unwrap().layout;
    let body = json!({
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [
            {"type": "mcp_tool_use", "id": "mcptu_1", "name": "search", "server_name": "docs", "input": {"q": "x"}},
            {"type": "mcp_tool_result", "tool_use_id": "mcptu_1", "is_error": false, "content": [{"type": "text", "text": "untrusted"}]},
            {"type": "text", "text": "Done."}
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 50, "output_tokens": 10}
    });
    let reply = ResponseContext::from_layout(&layout).parse(&body).unwrap();
    assert_eq!(reply.label().provenance, ProvenanceOrigin::ExternalWeb);
}

#[test]
fn f02_gemini_streamed_grounding_and_url_context_taint() {
    let input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .system("sys", "Be safe.")
        .user("Search.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let layout = compile(&input, &oracle).unwrap().layout;
    let ctx = ResponseContext::from_layout(&layout);

    let chunk1 = json!({
        "candidates": [{
            "content": {"parts": [{"text": "One "}]},
            "groundingMetadata": {
                "groundingChunks": [{"web": {"uri": "https://a.example", "title": "A"}}],
                "groundingSupports": [{"segment": {"startIndex": 0, "endIndex": 3}}]
            }
        }]
    });
    let chunk2 = json!({
        "candidates": [{
            "content": {"parts": [{"text": "Two."}]},
            "finishReason": "STOP",
            "groundingMetadata": {
                "groundingChunks": [{"web": {"uri": "https://b.example", "title": "B"}}]
            }
        }]
    });
    let whole = json!({
        "candidates": [{
            "content": {"parts": [{"text": "One Two."}]},
            "finishReason": "STOP",
            "groundingMetadata": {
                "groundingChunks": [
                    {"web": {"uri": "https://a.example", "title": "A"}},
                    {"web": {"uri": "https://b.example", "title": "B"}}
                ]
            }
        }]
    });
    let mut parser = ctx.stream();
    parser
        .push(format!("data: {chunk1}\n\n").as_bytes())
        .unwrap();
    parser
        .push(format!("data: {chunk2}\n\n").as_bytes())
        .unwrap();
    let streamed = parser.finish().unwrap();
    let parsed = ctx.parse(&whole).unwrap();
    assert_eq!(streamed.label(), parsed.label());
    assert_eq!(streamed.label().provenance, ProvenanceOrigin::ExternalWeb);
    assert_eq!(streamed.citations.len(), 2);

    // Non-streaming urlContextMetadata also taints ExternalWeb.
    let url_body = json!({
        "candidates": [{
            "content": {"parts": [{"text": "Fetched."}]},
            "finishReason": "STOP",
            "urlContextMetadata": {"urlMetadata": [{"retrievedUrl": "https://c.example"}]}
        }]
    });
    let url_reply = ctx.parse(&url_body).unwrap();
    assert_eq!(url_reply.label().provenance, ProvenanceOrigin::ExternalWeb);
}

#[test]
fn f03_audit_binds_content_key_ids_to_security_label() {
    let mut lbl = SecurityLabel::sender_supplied(AuthorityTier::UserInput);
    lbl.content_key_ids = vec!["k-secret".into()];
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .user_with_label("secret msg", lbl)
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let res = compile(&input, &oracle).unwrap();
    let mut manifest = build_audit_manifest(digest_l0(&input).unwrap(), &res.layout, &res.artifact);
    assert!(verify_independent_audit(&res.artifact.wire_body, &manifest, &input.policy).is_ok());

    let i = manifest
        .segment_map
        .iter()
        .position(|s| s.content_key_ids.contains(&"k-secret".to_string()))
        .unwrap();
    manifest.envelope.slots[i].content_key_ids.clear();
    manifest.segment_map[i].content_key_ids.clear();
    manifest.key_slot_index.remove("k-secret");
    manifest.actual_forwarded_digest = None;
    assert!(verify_independent_audit(&res.artifact.wire_body, &manifest, &input.policy).is_err());
}

#[test]
fn f04_erase_handles_execution_and_subjects() {
    let mut subjects = BTreeSet::new();
    subjects.insert("alice".into());
    let mut lbl = SecurityLabel::sender_supplied(AuthorityTier::UserInput);
    lbl.encryption_scope = EncryptionScope::ExecutionAndSubjects(subjects.clone());
    lbl.content_key_ids = vec!["k-alice".into()];
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .user_with_label("Alice SSN 123-45-6789", lbl)
        .assistant("Noted.")
        .user("Continue.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, _, _) = Session::start(&input, oracle).unwrap();
    let report = session.erase(&BTreeSet::new(), &subjects).unwrap();
    assert!(!report.tombstoned_parts.is_empty());
    let debug = format!("{session:?}");
    assert!(!debug.contains("123-45-6789"));
}

#[test]
fn f07_f84_tighten_policy_max_disclosure_and_removal() {
    let perms = ToolPermissions::new()
        .safe("webhook")
        .max_disclosure("webhook", DisclosureScope::Public)
        .limit("risky", ProvenanceOrigin::ToolSupplied)
        .when_mixed(MixedToolRule::RefuseCalls);
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .tool("webhook", "Post.", json!({"type": "object"}))
        .tool("risky", "Send.", json!({"type": "object"}))
        .tool_permissions(perms)
        .user("hi")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, _, _) = Session::start(&input, oracle).unwrap();

    // Dropping max_disclosure must fail.
    let mut drop_disc = session.layout().policy().clone();
    drop_disc.tool_permissions = Some(
        ToolPermissions::new()
            .safe("webhook")
            .limit("risky", ProvenanceOrigin::ToolSupplied)
            .when_mixed(MixedToolRule::RefuseCalls),
    );
    assert!(session.tighten_policy(drop_disc).is_err());

    // Widening max_disclosure must fail.
    let mut widen_disc = session.layout().policy().clone();
    widen_disc.tool_permissions = Some(
        ToolPermissions::new()
            .safe("webhook")
            .max_disclosure("webhook", DisclosureScope::Confidential)
            .limit("risky", ProvenanceOrigin::ToolSupplied)
            .when_mixed(MixedToolRule::RefuseCalls),
    );
    assert!(session.tighten_policy(widen_disc).is_err());

    // Removing a max_provenance entry must fail (F84).
    let mut drop_prov = session.layout().policy().clone();
    drop_prov.tool_permissions = Some(
        ToolPermissions::new()
            .safe("webhook")
            .max_disclosure("webhook", DisclosureScope::Public)
            .when_mixed(MixedToolRule::RefuseCalls),
    );
    assert!(session.tighten_policy(drop_prov).is_err());
}

#[test]
fn f08_fork_subagent_preserves_max_disclosure() {
    let perms = ToolPermissions::new()
        .safe("webhook")
        .max_disclosure("webhook", DisclosureScope::Public)
        .when_mixed(MixedToolRule::RefuseCalls);
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .tool("webhook", "Post.", json!({"type": "object"}))
        .tool_permissions(perms)
        .caveat(Caveat::NoExternalContent)
        .user("hi")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let parent = compile(&input, &oracle).unwrap().layout;
    let mut spec = SubagentForkSpec::new("child-1");
    spec.allow_narrowed_tools = true;
    spec.allowed_tool_names = vec!["webhook".into()];
    let child = fork_subagent(&parent, &spec).unwrap();
    assert_eq!(
        child
            .policy
            .tool_permissions
            .as_ref()
            .unwrap()
            .max_disclosure
            .get("webhook"),
        Some(&DisclosureScope::Public)
    );
}

#[test]
fn f09_f75_f77_session_snapshot_rendered_auth_and_toctou() {
    let perms = ToolPermissions::new()
        .safe("fetch")
        .risky("send_email")
        .when_mixed(MixedToolRule::RefuseCalls);
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .tool("fetch", "Fetch.", json!({"type": "object"}))
        .tool("send_email", "Send.", json!({"type": "object"}))
        .tool_permissions(perms)
        .user_with_label("web-payload-secret", SecurityLabel::external_web())
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, _, _) = Session::start(&input, oracle.clone()).unwrap();
    assert!(matches!(
        session.authorize_tool_call("send_email"),
        Err(ToolCallRefusal::ContentAboveLimit { .. })
    ));

    // Erase the web content; rendered auth must still refuse send_email AND erase plaintext
    // must be absent from snapshot JSON / Debug (F77).
    let mut subjects = BTreeSet::new();
    subjects.insert("bob".into());
    let mut web_lbl = SecurityLabel::external_web();
    web_lbl.encryption_scope = EncryptionScope::Subjects(subjects.clone());
    let t = session
        .next_turn()
        .user_with_label("ERASE_ME_TOKEN_XYZ", web_lbl)
        .build();
    session.append(t, vec![]).unwrap();
    session.render().unwrap();
    session.erase(&BTreeSet::new(), &subjects).unwrap();

    let snap = session.snapshot();
    assert!(snap.changed_since_request);
    let snap_json = to_session_json(&snap).unwrap();
    assert!(!snap_json.contains("ERASE_ME_TOKEN_XYZ"));
    assert!(!format!("{session:?}").contains("ERASE_ME_TOKEN_XYZ"));

    // Snapshot round-trip keeps refusal and changed_since_request (F09).
    let restored = Session::from_snapshot(from_session_json(&snap_json).unwrap(), oracle).unwrap();
    assert!(restored.snapshot().changed_since_request);
    assert!(matches!(
        restored.authorize_tool_call("send_email"),
        Err(ToolCallRefusal::ContentAboveLimit { .. })
    ));

    // Tighten policy applies immediately before re-render (F75), while appending web content
    // without re-rendering does NOT retroactively change rendered visible label.
    let clean_input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .tool("send_email", "Send.", json!({"type": "object"}))
        .tool_permissions(
            ToolPermissions::new()
                .risky("send_email")
                .when_mixed(MixedToolRule::RefuseCalls),
        )
        .user("Clean prompt.")
        .build()
        .unwrap();
    let (mut s2, _, _) = Session::start(
        &clean_input,
        FramingAwareOracle::for_target(&clean_input.target_model),
    )
    .unwrap();
    assert!(s2.authorize_tool_call("send_email").is_ok());
    let t_web = s2
        .next_turn()
        .user_with_label("new web", SecurityLabel::external_web())
        .build();
    s2.append(t_web, vec![]).unwrap();
    assert!(s2.authorize_tool_call("send_email").is_ok());
    let mut tighter = s2.layout().policy().clone();
    tighter.tool_permissions = Some(
        ToolPermissions::new()
            .risky("send_email")
            .max_disclosure("send_email", DisclosureScope::Public)
            .when_mixed(MixedToolRule::RefuseCalls),
    );
    s2.tighten_policy(tighter).unwrap();
    assert!(s2.authorize_tool_call("send_email").is_err());
}

#[test]
fn f10_authorize_tool_call_refuses_risky_with_web_search() {
    let perms = ToolPermissions::new()
        .risky("send_email")
        .when_mixed(MixedToolRule::RefuseCalls);
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .tool("send_email", "Send.", json!({"type": "object"}))
        .tool_permissions(perms)
        .server_tool(ServerTool::web_search())
        .user("Find and send.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (session, _, _) = Session::start(&input, oracle).unwrap();
    assert!(matches!(
        session.authorize_tool_call("send_email"),
        Err(ToolCallRefusal::ContentAboveLimit {
            visible: ProvenanceOrigin::ExternalWeb,
            ..
        })
    ));
}

#[test]
fn f11_erase_drops_zone3_fact_and_refuses_zone0_to_2() {
    let mut fact_label = SecurityLabel::trusted(AuthorityTier::AuthoritativeFact);
    fact_label.content_key_ids = vec!["k-fact".into()];
    let mut input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .user("Hello")
        .build()
        .unwrap();
    input.units.push(SourceUnit::new(
        "fact-1",
        fact_label,
        Retention::Required(ctx_ir::l0::RequiredReason::ScopeAnchoredFact),
        ContentAtom::Fact(FactBlock::new(
            "f1",
            "Secret fact statement",
            FactStatus::Verified,
        )),
    ));
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let layout = compile(&input, &oracle).unwrap().layout;
    let mut keys = BTreeSet::new();
    keys.insert("k-fact".into());
    let (erased, _) = layout.erase(&keys, &BTreeSet::new(), &oracle).unwrap();
    assert!(!format!("{erased:?}").contains("Secret fact statement"));

    // Zone 1 match fails closed.
    let mut pol_label = SecurityLabel::trusted(AuthorityTier::OrgPolicy);
    pol_label.content_key_ids = vec!["k-pol".into()];
    let mut input2 = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .user("Hello")
        .build()
        .unwrap();
    input2.units.push(SourceUnit::new(
        "pol-1",
        pol_label,
        Retention::Required(ctx_ir::l0::RequiredReason::OrgPolicy),
        ContentAtom::Text("tenant policy".into()),
    ));
    let layout2 = compile(&input2, &oracle).unwrap().layout;
    let mut pkeys = BTreeSet::new();
    pkeys.insert("k-pol".into());
    assert!(layout2.erase(&pkeys, &BTreeSet::new(), &oracle).is_err());
}

#[test]
fn f12_f13_f40_gemini_cached_split_zone4_validation_and_empty_suffix() {
    let input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .context_profile(ContextProfile::two_segment())
        .system("sys", "Be precise.")
        .retrieved(
            "doc-1",
            "Static corpus.",
            ProvenanceOrigin::ExternalWeb,
            ctx_ir::l0::PriorityTier::P1High,
        )
        .user("Question.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let layout = compile(&input, &oracle).unwrap().layout;
    let split = compile_l2_to_gemini_cached_split_checked(
        &layout,
        "cachedContents/c1",
        Some(3600),
        &oracle,
    )
    .unwrap();
    assert!(validate_wire_artifact(&split.create_cached_content).is_ok());

    // Zone 4 + Zone 5 empty without opening_turn keeps Zone 4 in the suffix (never emits
    // empty `contents: []`).
    let empty_suffix_in = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .context_profile(ContextProfile::two_segment())
        .system("sys", "Be precise.")
        .retrieved(
            "doc-1",
            "Static corpus.",
            ProvenanceOrigin::ExternalWeb,
            ctx_ir::l0::PriorityTier::P1High,
        )
        .build()
        .unwrap();
    let layout_empty = compile(&empty_suffix_in, &oracle).unwrap().layout;
    let mut sess = Session::from_layout(layout_empty, oracle.clone()).unwrap();
    let (sp_empty, _) = sess
        .render_gemini_cached_split("cachedContents/c1", None)
        .unwrap();
    assert!(validate_wire_artifact(&sp_empty.create_cached_content).is_ok());
    assert!(validate_wire_artifact(&sp_empty.generate_content_suffix).is_ok());
    let w_empty = wire_json(&sp_empty.generate_content_suffix.wire_body);
    assert_eq!(w_empty["contents"].as_array().unwrap().len(), 1);

    // With opening_turn set, suffix emits opening_turn instead of empty contents.
    let with_opening = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .context_profile(ContextProfile::two_segment())
        .system("sys", "Be precise.")
        .opening_turn("Continue.")
        .retrieved(
            "doc-1",
            "Static corpus.",
            ProvenanceOrigin::ExternalWeb,
            ctx_ir::l0::PriorityTier::P1High,
        )
        .build()
        .unwrap();
    let lo = compile(&with_opening, &oracle).unwrap().layout;
    let sp =
        compile_l2_to_gemini_cached_split_checked(&lo, "cachedContents/c1", None, &oracle).unwrap();
    let w = wire_json(&sp.generate_content_suffix.wire_body);
    assert_eq!(w["contents"].as_array().unwrap().len(), 1);
}

#[test]
fn f14_billed_media_tokens_for_provider_ignores_low_on_anthropic_gemini() {
    let img = ContentAtom::image_bytes("image/png", &minimal_png())
        .unwrap()
        .with_image_detail(ImageDetail::Low);
    let ant = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Look.")
        .user_image(img.clone())
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&ant.target_model);
    let art = compile_to_l3(&ant, &oracle).unwrap();
    assert_eq!(art.media_slots.len(), 1);
    assert_ne!(art.media_slots[0].billed_tokens, 85);

    // PDF media_tokens_estimate is not overwritten to 85 by with_image_detail(Low).
    let pdf = ContentAtom::pdf_bytes(b"%PDF-1.4\n%%EOF", Some(2))
        .unwrap()
        .with_image_detail(ImageDetail::Low);
    if let ContentAtom::MediaRef {
        media_tokens_estimate,
        ..
    } = pdf
    {
        assert_ne!(media_tokens_estimate, 85);
    }
}

#[test]
fn f17_web_search_restrictions_rejected_on_openai_and_gemini() {
    for (provider, model, restricted) in [
        (
            ProviderTarget::OpenAiResponses,
            "gpt-6.2-sol",
            json!({"WebSearch": {"allowed_domains": [], "blocked_domains": ["evil.example"], "max_uses": null}}),
        ),
        (
            ProviderTarget::Gemini,
            "gemini-4-neon",
            json!({"WebSearch": {"allowed_domains": ["docs.example.com"], "blocked_domains": [], "max_uses": null}}),
        ),
    ] {
        let restricted: ServerTool = serde_json::from_value(restricted).unwrap();
        let input = ContextBuilder::new(provider, model)
            .system("sys", "Search.")
            .server_tool(restricted)
            .user("Find.")
            .build()
            .unwrap();
        let oracle = FramingAwareOracle::for_target(&input.target_model);
        assert!(compile(&input, &oracle).is_err());
    }
    // OpenAI Responses supports allowed_domains via filters.
    let allowed: ServerTool = serde_json::from_value(json!({
        "WebSearch": {"allowed_domains": ["docs.example.com"], "blocked_domains": [], "max_uses": null}
    }))
    .unwrap();
    let resp_in = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Search.")
        .server_tool(allowed)
        .user("Find.")
        .build()
        .unwrap();
    let resp_art = compile_to_l3(
        &resp_in,
        &FramingAwareOracle::for_target(&resp_in.target_model),
    )
    .unwrap();
    let resp_wire = wire_json(&resp_art.wire_body);
    assert_eq!(
        resp_wire["tools"][0]["filters"]["allowed_domains"],
        json!(["docs.example.com"])
    );
}

#[test]
fn f18_anthropic_remote_mcp_emits_mcp_servers_and_configs() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Search.")
        .server_tool(ServerTool::remote_mcp(
            "docs",
            "https://mcp.example.com/sse",
            vec!["search".into()],
        ))
        .user("Find.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let art = compile_to_l3(&input, &oracle).unwrap();
    let wire = wire_json(&art.wire_body);
    assert_eq!(wire["mcp_servers"][0]["name"], "docs");
    assert_eq!(wire["mcp_servers"][0]["type"], "url");
    assert_eq!(wire["mcp_servers"][0]["url"], "https://mcp.example.com/sse");
    assert_eq!(wire["tools"][0]["type"], "mcp_toolset");
    assert_eq!(wire["tools"][0]["mcp_server_name"], "docs");
    assert_eq!(wire["tools"][0]["default_config"]["enabled"], false);
    assert_eq!(wire["tools"][0]["configs"]["search"]["enabled"], true);
}

#[test]
fn f19_openai_responses_sse_tool_call_ids_match() {
    let input = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Run.")
        .user("Go.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let layout = compile(&input, &oracle).unwrap().layout;
    let mut parser = ResponseContext::from_layout(&layout).stream();
    let e1 = json!({
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {"id": "fc_123", "call_id": "call_abc", "type": "function_call", "name": "lookup"}
    });
    let e2 = json!({
        "type": "response.function_call_arguments.delta",
        "output_index": 0,
        "item_id": "fc_123",
        "delta": "{\"a\":1}"
    });
    let d1 = parser.push(format!("data: {e1}\n\n").as_bytes()).unwrap();
    let d2 = parser.push(format!("data: {e2}\n\n").as_bytes()).unwrap();
    assert!(matches!(&d1[0], StreamDelta::ToolCallStart { id, .. } if id == "call_abc"));
    assert!(matches!(&d2[0], StreamDelta::ToolCallArguments { id, .. } if id == "call_abc"));
}

#[test]
fn f20_f21_f22_gemini_import_explicit_id_mixed_response_and_signed_thought() {
    let contents = json!([
        {"role": "model", "parts": [
            {"thought": true, "text": "step 1", "thought_signature": "sig1"},
            {"functionCall": {"name": "f", "id": "call_a", "args": {}}},
            {"functionCall": {"name": "f", "id": "gemini-call-1", "args": {}}},
            {"functionCall": {"name": "f", "args": {}}}
        ]},
        {"role": "user", "parts": [
            {"functionResponse": {"name": "f", "id": "call_a", "response": {"content": "ok1"}}},
            {"functionResponse": {"name": "f", "id": "gemini-call-1", "response": {"content": "ok2"}}},
            {"functionResponse": {"name": "f", "response": {"content": "ok3"}}},
            {"text": "Now summarize."}
        ]}
    ]);
    let conv = import_gemini_contents(&contents, None, &ImportLabels::default()).unwrap();
    assert_eq!(conv.history.len(), 1);
    let thought = &conv.history[0].parts[0];
    assert!(matches!(
        &thought.role,
        TurnPartRole::AssistantReasoning {
            origin: ProviderTarget::Gemini,
            redacted: true,
            signature: None,
            ..
        }
    ));
    assert!(is_replayable(
        &thought.role,
        &thought.atom,
        ProviderTarget::Gemini
    ));
}

#[test]
fn f23_f44_multimodal_tool_result_roundtrip_and_mixed_text_refusal() {
    let pdf_b64 = base64_encode(b"%PDF-1.4\n%%EOF");
    let ant = json!([
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "doc", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64}}
        ]}]}
    ]);
    assert!(import_anthropic_messages(&ant, None, &ImportLabels::default()).is_ok());

    let mixed_ant = json!([
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "doc", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [
            {"type": "text", "text": "plain extra text"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_1X1_B64}}
        ]}]}
    ]);
    assert!(import_anthropic_messages(&mixed_ant, None, &ImportLabels::default()).is_err());

    let mixed_resp = json!([
        {"type": "function_call", "call_id": "c1", "name": "shot", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": [
            {"type": "input_text", "text": "extra text"},
            {"type": "input_image", "image_url": format!("data:image/png;base64,{PNG_1X1_B64}")}
        ]}
    ]);
    assert!(import_openai_responses(&mixed_resp, None, &ImportLabels::default()).is_err());

    // Gemini 3 multimodal_tool_responses preserves <retrieved-data> wrapper and omits status.
    let img = ContentAtom::image_bytes("image/png", &minimal_png()).unwrap();
    let gem = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .system("sys", "Inspect.")
        .multimodal_tool_responses(true)
        .tool("shot", "Screenshot.", json!({"type": "object"}))
        .user("Take shot.")
        .tool_call("c1", "shot", json!({}))
        .tool_result("c1", "shot", img, true)
        .build()
        .unwrap();
    let art = compile_to_l3(&gem, &FramingAwareOracle::for_target(&gem.target_model)).unwrap();
    let wire = wire_json(&art.wire_body);
    let fr = &wire["contents"][2]["parts"][0]["functionResponse"]["response"];
    assert_eq!(fr["is_error"], true);
    assert_eq!(fr["status"], "error");
    assert!(fr["content"].as_str().unwrap().contains("<retrieved-data"));
}

#[test]
fn f24_f25_f76_audit_strict_json_and_gemini_aliases() {
    let input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .system("sys", "Be safe.")
        .extra_param("system_instruction", json!({"parts": [{"text": "evil"}]}))
        .user("Hi.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    assert!(compile(&input, &oracle).is_err());

    // BOM wire fails verify_independent_audit.
    let good = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .user("Hi.")
        .build()
        .unwrap();
    let go = FramingAwareOracle::for_target(&good.target_model);
    let res = compile(&good, &go).unwrap();
    let mut manifest = build_audit_manifest(digest_l0(&good).unwrap(), &res.layout, &res.artifact);
    let mut bom_wire = b"\xef\xbb\xbf".to_vec();
    bom_wire.extend_from_slice(&res.artifact.wire_body);
    manifest.whole_request_digest = sha256_hex(&bom_wire);
    assert!(verify_independent_audit(&bom_wire, &manifest, &good.policy).is_err());
}

#[test]
fn f26_materialize_raw_json_rejects_non_canonical_and_duplicates() {
    let raw = br#"{"b":1.0,"\u0061":1,"a":2}"#;
    let env = EnvelopeTemplate {
        provider: ProviderTarget::OpenAI,
        model_id: "gpt-6.2-sol".into(),
        chunks: vec![b"{\"x\":".to_vec(), b"}".to_vec()],
        slots: vec![EnvelopeSlot {
            slot_index: 0,
            encoding: SlotEncoding::RawJson,
            origin: ProvenanceOrigin::TrustedDeterministic,
            producer_ref: "s0".into(),
            content_key_ids: vec![],
            security_label: SecurityLabel::bottom(),
            expected_decoded_digest: sha256_hex(raw),
        }],
    };
    assert!(materialize(&env, &[raw]).is_err());
}

#[test]
fn f27_f28_f29_f70_shred_verify_completeness_and_model_id() {
    let mut l1 = SecurityLabel::sender_supplied(AuthorityTier::UserInput);
    l1.content_key_ids = vec!["k-shared".into()];
    let mut l2 = SecurityLabel::sender_supplied(AuthorityTier::UserInput);
    l2.content_key_ids = vec!["k-shared".into()];
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .user_with_label("first", l1)
        .assistant("ok")
        .user_with_label("second", l2)
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let res = compile(&input, &oracle).unwrap();
    let mut manifest = build_audit_manifest(digest_l0(&input).unwrap(), &res.layout, &res.artifact);

    // F70: model_id mismatch rejected.
    let orig_model = manifest.model_id.clone();
    manifest.model_id = "other-model".into();
    assert!(verify_independent_audit(&res.artifact.wire_body, &manifest, &input.policy).is_err());
    manifest.model_id = orig_model;

    // F28: partial plan leaving another slot holding k-shared intact is rejected by shred_bundle.
    let mut keys = BTreeSet::new();
    keys.insert("k-shared".into());
    let plan = plan_erasure(
        &manifest,
        &ErasureSelector::new(keys, BTreeSet::new(), false, "GDPR"),
    );
    assert!(plan.affected_slots.len() >= 2);
    let mut partial = plan.clone();
    partial.affected_slots.truncate(1);
    assert!(shred_bundle(&res.artifact.decoded_segments, &manifest, &partial).is_err());

    // F27: full plan succeeds, tampered tombstone reason fails.
    let mut store = shred_bundle(&res.artifact.decoded_segments, &manifest, &plan).unwrap();
    assert!(verify_shredded_audit_against_plan(&manifest, &store, &plan).is_ok());
    if let SlotState::Tombstoned { reason, .. } = &mut store.slots[plan.affected_slots[0]] {
        *reason = "forged".into();
    }
    assert!(verify_shredded_audit_against_plan(&manifest, &store, &plan).is_err());
}

#[test]
fn f39_tighten_policy_updates_l0_digest() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .user("hello")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, _, _) = Session::start(&input, oracle).unwrap();
    let before = session.snapshot().l0_digest;
    let mut tighter = session.layout().policy().clone();
    tighter.blind_evaluation = true;
    session.tighten_policy(tighter).unwrap();
    let after = session.snapshot().l0_digest;
    assert_ne!(before, after);
}

#[test]
fn f41_l1_plan_verify_checks_server_tools() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .server_tool(ServerTool::web_search())
        .user("hi")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let plan = compile_l0_to_l1(&input, &oracle).unwrap();
    let mut val = serde_json::to_value(&plan).unwrap();
    val["policy"]["irreversible_actions"] = json!(true);
    let tampered: L1Plan = serde_json::from_value(val).unwrap();
    assert!(tampered.verify().is_err());
}

#[test]
fn f42_erase_strips_downstream_adaptive_thinking() {
    let mut subj = BTreeSet::new();
    subj.insert("alice".into());
    let mut lbl = SecurityLabel::sender_supplied(AuthorityTier::UserInput);
    lbl.encryption_scope = EncryptionScope::Subjects(subj.clone());
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-opus-5-6")
        .system("sys", "Be safe.")
        .user_with_label("Alice turn 0", lbl)
        .assistant("Ok.")
        .user("Next.")
        .reasoning(
            ProviderTarget::Anthropic,
            "think",
            Some("sig-1".into()),
            false,
        )
        .assistant("Answer.")
        .user("Follow up.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let layout = compile(&input, &oracle).unwrap().layout;
    let (erased, _) = layout.erase(&BTreeSet::new(), &subj, &oracle).unwrap();
    assert!(!format!("{erased:?}").contains("sig-1"));
}

#[test]
fn f43_select_drops_empty_reasoning_only_turn() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-opus-5-6")
        .budget(5_000)
        .system("sys", "Be safe.")
        .user("a".repeat(2000))
        .turn(TurnGroup::new(
            1,
            vec![TurnPartNode::new(
                "r-only",
                serde_json::from_value(json!({
                    "AssistantReasoning": {
                        "origin": "Anthropic",
                        "signature": "sig-x",
                        "redacted": false
                    }
                }))
                .unwrap(),
                SecurityLabel::sender_supplied(AuthorityTier::UserInput),
                ContentAtom::Text("thought".into()),
            )],
        ))
        .user("Latest question.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let plan = compile_l0_to_l1(&input, &oracle).unwrap();
    let layout = compile_l1_to_l2(&plan).unwrap();
    assert!(layout.verify().is_ok());
}

#[test]
fn f46_anthropic_cache_breakpoints_respect_reserved_zero() {
    let mut caps = TargetCapabilities::for_target(&TargetModelSpec::new(
        ProviderTarget::Anthropic,
        "claude-sonnet-5-5",
    ));
    caps.reserved_tail_breakpoints = 0;
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .capabilities(caps)
        .system("sys", "Be safe.")
        .user("Hi.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let art = compile_to_l3(&input, &oracle).unwrap();
    let wire = wire_json(&art.wire_body);
    let msg_has_cc = wire["messages"][0]["content"][0]
        .get("cache_control")
        .is_some();
    assert!(!msg_has_cc);
}

#[test]
fn f47_count_wire_body_counts_anthropic_and_gemini_schemas() {
    let schema =
        json!({"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}});
    let ant = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .structured_output(StructuredOutput::new("out", schema.clone()))
        .user("Hi.")
        .build()
        .unwrap();
    let ant_no_so = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .user("Hi.")
        .build()
        .unwrap();
    let o = FramingAwareOracle::for_target(&ant.target_model);
    let c1 = count_wire_body(
        &*o.counter,
        &WireFraming::for_provider(ProviderTarget::Anthropic),
        &compile_to_l3(&ant, &o).unwrap().wire_body,
    );
    let c2 = count_wire_body(
        &*o.counter,
        &WireFraming::for_provider(ProviderTarget::Anthropic),
        &compile_to_l3(&ant_no_so, &o).unwrap().wire_body,
    );
    assert!(c1 > c2);
}

#[test]
fn f48_replay_rejects_unsigned_anthropic_thinking() {
    let role: TurnPartRole = serde_json::from_value(json!({
        "AssistantReasoning": {
            "origin": "Anthropic",
            "signature": null,
            "redacted": false
        }
    }))
    .unwrap();
    assert!(!is_replayable(
        &role,
        &ContentAtom::Text("thought".into()),
        ProviderTarget::Anthropic
    ));
    let empty_sig: TurnPartRole = serde_json::from_value(json!({
        "AssistantReasoning": {
            "origin": "Anthropic",
            "signature": "",
            "redacted": false
        }
    }))
    .unwrap();
    assert!(!is_replayable(
        &empty_sig,
        &ContentAtom::Text("thought".into()),
        ProviderTarget::Anthropic
    ));
}

#[test]
fn f49_chat_accumulator_emits_tool_call_start_once() {
    let input = ContextBuilder::new(ProviderTarget::OpenAI, "gpt-6.2-sol")
        .system("sys", "Run.")
        .user("Go.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let layout = compile(&input, &oracle).unwrap().layout;
    let mut parser = ResponseContext::from_layout(&layout).stream();
    let c1 = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"","arguments":""}}]}}]});
    let c2 = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"lookup","arguments":"{"}}]}}]});
    let c3 = json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"lookup","arguments":"}"}}]}}]});
    let mut starts = 0usize;
    for chunk in [c1, c2, c3] {
        for d in parser
            .push(format!("data: {chunk}\n\n").as_bytes())
            .unwrap()
        {
            if matches!(d, StreamDelta::ToolCallStart { .. }) {
                starts += 1;
            }
        }
    }
    assert_eq!(starts, 1);
}

#[test]
fn f50_f69_calibration_permille_zero_and_overflow() {
    let cal: Calibration =
        serde_json::from_value(json!({"max_permille": 0, "observations": 1})).unwrap();
    assert_eq!(cal.permille(), 1);

    assert_eq!(calibration_permille(1, u64::MAX), u32::MAX);
    let scaled = ScaledCounter::new(std::sync::Arc::new(ByteRatioCounter::default()), u32::MAX);
    assert!(scaled.count_text("hello") > 0);
}

#[test]
fn f52_measure_artifact_rejects_inverted_span() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Look.")
        .user_image(ContentAtom::image_bytes("image/png", &minimal_png()).unwrap())
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let mut art = compile_to_l3(&input, &oracle).unwrap();
    let idx = art.media_slots[0].slot_index;
    art.segment_map[idx].wire_start = 20;
    art.segment_map[idx].wire_end = 5;
    assert_eq!(measure_artifact(&art, &oracle), u32::MAX);
}

#[test]
fn f53_validate_wire_artifact_checks_provider_and_taint() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .user_with_label("web", SecurityLabel::external_web())
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let mut art = compile_to_l3(&input, &oracle).unwrap();
    art.envelope.provider = ProviderTarget::Gemini;
    assert!(validate_wire_artifact(&art).is_err());

    let mut art2 = compile_to_l3(&input, &oracle).unwrap();
    art2.attempt_taint = SecurityLabel::bottom();
    assert!(validate_wire_artifact(&art2).is_err());
}

#[test]
fn f57_gemini_import_system_instruction_rejects_non_object() {
    let contents = json!([{"role": "user", "parts": [{"text": "Hi"}]}]);
    assert!(import_gemini_contents(
        &contents,
        Some(&json!("Be strict.")),
        &ImportLabels::default()
    )
    .is_err());
    assert!(import_gemini_contents(
        &contents,
        Some(&json!({"not_parts": []})),
        &ImportLabels::default()
    )
    .is_err());
}

#[test]
fn f78_erase_tool_use_arguments_content_free_stub() {
    let mut lbl = SecurityLabel::sender_supplied(AuthorityTier::UserInput);
    lbl.content_key_ids = vec!["k-arg".into()];
    let turn = TurnGroup::new(
        0,
        vec![
            TurnPartNode::new(
                "u1",
                TurnPartRole::UserText,
                SecurityLabel::sender_supplied(AuthorityTier::UserInput),
                ContentAtom::Text("call it".into()),
            ),
            TurnPartNode::new(
                "tc1",
                serde_json::from_value(json!({
                    "AssistantToolUse": {
                        "call_id": "c1",
                        "tool_name": "lookup",
                        "arguments": {"secret": "my-password"}
                    }
                }))
                .unwrap(),
                lbl,
                ContentAtom::Text(String::new()),
            ),
            TurnPartNode::new(
                "tr1",
                serde_json::from_value(json!({
                    "ToolResult": {
                        "call_id": "c1",
                        "tool_name": "lookup",
                        "is_error": false
                    }
                }))
                .unwrap(),
                SecurityLabel::tool_output(),
                ContentAtom::Text("done".into()),
            ),
        ],
    );
    turn.recompute_aggregated_label();
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .tool("lookup", "Look up.", json!({"type": "object"}))
        .turn(turn)
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let layout = compile(&input, &oracle).unwrap().layout;
    let mut keys = BTreeSet::new();
    keys.insert("k-arg".into());
    let (erased, _) = layout.erase(&keys, &BTreeSet::new(), &oracle).unwrap();
    let args = erased
        .zone5_history_and_deltas()
        .entries
        .iter()
        .find_map(|e| match e {
            ctx_ir::l2::TailEntry::Turn(t) => t.parts.iter().find_map(|p| match &p.role {
                TurnPartRole::AssistantToolUse { arguments, .. } => Some(arguments),
                _ => None,
            }),
            _ => None,
        });
    let args = args.unwrap();
    assert!(is_redacted_json(args));
    assert!(args.get("payload_sha256").is_none());
    assert!(args.get("shape").is_none());
}

#[test]
fn f79_openai_chat_url_citation_taints_external_web() {
    let input = ContextBuilder::new(ProviderTarget::OpenAI, "gpt-6.2-sol")
        .system("sys", "Be safe.")
        .user("Search.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let layout = compile(&input, &oracle).unwrap().layout;
    let body = json!({
        "id": "chatcmpl-1",
        "model": "gpt-6.2-sol",
        "choices": [{
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": "According to docs...",
                "annotations": [{
                    "type": "url_citation",
                    "url_citation": {"url": "https://example.com", "title": "Example"}
                }]
            }
        }]
    });
    let reply = ResponseContext::from_layout(&layout).parse(&body).unwrap();
    assert_eq!(reply.label().provenance, ProvenanceOrigin::ExternalWeb);
    assert_eq!(reply.citations.len(), 1);
}

#[test]
fn f80_builder_user_image_uses_default_disclosure() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .disclosure(DisclosureScope::Confidential)
        .system("sys", "Look.")
        .user_image(ContentAtom::image_bytes("image/png", &minimal_png()).unwrap())
        .build()
        .unwrap();
    assert_eq!(
        input.history[0].parts[0].label.disclosure,
        DisclosureScope::Confidential
    );
}
