use ctx_ir::import::{import_anthropic_messages, import_gemini_contents, ImportLabels};
use ctx_ir::l0::{
    AuthorityTier, Caveat, ContentAtom, DisclosureScope, EncryptionScope, FactBlock, FactStatus,
    L0ContextInput, PriorityTier, ProvenanceOrigin, ProviderTarget, RequiredReason, Retention,
    SecurityLabel, SourceUnit, TurnGroup, TurnPartNode, TurnPartRole,
};
use ctx_ir::permissions::{MixedToolRule, ToolPermissions};
use ctx_ir::prelude::*;
use ctx_ir::profile::{ContextProfile, TargetCapabilities};
use ctx_ir::stored::{
    from_hmac_signed_json, from_hmac_signed_session_json, hmac_sha256_hex, to_hmac_signed_json,
    to_hmac_signed_session_json, verify_hmac_sha256_hex, StoredLayoutError,
};
use ctx_ir::{compile, compile_l2_to_gemini_cached_split_checked, SubagentForkSpec};
use serde_json::{json, Value};
use std::collections::BTreeSet;

fn wire_json(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

#[test]
fn erase_handles_execution_and_subjects_zone3_zone0_fail_closed_and_opaque_tool_args() {
    let mut alice = BTreeSet::new();
    alice.insert("alice".to_owned());

    let mut fact_label = SecurityLabel::bottom();
    fact_label.authority = AuthorityTier::AuthoritativeFact;
    fact_label.content_key_ids = vec!["k-fact".to_owned()];
    fact_label.encryption_scope = EncryptionScope::ExecutionAndSubjects(alice.clone());

    let mut call_label = SecurityLabel::sender_supplied(AuthorityTier::UserInput);
    call_label.content_key_ids = vec!["k-call".to_owned()];
    call_label.encryption_scope = EncryptionScope::ExecutionAndSubjects(alice.clone());

    let mut input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be concise.")
        .tool("lookup", "Lookup.", json!({"type": "object"}))
        .build()
        .unwrap();

    let mut fact_unit = SourceUnit::new(
        "fact-alice",
        fact_label,
        Retention::Required(RequiredReason::ScopeAnchoredFact),
        ContentAtom::Fact(FactBlock::new(
            "fact-alice",
            "Alice SSN 123-45-6789.",
            FactStatus::Verified,
        )),
    );
    fact_unit.verifiable_claim = true;
    input.units.push(fact_unit);

    input.history.push(TurnGroup::new(
        0,
        vec![
            TurnPartNode::new(
                "u0",
                TurnPartRole::UserText,
                SecurityLabel::sender_supplied(AuthorityTier::UserInput),
                "Find Alice.",
            ),
            TurnPartNode::new(
                "c0",
                TurnPartRole::AssistantToolUse {
                    call_id: "call_1".to_owned(),
                    tool_name: "lookup".to_owned(),
                    arguments: json!({"secret_ssn": "123-45-6789"}),
                },
                call_label,
                "",
            ),
            TurnPartNode::new(
                "r0",
                TurnPartRole::ToolResult {
                    call_id: "call_1".to_owned(),
                    tool_name: "lookup".to_owned(),
                    is_error: false,
                },
                SecurityLabel::tool_output(),
                "ok",
            ),
        ],
    ));

    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, _req, _receipt) = Session::start(&input, oracle.clone()).unwrap();
    let report = session.erase(&BTreeSet::new(), &alice).unwrap();
    assert_eq!(report.removed_zone3_facts, vec!["fact-alice"]);
    assert!(report.erased_keys.contains("k-fact"));
    assert!(report.erased_keys.contains("k-call"));

    let (after_req, _) = session.render().unwrap();
    let body = String::from_utf8(after_req.wire_body).unwrap();
    assert!(!body.contains("Alice SSN"));
    assert!(!body.contains("123-45-6789"));
    assert!(!body.contains("payload_sha256"));
    assert!(body.contains("\\\"redacted\\\":true") || body.contains("\"redacted\":true"));

    // Zone 0-2 trusted units matching erased keys/subjects must fail closed.
    let mut bad_input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .user("hi")
        .build()
        .unwrap();
    let mut sys_label = SecurityLabel::bottom();
    sys_label.content_key_ids = vec!["k-sys".to_owned()];
    bad_input.units.push(SourceUnit::new(
        "sys-secret",
        sys_label,
        Retention::Required(RequiredReason::SystemLayer),
        "secret system prompt",
    ));
    let (mut bad_session, _, _) = Session::start(&bad_input, oracle).unwrap();
    let mut keys = BTreeSet::new();
    keys.insert("k-sys".to_owned());
    assert!(bad_session.erase(&keys, &BTreeSet::new()).is_err());
}

#[test]
fn fork_preserves_max_disclosure_and_tighten_policy_rejects_widening() {
    let perms = ToolPermissions::new()
        .safe("fetch")
        .max_disclosure("fetch", DisclosureScope::Public)
        .risky("send_email")
        .when_mixed(MixedToolRule::RefuseCalls);

    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .disclosure(DisclosureScope::Public)
        .system("sys", "Be helpful.")
        .tool("fetch", "Fetch.", json!({"type": "object"}))
        .tool("send_email", "Send email.", json!({"type": "object"}))
        .tool_permissions(perms)
        .user("Start.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, _, _) = Session::start(&input, oracle.clone()).unwrap();

    let spec = SubagentForkSpec::new("child-1")
        .allow_tools(["fetch"])
        .with_disclosable_only()
        .force_irreversible_actions();
    let child_l0 = session.fork(&spec).unwrap();
    let child_perms = child_l0.policy.tool_permissions.as_ref().unwrap();
    assert_eq!(
        child_perms.max_disclosure.get("fetch"),
        Some(&DisclosureScope::Public)
    );
    assert!(!child_perms.max_disclosure.contains_key("send_email"));

    // ContextBuilder::from_input lets callers add a prompt and start the child session.
    let child_input = ContextBuilder::from_input(child_l0)
        .disclosure(DisclosureScope::Public)
        .user("Summarize public docs.")
        .build()
        .unwrap();
    let (_child_session, child_req, _) = Session::start(&child_input, oracle).unwrap();
    assert!(!child_req.wire_body.is_empty());

    // tighten_policy must reject removing or widening max_disclosure.
    let mut dropped = session.layout().to_l0_input().unwrap().policy;
    dropped
        .tool_permissions
        .as_mut()
        .unwrap()
        .max_disclosure
        .remove("fetch");
    assert!(session.tighten_policy(dropped).is_err());

    let mut widened = session.layout().to_l0_input().unwrap().policy;
    widened
        .tool_permissions
        .as_mut()
        .unwrap()
        .max_disclosure
        .insert("fetch".to_owned(), DisclosureScope::Internal);
    assert!(session.tighten_policy(widened).is_err());
}

#[test]
fn disclosure_applies_to_user_media_and_turn_builder_lineage_works_atomically() {
    let png = [
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08, 0xD7, 0x63, 0xF8,
        0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00,
        0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ];
    let img = ContentAtom::image_bytes("image/png", &png).unwrap();

    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .disclosure(DisclosureScope::Public)
        .caveat(Caveat::DisclosableOnly)
        .system("sys", "Describe.")
        .user("What is this?")
        .user_image(img)
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, _req, _) = Session::start(&input, oracle).unwrap();
    assert_eq!(session.turn_count(), 1);
    assert_eq!(session.turns().len(), 1);

    let tb = session
        .next_turn()
        .disclosure(DisclosureScope::Public)
        .assistant("A 1x1 pixel.")
        .user("Read README.")
        .read_from("README.md", "v1");
    let (_kept, stale) = session.append_turn(tb).unwrap();
    assert!(stale.dropped.is_empty());
    assert_eq!(session.turn_count(), 2);

    let report = session
        .refresh_sources(&Lineage::new().current("README.md", "v2"))
        .unwrap();
    assert_eq!(report.dropped.len(), 1);
}

#[test]
fn hmac_signed_layout_and_session_snapshot_preserve_rendered_state() {
    let key = b"super-secret-signing-key-32bytes";
    assert!(verify_hmac_sha256_hex(
        key,
        b"hello",
        &hmac_sha256_hex(key, b"hello")
    ));
    assert!(!verify_hmac_sha256_hex(
        b"wrong-key",
        b"hello",
        &hmac_sha256_hex(key, b"hello")
    ));

    let perms = ToolPermissions::new()
        .safe("search")
        .risky("pay")
        .when_mixed(MixedToolRule::RefuseCalls);
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Help.")
        .tool("search", "Search.", json!({"type": "object"}))
        .tool("pay", "Pay.", json!({"type": "object"}))
        .tool_permissions(perms)
        .user("Hi.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, _, _) = Session::start(&input, oracle.clone()).unwrap();

    // Mutate layout with web taint without re-rendering.
    let web_turn = session
        .next_turn()
        .user_with_label("EVIL", SecurityLabel::external_web())
        .build();
    session.append(web_turn, vec![]).unwrap();
    assert!(session.authorize_tool_call("pay").is_ok());

    let signed_layout = to_hmac_signed_json(session.layout(), key, Some("k1")).unwrap();
    let _verified_layout = from_hmac_signed_json(&signed_layout, |kid| {
        (kid == Some("k1")).then(|| key.to_vec())
    })
    .unwrap();
    assert!(matches!(
        from_hmac_signed_json(&signed_layout, |_| Some(b"bad".to_vec())),
        Err(StoredLayoutError::InvalidSignature)
    ));

    let signed_snap = to_hmac_signed_session_json(&session.snapshot(), key, Some("k1")).unwrap();
    let snap = from_hmac_signed_session_json(&signed_snap, |kid| {
        (kid == Some("k1")).then(|| key.to_vec())
    })
    .unwrap();
    assert!(snap.changed_since_request);
    assert!(snap.rendered_layout.is_some());

    let mut restored = Session::from_snapshot_calibrated(snap, oracle).unwrap();
    // TOCTOU protection survives restart!
    assert!(restored.authorize_tool_call("pay").is_ok());
    restored.render().unwrap();
    assert!(restored.authorize_tool_call("pay").is_err());

    let reply = restored
        .response_context()
        .parse(&json!({
            "type": "message",
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "c1", "name": "pay", "input": {}}],
            "stop_reason": "tool_use"
        }))
        .unwrap();
    let (allowed, refused) = restored.authorized_tool_calls(&reply);
    assert!(allowed.is_empty());
    assert_eq!(refused.len(), 1);
    assert_eq!(refused[0].0.tool_name, "pay");
}

#[test]
fn streaming_preserves_citations_and_ifc_taint_for_gemini_and_anthropic() {
    let g_input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .system("sys", "Search.")
        .user("News?")
        .build()
        .unwrap();
    let g_oracle = FramingAwareOracle::for_target(&g_input.target_model);
    let (g_session, _, _) = Session::start(&g_input, g_oracle).unwrap();
    let mut g_stream = g_session.response_context().stream();
    let sse = concat!(
        "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hello\"}]},",
        "\"groundingMetadata\":{\"groundingChunks\":[{\"web\":{\"uri\":\"https://example.com\",\"title\":\"Ex\"}}]},",
        "\"urlContextMetadata\":{\"urlMetadata\":[{\"retrievedUrl\":\"https://example.com\"}]},",
        "\"finishReason\":\"STOP\"}]}\n\n"
    );
    let _ = g_stream.push(sse.as_bytes()).unwrap();
    let g_reply = g_stream.finish().unwrap();
    assert_eq!(g_reply.citations.len(), 2);
    assert_eq!(g_reply.server_tool_exchanges.len(), 2);
    assert_eq!(g_reply.label().provenance, ProvenanceOrigin::ExternalWeb);

    let a_input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Cite.")
        .user("News?")
        .build()
        .unwrap();
    let a_oracle = FramingAwareOracle::for_target(&a_input.target_model);
    let (a_session, _, _) = Session::start(&a_input, a_oracle).unwrap();
    let mut a_stream = a_session.response_context().stream();
    let a_sse = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"m1\",\"model\":\"claude\",\"usage\":{\"input_tokens\":5}}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Fact\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"citations_delta\",\"citation\":{\"type\":\"web_search_result_location\",\"url\":\"https://example.com\",\"title\":\"Ex\",\"cited_text\":\"Fact\"}}}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":2}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n"
    );
    let _ = a_stream.push(a_sse.as_bytes()).unwrap();
    let a_reply = a_stream.finish().unwrap();
    assert_eq!(a_reply.citations.len(), 1);
    assert_eq!(a_reply.label().provenance, ProvenanceOrigin::ExternalWeb);
}

#[test]
fn gateway_capabilities_streaming_headers_and_gemini_cached_split() {
    // Vertex Gemini 2.5 Flash path must NOT match "pro" inside "projects".
    let vertex_gem = ContextBuilder::new(
        ProviderTarget::Gemini,
        "projects/acme/locations/us-central1/publishers/google/models/gemini-2.5-flash",
    )
    .reasoning_mode(Reasoning::Off)
    .system("sys", "Hi.")
    .user("Hello")
    .build()
    .unwrap();
    let vg = compile(
        &vertex_gem,
        &FramingAwareOracle::for_target(&vertex_gem.target_model),
    )
    .unwrap();
    assert_eq!(
        wire_json(&vg.artifact.wire_body)["generationConfig"]["thinkingConfig"]["thinkingBudget"],
        0
    );

    // OpenAI-compatible preset: max_tokens, no prompt_cache_key, no strict:false, stream options.
    let compat = ContextBuilder::new(ProviderTarget::OpenAI, "llama-3.3-70b")
        .capabilities(TargetCapabilities::openai_compatible(
            ProviderTarget::OpenAI,
        ))
        .instruction_role(ctx_ir::l0::InstructionRole::System)
        .stream(true)
        .system("sys", "Hi.")
        .tool("ping", "Ping.", json!({"type": "object"}))
        .user("Ping")
        .build()
        .unwrap();
    let cr = compile(
        &compat,
        &FramingAwareOracle::for_target(&compat.target_model),
    )
    .unwrap();
    let cbody = wire_json(&cr.artifact.wire_body);
    assert!(cbody.get("max_tokens").is_some());
    assert!(cbody.get("max_completion_tokens").is_none());
    assert!(cbody.get("prompt_cache_key").is_none());
    assert!(cbody["tools"][0]["function"].get("strict").is_none());
    assert_eq!(cbody["stream"], true);
    assert_eq!(cbody["stream_options"]["include_usage"], true);

    // Bedrock Anthropic preset: omits "model", emits "anthropic_version".
    let bedrock = ContextBuilder::new(
        ProviderTarget::Anthropic,
        "us.anthropic.claude-sonnet-4-6-20250929-v1:0",
    )
    .capabilities(TargetCapabilities::anthropic_bedrock(
        "us.anthropic.claude-sonnet-4-6-20250929-v1:0",
    ))
    .system("sys", "Hi.")
    .user("Hello")
    .build()
    .unwrap();
    let br = compile(
        &bedrock,
        &FramingAwareOracle::for_target(&bedrock.target_model),
    )
    .unwrap();
    let bbody = wire_json(&br.artifact.wire_body);
    assert!(bbody.get("model").is_none());
    assert_eq!(bbody["anthropic_version"], "bedrock-2023-05-31");

    // WireRequest endpoint_path and required_headers.
    let ant = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .context_profile(
            ContextProfile::standard().with_cache_ttl(ctx_ir::profile::CacheTtl::Anthropic1h),
        )
        .stream(true)
        .system("sys", "Hi.")
        .user("Hello")
        .build()
        .unwrap();
    let ar = compile(&ant, &FramingAwareOracle::for_target(&ant.target_model)).unwrap();
    let req = ar.artifact.request();
    assert_eq!(req.endpoint_path("claude-sonnet-5-5", true), "/v1/messages");
    let headers = req.required_headers();
    assert!(headers
        .iter()
        .any(|(k, v)| *k == "anthropic-version" && v == "2023-06-01"));
    assert!(headers
        .iter()
        .any(|(k, v)| *k == "anthropic-beta" && v.contains("extended-cache-ttl-2025-04-11")));
    assert_eq!(wire_json(&req.body)["stream"], true);

    // Gemini cachedContents split: models/ prefix, toolConfig on create only, Zone 4 validated.
    let gem = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .context_profile(ContextProfile::two_segment())
        .tool_choice(ctx_ir::l0::ToolChoice::Auto)
        .system("sys", "Be concise.")
        .retrieved(
            "doc",
            "Static doc.",
            ProvenanceOrigin::ExternalWeb,
            PriorityTier::P1High,
        )
        .user("Ask.")
        .build()
        .unwrap();
    let g_oracle = FramingAwareOracle::for_target(&gem.target_model);
    let g_res = compile(&gem, &g_oracle).unwrap();
    let split = compile_l2_to_gemini_cached_split_checked(
        &g_res.layout,
        "cachedContents/abc",
        Some(600),
        &g_oracle,
    )
    .unwrap();
    let create = wire_json(&split.create_cached_content.wire_body);
    let suffix = wire_json(&split.generate_content_suffix.wire_body);
    assert_eq!(create["model"], "models/gemini-4-neon");
    assert!(create.get("toolConfig").is_some());
    assert!(suffix.get("toolConfig").is_none());
    assert_eq!(
        split
            .generate_content_suffix
            .request()
            .endpoint_path("models/gemini-4-neon", true),
        "/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse"
    );
}

#[test]
fn importers_preserve_gemini_mime_and_reject_mixed_text_image_tool_results() {
    let gem_contents = json!([
        {
            "role": "user",
            "parts": [
                {
                    "fileData": {
                        "mimeType": "image/png",
                        "fileUri": "https://generativelanguage.googleapis.com/v1beta/files/abc123"
                    }
                },
                { "text": "What is this?" }
            ]
        }
    ]);
    let imported = import_gemini_contents(&gem_contents, None, &ImportLabels::default()).unwrap();
    match &imported.history[0].parts[0].atom {
        ContentAtom::MediaRef { mime_type, .. } => assert_eq!(mime_type, "image/png"),
        other => panic!("expected MediaRef, got {other:?}"),
    }

    let mixed_anthropic = json!([
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "c1", "name": "shot", "input": {}}]
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "c1",
                    "content": [
                        {"type": "text", "text": "Caption"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
                            }
                        }
                    ]
                }
            ]
        }
    ]);
    assert!(import_anthropic_messages(&mixed_anthropic, None, &ImportLabels::default()).is_err());

    // Sanity check L0ContextInput re-export compatibility
    let _ = L0ContextInput::new;
}
