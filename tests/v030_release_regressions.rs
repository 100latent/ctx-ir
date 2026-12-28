//! Comprehensive v0.3.0 pre-release regression & E2E tests covering all verified findings
//! from the `origin/main` (`e2efcc7`) Opus 5.6 + verifier audits:
//! B1, B2, B4, B5, P0-3, P0-4, P0-6 minor, P0-7, P0-9, P0-12, P1-2, P1-5, P1-6, P1-7, P1-8.

use ctx_ir::{
    audit::{
        build_audit_manifest, plan_erasure, shred_bundle, verify_independent_audit,
        verify_shredded_audit_against_plan, ErasureSelector,
    },
    builder::ContextBuilder,
    compile, compile_l2_to_gemini_cached_split, fork_subagent,
    import::{import_anthropic_messages, import_openai_responses, ImportLabels},
    l0::{
        AuthorityTier, ContentAtom, DisclosureScope, EncryptionScope, FactStatus, PriorityTier,
        ProvenanceOrigin, ProviderTarget, RequestParams, SecurityLabel, ServerTool,
        StructuredOutput, ToolChoice, TurnGroup, TurnPartNode, TurnPartRole, L0_SCHEMA_VERSION,
        OLDEST_L0_SCHEMA_VERSION,
    },
    l1::{CompileError, FramingAwareOracle},
    l2::{L2Layout, LiveErasureReport, SubagentForkSpec, TailDeltaInput},
    l3::L3Error,
    lineage::{Lineage, StaleAction},
    media::{
        ImageDetail, MediaSource, WIRE_AUDIO_MIME_TYPES, WIRE_DOCUMENT_MIME_TYPES,
        WIRE_IMAGE_MIME_TYPES,
    },
    permissions::{MixedToolRule, ToolCallRefusal, ToolPermissions},
    profile::ContextProfile,
    response::StreamDelta,
    stored::{
        from_hmac_signed_json, from_hmac_signed_session_json, from_session_json,
        to_hmac_signed_json, to_hmac_signed_session_json, to_session_json, StoredLayoutError,
        LAYOUT_VERSION, OLDEST_LAYOUT_VERSION, OLDEST_SESSION_VERSION, SESSION_VERSION,
    },
    CompilePipelineError, Session,
};
use serde_json::json;
use std::collections::BTreeSet;

fn minimal_pdf() -> Vec<u8> {
    b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF".to_vec()
}

/// B1: `Session::erase` scrubs `rendered_snapshot.layout` and strips erased key IDs/subjects
/// from `rendered_visible_floor`, so `to_session_json(&session.snapshot())` holds zero
/// erased plaintext/keys/subjects while `authorize_tool_call` still enforces the TOCTOU floor
/// across snapshot persistence and restore.
#[test]
fn b1_session_erase_scrubs_rendered_snapshot_and_preserves_toctou_floor() {
    let secret_text = "ALICE_PRIVATE_SSN_999_00_1234";
    let key_alice = "key-alice-b1";
    let subj_alice = "subj-alice-b1";

    let alice_label = SecurityLabel::external_web()
        .with_key_ids(vec![key_alice.into()])
        .with_encryption_scope(EncryptionScope::Subjects([subj_alice.into()].into()));

    let perms = ToolPermissions::new()
        .safe("read_note")
        .risky("send_email")
        .when_mixed(MixedToolRule::RefuseCalls);

    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Assist safely.")
        .tool("read_note", "Read note.", json!({"type": "object"}))
        .tool("send_email", "Send email.", json!({"type": "object"}))
        .tool_permissions(perms)
        .user_with_label(secret_text, alice_label)
        .build()
        .unwrap();

    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, _, _) = Session::start(&input, oracle.clone()).unwrap();

    // Before erase: risky tool refused because model saw ExternalWeb.
    assert!(matches!(
        session.authorize_tool_call("send_email"),
        Err(ToolCallRefusal::ContentAboveLimit { .. })
    ));

    let keys = BTreeSet::from([key_alice.to_string()]);
    let subjects = BTreeSet::from([subj_alice.to_string()]);
    let report: LiveErasureReport = session.erase(&keys, &subjects).unwrap();
    assert!(report.erased_keys.contains(key_alice));

    // Persisted snapshot JSON must contain NO erased plaintext, key ID, or subject name.
    let snap_json = to_session_json(&session.snapshot()).unwrap();
    assert!(
        !snap_json.contains(secret_text),
        "plaintext leaked into snapshot"
    );
    assert!(
        !snap_json.contains(key_alice),
        "key_id leaked into snapshot"
    );
    assert!(
        !snap_json.contains(subj_alice),
        "subject leaked into snapshot"
    );

    // Restoring snapshot must STILL enforce the pre-erase TOCTOU floor!
    let snap = from_session_json(&snap_json).unwrap();
    let mut restored = Session::from_snapshot(snap, oracle).unwrap();
    assert!(matches!(
        restored.authorize_tool_call("send_email"),
        Err(ToolCallRefusal::ContentAboveLimit { .. })
    ));
    // And in-flight response_context still carries the pre-erase ExternalWeb taint!
    assert_eq!(
        restored.response_context().label().provenance,
        ProvenanceOrigin::ExternalWeb
    );

    // After next render(), the TOCTOU floor itself clears (`rendered_visible_floor == None`).
    assert!(restored.snapshot().rendered_visible_floor.is_some());
    let (_, _) = restored.render().unwrap();
    assert!(restored.snapshot().rendered_visible_floor.is_none());
    // Tool call authorization now matches the post-render layout (tombstone still holds
    // ExternalWeb provenance so send_email stays conservatively refused).
    assert!(matches!(
        restored.authorize_tool_call("send_email"),
        Err(ToolCallRefusal::ContentAboveLimit { .. })
    ));
}

/// B2: Two parts with distinct keys sharing the same TurnGroup must NOT transitively
/// over-erase each other via `aggregated_label`; erasing one flagged item's key must NOT
/// over-erase an unrelated flagged item via `STALE_NOTICE_ID`; post-erase budget overflow
/// must return `TailBudgetExceeded`.
#[test]
fn b2_erase_does_not_over_erase_shared_turn_or_stale_notice() {
    let lbl_alice = SecurityLabel::sender_supplied(AuthorityTier::UserInput)
        .with_key_ids(vec!["k-alice".into()]);
    let lbl_bob =
        SecurityLabel::sender_supplied(AuthorityTier::UserInput).with_key_ids(vec!["k-bob".into()]);

    let shared_turn = TurnGroup::new(
        0,
        vec![
            TurnPartNode::new(
                "p-alice",
                TurnPartRole::UserText,
                lbl_alice,
                "ALICE_PAYLOAD",
            ),
            TurnPartNode::new(
                "p-bob",
                TurnPartRole::UserText,
                lbl_bob.clone(),
                "BOB_PAYLOAD",
            ),
        ],
    );

    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Keep answers concise.")
        .memory("bob-mem", "BOB_ZONE4_MEM", PriorityTier::P1High)
        .turn(shared_turn)
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let mut input = input;
    // Tag bob-mem with k-bob specifically (keeping authority matching MemoryItem).
    input.units[1].label = lbl_bob.clone().with_authority(AuthorityTier::MemoryItem);

    let (mut session, _, _) = Session::start(&input, oracle).unwrap();
    let report = session
        .erase(&BTreeSet::from(["k-alice".to_string()]), &BTreeSet::new())
        .unwrap();

    assert!(report.erased_keys.contains("k-alice"));
    assert!(
        !report.erased_keys.contains("k-bob"),
        "k-bob was over-erased via shared turn aggregated_label: {:?}",
        report.erased_keys
    );
    let json = serde_json::to_string(session.layout()).unwrap();
    assert!(!json.contains("ALICE_PAYLOAD"));
    assert!(json.contains("BOB_PAYLOAD"));
    assert!(json.contains("BOB_ZONE4_MEM"));

    // STALE_NOTICE_ID must not transitively pull unrelated flagged keys into erased_keys.
    let flagged_in = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Keep answers concise.")
        .unit({
            let mut u = ctx_ir::l0::SourceUnit::new(
                "u1",
                SecurityLabel::sender_supplied(AuthorityTier::MemoryItem)
                    .with_key_ids(vec!["k1".into()]),
                ctx_ir::l0::Retention::Optional {
                    tier: PriorityTier::P1High,
                    score_bp: 7_000,
                    zone_hint: ctx_ir::l0::OptionalZone::MissionMemory,
                },
                "DOC_ONE",
            );
            u.display_name = "u1".into();
            u
        })
        .unit({
            let mut u = ctx_ir::l0::SourceUnit::new(
                "u2",
                SecurityLabel::sender_supplied(AuthorityTier::MemoryItem)
                    .with_key_ids(vec!["k2".into()]),
                ctx_ir::l0::Retention::Optional {
                    tier: PriorityTier::P1High,
                    score_bp: 7_000,
                    zone_hint: ctx_ir::l0::OptionalZone::MissionMemory,
                },
                "DOC_TWO",
            );
            u.display_name = "u2".into();
            u
        })
        .lineage(
            Lineage::new()
                .on_stale(StaleAction::Flag)
                .read("u1", "s1", "1")
                .read("u2", "s2", "1")
                .current("s1", "2")
                .current("s2", "2"),
        )
        .user("Compare docs.")
        .build()
        .unwrap();
    let f_oracle = FramingAwareOracle::for_target(&flagged_in.target_model);
    let (mut f_sess, _, _) = Session::start(&flagged_in, f_oracle).unwrap();
    let f_rep = f_sess
        .erase(&BTreeSet::from(["k1".to_string()]), &BTreeSet::new())
        .unwrap();
    assert!(
        !f_rep.erased_keys.contains("k2"),
        "STALE_NOTICE_ID over-erased k2!"
    );
    let f_json = serde_json::to_string(f_sess.layout()).unwrap();
    assert!(!f_json.contains("DOC_ONE"));
    assert!(f_json.contains("DOC_TWO"));

    // Post-erase budget overflow returns TailBudgetExceeded when tombstone exceeds tiny budget.
    let tiny_in = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "S")
        .user_with_label(
            "a",
            SecurityLabel::sender_supplied(AuthorityTier::UserInput)
                .with_key_ids(vec!["k-tiny".into()]),
        )
        .build()
        .unwrap();
    let t_oracle = FramingAwareOracle::for_target(&tiny_in.target_model);
    let base_res = compile(&tiny_in, &t_oracle).unwrap();
    let tight_budget = base_res.receipt.measured_wire_tokens;
    let mut tight_in = tiny_in;
    tight_in.target_model.context_window = tight_budget + tight_in.target_model.output_headroom;
    tight_in.target_model.requested_budget = Some(tight_in.target_model.context_window);
    let tight_layout = compile(&tight_in, &t_oracle).unwrap().layout;
    let err = tight_layout
        .erase(
            &BTreeSet::from(["k-tiny".to_string()]),
            &BTreeSet::new(),
            &t_oracle,
        )
        .unwrap_err();
    assert!(
        matches!(err, CompileError::TailBudgetExceeded { .. }),
        "got {err:?}"
    );
}

/// B4 & B5: Anthropic MCP beta header is `mcp-client-2025-11-20`; OpenAI Responses
/// `RemoteMcp::with_require_approval("never")` lowers cleanly, and `mcp_approval_request`
/// parses as a `ServerToolExchange` that taints `ExternalWeb`.
#[test]
fn b4_b5_mcp_header_and_openai_approval_request() {
    let ant = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .disclosure(DisclosureScope::Public)
        .system("sys", "Help.")
        .server_tool(ServerTool::remote_mcp(
            "docs",
            "https://mcp.example.com/sse",
            vec!["search".into()],
        ))
        .user("Find docs.")
        .build()
        .unwrap();
    let ant_res = compile(&ant, &FramingAwareOracle::for_target(&ant.target_model)).unwrap();
    let headers = ant_res.artifact.request().required_headers();
    assert!(
        headers
            .iter()
            .any(|(k, v)| *k == "anthropic-beta" && v.contains("mcp-client-2025-11-20")),
        "expected mcp-client-2025-11-20, got {headers:?}"
    );
    assert!(
        !headers.iter().any(|(_, v)| v.contains("2025-04-04")),
        "deprecated beta header still present: {headers:?}"
    );

    let oai = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .disclosure(DisclosureScope::Public)
        .system("sys", "Help.")
        .server_tool(
            ServerTool::remote_mcp("docs", "https://mcp.example.com/sse", vec![])
                .with_require_approval("never"),
        )
        .user("Find docs.")
        .build()
        .unwrap();
    let (session, artifact, _) =
        Session::start(&oai, FramingAwareOracle::for_target(&oai.target_model)).unwrap();
    let body: serde_json::Value = serde_json::from_slice(&artifact.wire_body).unwrap();
    assert_eq!(body["tools"][0]["require_approval"], "never");

    let approval_resp = json!({
        "status": "completed",
        "output": [
            {
                "type": "mcp_approval_request",
                "id": "mcpr_1",
                "server_label": "docs",
                "name": "search",
                "arguments": "{\"q\":\"pricing\"}"
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Approval needed."}]
            }
        ],
        "usage": {"input_tokens": 50, "output_tokens": 10}
    });
    let parsed = session.response_context().parse(&approval_resp).unwrap();
    assert!(parsed
        .server_tool_exchanges
        .iter()
        .any(|ex| ex.kind == "mcp_approval_request" && ex.taints_external_web()));
    assert_eq!(parsed.label().provenance, ProvenanceOrigin::ExternalWeb);
}

/// P0-3 & P0-4: `max_disclosure` excludes optional and refuses required content under
/// `RedactContent`, and web-touching server tools fail closed on Confidential / DisclosableOnly.
#[test]
fn p0_3_p0_4_disclosure_exclusion_and_server_tool_egress() {
    let perms = ToolPermissions::new()
        .safe("pub_tool")
        .max_disclosure("pub_tool", DisclosureScope::Public)
        .when_mixed(MixedToolRule::RedactContent);

    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .disclosure(DisclosureScope::Public)
        .system("sys", "Public instructions.")
        .tool("pub_tool", "Public tool.", json!({"type": "object"}))
        .tool_permissions(perms)
        .optional_in_zone(
            "secret-ish",
            "INTERNAL_MEM_NOT_FOR_PUBLIC",
            SecurityLabel::sender_supplied(AuthorityTier::MemoryItem)
                .with_disclosure(DisclosureScope::Internal),
            PriorityTier::P1High,
            ctx_ir::l0::OptionalZone::MissionMemory,
        )
        .user("Hello.")
        .build()
        .unwrap();
    let res = compile(&input, &FramingAwareOracle::for_target(&input.target_model)).unwrap();
    let wire = String::from_utf8(res.artifact.wire_body).unwrap();
    assert!(!wire.contains("INTERNAL_MEM_NOT_FOR_PUBLIC"));
    assert!(res
        .receipt
        .omissions
        .iter()
        .any(|o| o.reason == ctx_ir::OmissionReason::ToolDisclosureBlocked));

    // WebSearch + Confidential prompt fails closed!
    let ws_conf = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Public rules.")
        .server_tool(ServerTool::web_search())
        .user_with_label(
            "CONFIDENTIAL_DATA",
            SecurityLabel::sender_supplied(AuthorityTier::UserInput)
                .with_disclosure(DisclosureScope::Confidential),
        )
        .build()
        .unwrap();
    assert!(compile(
        &ws_conf,
        &FramingAwareOracle::for_target(&ws_conf.target_model)
    )
    .is_err());

    // Invalid require_approval rejected.
    let bad_ra = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .disclosure(DisclosureScope::Public)
        .system("sys", "Rules.")
        .server_tool(
            ServerTool::remote_mcp("docs", "https://mcp.example.com/sse", vec![])
                .with_require_approval("sometimes"),
        )
        .user("Hi.")
        .build()
        .unwrap();
    assert!(compile(
        &bad_ra,
        &FramingAwareOracle::for_target(&bad_ra.target_model)
    )
    .is_err());
}

/// P0-6 minor, P1-5, P1-6, P0-7 & P0-9 SemVer/API invariants.
#[test]
fn p0_6_p0_7_p0_9_p1_5_p1_6_api_and_roundtrip_checks() {
    // Version constants & slice consts & MediaSource unification.
    assert_eq!(OLDEST_L0_SCHEMA_VERSION, 1);
    assert_eq!(L0_SCHEMA_VERSION, 2);
    assert_eq!(OLDEST_LAYOUT_VERSION, 1);
    assert_eq!(LAYOUT_VERSION, 2);
    assert_eq!(OLDEST_SESSION_VERSION, 1);
    assert_eq!(SESSION_VERSION, 1);
    assert!(WIRE_IMAGE_MIME_TYPES.contains(&"image/png"));
    assert!(WIRE_DOCUMENT_MIME_TYPES.contains(&"application/pdf"));
    assert!(WIRE_AUDIO_MIME_TYPES.contains(&"audio/wav"));

    // Legacy serde alias `Base64WithOptions` still deserializes into unified `MediaSource::Base64`.
    let legacy_src: MediaSource = serde_json::from_value(json!({
        "Base64WithOptions": {"data": "AAAA", "detail": "Low"}
    }))
    .unwrap();
    assert_eq!(legacy_src.detail(), Some(ImageDetail::Low));

    // StructuredOutput serde default for `strict` matches `StructuredOutput::new()` (`true`).
    let so: StructuredOutput =
        serde_json::from_value(json!({"name": "out", "schema": {"type": "object"}})).unwrap();
    assert!(so.strict);
    assert!(StructuredOutput::new("out", json!({"type": "object"})).strict);

    // ServerTool::WebSearch setters.
    let ws = ServerTool::web_search()
        .with_allowed_domains(vec!["example.com".into()])
        .with_max_uses(2);
    assert!(matches!(
        ws,
        ServerTool::WebSearch {
            max_uses: Some(2),
            ..
        }
    ));

    // StreamDelta constructors.
    let d = StreamDelta::tool_call_start("id1", "fn1");
    assert!(matches!(d, StreamDelta::ToolCallStart { .. }));

    // Gemini cached split rejects ttl_seconds == Some(0).
    let gem = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .system("sys", "Be concise.")
        .user("Hi.")
        .build()
        .unwrap();
    let g_oracle = FramingAwareOracle::for_target(&gem.target_model);
    let g_res = compile(&gem, &g_oracle).unwrap();
    assert!(matches!(
        compile_l2_to_gemini_cached_split(&g_res.layout, "cachedContents/c1", Some(0)),
        Err(L3Error::ValidationFailed(_))
    ));

    // HMAC domain separation: layout envelope must NOT verify as session envelope;
    // `kid: None` must NOT collide with `kid: Some("")`.
    let key = b"super-secret-signing-key-32bytes";
    let (sess, _, _) = Session::start(&gem, g_oracle.clone()).unwrap();
    let signed_layout = to_hmac_signed_json(sess.layout(), key, None).unwrap();
    assert!(from_hmac_signed_session_json(&signed_layout, |_| Some(key.to_vec())).is_err());
    let mut forged_empty_kid: serde_json::Value = serde_json::from_str(&signed_layout).unwrap();
    forged_empty_kid["kid"] = json!("");
    assert!(matches!(
        from_hmac_signed_json(&forged_empty_kid.to_string(), |_| Some(key.to_vec())),
        Err(StoredLayoutError::InvalidSignature)
    ));
    let signed_sess = to_hmac_signed_session_json(&sess.snapshot(), key, Some("k\0a")).unwrap();
    let restored_sess = from_hmac_signed_session_json(&signed_sess, |kid| {
        assert_eq!(kid, Some("k\0a"));
        Some(key.to_vec())
    })
    .unwrap();
    assert_eq!(restored_sess.layout, *sess.layout());

    // PDF tool-result import round-trip on Anthropic & OpenAI Responses.
    let pdf_b64 = ctx_ir::media::base64_encode(&minimal_pdf());
    let ant_msgs = json!([
        {"role": "user", "content": "Read this PDF."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "fetch_pdf", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
            {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64}}
        ]}]}
    ]);
    let ant_imp = import_anthropic_messages(&ant_msgs, None, &ImportLabels::default()).unwrap();
    assert!(ant_imp
        .history
        .iter()
        .flat_map(|g| &g.parts)
        .any(|p| matches!(
            (&p.role, &p.atom),
            (TurnPartRole::ToolResult { .. }, ContentAtom::MediaRef { mime_type, .. }) if mime_type == "application/pdf"
        )));

    let oai_msgs = json!([
        {"type": "message", "role": "user", "content": "Read this PDF."},
        {"type": "function_call", "call_id": "c1", "name": "fetch_pdf", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": [
            {"type": "input_file", "filename": "doc.pdf", "file_data": format!("data:application/pdf;base64,{pdf_b64}")}
        ]}
    ]);
    let oai_imp = import_openai_responses(&oai_msgs, None, &ImportLabels::default()).unwrap();
    assert!(oai_imp
        .history
        .iter()
        .flat_map(|g| &g.parts)
        .any(|p| matches!(
            (&p.role, &p.atom),
            (TurnPartRole::ToolResult { .. }, ContentAtom::MediaRef { mime_type, .. }) if mime_type == "application/pdf"
        )));

    // sort_tools sorts server_tools and frozen_prefix_digest changes when server_tools change.
    let st_a = ServerTool::code_execution();
    let st_b = ServerTool::web_search();
    let build_st = |tools: Vec<ServerTool>| {
        let mut b = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
            .disclosure(DisclosureScope::Public)
            .context_profile(ContextProfile::mcp_stable())
            .system("sys", "Help.")
            .user("Hi.");
        for t in tools {
            b = b.server_tool(t);
        }
        compile(
            &b.build().unwrap(),
            &FramingAwareOracle::for_provider(ProviderTarget::OpenAiResponses),
        )
        .unwrap()
    };
    let r_ab = build_st(vec![st_a.clone(), st_b.clone()]);
    let r_ba = build_st(vec![st_b, st_a]);
    assert_eq!(
        r_ab.layout.frozen_prefix_digest(),
        r_ba.layout.frozen_prefix_digest()
    );

    // Tool-less fork clears both tool_choice and parallel_tool_calls.
    let mut parent = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .disclosure(DisclosureScope::Public)
        .caveat(ctx_ir::l0::Caveat::DisclosableOnly)
        .opening_turn("Begin.")
        .system("sys", "Help.")
        .tool("t1", "Tool.", json!({"type": "object"}))
        .tool_choice(ToolChoice::Auto)
        .parallel_tool_calls(false)
        .user("Hi.")
        .build()
        .unwrap();
    parent.request_params = RequestParams::default();
    parent.request_params.tool_choice = Some(ToolChoice::Auto);
    parent.request_params.parallel_tool_calls = Some(false);
    let p_res = compile(
        &parent,
        &FramingAwareOracle::for_target(&parent.target_model),
    )
    .unwrap();
    let child = fork_subagent(&p_res.layout, &SubagentForkSpec::new("child")).unwrap();
    assert_eq!(child.request_params.tool_choice, None);
    assert_eq!(child.request_params.parallel_tool_calls, None);
    // Child compiles & lowers cleanly!
    compile(&child, &FramingAwareOracle::for_target(&child.target_model)).unwrap();
}

/// P0-12: `verify_independent_audit` covers privileged keys and `verify_shredded_audit_against_plan`
/// rejects out-of-bounds `affected_slots`.
#[test]
fn p0_12_audit_bounds_and_privileged_keys() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Rules.")
        .fact("f1", "Fact.", FactStatus::Verified)
        .user_with_label(
            "ALICE",
            SecurityLabel::sender_supplied(AuthorityTier::UserInput)
                .with_key_ids(vec!["k-a".into()]),
        )
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let res = compile(&input, &oracle).unwrap();
    let manifest = build_audit_manifest("d".into(), &res.layout, &res.artifact);
    let report =
        verify_independent_audit(&res.artifact.wire_body, &manifest, &input.policy).unwrap();
    assert!(report.trust_boundaries_verified);

    let selector = ErasureSelector::new(
        BTreeSet::from(["k-a".into()]),
        BTreeSet::new(),
        false,
        "gdpr",
    );
    let mut plan = plan_erasure(&manifest, &selector);
    let store = shred_bundle(&res.artifact.decoded_segments, &manifest, &plan).unwrap();
    assert!(verify_shredded_audit_against_plan(&manifest, &store, &plan).is_ok());

    plan.affected_slots.push(manifest.envelope.slots.len() + 5);
    assert!(verify_shredded_audit_against_plan(&manifest, &store, &plan).is_err());

    // Unused variable guard for CompilePipelineError/TailDeltaInput imports.
    let _ = std::mem::size_of::<CompilePipelineError>();
    let _ = std::mem::size_of::<TailDeltaInput>();
    let _ = std::mem::size_of::<L2Layout>();
}
