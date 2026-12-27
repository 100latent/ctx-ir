//! Wave 3C comprehensive cross-cutting end-to-end integration tests for `ctx-ir`.
//!
//! Covers:
//! 1. Full multi-turn agent lifecycle across all four providers (Anthropic, OpenAI Chat,
//!    OpenAI Responses, Gemini).
//! 2. Subagent fork isolation and privilege attenuation across all four providers.
//! 3. Live erasure on tool-exchange pairs across all four providers.
//! 4. Gemini 3+ explicit cached-content split multi-turn loop (including compaction and
//!    `FinalBudgetExceeded` enforcement).
//! 5. Cross-provider import, recompile, taint-labeling differential, and audit round-trip.

use ctx_ir::audit::{
    attest_gateway_forwarding, plan_erasure, shred_bundle, verify_independent_audit,
    verify_shredded_audit_against_plan, ErasureSelector,
};
use ctx_ir::builder::ContextBuilder;
use ctx_ir::compaction::{CompactionSettings, CompactionUrgency};
use ctx_ir::import::{
    import_anthropic_messages, import_gemini_contents, import_openai_chat, import_openai_responses,
    ImportLabels, ImportedConversation,
};
use ctx_ir::l0::{
    AuthorityTier, Caveat, ContentAtom, DisclosureScope, EncryptionScope, FactStatus,
    L0ContextInput, OptionalZone, PriorityTier, ProvenanceOrigin, ProviderTarget, SecurityLabel,
    ServerTool, SourceUnit, TargetModelSpec, ToolChoice, TurnPartRole,
};
use ctx_ir::l1::{FramingAwareOracle, MeasureOracle};
use ctx_ir::l2::{SubagentForkSpec, TailDeltaInput};
use ctx_ir::l3::{validate_wire_artifact, L3Error, L3WireArtifact};
use ctx_ir::lineage::{Lineage, StaleAction};
use ctx_ir::media::{base64_decode, base64_encode, ImageDetail};
use ctx_ir::permissions::{MixedToolRule, ToolCallRefusal, ToolPermissions};
use ctx_ir::profile::ContextProfile;
use ctx_ir::response::{StreamDelta, ToolOutput};
use ctx_ir::stored::{from_session_json, from_signed_json, to_session_json, to_signed_json};
use ctx_ir::{compile, CompilePipelineError, Session};
use serde_json::{json, Value};
use std::collections::BTreeSet;

const ALL_PROVIDERS: [ProviderTarget; 4] = [
    ProviderTarget::Anthropic,
    ProviderTarget::OpenAI,
    ProviderTarget::OpenAiResponses,
    ProviderTarget::Gemini,
];

const PNG_1X1_B64: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

const MINIMAL_PDF: &[u8] =
    b"%PDF-1.4\n1 0 obj <<>> endobj\n%SENSITIVE_PDF_MARKER\ntrailer <<>>\n%%EOF\n";

fn model_for(provider: ProviderTarget) -> &'static str {
    match provider {
        ProviderTarget::Anthropic => "claude-sonnet-5-5",
        ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses => "gpt-6.2-sol",
        ProviderTarget::Gemini => "gemini-4-neon",
        _ => unreachable!(),
    }
}

fn wire_json(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

fn png_atom() -> ContentAtom {
    let bytes = base64_decode(PNG_1X1_B64).unwrap();
    ContentAtom::image_bytes("image/png", &bytes).unwrap()
}

fn sse_bytes(events: &[Value]) -> Vec<u8> {
    events
        .iter()
        .flat_map(|e| format!("event: msg\r\ndata: {e}\r\n\r\n").into_bytes())
        .collect()
}

fn provider_sse_stream(provider: ProviderTarget) -> (Vec<u8>, bool) {
    match provider {
        ProviderTarget::Anthropic => {
            let delta =
                |i: u32, d: Value| json!({"type": "content_block_delta", "index": i, "delta": d});
            let stop = |i: u32| json!({"type": "content_block_stop", "index": i});
            let start = |i: u32, b: Value| json!({"type": "content_block_start", "index": i, "content_block": b});
            let events = vec![
                json!({
                    "type": "message_start",
                    "message": {
                        "id": "msg_e2e", "type": "message", "role": "assistant",
                        "model": "claude-sonnet-5-5", "content": [], "stop_reason": null,
                        "usage": {"input_tokens": 120, "output_tokens": 1}
                    }
                }),
                start(0, json!({"type": "text", "text": ""})),
                delta(0, json!({"type": "text_delta", "text": "Checking record."})),
                delta(
                    0,
                    json!({
                        "type": "citations_delta",
                        "citation": {
                            "title": "External Doc",
                            "url": "https://example.com/doc",
                            "cited_text": "cited snippet"
                        }
                    }),
                ),
                stop(0),
                start(
                    1,
                    json!({"type": "tool_use", "id": "tu_e2e_1", "name": "lookup", "input": {}}),
                ),
                delta(
                    1,
                    json!({"type": "input_json_delta", "partial_json": "{\"id\":\"42\"}"}),
                ),
                stop(1),
                json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use", "stop_sequence": null},
                    "usage": {"output_tokens": 28}
                }),
                json!({"type": "message_stop"}),
            ];
            (sse_bytes(&events), true)
        }
        ProviderTarget::OpenAI => {
            let chunk = |delta: Value, finish: Value| {
                json!({
                    "id": "chatcmpl_e2e", "object": "chat.completion.chunk",
                    "model": "gpt-6.2-sol",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    "usage": null
                })
            };
            let events = vec![
                chunk(json!({"role": "assistant", "content": ""}), Value::Null),
                chunk(json!({"content": "Checking record."}), Value::Null),
                chunk(
                    json!({"tool_calls": [{
                        "index": 0, "id": "call_e2e_1", "type": "function",
                        "function": {"name": "lookup", "arguments": ""}
                    }]}),
                    Value::Null,
                ),
                chunk(
                    json!({"tool_calls": [{
                        "index": 0, "function": {"arguments": "{\"id\":"}
                    }]}),
                    Value::Null,
                ),
                chunk(
                    json!({"tool_calls": [{
                        "index": 0, "function": {"arguments": "\"42\"}"}
                    }]}),
                    Value::Null,
                ),
                chunk(json!({}), json!("tool_calls")),
                json!({
                    "id": "chatcmpl_e2e", "model": "gpt-6.2-sol", "choices": [],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 28}
                }),
            ];
            let mut bytes = sse_bytes(&events);
            bytes.extend_from_slice(b"data: [DONE]\n\n");
            (bytes, false)
        }
        ProviderTarget::OpenAiResponses => {
            let final_resp = json!({
                "id": "resp_e2e", "object": "response", "model": "gpt-6.2-sol",
                "status": "completed", "error": null, "incomplete_details": null,
                "output": [
                    {
                        "id": "msg_e2e", "type": "message", "role": "assistant",
                        "status": "completed",
                        "content": [{
                            "type": "output_text",
                            "text": "Checking record.",
                            "annotations": [{
                                "type": "url_citation",
                                "title": "External Doc",
                                "url": "https://example.com/doc"
                            }]
                        }]
                    },
                    {
                        "id": "fc_e2e_1", "type": "function_call", "status": "completed",
                        "call_id": "call_e2e_1", "name": "lookup",
                        "arguments": "{\"id\":\"42\"}"
                    }
                ],
                "usage": {"input_tokens": 120, "output_tokens": 28, "total_tokens": 148}
            });
            let events = vec![
                json!({"type": "response.created", "response": {"status": "in_progress"}}),
                json!({"type": "response.output_text.delta", "delta": "Checking record."}),
                json!({
                    "type": "response.output_item.added",
                    "output_index": 1,
                    "item": {"type": "function_call", "call_id": "call_e2e_1", "name": "lookup", "arguments": ""}
                }),
                json!({
                    "type": "response.function_call_arguments.delta",
                    "output_index": 1,
                    "delta": "{\"id\":\"42\"}"
                }),
                json!({"type": "response.completed", "response": final_resp}),
            ];
            (sse_bytes(&events), true)
        }
        ProviderTarget::Gemini => {
            let events = vec![
                json!({"candidates": [{"index": 0, "content": {"role": "model", "parts": [
                    {"text": "Checking "}
                ]}}]}),
                json!({"candidates": [{
                    "index": 0,
                    "content": {"role": "model", "parts": [{"text": "record."}]},
                    "groundingMetadata": {
                        "groundingChunks": [
                            {"web": {"uri": "https://example.com/doc", "title": "External Doc"}}
                        ]
                    }
                }]}),
                json!({
                    "candidates": [{
                        "index": 0,
                        "finishReason": "STOP",
                        "content": {"role": "model", "parts": [{
                            "functionCall": {"id": "g_e2e_1", "name": "lookup", "args": {"id": "42"}},
                            "thoughtSignature": "c2lnLWUyZS0x"
                        }]}
                    }],
                    "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 28, "totalTokenCount": 148}
                }),
            ];
            (sse_bytes(&events), true)
        }
        _ => unreachable!(),
    }
}

fn verify_audit_round_trip<O: MeasureOracle>(session: &Session<O>, artifact: &L3WireArtifact) {
    validate_wire_artifact(artifact).unwrap();
    let manifest = session.audit_manifest(artifact);
    let att = attest_gateway_forwarding(&manifest, &artifact.wire_body).unwrap();
    assert!(att.matched);
    let report =
        verify_independent_audit(&artifact.wire_body, &manifest, session.layout().policy())
            .unwrap();
    assert!(report.forwarded_digest_matched);
    assert!(report.canonical_rebuild_verified);
    assert!(report.attempt_taint_verified);
    assert!(report.trust_boundaries_verified);
    assert!(report.policy_matched);
}

#[test]
fn e2e_full_multi_turn_agent_lifecycle_all_four_providers() {
    for provider in ALL_PROVIDERS {
        let model = model_for(provider);

        let perms = ToolPermissions::new()
            .safe("lookup")
            .risky("send_email")
            .max_disclosure("send_email", DisclosureScope::Internal)
            .when_mixed(MixedToolRule::RefuseCalls);

        let mut alice_subjects = BTreeSet::new();
        alice_subjects.insert("subj-alice".to_string());
        let mut alice_label =
            SecurityLabel::with(AuthorityTier::MemoryItem, ProvenanceOrigin::ToolSupplied);
        alice_label.content_key_ids = vec!["k-alice".to_string()];
        alice_label.encryption_scope = EncryptionScope::Subjects(alice_subjects);

        let mut builder = ContextBuilder::new(provider, model)
            .tenant("tenant-e2e")
            .execution("exec-e2e-1")
            .budget(16_000)
            .context_profile(ContextProfile::mcp_stable())
            .tool_permissions(perms)
            .system("sys", "Follow security policies strictly.")
            .tool("send_email", "Send email.", json!({"type": "object"}))
            .tool("lookup", "Look up records.", json!({"type": "object"}))
            .memory("mem-drop", "drop me when stale", PriorityTier::P1High)
            .read_from("src-drop", "v1")
            .memory("mem-flag", "flag me when stale", PriorityTier::P1High)
            .read_from("src-flag", "v1")
            .optional_in_zone(
                "mem-alice",
                "ALICE_SECRET_MEMO",
                alice_label,
                PriorityTier::P1High,
                OptionalZone::MissionMemory,
            )
            .lineage(
                Lineage::new()
                    .current("src-drop", "v1")
                    .current("src-flag", "v1")
                    .on_stale(StaleAction::Drop),
            )
            .user_image_with_detail(png_atom(), ImageDetail::Low)
            .user_pdf(MINIMAL_PDF, Some(1))
            .unwrap()
            .user("Inspect the attachments and look up order 42.");

        // Server tools are supported on Anthropic, OpenAI Responses, and Gemini.
        // Use code_execution initially so visible_label stays clean until tainted by citations.
        if provider != ProviderTarget::OpenAI {
            builder = builder.server_tool(ServerTool::code_execution());
        }

        let input = builder.build().unwrap();
        let oracle = FramingAwareOracle::for_target(&input.target_model);
        let (mut session, first_artifact, first_receipt) = Session::start(&input, oracle).unwrap();
        assert!(first_receipt.l0_digest.is_some());
        verify_audit_round_trip(&session, &first_artifact);

        // Initial clean turn permits risky tool calls.
        assert!(session.authorize_tool_call("send_email").is_ok());
        assert!(session.authorize_tool_call("lookup").is_ok());

        // Stream a chunk-by-chunk SSE reply (7-byte chunks).
        let (stream_bytes, has_citations) = provider_sse_stream(provider);
        let mut parser = session.response_context().stream();
        let mut deltas = Vec::new();
        for chunk in stream_bytes.chunks(7) {
            deltas.extend(parser.push(chunk).unwrap());
        }
        let reply = parser.finish().unwrap();
        assert!(
            deltas
                .iter()
                .any(|d| matches!(d, StreamDelta::ToolCallStart { name, .. } if name == "lookup")),
            "{provider:?}: expected ToolCallStart delta"
        );
        assert!(
            deltas
                .iter()
                .any(|d| matches!(d, StreamDelta::ToolCallArguments { .. })),
            "{provider:?}: expected ToolCallArguments delta"
        );
        if has_citations {
            assert_eq!(reply.citations.len(), 1, "{provider:?}");
            assert_eq!(
                reply.label().provenance,
                ProvenanceOrigin::ExternalWeb,
                "{provider:?}"
            );
        }

        let outputs: Vec<ToolOutput> = reply
            .tool_calls()
            .map(|c| {
                let out = ToolOutput::new(c.call_id, json!({"status": "ok"}));
                if has_citations {
                    out
                } else {
                    // OpenAI Chat has no citations, so taint the tool result directly.
                    out.with_label(SecurityLabel::external_web())
                }
            })
            .collect();

        let mut exec_subjects = BTreeSet::new();
        exec_subjects.insert("subj-exec".to_string());
        let mut exec_label =
            SecurityLabel::with(AuthorityTier::MissionSpec, ProvenanceOrigin::ToolSupplied);
        exec_label.content_key_ids = vec!["k-exec".to_string()];
        exec_label.encryption_scope = EncryptionScope::ExecutionAndSubjects(exec_subjects);
        let tail_delta = TailDeltaInput::new("delta-exec", exec_label, "EXEC_SUBJECT_SECRET_DELTA");

        session
            .append_response_with_deltas(&reply, &outputs, vec![tail_delta])
            .unwrap();

        // TOCTOU-free guarantee: before render(), authorize_tool_call still checks the
        // previous clean rendered snapshot.
        assert!(
            session.authorize_tool_call("send_email").is_ok(),
            "{provider:?}: must authorize against last rendered snapshot before render()"
        );

        let (second_artifact, second_step) = session.render().unwrap();
        assert_eq!(
            second_step.visible_label.unwrap().provenance,
            ProvenanceOrigin::ExternalWeb,
            "{provider:?}"
        );
        // After render(), risky tool call is refused while safe tool stays allowed.
        assert!(matches!(
            session.authorize_tool_call("send_email"),
            Err(ToolCallRefusal::ContentAboveLimit {
                visible: ProvenanceOrigin::ExternalWeb,
                ..
            })
        ));
        assert!(session.authorize_tool_call("lookup").is_ok());
        verify_audit_round_trip(&session, &second_artifact);

        // Post-hoc crypto-shredding verification on the pre-erasure artifact manifest.
        let pre_manifest = session.audit_manifest(&second_artifact);
        let mut shred_keys = BTreeSet::new();
        shred_keys.insert("k-alice".to_string());
        let mut shred_subjects = BTreeSet::new();
        shred_subjects.insert("subj-exec".to_string());
        let selector = ErasureSelector::new(shred_keys, shred_subjects, false, "GDPR Art. 17");
        let plan = plan_erasure(&pre_manifest, &selector);
        assert!(plan.affected_key_ids.contains("k-alice"), "{provider:?}");
        assert!(plan.affected_key_ids.contains("k-exec"), "{provider:?}");
        assert!(!plan.affected_slots.is_empty(), "{provider:?}");
        let store = shred_bundle(&second_artifact.decoded_segments, &pre_manifest, &plan).unwrap();
        let shred_report =
            verify_shredded_audit_against_plan(&pre_manifest, &store, &plan).unwrap();
        assert!(shred_report.all_surviving_digests_valid);
        assert_eq!(shred_report.tombstoned_slots, plan.affected_slots.len());

        // Lineage refresh: Drop then Flag.
        let drop_report = session
            .refresh_sources(
                &Lineage::new()
                    .current("src-drop", "v2")
                    .on_stale(StaleAction::Drop),
            )
            .unwrap();
        assert!(
            drop_report.dropped.iter().any(|i| i.id == "mem-drop"),
            "{provider:?}: {drop_report:?}"
        );
        let flag_report = session
            .refresh_sources(
                &Lineage::new()
                    .current("src-flag", "v2")
                    .on_stale(StaleAction::Flag),
            )
            .unwrap();
        assert!(
            flag_report.flagged.iter().any(|i| i.id == "mem-flag"),
            "{provider:?}: {flag_report:?}"
        );

        // Append one more user turn so compaction always keeps the latest turn.
        let follow_up = session.next_turn().user("Follow-up after refresh.").build();
        session.append(follow_up, vec![]).unwrap();

        // Compaction advice -> compact (keep_recent_turns=3 keeps Turn 1, delta-exec, and Turn 2 intact).
        let mut settings = CompactionSettings::default();
        settings.trigger_bp = 1_500;
        settings.target_bp = 500;
        settings.min_saving_bp = 100;
        settings.keep_recent_turns = 3;
        settings.summary_tokens = 64;
        let advice = session.compaction_advice(&settings, 0).unwrap();
        assert_eq!(advice.urgency, CompactionUrgency::Recommended);
        let comp_plan = advice.plan.expect("compaction plan");
        assert_eq!(comp_plan.compact_count, 1);
        session
            .compact(
                comp_plan.compact_count,
                "sum-lifecycle",
                "Compacted earlier turns.",
                &SecurityLabel::bottom(),
                vec![],
            )
            .unwrap();

        // Live erasure by both key_ids and subjects (including ExecutionAndSubjects).
        let mut erase_keys = BTreeSet::new();
        erase_keys.insert("k-alice".to_string());
        let mut erase_subjects = BTreeSet::new();
        erase_subjects.insert("subj-exec".to_string());
        let erase_report = session.erase(&erase_keys, &erase_subjects).unwrap();
        assert!(erase_report
            .removed_zone4_units
            .iter()
            .any(|id| id == "mem-alice"));
        assert!(erase_report
            .removed_deltas
            .iter()
            .any(|id| id == "delta-exec"));

        // Tighten policy (enable irreversible_actions; rejecting loosening).
        let prior_policy = session.layout().policy().clone();
        let mut tighter = prior_policy.clone();
        tighter.irreversible_actions = true;
        session.tighten_policy(tighter).unwrap();
        assert!(session.layout().policy().irreversible_actions);
        assert!(session.tighten_policy(prior_policy).is_err());

        // Persist via SessionSnapshot JSON and signed layout envelope.
        let snap_json = to_session_json(&session.snapshot()).unwrap();
        let restored_snap = from_session_json(&snap_json).unwrap();
        let signed =
            to_signed_json(session.layout(), |bytes| format!("hmac:{}", bytes.len())).unwrap();
        let verified_layout =
            from_signed_json(&signed, |bytes, sig| sig == format!("hmac:{}", bytes.len())).unwrap();
        assert_eq!(&verified_layout, session.layout());
        assert!(from_signed_json(&signed, |_, _| false).is_err());

        // Restore Session, render again, and verify wire + independent audit.
        let mut restored = Session::from_snapshot(
            restored_snap,
            FramingAwareOracle::for_target(&input.target_model),
        )
        .unwrap();
        let (final_artifact, _) = restored.render().unwrap();
        let final_wire = String::from_utf8(final_artifact.wire_body.clone()).unwrap();
        assert!(!final_wire.contains("ALICE_SECRET_MEMO"), "{provider:?}");
        assert!(
            !final_wire.contains("EXEC_SUBJECT_SECRET_DELTA"),
            "{provider:?}"
        );
        assert!(!final_wire.contains("drop me when stale"), "{provider:?}");
        verify_audit_round_trip(&restored, &final_artifact);
    }
}

#[test]
fn e2e_subagent_fork_isolation_across_providers() {
    let perms = ToolPermissions::new()
        .safe("read_docs")
        .risky("delete_db")
        .safe("public_webhook")
        .max_disclosure("public_webhook", DisclosureScope::Internal)
        .when_mixed(MixedToolRule::RefuseCalls);

    let parent_input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .tenant("tenant-fork")
        .execution("parent-exec")
        .opening_turn("Begin delegated subtask.")
        .tool_permissions(perms)
        .tool_choice(ToolChoice::Tool("delete_db".to_string()))
        .system("sys", "Parent instructions.")
        .tool(
            "read_docs",
            "Read documentation.",
            json!({"type": "object"}),
        )
        .tool("delete_db", "Delete database.", json!({"type": "object"}))
        .tool(
            "public_webhook",
            "External webhook.",
            json!({"type": "object"}),
        )
        .fact("fact-doc", "Doc fact v1.", FactStatus::Verified)
        .read_from("doc-a", "v1")
        .lineage(
            Lineage::new()
                .current("doc-a", "v1")
                .on_stale(StaleAction::Drop),
        )
        .user_image(png_atom())
        .user("Initial parent request.")
        .build()
        .unwrap();

    let (mut parent, _, _) = Session::start(
        &parent_input,
        FramingAwareOracle::for_target(&parent_input.target_model),
    )
    .unwrap();
    let t1 = parent.next_turn().user("Second parent turn.").build();
    parent.append(t1, vec![]).unwrap();
    parent
        .compact(
            1,
            "sum-parent",
            "Compacted turn 0.",
            &SecurityLabel::bottom(),
            vec![],
        )
        .unwrap();

    // Hand over a TenantRestricted unit (allowed under hired_delegation, above public_webhook's
    // Internal max_disclosure limit).
    let mut ho_label =
        SecurityLabel::with(AuthorityTier::MissionSpec, ProvenanceOrigin::SenderSupplied);
    ho_label.disclosure = DisclosureScope::TenantRestricted;
    let handover = SourceUnit::new(
        "ho-restricted",
        ho_label,
        ctx_ir::l0::Retention::Optional {
            tier: PriorityTier::P1High,
            score_bp: 7_000,
            zone_hint: OptionalZone::MissionMemory,
        },
        "Restricted handover memo.",
    );

    for target_provider in ALL_PROVIDERS {
        let mut spec = SubagentForkSpec::new(format!("child-{target_provider:?}"));
        spec.allow_narrowed_tools = true;
        spec.allowed_tool_names = vec!["read_docs".to_string(), "public_webhook".to_string()];
        spec.extra_caveats.push(Caveat::NoExternalContent);
        spec.handover_units.push(handover.clone());
        spec.target_model_override = Some(TargetModelSpec::new(
            target_provider,
            model_for(target_provider),
        ));

        let mut child_input: L0ContextInput = parent.fork(&spec).unwrap();
        // ToolChoice targeting dropped tool `delete_db` must be cleared.
        assert!(child_input.request_params.tool_choice.is_none());
        // Mark parent source stale so child drops `fact-doc`.
        child_input.lineage = child_input
            .lineage
            .merge(Lineage::new().current("doc-a", "v2"));

        let child_oracle = FramingAwareOracle::for_target(&child_input.target_model);
        let (child, child_artifact, child_receipt) =
            Session::start(&child_input, child_oracle).unwrap();

        assert!(
            child_receipt
                .omissions
                .iter()
                .any(|o| o.unit_id == "fact-doc"),
            "{target_provider:?}: stale parent fact should be dropped in child"
        );
        let child_wire = String::from_utf8(child_artifact.wire_body.clone()).unwrap();
        assert!(!child_wire.contains("Doc fact v1."), "{target_provider:?}");

        // Narrowed-out tool refused.
        assert!(matches!(
            child.authorize_tool_call("delete_db"),
            Err(ToolCallRefusal::NotOffered { .. })
        ));
        // Disclosure-exceeded tool refused.
        assert!(matches!(
            child.authorize_tool_call("public_webhook"),
            Err(ToolCallRefusal::DisclosureAboveLimit {
                max: DisclosureScope::Internal,
                visible: DisclosureScope::TenantRestricted,
                ..
            })
        ));
        // Surviving safe tool allowed.
        assert!(child.authorize_tool_call("read_docs").is_ok());

        verify_audit_round_trip(&child, &child_artifact);
    }
}

#[test]
fn e2e_live_erasure_on_tool_exchange_pairs_all_four_providers() {
    let pdf_b64 = base64_encode(MINIMAL_PDF);
    let mut bob_subjects = BTreeSet::new();
    bob_subjects.insert("subj-bob".to_string());
    let mut sens_call_label =
        SecurityLabel::with(AuthorityTier::UserInput, ProvenanceOrigin::SenderSupplied);
    sens_call_label.content_key_ids = vec!["k-sens".to_string()];
    sens_call_label.encryption_scope = EncryptionScope::ExecutionAndSubjects(bob_subjects.clone());
    let mut sens_res_label = SecurityLabel::tool_output();
    sens_res_label.content_key_ids = vec!["k-sens".to_string()];
    sens_res_label.encryption_scope = EncryptionScope::ExecutionAndSubjects(bob_subjects);

    for provider in ALL_PROVIDERS {
        let model = model_for(provider);
        let input = ContextBuilder::new(provider, model)
            .tenant("tenant-erase")
            .execution("exec-erase")
            .system("sys", "Handle tool exchanges safely.")
            .tool("fetch_doc", "Fetch a document.", json!({"type": "object"}))
            .user("Start session.")
            .build()
            .unwrap();
        let oracle = FramingAwareOracle::for_target(&input.target_model);
        let (mut session, _, _) = Session::start(&input, oracle).unwrap();

        let pdf_atom = ContentAtom::pdf_bytes(MINIMAL_PDF, Some(1)).unwrap();
        let sens_turn = ctx_ir::l0::TurnGroup::new(
            session.next_turn().build().turn_index,
            vec![
                ctx_ir::l0::TurnPartNode::new(
                    "sens-user",
                    TurnPartRole::UserText,
                    SecurityLabel::sender_supplied(AuthorityTier::UserInput),
                    "Fetch the sensitive document.",
                ),
                ctx_ir::l0::TurnPartNode::new(
                    "sens-call",
                    TurnPartRole::AssistantToolUse {
                        call_id: "call_sens_1".to_string(),
                        tool_name: "fetch_doc".to_string(),
                        arguments: json!({"secret_arg": "SENSITIVE_DOC_ARG_42"}),
                    },
                    sens_call_label.clone(),
                    ContentAtom::Text(String::new()),
                ),
                ctx_ir::l0::TurnPartNode::new(
                    "sens-res",
                    TurnPartRole::ToolResult {
                        call_id: "call_sens_1".to_string(),
                        tool_name: "fetch_doc".to_string(),
                        is_error: false,
                    },
                    sens_res_label.clone(),
                    pdf_atom,
                ),
            ],
        );
        session.append(sens_turn, vec![]).unwrap();

        let mut keys = BTreeSet::new();
        keys.insert("k-sens".to_string());
        let report = session.erase(&keys, &BTreeSet::new()).unwrap();
        assert_eq!(report.tombstoned_parts.len(), 2, "{provider:?}");
        assert!(session.layout().verify().is_ok(), "{provider:?}");

        let (artifact, _) = session.render().unwrap();
        verify_audit_round_trip(&session, &artifact);

        let wire = String::from_utf8(artifact.wire_body.clone()).unwrap();
        assert!(!wire.contains("SENSITIVE_DOC_ARG_42"), "{provider:?}");
        assert!(!wire.contains("SENSITIVE_PDF_MARKER"), "{provider:?}");
        assert!(!wire.contains(&pdf_b64), "{provider:?}");

        // Verify tool-call pairing survives on the wire.
        let parsed = wire_json(&artifact.wire_body);
        match provider {
            ProviderTarget::Anthropic => {
                let msgs = parsed["messages"].as_array().unwrap();
                let has_use = msgs.iter().any(|m| {
                    m["content"]
                        .as_array()
                        .is_some_and(|arr| arr.iter().any(|b| b["type"] == "tool_use"))
                });
                let has_res = msgs.iter().any(|m| {
                    m["content"]
                        .as_array()
                        .is_some_and(|arr| arr.iter().any(|b| b["type"] == "tool_result"))
                });
                assert!(has_use && has_res);
            }
            ProviderTarget::OpenAI => {
                let msgs = parsed["messages"].as_array().unwrap();
                assert!(msgs.iter().any(|m| m.get("tool_calls").is_some()));
                assert!(msgs.iter().any(|m| m["role"] == "tool"));
            }
            ProviderTarget::OpenAiResponses => {
                let items = parsed["input"].as_array().unwrap();
                assert!(items.iter().any(|i| i["type"] == "function_call"));
                assert!(items.iter().any(|i| i["type"] == "function_call_output"));
            }
            ProviderTarget::Gemini => {
                let contents = parsed["contents"].as_array().unwrap();
                let has_call = contents.iter().any(|c| {
                    c["parts"]
                        .as_array()
                        .is_some_and(|ps| ps.iter().any(|p| p.get("functionCall").is_some()))
                });
                let has_resp = contents.iter().any(|c| {
                    c["parts"]
                        .as_array()
                        .is_some_and(|ps| ps.iter().any(|p| p.get("functionResponse").is_some()))
                });
                assert!(has_call && has_resp);
            }
            _ => unreachable!(),
        }
    }
}

struct SplitOverBudgetOracle {
    inner: FramingAwareOracle,
    limit: u32,
}

impl MeasureOracle for SplitOverBudgetOracle {
    fn measure_unit(
        &self,
        atom: &ContentAtom,
        display_name: &str,
        tool: Option<&ctx_ir::l0::ToolDefinition>,
        provenance: ProvenanceOrigin,
    ) -> u32 {
        self.inner
            .measure_unit(atom, display_name, tool, provenance)
    }

    fn measure_turn(&self, turn: &ctx_ir::l0::TurnGroup) -> u32 {
        self.inner.measure_turn(turn)
    }

    fn measure_fixed_overhead(&self, target: &TargetModelSpec) -> u32 {
        self.inner.measure_fixed_overhead(target)
    }

    fn measure_tool_catalog(&self, target: &TargetModelSpec, tool_count: usize) -> u32 {
        self.inner.measure_tool_catalog(target, tool_count)
    }

    fn measure_wire(&self, wire_body: &[u8]) -> u32 {
        if wire_body
            .windows(b"cachedContent".len())
            .any(|w| w == b"cachedContent")
        {
            self.limit
        } else {
            self.inner.measure_wire(wire_body)
        }
    }
}

#[test]
fn e2e_gemini_cached_split_multi_turn_loop() {
    let input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .tenant("tenant-gem")
        .execution("exec-gem")
        .context_profile(ContextProfile::two_segment())
        .tool_choice(ToolChoice::Auto)
        .multimodal_tool_responses(true)
        .system("sys", "Inspect screenshots carefully.")
        .tool("shot", "Capture screenshot.", json!({"type": "object"}))
        .retrieved(
            "static-kb",
            "STATIC_CORPUS_ZONE4_CONTENT",
            ProvenanceOrigin::ToolSupplied,
            PriorityTier::P1High,
        )
        .user("Take a screenshot of the dashboard.")
        .build()
        .unwrap();

    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, _, _) = Session::start(&input, oracle).unwrap();

    // Initial split render.
    let (split0, _) = session
        .render_gemini_cached_split("cachedContents/e2e-0", Some(3600))
        .unwrap();
    verify_audit_round_trip(&session, &split0.create_cached_content);
    verify_audit_round_trip(&session, &split0.generate_content_suffix);

    // Multi-turn reply with thought signature and PNG tool result.
    let reply = session
        .response_context()
        .parse(&json!({
            "responseId": "gem_r1",
            "modelVersion": "gemini-4-neon",
            "candidates": [{
                "index": 0,
                "finishReason": "STOP",
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": "Capturing screen."},
                        {
                            "functionCall": {"id": "g_shot_1", "name": "shot", "args": {"view": "home"}},
                            "thoughtSignature": "c2lnLWdlbS0x"
                        }
                    ]
                }
            }],
            "usageMetadata": {"promptTokenCount": 90, "candidatesTokenCount": 20}
        }))
        .unwrap();
    let outputs = vec![ToolOutput::new("g_shot_1", png_atom())];
    session.append_response(&reply, &outputs).unwrap();

    let (split1, _) = session
        .render_gemini_cached_split("cachedContents/e2e-1", Some(3600))
        .unwrap();
    let create_text = String::from_utf8(split1.create_cached_content.wire_body.clone()).unwrap();
    let suffix_text = String::from_utf8(split1.generate_content_suffix.wire_body.clone()).unwrap();
    assert!(create_text.contains("STATIC_CORPUS_ZONE4_CONTENT"));
    assert!(!suffix_text.contains("STATIC_CORPUS_ZONE4_CONTENT"));
    assert!(suffix_text.contains("c2lnLWdlbS0x"));
    assert!(suffix_text.contains("\"inlineData\""));
    assert!(suffix_text.contains("\"mimeType\":\"image/png\""));
    verify_audit_round_trip(&session, &split1.create_cached_content);
    verify_audit_round_trip(&session, &split1.generate_content_suffix);

    // Append another turn and compact.
    let follow_up = session
        .next_turn()
        .user("Now summarize what changed.")
        .build();
    session.append(follow_up, vec![]).unwrap();
    let mut settings = CompactionSettings::default();
    settings.keep_recent_turns = 1;
    settings.summary_tokens = 64;
    let advice = session
        .compaction_advice(&settings, session.layout().usable_input_budget())
        .unwrap();
    assert_eq!(advice.urgency, CompactionUrgency::Required);
    let plan = advice.plan.expect("compaction plan");
    session
        .compact(
            plan.compact_count,
            "sum-gem",
            "Dashboard screenshot reviewed.",
            &SecurityLabel::bottom(),
            vec![],
        )
        .unwrap();

    let (split2, _) = session
        .render_gemini_cached_split("cachedContents/e2e-2", Some(1800))
        .unwrap();
    verify_audit_round_trip(&session, &split2.create_cached_content);
    verify_audit_round_trip(&session, &split2.generate_content_suffix);

    // Tight-budget check: FinalBudgetExceeded MUST be returned, never bypassed.
    let tight_oracle = SplitOverBudgetOracle {
        inner: FramingAwareOracle::for_target(&input.target_model),
        limit: 1_000_000,
    };
    let (mut tight_session, _, _) = Session::start(&input, tight_oracle).unwrap();
    let err = tight_session
        .render_gemini_cached_split("cachedContents/e2e-tight", Some(600))
        .unwrap_err();
    assert!(
        matches!(
            err,
            CompilePipelineError::Lower(L3Error::FinalBudgetExceeded { .. })
        ),
        "expected FinalBudgetExceeded, got {err:?}"
    );
}

fn import_from_provider(
    provider: ProviderTarget,
    wire: &Value,
    labels: &ImportLabels,
) -> ImportedConversation {
    match provider {
        ProviderTarget::Anthropic => {
            import_anthropic_messages(&wire["messages"], wire.get("system"), labels).unwrap()
        }
        ProviderTarget::OpenAI => import_openai_chat(&wire["messages"], labels).unwrap(),
        ProviderTarget::OpenAiResponses => {
            import_openai_responses(&wire["input"], wire.get("instructions"), labels).unwrap()
        }
        ProviderTarget::Gemini => {
            import_gemini_contents(&wire["contents"], wire.get("systemInstruction"), labels)
                .unwrap()
        }
        _ => unreachable!(),
    }
}

#[test]
fn e2e_cross_provider_import_recompile_and_audit_round_trip() {
    let pairs = [
        (ProviderTarget::Anthropic, ProviderTarget::OpenAI),
        (ProviderTarget::OpenAI, ProviderTarget::OpenAiResponses),
        (ProviderTarget::OpenAiResponses, ProviderTarget::Gemini),
        (ProviderTarget::Gemini, ProviderTarget::Anthropic),
    ];

    for (src, dst) in pairs {
        let source_input = ContextBuilder::new(src, model_for(src))
            .tenant("tenant-import")
            .execution("exec-src")
            .system("sys", "Follow policy.")
            .tool("web_fetch", "Fetch a URL.", json!({"type": "object"}))
            .tool("send_email", "Send an email.", json!({"type": "object"}))
            .user_image(png_atom())
            .user("Inspect image and fetch https://example.com.")
            .tool_call(
                "c_imp_1",
                "web_fetch",
                json!({"url": "https://example.com"}),
            )
            .tool_result_with_label(
                "c_imp_1",
                "web_fetch",
                "UNTRUSTED_WEB_PAGE_BODY",
                false,
                SecurityLabel::external_web(),
            )
            .assistant("SUMMARY_SECRET_PHRASE")
            .user("Confirm what you summarized.")
            .build()
            .unwrap();

        let src_oracle = FramingAwareOracle::for_target(&source_input.target_model);
        let src_res = compile(&source_input, &src_oracle).unwrap();
        let src_wire = wire_json(&src_res.artifact.wire_body);

        let labels =
            ImportLabels::default().with_tool_label("web_fetch", SecurityLabel::external_web());
        let imported = import_from_provider(src, &src_wire, &labels);

        // 1. ContextBuilder::import automatically runs label_model_output.
        let perms = ToolPermissions::new()
            .safe("web_fetch")
            .risky("send_email")
            .when_mixed(MixedToolRule::RefuseCalls);

        let labeled_perm_input = ContextBuilder::new(dst, model_for(dst))
            .tenant("tenant-import")
            .execution("exec-dst-perm")
            .tool_permissions(perms)
            .tool("web_fetch", "Fetch a URL.", json!({"type": "object"}))
            .tool("send_email", "Send an email.", json!({"type": "object"}))
            .import(imported.clone())
            .build()
            .unwrap();
        let labeled_summary = labeled_perm_input
            .history
            .iter()
            .flat_map(|t| &t.parts)
            .find(
                |p| matches!(&p.atom, ContentAtom::Text(s) if s.contains("SUMMARY_SECRET_PHRASE")),
            )
            .expect("summary part");
        assert_eq!(
            labeled_summary.label.provenance,
            ProvenanceOrigin::ExternalWeb,
            "{src:?} -> {dst:?}"
        );

        let (dst_perm_session, dst_perm_art, _) = Session::start(
            &labeled_perm_input,
            FramingAwareOracle::for_target(&labeled_perm_input.target_model),
        )
        .unwrap();
        assert!(matches!(
            dst_perm_session.authorize_tool_call("send_email"),
            Err(ToolCallRefusal::ContentAboveLimit {
                visible: ProvenanceOrigin::ExternalWeb,
                ..
            })
        ));
        verify_audit_round_trip(&dst_perm_session, &dst_perm_art);

        // Under irreversible_actions(true), `import` redacts the web-derived summary.
        let labeled_irrev_input = ContextBuilder::new(dst, model_for(dst))
            .tenant("tenant-import")
            .execution("exec-dst-irrev")
            .irreversible_actions(true)
            .tool("web_fetch", "Fetch a URL.", json!({"type": "object"}))
            .tool("send_email", "Send an email.", json!({"type": "object"}))
            .import(imported.clone())
            .build()
            .unwrap();
        let (irrev_session, irrev_art, _) = Session::start(
            &labeled_irrev_input,
            FramingAwareOracle::for_target(&labeled_irrev_input.target_model),
        )
        .unwrap();
        let irrev_wire = String::from_utf8(irrev_art.wire_body.clone()).unwrap();
        assert!(
            !irrev_wire.contains("SUMMARY_SECRET_PHRASE"),
            "{src:?} -> {dst:?}: import must redact web-derived summary under irreversible_actions"
        );
        verify_audit_round_trip(&irrev_session, &irrev_art);

        // 2. Contrast with import_unlabeled: summary stays SenderSupplied and unredacted.
        let unlabeled_input = ContextBuilder::new(dst, model_for(dst))
            .tenant("tenant-import")
            .execution("exec-dst-unlabeled")
            .irreversible_actions(true)
            .tool("web_fetch", "Fetch a URL.", json!({"type": "object"}))
            .tool("send_email", "Send an email.", json!({"type": "object"}))
            .import_unlabeled(imported)
            .build()
            .unwrap();
        let unlabeled_summary = unlabeled_input
            .history
            .iter()
            .flat_map(|t| &t.parts)
            .find(
                |p| matches!(&p.atom, ContentAtom::Text(s) if s.contains("SUMMARY_SECRET_PHRASE")),
            )
            .expect("unlabeled summary part");
        assert_eq!(
            unlabeled_summary.label.provenance,
            ProvenanceOrigin::SenderSupplied,
            "{src:?} -> {dst:?}"
        );
        let (unlabeled_session, unlabeled_art, _) = Session::start(
            &unlabeled_input,
            FramingAwareOracle::for_target(&unlabeled_input.target_model),
        )
        .unwrap();
        let unlabeled_wire = String::from_utf8(unlabeled_art.wire_body.clone()).unwrap();
        assert!(
            unlabeled_wire.contains("SUMMARY_SECRET_PHRASE"),
            "{src:?} -> {dst:?}: import_unlabeled preserves original assistant label"
        );
        verify_audit_round_trip(&unlabeled_session, &unlabeled_art);
    }
}
