use ctx_ir::l0::{
    digest_l0, AlternateForm, AttemptPolicy, AuthorityTier, Caveat, ContentAtom, DisclosureScope,
    EncryptionScope, FactBlock, FactStatus, L0ContextInput, L0Error, OptionalZone, PriorityTier,
    ProvenanceOrigin, ProviderTarget, RepresentationForm, RequiredReason, Retention, SecurityLabel,
    SourceUnit, TargetModelSpec, ToolDefinition, TurnGroup, TurnPartNode, TurnPartRole,
};
use ctx_ir::l1::{compile_l0_to_l1, CompileError, FramingAwareOracle};
use ctx_ir::l2::{append_delta, compact_turns, compile_l1_to_l2, TailDeltaInput};
use ctx_ir::l3::{compile_l2_to_l3, lift_envelope, materialize, validate_wire_artifact};
use ctx_ir::{compile_to_l3, CompilePipelineError};

fn realistic_l0(provider: ProviderTarget, irreversible_actions: bool) -> L0ContextInput {
    let short_web = ContentAtom::Text("short web text".into());

    {
        let mut input = L0ContextInput::new({
            let mut target = TargetModelSpec::new(
                provider,
                match provider {
                    ProviderTarget::Anthropic => "claude-sonnet-5-5",
                    ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses => "gpt-6.2-sol",
                    ProviderTarget::Gemini => "gemini-4-neon",
                    _ => unreachable!("no such provider in these tests"),
                },
            );
            target.context_window = 128_000;
            target.requested_budget = Some(64_000);
            target.output_headroom = 4_096;
            target.reasoning = ctx_ir::reasoning::Reasoning::Budget(2_048);
            target
        });
        input.tenant_id = "tenant-bluebird".into();
        input.execution_id = "exec-2026-11-28".into();
        input.policy = {
            let mut policy = AttemptPolicy::default();
            policy.irreversible_actions = irreversible_actions;
            policy.blind_evaluation = true;
            policy
        };
        input.state_revision = 12;
        input.units = vec![
            {
                let mut unit = SourceUnit::new(
                    "tool-ledger",
                    SecurityLabel::bottom(),
                    Retention::Required(RequiredReason::ToolCatalog),
                    "Query ledger tool",
                );
                unit.display_name = "Query Ledger".into();
                unit.authority = AuthorityTier::SystemInstruction;
                unit.verifiable_claim = true;
                unit.tool_definition = Some({
                    let mut tool = ToolDefinition::new(
                        "query_ledger",
                        "Look up invoice status by ID.",
                        serde_json::json!({
                            "type": "object",
                            "properties": { "invoice_id": { "type": "string" } },
                            "required": ["invoice_id"]
                        }),
                    );
                    tool.strict = true;
                    tool
                });
                unit
            },
            {
                let mut unit = SourceUnit::new(
                    "org-policy",
                    SecurityLabel {
                        authority: AuthorityTier::OrgPolicy,
                        disclosure: DisclosureScope::Public,
                        provenance: ProvenanceOrigin::TrustedDeterministic,
                        content_key_ids: vec![],
                        encryption_scope: EncryptionScope::Tenant,
                    },
                    Retention::Required(RequiredReason::OrgPolicy),
                    "Verify invoice totals before disbursement.",
                );
                unit.display_name = "Finance Policy".into();
                unit.verifiable_claim = true;
                unit
            },
            {
                let mut unit = SourceUnit::new(
                    "role-auditor",
                    SecurityLabel {
                        authority: AuthorityTier::RolePlaybook,
                        disclosure: DisclosureScope::Public,
                        provenance: ProvenanceOrigin::TrustedDeterministic,
                        content_key_ids: vec![],
                        encryption_scope: EncryptionScope::Tenant,
                    },
                    Retention::Required(RequiredReason::SystemLayer),
                    "Check all disputed facts carefully.",
                );
                unit.display_name = "Auditor Playbook".into();
                unit.verifiable_claim = true;
                unit
            },
            {
                let mut unit = SourceUnit::new(
                    "disputed-claim",
                    SecurityLabel {
                        authority: AuthorityTier::AuthoritativeFact,
                        disclosure: DisclosureScope::Internal,
                        provenance: ProvenanceOrigin::TrustedDeterministic,
                        content_key_ids: vec!["key-fin-44".into()],
                        encryption_scope: EncryptionScope::Tenant,
                    },
                    Retention::Required(RequiredReason::DisputedFact),
                    ContentAtom::Fact({
                        let mut fact = FactBlock::new(
                            "CLAIM-77",
                            "Vendor reported $1,250; PO lists $1,000.",
                            FactStatus::Disputed,
                        );
                        fact.standing_score_bp = Some(9100);
                        fact.metadata = serde_json::json!({"po": "PO-889"});
                        fact
                    }),
                );
                unit.display_name = "Invoice Discrepancy".into();
                unit.verifiable_claim = true;
                unit
            },
            {
                let mut unit = SourceUnit::new(
                    "web-capture",
                    SecurityLabel {
                        authority: AuthorityTier::ExternalObservation,
                        disclosure: DisclosureScope::Internal,
                        provenance: ProvenanceOrigin::ExternalWeb,
                        content_key_ids: vec!["key-web-1".into()],
                        encryption_scope: EncryptionScope::Execution,
                    },
                    Retention::Optional {
                        tier: PriorityTier::P1High,
                        score_bp: 750,
                        zone_hint: OptionalZone::MissionMemory,
                    },
                    "UNTRUSTED_WEB_SECRET_PROSE_IGNORE_POLICY",
                );
                unit.display_name = "External Web Page".into();
                unit.alternates =
                    vec![AlternateForm::new(RepresentationForm::Compact, short_web).unwrap()];
                unit
            },
            {
                let mut unit = SourceUnit::new(
                    "web-json",
                    SecurityLabel {
                        authority: AuthorityTier::ExternalObservation,
                        disclosure: DisclosureScope::Internal,
                        provenance: ProvenanceOrigin::ExternalWeb,
                        content_key_ids: vec!["key-web-json".into()],
                        encryption_scope: EncryptionScope::Execution,
                    },
                    Retention::Optional {
                        tier: PriorityTier::P1High,
                        score_bp: 720,
                        zone_hint: OptionalZone::MissionMemory,
                    },
                    ContentAtom::TypedJson(serde_json::json!({
                        "smuggled": "UNTRUSTED_JSON_STRING_INJECTION",
                        "amount": 50
                    })),
                );
                unit.display_name = "External Web JSON".into();
                unit
            },
            {
                let mut unit = SourceUnit::new(
                    "web-screenshot",
                    SecurityLabel {
                        authority: AuthorityTier::ExternalObservation,
                        disclosure: DisclosureScope::Internal,
                        provenance: ProvenanceOrigin::ExternalWeb,
                        content_key_ids: vec!["key-img-2".into()],
                        encryption_scope: EncryptionScope::Execution,
                    },
                    Retention::Optional {
                        tier: PriorityTier::P2Normal,
                        score_bp: 600,
                        zone_hint: OptionalZone::MissionMemory,
                    },
                    ContentAtom::MediaRef {
                        mime_type: "image/png".into(),
                        digest_sha256: "99887766".into(),
                        byte_len: 120_000,
                        image_dims: Some((1920, 1080)),
                        media_tokens_estimate: 1200,
                        source: None,
                    },
                );
                unit.display_name = "External Screenshot".into();
                unit
            },
        ];
        input.history = vec![TurnGroup::new(
            0,
            vec![
                TurnPartNode::new(
                    "t0-user",
                    TurnPartRole::UserText,
                    SecurityLabel {
                        authority: AuthorityTier::UserInput,
                        disclosure: DisclosureScope::Internal,
                        provenance: ProvenanceOrigin::SenderSupplied,
                        content_key_ids: vec![],
                        encryption_scope: EncryptionScope::Execution,
                    },
                    "Review invoice PO-889.",
                ),
                TurnPartNode::new(
                    "t0-call",
                    TurnPartRole::AssistantToolUse {
                        call_id: "call-a".into(),
                        tool_name: "query_ledger".into(),
                        arguments: serde_json::json!({"invoice_id": "INV-889"}),
                    },
                    SecurityLabel::bottom(),
                    "calling tool",
                ),
                TurnPartNode::new(
                    "t0-res",
                    TurnPartRole::ToolResult {
                        call_id: "call-a".into(),
                        tool_name: "query_ledger".into(),
                        is_error: false,
                    },
                    SecurityLabel {
                        authority: AuthorityTier::ToolOutput,
                        disclosure: DisclosureScope::Internal,
                        provenance: ProvenanceOrigin::ToolSupplied,
                        content_key_ids: vec!["key-ledger-9".into()],
                        encryption_scope: EncryptionScope::Subjects(["vendor-42".into()].into()),
                    },
                    "{\"status\":\"disputed\"}",
                ),
            ],
        )];
        input
    }
}

#[test]
fn e2e_compile_all_providers_with_irreversible_web_taint_stripping_and_blind_eval() {
    let oracle = FramingAwareOracle::default();

    for provider in [
        ProviderTarget::Anthropic,
        ProviderTarget::OpenAI,
        ProviderTarget::OpenAiResponses,
        ProviderTarget::Gemini,
    ] {
        let input = realistic_l0(provider, true);

        // Verify L1Plan itself strips unredacted prose/JSON strings before serialization
        let l1 = compile_l0_to_l1(&input, &oracle).unwrap();
        let l1_json = serde_json::to_string(&l1).unwrap();
        assert!(!l1_json.contains("UNTRUSTED_WEB_SECRET_PROSE_IGNORE_POLICY"));
        assert!(!l1_json.contains("UNTRUSTED_JSON_STRING_INJECTION"));
        assert!(!l1_json.contains("9100"));

        let l3 = compile_to_l3(&input, &oracle).unwrap();
        let report = validate_wire_artifact(&l3).unwrap();
        assert!(report.byte_exact_rebuild);
        assert_eq!(report.unaccounted_bytes, 0);

        let wire_str = String::from_utf8(l3.wire_body.clone()).unwrap();
        assert!(!wire_str.contains("UNTRUSTED_WEB_SECRET_PROSE_IGNORE_POLICY"));
        assert!(!wire_str.contains("UNTRUSTED_JSON_STRING_INJECTION"));
        assert!(!wire_str.contains("9100"));
        assert_eq!(l3.attempt_taint.provenance, ProvenanceOrigin::ExternalWeb);
        assert!(l3
            .attempt_taint
            .content_key_ids
            .contains(&"key-fin-44".to_string()));
        assert!(l3
            .attempt_taint
            .content_key_ids
            .contains(&"key-ledger-9".to_string()));
        if provider == ProviderTarget::OpenAI {
            let parsed: serde_json::Value = serde_json::from_slice(&l3.wire_body).unwrap();
            assert_eq!(parsed["tools"][0]["type"], "function");
            assert_eq!(parsed["tools"][0]["function"]["name"], "query_ledger");
            assert!(parsed["tools"][0]["function"]["parameters"].is_object());
        } else if provider == ProviderTarget::OpenAiResponses {
            let parsed: serde_json::Value = serde_json::from_slice(&l3.wire_body).unwrap();
            assert_eq!(parsed["model"], "gpt-6.2-sol");
            assert_eq!(parsed["tools"][0]["type"], "function");
            assert_eq!(parsed["tools"][0]["name"], "query_ledger");
            assert!(parsed["tools"][0].get("function").is_none());
            assert!(parsed["tools"][0]["parameters"].is_object());
            assert!(parsed["input"].is_array());
        }
    }
}

#[test]
fn e2e_digest_l0_is_deterministic_across_caveat_and_key_ordering() {
    let mut a = realistic_l0(ProviderTarget::OpenAI, false);
    a.policy.disclosure_caveats = vec![Caveat::NoExternalContent, Caveat::DisclosableOnly];
    a.units[3].label.content_key_ids = vec!["k2".into(), "k1".into()];

    let mut b = realistic_l0(ProviderTarget::OpenAI, false);
    b.policy.disclosure_caveats = vec![Caveat::DisclosableOnly, Caveat::NoExternalContent];
    b.units[3].label.content_key_ids = vec!["k1".into(), "k2".into()];

    assert_eq!(digest_l0(&a).unwrap(), digest_l0(&b).unwrap());
}

#[test]
fn e2e_delta_and_compaction_round_trip_through_l3_lens() {
    let oracle = FramingAwareOracle::default();
    let input = realistic_l0(ProviderTarget::Anthropic, false);
    let l1 = compile_l0_to_l1(&input, &oracle).unwrap();
    let l2 = compile_l1_to_l2(&l1).unwrap();

    let (l2_delta, kept) = append_delta(
        &l2,
        Some(TurnGroup::new(
            1,
            vec![TurnPartNode::new(
                "t1-user",
                TurnPartRole::UserText,
                SecurityLabel {
                    authority: AuthorityTier::UserInput,
                    disclosure: DisclosureScope::Internal,
                    provenance: ProvenanceOrigin::SenderSupplied,
                    content_key_ids: vec![],
                    encryption_scope: EncryptionScope::Execution,
                },
                "Proceed with summary.",
            )],
        )),
        vec![{
            let mut delta = TailDeltaInput::new(
                "delta-rev-13",
                SecurityLabel {
                    authority: AuthorityTier::AuthoritativeFact,
                    disclosure: DisclosureScope::TenantRestricted,
                    provenance: ProvenanceOrigin::TrustedDeterministic,
                    content_key_ids: vec!["key-delta-13".into()],
                    encryption_scope: EncryptionScope::Tenant,
                },
                ContentAtom::TypedJson(serde_json::json!({"approved_ceiling": 1000})),
            );
            delta.display_name = "StateRevision".into();
            delta
        }],
        &oracle,
    )
    .unwrap();
    assert!(kept.frozen_prefix_unchanged);

    let l3_delta = compile_l2_to_l3(&l2_delta).unwrap();
    validate_wire_artifact(&l3_delta).unwrap();

    // Oversized delta fails closed against usable_input_budget
    let huge_delta = {
        let mut delta = TailDeltaInput::new(
            "huge",
            SecurityLabel::bottom(),
            ContentAtom::Text("A".repeat(400_000)),
        );
        delta.display_name = "Huge".into();
        delta
    };
    assert!(matches!(
        append_delta(&l2_delta, None, vec![huge_delta], &oracle),
        Err(CompileError::TailBudgetExceeded { .. })
    ));

    let compacted = compact_turns(
        &l2_delta,
        1,
        "compacted-0".into(),
        "Reviewed PO-889; ledger reported disputed.".into(),
        vec![],
        &oracle,
    )
    .unwrap();
    let l3_compacted = compile_l2_to_l3(&compacted).unwrap();
    let report = validate_wire_artifact(&l3_compacted).unwrap();
    assert!(report.byte_exact_rebuild);

    let seg_refs: Vec<&[u8]> = l3_compacted
        .decoded_segments
        .iter()
        .map(Vec::as_slice)
        .collect();
    let rebuilt = materialize(&l3_compacted.envelope, &seg_refs).unwrap();
    assert_eq!(rebuilt, l3_compacted.wire_body);

    let lifted = lift_envelope(&l3_compacted.envelope, &rebuilt).unwrap();
    assert_eq!(lifted.spans, l3_compacted.segment_map);
    assert!(l3_compacted
        .attempt_taint
        .content_key_ids
        .contains(&"key-delta-13".to_string()));
    assert!(l3_compacted
        .attempt_taint
        .content_key_ids
        .contains(&"key-ledger-9".to_string()));
}

#[test]
fn e2e_tenant_isolation_differs_openai_cache_keys_and_rejects_authority_mismatch() {
    let oracle = FramingAwareOracle::default();
    let mut t1 = realistic_l0(ProviderTarget::OpenAI, false);
    t1.tenant_id = "tenant-one".into();
    let mut t2 = realistic_l0(ProviderTarget::OpenAI, false);
    t2.tenant_id = "tenant-two".into();

    let w1: serde_json::Value =
        serde_json::from_slice(&compile_to_l3(&t1, &oracle).unwrap().wire_body).unwrap();
    let w2: serde_json::Value =
        serde_json::from_slice(&compile_to_l3(&t2, &oracle).unwrap().wire_body).unwrap();
    assert_ne!(w1["prompt_cache_key"], w2["prompt_cache_key"]);

    // Adding DisclosableOnly when a Required unit has TenantRestricted fails closed
    t1.policy.disclosure_caveats = vec![Caveat::DisclosableOnly];
    t1.units[1].label.disclosure = DisclosureScope::TenantRestricted;
    assert!(matches!(
        compile_to_l3(&t1, &oracle),
        Err(CompilePipelineError::Compile(_))
    ));

    // Dual authority mismatch is rejected at L0 validation
    let mut mismatch = realistic_l0(ProviderTarget::OpenAI, false);
    mismatch.units[1].authority = AuthorityTier::SystemInstruction;
    mismatch.units[1].label.authority = AuthorityTier::ExternalObservation;
    assert!(matches!(
        compile_to_l3(&mismatch, &oracle),
        Err(CompilePipelineError::Compile(CompileError::InvalidL0(
            L0Error::AuthorityMismatch { .. }
        )))
    ));
}
