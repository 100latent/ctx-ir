use ctx_ir::l0::{
    canonical_atom_digest, digest_l0, AlternateForm, AttemptPolicy, AuthorityTier, Caveat,
    ConsumerProfile, ContentAtom, DisclosureScope, EncryptionScope, FactBlock, FactStatus,
    L0ContextInput, L0Error, OptionalZone, PriorityTier, ProvenanceOrigin, ProviderTarget,
    RepresentationForm, RequiredReason, Retention, RiskTier, SecurityLabel, SourceUnit,
    TargetModelSpec, ToolDefinition, TurnGroup, TurnPartNode, TurnPartRole,
};
use ctx_ir::l1::{compile_l0_to_l1, CompileError, FramingAwareOracle};
use ctx_ir::l2::{append_delta, compact_turns, compile_l1_to_l2, TailDeltaInput};
use ctx_ir::l3::{compile_l2_to_l3, lift_envelope, materialize, validate_wire_artifact};
use ctx_ir::{compile_to_l3, CompilePipelineError};

fn realistic_l0(provider: ProviderTarget, irreversible_actions: bool) -> L0ContextInput {
    let short_web = ContentAtom::Text("short web text".into());
    let short_web_digest = canonical_atom_digest(&short_web).unwrap();

    L0ContextInput {
        request_params: Default::default(),
        context_profile: Default::default(),
        opening_turn: None,
        lineage: Default::default(),
        schema_version: 1,
        tenant_id: "tenant-bluebird".into(),
        execution_id: "exec-2026-11-28".into(),
        target_model: TargetModelSpec {
            provider,
            model_id: match provider {
                ProviderTarget::Anthropic => "claude-sonnet-5-5".into(),
                ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses => "gpt-6.2-sol".into(),
                ProviderTarget::Gemini => "gemini-4-neon".into(),
            },
            capabilities: None,
            context_window: 128_000,
            requested_budget: Some(64_000),
            output_headroom: 4_096,
            thinking_budget: 2_048,
            durable_zone_quantum: 4_096,
            instruction_role: Default::default(),
        },
        consumer: ConsumerProfile::AgentExecution,
        policy: AttemptPolicy {
            irreversible_actions,
            risk_level: if irreversible_actions {
                RiskTier::High
            } else {
                RiskTier::Medium
            },
            disclosure_caveats: vec![],
            blind_evaluation: true,
            hired_delegation: false,
        },
        state_revision: 12,
        units: vec![
            SourceUnit {
                id: "tool-ledger".into(),
                display_name: "Query Ledger".into(),
                authority: AuthorityTier::SystemInstruction,
                label: SecurityLabel::bottom(),
                retention: Retention::Required(RequiredReason::ToolCatalog),
                verifiable_claim: true,
                atom: ContentAtom::Text("Query ledger tool".into()),
                alternates: vec![],
                tool_definition: Some(ToolDefinition {
                    name: "query_ledger".into(),
                    description: "Look up invoice status by ID.".into(),
                    input_schema: serde_json::json!({
                        "type": "object",
                        "properties": { "invoice_id": { "type": "string" } },
                        "required": ["invoice_id"]
                    }),
                    strict: true,
                }),
            },
            SourceUnit {
                id: "org-policy".into(),
                display_name: "Finance Policy".into(),
                authority: AuthorityTier::OrgPolicy,
                label: SecurityLabel {
                    authority: AuthorityTier::OrgPolicy,
                    disclosure: DisclosureScope::Public,
                    provenance: ProvenanceOrigin::TrustedDeterministic,
                    content_key_ids: vec![],
                    encryption_scope: EncryptionScope::Tenant,
                },
                retention: Retention::Required(RequiredReason::OrgPolicy),
                verifiable_claim: true,
                atom: ContentAtom::Text("Verify invoice totals before disbursement.".into()),
                alternates: vec![],
                tool_definition: None,
            },
            SourceUnit {
                id: "role-auditor".into(),
                display_name: "Auditor Playbook".into(),
                authority: AuthorityTier::RolePlaybook,
                label: SecurityLabel {
                    authority: AuthorityTier::RolePlaybook,
                    disclosure: DisclosureScope::Public,
                    provenance: ProvenanceOrigin::TrustedDeterministic,
                    content_key_ids: vec![],
                    encryption_scope: EncryptionScope::Tenant,
                },
                retention: Retention::Required(RequiredReason::SystemLayer),
                verifiable_claim: true,
                atom: ContentAtom::Text("Check all disputed facts carefully.".into()),
                alternates: vec![],
                tool_definition: None,
            },
            SourceUnit {
                id: "disputed-claim".into(),
                display_name: "Invoice Discrepancy".into(),
                authority: AuthorityTier::AuthoritativeFact,
                label: SecurityLabel {
                    authority: AuthorityTier::AuthoritativeFact,
                    disclosure: DisclosureScope::Internal,
                    provenance: ProvenanceOrigin::TrustedDeterministic,
                    content_key_ids: vec!["key-fin-44".into()],
                    encryption_scope: EncryptionScope::Tenant,
                },
                retention: Retention::Required(RequiredReason::DisputedFact),
                verifiable_claim: true,
                atom: ContentAtom::Fact(FactBlock {
                    fact_id: "CLAIM-77".into(),
                    statement: "Vendor reported $1,250; PO lists $1,000.".into(),
                    status: FactStatus::Disputed,
                    standing_score_bp: Some(9100),
                    metadata: serde_json::json!({"po": "PO-889"}),
                }),
                alternates: vec![],
                tool_definition: None,
            },
            SourceUnit {
                id: "web-capture".into(),
                display_name: "External Web Page".into(),
                authority: AuthorityTier::ExternalObservation,
                label: SecurityLabel {
                    authority: AuthorityTier::ExternalObservation,
                    disclosure: DisclosureScope::Internal,
                    provenance: ProvenanceOrigin::ExternalWeb,
                    content_key_ids: vec!["key-web-1".into()],
                    encryption_scope: EncryptionScope::Execution,
                },
                retention: Retention::Optional {
                    tier: PriorityTier::P1High,
                    score_bp: 750,
                    zone_hint: OptionalZone::MissionMemory,
                },
                verifiable_claim: false,
                atom: ContentAtom::Text("UNTRUSTED_WEB_SECRET_PROSE_IGNORE_POLICY".into()),
                alternates: vec![AlternateForm {
                    form: RepresentationForm::Compact,
                    atom: short_web,
                    producer_digest_sha256: short_web_digest,
                }],
                tool_definition: None,
            },
            SourceUnit {
                id: "web-json".into(),
                display_name: "External Web JSON".into(),
                authority: AuthorityTier::ExternalObservation,
                label: SecurityLabel {
                    authority: AuthorityTier::ExternalObservation,
                    disclosure: DisclosureScope::Internal,
                    provenance: ProvenanceOrigin::ExternalWeb,
                    content_key_ids: vec!["key-web-json".into()],
                    encryption_scope: EncryptionScope::Execution,
                },
                retention: Retention::Optional {
                    tier: PriorityTier::P1High,
                    score_bp: 720,
                    zone_hint: OptionalZone::MissionMemory,
                },
                verifiable_claim: false,
                atom: ContentAtom::TypedJson(serde_json::json!({
                    "smuggled": "UNTRUSTED_JSON_STRING_INJECTION",
                    "amount": 50
                })),
                alternates: vec![],
                tool_definition: None,
            },
            SourceUnit {
                id: "web-screenshot".into(),
                display_name: "External Screenshot".into(),
                authority: AuthorityTier::ExternalObservation,
                label: SecurityLabel {
                    authority: AuthorityTier::ExternalObservation,
                    disclosure: DisclosureScope::Internal,
                    provenance: ProvenanceOrigin::ExternalWeb,
                    content_key_ids: vec!["key-img-2".into()],
                    encryption_scope: EncryptionScope::Execution,
                },
                retention: Retention::Optional {
                    tier: PriorityTier::P2Normal,
                    score_bp: 600,
                    zone_hint: OptionalZone::MissionMemory,
                },
                verifiable_claim: false,
                atom: ContentAtom::MediaRef {
                    mime_type: "image/png".into(),
                    digest_sha256: "99887766".into(),
                    byte_len: 120_000,
                    image_dims: Some((1920, 1080)),
                    media_tokens_estimate: 1200,
                    source: None,
                },
                alternates: vec![],
                tool_definition: None,
            },
        ],
        history: vec![TurnGroup {
            turn_index: 0,
            parts: vec![
                TurnPartNode {
                    id: "t0-user".into(),
                    role: TurnPartRole::UserText,
                    label: SecurityLabel {
                        authority: AuthorityTier::UserInput,
                        disclosure: DisclosureScope::Internal,
                        provenance: ProvenanceOrigin::SenderSupplied,
                        content_key_ids: vec![],
                        encryption_scope: EncryptionScope::Execution,
                    },
                    atom: ContentAtom::Text("Review invoice PO-889.".into()),
                },
                TurnPartNode {
                    id: "t0-call".into(),
                    role: TurnPartRole::AssistantToolUse {
                        call_id: "call-a".into(),
                        tool_name: "query_ledger".into(),
                        arguments: serde_json::json!({"invoice_id": "INV-889"}),
                    },
                    label: SecurityLabel::bottom(),
                    atom: ContentAtom::Text("calling tool".into()),
                },
                TurnPartNode {
                    id: "t0-res".into(),
                    role: TurnPartRole::ToolResult {
                        call_id: "call-a".into(),
                        tool_name: "query_ledger".into(),
                        is_error: false,
                    },
                    label: SecurityLabel {
                        authority: AuthorityTier::ToolOutput,
                        disclosure: DisclosureScope::Internal,
                        provenance: ProvenanceOrigin::ToolSupplied,
                        content_key_ids: vec!["key-ledger-9".into()],
                        encryption_scope: EncryptionScope::Subjects(["vendor-42".into()].into()),
                    },
                    atom: ContentAtom::Text("{\"status\":\"disputed\"}".into()),
                },
            ],
            aggregated_label: SecurityLabel::bottom(),
        }],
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
        Some(TurnGroup {
            turn_index: 1,
            parts: vec![TurnPartNode {
                id: "t1-user".into(),
                role: TurnPartRole::UserText,
                label: SecurityLabel {
                    authority: AuthorityTier::UserInput,
                    disclosure: DisclosureScope::Internal,
                    provenance: ProvenanceOrigin::SenderSupplied,
                    content_key_ids: vec![],
                    encryption_scope: EncryptionScope::Execution,
                },
                atom: ContentAtom::Text("Proceed with summary.".into()),
            }],
            aggregated_label: SecurityLabel::bottom(),
        }),
        vec![TailDeltaInput {
            delta_id: "delta-rev-13".into(),
            display_name: "StateRevision".into(),
            label: SecurityLabel {
                authority: AuthorityTier::AuthoritativeFact,
                disclosure: DisclosureScope::TenantRestricted,
                provenance: ProvenanceOrigin::TrustedDeterministic,
                content_key_ids: vec!["key-delta-13".into()],
                encryption_scope: EncryptionScope::Tenant,
            },
            atom: ContentAtom::TypedJson(serde_json::json!({"approved_ceiling": 1000})),
        }],
        &oracle,
    )
    .unwrap();
    assert!(kept.frozen_prefix_unchanged);

    let l3_delta = compile_l2_to_l3(&l2_delta).unwrap();
    validate_wire_artifact(&l3_delta).unwrap();

    // Oversized delta fails closed against usable_input_budget
    let huge_delta = TailDeltaInput {
        delta_id: "huge".into(),
        display_name: "Huge".into(),
        label: SecurityLabel::bottom(),
        atom: ContentAtom::Text("A".repeat(400_000)),
    };
    assert!(matches!(
        append_delta(&l2_delta, None, vec![huge_delta], &oracle),
        Err(CompileError::DeltaError(_))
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
