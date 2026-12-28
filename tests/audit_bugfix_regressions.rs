use ctx_ir::builder::ContextBuilder;
use ctx_ir::ifc::{is_redacted_atom, is_redacted_json, project_atom, IfcDecision, RedactionReason};
use ctx_ir::l0::{
    validate_policy, AttemptPolicy, AuthorityTier, ContentAtom, DisclosureScope, EncryptionScope,
    FactBlock, FactStatus, ProvenanceOrigin, ProviderTarget, SecurityLabel, ServerTool,
};
use ctx_ir::permissions::ToolPermissions;
use ctx_ir::stored::{
    from_hmac_signed_json, to_hmac_signed_json, to_signed_json, StoredLayoutError,
};
use ctx_ir::{compile, FramingAwareOracle, Session};
use serde_json::json;
use std::collections::BTreeSet;

#[test]
fn f10_is_redacted_json_and_atom_strict_schema() {
    // Rejects arrays, floats, negatives, internal keys d/h/id, and overflowing string(len=...).
    assert!(!is_redacted_json(&json!({
        "redacted": true,
        "redaction_reason": RedactionReason::IrreversibleWebTaint.marker(),
        "shape": ["arbitrary"]
    })));
    assert!(!is_redacted_json(&json!({
        "redacted": true,
        "byte_len": -1
    })));
    assert!(!is_redacted_json(&json!({
        "redacted": true,
        "byte_len": 1.5
    })));
    assert!(!is_redacted_json(&json!({
        "redacted": true,
        "d": "0".repeat(64)
    })));
    assert!(!is_redacted_json(&json!({
        "redacted": true,
        "h": format!("h-{}", "a".repeat(32))
    })));
    assert!(!is_redacted_json(&json!({
        "redacted": true,
        "id": format!("h-{}", "b".repeat(32))
    })));
    assert!(!is_redacted_json(&json!({
        "redacted": true,
        "shape": "string(len=999999999999999999999999999)"
    })));
    assert!(!is_redacted_json(&json!({
        "redacted": true,
        "digest_sha256": "A".repeat(64)
    })));
    assert!(!is_redacted_json(&json!({
        "redacted": true,
        "shape": { "array_len": 2, "extra": 1 }
    })));
    assert!(is_redacted_json(&json!({
        "redacted": true,
        "redaction_reason": RedactionReason::IrreversibleWebTaint.marker(),
        "shape": { "array_len": 3 }
    })));

    // Real project_atom outputs must all satisfy is_redacted_atom.
    let decide = IfcDecision::AdmitRedactedProjection {
        reason: RedactionReason::IrreversibleWebTaint,
        elide_standing: false,
    };
    let text = project_atom(&ContentAtom::Text("secret".into()), "u1", "doc", decide);
    assert!(is_redacted_atom(&text));

    let typed = project_atom(
        &ContentAtom::TypedJson(json!({"k": "v"})),
        "u2",
        "doc",
        decide,
    );
    assert!(is_redacted_atom(&typed));

    let digest = project_atom(
        &ContentAtom::digest_only_ref("a".repeat(64), 12, Some("secret hint".into())),
        "u3",
        "doc",
        decide,
    );
    assert!(is_redacted_atom(&digest));

    let fact = project_atom(
        &ContentAtom::Fact(FactBlock::new("f1", "secret fact", FactStatus::Verified)),
        "u4",
        "doc",
        decide,
    );
    assert!(is_redacted_atom(&fact));

    // Uppercase or invalid digest_sha256 fails DigestOnlyRef directly.
    assert!(!is_redacted_atom(&ContentAtom::digest_only_ref(
        "A".repeat(64),
        1,
        None,
    )));
}

#[test]
fn f18d_https_url_rejects_empty_host_port_and_backslashes() {
    for bad in [
        "https://:443/a.png",
        "https://:/a.png",
        "https://example.com\\foo/a.png",
        "https://example.com:abc/a.png",
        "https://example.com:/a.png",
        "https://[]/a.png",
        "https://[::1/a.png",
    ] {
        assert!(
            ContentAtom::image_url(bad, Some("image/png"), None).is_err(),
            "image_url should reject {bad}"
        );
        let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
            .system("sys", "hi")
            .user("hi")
            .server_tool(ServerTool::remote_mcp("mcp", bad, vec![]))
            .build()
            .unwrap();
        assert!(
            compile(&input, &FramingAwareOracle::for_target(&input.target_model)).is_err(),
            "RemoteMcp should reject {bad}"
        );
    }

    for good in [
        "https://example.com/a.png",
        "https://example.com:8443/a.png",
        "https://[::1]:443/a.png",
        "https://[2001:db8::1]/a.png",
    ] {
        assert!(
            ContentAtom::image_url(good, Some("image/png"), None).is_ok(),
            "image_url should accept {good}"
        );
        let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
            .system("sys", "hi")
            .user("hi")
            .server_tool(ServerTool::remote_mcp("mcp", good, vec![]))
            .build()
            .unwrap();
        assert!(
            compile(&input, &FramingAwareOracle::for_target(&input.target_model)).is_ok(),
            "RemoteMcp should accept {good}"
        );
    }
}

#[test]
fn f04b_validate_policy_rejects_max_disclosure_without_max_provenance() {
    let mut policy = AttemptPolicy::default();
    policy.tool_permissions = Some(
        ToolPermissions::new()
            .safe("read")
            .max_disclosure("orphan_tool", DisclosureScope::Public),
    );
    assert!(validate_policy(&policy).is_err());

    let mut valid_policy = AttemptPolicy::default();
    valid_policy.tool_permissions = Some(
        ToolPermissions::new()
            .safe("read")
            .max_disclosure("read", DisclosureScope::Public),
    );
    assert!(validate_policy(&valid_policy).is_ok());
}

#[test]
fn f14_encryption_scope_and_security_label_normalized() {
    assert_eq!(
        EncryptionScope::Subjects(BTreeSet::new()).normalized(),
        EncryptionScope::Tenant
    );
    assert_eq!(
        EncryptionScope::ExecutionAndSubjects(BTreeSet::new()).normalized(),
        EncryptionScope::Execution
    );
    let label = SecurityLabel::with(AuthorityTier::UserInput, ProvenanceOrigin::SenderSupplied)
        .with_encryption_scope(EncryptionScope::Subjects(BTreeSet::new()));
    assert_eq!(label.normalized().encryption_scope, EncryptionScope::Tenant);
}

#[test]
fn f09_l2_verify_rejects_tampered_zone1_tenant_header() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .tenant("tenant-a")
        .system("sys", "hi")
        .user("hi")
        .build()
        .unwrap();
    let compiled = compile(&input, &FramingAwareOracle::for_target(&input.target_model)).unwrap();
    let saved = ctx_ir::stored::to_json(&compiled.layout).unwrap();
    let mut v: serde_json::Value = serde_json::from_str(&saved).unwrap();
    v["layout"]["zone1_tenant_header"]["tenant_hash"] = json!("f".repeat(64));
    let tampered = serde_json::to_string(&v).unwrap();
    assert!(matches!(
        ctx_ir::stored::from_json(&tampered),
        Err(StoredLayoutError::Inconsistent(_))
    ));
}

#[test]
fn f21b_opening_turn_prefix_tokens_consistent_after_erase() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be helpful.")
        .opening_turn("Please begin the evaluation.")
        .user_with_label(
            "secret line",
            SecurityLabel::with(AuthorityTier::UserInput, ProvenanceOrigin::SenderSupplied)
                .with_key_ids(vec!["k-erase".into()]),
        )
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, _, _) = Session::start(&input, oracle).unwrap();
    let before = session.layout().prefix_tokens_used();
    let keys: BTreeSet<String> = ["k-erase".to_string()].into_iter().collect();
    session.erase(&keys, &BTreeSet::new()).unwrap();
    let after = session.layout().prefix_tokens_used();
    assert_eq!(after, before);
}

#[cfg(feature = "unstable-internals")]
#[test]
fn f36_to_signed_json_rejects_inconsistent_layout_before_signing() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .tenant("tenant-a")
        .system("sys", "hi")
        .user("hi")
        .build()
        .unwrap();
    let compiled = compile(&input, &FramingAwareOracle::for_target(&input.target_model)).unwrap();
    let mut v = serde_json::to_value(&compiled.layout).unwrap();
    v["zone1_tenant_header"]["tenant_hash"] = json!("0".repeat(64));
    let tampered: ctx_ir::l2::L2Layout = serde_json::from_value(v).unwrap();

    let mut signer_called = false;
    let res = to_signed_json(&tampered, |_| {
        signer_called = true;
        "sig".to_string()
    });
    assert!(matches!(res, Err(StoredLayoutError::Inconsistent(_))));
    assert!(!signer_called);

    let hmac_res = to_hmac_signed_json(&tampered, b"key", Some("k1"));
    assert!(matches!(hmac_res, Err(StoredLayoutError::Inconsistent(_))));

    // Valid layout still round-trips.
    let valid_hmac = to_hmac_signed_json(&compiled.layout, b"key", Some("k1")).unwrap();
    let verified = from_hmac_signed_json(&valid_hmac, |_| Some(b"key".to_vec())).unwrap();
    assert_eq!(verified, compiled.layout);
}

#[cfg(not(feature = "unstable-internals"))]
#[test]
fn f36_to_signed_json_valid_layout_round_trips() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .tenant("tenant-a")
        .system("sys", "hi")
        .user("hi")
        .build()
        .unwrap();
    let compiled = compile(&input, &FramingAwareOracle::for_target(&input.target_model)).unwrap();
    let valid_signed = to_signed_json(&compiled.layout, |_| "sig".to_string()).unwrap();
    assert!(!valid_signed.is_empty());
    let valid_hmac = to_hmac_signed_json(&compiled.layout, b"key", Some("k1")).unwrap();
    let verified = from_hmac_signed_json(&valid_hmac, |_| Some(b"key".to_vec())).unwrap();
    assert_eq!(verified, compiled.layout);
}

#[cfg(feature = "unstable-internals")]
#[test]
fn audit_plan_shred_and_verify_enforce_transitive_key_erasure() {
    use ctx_ir::audit::{
        build_audit_manifest, plan_erasure, shred_bundle, verify_shredded_audit, AuditError,
        ErasureSelector,
    };
    use ctx_ir::l3::lift_envelope;

    let label = SecurityLabel::with(AuthorityTier::UserInput, ProvenanceOrigin::SenderSupplied)
        .with_key_ids(vec!["k-shared".into()]);
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be helpful.")
        .user_with_label("first message", label.clone())
        .assistant("ack")
        .user_with_label("second message", label)
        .build()
        .unwrap();
    let compiled = compile(&input, &FramingAwareOracle::for_target(&input.target_model)).unwrap();
    let manifest = build_audit_manifest("attempt-1".into(), &compiled.layout, &compiled.artifact);
    let lifted = lift_envelope(&compiled.artifact.envelope, &compiled.artifact.wire_body).unwrap();

    // Non-dense / label-only key lookup in plan_erasure must find all slots sharing k-shared.
    let selector = ErasureSelector::new(
        ["k-shared".to_string()].into_iter().collect(),
        BTreeSet::new(),
        false,
        "gdpr",
    );
    let mut alt_manifest = manifest.clone();
    alt_manifest.key_slot_index.clear();
    let first_idx = alt_manifest
        .segment_map
        .iter()
        .find(|s| {
            s.security_label
                .content_key_ids
                .iter()
                .any(|k| k == "k-shared")
        })
        .unwrap()
        .slot_index;
    alt_manifest
        .segment_map
        .iter_mut()
        .filter(|s| {
            s.security_label
                .content_key_ids
                .iter()
                .any(|k| k == "k-shared")
        })
        .for_each(|s| s.content_key_ids.clear());
    let plan = plan_erasure(&alt_manifest, &selector);
    assert!(plan.affected_slots.len() >= 2);
    assert!(plan.affected_slots.contains(&first_idx));

    // shred_bundle rejects a non-transitive plan that omits one slot carrying k-shared.
    let full_plan = plan_erasure(&manifest, &selector);
    assert!(full_plan.affected_slots.len() >= 2);
    let mut partial_plan = full_plan.clone();
    partial_plan.affected_slots.pop();
    assert!(matches!(
        shred_bundle(&lifted.decoded_segments, &manifest, &partial_plan),
        Err(AuditError::InvalidErasurePlan(_))
    ));

    // Full shred succeeds and passes verification; tampering one slot back to Intact fails.
    let mut store = shred_bundle(&lifted.decoded_segments, &manifest, &full_plan).unwrap();
    assert!(verify_shredded_audit(&manifest, &store).is_ok());
    let restore_idx = full_plan.affected_slots[0];
    store.slots[restore_idx] =
        ctx_ir::audit::SlotState::Intact(lifted.decoded_segments[restore_idx].clone());
    assert!(matches!(
        verify_shredded_audit(&manifest, &store),
        Err(AuditError::InvalidErasurePlan(_))
    ));
}

#[test]
fn openai_responses_stream_resolves_call_id_via_item_id_without_output_index() {
    use ctx_ir::response::{ResponseContext, StreamDelta};

    let input = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Be concise.")
        .user("Run tool")
        .build()
        .unwrap();
    let compiled = compile(&input, &FramingAwareOracle::for_target(&input.target_model)).unwrap();
    let mut stream = ResponseContext::from_layout(&compiled.layout).stream();

    let chunk1 = format!(
        "event: response.output_item.added\ndata: {}\n\n",
        json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"id": "fc_item_1", "type": "function_call", "call_id": "call_abc", "name": "lookup", "arguments": ""}
        })
    );
    let chunk2 = format!(
        "event: response.function_call_arguments.delta\ndata: {}\n\n",
        json!({
            "type": "response.function_call_arguments.delta",
            "item_id": "fc_item_1",
            "delta": "{\"id\":1}"
        })
    );
    let d1 = stream.push(chunk1.as_bytes()).unwrap();
    assert!(d1.iter().any(|d| matches!(d, StreamDelta::ToolCallStart { id, name, .. } if id == "call_abc" && name == "lookup")));
    let d2 = stream.push(chunk2.as_bytes()).unwrap();
    assert!(d2.iter().any(|d| matches!(d, StreamDelta::ToolCallArguments { id, arguments_delta, .. } if id == "call_abc" && arguments_delta == "{\"id\":1}")));
}

#[cfg(feature = "unstable-internals")]
#[test]
fn openai_validate_rejects_tool_choice_and_parallel_tool_calls_without_tools() {
    use ctx_ir::l3::validate_wire_artifact;

    let input = ContextBuilder::new(ProviderTarget::OpenAI, "gpt-6.2-sol")
        .system("sys", "Be concise.")
        .user("hello")
        .build()
        .unwrap();
    let compiled = compile(&input, &FramingAwareOracle::for_target(&input.target_model)).unwrap();
    for (k, v) in [
        ("tool_choice", json!("auto")),
        ("parallel_tool_calls", json!(false)),
    ] {
        let mut body: serde_json::Value =
            serde_json::from_slice(&compiled.artifact.wire_body).unwrap();
        body[k] = v;
        let mut bad = compiled.artifact.clone();
        bad.wire_body = serde_json::to_vec(&body).unwrap();
        assert!(
            validate_wire_artifact(&bad).is_err(),
            "expected validate_wire_artifact to reject {k} without tools"
        );
    }
}
