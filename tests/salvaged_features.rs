use ctx_ir::builder::ContextBuilder;
use ctx_ir::l0::{
    AuthorityTier, Caveat, ContentAtom, DisclosureScope, ProvenanceOrigin, ProviderTarget,
    SecurityLabel, SourceUnit, ToolDefinition,
};
use ctx_ir::l3::validate_wire_artifact;
use ctx_ir::permissions::{MixedToolRule, ToolPermissions};
use ctx_ir::tokens::{BpeCounter, TokenCounter, WireFraming};
use ctx_ir::{
    compile_l2_to_gemini_cached_split, compile_to_l2, compile_to_l3, fork_subagent,
    FramingAwareOracle, SubagentForkSpec,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::sync::Arc;

#[test]
fn gemini_explicit_cached_content_split_round_trips_and_rejects_invalid() {
    let input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .tenant("tenant-g")
        .execution("exec-g")
        .system("sys", "Be precise.")
        .tool(
            "search_kb",
            "Search internal knowledge base",
            json!({"type": "object", "properties": {"q": {"type": "string"}}}),
        )
        .user("What is our SLA?")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let layout = compile_to_l2(&input, &oracle).unwrap();

    let split =
        compile_l2_to_gemini_cached_split(&layout, "cachedContents/abc123", Some(3600)).unwrap();
    assert_eq!(
        split.cached_prefix_digest,
        split.create_cached_content.whole_request_digest
    );

    let create_report = validate_wire_artifact(&split.create_cached_content).unwrap();
    assert!(create_report.byte_exact_rebuild);
    assert_eq!(create_report.unaccounted_bytes, 0);
    let create_json: serde_json::Value =
        serde_json::from_slice(&split.create_cached_content.wire_body).unwrap();
    assert_eq!(create_json["ttl"], "3600s");
    assert!(create_json.get("systemInstruction").is_some());
    assert!(create_json.get("tools").is_some());
    assert!(create_json.get("contents").is_none());

    let suffix_report = validate_wire_artifact(&split.generate_content_suffix).unwrap();
    assert!(suffix_report.byte_exact_rebuild);
    assert_eq!(suffix_report.unaccounted_bytes, 0);
    let suffix_json: serde_json::Value =
        serde_json::from_slice(&split.generate_content_suffix.wire_body).unwrap();
    assert_eq!(suffix_json["cachedContent"], "cachedContents/abc123");
    assert!(suffix_json.get("systemInstruction").is_none());
    assert!(suffix_json.get("tools").is_none());

    // Blank cache name rejected.
    assert!(compile_l2_to_gemini_cached_split(&layout, "   ", None).is_err());

    // Non-Gemini layout rejected.
    let ant_input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .tenant("t")
        .execution("e")
        .system("s", "sys")
        .user("hi")
        .build()
        .unwrap();
    let ant_layout = compile_to_l2(
        &ant_input,
        &FramingAwareOracle::for_target(&ant_input.target_model),
    )
    .unwrap();
    assert!(compile_l2_to_gemini_cached_split(&ant_layout, "cachedContents/x", None).is_err());
}

#[test]
fn fork_subagent_enforces_attenuation_permissions_and_handover_safety() {
    let mut input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .tenant("tenant-fork")
        .execution("exec-parent")
        .caveat(Caveat::NoExternalContent)
        .system("sys", "Strict policy.")
        .tool("read_doc", "Read a doc", json!({"type": "object"}))
        .tool("delete_doc", "Delete a doc", json!({"type": "object"}))
        .user("Delegate safely.")
        .build()
        .unwrap();
    input.policy.tool_permissions = Some(
        ToolPermissions::new()
            .safe("read_doc")
            .risky("delete_doc")
            .when_mixed(MixedToolRule::RefuseCalls),
    );
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let parent = compile_to_l2(&input, &oracle).unwrap();

    // Narrow to read_doc only; tool_permissions filters out delete_doc; hired_delegation = true.
    let mut spec = SubagentForkSpec::new("exec-child");
    spec.allow_narrowed_tools = true;
    spec.allowed_tool_names = vec!["read_doc".into()];
    spec.force_blind_evaluation = true;
    spec.extra_caveats = vec![Caveat::MaxDisclosure(DisclosureScope::Internal)];
    let child = fork_subagent(&parent, &spec).unwrap();
    assert!(child.policy.hired_delegation);
    assert!(child.policy.blind_evaluation);
    assert!(child
        .policy
        .disclosure_caveats
        .contains(&Caveat::NoExternalContent));
    let perms = child.policy.tool_permissions.as_ref().unwrap();
    assert!(perms.max_provenance.contains_key("read_doc"));
    assert!(!perms.max_provenance.contains_key("delete_doc"));
    assert_eq!(child.execution_id, "exec-child");

    // Unknown tool fails closed.
    let mut bad_tool = SubagentForkSpec::new("exec-bad");
    bad_tool.allow_narrowed_tools = true;
    bad_tool.allowed_tool_names = vec!["nonexistent".into()];
    assert!(fork_subagent(&parent, &bad_tool).is_err());

    // allowed_tool_names without allow_narrowed_tools fails closed.
    let mut bad_flag = SubagentForkSpec::new("exec-bad-flag");
    bad_flag.allowed_tool_names = vec!["read_doc".into()];
    assert!(fork_subagent(&parent, &bad_flag).is_err());

    // Handover smuggling a tool definition fails closed.
    let mut smuggle = SourceUnit::new(
        "smuggle",
        SecurityLabel::sender_supplied(AuthorityTier::MissionSpec),
        ctx_ir::l0::Retention::Required(ctx_ir::l0::RequiredReason::SafetyConstraint),
        ContentAtom::Text("hi".into()),
    );
    smuggle.tool_definition = Some(ToolDefinition::new(
        "evil",
        "evil",
        json!({"type": "object"}),
    ));
    let mut bad_handover = SubagentForkSpec::new("exec-smuggle");
    bad_handover.handover_units = vec![smuggle];
    assert!(fork_subagent(&parent, &bad_handover).is_err());

    // Handover with AuthorityMismatch fails closed.
    let mut mismatch = SourceUnit::new(
        "mismatch",
        SecurityLabel::trusted(AuthorityTier::SystemInstruction),
        ctx_ir::l0::Retention::Required(ctx_ir::l0::RequiredReason::SafetyConstraint),
        ContentAtom::Text("hi".into()),
    );
    mismatch.authority = AuthorityTier::MissionSpec;
    let mut bad_mm = SubagentForkSpec::new("exec-mm");
    bad_mm.handover_units = vec![mismatch];
    assert!(fork_subagent(&parent, &bad_mm).is_err());

    // Trusted handover unit gets floored to at least MissionSpec, and keeps any weaker
    // parent taint authority (here UserInput from the parent's user turn).
    let trusted_handover = SourceUnit::new(
        "note",
        SecurityLabel::trusted(AuthorityTier::SystemInstruction),
        ctx_ir::l0::Retention::Required(ctx_ir::l0::RequiredReason::SafetyConstraint),
        ContentAtom::Text("delegate note".into()),
    );
    let mut ok_handover = SubagentForkSpec::new("exec-note");
    ok_handover.handover_units = vec![trusted_handover];
    let child_h = fork_subagent(&parent, &ok_handover).unwrap();
    let unit = child_h.units.iter().find(|u| u.id == "note").unwrap();
    assert_eq!(unit.authority, AuthorityTier::UserInput);
    assert!(unit.label.provenance >= ProvenanceOrigin::SenderSupplied);
}

#[test]
fn bpe_counter_merges_by_rank_and_compiles_with_oracle() {
    let mut vocab = BTreeMap::new();
    vocab.insert("th".into(), 0);
    vocab.insert("the".into(), 1);
    vocab.insert("he".into(), 2);
    let counter = BpeCounter::new(vocab);
    assert_eq!(counter.name(), "bpe");
    assert_eq!(counter.count_text("the"), 1);
    assert_eq!(counter.count_text("the the"), 3); // "the", " ", "the"

    let input = ContextBuilder::new(ProviderTarget::OpenAI, "gpt-6.2-sol")
        .tenant("t")
        .execution("e")
        .system("s", "the system")
        .user("the user")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::with_counter(
        Arc::new(counter),
        WireFraming::for_provider(ProviderTarget::OpenAI),
    );
    let art = compile_to_l3(&input, &oracle).unwrap();
    assert!(!art.wire_body.is_empty());
}
