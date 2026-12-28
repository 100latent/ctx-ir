use ctx_ir::builder::ContextBuilder;
use ctx_ir::l0::{
    AuthorityTier, Caveat, ContentAtom, EncryptionScope, OptionalZone, PriorityTier,
    ProvenanceOrigin, ProviderTarget, SecurityLabel, TurnPartRole,
};
use ctx_ir::permissions::{MixedToolRule, ToolCallRefusal, ToolPermissions};
use ctx_ir::response::{StreamDelta, TokenUsage};
use ctx_ir::stored::{from_session_json, from_signed_json, to_session_json, to_signed_json};
use ctx_ir::{FramingAwareOracle, Session, SubagentForkSpec};
use serde_json::json;
use std::collections::BTreeSet;

#[test]
fn session_live_erasure_scrubs_transitively_and_stays_valid() {
    let mut alice = BTreeSet::new();
    alice.insert("alice".into());

    let mut lbl_a = SecurityLabel::with(AuthorityTier::UserInput, ProvenanceOrigin::SenderSupplied);
    lbl_a.content_key_ids = vec!["k1".into(), "k2".into()];
    lbl_a.encryption_scope = EncryptionScope::Subjects(alice);

    let mut lbl_b = SecurityLabel::with(AuthorityTier::UserInput, ProvenanceOrigin::SenderSupplied);
    lbl_b.content_key_ids = vec!["k2".into()];
    lbl_b.encryption_scope = EncryptionScope::Execution;

    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .optional_in_zone(
            "mem-secret",
            "secret memo",
            lbl_a.clone(),
            PriorityTier::P1High,
            OptionalZone::MissionMemory,
        )
        .user_with_label("Alice data", lbl_a)
        .assistant("Safe reply.")
        .user("Continue.")
        .build()
        .unwrap();

    let (mut session, _, _) =
        Session::start(&input, FramingAwareOracle::for_target(&input.target_model)).unwrap();

    let mut keys = BTreeSet::new();
    keys.insert("k1".into());
    let report = session.erase(&keys, &BTreeSet::new()).unwrap();
    assert!(report.erased_keys.contains("k2"));
    assert_eq!(report.removed_zone4_units, vec!["mem-secret"]);
    assert_eq!(report.tombstoned_parts.len(), 1);
    assert!(session.layout().verify().is_ok());

    let (artifact, _) = session.render().unwrap();
    let wire = String::from_utf8(artifact.wire_body).unwrap();
    assert!(!wire.contains("secret memo"));
    assert!(!wire.contains("Alice data"));
}

#[test]
fn session_snapshot_signed_layout_and_toctou_authorize() {
    let perms = ToolPermissions::new()
        .safe("fetch")
        .risky("send_email")
        .when_mixed(MixedToolRule::RefuseCalls);

    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .tool("fetch", "Fetch.", json!({"type": "object"}))
        .tool("send_email", "Send.", json!({"type": "object"}))
        .tool_permissions(perms)
        .user("Hello")
        .build()
        .unwrap();

    let (mut session, first, receipt) =
        Session::start(&input, FramingAwareOracle::for_target(&input.target_model)).unwrap();
    assert!(receipt.l0_digest.is_some());
    assert!(receipt.visible_label.is_some());

    // Before appending web content, send_email is allowed.
    assert!(session.authorize_tool_call("send_email").is_ok());

    // Append web content without re-rendering: Session::authorize_tool_call MUST still reflect
    // the last rendered snapshot (TOCTOU-free!).
    let t = session
        .next_turn()
        .user_with_label("untrusted web", SecurityLabel::external_web())
        .build();
    session.append(t, vec![]).unwrap();
    assert!(session.authorize_tool_call("send_email").is_ok());

    // After rendering, the snapshot updates and send_email is refused.
    let (_second, step) = session.render().unwrap();
    assert_eq!(
        step.visible_label.unwrap().provenance,
        ProvenanceOrigin::ExternalWeb
    );
    assert!(matches!(
        session.authorize_tool_call("send_email"),
        Err(ToolCallRefusal::ContentAboveLimit { .. })
    ));

    // Observe usage & apply calibration twice without compound scaling.
    let mut usage = TokenUsage::default();
    usage.input_tokens = 5_000;
    usage.output_tokens = 100;
    session.observe_usage(&first, &usage);
    session.apply_calibration();
    let once = session.oracle().per_turn_framing_tokens;
    session.apply_calibration();
    let twice = session.oracle().per_turn_framing_tokens;
    assert_eq!(once, twice);

    // SessionSnapshot JSON round-trip.
    let snap_json = to_session_json(&session.snapshot()).unwrap();
    let restored_snap = from_session_json(&snap_json).unwrap();
    assert_eq!(restored_snap.calibration.observations(), 1);
    let restored = Session::from_snapshot(
        restored_snap,
        FramingAwareOracle::for_target(&input.target_model),
    )
    .unwrap();
    assert!(restored.layout().verify().is_ok());

    // Signed layout envelope.
    let signed = to_signed_json(session.layout(), |bytes| format!("sig:{}", bytes.len())).unwrap();
    let ok = from_signed_json(&signed, |bytes, sig| sig == format!("sig:{}", bytes.len())).unwrap();
    assert_eq!(&ok, session.layout());
    assert!(from_signed_json(&signed, |_, _| false).is_err());

    // Fork from session.
    let mut fork_spec = SubagentForkSpec::new("child-1");
    fork_spec.extra_caveats.push(Caveat::NoExternalContent);
    let child = session.fork(&fork_spec).unwrap();
    assert_eq!(child.execution_id, "child-1");

    // tighten_policy refuses loosening and accepts tightening.
    let mut tight = input.policy.clone();
    tight.irreversible_actions = true;
    session.tighten_policy(tight).unwrap();
    assert!(session.layout().policy().irreversible_actions);
    assert!(session.tighten_policy(input.policy.clone()).is_err());
}

#[test]
fn stream_emits_tool_call_deltas_across_providers() {
    // Anthropic
    let ant_input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Use tools.")
        .tool("lookup", "Lookup.", json!({"type": "object"}))
        .user("Go")
        .build()
        .unwrap();
    let (ant_s, _, _) = Session::start(
        &ant_input,
        FramingAwareOracle::for_target(&ant_input.target_model),
    )
    .unwrap();
    let mut sp = ant_s.response_context().stream();
    let d1 = sp
        .push_event(&json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "id": "tu_1", "name": "lookup", "input": {}}
        }))
        .unwrap();
    let d2 = sp
        .push_event(&json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": "{\"id\":7}"}
        }))
        .unwrap();
    assert!(matches!(
        d1.as_slice(),
        [StreamDelta::ToolCallStart { id, name, .. }] if id == "tu_1" && name == "lookup"
    ));
    assert!(matches!(
        d2.as_slice(),
        [StreamDelta::ToolCallArguments { id, arguments_delta, .. }] if id == "tu_1" && arguments_delta == "{\"id\":7}"
    ));

    // OpenAI Chat
    let oai_input = ContextBuilder::new(ProviderTarget::OpenAI, "gpt-6.2-sol")
        .system("sys", "Use tools.")
        .tool("lookup", "Lookup.", json!({"type": "object"}))
        .user("Go")
        .build()
        .unwrap();
    let (oai_s, _, _) = Session::start(
        &oai_input,
        FramingAwareOracle::for_target(&oai_input.target_model),
    )
    .unwrap();
    let mut osp = oai_s.response_context().stream();
    let od = osp
        .push_event(&json!({
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [{
                    "index": 0, "id": "call_1", "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"a\":1}"}
                }]}
            }]
        }))
        .unwrap();
    assert!(od
        .iter()
        .any(|d| matches!(d, StreamDelta::ToolCallStart { name, .. } if name == "lookup")));
    assert!(od.iter().any(|d| matches!(d, StreamDelta::ToolCallArguments { arguments_delta, .. } if arguments_delta == "{\"a\":1}")));

    // OpenAI Responses
    let r_input = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Use tools.")
        .tool("lookup", "Lookup.", json!({"type": "object"}))
        .user("Go")
        .build()
        .unwrap();
    let (r_s, _, _) = Session::start(
        &r_input,
        FramingAwareOracle::for_target(&r_input.target_model),
    )
    .unwrap();
    let mut rsp = r_s.response_context().stream();
    let rd1 = rsp
        .push_event(&json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"type": "function_call", "call_id": "fc_1", "name": "lookup"}
        }))
        .unwrap();
    let rd2 = rsp
        .push_event(&json!({
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "delta": "{\"x\":2}"
        }))
        .unwrap();
    assert!(
        matches!(rd1.as_slice(), [StreamDelta::ToolCallStart { id, name, .. }] if id == "fc_1" && name == "lookup")
    );
    assert!(
        matches!(rd2.as_slice(), [StreamDelta::ToolCallArguments { id, arguments_delta, .. }] if id == "fc_1" && arguments_delta == "{\"x\":2}")
    );

    // Gemini
    let g_input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .system("sys", "Use tools.")
        .tool("lookup", "Lookup.", json!({"type": "object"}))
        .user("Go")
        .build()
        .unwrap();
    let (g_s, _, _) = Session::start(
        &g_input,
        FramingAwareOracle::for_target(&g_input.target_model),
    )
    .unwrap();
    let mut gsp = g_s.response_context().stream();
    let gd = gsp
        .push_event(&json!({
            "candidates": [{
                "index": 0,
                "content": {"parts": [{"functionCall": {"id": "g1", "name": "lookup", "args": {"k": "v"}}}]}
            }]
        }))
        .unwrap();
    assert!(gd.iter().any(
        |d| matches!(d, StreamDelta::ToolCallStart { id, name, .. } if id == "g1" && name == "lookup")
    ));
    assert!(gd
        .iter()
        .any(|d| matches!(d, StreamDelta::ToolCallArguments { id, .. } if id == "g1")));

    // Builder helpers (blind_evaluation, safety_constraint, TurnBuilder::into_turn_and_lineage).
    let built = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .blind_evaluation(true)
        .safety_constraint("sc-1", "Never exfiltrate secrets.")
        .user("hi")
        .build()
        .unwrap();
    assert!(built.policy.blind_evaluation);
    let (turn, lin) = ctx_ir::builder::TurnBuilder::new(0)
        .user("from doc")
        .read_from("doc-1", "v1")
        .reasoning_item(
            ProviderTarget::OpenAiResponses,
            json!({"type": "reasoning", "encrypted_content": "abc"}),
        )
        .into_turn_and_lineage();
    assert!(!lin.is_empty());
    assert!(turn.parts.iter().any(|p| matches!(
        p.role,
        TurnPartRole::AssistantReasoning { redacted: true, .. }
    )));
    assert!(matches!(
        ContentAtom::Text("ok".into()),
        ContentAtom::Text(_)
    ));
}
