//! Failing-first regression tests for deferred audit follow-ups:
//! F15+F16 (L1/L2 prefix token parity), F68 (Gemini signed text reasoning cost),
//! F38 (blind_evaluation standing_score_bp elision checks), and
//! F45 (OpenAI prompt_cache_key sensitivity to non-default instruction_role).

use ctx_ir::{
    builder::ContextBuilder,
    compile,
    l0::{
        AuthorityTier, ContentAtom, FactBlock, FactStatus, InstructionRole, PriorityTier,
        ProviderTarget, SecurityLabel, ServerTool, TurnGroup, TurnPartNode, TurnPartRole,
    },
    l1::{compile_l0_to_l1, FramingAwareOracle, L1Plan, MeasureOracle},
    l2::{compile_l1_to_l2, L2Layout},
    lineage::Lineage,
    Session, TailDeltaInput,
};
use serde_json::json;
use std::collections::BTreeSet;

#[test]
fn f15_f16_prefix_tokens_match_after_noop_transition() {
    let long_desc_a =
        "Search the billing database for invoices matching a customer query. ".repeat(12);
    let long_desc_b =
        "Issue a full or partial refund for a settled invoice transaction. ".repeat(12);
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .tenant("acme")
        .execution("run-f15")
        .system("sys", "You are a billing assistant.")
        .opening_turn("Session started.")
        .tool(
            "search_invoices",
            long_desc_a,
            json!({"type": "object", "properties": {"q": {"type": "string"}}}),
        )
        .tool(
            "refund_invoice",
            long_desc_b,
            json!({"type": "object", "properties": {"id": {"type": "string"}}}),
        )
        .server_tool(ServerTool::web_search())
        .memory("m1", "Customer prefers email.", PriorityTier::P2Normal)
        .user("Hello")
        .build()
        .unwrap();

    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, _, _) = Session::start(&input, oracle).unwrap();
    let initial_prefix = session.layout().prefix_tokens_used();

    let empty = BTreeSet::new();
    // Empty erase triggers re-measurement through `l2::measure_prefix_tokens`.
    session.erase(&empty, &empty).unwrap();
    let after_erase = session.layout().prefix_tokens_used();
    assert_eq!(
        after_erase, initial_prefix,
        "L2 measure_prefix_tokens ({after_erase}) drifted from L1 compile ({initial_prefix}) after no-op erase"
    );

    // Empty refresh_sources also recomputes prefix tokens.
    let (mut session2, _, _) =
        Session::start(&input, FramingAwareOracle::for_target(&input.target_model)).unwrap();
    session2.refresh_sources(&Lineage::new()).unwrap();
    let after_refresh = session2.layout().prefix_tokens_used();
    assert_eq!(
        after_refresh, initial_prefix,
        "L2 measure_prefix_tokens ({after_refresh}) drifted from L1 compile ({initial_prefix}) after no-op refresh_sources"
    );
}

#[test]
fn f15_f16_catalog_count_includes_server_tools() {
    use std::sync::{Arc, Mutex};

    struct RecordingOracle {
        inner: FramingAwareOracle,
        catalog_counts: Arc<Mutex<Vec<usize>>>,
    }

    impl MeasureOracle for RecordingOracle {
        fn measure_unit(
            &self,
            atom: &ContentAtom,
            display_name: &str,
            tool: Option<&ctx_ir::l0::ToolDefinition>,
            provenance: ctx_ir::l0::ProvenanceOrigin,
        ) -> u32 {
            self.inner
                .measure_unit(atom, display_name, tool, provenance)
        }
        fn measure_turn(&self, turn: &TurnGroup) -> u32 {
            self.inner.measure_turn(turn)
        }
        fn measure_fixed_overhead(&self, target: &ctx_ir::l0::TargetModelSpec) -> u32 {
            self.inner.measure_fixed_overhead(target)
        }
        fn measure_tool_catalog(
            &self,
            target: &ctx_ir::l0::TargetModelSpec,
            tool_count: usize,
        ) -> u32 {
            self.catalog_counts.lock().unwrap().push(tool_count);
            self.inner.measure_tool_catalog(target, tool_count)
        }
    }

    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Help.")
        .tool(
            "t1",
            "First tool.",
            json!({"type": "object", "properties": {}}),
        )
        .server_tool(ServerTool::web_search())
        .user("Hi")
        .build()
        .unwrap();

    let l1_counts = Arc::new(Mutex::new(Vec::new()));
    let l1_oracle = RecordingOracle {
        inner: FramingAwareOracle::for_target(&input.target_model),
        catalog_counts: Arc::clone(&l1_counts),
    };
    let (mut session, _, _) = Session::start(&input, l1_oracle).unwrap();
    let max_l1 = l1_counts.lock().unwrap().iter().copied().max().unwrap_or(0);
    assert_eq!(max_l1, 2, "L1 should pass regular + server tool count (2)");

    let empty = BTreeSet::new();
    session.erase(&empty, &empty).unwrap();
    // Both L1 and L2 should see total tool count = 2.
    assert_eq!(
        l1_counts.lock().unwrap().last().copied(),
        Some(2),
        "L2 should pass regular + server tool count (2)"
    );
}

#[test]
fn f68_gemini_signed_text_part_counts_text_normally() {
    // Dense CJK text costs far more tokens than `json.len() / 4` when counted as text.
    let cjk = "思考過程を詳細に確認する。".repeat(40);
    let sig = "opaqueSigBytes==";
    let signed_json = json!({
        "text": cjk,
        "thought": true,
        "thoughtSignature": sig,
    });
    let serialized_len = serde_json::to_string(&signed_json).unwrap().len() as u64;
    let byte_ratio_cost = serialized_len.div_ceil(4);

    let oracle = FramingAwareOracle::for_target(&ctx_ir::l0::TargetModelSpec::new(
        ProviderTarget::Gemini,
        "gemini-2.5-pro",
    ));
    let signed_turn = TurnGroup::new(
        0,
        vec![TurnPartNode::new(
            "t0-p1",
            TurnPartRole::assistant_reasoning(ProviderTarget::Gemini, None, true),
            SecurityLabel::sender_supplied(AuthorityTier::UserInput),
            ContentAtom::TypedJson(signed_json),
        )],
    );
    let plain_turn = TurnGroup::new(
        0,
        vec![TurnPartNode::new(
            "t0-p1",
            TurnPartRole::assistant_reasoning(ProviderTarget::Gemini, None, false),
            SecurityLabel::sender_supplied(AuthorityTier::UserInput),
            ContentAtom::Text(cjk.clone()),
        )],
    );

    let signed_cost = oracle.measure_turn(&signed_turn);
    let plain_cost = oracle.measure_turn(&plain_turn);
    assert!(
        signed_cost >= plain_cost && u64::from(signed_cost) > byte_ratio_cost,
        "signed Gemini text part should count text normally: signed={signed_cost}, plain={plain_cost}, byte_ratio={byte_ratio_cost}"
    );
}

#[test]
fn f38_blind_evaluation_enforced_on_verify() {
    let mut fact = FactBlock::new("f-ext", "External claim.", FactStatus::Verified);
    fact.standing_score_bp = Some(8_000);

    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .blind_evaluation(true)
        .system("sys", "Evaluate blindly.")
        .unit(ctx_ir::l0::SourceUnit::new(
            "z4-fact",
            SecurityLabel::external_web(),
            ctx_ir::l0::Retention::Optional {
                tier: PriorityTier::P1High,
                score_bp: 5_000,
                zone_hint: ctx_ir::l0::OptionalZone::MissionMemory,
            },
            ContentAtom::Fact(fact.clone()),
        ))
        .user("Start.")
        .build()
        .unwrap();

    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let plan = compile_l0_to_l1(&input, &oracle).unwrap();
    let layout = compile_l1_to_l2(&plan).unwrap();
    assert!(plan.verify().is_ok());
    assert!(layout.verify().is_ok());

    // (1) Redacted Zone 4 fact with standing_score_bp restored.
    let mut z4_val = serde_json::to_value(&layout).unwrap();
    z4_val["zone4_mission_memory"][0]["atom"]["Fact"]["standing_score_bp"] = json!(8_000);
    let z4_tampered: L2Layout = serde_json::from_value(z4_val).unwrap();
    assert!(z4_tampered.verify().is_err());

    // (2) Zone 5 turn part fact with standing_score_bp restored (both original_turn and parts).
    let mut hist_fact = FactBlock::new("f-hist", "History claim.", FactStatus::Verified);
    hist_fact.standing_score_bp = Some(7_000);
    let hist_input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .blind_evaluation(true)
        .system("sys", "Evaluate blindly.")
        .turn(TurnGroup::new(
            0,
            vec![TurnPartNode::new(
                "t0-p1",
                TurnPartRole::UserText,
                SecurityLabel::sender_supplied(AuthorityTier::UserInput),
                ContentAtom::Fact(hist_fact.clone()),
            )],
        ))
        .build()
        .unwrap();
    let hist_plan = compile_l0_to_l1(&hist_input, &oracle).unwrap();
    let hist_layout = compile_l1_to_l2(&hist_plan).unwrap();

    let mut l1_val = serde_json::to_value(&hist_plan).unwrap();
    l1_val["admitted_turns"][0]["group"]["parts"][0]["atom"]["Fact"]["standing_score_bp"] =
        json!(7_000);
    let l1_tampered: L1Plan = serde_json::from_value(l1_val).unwrap();
    assert!(l1_tampered.verify().is_err());

    let mut z5t_orig = serde_json::to_value(&hist_layout).unwrap();
    z5t_orig["zone5_history_and_deltas"]["entries"][0]["Turn"]["original_turn"]["parts"][0]
        ["atom"]["Fact"]["standing_score_bp"] = json!(7_000);
    let z5t_orig_tampered: L2Layout = serde_json::from_value(z5t_orig).unwrap();
    assert!(z5t_orig_tampered.verify().is_err());

    let mut z5t_part = serde_json::to_value(&hist_layout).unwrap();
    z5t_part["zone5_history_and_deltas"]["entries"][0]["Turn"]["parts"][0]["atom"]["Fact"]
        ["standing_score_bp"] = json!(7_000);
    let z5t_part_tampered: L2Layout = serde_json::from_value(z5t_part).unwrap();
    assert!(z5t_part_tampered.verify().is_err());

    // (3) Zone 5 delta fact with standing_score_bp restored.
    let (mut session, _, _) = Session::start(&input, oracle).unwrap();
    let mut delta_fact = FactBlock::new("f-delta", "Delta claim.", FactStatus::Verified);
    delta_fact.standing_score_bp = Some(9_000);
    session
        .append(
            None,
            vec![TailDeltaInput::new(
                "d-fact",
                SecurityLabel::trusted(AuthorityTier::AuthoritativeFact),
                ContentAtom::Fact(delta_fact),
            )],
        )
        .unwrap();
    let mut z5d_val = serde_json::to_value(session.layout()).unwrap();
    z5d_val["zone5_history_and_deltas"]["entries"][1]["Delta"]["atom"]["Fact"]
        ["standing_score_bp"] = json!(9_000);
    let z5d_tampered: L2Layout = serde_json::from_value(z5d_val).unwrap();
    assert!(z5d_tampered.verify().is_err());
}

#[test]
fn f45_openai_prompt_cache_key_reflects_non_default_instruction_role() {
    let make = |provider: ProviderTarget, model: &str, role: InstructionRole| {
        ContextBuilder::new(provider, model)
            .tenant("acme")
            .execution("run-f45")
            .instruction_role(role)
            .system("sys", "You are helpful.")
            .user("Hi")
            .build()
            .unwrap()
    };

    for (provider, model) in [
        (ProviderTarget::OpenAI, "gpt-5.4"),
        (ProviderTarget::OpenAiResponses, "gpt-5.4"),
    ] {
        let dev = compile(
            &make(provider, model, InstructionRole::Developer),
            &FramingAwareOracle::default(),
        )
        .unwrap();
        let sys = compile(
            &make(provider, model, InstructionRole::System),
            &FramingAwareOracle::default(),
        )
        .unwrap();
        assert_ne!(
            dev.receipt.cache_plan.stable_prefix_digest,
            sys.receipt.cache_plan.stable_prefix_digest,
            "{provider:?}: stable_prefix_digest should differ by instruction_role"
        );
        assert_ne!(
            dev.receipt.cache_plan.reuse_key, sys.receipt.cache_plan.reuse_key,
            "{provider:?}: reuse_key should differ by instruction_role"
        );
        // frozen_prefix_digest is a content digest of Zones 0-4 and stays unchanged.
        assert_eq!(
            dev.receipt.cache_plan.content_digest, sys.receipt.cache_plan.content_digest,
            "{provider:?}: content_digest should stay unchanged"
        );
    }

    // Anthropic ignores instruction_role, so its stable_prefix_digest stays identical.
    let a_dev = compile(
        &make(
            ProviderTarget::Anthropic,
            "claude-sonnet-5-5",
            InstructionRole::Developer,
        ),
        &FramingAwareOracle::default(),
    )
    .unwrap();
    let a_sys = compile(
        &make(
            ProviderTarget::Anthropic,
            "claude-sonnet-5-5",
            InstructionRole::System,
        ),
        &FramingAwareOracle::default(),
    )
    .unwrap();
    assert_eq!(
        a_dev.receipt.cache_plan.stable_prefix_digest,
        a_sys.receipt.cache_plan.stable_prefix_digest
    );
}
