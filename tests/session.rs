//! `Session`, typed budget errors and the serialized size of a request.

use ctx_ir::{
    builder::ContextBuilder,
    compaction::CompactionSettings,
    compile,
    l0::{
        Caveat, L0ContextInput, ProviderTarget, SecurityLabel, TargetModelSpec, ToolDefinition,
        TurnGroup,
    },
    l1::{CompileError, FramingAwareOracle, MeasureOracle},
    l2::{append_delta, compact_turns, TailDeltaInput},
    l3::{compile_l2_to_l3_checked, L3WireArtifact},
    receipt::CacheBreak,
    session::Session,
    CompilePipelineError,
};
use serde_json::json;

const PROVIDERS: [ProviderTarget; 4] = [
    ProviderTarget::Anthropic,
    ProviderTarget::OpenAI,
    ProviderTarget::OpenAiResponses,
    ProviderTarget::Gemini,
];

fn input(provider: ProviderTarget, budget: u32) -> L0ContextInput {
    let model = match provider {
        ProviderTarget::Anthropic => "claude-sonnet-5-5",
        ProviderTarget::Gemini => "gemini-4-neon",
        _ => "gpt-6.2-sol",
    };
    ContextBuilder::new(provider, model)
        .budget(budget)
        .max_output_tokens(1_000)
        .system("sys", "You are a support agent.")
        .tool("lookup", "Look something up.", json!({"type": "object"}))
        .user("Where is order 7?")
        .build()
        .unwrap()
}

fn tool_turn<O: MeasureOracle>(session: &Session<O>, call: &str, output: &str) -> TurnGroup {
    session
        .next_turn()
        .tool_call(call, "lookup", json!({"id": call}))
        .tool_result(call, "lookup", output, false)
        .build()
}

#[test]
fn a_session_sends_the_same_bytes_as_the_functions_it_wraps() {
    for provider in PROVIDERS {
        let input = input(provider, 32_000);
        let oracle = FramingAwareOracle::for_target(&input.target_model);
        let compiled = compile(&input, &oracle).unwrap();
        let (mut session, first, receipt) = Session::start(&input, oracle.clone()).unwrap();
        assert_eq!(first, compiled.artifact);
        assert_eq!(receipt, compiled.receipt);

        let turn = tool_turn(&session, "c1", "shipped");
        let delta = TailDeltaInput::new("clock", SecurityLabel::bottom(), "It is noon.");
        let (layout, report) = append_delta(
            &compiled.layout,
            Some(turn.clone()),
            vec![delta.clone()],
            &oracle,
        )
        .unwrap();
        assert_eq!(session.append(turn, vec![delta]).unwrap(), report);
        let (second, step) = session.render().unwrap();
        assert_eq!(second, compile_l2_to_l3_checked(&layout, &oracle).unwrap());
        assert_eq!(step.whole_request_digest, second.whole_request_digest);
        assert_eq!((step.turns, step.deltas), (2, 1));
        assert!(step.measured_wire_tokens <= step.usable_input_budget);
        let change = step.cache_change.unwrap();
        assert!(change.prefix_preserved(), "{provider:?}: {change:?}");
        assert_eq!(change.appended_history_entries, 2);

        let layout = compact_turns(&layout, 1, "s".into(), "Asked.".into(), vec![], &oracle);
        session
            .compact(1, "s", "Asked.", &SecurityLabel::bottom(), vec![])
            .unwrap();
        assert_eq!(session.layout(), &layout.unwrap());
        let (_, step) = session.render().unwrap();
        assert!(matches!(
            step.cache_change.unwrap().first_break,
            Some(CacheBreak::History { index: 0, .. })
        ));
    }
}

#[test]
fn next_turn_continues_the_numbering_after_compaction() {
    let input = input(ProviderTarget::Anthropic, 32_000);
    let (mut session, ..) = Session::start(&input, FramingAwareOracle::default()).unwrap();
    for call in ["c1", "c2"] {
        session
            .append(tool_turn(&session, call, "ok"), vec![])
            .unwrap();
    }
    session
        .compact(2, "s", "Summary.", &SecurityLabel::bottom(), vec![])
        .unwrap();
    let turn = tool_turn(&session, "c3", "ok");
    assert_eq!(turn.turn_index, 3);
    assert_eq!(turn.parts[0].id, "t3-p1");
    assert_eq!(turn.parts[1].id, "t3-p2");
}

#[test]
fn a_full_session_reports_the_shortfall_and_is_left_unchanged() {
    let input = input(ProviderTarget::Anthropic, 3_000);
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, ..) = Session::start(&input, oracle).unwrap();
    session
        .append(tool_turn(&session, "c1", &"shipped ".repeat(200)), vec![])
        .unwrap();
    let before = session.layout().clone();

    let big = tool_turn(&session, "c2", &"shipped ".repeat(5_000));
    let err = session.append(big, vec![]).unwrap_err();
    let shortfall = err.budget_shortfall().expect("over budget");
    assert!(shortfall.required_tokens > shortfall.usable_budget);
    assert_eq!(shortfall.usable_budget, before.usable_input_budget());
    assert_eq!(session.layout(), &before);

    // A bad compaction is a different kind of error and changes nothing either.
    let err = session
        .compact(9, "s", "x", &SecurityLabel::bottom(), vec![])
        .unwrap_err();
    assert!(err.budget_shortfall().is_none(), "{err}");
    assert_eq!(session.layout(), &before);
    session.render().unwrap();
}

#[test]
fn a_refused_turn_is_not_a_shortfall() {
    let mut input = input(ProviderTarget::Anthropic, 32_000);
    input.policy.disclosure_caveats = vec![Caveat::NoExternalContent];
    let (mut session, ..) = Session::start(&input, FramingAwareOracle::default()).unwrap();
    let before = session.layout().clone();
    let turn = session
        .next_turn()
        .tool_call("c1", "lookup", json!({}))
        .tool_result_with_label("c1", "lookup", "page", false, SecurityLabel::external_web())
        .build();
    let err = session.append(turn, vec![]).unwrap_err();
    assert!(matches!(
        err,
        CompilePipelineError::Compile(CompileError::RequiredRefusedByPolicy { .. })
    ));
    assert!(err.budget_shortfall().is_none());
    assert_eq!(session.layout(), &before);
}

/// Agrees with the default oracle until the final request, which it says is too big.
struct WireHeavy(FramingAwareOracle, std::cell::Cell<bool>);

impl MeasureOracle for WireHeavy {
    fn measure_unit(
        &self,
        atom: &ctx_ir::l0::ContentAtom,
        display_name: &str,
        tool: Option<&ToolDefinition>,
        provenance: ctx_ir::l0::ProvenanceOrigin,
    ) -> u32 {
        self.0.measure_unit(atom, display_name, tool, provenance)
    }
    fn measure_turn(&self, turn: &TurnGroup) -> u32 {
        self.0.measure_turn(turn)
    }
    fn measure_fixed_overhead(&self, target: &TargetModelSpec) -> u32 {
        self.0.measure_fixed_overhead(target)
    }
    fn measure_wire(&self, body: &[u8]) -> u32 {
        if self.1.get() {
            1_000_000
        } else {
            self.0.measure_wire(body)
        }
    }
}

#[test]
fn a_failed_render_keeps_the_turn_and_the_last_request() {
    let input = input(ProviderTarget::OpenAI, 32_000);
    let oracle = WireHeavy(FramingAwareOracle::default(), std::cell::Cell::new(false));
    // A borrowed and a boxed oracle both work, with the overridden method in force.
    let boxed: Box<dyn MeasureOracle + '_> = Box::new(&oracle);
    let (mut session, ..) = Session::start(&input, boxed).unwrap();
    session
        .append(tool_turn(&session, "c1", "ok"), vec![])
        .unwrap();
    oracle.1.set(true);
    let shortfall = session.render().unwrap_err().budget_shortfall().unwrap();
    assert_eq!(shortfall.required_tokens, 1_000_000);

    oracle.1.set(false);
    let (_, step) = session.render().unwrap();
    assert_eq!(step.turns, 2);
    assert_eq!(step.cache_change.unwrap().appended_history_entries, 1);
}

#[test]
fn a_stored_layout_resumes() {
    let input = input(ProviderTarget::Gemini, 32_000);
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, ..) = Session::start(&input, &oracle).unwrap();
    session
        .append(tool_turn(&session, "c1", "ok"), vec![])
        .unwrap();
    let stored = serde_json::to_string(session.layout()).unwrap();

    let mut resumed =
        Session::from_layout(serde_json::from_str(&stored).unwrap(), &oracle).unwrap();
    let (body, step) = resumed.render().unwrap();
    assert_eq!(body, session.render().unwrap().0);
    assert!(step.cache_change.is_none());

    let tampered = stored.replace("support agent", "different one");
    assert_ne!(tampered, stored);
    assert!(Session::from_layout(serde_json::from_str(&tampered).unwrap(), &oracle).is_err());
}

#[test]
fn a_request_serializes_near_its_own_size_and_old_arrays_still_load() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Résumé: naïve \"quotes\" and 日本語. ".repeat(500))
        .user("Go.")
        .build()
        .unwrap();
    let artifact = compile(&input, &FramingAwareOracle::default())
        .unwrap()
        .artifact;
    let stored = serde_json::to_string(&artifact).unwrap();
    let reloaded: L3WireArtifact = serde_json::from_str(&stored).unwrap();
    assert_eq!(reloaded, artifact);
    // Body, decoded segments and envelope: about three copies of the text, not the
    // dozen that arrays of numbers took.
    assert!(
        stored.len() < artifact.wire_body.len() * 5,
        "{} bytes for a {} byte body",
        stored.len(),
        artifact.wire_body.len()
    );

    // The request alone carries no audit data.
    let request = artifact.request();
    let slim = serde_json::to_string(&request).unwrap();
    assert!(slim.len() < artifact.wire_body.len() * 3 / 2);

    let mut old: serde_json::Value = serde_json::from_str(&stored).unwrap();
    old["wire_body"] = json!(artifact.wire_body);
    old["decoded_segments"] = json!(artifact.decoded_segments);
    let from_old: L3WireArtifact = serde_json::from_value(old).unwrap();
    assert_eq!(from_old, artifact);
}

#[test]
fn compaction_advice_keeps_a_long_session_going() {
    let input = input(ProviderTarget::Anthropic, 8_000);
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let (mut session, ..) = Session::start(&input, oracle).unwrap();
    let settings = CompactionSettings::default();
    let mut compactions = 0;
    for i in 0..30 {
        let turn = tool_turn(&session, &format!("c{i}"), &"shipped ".repeat(300));
        let incoming = session.oracle().measure_turn(&turn);
        let advice = session.compaction_advice(&settings, incoming).unwrap();
        if let Some(plan) = advice.plan {
            session
                .compact(
                    plan.compact_count,
                    format!("s{i}"),
                    "The user asked where order 7 is.",
                    &SecurityLabel::bottom(),
                    vec![],
                )
                .unwrap();
            compactions += 1;
        }
        session.append(turn, vec![]).unwrap();
        session.render().unwrap();
    }
    assert!(compactions > 1);
}
