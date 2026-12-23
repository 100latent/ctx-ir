//! `compaction_advice` agrees with what `append_delta` and `compact_turns` then do.

use ctx_ir::{
    builder::ContextBuilder,
    compaction::{
        compaction_advice, CompactionAdvice, CompactionPlan, CompactionSettings, CompactionUrgency,
        SummaryOutcome,
    },
    compile_to_l2,
    l0::{
        AuthorityTier, ContentAtom, ProviderTarget, SecurityLabel, TurnGroup, TurnPartNode,
        TurnPartRole,
    },
    l1::{CompileError, FramingAwareOracle, MeasureOracle},
    l2::{append_delta, compact_turns, L2Layout, TailDeltaInput},
    l3::{compile_l2_to_l3, validate_wire_artifact},
    tokens::TokenCounter,
};
use serde_json::json;

const PROVIDERS: [ProviderTarget; 4] = [
    ProviderTarget::Anthropic,
    ProviderTarget::OpenAI,
    ProviderTarget::OpenAiResponses,
    ProviderTarget::Gemini,
];

fn start(provider: ProviderTarget, budget: u32, irreversible: bool) -> L2Layout {
    let input = ContextBuilder::new(provider, "model-x")
        .tenant("acme")
        .execution("run-1")
        .context_window(200_000)
        .budget(budget)
        .max_output_tokens(1_000)
        .irreversible_actions(irreversible)
        .system("sys", "You are a support agent. Use tools when needed.")
        .tool("lookup", "Look something up.", json!({"type": "object"}))
        .user("Where is order 7?")
        .build()
        .unwrap();
    compile_to_l2(&input, &FramingAwareOracle::for_provider(provider)).unwrap()
}

/// An assistant tool call and its result, about `words` words long.
fn tool_turn(index: u32, words: usize, result_label: SecurityLabel) -> TurnGroup {
    let call_id = format!("call_{index}");
    TurnGroup {
        turn_index: index,
        parts: vec![
            TurnPartNode {
                id: format!("t{index}-call"),
                role: TurnPartRole::AssistantToolUse {
                    call_id: call_id.clone(),
                    tool_name: "lookup".into(),
                    arguments: json!({"n": index}),
                },
                label: SecurityLabel::sender_supplied(AuthorityTier::UserInput),
                atom: "".into(),
            },
            TurnPartNode {
                id: format!("t{index}-result"),
                role: TurnPartRole::ToolResult {
                    call_id,
                    tool_name: "lookup".into(),
                    is_error: false,
                },
                label: result_label,
                atom: ContentAtom::Text("shipped today ".repeat(words / 2)),
            },
        ],
        aggregated_label: SecurityLabel::bottom(),
    }
}

fn append(layout: &L2Layout, turn: TurnGroup, oracle: &dyn MeasureOracle) -> L2Layout {
    append_delta(layout, Some(turn), vec![], oracle).unwrap().0
}

fn advise(layout: &L2Layout, incoming: u32, oracle: &dyn MeasureOracle) -> CompactionAdvice {
    compaction_advice(layout, &CompactionSettings::default(), incoming, oracle).unwrap()
}

/// The longest summary the plan allows.
fn longest_summary(plan: &CompactionPlan, oracle: &FramingAwareOracle) -> String {
    let fits = |words: usize| {
        oracle.counter.count_text(&"done ".repeat(words)) <= u64::from(plan.summary_max_tokens)
    };
    let (mut low, mut high) = (0, plan.summary_max_tokens as usize * 5);
    while low < high {
        let mid = (low + high).div_ceil(2);
        if fits(mid) {
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    "done ".repeat(low)
}

fn carry_out(layout: &L2Layout, plan: &CompactionPlan, oracle: &FramingAwareOracle) -> L2Layout {
    compact_turns(
        layout,
        plan.compact_count,
        format!("summary-{}", plan.compact_count),
        longest_summary(plan, oracle),
        vec![],
        oracle,
    )
    .unwrap()
}

fn size(layout: &L2Layout) -> u32 {
    layout.prefix_tokens_used() + layout.tail_tokens_used()
}

#[test]
fn short_history_needs_nothing() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let layout = start(ProviderTarget::Anthropic, 20_000, false);
    let advice = advise(&layout, 100, &oracle);
    assert_eq!(advice.urgency, CompactionUrgency::NotNeeded);
    assert_eq!(advice.plan, None);
    assert_eq!(advice.used_tokens, size(&layout));
    assert_eq!(advice.usable_input_budget, layout.usable_input_budget());
}

/// `Required` means exactly that the append would run out of budget.
#[test]
fn required_matches_append_delta_at_the_boundary() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let mut layout = start(ProviderTarget::Anthropic, 20_000, false);
    for i in 1..=6 {
        layout = append(
            &layout,
            tool_turn(i, 1_000, SecurityLabel::tool_output()),
            &oracle,
        );
    }
    let (mut fitted, mut refused) = (0, 0);
    for words in (0..20_000).step_by(500) {
        let turn = tool_turn(7, words, SecurityLabel::tool_output());
        let advice = advise(&layout, oracle.measure_turn(&turn), &oracle);
        let appended = append_delta(&layout, Some(turn), vec![], &oracle);
        assert_eq!(
            advice.urgency == CompactionUrgency::Required,
            appended.is_err(),
            "{words} words"
        );
        if appended.is_ok() {
            fitted += 1
        } else {
            refused += 1
        }
    }
    assert!(fitted > 0 && refused > 0);

    let headroom = layout.usable_input_budget() - size(&layout);
    assert_eq!(
        advise(&layout, headroom, &oracle).urgency,
        CompactionUrgency::Recommended
    );
    assert_eq!(
        advise(&layout, headroom + 1, &oracle).urgency,
        CompactionUrgency::Required
    );
}

/// A long loop that follows the advice never runs out of budget, never compacts twice in
/// a row, and stays valid for every provider.
#[test]
fn following_the_advice_keeps_a_long_loop_running() {
    for provider in PROVIDERS {
        let oracle = FramingAwareOracle::for_provider(provider);
        let mut layout = start(provider, 20_000, false);
        let mut compactions = Vec::new();
        for i in 1..=60 {
            let turn = tool_turn(i, 600, SecurityLabel::tool_output());
            let incoming = oracle.measure_turn(&turn);
            let advice = advise(&layout, incoming, &oracle);
            if let Some(plan) = &advice.plan {
                assert_eq!(advice.urgency, CompactionUrgency::Recommended);
                assert!(plan.reaches_target && plan.makes_room);
                assert_eq!(plan.summary, SummaryOutcome::Readable);
                assert!(plan.covers_latest_user_turn);
                let before = layout.zone5_history_and_deltas().turn_count();
                assert!(before - plan.compact_count >= 4);
                layout = carry_out(&layout, plan, &oracle);
                // An upper bound, and a close one.
                assert!(size(&layout) <= plan.projected_tokens);
                assert!(size(&layout) + 50 >= plan.projected_tokens);
                validate_wire_artifact(&compile_l2_to_l3(&layout).unwrap()).unwrap();
                compactions.push(i);
            }
            layout = append(&layout, turn, &oracle);
        }
        assert!(compactions.len() >= 2, "{provider:?}: {compactions:?}");
        assert!(compactions.windows(2).all(|w| w[1] - w[0] >= 3));
    }
}

/// The count is the smallest that reaches the target.
#[test]
fn count_is_the_smallest_that_reaches_the_target() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let mut layout = start(ProviderTarget::Anthropic, 20_000, false);
    let mut i = 0;
    let plan = loop {
        i += 1;
        layout = append(
            &layout,
            tool_turn(i, 400, SecurityLabel::tool_output()),
            &oracle,
        );
        if let Some(plan) = advise(&layout, 0, &oracle).plan {
            break plan;
        }
    };
    let target = layout.usable_input_budget() / 2;
    assert!(plan.projected_tokens <= target);
    let mut fewer = plan.clone();
    fewer.compact_count -= 1;
    assert!(size(&carry_out(&layout, &fewer, &oracle)) > target);
}

/// Deltas between the compacted turns go with them and are counted.
#[test]
fn interleaved_deltas_are_counted() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let mut layout = start(ProviderTarget::Anthropic, 20_000, false);
    for i in 1..=9 {
        let delta = TailDeltaInput {
            delta_id: format!("d{i}"),
            display_name: "State".into(),
            label: SecurityLabel::tool_output(),
            atom: ContentAtom::Text("state changed ".repeat(200)),
        };
        let turn = tool_turn(i, 600, SecurityLabel::tool_output());
        layout = append_delta(&layout, Some(turn), vec![delta], &oracle)
            .unwrap()
            .0;
    }
    let plan = advise(&layout, 0, &oracle).plan.unwrap();
    let after = carry_out(&layout, &plan, &oracle);
    assert!(size(&after) <= plan.projected_tokens);
    assert!(size(&after) + 50 >= plan.projected_tokens);
}

/// When keeping the usual number of recent turns cannot make room, only the newest is kept.
#[test]
fn required_compaction_gives_up_recent_turns() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let mut layout = start(ProviderTarget::Anthropic, 20_000, false);
    for i in 1..=4 {
        layout = append(
            &layout,
            tool_turn(i, 2_500, SecurityLabel::tool_output()),
            &oracle,
        );
    }
    // Five turns: keeping four frees only the short opening message.
    let turn = tool_turn(5, 5_000, SecurityLabel::tool_output());
    let advice = advise(&layout, oracle.measure_turn(&turn), &oracle);
    assert_eq!(advice.urgency, CompactionUrgency::Required);
    let plan = advice.plan.unwrap();
    assert!(plan.makes_room);
    assert!(plan.compact_count > 1);
    append(&carry_out(&layout, &plan, &oracle), turn, &oracle);

    // Nothing can make room for content larger than the whole budget.
    let hopeless = advise(&layout, 50_000, &oracle).plan.unwrap();
    assert!(!hopeless.makes_room);
}

/// A layout whose prefix alone is over the trigger is not told to compact every turn.
#[test]
fn no_plan_when_compaction_would_free_little() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .tenant("acme")
        .execution("run-1")
        .context_window(200_000)
        .budget(20_000)
        .max_output_tokens(1_000)
        .system("sys", "Follow the rules. ".repeat(3_000))
        .user("Go.")
        .build()
        .unwrap();
    let mut layout = compile_to_l2(&input, &oracle).unwrap();
    for i in 1..=6 {
        layout = append(
            &layout,
            tool_turn(i, 20, SecurityLabel::tool_output()),
            &oracle,
        );
    }
    let advice = advise(&layout, 0, &oracle);
    assert_eq!(advice.urgency, CompactionUrgency::Recommended);
    assert_eq!(advice.plan, None);
}

/// Web content under irreversible actions redacts the whole summary, so the advice stops
/// short of it when that is enough and says so when it is not.
#[test]
fn redacted_summaries_are_avoided_or_reported() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let build = |web_turn: u32| {
        let mut layout = start(ProviderTarget::Anthropic, 20_000, true);
        for i in 1..=9 {
            let label = if i == web_turn {
                SecurityLabel::external_web()
            } else {
                SecurityLabel::tool_output()
            };
            layout = append(&layout, tool_turn(i, 1_000, label), &oracle);
        }
        layout
    };

    let clean = advise(&build(99), 0, &oracle).plan.unwrap();
    assert_eq!(clean.summary, SummaryOutcome::Readable);

    // Turn index 5 is the sixth turn, so at most five can be compacted readably.
    let layout = build(5);
    let settings = {
        let mut s = CompactionSettings::default();
        s.target_bp = 3_000;
        s
    };
    let avoided = compaction_advice(&layout, &settings, 1_000, &oracle)
        .unwrap()
        .plan
        .unwrap();
    assert_eq!(avoided.compact_count, 5);
    assert_eq!(avoided.summary, SummaryOutcome::Readable);
    assert!(!avoided.reaches_target);

    let layout = build(1);
    let reported = advise(&layout, 1_000, &oracle).plan.unwrap();
    assert_eq!(reported.summary, SummaryOutcome::Redacted);
    let after = carry_out(&layout, &reported, &oracle);
    let first = after.zone5_history_and_deltas().turns().next().unwrap();
    assert!(!first.parts[0].rendered_content.contains("done"));
}

/// Opaque handles tokenize differently from one summary ID to the next; the projection
/// holds for all of them.
#[test]
fn redacted_projection_is_an_upper_bound_for_any_summary_id() {
    for provider in PROVIDERS {
        let oracle = FramingAwareOracle::for_provider(provider);
        let mut layout = start(provider, 6_000, true);
        layout = append(
            &layout,
            tool_turn(1, 1_500, SecurityLabel::external_web()),
            &oracle,
        );
        for i in 2..=3 {
            layout = append(
                &layout,
                tool_turn(i, 600, SecurityLabel::external_web()),
                &oracle,
            );
        }
        let mut settings = CompactionSettings::default();
        settings.keep_recent_turns = 1;
        let incoming = layout.usable_input_budget();
        let plan = compaction_advice(&layout, &settings, incoming, &oracle)
            .unwrap()
            .plan
            .unwrap();
        assert_eq!(plan.summary, SummaryOutcome::Redacted);
        for n in 0..100 {
            let after = compact_turns(
                &layout,
                plan.compact_count,
                format!("summary-{n}"),
                "Anything.".into(),
                vec![],
                &oracle,
            )
            .unwrap();
            assert!(
                size(&after) <= plan.projected_tokens,
                "{provider:?} summary-{n}"
            );
            assert!(size(&after) + 100 >= plan.projected_tokens);
        }
    }
}

#[test]
fn invalid_settings_are_refused() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let layout = start(ProviderTarget::Anthropic, 20_000, false);
    let edits: [fn(&mut CompactionSettings); 4] = [
        |s| s.trigger_bp = 10_001,
        |s| s.target_bp = s.trigger_bp,
        |s| s.min_saving_bp = 10_001,
        |s| s.keep_recent_turns = 0,
    ];
    for edit in edits {
        let mut settings = CompactionSettings::default();
        edit(&mut settings);
        assert!(matches!(
            compaction_advice(&layout, &settings, 0, &oracle),
            Err(CompileError::CompactionError(_))
        ));
    }
}

/// `tool_turn` with a signed thinking block in front of the call.
fn thinking_turn(index: u32) -> TurnGroup {
    let mut turn = tool_turn(index, 600, SecurityLabel::tool_output());
    turn.parts.insert(
        0,
        TurnPartNode {
            id: format!("t{index}-thinking"),
            role: TurnPartRole::AssistantReasoning {
                origin: ProviderTarget::Anthropic,
                signature: Some("sig".repeat(100)),
                redacted: false,
            },
            label: SecurityLabel::sender_supplied(AuthorityTier::UserInput),
            atom: ContentAtom::Text("let me check ".repeat(100)),
        },
    );
    turn
}

/// Claude models with adaptive thinking bind thinking to the history before it, so none may
/// survive a compaction; fixed-budget models keep theirs. The projection counts both.
#[test]
fn compaction_drops_bound_thinking_from_kept_turns() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    for (model, dropped) in [
        ("claude-opus-5-6", true),
        ("claude-sonnet-5-6", true),
        ("claude-sonnet-4-5", false),
    ] {
        let input = ContextBuilder::new(ProviderTarget::Anthropic, model)
            .tenant("acme")
            .execution("run-1")
            .context_window(200_000)
            .budget(20_000)
            .max_output_tokens(1_000)
            .system("sys", "You are a support agent.")
            .tool("lookup", "Look something up.", json!({"type": "object"}))
            .user("Where is order 7?")
            .build()
            .unwrap();
        let mut layout = compile_to_l2(&input, &oracle).unwrap();
        for i in 1..=10 {
            layout = append(&layout, thinking_turn(i), &oracle);
        }
        let wire = |l: &L2Layout| {
            let artifact = compile_l2_to_l3(l).unwrap();
            validate_wire_artifact(&artifact).unwrap();
            String::from_utf8(artifact.wire_body).unwrap()
        };
        assert!(wire(&layout).contains(r#""type":"thinking""#));

        let plan = advise(&layout, 2_000, &oracle).plan.unwrap();
        assert_eq!(plan.drops_reasoning, dropped, "{model}");
        let after = carry_out(&layout, &plan, &oracle);
        assert_eq!(!wire(&after).contains(r#""type":"thinking""#), dropped);
        assert!(size(&after) <= plan.projected_tokens, "{model}");
        assert!(size(&after) + 50 >= plan.projected_tokens, "{model}");
        after.verify().unwrap();

        // Thinking produced after the compaction is bound to the new history and stays.
        let next = append(&after, thinking_turn(11), &oracle);
        assert!(wire(&next).contains(r#""type":"thinking""#));
    }
}
