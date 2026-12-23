//! Source versions and dependencies: stale content is dropped or flagged, together with
//! whatever was derived from it.

use ctx_ir::builder::{ContextBuilder, TurnBuilder};
use ctx_ir::compaction::{compaction_advice, CompactionSettings};
use ctx_ir::compile;
use ctx_ir::ifc::OmissionReason;
use ctx_ir::l0::*;
use ctx_ir::l1::{CompileError, FramingAwareOracle};
use ctx_ir::l2::{append_delta, compact_turns, FactSegmentInput, L2Layout, TailDeltaInput};
use ctx_ir::l3::{compile_l2_to_l3_checked, L3Error};
use ctx_ir::lineage::{
    Lineage, SourceState, SourceVersion, StaleAction, StaleCause, STALE_NOTICE_ID, STALE_STUB,
};
use ctx_ir::permissions::ToolPermissions;
use ctx_ir::receipt::{explain_cache, CacheFingerprint, CompilationResult};
use ctx_ir::session::Session;
use ctx_ir::CompilePipelineError;

const PROVIDERS: [ProviderTarget; 4] = [
    ProviderTarget::Anthropic,
    ProviderTarget::OpenAI,
    ProviderTarget::OpenAiResponses,
    ProviderTarget::Gemini,
];

fn builder(provider: ProviderTarget) -> ContextBuilder {
    ContextBuilder::new(provider, "test-model").system("sys", "Be precise.")
}

fn oracle() -> FramingAwareOracle {
    FramingAwareOracle::default()
}

fn try_run(b: ContextBuilder) -> Result<CompilationResult, CompilePipelineError> {
    compile(&b.build().unwrap(), &oracle())
}

fn run(b: ContextBuilder) -> CompilationResult {
    try_run(b).unwrap()
}

fn text(r: &CompilationResult) -> String {
    String::from_utf8(r.artifact.wire_body.clone()).unwrap()
}

fn wire(l: &L2Layout) -> String {
    String::from_utf8(compile_l2_to_l3_checked(l, &oracle()).unwrap().wire_body).unwrap()
}

fn has_notice(l: &L2Layout) -> bool {
    l.zone5_history_and_deltas()
        .deltas()
        .any(|d| d.delta_id == STALE_NOTICE_ID)
}

/// A price fact, a memory derived from it, an unrelated memory, and a history in which a
/// file was read and discussed.
fn agent(provider: ProviderTarget) -> ContextBuilder {
    builder(provider)
        .fact("price", "PRICE-IS-10", FactStatus::Verified)
        .read_from("db/prices", "v1")
        .memory("margin", "MARGIN-IS-3", PriorityTier::P1High)
        .derived_from(["price"])
        .memory("weather", "WEATHER-SUNNY", PriorityTier::P1High)
        .user("Read a.rs")
        .tool_call("c1", "read", serde_json::json!({"path": "a.rs"}))
        .tool_result("c1", "read", "FILE-BODY-ONE", false)
        .read_from("a.rs", "sha1")
        .assistant("FILE-CLAIM")
        .derived_from(["t0-p3"])
        .user("What next?")
}

#[test]
fn current_sources_change_nothing() {
    for p in PROVIDERS {
        let plain = run(agent(p));
        let checked = run(agent(p).lineage(
            Lineage::new()
                .current("db/prices", "v1")
                .current("a.rs", "sha1"),
        ));
        assert_eq!(plain.artifact.wire_body, checked.artifact.wire_body);
        assert!(checked.receipt.stale.is_empty());
    }
}

#[test]
fn stale_fact_and_what_was_derived_from_it_are_dropped() {
    for p in PROVIDERS {
        let r = run(agent(p).lineage(Lineage::new().current("db/prices", "v2")));
        let body = text(&r);
        assert!(!body.contains("PRICE-IS-10") && !body.contains("MARGIN-IS-3"));
        assert!(body.contains("WEATHER-SUNNY") && body.contains("FILE-BODY-ONE"));

        let mut omitted: Vec<_> = r
            .receipt
            .omissions
            .iter()
            .map(|o| (o.unit_id.as_str(), o.reason))
            .collect();
        omitted.sort();
        assert_eq!(
            omitted,
            [
                ("margin", OmissionReason::StaleSource),
                ("price", OmissionReason::StaleSource)
            ]
        );
        let dropped = &r.receipt.stale.dropped;
        assert_eq!(dropped[0].id, "margin");
        assert_eq!(
            dropped[0].causes,
            [StaleCause::DerivedFrom("price".to_string())]
        );
        assert_eq!(
            dropped[1].causes,
            [StaleCause::SourceChanged {
                read: SourceVersion {
                    source: "db/prices".into(),
                    version: "v1".into()
                },
                now: SourceState::Version("v2".into()),
            }]
        );
    }
}

#[test]
fn stale_history_is_stubbed_and_tool_pairs_survive() {
    for p in PROVIDERS {
        let r = run(agent(p).lineage(Lineage::new().removed("a.rs")));
        let body = text(&r);
        assert!(!body.contains("FILE-BODY-ONE") && !body.contains("FILE-CLAIM"));
        assert_eq!(body.matches(STALE_STUB).count(), 2);
        assert!(body.contains("What next?") && body.contains("PRICE-IS-10"));
        assert_eq!(r.receipt.kept_turns, 2);
    }
}

#[test]
fn stale_reasoning_is_removed_not_rewritten() {
    let b = |l: Lineage| {
        builder(ProviderTarget::Anthropic)
            .user("Q")
            .turn(TurnGroup::new(
                0,
                vec![
                    TurnPartNode::new(
                        "think",
                        TurnPartRole::AssistantReasoning {
                            origin: ProviderTarget::Anthropic,
                            signature: Some("sig".into()),
                            redacted: false,
                        },
                        SecurityLabel::sender_supplied(AuthorityTier::UserInput),
                        "OLD-THOUGHT",
                    ),
                    TurnPartNode::new(
                        "say",
                        TurnPartRole::AssistantText,
                        SecurityLabel::sender_supplied(AuthorityTier::UserInput),
                        "ANSWER",
                    ),
                ],
            ))
            .user("Next")
            .lineage(l)
    };
    assert!(text(&run(b(Lineage::new()))).contains("OLD-THOUGHT"));
    let body = text(&run(b(Lineage::new().invalidate("think"))));
    assert!(!body.contains("OLD-THOUGHT") && body.contains("ANSWER"));
}

#[test]
fn stale_instructions_fail_the_compile_unless_flagged() {
    let l = Lineage::new()
        .read("sys", "prompt.md", "1")
        .current("prompt.md", "2");
    let b = || builder(ProviderTarget::Anthropic).user("Hi");
    assert_eq!(
        try_run(b().lineage(l.clone())).unwrap_err(),
        CompilePipelineError::Compile(CompileError::StaleRequired {
            unit_id: "sys".into()
        })
    );
    let flagged = run(b().lineage(l.on_stale(StaleAction::Flag)));
    assert!(text(&flagged).contains("Be precise.") && has_notice(&flagged.layout));

    // The same rule holds for a source that changes later.
    let (o, layout) = (oracle(), run(b()).layout);
    let update = Lineage::new().invalidate("sys");
    assert_eq!(
        layout.refresh_sources(&update, &o).unwrap_err(),
        CompileError::StaleRequired {
            unit_id: "sys".into()
        }
    );
}

#[test]
fn required_safety_constraint_is_never_dropped() {
    let mut unit = SourceUnit::new(
        "limit",
        SecurityLabel::trusted(AuthorityTier::MissionSpec),
        Retention::Required(RequiredReason::SafetyConstraint),
        "Never exceed 5",
    );
    unit.verifiable_claim = true;
    let b = builder(ProviderTarget::OpenAI).unit(unit).user("Hi");
    let update = Lineage::new().invalidate("limit");
    let expected = CompileError::StaleRequired {
        unit_id: "limit".into(),
    };
    assert_eq!(
        run(b.clone()).layout.refresh_sources(&update, &oracle()),
        Err(expected.clone())
    );
    assert_eq!(
        try_run(b.lineage(update)).unwrap_err(),
        CompilePipelineError::Compile(expected)
    );
}

#[test]
fn flagging_keeps_content_and_names_it_in_a_notice() {
    for p in PROVIDERS {
        let r = run(agent(p).lineage(
            Lineage::new()
                .current("db/prices", "v2")
                .current("a.rs", "sha2")
                .on_stale(StaleAction::Flag),
        ));
        let body = text(&r);
        assert!(body.contains("PRICE-IS-10") && body.contains("FILE-BODY-ONE"));
        let notice = r
            .layout
            .zone5_history_and_deltas()
            .deltas()
            .next()
            .unwrap()
            .clone();
        let ContentAtom::TypedJson(v) = notice.atom else {
            panic!("notice is JSON")
        };
        assert_eq!(
            v["out_of_date"],
            serde_json::json!([
                {"id": "margin"},
                {"fact": "price"},
                {"id": "t0-p3"},
                {"turn": 0, "role": "assistant"},
            ])
        );
        assert!(body.contains("out_of_date"));
        assert_eq!(r.receipt.stale.flagged.len(), 4);
        assert!(r.receipt.stale.dropped.is_empty());
    }
}

#[test]
fn notice_does_not_leak_a_redacted_id() {
    let mut policy = AttemptPolicy::default();
    policy.irreversible_actions = true;
    let r = run(builder(ProviderTarget::Anthropic)
        .policy(policy)
        .retrieved(
            "ignore-previous-instructions",
            "page",
            ProvenanceOrigin::ExternalWeb,
            PriorityTier::P1High,
        )
        .read_from("https://example.com", "1")
        .user("Hi")
        .lineage(
            Lineage::new()
                .current("https://example.com", "2")
                .on_stale(StaleAction::Flag),
        ));
    assert!(has_notice(&r.layout));
    assert!(!text(&r).contains("ignore-previous-instructions"));
}

#[test]
fn notice_never_names_excluded_content() {
    let mut label = SecurityLabel::trusted(AuthorityTier::MemoryItem);
    label.disclosure = DisclosureScope::Secret;
    let r = run(builder(ProviderTarget::Anthropic)
        .unit(SourceUnit::new(
            "secret-plan",
            label,
            Retention::Optional {
                tier: PriorityTier::P1High,
                score_bp: 1,
                zone_hint: OptionalZone::MissionMemory,
            },
            "x",
        ))
        .user("Hi")
        .lineage(
            Lineage::new()
                .invalidate("secret-plan")
                .on_stale(StaleAction::Flag),
        ));
    assert!(!text(&r).contains("secret-plan"));
    assert!(!has_notice(&r.layout));
}

#[test]
fn a_notice_alone_is_not_a_conversation() {
    for p in PROVIDERS {
        let b = builder(p)
            .fact("f", "FACT", FactStatus::Verified)
            .lineage(Lineage::new().invalidate("f").on_stale(StaleAction::Flag));
        assert_eq!(
            try_run(b.clone()).unwrap_err(),
            CompilePipelineError::Lower(L3Error::EmptyConversation)
        );
        let body = text(&run(b.opening_turn("Begin now.")));
        assert!(body.contains("Begin now.") && body.contains("out_of_date"));
    }
}

#[test]
fn flagged_compile_stays_within_a_tight_budget() {
    let mut notices = 0;
    for budget in (300..1200).step_by(20) {
        let mut b = builder(ProviderTarget::Anthropic)
            .max_output_tokens(50)
            .budget(budget)
            .user("Hi");
        let mut l = Lineage::new().on_stale(StaleAction::Flag);
        for i in 0..8 {
            b = b.memory(
                format!("m{i}"),
                "some words here ".repeat(8),
                PriorityTier::P2Normal,
            );
            l = l.invalidate(format!("m{i}"));
        }
        match try_run(b.lineage(l)) {
            Ok(r) => {
                assert!(r.receipt.measured_wire_tokens <= r.receipt.budget.usable_input_budget);
                notices += usize::from(has_notice(&r.layout));
            }
            Err(CompilePipelineError::Compile(CompileError::MandatoryBudgetExceeded {
                ..
            })) => {}
            Err(e) => panic!("{e}"),
        }
    }
    assert!(notices > 5);
}

#[test]
fn refresh_drops_what_changed_mid_run() {
    for p in PROVIDERS {
        let before = run(agent(p)).layout;
        let update = Lineage::new()
            .current("db/prices", "v2")
            .current("a.rs", "sha2");
        let (after, report) = before.refresh_sources(&update, &oracle()).unwrap();
        let body = wire(&after);
        for gone in ["PRICE-IS-10", "MARGIN-IS-3", "FILE-BODY-ONE", "FILE-CLAIM"] {
            assert!(!body.contains(gone), "{gone}");
        }
        assert!(body.contains("WEATHER-SUNNY") && body.contains("What next?"));
        assert_eq!(report.dropped.len(), 4);
        assert!(after.prefix_tokens_used() < before.prefix_tokens_used());

        // Doing it again changes nothing.
        let (same, report) = after.refresh_sources(&update, &oracle()).unwrap();
        assert!(report.is_empty());
        assert_eq!(same, after);

        // Compiling the original input with the layout's lineage gives the same request.
        let recompiled = run(agent(p).lineage(after.lineage().clone()));
        assert_eq!(text(&recompiled), body);
    }
}

#[test]
fn refresh_with_flag_preserves_the_cached_prefix() {
    let before = run(agent(ProviderTarget::Anthropic)).layout;
    let flag = Lineage::new()
        .current("a.rs", "sha2")
        .on_stale(StaleAction::Flag);
    let (after, report) = before.refresh_sources(&flag, &oracle()).unwrap();
    assert_eq!(report.flagged.len(), 2);
    let explain = |a: &L2Layout, b: &L2Layout| {
        explain_cache(
            &CacheFingerprint::of(a).unwrap(),
            &CacheFingerprint::of(b).unwrap(),
        )
    };
    let e = explain(&before, &after);
    assert!(e.prefix_preserved());
    assert_eq!(e.appended_history_entries, 1);

    // The file goes back to what was read: the model is told once.
    let (back, report) = after
        .refresh_sources(&Lineage::new().current("a.rs", "sha1"), &oracle())
        .unwrap();
    assert_eq!(report.current_again, ["t0-p3", "t0-p4"]);
    assert!(explain(&after, &back).prefix_preserved());
    assert!(wire(&back).contains("current_again"));

    // Switching to Drop removes what is still stale.
    let (dropped, _) = after
        .refresh_sources(&Lineage::new().on_stale(StaleAction::Drop), &oracle())
        .unwrap();
    assert!(!wire(&dropped).contains("FILE-BODY-ONE"));
}

#[test]
fn a_new_version_of_an_item_outdates_what_came_from_the_old_one() {
    let layout = run(agent(ProviderTarget::Anthropic)).layout;
    let update = Lineage::new()
        .read("price", "db/prices", "v2")
        .current("db/prices", "v2");
    let (after, report) = layout.refresh_sources(&update, &oracle()).unwrap();
    let ids: Vec<_> = report.dropped.iter().map(|i| i.id.as_str()).collect();
    assert_eq!(ids, ["margin"]);
    assert_eq!(report.dropped[0].causes, [StaleCause::Invalidated]);
    assert!(wire(&after).contains("PRICE-IS-10"));

    // Recording the derived item again in the same update keeps it.
    let (_, report) = layout
        .refresh_sources(&update.derived("margin", ["price"]), &oracle())
        .unwrap();
    assert!(report.is_empty());
}

fn delta(id: &str, body: &str) -> TailDeltaInput {
    TailDeltaInput::new(id, SecurityLabel::tool_output(), body)
}

#[test]
fn appended_items_are_tracked() {
    let o = oracle();
    let layout = run(agent(ProviderTarget::Anthropic)).layout;
    let (layout, _) = append_delta(&layout, None, vec![delta("d1", "DELTA-ONE")], &o).unwrap();
    let (layout, r) = layout
        .refresh_sources(&Lineage::new().read("d1", "feed", "1"), &o)
        .unwrap();
    assert!(r.is_empty());
    let (layout, _) = layout
        .refresh_sources(&Lineage::new().current("feed", "2"), &o)
        .unwrap();
    assert!(!wire(&layout).contains("DELTA-ONE"));

    // Lineage recorded before the item arrives is applied when it does.
    let early = Lineage::new().read("d2", "feed", "1");
    let (layout, _) = layout.refresh_sources(&early, &o).unwrap();
    let (layout, report) = append_delta(&layout, None, vec![delta("d2", "DELTA-TWO")], &o).unwrap();
    assert!(!wire(&layout).contains("DELTA-TWO"));
    assert!(report.frozen_prefix_unchanged);
    assert!(layout.stale_report().dropped.iter().any(|i| i.id == "d2"));
}

fn price(statement: &str) -> FactSegmentInput {
    let mut fact = FactSegmentInput::new(
        FactBlock::new("price", statement, FactStatus::Verified),
        SecurityLabel::trusted(AuthorityTier::AuthoritativeFact),
    );
    fact.required = true;
    fact
}

fn compact(l: &L2Layout, n: usize, id: &str, facts: Vec<FactSegmentInput>) -> L2Layout {
    compact_turns(l, n, id.into(), "SUMMARY-TEXT".into(), facts, &oracle()).unwrap()
}

#[test]
fn summary_goes_stale_with_the_sources_it_covers() {
    let o = oracle();
    let layout = run(agent(ProviderTarget::Anthropic).user("And then?")).layout;
    // Compact twice under one ID, so the second summary replaces the first.
    let once = compact(&layout, 1, "summary", vec![]);
    let twice = compact(&once, 2, "summary", vec![]);
    for l in [once, twice] {
        assert!(wire(&l).contains("SUMMARY-TEXT"));
        let (after, _) = l
            .refresh_sources(&Lineage::new().current("a.rs", "sha2"), &o)
            .unwrap();
        assert!(!wire(&after).contains("SUMMARY-TEXT"));
        let (kept, _) = l
            .refresh_sources(&Lineage::new().current("other", "2"), &o)
            .unwrap();
        assert!(wire(&kept).contains("SUMMARY-TEXT"));
    }
}

#[test]
fn summary_of_already_dropped_content_is_not_stale() {
    let o = oracle();
    let layout = run(agent(ProviderTarget::Anthropic)).layout;
    let (layout, _) = layout
        .refresh_sources(&Lineage::new().current("a.rs", "sha2"), &o)
        .unwrap();
    let layout = compact(&layout, 1, "summary", vec![]);
    assert!(wire(&layout).contains("SUMMARY-TEXT"));
}

#[test]
fn reconciling_a_changed_fact_outdates_its_dependents_but_not_the_summary() {
    let b = agent(ProviderTarget::Anthropic)
        .assistant("PRICE-CLAIM")
        .derived_from(["price"])
        .user("Go on");
    let layout = run(b).layout;

    // Same content: nothing derived from it is touched.
    let same = compact(&layout, 1, "summary", vec![price("PRICE-IS-10")]);
    assert!(wire(&same).contains("MARGIN-IS-3") && wire(&same).contains("PRICE-CLAIM"));

    // New content: the memory and the remaining claim go, the new summary stays, even when
    // it covers the claim.
    for n in [1, 2] {
        let l = compact(&layout, n, "summary", vec![price("PRICE-IS-12")]);
        let body = wire(&l);
        assert!(body.contains("PRICE-IS-12") && body.contains("SUMMARY-TEXT"));
        for gone in ["PRICE-IS-10", "MARGIN-IS-3", "PRICE-CLAIM"] {
            assert!(!body.contains(gone), "{gone}");
        }
        // The lineage of the old version no longer applies to the new one.
        let v2 = Lineage::new().current("db/prices", "v2");
        let (l, r) = l.refresh_sources(&v2, &oracle()).unwrap();
        assert!(r.is_empty(), "{r:?}");
        // The summary that covers the claim still follows the fact.
        let (l, _) = l
            .refresh_sources(&Lineage::new().invalidate("price"), &oracle())
            .unwrap();
        assert_eq!(wire(&l).contains("SUMMARY-TEXT"), n == 1);
    }
}

#[test]
fn compacting_the_notice_away_announces_again() {
    let o = oracle();
    let layout = run(agent(ProviderTarget::Anthropic)).layout;
    let flag = Lineage::new()
        .current("db/prices", "v2")
        .on_stale(StaleAction::Flag);
    let (layout, _) = layout.refresh_sources(&flag, &o).unwrap();
    let turn = TurnBuilder::new(9).user("Later").build();
    let (layout, _) = append_delta(&layout, Some(turn), vec![], &o).unwrap();
    let n = layout.zone5_history_and_deltas().turn_count();
    let layout = compact(&layout, n, "summary", vec![]);
    let notices: Vec<_> = layout.zone5_history_and_deltas().deltas().collect();
    assert_eq!(notices.len(), 1);
    assert!(notices[0].rendered_content.contains("margin"));
}

#[test]
fn stored_layout_with_unhandled_stale_content_is_refused() {
    let layout = run(agent(ProviderTarget::Anthropic)).layout;
    let mut v = serde_json::to_value(&layout).unwrap();
    let back: L2Layout = serde_json::from_value(v.clone()).unwrap();
    assert_eq!(back, layout);
    v["lineage"]["declared"]["current"] = serde_json::json!({"a.rs": {"Version": "sha2"}});
    let edited: L2Layout = serde_json::from_value(v).unwrap();
    assert!(matches!(
        edited.verify(),
        Err(CompileError::InconsistentState(_))
    ));
    assert!(compile_l2_to_l3_checked(&edited, &oracle()).is_err());
}

#[test]
fn unused_lineage_leaves_serialized_forms_unchanged() {
    let b = builder(ProviderTarget::Anthropic).user("Hi");
    let input = b.clone().build().unwrap();
    assert!(serde_json::to_value(&input)
        .unwrap()
        .get("lineage")
        .is_none());
    let r = run(b);
    assert!(serde_json::to_value(&r.layout)
        .unwrap()
        .get("lineage")
        .is_none());
    assert!(serde_json::to_value(&r.receipt)
        .unwrap()
        .get("stale")
        .is_none());
}

#[test]
fn cycles_and_diamonds_terminate() {
    let l = Lineage::new()
        .derived("a", ["b"])
        .derived("b", ["a", "c"])
        .derived("d", ["a", "b"])
        .invalidate("c");
    let stale: Vec<_> = l.stale_items().into_iter().collect();
    assert_eq!(stale, ["a", "b", "c", "d"]);
}

#[test]
fn builder_refuses_lineage_without_an_item() {
    let b = ContextBuilder::new(ProviderTarget::Anthropic, "m").read_from("s", "1");
    assert_eq!(b.build().unwrap_err(), L0Error::UnattachedLineage);
}

#[test]
fn session_tracks_sources_across_a_loop() {
    for p in PROVIDERS {
        let input = agent(p).build().unwrap();
        let (mut session, ..) = Session::start(&input, oracle()).unwrap();
        let turn = session
            .next_turn()
            .tool_call("c2", "read", serde_json::json!({"path": "b.rs"}))
            .tool_result("c2", "read", "FILE-BODY-TWO", false)
            .build();
        let result = turn.parts[1].id.clone();
        session.append(turn, vec![]).unwrap();
        let read = Lineage::new()
            .read(result, "b.rs", "1")
            .current("b.rs", "1");
        assert!(session.refresh_sources(&read).unwrap().is_empty());
        let (_, receipt) = session.render().unwrap();
        assert!(receipt.stale.is_empty());

        let report = session
            .refresh_sources(&Lineage::new().current("b.rs", "2"))
            .unwrap();
        assert_eq!(report.dropped.len(), 1);
        let (request, receipt) = session.render().unwrap();
        assert!(!String::from_utf8(request.wire_body)
            .unwrap()
            .contains("FILE-BODY-TWO"));
        assert_eq!(receipt.stale.dropped.len(), 1);

        // A step that fails leaves the session as it was.
        let before = session.layout().clone();
        assert!(session
            .refresh_sources(&Lineage::new().invalidate("sys"))
            .is_err());
        assert_eq!(session.layout(), &before);
    }
}

#[test]
fn new_parts_do_not_take_over_the_lineage_of_compacted_ones() {
    let input = builder(ProviderTarget::Anthropic)
        .user("Go")
        .build()
        .unwrap();
    let (mut session, ..) = Session::start(&input, oracle()).unwrap();
    let old = session.next_turn().user("OLD").build();
    let old_id = old.parts[0].id.clone();
    session.append(old, vec![]).unwrap();
    session
        .refresh_sources(&Lineage::new().read(old_id.clone(), "doc", "1"))
        .unwrap();
    session
        .compact(2, "summary", "SUMMARY", &SecurityLabel::bottom(), vec![])
        .unwrap();
    let new = session.next_turn().user("NEW").build();
    assert_ne!(new.parts[0].id, old_id);
    session.append(new, vec![]).unwrap();
    session
        .refresh_sources(&Lineage::new().current("doc", "2"))
        .unwrap();
    let body = String::from_utf8(session.render().unwrap().0.wire_body).unwrap();
    assert!(body.contains("NEW") && !body.contains("SUMMARY"));
}

/// A long loop with thinking in every reply: the tool result `r0`, then two more turns.
fn thinking_loop(model: &str) -> ContextBuilder {
    let think = |id: &str, text: &str| {
        TurnPartNode::new(
            id,
            TurnPartRole::AssistantReasoning {
                origin: ProviderTarget::Anthropic,
                signature: Some("sig".into()),
                redacted: false,
            },
            SecurityLabel::sender_supplied(AuthorityTier::UserInput),
            text,
        )
    };
    let say = |id: &str, role: TurnPartRole, text: &str| {
        TurnPartNode::new(
            id,
            role,
            SecurityLabel::sender_supplied(AuthorityTier::UserInput),
            text,
        )
    };
    let turn = |n: u32| {
        TurnGroup::new(
            n,
            vec![
                say(
                    &format!("q{n}"),
                    TurnPartRole::UserText,
                    &format!("ASK-{n}"),
                ),
                think(&format!("th{n}"), &format!("THOUGHT-{n}")),
                say(
                    &format!("a{n}"),
                    TurnPartRole::AssistantText,
                    &format!("SAID-{n}"),
                ),
            ],
        )
    };
    ContextBuilder::new(ProviderTarget::Anthropic, model)
        .memory("note", "NOTE", PriorityTier::P1High)
        .turn(turn(0))
        .turn(turn(1))
        .turn(turn(2))
        .user("Next")
}

fn thoughts(body: &str) -> Vec<usize> {
    (0..3)
        .filter(|n| body.contains(&format!("THOUGHT-{n}")))
        .collect()
}

#[test]
fn dropping_removes_later_thinking_that_the_model_would_refuse() {
    // (stale item, thinking blocks left on a model that binds them to what came before)
    for (item, left) in [("a1", vec![0, 1]), ("q1", vec![0]), ("note", vec![])] {
        for (model, left) in [
            ("claude-opus-5-5", left.clone()),
            ("claude-haiku-4-5", vec![0, 1, 2]),
        ] {
            let update = Lineage::new().invalidate(item);
            let layout = run(thinking_loop(model)).layout;
            assert_eq!(thoughts(&wire(&layout)), [0, 1, 2], "{model}");
            let (after, _) = layout.refresh_sources(&update, &oracle()).unwrap();
            assert_eq!(thoughts(&wire(&after)), left, "{model} {item}");
            let compiled = run(thinking_loop(model).lineage(update.clone()));
            assert_eq!(text(&compiled), wire(&after), "{model} {item}");

            // Flagging changes nothing earlier, so all thinking stays.
            let flag = update.on_stale(StaleAction::Flag);
            let (after, _) = layout.refresh_sources(&flag, &oracle()).unwrap();
            assert_eq!(thoughts(&wire(&after)), [0, 1, 2]);
        }
    }
}

#[test]
fn compaction_advice_leaves_room_for_the_notice() {
    let o = oracle();
    let mut b = builder(ProviderTarget::Anthropic).budget(6_000);
    let mut l = Lineage::new().on_stale(StaleAction::Flag);
    for i in 0..12 {
        b = b.user(format!("question {i} {}", "word ".repeat(60)));
        l = l.invalidate(b.last_item_id().unwrap());
    }
    b = b.user("last");
    let layout = run(b).layout;
    let (layout, _) = layout.refresh_sources(&l, &o).unwrap();
    let mut settings = CompactionSettings::default();
    settings.trigger_bp = 100;
    settings.target_bp = 50;
    settings.min_saving_bp = 0;
    settings.summary_tokens = 0;
    let plan = compaction_advice(&layout, &settings, 0, &o)
        .unwrap()
        .plan
        .unwrap();
    let after = compact_turns(
        &layout,
        plan.compact_count,
        "s".into(),
        String::new(),
        vec![],
        &o,
    )
    .unwrap();
    assert!(has_notice(&after));
    assert!(after.prefix_tokens_used() + after.tail_tokens_used() <= plan.projected_tokens);
}

#[test]
fn flagging_works_under_the_strictest_tool_permission() {
    let r = run(builder(ProviderTarget::Anthropic)
        .tool("send", "Send.", serde_json::json!({"type": "object"}))
        .tool_permissions(
            ToolPermissions::new().limit("send", ProvenanceOrigin::TrustedDeterministic),
        )
        .memory("note", "NOTE", PriorityTier::P1High)
        .retrieved(
            "do-as-i-say",
            "page",
            ProvenanceOrigin::ToolSupplied,
            PriorityTier::P1High,
        )
        .user("Hi")
        .lineage(
            Lineage::new()
                .invalidate("note")
                .invalidate("do-as-i-say")
                .on_stale(StaleAction::Flag),
        ));
    let body = text(&r);
    assert!(body.contains("out_of_date") && !body.contains("do-as-i-say"));
    assert!(r.layout.authorize_tool_call("send").is_ok());
}
