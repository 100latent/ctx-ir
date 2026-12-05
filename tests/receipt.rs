//! Tests for `compile`, its receipt, and prompt-cache diagnostics.

use ctx_ir::{
    builder::ContextBuilder,
    compile, compile_to_l3,
    ifc::OmissionReason,
    l0::{
        ContentAtom, FactStatus, PriorityTier, ProvenanceOrigin, ProviderTarget, SecurityLabel,
        TurnGroup, TurnPartNode, TurnPartRole,
    },
    l1::{FramingAwareOracle, MeasureOracle},
    l2::append_delta,
    l3::compile_l2_to_l3_checked,
    receipt::{explain_cache, CacheBreak, CacheFingerprint, LayoutZone},
};

fn base() -> ContextBuilder {
    ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .tenant("acme")
        .execution("run-1")
        .system("sys", "You are a billing assistant.")
        .fact(
            "f1",
            "Invoice 42 was issued on 2026-11-02.",
            FactStatus::Verified,
        )
        .memory("m1", "Customer prefers email.", PriorityTier::P2Normal)
        .retrieved(
            "kb-1",
            "Duplicate charges are refunded within 5 days.",
            ProvenanceOrigin::ExternalWeb,
            PriorityTier::P1High,
        )
        .user("Why was invoice 42 charged twice?")
}

fn user_turn(index: u32, text: &str) -> TurnGroup {
    TurnGroup {
        turn_index: index,
        parts: vec![TurnPartNode {
            id: format!("u{index}"),
            role: TurnPartRole::UserText,
            label: SecurityLabel::bottom(),
            atom: ContentAtom::Text(text.into()),
        }],
        aggregated_label: SecurityLabel::bottom(),
    }
}

#[test]
fn compile_matches_compile_to_l3_and_records_what_was_kept() {
    let input = base().build().unwrap();
    let oracle = FramingAwareOracle::default();
    let result = compile(&input, &oracle).unwrap();
    assert_eq!(result.artifact, compile_to_l3(&input, &oracle).unwrap());

    let r = &result.receipt;
    assert_eq!(r.model_id, "claude-sonnet-5-5");
    assert_eq!(r.whole_request_digest, result.artifact.whole_request_digest);
    assert_eq!(r.frozen_prefix_digest, result.layout.frozen_prefix_digest());
    assert_eq!(r.kept_turns, 1);
    assert_eq!(r.budget_retries, 0);
    assert_eq!(
        r.measured_wire_tokens,
        oracle.measure_wire(&result.artifact.wire_body)
    );
    let zone = |id: &str| r.kept_units.iter().find(|u| u.unit_id == id).unwrap().zone;
    assert_eq!(zone("sys"), LayoutZone::RolePlaybook);
    assert_eq!(zone("f1"), LayoutZone::Facts);
    assert_eq!(zone("m1"), LayoutZone::MissionData);
    assert_eq!(zone("kb-1"), LayoutZone::MissionData);
    // Kept units are listed in layout order.
    assert!(r.kept_units.windows(2).all(|w| w[0].zone <= w[1].zone));
    // The receipt round-trips through serde for logging and storage.
    let json = serde_json::to_string(r).unwrap();
    assert_eq!(
        &serde_json::from_str::<ctx_ir::receipt::CompilationReceipt>(&json).unwrap(),
        r
    );
}

#[test]
fn receipt_shows_redaction_and_omissions() {
    let input = base().irreversible_actions(true).build().unwrap();
    let r = compile(&input, &FramingAwareOracle::default())
        .unwrap()
        .receipt;
    let kb = r.kept_units.iter().find(|u| u.unit_id == "kb-1").unwrap();
    assert!(
        kb.redacted,
        "web content is redacted under irreversible_actions"
    );

    // A budget with room for the required content only leaves the optional units out.
    let mut tight = base();
    for i in 0..20 {
        tight = tight.memory(
            format!("pad-{i}"),
            "lorem ipsum dolor sit amet ".repeat(40),
            PriorityTier::P3Low,
        );
    }
    let input = tight.max_output_tokens(256).budget(1_200).build().unwrap();
    let r = compile(&input, &FramingAwareOracle::default())
        .unwrap()
        .receipt;
    assert!(
        r.omissions
            .iter()
            .any(|o| o.unit_id.starts_with("pad-") && o.reason == OmissionReason::BudgetExceeded),
        "{:?}",
        r.omissions
    );
    assert!(r.measured_wire_tokens <= r.budget.usable_input_budget);
}

#[test]
fn appending_a_turn_preserves_the_cached_prefix() {
    let oracle = FramingAwareOracle::default();
    let input = base().build().unwrap();
    let first = compile(&input, &oracle).unwrap();

    let assistant = TurnGroup {
        turn_index: 1,
        parts: vec![TurnPartNode {
            id: "a1".into(),
            role: TurnPartRole::AssistantText,
            label: SecurityLabel::bottom(),
            atom: ContentAtom::Text("It was a duplicate.".into()),
        }],
        aggregated_label: SecurityLabel::bottom(),
    };
    let (layout, _) = append_delta(&first.layout, Some(assistant), vec![], &oracle).unwrap();
    let (layout, _) = append_delta(
        &layout,
        Some(user_turn(2, "When will it arrive?")),
        vec![],
        &oracle,
    )
    .unwrap();
    let explanation = explain_cache(
        &first.receipt.cache,
        &CacheFingerprint::of(&layout).unwrap(),
    );
    assert!(explanation.prefix_preserved(), "{}", explanation.summary());
    assert_eq!(explanation.unchanged_prefix_zones, 6);
    assert_eq!(explanation.unchanged_history_entries, 1);
    assert_eq!(explanation.appended_history_entries, 2);

    // The appended layout still lowers to a valid request.
    compile_l2_to_l3_checked(&layout, &oracle).unwrap();
}

#[test]
fn explain_cache_names_the_first_change() {
    let oracle = FramingAwareOracle::default();
    let fp = |b: ContextBuilder| compile(&b.build().unwrap(), &oracle).unwrap().receipt.cache;
    let before = fp(base());

    let changed_fact = fp(
        ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
            .tenant("acme")
            .execution("run-1")
            .system("sys", "You are a billing assistant.")
            .fact(
                "f1",
                "Invoice 42 was issued on 2026-11-03.",
                FactStatus::Verified,
            )
            .memory("m1", "Customer prefers email.", PriorityTier::P2Normal)
            .retrieved(
                "kb-1",
                "Duplicate charges are refunded within 5 days.",
                ProvenanceOrigin::ExternalWeb,
                PriorityTier::P1High,
            )
            .user("Why was invoice 42 charged twice?"),
    );
    let e = explain_cache(&before, &changed_fact);
    assert_eq!(e.first_break, Some(CacheBreak::Zone(LayoutZone::Facts)));
    assert_eq!(e.unchanged_prefix_zones, 3);
    assert!(e.summary().contains("zone 3"), "{}", e.summary());

    let e = explain_cache(&before, &fp(base().temperature(0.2)));
    assert_eq!(e.first_break, Some(CacheBreak::Settings));

    let other_model = fp(
        ContextBuilder::new(ProviderTarget::Anthropic, "claude-haiku-5-5")
            .tenant("acme")
            .execution("run-1")
            .user("Why was invoice 42 charged twice?"),
    );
    assert_eq!(
        explain_cache(&before, &other_model).first_break,
        Some(CacheBreak::Target)
    );

    // Adding a user turn only appends.
    let e = explain_cache(&before, &fp(base().user("Also, cancel my plan.")));
    assert!(e.prefix_preserved(), "{}", e.summary());
    assert_eq!(e.appended_history_entries, 1);

    // Rewriting the first user turn ends reuse at history entry 0.
    let rewritten = fp(
        ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
            .tenant("acme")
            .execution("run-1")
            .system("sys", "You are a billing assistant.")
            .fact(
                "f1",
                "Invoice 42 was issued on 2026-11-02.",
                FactStatus::Verified,
            )
            .memory("m1", "Customer prefers email.", PriorityTier::P2Normal)
            .retrieved(
                "kb-1",
                "Duplicate charges are refunded within 5 days.",
                ProvenanceOrigin::ExternalWeb,
                PriorityTier::P1High,
            )
            .user("Why was invoice 43 charged twice?"),
    );
    let e = explain_cache(&before, &rewritten);
    assert_eq!(e.first_break, Some(CacheBreak::History { index: 0 }));
    assert_eq!(e.unchanged_prefix_zones, 5);

    assert!(explain_cache(&before, &before).prefix_preserved());
}
