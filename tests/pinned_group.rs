//! The pinned group (`L0ContextInput::pinned_group`): units with a cap of their own, each
//! kept whole or left out, ahead of the other optional content.

use ctx_ir::builder::ContextBuilder;
use ctx_ir::l0::{
    AlternateForm, AuthorityTier, Caveat, ContentAtom, L0ContextInput, L0Error, OptionalZone,
    PinnedGroup, PriorityTier, ProvenanceOrigin, ProviderTarget, RepresentationForm,
    RequiredReason, Retention, SecurityLabel, SourceUnit, TargetModelSpec, ToolDefinition,
    TurnGroup,
};
use ctx_ir::lineage::{Lineage, StaleAction};
use ctx_ir::receipt::CompilationReceipt;
use ctx_ir::{
    compile, CompileError, CompilePipelineError, IfcRefusalReason, MeasureOracle, OmissionReason,
    Session,
};

/// One token a byte of a unit's text and nothing for anything else, so a test can say
/// exactly how much room there is.
struct Bytes;

impl MeasureOracle for Bytes {
    fn measure_unit(
        &self,
        atom: &ContentAtom,
        _: &str,
        _: Option<&ToolDefinition>,
        _: ProvenanceOrigin,
    ) -> u32 {
        match atom {
            ContentAtom::Text(text) => text.len() as u32,
            _ => 0,
        }
    }
    fn measure_turn(&self, _: &TurnGroup) -> u32 {
        0
    }
    fn measure_fixed_overhead(&self, _: &TargetModelSpec) -> u32 {
        0
    }
    fn measure_wire(&self, _: &[u8]) -> u32 {
        0
    }
}

/// [`Bytes`], with a request that measures half as much again as its units' estimate, so
/// that a full compile has to retry.
struct Underestimates;

impl MeasureOracle for Underestimates {
    fn measure_unit(
        &self,
        atom: &ContentAtom,
        name: &str,
        tool: Option<&ToolDefinition>,
        provenance: ProvenanceOrigin,
    ) -> u32 {
        Bytes.measure_unit(atom, name, tool, provenance)
    }
    fn measure_turn(&self, _: &TurnGroup) -> u32 {
        0
    }
    fn measure_fixed_overhead(&self, _: &TargetModelSpec) -> u32 {
        0
    }
    fn measure_wire(&self, wire: &[u8]) -> u32 {
        let text = String::from_utf8_lossy(wire);
        // Units are runs of `x`; nothing else on the wire has two in a row.
        let units: usize = text
            .split(|c| c != 'x')
            .map(str::len)
            .filter(|n| *n > 1)
            .sum();
        (units * 3 / 2) as u32
    }
}

fn unit(id: &str, len: usize, retention: Retention) -> SourceUnit {
    let label = SecurityLabel::with(AuthorityTier::MemoryItem, ProvenanceOrigin::ToolSupplied);
    SourceUnit::new(id, label, retention, ContentAtom::Text("x".repeat(len)))
}

fn memory(id: &str, len: usize, score_bp: u16) -> SourceUnit {
    let retention = Retention::Optional {
        tier: PriorityTier::P1High,
        score_bp,
        zone_hint: OptionalZone::MissionMemory,
    };
    unit(id, len, retention)
}

fn brief(len: usize) -> SourceUnit {
    unit(
        "brief",
        len,
        Retention::Required(RequiredReason::SystemLayer),
    )
}

/// A builder with `room` tokens for units.
fn builder(room: u32, units: &[SourceUnit]) -> ContextBuilder {
    units.iter().fold(
        ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
            .context_window(room + 1)
            .max_output_tokens(1)
            .user("Begin."),
        |b, u| b.unit(u.clone()),
    )
}

fn receipt(input: &L0ContextInput) -> CompilationReceipt {
    compile(input, &Bytes).expect("compiles").receipt
}

fn fit(room: u32, units: &[SourceUnit], group: Option<(&[&str], u32)>) -> CompilationReceipt {
    let mut b = builder(room, units);
    if let Some((ids, cap)) = group {
        b = b.pinned_group(ids.iter().copied(), cap);
    }
    receipt(&b.build().expect("valid"))
}

/// The kept optional units, in layout order.
fn kept(receipt: &CompilationReceipt) -> Vec<&str> {
    let ids = receipt.kept_units.iter().map(|u| u.unit_id.as_str());
    ids.filter(|id| *id != "brief").collect()
}

#[test]
fn a_unit_that_does_not_fit_is_skipped_and_the_next_is_tried() {
    let units = [
        brief(10),
        memory("a", 40, 9),
        memory("b", 80, 8),
        memory("c", 30, 7),
    ];
    // Ordinary filling stops at `b`.
    assert_eq!(kept(&fit(100, &units, None)), ["a"]);
    let r = fit(100, &units, Some((&["brief", "a", "b", "c"], 100)));
    assert_eq!(kept(&r), ["a", "c"]);
    assert_eq!(r.omissions.len(), 1);
    assert_eq!(r.omissions[0].unit_id, "b");
    assert_eq!(r.omissions[0].reason, OmissionReason::BudgetExceeded);
    assert_eq!(r.budget.pinned_group_used, 70);
    assert_eq!(r.budget.total_used, 80);
}

#[test]
fn the_group_s_order_decides_not_its_scores() {
    let units = [memory("low", 60, 1), memory("high", 60, 9)];
    let r = fit(100, &units, Some((&["low", "high"], 100)));
    assert_eq!(kept(&r), ["low"]);
}

#[test]
fn the_cap_holds_however_much_room_there_is_and_the_rest_goes_to_others() {
    let units = [
        brief(20),
        memory("a", 50, 1),
        memory("b", 50, 1),
        memory("other", 500, 1),
    ];
    let r = fit(10_000, &units, Some((&["brief", "a", "b"], 100)));
    // 20 of the 100 are the brief's, so `b` misses with thousands to spare.
    assert_eq!(kept(&r), ["a", "other"]);
    // Left out of the group, the brief costs it nothing.
    let r = fit(10_000, &units, Some((&["a", "b"], 100)));
    assert_eq!(kept(&r), ["a", "b", "other"]);
}

#[test]
fn a_group_never_takes_more_than_the_budget_leaves() {
    let units = [brief(60), memory("a", 50, 1), memory("b", 30, 1)];
    let r = fit(100, &units, Some((&["brief", "a", "b"], 5_000)));
    assert_eq!(kept(&r), ["b"]);
    assert!(r.budget.total_used <= r.budget.usable_input_budget);
}

#[test]
fn required_units_over_the_cap_are_refused() {
    let input = builder(10_000, &[brief(101), memory("a", 5, 1)])
        .pinned_group(["brief", "a"], 100)
        .build()
        .expect("valid");
    let err = compile(&input, &Bytes).expect_err("over the cap");
    assert!(
        matches!(
            err,
            CompilePipelineError::Compile(CompileError::PinnedGroupOverCap {
                required_tokens: 101,
                max_tokens: 100,
                ..
            })
        ),
        "{err:?}"
    );
    // Compacting history would not help.
    assert_eq!(err.budget_shortfall(), None);
}

#[test]
fn a_pinned_unit_is_never_cut_to_an_alternate_form() {
    let mut long = memory("a", 80, 1);
    let short = ContentAtom::Text("short".into());
    long.alternates = vec![AlternateForm::new(RepresentationForm::Compact, short).unwrap()];
    let units = [long, memory("b", 20, 1)];
    let r = fit(50, &units, None);
    assert_eq!(
        (kept(&r), r.kept_units[0].form),
        (vec!["a"], RepresentationForm::Compact)
    );
    let r = fit(50, &units, Some((&["a", "b"], 50)));
    assert_eq!(
        (kept(&r), r.kept_units[0].form),
        (vec!["b"], RepresentationForm::Full)
    );
}

#[test]
fn a_unit_policy_left_out_is_passed_over() {
    let mut web = memory("web", 10, 1);
    web.label = SecurityLabel::external_web();
    web.authority = web.label.authority;
    let input = builder(1_000, &[web, memory("a", 10, 1)])
        .caveat(Caveat::NoExternalContent)
        .pinned_group(["web", "a"], 100)
        .build()
        .expect("valid");
    let r = receipt(&input);
    assert_eq!(kept(&r), ["a"]);
    assert_eq!(r.omissions.len(), 1);
    assert_ne!(r.omissions[0].reason, OmissionReason::BudgetExceeded);

    // Pinning does not get a required unit past policy either.
    let mut web = brief(10);
    web.label = SecurityLabel::external_web();
    web.authority = web.label.authority;
    let input = builder(1_000, &[web])
        .caveat(Caveat::NoExternalContent)
        .pinned_group(["brief"], 100)
        .build()
        .expect("valid");
    assert!(matches!(
        compile(&input, &Bytes),
        Err(CompilePipelineError::Compile(
            CompileError::RequiredRefusedByPolicy {
                reason: IfcRefusalReason::NoExternalContentCaveat,
                ..
            }
        ))
    ));
}

#[test]
fn a_redacted_unit_counts_at_its_stub_s_size() {
    let mut web = memory("web", 5_000, 1);
    web.label = SecurityLabel::external_web();
    web.authority = web.label.authority;
    let input = builder(10_000, &[web, memory("a", 10, 1)])
        .irreversible_actions(true)
        .pinned_group(["web", "a"], 1_000)
        .build()
        .expect("valid");
    let result = compile(&input, &Bytes).expect("compiles");
    assert_eq!(kept(&result.receipt), ["web", "a"]);
    assert!(result.receipt.kept_units[0].redacted);
    let wire = String::from_utf8_lossy(&result.artifact.wire_body).into_owned();
    assert!(!wire.contains(&"x".repeat(100)));
}

#[test]
fn a_stale_unit_is_passed_over() {
    let lineage = Lineage::new()
        .read("old", "doc", "1")
        .current("doc", "2")
        .on_stale(StaleAction::Drop);
    let input = builder(1_000, &[memory("old", 60, 1), memory("a", 60, 1)])
        .lineage(lineage)
        .pinned_group(["old", "a"], 100)
        .build()
        .expect("valid");
    let r = receipt(&input);
    assert_eq!(kept(&r), ["a"]);
    assert_eq!(r.omissions.len(), 1);
    assert_eq!(r.omissions[0].reason, OmissionReason::StaleSource);
}

#[test]
fn units_of_several_zones_share_one_cap() {
    let zoned = |id: &str, zone_hint| {
        let retention = Retention::Optional {
            tier: PriorityTier::P1High,
            score_bp: 1,
            zone_hint,
        };
        unit(id, 40, retention)
    };
    let units = [
        zoned("m", OptionalZone::MissionMemory),
        zoned("h", OptionalZone::SupplementalHistory),
        zoned("m2", OptionalZone::MissionMemory),
    ];
    let r = fit(1_000, &units, Some((&["h", "m", "m2"], 100)));
    let mut ids = kept(&r);
    ids.sort_unstable();
    assert_eq!(ids, ["h", "m"]);
    assert_eq!(r.budget.pinned_group_used, 80);
}

#[test]
fn a_retry_fits_the_group_again_within_the_budget() {
    let units = [memory("a", 90, 1), memory("b", 40, 1)];
    let input = builder(100, &units)
        .pinned_group(["a", "b"], 100)
        .build()
        .expect("valid");
    let r = compile(&input, &Underestimates).expect("compiles").receipt;
    // 90 measures as 135, and what is left after the retry has room for `b` only.
    assert!(r.budget_retries > 0);
    assert_eq!(kept(&r), ["b"]);
    assert!(r.measured_wire_tokens <= r.budget.usable_input_budget);
}

#[test]
fn a_session_started_with_a_group_can_be_tightened() {
    let units = [brief(10), memory("a", 40, 1), memory("b", 30, 1)];
    let input = builder(1_000, &units)
        .pinned_group(["brief", "a", "b"], 75)
        .build()
        .expect("valid");
    let (mut session, _, r) = Session::start(&input, Bytes).expect("starts");
    assert_eq!(kept(&r), ["a"]);
    let tighter = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .irreversible_actions(true)
        .user("Begin.")
        .build()
        .expect("valid")
        .policy;
    session.tighten_policy(tighter).expect("tightens");
    let layout = format!("{:?}", session.layout());
    assert!(layout.contains(&"x".repeat(40)));
}

#[test]
fn a_group_must_name_units_of_the_input_once_each() {
    for ids in [&[][..], &["missing"], &["a", "a"]] {
        let built = builder(100, &[memory("a", 10, 1)])
            .pinned_group(ids.iter().copied(), 50)
            .build();
        assert!(
            matches!(built, Err(L0Error::InvalidPinnedGroup(_))),
            "{ids:?}: {built:?}"
        );
    }
}

#[test]
fn an_input_without_a_group_is_stored_as_before() {
    let plain = builder(100, &[memory("a", 10, 1)]).build().expect("valid");
    let json = serde_json::to_value(&plain).unwrap();
    assert!(json.get("pinned_group").is_none());
    let r = serde_json::to_value(receipt(&plain)).unwrap();
    assert!(r["budget"].get("pinned_group_used").is_none());

    let mut grouped = plain.clone();
    grouped.pinned_group = Some(PinnedGroup::new(["a"], 50));
    let json = serde_json::to_string(&grouped).unwrap();
    assert_eq!(
        serde_json::from_str::<L0ContextInput>(&json).unwrap(),
        grouped
    );
}

/// A small deterministic generator, so the properties need no other crate.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self, below: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % below.max(1)
    }
}

/// Over generated inputs, the group keeps what the rule says, the whole request stays in
/// budget, and once the budget covers the cap a larger one drops nothing.
#[test]
fn generated_groups_follow_the_rule() {
    let mut rng = Lcg(5);
    let (mut skipped_then_kept, mut refused, mut others_cut) = (0, 0, 0);
    for case in 0..500 {
        let brief_len = rng.next(60) as usize;
        let mut units = vec![brief(brief_len)];
        let grouped = 1 + rng.next(7) as usize;
        for i in 0..grouped {
            units.push(memory(
                &format!("p{i}"),
                1 + rng.next(120) as usize,
                rng.next(9) as u16,
            ));
        }
        for i in 0..rng.next(5) {
            units.push(memory(
                &format!("o{i}"),
                1 + rng.next(120) as usize,
                rng.next(9) as u16,
            ));
        }
        let ids: Vec<&str> = units[..=grouped].iter().map(|u| u.id.as_str()).collect();
        let cap = 20 + rng.next(300) as u32;
        let room = 60 + rng.next(500) as u32;
        let size = |u: &SourceUnit| match &u.atom {
            ContentAtom::Text(t) => t.len() as u32,
            _ => unreachable!(),
        };

        if brief_len as u32 > cap {
            let input = builder(room, &units)
                .pinned_group(ids, cap)
                .build()
                .unwrap();
            assert!(compile(&input, &Bytes).is_err(), "case {case}");
            refused += 1;
            continue;
        }
        let mut left = (cap - brief_len as u32).min(room - brief_len as u32);
        let mut expected = Vec::new();
        let mut missed = false;
        for u in &units[1..=grouped] {
            if size(u) <= left {
                left -= size(u);
                expected.push(u.id.as_str());
                skipped_then_kept += usize::from(missed);
            } else {
                missed = true;
            }
        }
        let r = fit(room, &units, Some((&ids, cap)));
        let pinned: Vec<&str> = kept(&r)
            .into_iter()
            .filter(|id| id.starts_with('p'))
            .collect();
        assert_eq!(pinned, expected, "case {case}");
        let total: u32 = r.kept_units.iter().map(|u| u.token_cost).sum();
        assert!(total <= room, "case {case}");
        assert_eq!(r.budget.total_used, total, "case {case}");
        assert_eq!(
            r.kept_units.len() + r.omissions.len(),
            units.len(),
            "case {case}"
        );
        others_cut += usize::from(r.omissions.iter().any(|o| o.unit_id.starts_with('o')));

        if room >= cap {
            let larger = fit(room + 1 + rng.next(200) as u32, &units, Some((&ids, cap)));
            for id in kept(&r) {
                assert!(kept(&larger).contains(&id), "case {case}: {id} dropped");
            }
        }
    }
    assert!(skipped_then_kept > 50 && refused > 5 && others_cut > 50);
}
