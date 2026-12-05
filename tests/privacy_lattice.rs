//! The privacy lattice end to end: every disclosure tier and provenance origin under
//! every caveat, `Secret` content, hired delegation, and the ways compaction, degraded
//! alternate forms, incremental deltas and stored layouts could try to get content past
//! the policy.
//!
//! Each test places a unique marker string in the content under test and looks for it in
//! the final wire body, so "excluded" means the bytes never reach the provider. Where a
//! test shows something is excluded, a control in the same test shows the same setup
//! admits it when the rule does not apply, so the check can fail.

use ctx_ir::{
    builder::ContextBuilder,
    compile_to_l2, compile_to_l3,
    ifc::{IfcRefusalReason, OmissionReason},
    l0::{
        canonical_atom_digest, sha256_hex, AlternateForm, AttemptPolicy, AuthorityTier, Caveat,
        ContentAtom, DisclosureScope, FactBlock, FactStatus, L0ContextInput, L0Error, OptionalZone,
        PriorityTier, ProvenanceOrigin, ProviderTarget, RepresentationForm, RequiredReason,
        Retention, SecurityLabel, SourceUnit, TurnGroup, TurnPartNode, TurnPartRole,
    },
    l1::{compile_l0_to_l1, CompileError, FramingAwareOracle},
    l2::{
        append_delta, compact_turns, compact_turns_with_sources, FactSegmentInput, L2Layout,
        TailDeltaInput,
    },
    l3::compile_l2_to_l3,
    CompilePipelineError,
};
use serde_json::Value;

const PROVIDERS: [ProviderTarget; 4] = [
    ProviderTarget::Anthropic,
    ProviderTarget::OpenAI,
    ProviderTarget::OpenAiResponses,
    ProviderTarget::Gemini,
];

fn model_for(provider: ProviderTarget) -> &'static str {
    match provider {
        ProviderTarget::Anthropic => "claude-sonnet-5-5",
        ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses => "gpt-6.2-sol",
        ProviderTarget::Gemini => "gemini-4-neon",
    }
}

fn oracle() -> FramingAwareOracle {
    FramingAwareOracle::default()
}

fn label(disclosure: DisclosureScope, provenance: ProvenanceOrigin) -> SecurityLabel {
    SecurityLabel {
        disclosure,
        ..SecurityLabel::with(AuthorityTier::ExternalObservation, provenance)
    }
}

fn marker(tag: &str) -> String {
    format!("MARKER-{tag}-7f3a")
}

/// A data unit whose text is `marker(tag)`.
fn data_unit(tag: &str, label: SecurityLabel, required: bool) -> SourceUnit {
    SourceUnit {
        id: format!("u-{tag}"),
        display_name: format!("u-{tag}"),
        authority: label.authority,
        label,
        retention: if required {
            Retention::Required(RequiredReason::SafetyConstraint)
        } else {
            Retention::Optional {
                tier: PriorityTier::P1High,
                score_bp: 7_000,
                zone_hint: OptionalZone::MissionMemory,
            }
        },
        verifiable_claim: false,
        atom: ContentAtom::Text(marker(tag)),
        alternates: Vec::new(),
        tool_definition: None,
    }
}

/// A minimal conversation whose own content is `Public` and `SenderSupplied`, so the
/// base request is admitted under every caveat and only the unit under test varies.
fn base(provider: ProviderTarget, policy: AttemptPolicy) -> ContextBuilder {
    ContextBuilder::new(provider, model_for(provider))
        .disclosure(DisclosureScope::Public)
        .policy(policy)
        .system("sys", "You answer questions.")
        .user_with_label(
            "What changed?",
            SecurityLabel {
                disclosure: DisclosureScope::Public,
                ..SecurityLabel::trusted(AuthorityTier::UserInput)
            },
        )
}

fn policy(caveats: Vec<Caveat>, hired_delegation: bool) -> AttemptPolicy {
    AttemptPolicy {
        disclosure_caveats: caveats,
        hired_delegation,
        ..AttemptPolicy::default()
    }
}

fn wire_text(input: &L0ContextInput) -> Result<String, CompilePipelineError> {
    let artifact = compile_to_l3(input, &oracle())?;
    Ok(String::from_utf8(artifact.wire_body).unwrap())
}

fn refusal(err: CompilePipelineError) -> IfcRefusalReason {
    match err {
        CompilePipelineError::Compile(CompileError::RequiredRefusedByPolicy { reason, .. }) => {
            reason
        }
        other => panic!("expected an IFC refusal, got {other:?}"),
    }
}

/// The rules for one label, stated independently of `evaluate_ifc`: `None` when admitted,
/// otherwise the refusal a required item gets.
fn expected_refusal(p: &AttemptPolicy, l: &SecurityLabel) -> Option<IfcRefusalReason> {
    let has = |c: Caveat| p.disclosure_caveats.contains(&c);
    if l.disclosure == DisclosureScope::Secret {
        return Some(IfcRefusalReason::SecretContent);
    }
    if has(Caveat::NoExternalContent)
        && matches!(
            l.provenance,
            ProvenanceOrigin::OutsideSupplied | ProvenanceOrigin::ExternalWeb
        )
    {
        return Some(IfcRefusalReason::NoExternalContentCaveat);
    }
    for c in &p.disclosure_caveats {
        if let Caveat::MaxProvenance(cap) = c {
            if l.provenance > *cap {
                return Some(IfcRefusalReason::MaxProvenanceExceeded);
            }
        }
    }
    if has(Caveat::DisclosableOnly) && l.disclosure != DisclosureScope::Public {
        return Some(IfcRefusalReason::DisclosableOnlyCaveat);
    }
    for c in &p.disclosure_caveats {
        if let Caveat::MaxDisclosure(cap) = c {
            if l.disclosure > *cap {
                return Some(IfcRefusalReason::MaxDisclosureExceeded);
            }
        }
    }
    if p.hired_delegation && l.disclosure == DisclosureScope::Confidential {
        return Some(IfcRefusalReason::HiredDelegationConfidential);
    }
    None
}

fn caveat_sets() -> Vec<AttemptPolicy> {
    let mut out = vec![
        policy(vec![], false),
        policy(vec![Caveat::DisclosableOnly], false),
        policy(vec![Caveat::NoExternalContent], false),
        policy(
            vec![Caveat::DisclosableOnly, Caveat::NoExternalContent],
            false,
        ),
        // Hired delegation, private side and outside side.
        policy(vec![Caveat::NoExternalContent], true),
        policy(vec![Caveat::DisclosableOnly], true),
        policy(
            vec![Caveat::MaxProvenance(ProvenanceOrigin::ToolSupplied)],
            true,
        ),
        policy(vec![Caveat::MaxDisclosure(DisclosureScope::Public)], true),
    ];
    for cap in DisclosureScope::ALL {
        out.push(policy(vec![Caveat::MaxDisclosure(cap)], false));
    }
    for cap in ProvenanceOrigin::ALL {
        out.push(policy(vec![Caveat::MaxProvenance(cap)], false));
    }
    out
}

// ----- every tier and origin under every caveat ----------------------------------------

#[test]
fn every_disclosure_and_provenance_under_every_caveat_reaches_the_wire_or_not() {
    let mut checked = 0usize;
    for p in caveat_sets() {
        for disclosure in DisclosureScope::ALL {
            for provenance in ProvenanceOrigin::ALL {
                let l = label(disclosure, provenance);
                let expected = expected_refusal(&p, &l);
                let tag = format!("{disclosure:?}-{provenance:?}");

                // Optional: omitted exactly when the rules exclude it.
                let input = base(ProviderTarget::Anthropic, p.clone())
                    .unit(data_unit(&tag, l.clone(), false))
                    .build()
                    .unwrap();
                let text = wire_text(&input).unwrap();
                assert_eq!(
                    text.contains(&marker(&tag)),
                    expected.is_none(),
                    "optional {tag} under {p:?}"
                );

                // Required: refused with the expected reason exactly when excluded.
                let input = base(ProviderTarget::Anthropic, p.clone())
                    .unit(data_unit(&tag, l.clone(), true))
                    .build()
                    .unwrap();
                match (wire_text(&input), expected) {
                    (Ok(text), None) => assert!(text.contains(&marker(&tag))),
                    (Err(e), Some(reason)) => {
                        assert_eq!(refusal(e), reason, "required {tag} under {p:?}")
                    }
                    (got, want) => panic!("required {tag} under {p:?}: got {got:?}, want {want:?}"),
                }

                // History: every part is required, so the same refusal applies.
                let input = base(ProviderTarget::Anthropic, p.clone())
                    .user_with_label(marker(&tag), {
                        let mut h = l.clone();
                        h.authority = AuthorityTier::UserInput;
                        h
                    })
                    .build()
                    .unwrap();
                match (wire_text(&input), expected) {
                    (Ok(text), None) => assert!(text.contains(&marker(&tag))),
                    (Err(e), Some(reason)) => {
                        assert_eq!(refusal(e), reason, "history {tag} under {p:?}")
                    }
                    (got, want) => panic!("history {tag} under {p:?}: got {got:?}, want {want:?}"),
                }
                checked += 1;
            }
        }
    }
    assert_eq!(checked, caveat_sets().len() * 25);
}

#[test]
fn disclosable_only_admits_public_and_nothing_above_it() {
    let p = policy(vec![Caveat::DisclosableOnly], false);
    for disclosure in DisclosureScope::ALL {
        let tag = format!("do-{disclosure:?}");
        let input = base(ProviderTarget::OpenAI, p.clone())
            .unit(data_unit(
                &tag,
                label(disclosure, ProvenanceOrigin::SenderSupplied),
                false,
            ))
            .build()
            .unwrap();
        let text = wire_text(&input).unwrap();
        assert_eq!(
            text.contains(&marker(&tag)),
            disclosure == DisclosureScope::Public,
            "{disclosure:?}"
        );
    }
}

#[test]
fn no_external_content_blocks_outside_supplied_as_well_as_web() {
    let p = policy(vec![Caveat::NoExternalContent], false);
    for provenance in ProvenanceOrigin::ALL {
        let tag = format!("nx-{provenance:?}");
        let input = base(ProviderTarget::Gemini, p.clone())
            .unit(data_unit(
                &tag,
                label(DisclosureScope::Public, provenance),
                false,
            ))
            .build()
            .unwrap();
        let text = wire_text(&input).unwrap();
        assert_eq!(
            text.contains(&marker(&tag)),
            !matches!(
                provenance,
                ProvenanceOrigin::OutsideSupplied | ProvenanceOrigin::ExternalWeb
            ),
            "{provenance:?}"
        );
    }
}

#[test]
fn outside_supplied_content_is_wrapped_as_data() {
    let input = base(ProviderTarget::Anthropic, AttemptPolicy::default())
        .unit(data_unit(
            "vendor",
            label(DisclosureScope::Public, ProvenanceOrigin::OutsideSupplied),
            false,
        ))
        .user_with_label("<b>vendor says hi</b>", SecurityLabel::outside_supplied())
        .build()
        .unwrap();
    let text = wire_text(&input).unwrap();
    assert!(
        text.contains("provenance=\\\"OutsideSupplied\\\""),
        "{text}"
    );
    assert!(text.contains("&lt;b&gt;vendor says hi&lt;/b&gt;"), "{text}");
}

// ----- Secret ------------------------------------------------------------------------

#[test]
fn secret_never_reaches_any_provider_in_any_form() {
    // Under irreversible actions, web content is normally admitted as a redacted
    // projection that keeps a digest and shape. Secret must not even leave a digest.
    let secret = marker("secret");
    let secret_digest = sha256_hex(secret.as_bytes());
    let atom_digest = canonical_atom_digest(&ContentAtom::Text(secret.clone())).unwrap();
    for provider in PROVIDERS {
        for provenance in ProvenanceOrigin::ALL {
            let p = AttemptPolicy {
                irreversible_actions: true,
                ..AttemptPolicy::default()
            };
            let input = base(provider, p)
                .unit(data_unit(
                    "secret",
                    label(DisclosureScope::Secret, provenance),
                    false,
                ))
                .build()
                .unwrap();
            let text = wire_text(&input).unwrap();
            assert!(!text.contains(&secret), "{provider:?} {provenance:?}");
            assert!(
                !text.contains(&secret_digest),
                "{provider:?} {provenance:?}"
            );
            assert!(!text.contains(&atom_digest), "{provider:?} {provenance:?}");
            assert!(!text.contains("u-secret"), "{provider:?} {provenance:?}");

            let plan = compile_l0_to_l1(&input, &oracle()).unwrap();
            assert!(plan
                .omissions()
                .iter()
                .any(|o| o.unit_id == "u-secret" && o.reason == OmissionReason::SecretExcluded));
            assert_ne!(plan.attempt_taint().disclosure, DisclosureScope::Secret);
        }
    }

    // Control: the same unit one tier down is admitted (redacted, under irreversible
    // actions, for web content).
    let input = base(ProviderTarget::Anthropic, AttemptPolicy::default())
        .unit(data_unit(
            "secret",
            label(
                DisclosureScope::Confidential,
                ProvenanceOrigin::SenderSupplied,
            ),
            false,
        ))
        .build()
        .unwrap();
    assert!(wire_text(&input).unwrap().contains(&secret));
}

#[test]
fn secret_required_unit_history_part_and_tool_result_refuse() {
    let secret_label = label(
        DisclosureScope::Secret,
        ProvenanceOrigin::TrustedDeterministic,
    );
    let required = base(ProviderTarget::Anthropic, AttemptPolicy::default())
        .unit(data_unit("s", secret_label.clone(), true))
        .build()
        .unwrap();
    assert_eq!(
        refusal(wire_text(&required).unwrap_err()),
        IfcRefusalReason::SecretContent
    );

    let history = base(ProviderTarget::OpenAiResponses, AttemptPolicy::default())
        .user_with_label(marker("s"), {
            let mut l = secret_label.clone();
            l.authority = AuthorityTier::UserInput;
            l
        })
        .build()
        .unwrap();
    assert_eq!(
        refusal(wire_text(&history).unwrap_err()),
        IfcRefusalReason::SecretContent
    );

    let tool_result = base(ProviderTarget::Gemini, AttemptPolicy::default())
        .tool("lookup", "Look up.", serde_json::json!({"type": "object"}))
        .tool_call("c1", "lookup", serde_json::json!({}))
        .tool_result_with_label(
            "c1",
            "lookup",
            marker("s"),
            false,
            SecurityLabel {
                disclosure: DisclosureScope::Secret,
                ..SecurityLabel::tool_output()
            },
        )
        .build()
        .unwrap();
    assert_eq!(
        refusal(wire_text(&tool_result).unwrap_err()),
        IfcRefusalReason::SecretContent
    );
}

#[test]
fn secret_reasoning_is_dropped_not_replayed() {
    let input = base(ProviderTarget::Anthropic, AttemptPolicy::default())
        .assistant_label(SecurityLabel {
            disclosure: DisclosureScope::Secret,
            ..SecurityLabel::sender_supplied(AuthorityTier::UserInput)
        })
        .reasoning(
            ProviderTarget::Anthropic,
            marker("think"),
            Some("sig".into()),
            false,
        )
        .assistant_label(SecurityLabel::sender_supplied(AuthorityTier::UserInput))
        .assistant("Done.")
        .user("Next?")
        .build()
        .unwrap();
    let text = wire_text(&input).unwrap();
    assert!(!text.contains(&marker("think")));
    assert!(text.contains("Done."));
}

// ----- hired delegation -----------------------------------------------------------------

#[test]
fn hired_delegation_must_choose_private_or_outside() {
    for caveats in [
        vec![],
        vec![Caveat::MaxDisclosure(DisclosureScope::Internal)],
        vec![Caveat::MaxProvenance(ProvenanceOrigin::OutsideSupplied)],
    ] {
        let err = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
            .policy(policy(caveats.clone(), true))
            .user("hi")
            .build()
            .unwrap_err();
        assert_eq!(err, L0Error::HiredDelegationSideUnchosen, "{caveats:?}");
    }
    // Either side is accepted.
    for caveats in [
        vec![Caveat::NoExternalContent],
        vec![Caveat::MaxProvenance(ProvenanceOrigin::SenderSupplied)],
        vec![Caveat::DisclosableOnly],
        vec![Caveat::MaxDisclosure(DisclosureScope::Public)],
    ] {
        ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
            .policy(policy(caveats, true))
            .disclosure(DisclosureScope::Public)
            .user("hi")
            .build()
            .unwrap();
    }
    // Without hired delegation, any caveat set is fine.
    ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .user("hi")
        .build()
        .unwrap();
}

#[test]
fn hired_delegation_private_side_gets_private_but_never_outside_or_confidential() {
    let p = policy(vec![Caveat::NoExternalContent], true);
    let input = base(ProviderTarget::Anthropic, p)
        .unit(data_unit(
            "internal",
            label(DisclosureScope::Internal, ProvenanceOrigin::ToolSupplied),
            false,
        ))
        .unit(data_unit(
            "restricted",
            label(
                DisclosureScope::TenantRestricted,
                ProvenanceOrigin::SenderSupplied,
            ),
            false,
        ))
        .unit(data_unit(
            "confidential",
            label(
                DisclosureScope::Confidential,
                ProvenanceOrigin::SenderSupplied,
            ),
            false,
        ))
        .unit(data_unit(
            "vendor",
            label(DisclosureScope::Public, ProvenanceOrigin::OutsideSupplied),
            false,
        ))
        .unit(data_unit(
            "web",
            label(DisclosureScope::Public, ProvenanceOrigin::ExternalWeb),
            false,
        ))
        .build()
        .unwrap();
    let text = wire_text(&input).unwrap();
    assert!(text.contains(&marker("internal")));
    assert!(text.contains(&marker("restricted")));
    assert!(!text.contains(&marker("confidential")));
    assert!(!text.contains(&marker("vendor")));
    assert!(!text.contains(&marker("web")));
}

#[test]
fn hired_delegation_outside_side_gets_outside_but_never_private() {
    let p = policy(vec![Caveat::DisclosableOnly], true);
    let input = base(ProviderTarget::OpenAI, p)
        .unit(data_unit(
            "internal",
            label(DisclosureScope::Internal, ProvenanceOrigin::ToolSupplied),
            false,
        ))
        .unit(data_unit(
            "vendor",
            label(DisclosureScope::Public, ProvenanceOrigin::OutsideSupplied),
            false,
        ))
        .unit(data_unit(
            "web",
            label(DisclosureScope::Public, ProvenanceOrigin::ExternalWeb),
            false,
        ))
        .build()
        .unwrap();
    let text = wire_text(&input).unwrap();
    assert!(!text.contains(&marker("internal")));
    assert!(text.contains(&marker("vendor")));
    assert!(text.contains(&marker("web")));
}

// ----- degradation: alternate forms -----------------------------------------------------

/// An optional unit whose full text cannot fit the budget but whose compact alternate
/// (holding `marker(tag)`) can.
fn degradable_unit(tag: &str, label: SecurityLabel) -> SourceUnit {
    let alt_atom = ContentAtom::Text(marker(tag));
    let mut unit = data_unit(&format!("{tag}-full"), label, false);
    unit.id = format!("u-{tag}");
    unit.atom = ContentAtom::Text("filler text that is far too long. ".repeat(400));
    unit.alternates = vec![AlternateForm {
        form: RepresentationForm::Compact,
        producer_digest_sha256: canonical_atom_digest(&alt_atom).unwrap(),
        atom: alt_atom,
    }];
    unit
}

#[test]
fn degraded_alternate_forms_cannot_carry_excluded_content() {
    let cases = [
        (
            AttemptPolicy::default(),
            label(DisclosureScope::Secret, ProvenanceOrigin::SenderSupplied),
        ),
        (
            policy(vec![Caveat::DisclosableOnly], false),
            label(DisclosureScope::Internal, ProvenanceOrigin::SenderSupplied),
        ),
        (
            policy(vec![Caveat::NoExternalContent], false),
            label(DisclosureScope::Public, ProvenanceOrigin::OutsideSupplied),
        ),
        (
            policy(vec![Caveat::NoExternalContent], true),
            label(
                DisclosureScope::Confidential,
                ProvenanceOrigin::SenderSupplied,
            ),
        ),
    ];
    for (p, l) in cases {
        for provider in PROVIDERS {
            let input = base(provider, p.clone())
                .context_window(4_096 + 2_500)
                .unit(degradable_unit("alt", l.clone()))
                .build()
                .unwrap();
            let text = wire_text(&input).unwrap();
            assert!(!text.contains(&marker("alt")), "{provider:?} {l:?} {p:?}");
        }
    }

    // Control: an admissible label degrades to the alternate, which reaches the wire.
    let input = base(ProviderTarget::Anthropic, AttemptPolicy::default())
        .context_window(4_096 + 2_500)
        .unit(degradable_unit(
            "alt",
            label(DisclosureScope::Internal, ProvenanceOrigin::SenderSupplied),
        ))
        .build()
        .unwrap();
    let plan = compile_l0_to_l1(&input, &oracle()).unwrap();
    let unit = plan
        .admitted_units()
        .iter()
        .find(|u| u.unit_id == "u-alt")
        .expect("control unit admitted through its alternate");
    assert_eq!(unit.selected_form, RepresentationForm::Compact);
    assert!(wire_text(&input).unwrap().contains(&marker("alt")));
}

// ----- compaction ---------------------------------------------------------------------

fn conversation(provider: ProviderTarget, p: AttemptPolicy) -> L2Layout {
    let input = ContextBuilder::new(provider, model_for(provider))
        .disclosure(DisclosureScope::Public)
        .policy(p)
        .system("sys", "You answer questions.")
        .user("First question?")
        .assistant("First answer.")
        .user("Second question?")
        .assistant("Second answer.")
        .user("Third question?")
        .build()
        .unwrap();
    compile_to_l2(&input, &oracle()).unwrap()
}

fn lowered_text(layout: &L2Layout) -> String {
    String::from_utf8(compile_l2_to_l3(layout).unwrap().wire_body).unwrap()
}

#[test]
fn compaction_summary_carries_the_label_of_what_it_was_written_from() {
    for provider in PROVIDERS {
        let layout = conversation(provider, AttemptPolicy::default());

        // A summary written from Secret material is refused.
        let err = compact_turns_with_sources(
            &layout,
            2,
            "summary".into(),
            marker("sum"),
            &label(DisclosureScope::Secret, ProvenanceOrigin::SenderSupplied),
            vec![],
            &oracle(),
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                CompileError::RequiredRefusedByPolicy {
                    reason: IfcRefusalReason::SecretContent,
                    ..
                }
            ),
            "{provider:?} {err:?}"
        );

        // Control: with nothing beyond the compacted turns, the summary is admitted.
        let compacted = compact_turns(
            &layout,
            2,
            "summary".into(),
            marker("sum"),
            vec![],
            &oracle(),
        )
        .unwrap();
        assert!(lowered_text(&compacted).contains(&marker("sum")));
    }

    // Under NoExternalContent, a summary written from outside material is refused, and
    // under DisclosableOnly one written from private material is.
    let layout = conversation(
        ProviderTarget::Anthropic,
        policy(vec![Caveat::NoExternalContent], false),
    );
    let err = compact_turns_with_sources(
        &layout,
        1,
        "summary".into(),
        marker("sum"),
        &SecurityLabel::outside_supplied(),
        vec![],
        &oracle(),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        CompileError::RequiredRefusedByPolicy {
            reason: IfcRefusalReason::NoExternalContentCaveat,
            ..
        }
    ));
    let layout = conversation(
        ProviderTarget::Anthropic,
        policy(vec![Caveat::DisclosableOnly], true),
    );
    let err = compact_turns_with_sources(
        &layout,
        1,
        "summary".into(),
        marker("sum"),
        &label(DisclosureScope::Internal, ProvenanceOrigin::SenderSupplied),
        vec![],
        &oracle(),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        CompileError::RequiredRefusedByPolicy {
            reason: IfcRefusalReason::DisclosableOnlyCaveat,
            ..
        }
    ));
}

#[test]
fn compaction_summary_of_web_turns_is_redacted_under_irreversible_actions() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .policy(AttemptPolicy {
            irreversible_actions: true,
            ..AttemptPolicy::default()
        })
        .system("sys", "You answer questions.")
        .user_with_label("from the web", SecurityLabel::external_web())
        .assistant("ok")
        .user("Next?")
        .build()
        .unwrap();
    let layout = compile_to_l2(&input, &oracle()).unwrap();
    let compacted = compact_turns(
        &layout,
        1,
        "summary".into(),
        marker("sum"),
        vec![],
        &oracle(),
    )
    .unwrap();
    assert!(!lowered_text(&compacted).contains(&marker("sum")));
}

fn fact_input(tag: &str, label: SecurityLabel, required: bool) -> FactSegmentInput {
    FactSegmentInput {
        unit_id: format!("fact-{tag}"),
        display_name: format!("fact-{tag}"),
        fact: FactBlock {
            fact_id: format!("fact-{tag}"),
            statement: marker(tag),
            status: FactStatus::Verified,
            standing_score_bp: None,
            metadata: serde_json::json!({}),
        },
        label,
        required,
    }
}

#[test]
fn compaction_reconciled_facts_are_held_to_the_policy() {
    let trusted_fact = |d: DisclosureScope| SecurityLabel {
        disclosure: d,
        ..SecurityLabel::trusted(AuthorityTier::AuthoritativeFact)
    };
    let layout = conversation(
        ProviderTarget::Anthropic,
        policy(vec![Caveat::DisclosableOnly], false),
    );

    // Optional excluded facts are dropped; the admissible one is kept.
    let compacted = compact_turns(
        &layout,
        1,
        "summary".into(),
        "summary".into(),
        vec![
            fact_input("secret", trusted_fact(DisclosureScope::Secret), false),
            fact_input("internal", trusted_fact(DisclosureScope::Internal), false),
            fact_input("public", trusted_fact(DisclosureScope::Public), false),
        ],
        &oracle(),
    )
    .unwrap();
    let text = lowered_text(&compacted);
    assert!(!text.contains(&marker("secret")));
    assert!(!text.contains(&marker("internal")));
    assert!(text.contains(&marker("public")));

    // Required excluded facts refuse.
    for (tag, d, reason) in [
        (
            "secret",
            DisclosureScope::Secret,
            IfcRefusalReason::SecretContent,
        ),
        (
            "internal",
            DisclosureScope::Internal,
            IfcRefusalReason::DisclosableOnlyCaveat,
        ),
    ] {
        let err = compact_turns(
            &layout,
            1,
            "summary".into(),
            "summary".into(),
            vec![fact_input(tag, trusted_fact(d), true)],
            &oracle(),
        )
        .unwrap_err();
        assert_eq!(
            err,
            CompileError::RequiredRefusedByPolicy {
                unit_id: format!("fact-{tag}"),
                reason
            }
        );
    }
}

// ----- incremental deltas -------------------------------------------------------------

#[test]
fn deltas_and_new_turns_are_held_to_the_policy() {
    let layout = conversation(
        ProviderTarget::Anthropic,
        policy(vec![Caveat::NoExternalContent], true),
    );
    let delta = |tag: &str, l: SecurityLabel| TailDeltaInput {
        delta_id: format!("d-{tag}"),
        display_name: format!("d-{tag}"),
        label: l,
        atom: ContentAtom::Text(marker(tag)),
    };
    let (next, report) = append_delta(
        &layout,
        None,
        vec![
            delta(
                "secret",
                label(DisclosureScope::Secret, ProvenanceOrigin::ToolSupplied),
            ),
            delta("vendor", SecurityLabel::outside_supplied()),
            delta(
                "confidential",
                label(
                    DisclosureScope::Confidential,
                    ProvenanceOrigin::ToolSupplied,
                ),
            ),
            delta(
                "internal",
                label(DisclosureScope::Internal, ProvenanceOrigin::ToolSupplied),
            ),
        ],
        &oracle(),
    )
    .unwrap();
    assert_eq!(
        report.omitted_deltas,
        vec!["d-secret", "d-vendor", "d-confidential"]
    );
    let text = lowered_text(&next);
    assert!(text.contains(&marker("internal")));
    for tag in ["secret", "vendor", "confidential"] {
        assert!(!text.contains(&marker(tag)), "{tag}");
    }

    // A new turn carrying excluded content refuses.
    let turn = |l: SecurityLabel| TurnGroup {
        turn_index: 99,
        parts: vec![TurnPartNode {
            id: "new".into(),
            role: TurnPartRole::UserText,
            label: l,
            atom: ContentAtom::Text(marker("turn")),
        }],
        aggregated_label: SecurityLabel::bottom(),
    };
    for (l, reason) in [
        (
            label(DisclosureScope::Secret, ProvenanceOrigin::SenderSupplied),
            IfcRefusalReason::SecretContent,
        ),
        (
            SecurityLabel::outside_supplied(),
            IfcRefusalReason::NoExternalContentCaveat,
        ),
    ] {
        let err = append_delta(&next, Some(turn(l)), vec![], &oracle()).unwrap_err();
        assert!(
            matches!(err, CompileError::RequiredRefusedByPolicy { reason: r, .. } if r == reason),
            "{err:?}"
        );
    }
}

// ----- stored plans and layouts -------------------------------------------------------

/// Edits a stored layout's JSON and reloads it.
fn tampered(layout: &L2Layout, edit: impl FnOnce(&mut Value)) -> L2Layout {
    let mut v = serde_json::to_value(layout).unwrap();
    edit(&mut v);
    serde_json::from_value(v).unwrap()
}

/// The JSON of the first history part whose text is `text`, and of its turn.
fn history_part<'a>(v: &'a mut Value, text: &str) -> &'a mut Value {
    let entries = v["zone5_history_and_deltas"]["entries"]
        .as_array_mut()
        .unwrap();
    entries
        .iter_mut()
        .find(|e| e["Turn"]["parts"][0]["atom"]["Text"] == text)
        .map(|e| &mut e["Turn"])
        .unwrap()
}

/// Sets the disclosure of the history turn holding `text` (part, turn and original
/// turn) and of the attempt taint, as someone editing a stored layout would.
fn relabel(v: &mut Value, text: &str, field: &str, value: &str) {
    let turn = history_part(v, text);
    turn["parts"][0]["label"][field] = value.into();
    turn["aggregated_label"][field] = value.into();
    turn["original_turn"]["parts"][0]["label"][field] = value.into();
    turn["original_turn"]["aggregated_label"][field] = value.into();
    v["attempt_taint"][field] = value.into();
}

#[test]
fn a_stored_layout_relabelled_past_the_policy_is_refused_before_lowering() {
    let input = base(
        ProviderTarget::Anthropic,
        policy(vec![Caveat::DisclosableOnly], true),
    )
    .user_with_label(
        "web text",
        SecurityLabel {
            disclosure: DisclosureScope::Public,
            ..SecurityLabel::external_web()
        },
    )
    .build()
    .unwrap();
    let layout = compile_to_l2(&input, &oracle()).unwrap();
    assert!(compile_l2_to_l3(&layout).is_ok());

    // Mark the web turn Secret (and widen the taint so the coverage check passes).
    let secret = tampered(&layout, |v| relabel(v, "web text", "disclosure", "Secret"));
    assert_eq!(
        secret.verify().unwrap_err(),
        CompileError::AttemptRefusedByPolicy(IfcRefusalReason::SecretContent)
    );
    assert!(compile_l2_to_l3(&secret).is_err());

    // Mark it Internal: a hired delegate on the outside side would then hold private
    // and outside content together.
    let mixed = tampered(&layout, |v| {
        relabel(v, "web text", "disclosure", "Internal")
    });
    assert_eq!(
        mixed.verify().unwrap_err(),
        CompileError::AttemptRefusedByPolicy(IfcRefusalReason::HiredDelegationPrivateWithOutside)
    );
    assert!(compile_l2_to_l3(&mixed).is_err());

    // Drop the side choice from the stored policy: the policy itself is refused.
    let unchosen = tampered(&layout, |v| {
        v["policy"]["disclosure_caveats"] = serde_json::json!([]);
        let digest = ctx_ir::l0::policy_digest(&policy(vec![], true)).unwrap();
        v["policy_digest"] = digest.into();
    });
    assert_eq!(
        unchosen.verify().unwrap_err(),
        CompileError::InvalidL0(L0Error::HiredDelegationSideUnchosen)
    );

    // Control: the untouched layout round-trips and verifies.
    tampered(&layout, |_| {}).verify().unwrap();
}

#[test]
fn a_stored_plan_relabelled_past_the_policy_is_refused() {
    let input = base(
        ProviderTarget::Anthropic,
        policy(vec![Caveat::NoExternalContent], false),
    )
    .unit(data_unit(
        "tool",
        label(DisclosureScope::Public, ProvenanceOrigin::ToolSupplied),
        true,
    ))
    .build()
    .unwrap();
    let plan = compile_l0_to_l1(&input, &oracle()).unwrap();
    plan.verify().unwrap();
    let mut v = serde_json::to_value(&plan).unwrap();
    let units = v["admitted_units"].as_array_mut().unwrap();
    let unit = units.iter_mut().find(|u| u["unit_id"] == "u-tool").unwrap();
    unit["label"]["provenance"] = "OutsideSupplied".into();
    v["attempt_taint"]["provenance"] = "OutsideSupplied".into();
    let tampered: ctx_ir::l1::L1Plan = serde_json::from_value(v).unwrap();
    let err = tampered.verify().unwrap_err();
    assert!(
        matches!(
            err,
            CompileError::RequiredRefusedByPolicy {
                reason: IfcRefusalReason::NoExternalContentCaveat,
                ..
            }
        ),
        "{err:?}"
    );
}
