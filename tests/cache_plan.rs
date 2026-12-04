//! Tests for target capabilities, context profiles and the cache planner.

use ctx_ir::{
    builder::ContextBuilder,
    cache::{plan_cache, plan_cache_with},
    compile,
    l0::{FactStatus, PriorityTier, ProvenanceOrigin, ProviderTarget, TargetModelSpec},
    l1::FramingAwareOracle,
    profile::{CacheSegment, ContextProfile, TargetCapabilities, ThinkingMode},
    CompilePipelineError,
};
use serde_json::{json, Value};

fn builder(provider: ProviderTarget, model: &str, fact: &str, system: &str) -> ContextBuilder {
    ContextBuilder::new(provider, model)
        .tenant("acme")
        .execution("run-1")
        .org_policy("policy", "Never share card numbers.")
        .system("sys", system)
        .fact("f1", fact, FactStatus::Verified)
        .tool(
            "lookup_invoice",
            "Fetch an invoice.",
            json!({"type": "object", "properties": {"id": {"type": "string"}}}),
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

fn base(provider: ProviderTarget, model: &str) -> ContextBuilder {
    builder(
        provider,
        model,
        "Invoice 42 was issued on 2026-11-02.",
        "You are a billing assistant.",
    )
}

fn wire(b: ContextBuilder) -> (Value, ctx_ir::receipt::CompilationResult) {
    let result = compile(&b.build().unwrap(), &FramingAwareOracle::default()).unwrap();
    let body = serde_json::from_slice(&result.artifact.wire_body).unwrap();
    (body, result)
}

fn cache_controls(v: &Value) -> usize {
    match v {
        Value::Object(m) => {
            usize::from(m.contains_key("cache_control"))
                + m.values().map(cache_controls).sum::<usize>()
        }
        Value::Array(a) => a.iter().map(cache_controls).sum(),
        _ => 0,
    }
}

#[test]
fn capabilities_follow_published_limits() {
    let caps = |p, m: &str| TargetCapabilities::for_target(&TargetModelSpec::new(p, m));
    let sonnet55 = caps(ProviderTarget::Anthropic, "claude-sonnet-5-5");
    assert_eq!(sonnet55.max_cache_breakpoints, 4);
    assert_eq!(sonnet55.static_breakpoints(), 3);
    assert_eq!(sonnet55.min_cacheable_tokens, 512);
    assert_eq!(sonnet55.thinking, ThinkingMode::Adaptive);
    assert_eq!(
        caps(ProviderTarget::Anthropic, "claude-sonnet-5").min_cacheable_tokens,
        1_024
    );
    assert_eq!(
        caps(ProviderTarget::Anthropic, "claude-opus-4-7").min_cacheable_tokens,
        2_048
    );
    assert_eq!(
        caps(ProviderTarget::Anthropic, "claude-haiku-4-5").min_cacheable_tokens,
        4_096
    );
    assert_eq!(
        caps(ProviderTarget::Anthropic, "claude-3-7-sonnet-20250219").thinking,
        ThinkingMode::Budgeted
    );
    let openai = caps(ProviderTarget::OpenAiResponses, "gpt-6.2-sol");
    assert!(openai.cache_key_param);
    assert_eq!(openai.static_breakpoints(), 0);
    assert_eq!(
        caps(ProviderTarget::Gemini, "gemini-2.5-pro").min_cacheable_tokens,
        2_048
    );
    assert_eq!(
        caps(ProviderTarget::Gemini, "gemini-3.5-flash").min_cacheable_tokens,
        4_096
    );
}

#[test]
fn standard_profile_places_the_same_breakpoints_as_before() {
    let (body, result) = wire(base(ProviderTarget::Anthropic, "claude-sonnet-5-5"));
    let plan = &result.receipt.cache_plan;
    assert_eq!(plan.profile, "standard");
    // Facts, instructions and data take the three static slots; tools do not get one.
    let zones: Vec<u8> = plan.static_breakpoints.iter().map(|b| b.zone).collect();
    assert_eq!(zones, vec![2, 3, 4]);
    assert_eq!(cache_controls(&body), 4, "3 static + 1 rolling: {body}");
    assert!(body["tools"][0].get("cache_control").is_none());
    assert_eq!(plan.content_digest, result.layout.frozen_prefix_digest());
}

#[test]
fn two_segment_profile_uses_one_static_breakpoint() {
    let (body, result) = wire(
        base(ProviderTarget::Anthropic, "claude-sonnet-5-5")
            .context_profile(ContextProfile::two_segment()),
    );
    let plan = &result.receipt.cache_plan;
    assert_eq!(plan.profile, "two-segment");
    assert_eq!(plan.static_breakpoints.len(), 1);
    assert_eq!(plan.static_breakpoints[0].zone, 4);
    assert_eq!(cache_controls(&body), 2, "1 static + 1 rolling: {body}");
    assert!(body["system"]
        .as_array()
        .unwrap()
        .iter()
        .all(|b| b.get("cache_control").is_none()));

    // The same layout planned under the standard profile, for comparison.
    let caps = TargetCapabilities::for_target(result.layout.target_model());
    let standard = plan_cache_with(&result.layout, &ContextProfile::standard(), &caps).unwrap();
    assert_eq!(standard.static_breakpoints.len(), 3);
}

#[test]
fn reuse_key_ignores_facts_and_data_but_not_tools_or_instructions() {
    let provider = ProviderTarget::OpenAiResponses;
    let (body, first) = wire(base(provider, "gpt-6.2-sol"));
    let key = first.receipt.cache_plan.reuse_key.clone().unwrap();
    assert_eq!(body["prompt_cache_key"], Value::String(key.clone()));

    let (_, new_fact) = wire(builder(
        provider,
        "gpt-6.2-sol",
        "Invoice 42 was issued on 2026-11-03.",
        "You are a billing assistant.",
    ));
    assert_eq!(
        new_fact.receipt.cache_plan.reuse_key.as_deref(),
        Some(key.as_str())
    );
    assert_ne!(
        new_fact.receipt.cache_plan.content_digest, first.receipt.cache_plan.content_digest,
        "the content digest still tracks every prefix change"
    );

    let (_, new_system) = wire(builder(
        provider,
        "gpt-6.2-sol",
        "Invoice 42 was issued on 2026-11-02.",
        "You are a refunds assistant.",
    ));
    assert_ne!(
        new_system.receipt.cache_plan.reuse_key.as_deref(),
        Some(key.as_str())
    );

    // Anthropic and Gemini take no routing key.
    let (_, anthropic) = wire(base(ProviderTarget::Anthropic, "claude-sonnet-5-5"));
    assert_eq!(anthropic.receipt.cache_plan.reuse_key, None);
}

#[test]
fn short_prompts_are_flagged_below_the_cache_minimum() {
    let (_, result) = wire(
        ContextBuilder::new(ProviderTarget::Anthropic, "claude-haiku-4-5")
            .system("sys", "Be brief.")
            .user("Hi"),
    );
    let plan = &result.receipt.cache_plan;
    assert_eq!(plan.min_cacheable_tokens, 4_096);
    assert!(plan.below_minimum, "{plan:?}");
}

#[test]
fn invalid_profiles_are_rejected() {
    let mut gap = ContextProfile::standard();
    gap.segments.remove(2);
    let mut stable_history = ContextProfile::two_segment();
    stable_history.segments[1].stable = true;
    let mut stable_after_volatile = ContextProfile::standard();
    stable_after_volatile.segments[0].stable = false;
    let mut duplicate_rank = ContextProfile::standard();
    duplicate_rank.segments[3].breakpoint_rank = Some(1);
    for profile in [gap, stable_history, stable_after_volatile, duplicate_rank] {
        assert!(profile.validate().is_err(), "{profile:?}");
        let err = compile(
            &base(ProviderTarget::Anthropic, "claude-sonnet-5-5")
                .context_profile(profile)
                .build()
                .unwrap(),
            &FramingAwareOracle::default(),
        );
        assert!(matches!(err, Err(CompilePipelineError::Compile(_))));
    }
    let custom = ContextProfile {
        name: "tools-only".into(),
        segments: vec![
            CacheSegment {
                name: "tools".into(),
                first_zone: 0,
                last_zone: 0,
                breakpoint_rank: Some(1),
                stable: true,
            },
            CacheSegment {
                name: "rest".into(),
                first_zone: 1,
                last_zone: 4,
                breakpoint_rank: None,
                stable: false,
            },
            CacheSegment {
                name: "history".into(),
                first_zone: 5,
                last_zone: 5,
                breakpoint_rank: None,
                stable: false,
            },
        ],
    };
    assert!(custom.validate().is_ok());
    let (body, _) =
        wire(base(ProviderTarget::Anthropic, "claude-sonnet-5-5").context_profile(custom));
    assert!(body["tools"][0].get("cache_control").is_some());
    assert_eq!(cache_controls(&body), 2);
}

#[test]
fn standard_profile_is_left_out_of_serialized_inputs_and_layouts() {
    let input = base(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .build()
        .unwrap();
    assert!(serde_json::to_value(&input)
        .unwrap()
        .get("context_profile")
        .is_none());
    let result = compile(&input, &FramingAwareOracle::default()).unwrap();
    assert!(serde_json::to_value(&result.layout)
        .unwrap()
        .get("context_profile")
        .is_none());

    let custom = base(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .context_profile(ContextProfile::two_segment())
        .build()
        .unwrap();
    let layout = compile(&custom, &FramingAwareOracle::default())
        .unwrap()
        .layout;
    let json = serde_json::to_string(&layout).unwrap();
    let back: ctx_ir::l2::L2Layout = serde_json::from_str(&json).unwrap();
    assert_eq!(back.context_profile(), &ContextProfile::two_segment());
    let caps = TargetCapabilities::for_target(back.target_model());
    assert_eq!(
        plan_cache(&back, &caps).unwrap().static_breakpoints.len(),
        1
    );
}
