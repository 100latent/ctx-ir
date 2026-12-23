//! The reasoning setting on the wire, by provider and model.

use ctx_ir::{
    builder::ContextBuilder,
    compile,
    l0::{ProviderTarget, TargetModelSpec},
    l1::FramingAwareOracle,
    l3::L3Error,
    reasoning::{Reasoning, ReasoningEffort as Effort},
    CompilePipelineError,
};
use serde_json::{json, Value};

const HEADROOM: u32 = 4_096;

fn builder(provider: ProviderTarget, model: &str) -> ContextBuilder {
    ContextBuilder::new(provider, model)
        .max_output_tokens(HEADROOM)
        .system("sys", "Be precise.")
        .user("hi")
}

fn try_wire(b: ContextBuilder) -> Result<Value, CompilePipelineError> {
    let input = b.build().unwrap();
    let result = compile(&input, &FramingAwareOracle::for_target(&input.target_model))?;
    Ok(serde_json::from_slice(&result.artifact.wire_body).unwrap())
}

fn wire(provider: ProviderTarget, model: &str, reasoning: Reasoning) -> Value {
    try_wire(builder(provider, model).reasoning_mode(reasoning)).unwrap()
}

/// What the request says about reasoning, and its output limit.
fn settings(provider: ProviderTarget, body: &Value) -> (Value, u64) {
    let (value, limit) = match provider {
        ProviderTarget::Anthropic => (
            json!([body["output_config"]["effort"], body["thinking"]]),
            &body["max_tokens"],
        ),
        ProviderTarget::OpenAI => (
            body["reasoning_effort"].clone(),
            &body["max_completion_tokens"],
        ),
        ProviderTarget::OpenAiResponses => (
            body["reasoning"]["effort"].clone(),
            &body["max_output_tokens"],
        ),
        _ => (
            body["generationConfig"]["thinkingConfig"].clone(),
            &body["generationConfig"]["maxOutputTokens"],
        ),
    };
    (value, limit.as_u64().unwrap())
}

#[test]
fn effort_levels_reach_each_provider_and_round_to_what_the_model_takes() {
    use ProviderTarget::*;
    let adaptive = |effort: &str| json!([effort, {"type": "adaptive"}]);
    let budget = |n: u32| json!([null, {"type": "enabled", "budget_tokens": n}]);
    let cases = [
        // (provider, model, asked for, sent, tokens reserved)
        (
            Anthropic,
            "claude-opus-5-6",
            Effort::XHigh,
            adaptive("xhigh"),
            49_152,
        ),
        (
            Anthropic,
            "claude-opus-5-6",
            Effort::Minimal,
            adaptive("low"),
            2_048,
        ),
        (
            Anthropic,
            "claude-opus-4-6",
            Effort::XHigh,
            adaptive("high"),
            24_576,
        ),
        (
            Anthropic,
            "claude-haiku-4-5",
            Effort::Max,
            budget(24_576),
            24_576,
        ),
        (OpenAI, "gpt-6.3-astra", Effort::Max, json!("xhigh"), 49_152),
        (
            OpenAiResponses,
            "gpt-6.3-astra",
            Effort::Max,
            json!("max"),
            65_536,
        ),
        (
            OpenAI,
            "gpt-5-mini",
            Effort::Minimal,
            json!("minimal"),
            1_024,
        ),
        (OpenAI, "o3", Effort::XHigh, json!("high"), 24_576),
        (
            Gemini,
            "gemini-3-flash",
            Effort::Minimal,
            json!({"thinkingLevel": "minimal"}),
            1_024,
        ),
        (
            Gemini,
            "gemini-3.8-flash",
            Effort::Minimal,
            json!({"thinkingLevel": "low"}),
            2_048,
        ),
        (
            Gemini,
            "gemini-2.5-flash",
            Effort::Medium,
            json!({"thinkingBudget": 8_192}),
            8_192,
        ),
    ];
    for (provider, model, asked, sent, reserved) in cases {
        let body = wire(provider, model, Reasoning::Effort(asked));
        let limit = u64::from(HEADROOM + reserved);
        assert_eq!(
            settings(provider, &body),
            (sent, limit),
            "{model} {asked:?}"
        );
    }
}

#[test]
fn off_is_sent_where_supported_and_refused_where_the_model_always_reasons() {
    use ProviderTarget::*;
    for (provider, model, sent) in [
        (
            Anthropic,
            "claude-haiku-5-5",
            json!([null, {"type": "disabled"}]),
        ),
        (
            Anthropic,
            "claude-opus-5",
            json!([null, {"type": "disabled"}]),
        ),
        (
            Anthropic,
            "claude-sonnet-4-6",
            json!([null, {"type": "disabled"}]),
        ),
        (OpenAI, "gpt-5.5", json!("none")),
        (Gemini, "gemini-2.5-flash", json!({"thinkingBudget": 0})),
    ] {
        let body = wire(provider, model, Reasoning::Off);
        assert_eq!(
            settings(provider, &body),
            (sent, u64::from(HEADROOM)),
            "{model}"
        );
    }
    for (provider, model) in [
        (Anthropic, "claude-opus-5-6"),
        (Anthropic, "claude-sonnet-5-5"),
        (Anthropic, "claude-fable-5-2"),
        (OpenAiResponses, "gpt-6.2-sol"),
        (OpenAI, "o3"),
        (Gemini, "gemini-3-pro"),
        (Gemini, "gemini-2.5-pro"),
    ] {
        let err = try_wire(builder(provider, model).reasoning_mode(Reasoning::Off)).unwrap_err();
        assert!(
            matches!(&err, CompilePipelineError::Lower(L3Error::UnsupportedReasoning { model_id, .. })
                if model_id == model),
            "{model}: {err}"
        );
    }
}

#[test]
fn provider_default_and_a_zero_budget_send_nothing() {
    for provider in [
        ProviderTarget::Anthropic,
        ProviderTarget::OpenAI,
        ProviderTarget::OpenAiResponses,
        ProviderTarget::Gemini,
    ] {
        let default = wire(provider, "m", Reasoning::ProviderDefault);
        assert_eq!(default, wire(provider, "m", Reasoning::Budget(0)));
        let nothing = match provider {
            ProviderTarget::Anthropic => json!([null, null]),
            _ => Value::Null,
        };
        assert_eq!(settings(provider, &default), (nothing, u64::from(HEADROOM)));
    }
}

/// Without thinking, Anthropic accepts any temperature.
#[test]
fn temperature_is_allowed_once_thinking_is_off() {
    let b = || builder(ProviderTarget::Anthropic, "claude-haiku-5-5").temperature(0.2);
    assert!(try_wire(b().reasoning_mode(Reasoning::Off)).is_ok());
    assert!(try_wire(b().reasoning_effort(Effort::Low)).is_err());
}

#[test]
fn effort_joins_a_caller_supplied_output_config() {
    let with = |config: Value| {
        let mut input = builder(ProviderTarget::Anthropic, "claude-opus-5-6")
            .reasoning_effort(Effort::Low)
            .build()
            .unwrap();
        input
            .request_params
            .extra
            .insert("output_config".into(), config);
        compile(&input, &FramingAwareOracle::default()).map(|r| r.artifact.wire_body)
    };
    let body = with(json!({"format": {"type": "json_schema"}})).unwrap();
    // One key, not two: a duplicate would silently drop one of them.
    let text = String::from_utf8(body.clone()).unwrap();
    assert_eq!(text.matches("\"output_config\"").count(), 1);
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        body["output_config"],
        json!({"effort": "low", "format": {"type": "json_schema"}})
    );
    assert!(with(json!({"effort": "max"})).is_err());
}

#[test]
fn a_target_stored_with_a_thinking_budget_still_loads() {
    let mut stored =
        serde_json::to_value(TargetModelSpec::new(ProviderTarget::Gemini, "gemini-3-pro")).unwrap();
    assert!(stored.get("reasoning").is_none());
    for (tokens, expected) in [
        (0, Reasoning::ProviderDefault),
        (2_048, Reasoning::Budget(2_048)),
    ] {
        stored["thinking_budget"] = json!(tokens);
        let loaded: TargetModelSpec = serde_json::from_value(stored.clone()).unwrap();
        assert_eq!(loaded.reasoning, expected);
    }
    let mut target = TargetModelSpec::new(ProviderTarget::Gemini, "gemini-3-pro");
    target.reasoning = Reasoning::Effort(Effort::High);
    let json = serde_json::to_string(&target).unwrap();
    assert_eq!(
        serde_json::from_str::<TargetModelSpec>(&json).unwrap(),
        target
    );
}
