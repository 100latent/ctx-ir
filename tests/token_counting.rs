//! Per-provider token estimates: the oracle's plan should cover the request it lowers
//! to, and escape-heavy tool results should cost what they cost on the wire.

use std::sync::Arc;

use ctx_ir::{
    builder::ContextBuilder,
    compile,
    l0::{FactStatus, PriorityTier, ProvenanceOrigin, ProviderTarget},
    l1::{FramingAwareOracle, MeasureOracle},
    tokens::{calibration_permille, ByteRatioCounter, TokenCounter, WireFraming},
};
use serde_json::json;

const PROVIDERS: [(ProviderTarget, &str); 4] = [
    (ProviderTarget::Anthropic, "claude-opus-5-5"),
    (ProviderTarget::OpenAI, "gpt-5"),
    (ProviderTarget::OpenAiResponses, "gpt-5"),
    (ProviderTarget::Gemini, "gemini-2.5-pro"),
];

/// A JSON tool result full of characters that get escaped into `<retrieved-data>`.
fn noisy_tool_result() -> serde_json::Value {
    let rows: Vec<_> = (0..40)
        .map(|i| {
            json!({
                "id": format!("row-{i}"),
                "html": format!("<td class=\"c{i}\">a &amp; b &lt; {i}</td>"),
                "score": i * 7,
            })
        })
        .collect();
    json!({ "rows": rows })
}

fn agent_turn(provider: ProviderTarget, model: &str) -> ContextBuilder {
    ContextBuilder::new(provider, model)
        .tenant("acme")
        .execution("run-1")
        .context_window(200_000)
        .system(
            "sys",
            "You are a careful research agent. Cite every source.",
        )
        .tool(
            "search",
            "Searches the index and returns matching rows.",
            json!({
                "type": "object",
                "properties": { "q": { "type": "string" }, "limit": { "type": "integer" } },
                "required": ["q"]
            }),
        )
        .fact(
            "f1",
            "The index was rebuilt on 2026-11-30.",
            FactStatus::Verified,
        )
        .memory(
            "m1",
            "The user wants tables, not prose.",
            PriorityTier::P2Normal,
        )
        .retrieved(
            "kb-1",
            "<p>Rows marked &quot;stale&quot; are refreshed nightly & may lag.</p>",
            ProvenanceOrigin::ExternalWeb,
            PriorityTier::P1High,
        )
        .user("Find the rows with the highest score.")
        .tool_call(
            "call_1",
            "search",
            json!({ "q": "score > 100", "limit": 40 }),
        )
        .tool_result("call_1", "search", noisy_tool_result(), false)
}

#[test]
fn per_provider_estimates_cover_the_lowered_request() {
    for (provider, model) in PROVIDERS {
        let input = agent_turn(provider, model).build().unwrap();
        let oracle = FramingAwareOracle::for_target(&input.target_model);
        let result = compile(&input, &oracle).unwrap();
        let r = &result.receipt;
        assert_eq!(r.budget_retries, 0, "{provider:?}");
        assert!(
            r.budget.total_used >= r.measured_wire_tokens,
            "{provider:?}: planned {} < measured {}",
            r.budget.total_used,
            r.measured_wire_tokens
        );
        // ...without being wildly pessimistic.
        assert!(
            r.budget.total_used <= r.measured_wire_tokens * 2,
            "{provider:?}: planned {} vs measured {}",
            r.budget.total_used,
            r.measured_wire_tokens
        );
    }
}

#[test]
fn escape_heavy_tool_results_cost_more_than_bytes_over_four() {
    let input = agent_turn(ProviderTarget::OpenAI, "gpt-5").build().unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let result = compile(&input, &oracle).unwrap();
    let body = &result.artifact.wire_body;
    let old = ByteRatioCounter::default().count_text(&String::from_utf8_lossy(body));
    // The JSON body is mostly short keys, quotes, digits and entities, which real
    // tokenizers split finely; bytes/4 undercounts it.
    assert!(
        u64::from(oracle.measure_wire(body)) > old,
        "{} <= {old}",
        oracle.measure_wire(body)
    );
}

#[test]
fn anthropic_charges_the_tool_use_system_prompt_only_with_tools() {
    let with_tools = agent_turn(ProviderTarget::Anthropic, "claude-opus-5-5")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&with_tools.target_model);
    assert!(oracle.measure_tool_catalog(&with_tools.target_model, 1) >= 300);
    assert_eq!(oracle.measure_tool_catalog(&with_tools.target_model, 0), 0);
    let openai = FramingAwareOracle::for_provider(ProviderTarget::OpenAI);
    assert!(openai.measure_tool_catalog(&with_tools.target_model, 1) < 50);
}

#[test]
fn default_oracle_is_at_least_every_provider_oracle() {
    let input = agent_turn(ProviderTarget::Anthropic, "claude-opus-5-5")
        .build()
        .unwrap();
    let result = compile(&input, &FramingAwareOracle::default()).unwrap();
    let body = &result.artifact.wire_body;
    let conservative = FramingAwareOracle::default().measure_wire(body);
    for (provider, _) in PROVIDERS {
        assert!(conservative >= FramingAwareOracle::for_provider(provider).measure_wire(body));
    }
}

/// An exact tokenizer, or results from a token-count endpoint, plug in as a counter.
#[test]
fn custom_counter_plugs_in() {
    struct OneTokenPerChar;
    impl TokenCounter for OneTokenPerChar {
        fn count_text(&self, text: &str) -> u64 {
            text.chars().count() as u64
        }
        fn name(&self) -> &str {
            "chars"
        }
    }
    let input = agent_turn(ProviderTarget::Gemini, "gemini-2.5-pro")
        .build()
        .unwrap();
    let exact = FramingAwareOracle::with_counter(
        Arc::new(OneTokenPerChar),
        WireFraming::for_provider(ProviderTarget::Gemini),
    );
    let heuristic = FramingAwareOracle::for_target(&input.target_model);
    let result = compile(&input, &exact).unwrap();
    let body = &result.artifact.wire_body;
    assert!(exact.measure_wire(body) > heuristic.measure_wire(body));
    assert!(format!("{exact:?}").contains("chars"));
}

/// The heuristic can be corrected from the input tokens a provider reports.
#[test]
fn calibrate_from_reported_usage() {
    let input = agent_turn(ProviderTarget::Anthropic, "claude-opus-5-5")
        .build()
        .unwrap();
    let base = FramingAwareOracle::for_target(&input.target_model);
    let body = compile(&input, &base).unwrap().artifact.wire_body;
    let estimated = u64::from(base.measure_wire(&body));
    let reported = estimated * 6 / 5; // provider billed 20% more than estimated
    let calibrated = base.scaled(calibration_permille(estimated, reported));
    assert!(u64::from(calibrated.measure_wire(&body)) >= reported);
}
