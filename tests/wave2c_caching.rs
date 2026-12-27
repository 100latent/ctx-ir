use ctx_ir::builder::ContextBuilder;
use ctx_ir::l0::{PriorityTier, ProvenanceOrigin, ProviderTarget};
use ctx_ir::profile::{CacheTtl, ContextProfile};
use ctx_ir::receipt::{explain_cache, CacheBreak};
use ctx_ir::{compile, compile_l2_to_gemini_cached_split_checked, FramingAwareOracle};
use serde_json::{json, Value};

fn wire_json(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

#[test]
fn mcp_stable_sorts_zone0_tools_canonically() {
    let build = |names: [&str; 3]| {
        let mut b = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
            .context_profile(ContextProfile::mcp_stable())
            .system("sys", "Use tools.");
        for n in names {
            b = b.tool(n, "desc", json!({"type": "object"}));
        }
        b.user("Go").build().unwrap()
    };
    let a = build(["zeta", "alpha", "mid"]);
    let b = build(["mid", "zeta", "alpha"]);
    let ra = compile(&a, &FramingAwareOracle::for_target(&a.target_model)).unwrap();
    let rb = compile(&b, &FramingAwareOracle::for_target(&b.target_model)).unwrap();
    assert_eq!(
        ra.receipt.frozen_prefix_digest,
        rb.receipt.frozen_prefix_digest
    );
    assert_eq!(
        ra.artifact.whole_request_digest,
        rb.artifact.whole_request_digest
    );
    let binding = wire_json(&ra.artifact.wire_body);
    let names: Vec<&str> = binding["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["alpha", "mid", "zeta"]);
}

#[test]
fn anthropic_1h_ttl_and_openai_24h_retention_and_fingerprint_sensitivity() {
    let ant = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .context_profile(ContextProfile::standard().with_cache_ttl(CacheTtl::Anthropic1h))
        .system("sys", "Hi.")
        .user("Go")
        .build()
        .unwrap();
    let ant_res = compile(&ant, &FramingAwareOracle::for_target(&ant.target_model)).unwrap();
    let ant_text = String::from_utf8(ant_res.artifact.wire_body).unwrap();
    assert!(ant_text.contains("\"cache_control\":{\"ttl\":\"1h\",\"type\":\"ephemeral\"}"));

    let ant_default = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Hi.")
        .user("Go")
        .build()
        .unwrap();
    let ant_def_res = compile(
        &ant_default,
        &FramingAwareOracle::for_target(&ant_default.target_model),
    )
    .unwrap();
    let expl = explain_cache(&ant_def_res.receipt.cache, &ant_res.receipt.cache);
    assert_eq!(expl.first_break, Some(CacheBreak::Settings));

    for provider in [ProviderTarget::OpenAI, ProviderTarget::OpenAiResponses] {
        let oai = ContextBuilder::new(provider, "gpt-6.2-sol")
            .context_profile(ContextProfile::standard().with_cache_ttl(CacheTtl::OpenAi24h))
            .system("sys", "Hi.")
            .user("Go")
            .build()
            .unwrap();
        let oai_res = compile(&oai, &FramingAwareOracle::for_target(&oai.target_model)).unwrap();
        let wire = wire_json(&oai_res.artifact.wire_body);
        assert_eq!(wire["prompt_cache_retention"], "24h");
    }
}

#[test]
fn gemini_two_segment_caches_zone4_and_checked_split_passes() {
    let input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .context_profile(ContextProfile::two_segment())
        .system("sys", "Be precise.")
        .retrieved(
            "doc-1",
            "Large static corpus payload.",
            ProvenanceOrigin::ExternalWeb,
            PriorityTier::P1High,
        )
        .user("Question about doc-1.")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let res = compile(&input, &oracle).unwrap();
    let split = compile_l2_to_gemini_cached_split_checked(
        &res.layout,
        "cachedContents/corp1",
        Some(3600),
        &oracle,
    )
    .unwrap();
    let create_text = String::from_utf8(split.create_cached_content.wire_body).unwrap();
    let suffix_text = String::from_utf8(split.generate_content_suffix.wire_body).unwrap();
    assert!(create_text.contains("Large static corpus payload."));
    assert!(!suffix_text.contains("Large static corpus payload."));
    assert_eq!(
        split.create_cached_content.attempt_taint.provenance,
        ProvenanceOrigin::ExternalWeb
    );
}

#[test]
fn bpe_counter_matches_naive_and_handles_50kb_input() {
    use ctx_ir::tokens::BpeCounter;
    use std::collections::BTreeMap;

    let mut vocab = BTreeMap::new();
    for (rank, pair) in [
        "he", "ll", "lo", "hel", "hell", "hello", " ", "ab", "ba", "aba",
    ]
    .iter()
    .enumerate()
    {
        vocab.insert((*pair).to_string(), rank as u32);
    }
    let counter = BpeCounter::new(vocab);
    assert_eq!(counter.count_tokens("hello"), 1);
    // "ab" (rank 7) merges before "ba" (8) / "aba" (9), leaving ["ab", "ab", "ab"] = 3 tokens.
    assert_eq!(counter.count_tokens("ababab"), 3);
    assert_eq!(counter.count_tokens(""), 0);

    let big = "hello ababab hello world ".repeat(2_050); // > 50 KB
    assert!(big.len() > 50_000);
    let start = std::time::Instant::now();
    let count = counter.count_tokens(&big);
    assert!(count > 0);
    assert!(start.elapsed().as_secs() < 2);
}
