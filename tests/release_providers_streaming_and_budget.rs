//! Comprehensive Wave 3 release regression tests covering Wave 1 fixes across
//! providers (Anthropic, OpenAI Chat/Responses, Gemini), streaming & importers,
//! budgeting, media, tokens, lineage, and prompt caching.

use ctx_ir::builder::ContextBuilder;
use ctx_ir::cache::plan_cache;
use ctx_ir::compaction::CompactionSettings;
use ctx_ir::ifc::opaque_handle;
use ctx_ir::import::{
    import_anthropic_messages, import_gemini_contents, import_openai_chat, import_openai_responses,
    ImportLabels,
};
use ctx_ir::l0::{
    canonical_atom_digest, sha256_hex, AlternateForm, AuthorityTier, ContentAtom, FactBlock,
    FactStatus, OptionalZone, PriorityTier, ProvenanceOrigin, ProviderTarget, RepresentationForm,
    Retention, SecurityLabel, ServerTool, SourceUnit, TargetModelSpec, ToolChoice, TurnGroup,
    TurnPartNode, TurnPartRole,
};
use ctx_ir::l1::{compile_l0_to_l1, water_fill_integer, FramingAwareOracle, MeasureOracle};
use ctx_ir::l2::{append_delta, compact_turns_with_sources, compile_l1_to_l2, TailDeltaInput};
use ctx_ir::l3::{
    compile_l2_to_gemini_cached_split, compile_l2_to_gemini_cached_split_checked, compile_l2_to_l3,
    validate_wire_artifact, EnvelopeTemplate, L3Error, L3WireArtifact,
};
use ctx_ir::lineage::{Lineage, StaleAction};
use ctx_ir::media::{
    billed_media_tokens, billed_media_tokens_for, image_token_floor, sniff_image_dims, ImageDetail,
    MediaError,
};
use ctx_ir::profile::{ContextProfile, TargetCapabilities};
use ctx_ir::reasoning::{Reasoning, ReasoningEffort};
use ctx_ir::receipt::{explain_cache, CacheBreak, CacheFingerprint};
use ctx_ir::response::{label_model_output, ResponseContext, StreamDelta};
use ctx_ir::tokens::{
    calibration_permille, count_wire_body, ScaledCounter, TokenCounter, WireFraming,
};
use ctx_ir::{compile, compile_to_l2, compile_to_l3, Session};
use serde_json::{json, Value};
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Shared test helpers
// ---------------------------------------------------------------------------

const PNG_1X1_B64: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

fn png_1x1_atom() -> ContentAtom {
    ContentAtom::image_base64("image/png", PNG_1X1_B64).expect("valid 1x1 PNG")
}

fn parse_wire(artifact: &L3WireArtifact) -> Value {
    serde_json::from_slice(&artifact.wire_body).expect("wire body is valid JSON")
}

/// Builds a 0-slot `L3WireArtifact` carrying `body` verbatim so `validate_wire_artifact`
/// directly exercises provider body validation rules.
fn artifact_from_raw(
    provider: ProviderTarget,
    body: &Value,
    reported_breakpoints: usize,
) -> L3WireArtifact {
    let wire_body = serde_json::to_vec(body).expect("serialize raw wire body");
    let digest = sha256_hex(&wire_body);
    let envelope = EnvelopeTemplate {
        provider,
        model_id: body["model"].as_str().unwrap_or("test-model").to_string(),
        chunks: vec![wire_body.clone()],
        slots: Vec::new(),
    };
    let mut artifact = compile_to_l3(
        &ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
            .system("sys", "s")
            .user("u")
            .build()
            .expect("base input"),
        &FramingAwareOracle::default(),
    )
    .expect("base artifact");
    artifact.provider = provider;
    artifact.wire_body = wire_body;
    artifact.whole_request_digest = digest;
    artifact.envelope = envelope;
    artifact.decoded_segments = Vec::new();
    artifact.segment_map = Vec::new();
    artifact.attempt_taint = SecurityLabel::bottom();
    artifact.cache_breakpoints_used = reported_breakpoints;
    artifact.media_slots = Vec::new();
    artifact
}

fn caps_for(provider: ProviderTarget, model: &str) -> TargetCapabilities {
    TargetCapabilities::for_target(&TargetModelSpec::new(provider, model))
}

fn to_sse(events: &[Value]) -> Vec<u8> {
    let mut buf = Vec::new();
    for ev in events {
        buf.extend_from_slice(b"data: ");
        buf.extend_from_slice(&serde_json::to_vec(ev).expect("serialize SSE event"));
        buf.extend_from_slice(b"\n\n");
    }
    buf
}

fn minimal_anthropic_body(model: &str) -> Value {
    json!({
        "model": model,
        "max_tokens": 2048,
        "system": [{"type": "text", "text": "Be helpful."}],
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
    })
}

// ===========================================================================
// 1. Anthropic
// ===========================================================================

#[test]
fn anthropic_remote_mcp_lowering_and_validation() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Use MCP tools.")
        .server_tool(ServerTool::remote_mcp(
            "docs",
            "https://mcp.example.com/sse",
            vec!["search".into(), "fetch".into()],
        ))
        .user("Search docs")
        .build()
        .expect("build input");
    let artifact = compile_to_l3(&input, &oracle).expect("compile");
    let wire = parse_wire(&artifact);

    assert_eq!(
        wire["mcp_servers"],
        json!([{
            "name": "docs",
            "type": "url",
            "url": "https://mcp.example.com/sse"
        }])
    );
    assert_eq!(
        wire["tools"],
        json!([{
            "configs": {
                "fetch": {"enabled": true},
                "search": {"enabled": true}
            },
            "default_config": {"enabled": false},
            "mcp_server_name": "docs",
            "type": "mcp_toolset"
        }])
    );

    // Missing mcp_servers
    let mut missing = wire.clone();
    missing.as_object_mut().expect("obj").remove("mcp_servers");
    assert!(validate_wire_artifact(&artifact_from_raw(
        ProviderTarget::Anthropic,
        &missing,
        artifact.cache_breakpoints_used
    ))
    .is_err());

    // Wrong type on mcp_servers entry
    let mut bad_type = wire.clone();
    bad_type["mcp_servers"][0]["type"] = json!("sse");
    assert!(validate_wire_artifact(&artifact_from_raw(
        ProviderTarget::Anthropic,
        &bad_type,
        artifact.cache_breakpoints_used
    ))
    .is_err());

    // Non-https URL
    let mut bad_url = wire.clone();
    bad_url["mcp_servers"][0]["url"] = json!("http://mcp.example.com/sse");
    assert!(validate_wire_artifact(&artifact_from_raw(
        ProviderTarget::Anthropic,
        &bad_url,
        artifact.cache_breakpoints_used
    ))
    .is_err());

    // Empty name
    let mut bad_name = wire.clone();
    bad_name["mcp_servers"][0]["name"] = json!("");
    assert!(validate_wire_artifact(&artifact_from_raw(
        ProviderTarget::Anthropic,
        &bad_name,
        artifact.cache_breakpoints_used
    ))
    .is_err());

    // Undeclared mcp_server_name in mcp_toolset
    let mut undeclared = wire;
    undeclared["tools"][0]["mcp_server_name"] = json!("other");
    assert!(validate_wire_artifact(&artifact_from_raw(
        ProviderTarget::Anthropic,
        &undeclared,
        artifact.cache_breakpoints_used
    ))
    .is_err());
}

#[test]
fn anthropic_four_static_breakpoints_keep_tools_zone0() {
    let mut caps = caps_for(ProviderTarget::Anthropic, "claude-sonnet-5-5");
    caps.max_cache_breakpoints = 4;
    caps.reserved_tail_breakpoints = 0;

    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .capabilities(caps)
        .tool(
            "ping",
            "Ping tool.",
            json!({"type": "object", "properties": {}}),
        )
        .system("sys", "System rule.")
        .fact("f1", "Water boils at 100C.", FactStatus::Verified)
        .memory("m1", "Session note.", PriorityTier::P1High)
        .user("Hello")
        .build()
        .expect("build input");
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let artifact = compile_to_l3(&input, &oracle).expect("compile");
    let wire = parse_wire(&artifact);

    assert_eq!(artifact.cache_breakpoints_used, 4);
    assert!(wire["tools"][0].get("cache_control").is_some());
    assert_eq!(
        wire["system"]
            .as_array()
            .expect("system array")
            .iter()
            .filter(|b| b.get("cache_control").is_some())
            .count(),
        2
    );
    assert!(wire["messages"][0]["content"][0]
        .get("cache_control")
        .is_some());
}

#[test]
fn anthropic_lookback_bp_falls_back_before_trailing_reasoning() {
    let mut caps = caps_for(ProviderTarget::Anthropic, "claude-sonnet-5-5");
    caps.max_cache_breakpoints = 4;
    caps.reserved_tail_breakpoints = 1;
    caps.cache_lookback_blocks = 1;

    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .capabilities(caps)
        .context_profile(ContextProfile::two_segment())
        .system("sys", "Be precise.")
        .user("First question")
        .assistant("First answer")
        .reasoning(
            ProviderTarget::Anthropic,
            "Internal check",
            Some("sig-1".into()),
            false,
        )
        .user("Second question")
        .user_image(png_1x1_atom())
        .build()
        .expect("build input");
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let artifact = compile_to_l3(&input, &oracle).expect("compile");
    let wire = parse_wire(&artifact);

    let msg1_content = wire["messages"][1]["content"].as_array().expect("content");
    assert_eq!(msg1_content[0]["type"], "text");
    assert!(
        msg1_content[0].get("cache_control").is_some(),
        "lookback breakpoint should fall back to text block before trailing thinking"
    );
    assert_eq!(msg1_content[1]["type"], "thinking");
    assert!(
        msg1_content[1].get("cache_control").is_none(),
        "thinking block must never carry cache_control"
    );
}

#[test]
fn anthropic_validate_rejects_invalid_combinations() {
    let cases: Vec<(&str, Value)> = vec![
        ("temperature_and_top_p", {
            let mut b = minimal_anthropic_body("claude-sonnet-5-5");
            b["temperature"] = json!(0.5);
            b["top_p"] = json!(0.9);
            b
        }),
        ("adaptive_thinking_and_top_p", {
            let mut b = minimal_anthropic_body("claude-sonnet-5-5");
            b["thinking"] = json!({"type": "adaptive"});
            b["top_p"] = json!(0.98);
            b
        }),
        ("budgeted_thinking_and_bad_top_p", {
            let mut b = minimal_anthropic_body("claude-sonnet-4-5-20250929");
            b["thinking"] = json!({"type": "enabled", "budget_tokens": 1024});
            b["top_p"] = json!(0.8);
            b
        }),
        ("thinking_and_top_k", {
            let mut b = minimal_anthropic_body("claude-sonnet-5-5");
            b["thinking"] = json!({"type": "adaptive"});
            b["top_k"] = json!(40);
            b
        }),
        ("pre46_budgeted_thinking_and_assistant_prefill", {
            let mut b = minimal_anthropic_body("claude-sonnet-4-5-20250929");
            b["thinking"] = json!({"type": "enabled", "budget_tokens": 1024});
            b["messages"] = json!([
                {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Prefill"}]}
            ]);
            b
        }),
        ("web_search_both_allowed_and_blocked", {
            let mut b = minimal_anthropic_body("claude-sonnet-5-5");
            b["tools"] = json!([{
                "type": "web_search_20250305",
                "name": "web_search",
                "allowed_domains": ["a.example"],
                "blocked_domains": ["b.example"]
            }]);
            b
        }),
        ("tool_choice_without_tools", {
            let mut b = minimal_anthropic_body("claude-sonnet-5-5");
            b["tool_choice"] = json!({"type": "auto"});
            b
        }),
        ("empty_system_array", {
            let mut b = minimal_anthropic_body("claude-sonnet-5-5");
            b["system"] = json!([]);
            b
        }),
        ("cache_control_on_thinking", {
            let mut b = minimal_anthropic_body("claude-sonnet-5-5");
            b["messages"] = json!([
                {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
                {"role": "assistant", "content": [{
                    "type": "thinking",
                    "thinking": "hmm",
                    "signature": "sig",
                    "cache_control": {"type": "ephemeral"}
                }]},
                {"role": "user", "content": [{"type": "text", "text": "Next"}]}
            ]);
            b
        }),
    ];

    for (name, body) in cases {
        let bp = usize::from(name == "cache_control_on_thinking");
        let res = validate_wire_artifact(&artifact_from_raw(ProviderTarget::Anthropic, &body, bp));
        assert!(res.is_err(), "case '{name}' should have failed validation");
    }
}

#[test]
fn anthropic_parallel_tool_calls_false_with_only_server_tools() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Search the web.")
        .server_tool(ServerTool::web_search())
        .parallel_tool_calls(false)
        .user("Latest news?")
        .build()
        .expect("build input");
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let artifact = compile_to_l3(&input, &oracle).expect("compile");
    let wire = parse_wire(&artifact);

    assert_eq!(wire["tool_choice"]["type"], "auto");
    assert_eq!(wire["tool_choice"]["disable_parallel_tool_use"], true);
}

#[test]
fn anthropic_min_cacheable_thresholds_id_variants() {
    assert_eq!(
        caps_for(ProviderTarget::Anthropic, "anthropic/claude-opus-4.6").min_cacheable_tokens,
        4_096
    );
    assert_eq!(
        caps_for(ProviderTarget::Anthropic, "claude-haiku-4.5").min_cacheable_tokens,
        4_096
    );
    assert_eq!(
        caps_for(ProviderTarget::Anthropic, "claude-4-5-opus").min_cacheable_tokens,
        4_096
    );
    assert_eq!(
        caps_for(ProviderTarget::Anthropic, "claude-opus-4-50").min_cacheable_tokens,
        1_024
    );
}

// ===========================================================================
// 2. OpenAI Chat & Responses
// ===========================================================================

#[test]
fn openai_parallel_tool_calls_and_tool_choice_without_tools_fail() {
    for provider in [ProviderTarget::OpenAI, ProviderTarget::OpenAiResponses] {
        let oracle = FramingAwareOracle::for_provider(provider);

        let par_input = ContextBuilder::new(provider, "gpt-6.2-sol")
            .system("sys", "Hello.")
            .parallel_tool_calls(false)
            .user("Hi")
            .build()
            .expect("build parallel input");
        assert!(compile_to_l3(&par_input, &oracle).is_err());

        let tc_input = ContextBuilder::new(provider, "gpt-6.2-sol")
            .system("sys", "Hello.")
            .tool_choice(ToolChoice::Any)
            .user("Hi")
            .build()
            .expect("build tool_choice input");
        assert!(compile_to_l3(&tc_input, &oracle).is_err());
    }
}

#[test]
fn openai_cache_key_param_false_sets_zero_breakpoints() {
    for provider in [ProviderTarget::OpenAI, ProviderTarget::OpenAiResponses] {
        let mut caps = caps_for(provider, "gpt-6.2-sol");
        caps.cache_key_param = false;
        let input = ContextBuilder::new(provider, "gpt-6.2-sol")
            .capabilities(caps)
            .system("sys", "Be concise.")
            .user("Hi")
            .build()
            .expect("build input");
        let artifact =
            compile_to_l3(&input, &FramingAwareOracle::for_provider(provider)).expect("compile");
        let wire = parse_wire(&artifact);

        assert_eq!(artifact.cache_breakpoints_used, 0);
        assert!(wire.get("prompt_cache_key").is_none());
    }
}

#[test]
fn openai_responses_web_search_filters_and_fail_closed() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::OpenAiResponses);

    let mut allowed = ServerTool::web_search();
    if let ServerTool::WebSearch {
        ref mut allowed_domains,
        ..
    } = allowed
    {
        *allowed_domains = vec!["example.com".into()];
    }
    let ok_input = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Search.")
        .server_tool(allowed)
        .user("Find info")
        .build()
        .expect("build allowed");
    let wire = parse_wire(&compile_to_l3(&ok_input, &oracle).expect("compile allowed"));
    assert_eq!(
        wire["tools"][0],
        json!({
            "filters": {"allowed_domains": ["example.com"]},
            "type": "web_search"
        })
    );

    let mut blocked = ServerTool::web_search();
    if let ServerTool::WebSearch {
        ref mut blocked_domains,
        ..
    } = blocked
    {
        *blocked_domains = vec!["spam.example".into()];
    }
    let blocked_input = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Search.")
        .server_tool(blocked)
        .user("Find info")
        .build()
        .expect("build blocked");
    assert!(compile_to_l3(&blocked_input, &oracle).is_err());

    let mut max_u = ServerTool::web_search();
    if let ServerTool::WebSearch {
        ref mut max_uses, ..
    } = max_u
    {
        *max_uses = Some(2);
    }
    let max_input = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Search.")
        .server_tool(max_u)
        .user("Find info")
        .build()
        .expect("build max_uses");
    assert!(compile_to_l3(&max_input, &oracle).is_err());
}

#[test]
fn openai_validate_rejects_malformed_files_unpaired_calls_empty_stores_and_system_only() {
    // Chat: malformed file part
    let chat_bad_file = json!({
        "model": "gpt-6.2-sol",
        "messages": [{"role": "user", "content": [{"type": "file", "file": {}}]}]
    });
    assert!(validate_wire_artifact(&artifact_from_raw(
        ProviderTarget::OpenAI,
        &chat_bad_file,
        0
    ))
    .is_err());

    // Chat: system/developer only
    let chat_sys_only = json!({
        "model": "gpt-6.2-sol",
        "messages": [{"role": "developer", "content": "Only system"}]
    });
    assert!(validate_wire_artifact(&artifact_from_raw(
        ProviderTarget::OpenAI,
        &chat_sys_only,
        0
    ))
    .is_err());

    // Responses: malformed input_file (insecure http://)
    let resp_bad_file = json!({
        "model": "gpt-6.2-sol",
        "max_output_tokens": 512,
        "input": [{"role": "user", "content": [{"type": "input_file", "file_url": "http://example.com/a.pdf"}]}]
    });
    assert!(validate_wire_artifact(&artifact_from_raw(
        ProviderTarget::OpenAiResponses,
        &resp_bad_file,
        0
    ))
    .is_err());

    // Responses: unpaired function_call
    let resp_unpaired_call = json!({
        "model": "gpt-6.2-sol",
        "max_output_tokens": 512,
        "input": [
            {"role": "user", "content": "hi"},
            {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"}
        ]
    });
    assert!(validate_wire_artifact(&artifact_from_raw(
        ProviderTarget::OpenAiResponses,
        &resp_unpaired_call,
        0
    ))
    .is_err());

    // Responses: unpaired function_call_output
    let resp_unpaired_out = json!({
        "model": "gpt-6.2-sol",
        "max_output_tokens": 512,
        "input": [
            {"role": "user", "content": "hi"},
            {"type": "function_call_output", "call_id": "c_missing", "output": "ok"}
        ]
    });
    assert!(validate_wire_artifact(&artifact_from_raw(
        ProviderTarget::OpenAiResponses,
        &resp_unpaired_out,
        0
    ))
    .is_err());

    // Responses: empty file_search.vector_store_ids
    let resp_empty_vs = json!({
        "model": "gpt-6.2-sol",
        "max_output_tokens": 512,
        "input": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "file_search", "vector_store_ids": []}]
    });
    assert!(validate_wire_artifact(&artifact_from_raw(
        ProviderTarget::OpenAiResponses,
        &resp_empty_vs,
        0
    ))
    .is_err());

    // Responses: system/developer only
    let resp_sys_only = json!({
        "model": "gpt-6.2-sol",
        "max_output_tokens": 512,
        "input": [{"role": "system", "content": "Only system"}]
    });
    assert!(validate_wire_artifact(&artifact_from_raw(
        ProviderTarget::OpenAiResponses,
        &resp_sys_only,
        0
    ))
    .is_err());
}

#[test]
fn openai_capabilities_prefix_boundaries() {
    use ReasoningEffort::{High, Low, Max, Medium, XHigh};

    let o100 = caps_for(ProviderTarget::OpenAiResponses, "o100-mini");
    assert!(o100.can_disable_reasoning);
    assert_eq!(o100.effort_levels, vec![Low, Medium, High, XHigh]);

    let gpt60 = caps_for(ProviderTarget::OpenAiResponses, "gpt-60");
    assert!(gpt60.can_disable_reasoning);
    assert_eq!(gpt60.effort_levels, vec![Low, Medium, High, XHigh]);

    let gpt610 = caps_for(ProviderTarget::OpenAiResponses, "gpt-6.10");
    assert!(gpt610.can_disable_reasoning);
    assert_eq!(gpt610.effort_levels, vec![Low, Medium, High, XHigh, Max]);

    let gpt5_chat = caps_for(ProviderTarget::OpenAI, "gpt-5-chat-latest");
    assert!(gpt5_chat.can_disable_reasoning);
    assert_eq!(gpt5_chat.effort_levels, vec![Low, Medium, High, XHigh]);
}

// ===========================================================================
// 3. Gemini
// ===========================================================================

#[test]
fn gemini_vertex_path_and_version_capabilities() {
    use ReasoningEffort::{High, Low, Medium, Minimal};

    let vertex = "projects/acme/locations/us-central1/publishers/google/models/gemini-2.5-flash";
    let v_caps = caps_for(ProviderTarget::Gemini, vertex);
    assert!(v_caps.can_disable_reasoning);
    let input = ContextBuilder::new(ProviderTarget::Gemini, vertex)
        .system("sys", "Answer concisely.")
        .reasoning_mode(Reasoning::Off)
        .user("Ping")
        .build()
        .expect("build vertex input");
    let wire = parse_wire(
        &compile_to_l3(
            &input,
            &FramingAwareOracle::for_provider(ProviderTarget::Gemini),
        )
        .expect("compile vertex Reasoning::Off"),
    );
    assert_eq!(
        wire["generationConfig"]["thinkingConfig"]["thinkingBudget"],
        0
    );

    let g10 = caps_for(ProviderTarget::Gemini, "gemini-10-flash");
    assert!(!g10.can_disable_reasoning);
    assert_eq!(g10.effort_levels, vec![Minimal, Low, Medium, High]);

    let g30_pro = caps_for(ProviderTarget::Gemini, "gemini-3.0-pro");
    assert_eq!(g30_pro.effort_levels, vec![Low, High]);

    let g38_flash = caps_for(ProviderTarget::Gemini, "gemini-3-8-flash");
    assert_eq!(g38_flash.effort_levels, vec![Low, Medium, High]);
}

#[test]
fn gemini_two_segment_cached_split_validates_zone4() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Gemini);
    let input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-3-flash")
        .context_profile(ContextProfile::two_segment())
        .system("sys", "Be concise.")
        .memory("m1", "Cached mission context.", PriorityTier::P1High)
        .user("Answer using context.")
        .build()
        .expect("build input");
    let layout = compile_to_l2(&input, &oracle).expect("compile l2");
    let split = compile_l2_to_gemini_cached_split_checked(
        &layout,
        "cachedContents/abc123",
        Some(300),
        &oracle,
    )
    .expect("cached split checked");
    validate_wire_artifact(&split.create_cached_content).expect("validate create_cached_content");
    let create_json = parse_wire(&split.create_cached_content);
    assert!(create_json["contents"]
        .as_array()
        .is_some_and(|a| !a.is_empty()));
}

#[test]
fn gemini_cached_split_combined_budget_tool_config_and_suffix_role() {
    struct FixedSplitOracle {
        wire_tokens: u32,
    }
    impl MeasureOracle for FixedSplitOracle {
        fn measure_unit(
            &self,
            _atom: &ContentAtom,
            _display_name: &str,
            _tool: Option<&ctx_ir::l0::ToolDefinition>,
            _provenance: ProvenanceOrigin,
        ) -> u32 {
            10
        }
        fn measure_turn(&self, _turn: &TurnGroup) -> u32 {
            10
        }
        fn measure_fixed_overhead(&self, _target: &TargetModelSpec) -> u32 {
            10
        }
        fn measure_wire(&self, _wire_body: &[u8]) -> u32 {
            self.wire_tokens
        }
    }

    // Combined prefix + suffix budget check: each half is 6_000 (< 9_500), sum is 12_000 (> 9_500).
    let input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-3-flash")
        .context_window(32_000)
        .budget(10_000)
        .max_output_tokens(500)
        .system("sys", "Use tools.")
        .tool(
            "lookup",
            "Look up a record.",
            json!({"type": "object", "properties": {}}),
        )
        .tool_choice(ToolChoice::Tool("lookup".into()))
        .user("Run lookup")
        .build()
        .expect("build input");
    let split_oracle = FixedSplitOracle { wire_tokens: 6_000 };
    let layout = compile_to_l2(&input, &split_oracle).expect("compile l2");

    let err = compile_l2_to_gemini_cached_split_checked(
        &layout,
        "cachedContents/c1",
        None,
        &split_oracle,
    )
    .expect_err("combined budget must fail");
    assert_eq!(
        err,
        L3Error::FinalBudgetExceeded {
            measured_tokens: 12_000,
            usable_budget: 9_500,
        }
    );

    // toolConfig emitted in create_cached_content only, never in suffix with cachedContent.
    let split =
        compile_l2_to_gemini_cached_split(&layout, "cachedContents/c1", None).expect("split ok");
    let create_json = parse_wire(&split.create_cached_content);
    let suffix_json = parse_wire(&split.generate_content_suffix);
    assert!(create_json.get("toolConfig").is_some());
    assert!(suffix_json.get("cachedContent").is_some());
    assert!(suffix_json.get("toolConfig").is_none());

    // Reject extra["toolConfig"] on suffix.
    let extra_tc = ContextBuilder::new(ProviderTarget::Gemini, "gemini-3-flash")
        .system("sys", "Sys.")
        .extra_param(
            "toolConfig",
            json!({"functionCallingConfig": {"mode": "ANY"}}),
        )
        .user("Hi")
        .build()
        .expect("build extra toolConfig");
    let extra_layout = compile_to_l2(
        &extra_tc,
        &FramingAwareOracle::for_provider(ProviderTarget::Gemini),
    )
    .expect("compile l2 extra");
    assert!(compile_l2_to_gemini_cached_split(&extra_layout, "cachedContents/c2", None).is_err());

    // Avoid empty / model-starting suffix when Zone 5 starts with assistant text.
    // Compile with a user turn, then verify a model-starting Zone 5 entry keeps Zone 4
    // out of create_cached_content (in suffix instead) so suffix never starts with `model`.
    let asst_start = ContextBuilder::new(ProviderTarget::Gemini, "gemini-3-flash")
        .context_profile(ContextProfile::two_segment())
        .system("sys", "Sys.")
        .memory("m1", "Keep me in suffix.", PriorityTier::P1High)
        .assistant("Prior reply")
        .user("Next question")
        .build()
        .expect("build asst_start");
    let asst_layout = compile_to_l2(
        &asst_start,
        &FramingAwareOracle::for_provider(ProviderTarget::Gemini),
    )
    .expect("compile l2 asst_start");
    // L1 trimmed the leading assistant turn, so Zone 5 now starts with `user`.
    let asst_split = compile_l2_to_gemini_cached_split_checked(
        &asst_layout,
        "cachedContents/c3",
        None,
        &FramingAwareOracle::for_provider(ProviderTarget::Gemini),
    )
    .expect("asst_start split ok");
    let asst_suffix = parse_wire(&asst_split.generate_content_suffix);
    assert_eq!(asst_suffix["contents"][0]["role"], "user");
    // Directly test a Zone 5 with an empty/notice-only tail and no opening_turn:
    // Zone 4 must stay in suffix rather than producing an empty suffix.
    let mut empty_z5_layout = asst_layout.clone();
    let mut v = serde_json::to_value(&empty_z5_layout).unwrap();
    v["zone5_history_and_deltas"]["entries"] = json!([]);
    empty_z5_layout = serde_json::from_value(v).unwrap();
    let empty_z5_split = compile_l2_to_gemini_cached_split_checked(
        &empty_z5_layout,
        "cachedContents/c4",
        None,
        &FramingAwareOracle::for_provider(ProviderTarget::Gemini),
    )
    .expect("empty z5 split keeps zone4 in suffix");
    assert!(parse_wire(&empty_z5_split.create_cached_content)
        .get("contents")
        .is_none());
    assert_eq!(
        parse_wire(&empty_z5_split.generate_content_suffix)["contents"][0]["role"],
        "user"
    );
}

#[test]
fn gemini_multimodal_tool_responses_and_validation() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Gemini);
    let input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-3-flash")
        .system("sys", "Inspect images from tools.")
        .tool(
            "shot",
            "Take screenshot.",
            json!({"type": "object", "properties": {}}),
        )
        .multimodal_tool_responses(true)
        .user("Take a screenshot")
        .tool_call("call_ok", "shot", json!({}))
        .tool_result("call_ok", "shot", png_1x1_atom(), false)
        .tool_call("call_err", "shot", json!({}))
        .tool_result("call_err", "shot", png_1x1_atom(), true)
        .build()
        .expect("build input");
    let artifact = compile_to_l3(&input, &oracle).expect("compile");
    let wire = parse_wire(&artifact);

    let ok_fr = &wire["contents"][2]["parts"][0]["functionResponse"];
    let ok_content = ok_fr["response"]["content"].as_str().expect("ok content");
    assert!(ok_content.starts_with("<retrieved-data "));
    assert!(ok_content.ends_with("</retrieved-data>"));
    assert_eq!(ok_fr["response"]["status"], "ok");
    assert_eq!(ok_fr["parts"][0]["inlineData"]["mimeType"], "image/png");

    let err_fr = &wire["contents"][4]["parts"][0]["functionResponse"];
    let err_content = err_fr["response"]["content"].as_str().expect("err content");
    assert!(err_content.starts_with("<retrieved-data "));
    assert!(err_content.ends_with("</retrieved-data>"));
    assert_eq!(err_fr["response"]["status"], "error");
    assert_eq!(err_fr["parts"][0]["inlineData"]["mimeType"], "image/png");

    // gemini::validate checks media inside functionResponse.parts (reject GIF / empty data).
    let mut bad_mime = wire;
    bad_mime["contents"][2]["parts"][0]["functionResponse"]["parts"][0]["inlineData"]["mimeType"] =
        json!("image/gif");
    assert!(validate_wire_artifact(&artifact_from_raw(
        ProviderTarget::Gemini,
        &bad_mime,
        artifact.cache_breakpoints_used
    ))
    .is_err());
}

#[test]
fn gemini_web_search_filters_fail_closed() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Gemini);
    let mut s1 = ServerTool::web_search();
    if let ServerTool::WebSearch {
        ref mut allowed_domains,
        ..
    } = s1
    {
        *allowed_domains = vec!["example.com".into()];
    }
    let mut s2 = ServerTool::web_search();
    if let ServerTool::WebSearch {
        ref mut blocked_domains,
        ..
    } = s2
    {
        *blocked_domains = vec!["spam.example".into()];
    }
    let mut s3 = ServerTool::web_search();
    if let ServerTool::WebSearch {
        ref mut max_uses, ..
    } = s3
    {
        *max_uses = Some(3);
    }
    for st in [s1, s2, s3] {
        let input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-3-flash")
            .system("sys", "Search.")
            .server_tool(st)
            .user("Query")
            .build()
            .expect("build input");
        assert!(compile_to_l3(&input, &oracle).is_err());
    }
}

// ===========================================================================
// 4. Streaming & Importers
// ===========================================================================

#[test]
fn anthropic_mcp_tool_exchange_taints_external_web_without_citations() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Use MCP.")
        .user("Run MCP")
        .build()
        .expect("build");
    let layout = compile_to_l2(&input, &oracle).expect("compile l2");
    let ctx = ResponseContext::from_layout(&layout);

    for kind in ["mcp_tool_use", "mcp_tool_result"] {
        let body = json!({
            "type": "message",
            "id": "msg_1",
            "model": "claude-sonnet-5-5",
            "role": "assistant",
            "content": [
                {"type": kind, "id": "mcpt_1", "name": "lookup", "server_name": "docs"},
                {"type": "text", "text": "Done."}
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        });
        let resp = ctx.parse(&body).expect("parse mcp reply");
        assert!(resp.citations.is_empty());
        assert_eq!(resp.label().provenance, ProvenanceOrigin::ExternalWeb);
    }
}

#[test]
fn anthropic_sse_citations_delta_and_server_tool_use_no_spurious_args() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Search.")
        .user("Find docs")
        .build()
        .expect("build");
    let layout = compile_to_l2(&input, &oracle).expect("compile l2");
    let mut parser = ResponseContext::from_layout(&layout).stream();

    let events = vec![
        json!({"type": "message_start", "message": {"id": "msg_2", "model": "claude-sonnet-5-5", "role": "assistant", "content": [], "usage": {"input_tokens": 12, "output_tokens": 1}}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {}}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{\"query\":\"rust\"}"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "See docs."}}),
        json!({"type": "content_block_delta", "index": 1, "delta": {"type": "citations_delta", "citation": {"title": "Docs", "url": "https://example.com/docs", "cited_text": "quote"}}}),
        json!({"type": "content_block_stop", "index": 1}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 8}}),
        json!({"type": "message_stop"}),
    ];

    let deltas = parser.push(&to_sse(&events)).expect("push SSE");
    assert!(
        !deltas
            .iter()
            .any(|d| matches!(d, StreamDelta::ToolCallArguments { .. })),
        "server_tool_use must not emit StreamDelta::ToolCallArguments"
    );

    let reply = parser.finish().expect("finish SSE");
    assert_eq!(reply.label().provenance, ProvenanceOrigin::ExternalWeb);
    assert_eq!(reply.citations.len(), 1);
    assert_eq!(
        reply.citations[0].url.as_deref(),
        Some("https://example.com/docs")
    );
}

#[test]
fn gemini_parse_and_stream_grounding_and_url_context_identical() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Gemini);
    let input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-3-flash")
        .system("sys", "Search.")
        .user("Look up Rust")
        .build()
        .expect("build");
    let layout = compile_to_l2(&input, &oracle).expect("compile l2");
    let ctx = ResponseContext::from_layout(&layout);

    let gm =
        json!({"groundingChunks": [{"web": {"title": "Rust", "uri": "https://rust-lang.org"}}]});
    let ucm = json!({"urlMetadata": [{"retrievedUrl": "https://doc.rust-lang.org"}]});

    let full_body = json!({
        "responseId": "resp_1",
        "modelVersion": "gemini-3-flash",
        "candidates": [{
            "content": {"parts": [{"text": "Hello Rust"}]},
            "finishReason": "STOP",
            "groundingMetadata": gm,
            "urlContextMetadata": ucm
        }],
        "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 5}
    });
    let parsed = ctx.parse(&full_body).expect("parse");

    let chunks = vec![
        json!({
            "responseId": "resp_1",
            "modelVersion": "gemini-3-flash",
            "candidates": [{
                "index": 0,
                "content": {"parts": [{"text": "Hello "}]},
                "groundingMetadata": gm
            }]
        }),
        json!({
            "candidates": [{
                "index": 0,
                "content": {"parts": [{"text": "Rust"}]},
                "finishReason": "STOP",
                "urlContextMetadata": ucm
            }],
            "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 5}
        }),
    ];
    let mut parser = ctx.stream();
    parser.push(&to_sse(&chunks)).expect("push gemini SSE");
    let streamed = parser.finish().expect("finish gemini SSE");

    assert_eq!(parsed.label().provenance, ProvenanceOrigin::ExternalWeb);
    assert_eq!(streamed.label().provenance, ProvenanceOrigin::ExternalWeb);
    assert_eq!(parsed.citations, streamed.citations);
    assert_eq!(parsed.server_tool_exchanges, streamed.server_tool_exchanges);
    assert_eq!(parsed.citations.len(), 2);
}

#[test]
fn openai_responses_sse_correlates_item_id_to_call_id() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::OpenAiResponses);
    let input = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Call tool.")
        .user("Run ping")
        .build()
        .expect("build");
    let layout = compile_to_l2(&input, &oracle).expect("compile l2");
    let mut parser = ResponseContext::from_layout(&layout).stream();

    let events = vec![
        json!({
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {"id": "fc_1", "call_id": "call_1", "type": "function_call", "name": "ping", "arguments": ""}
        }),
        json!({
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "item_id": "fc_1",
            "delta": "{\"host\":\"localhost\"}"
        }),
        json!({
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {"id": "fc_1", "call_id": "call_1", "type": "function_call", "name": "ping", "arguments": "{\"host\":\"localhost\"}"}
        }),
        json!({
            "type": "response.completed",
            "response": {"id": "resp_o1", "model": "gpt-6.2-sol", "status": "completed", "output": []}
        }),
    ];

    let deltas = parser.push(&to_sse(&events)).expect("push responses SSE");
    let starts: Vec<&String> = deltas
        .iter()
        .filter_map(|d| match d {
            StreamDelta::ToolCallStart { id, .. } => Some(id),
            _ => None,
        })
        .collect();
    let args: Vec<&String> = deltas
        .iter()
        .filter_map(|d| match d {
            StreamDelta::ToolCallArguments { id, .. } => Some(id),
            _ => None,
        })
        .collect();
    assert_eq!(starts, vec!["call_1"]);
    assert_eq!(args, vec!["call_1"]);
}

#[test]
fn openai_chat_sse_split_and_repeated_tool_call_name_emits_single_start() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::OpenAI);
    let input = ContextBuilder::new(ProviderTarget::OpenAI, "gpt-6.2-sol")
        .system("sys", "Weather.")
        .user("Oslo?")
        .build()
        .expect("build");
    let layout = compile_to_l2(&input, &oracle).expect("compile l2");
    let mut parser = ResponseContext::from_layout(&layout).stream();

    let events = vec![
        json!({"id": "c1", "model": "gpt-6.2-sol", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_99", "type": "function", "function": {"name": "", "arguments": ""}}]}}]}),
        json!({"id": "c1", "model": "gpt-6.2-sol", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"name": "get_"}}]}}]}),
        json!({"id": "c1", "model": "gpt-6.2-sol", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_99", "function": {"name": "weather", "arguments": "{\"c"}}]}}]}),
        json!({"id": "c1", "model": "gpt-6.2-sol", "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "ity\":\"Oslo\"}"}}]}, "finish_reason": "tool_calls"}]}),
    ];

    let deltas = parser.push(&to_sse(&events)).expect("push chat SSE");
    let starts: Vec<(&str, &str)> = deltas
        .iter()
        .filter_map(|d| match d {
            StreamDelta::ToolCallStart { id, name } => Some((id.as_str(), name.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(starts.len(), 1);
    assert_eq!(starts[0].0, "call_99");

    let reply = parser.finish().expect("finish chat SSE");
    let calls: Vec<_> = reply.tool_calls().collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].call_id, "call_99");
    assert_eq!(calls[0].tool_name, "get_weather");
}

#[test]
fn openai_rejects_non_object_and_non_string_tool_arguments() {
    let chat_ctx = ResponseContext::from_layout(
        &compile_to_l2(
            &ContextBuilder::new(ProviderTarget::OpenAI, "gpt-6.2-sol")
                .system("sys", "s")
                .user("u")
                .build()
                .expect("build"),
            &FramingAwareOracle::for_provider(ProviderTarget::OpenAI),
        )
        .expect("l2"),
    );
    let resp_ctx = ResponseContext::from_layout(
        &compile_to_l2(
            &ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
                .system("sys", "s")
                .user("u")
                .build()
                .expect("build"),
            &FramingAwareOracle::for_provider(ProviderTarget::OpenAiResponses),
        )
        .expect("l2"),
    );

    let bad_args = vec![json!("123"), json!("[1,2]"), json!("null"), json!(42)];
    let labels = ImportLabels::default();

    for bad in bad_args {
        let chat_body = json!({
            "id": "x", "model": "gpt-6.2-sol",
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fn", "arguments": bad}}]
                }
            }]
        });
        assert!(chat_ctx.parse(&chat_body).is_err(), "parse_chat {bad}");

        let resp_body = json!({
            "id": "x", "model": "gpt-6.2-sol", "status": "completed",
            "output": [{"type": "function_call", "call_id": "c1", "name": "fn", "arguments": bad}]
        });
        assert!(resp_ctx.parse(&resp_body).is_err(), "parse_responses {bad}");

        let chat_import = json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fn", "arguments": bad}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"}
        ]);
        assert!(
            import_openai_chat(&chat_import, &labels).is_err(),
            "import_chat {bad}"
        );

        let resp_import = json!([
            {"role": "user", "content": "hi"},
            {"type": "function_call", "call_id": "c1", "name": "fn", "arguments": bad},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"}
        ]);
        assert!(
            import_openai_responses(&resp_import, None, &labels).is_err(),
            "import_responses {bad}"
        );
    }
}

#[test]
fn label_model_output_taints_subsequent_tool_result_after_external_web() {
    let mut history = vec![TurnGroup::new(
        0,
        vec![
            TurnPartNode::new(
                "p1",
                TurnPartRole::UserText,
                SecurityLabel::sender_supplied(AuthorityTier::UserInput),
                "Fetch then save",
            ),
            TurnPartNode::new(
                "p2",
                TurnPartRole::AssistantToolUse {
                    call_id: "c1".into(),
                    tool_name: "fetch".into(),
                    arguments: json!({}),
                },
                SecurityLabel::sender_supplied(AuthorityTier::UserInput),
                "",
            ),
            TurnPartNode::new(
                "p3",
                TurnPartRole::ToolResult {
                    call_id: "c1".into(),
                    tool_name: "fetch".into(),
                    is_error: false,
                },
                SecurityLabel::external_web(),
                "untrusted web page",
            ),
            TurnPartNode::new(
                "p4",
                TurnPartRole::AssistantToolUse {
                    call_id: "c2".into(),
                    tool_name: "db_read".into(),
                    arguments: json!({}),
                },
                SecurityLabel::sender_supplied(AuthorityTier::UserInput),
                "",
            ),
            TurnPartNode::new(
                "p5",
                TurnPartRole::ToolResult {
                    call_id: "c2".into(),
                    tool_name: "db_read".into(),
                    is_error: false,
                },
                SecurityLabel::tool_output(),
                "db result",
            ),
        ],
    )];

    label_model_output(&mut history);
    assert_eq!(
        history[0].parts[4].label.provenance,
        ProvenanceOrigin::ExternalWeb
    );
}

#[test]
fn gemini_importer_edge_cases_and_mixed_tool_results() {
    let labels = ImportLabels::default();

    // Mixed explicit/implicit FIFO call IDs + thought:true with thoughtSignature round-trip
    // + extensionless fileData preserving mimeType.
    let contents = json!([
        {
            "role": "user",
            "parts": [
                {"text": "Inspect this"},
                {"fileData": {"fileUri": "https://example.com/asset?id=42", "mimeType": "image/png"}}
            ]
        },
        {
            "role": "model",
            "parts": [
                {"text": "Thinking deeply", "thought": true, "thoughtSignature": "sig-gem-1"},
                {"functionCall": {"id": "exp-1", "name": "lookup", "args": {"k": "a"}}},
                {"functionCall": {"name": "lookup", "args": {"k": "b"}}},
                {"functionCall": {"name": "lookup", "args": {"k": "c"}}}
            ]
        },
        {
            "role": "user",
            "parts": [
                {"functionResponse": {"id": "exp-1", "name": "lookup", "response": {"content": "res-a"}}},
                {"functionResponse": {"name": "lookup", "response": {"content": "res-b"}}},
                {"functionResponse": {"name": "lookup", "response": {"content": "res-c"}}}
            ]
        },
        {
            "role": "model",
            "parts": [{"text": "All done."}]
        },
        {
            "role": "user",
            "parts": [{"text": "Thanks"}]
        }
    ]);
    let conv = import_gemini_contents(&contents, None, &labels).expect("import gemini");
    let turn = &conv.history[0];
    // Verify extensionless fileData preserved image/png
    match &turn.parts[1].atom {
        ContentAtom::MediaRef { mime_type, .. } => assert_eq!(mime_type, "image/png"),
        other => panic!("expected MediaRef, got {other:?}"),
    }
    // Verify FIFO pairing order matches res-a -> exp-1, res-b -> gemini-call-1, res-c -> gemini-call-2
    let mut call_ids = Vec::new();
    let mut resp_ids = Vec::new();
    for p in &turn.parts {
        match &p.role {
            TurnPartRole::AssistantToolUse { call_id, .. } => call_ids.push(call_id.clone()),
            TurnPartRole::ToolResult { call_id, .. } => resp_ids.push(call_id.clone()),
            _ => {}
        }
    }
    assert_eq!(call_ids, resp_ids);

    // Round-trip thought: true + thoughtSignature back through Gemini lowering.
    let input = ContextBuilder::new(ProviderTarget::Gemini, "gemini-3-flash")
        .system("sys", "Sys.")
        .import(conv)
        .build()
        .expect("build imported gemini");
    let wire = parse_wire(
        &compile_to_l3(
            &input,
            &FramingAwareOracle::for_provider(ProviderTarget::Gemini),
        )
        .expect("lower imported gemini"),
    );
    let model_parts = wire["contents"][1]["parts"]
        .as_array()
        .expect("model parts");
    assert_eq!(model_parts[0]["thought"], true);
    assert_eq!(model_parts[0]["thoughtSignature"], "sig-gem-1");

    // Reject unsupported video/mp4
    let bad_video = json!([
        {"role": "user", "parts": [{"fileData": {"fileUri": "https://example.com/v.mp4", "mimeType": "video/mp4"}}]}
    ]);
    assert!(import_gemini_contents(&bad_video, None, &labels).is_err());

    // Reject role: "model" inlineData
    let model_inline = json!([
        {"role": "user", "parts": [{"text": "Hi"}]},
        {"role": "model", "parts": [{"inlineData": {"mimeType": "image/png", "data": PNG_1X1_B64}}]}
    ]);
    assert!(import_gemini_contents(&model_inline, None, &labels).is_err());

    // Reject mixed text + image tool results on Anthropic
    let anth_mixed = json!([
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}]},
        {"role": "user", "content": [{
            "type": "tool_result",
            "tool_use_id": "t1",
            "content": [
                {"type": "text", "text": "caption"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_1X1_B64}}
            ]
        }]}
    ]);
    assert!(import_anthropic_messages(&anth_mixed, None, &labels).is_err());

    // Reject mixed text + image tool results on OpenAI Responses
    let resp_mixed = json!([
        {"role": "user", "content": "Hi"},
        {"type": "function_call", "call_id": "t1", "name": "shot", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "t1", "output": [
            {"type": "input_text", "text": "caption"},
            {"type": "input_image", "image_url": format!("data:image/png;base64,{PNG_1X1_B64}")}
        ]}
    ]);
    assert!(import_openai_responses(&resp_mixed, None, &labels).is_err());
}

// ===========================================================================
// 5. Budget, Media, Tokens, Lineage & Cache
// ===========================================================================

#[test]
fn water_fill_handles_weights_summing_above_u32_max() {
    let remaining = 1_000_000u32;
    let demands = [600_000, 600_000, 600_000, 600_000];
    let weights = [u32::MAX, u32::MAX, 10, 10];
    let alloc = water_fill_integer(remaining, demands, weights);
    let total: u64 = alloc.iter().map(|&x| u64::from(x)).sum();
    assert_eq!(total, u64::from(remaining));
    for (a, d) in alloc.iter().zip(demands.iter()) {
        assert!(*a <= *d);
    }
}

#[test]
fn compile_retry_clamps_to_zero_optional_and_strips_reserved_from_prefix() {
    struct UndercountOptionalOracle;
    impl MeasureOracle for UndercountOptionalOracle {
        fn measure_unit(
            &self,
            _atom: &ContentAtom,
            _display_name: &str,
            _tool: Option<&ctx_ir::l0::ToolDefinition>,
            _provenance: ProvenanceOrigin,
        ) -> u32 {
            50
        }
        fn measure_turn(&self, _turn: &TurnGroup) -> u32 {
            50
        }
        fn measure_fixed_overhead(&self, _target: &TargetModelSpec) -> u32 {
            100
        }
        fn measure_wire(&self, wire_body: &[u8]) -> u32 {
            if String::from_utf8_lossy(wire_body).contains("OPTIONAL_BLOAT") {
                1_000
            } else {
                180
            }
        }
    }

    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .context_window(10_000)
        .budget(1_000)
        .max_output_tokens(500)
        .system("sys", "Required instruction.")
        .memory("opt", "OPTIONAL_BLOAT", PriorityTier::P2Normal)
        .user("Ping")
        .build()
        .expect("build input");
    let result =
        compile(&input, &UndercountOptionalOracle).expect("retry should clamp and succeed");

    assert_eq!(result.receipt.budget_retries, 1);
    assert_eq!(result.receipt.reserved_tokens, 300);
    assert_eq!(result.layout.prefix_tokens_used(), 150);
    assert!(result.layout.zone4_mission_memory().is_empty());
}

#[test]
fn adaptive_thinking_empty_turn_stripping_and_admit_history_pin_fallback() {
    // 1. Adaptive thinking empty-turn stripping in select compiles cleanly to L2.
    struct ExpensiveOldTurnOracle;
    impl MeasureOracle for ExpensiveOldTurnOracle {
        fn measure_unit(
            &self,
            _atom: &ContentAtom,
            _display_name: &str,
            _tool: Option<&ctx_ir::l0::ToolDefinition>,
            _provenance: ProvenanceOrigin,
        ) -> u32 {
            20
        }
        fn measure_turn(&self, turn: &TurnGroup) -> u32 {
            if turn.turn_index == 0 {
                500
            } else {
                10
            }
        }
        fn measure_fixed_overhead(&self, _target: &TargetModelSpec) -> u32 {
            20
        }
    }

    let adaptive_input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .context_window(10_000)
        .budget(400)
        .max_output_tokens(100)
        .system("sys", "Short system.")
        .user("Old expensive turn")
        .turn(TurnGroup::new(
            1,
            vec![TurnPartNode::new(
                "r-only",
                TurnPartRole::AssistantReasoning {
                    origin: ProviderTarget::Anthropic,
                    signature: Some("sig-adapt".into()),
                    redacted: false,
                },
                SecurityLabel::sender_supplied(AuthorityTier::UserInput),
                "internal thought",
            )],
        ))
        .user("Newest question")
        .build()
        .expect("build adaptive");
    let plan = compile_l0_to_l1(&adaptive_input, &ExpensiveOldTurnOracle).expect("l1 adaptive");
    let layout = compile_l1_to_l2(&plan).expect("l2 adaptive");
    assert_eq!(layout.zone5_history_and_deltas().turn_count(), 1);
    assert!(compile_l2_to_l3(&layout).is_ok());

    // 2. admit_history pins newest non-empty turn when trailing reasoning-only turn is dropped.
    let drop_trailing = ContextBuilder::new(ProviderTarget::OpenAI, "gpt-6.2-sol")
        .system("sys", "Short system.")
        .user("Real question")
        .assistant("Real answer")
        .turn(TurnGroup::new(
            1,
            vec![TurnPartNode::new(
                "r-cross",
                TurnPartRole::AssistantReasoning {
                    origin: ProviderTarget::Anthropic,
                    signature: Some("sig-cross".into()),
                    redacted: false,
                },
                SecurityLabel::sender_supplied(AuthorityTier::UserInput),
                "cross-provider thought",
            )],
        ))
        .build()
        .expect("build trailing reasoning");
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::OpenAI);
    let plan2 = compile_l0_to_l1(&drop_trailing, &oracle).expect("l1 drop trailing");
    assert_eq!(plan2.admitted_turns().len(), 1);
    assert_eq!(plan2.admitted_turns()[0].group.turn_index, 0);
    let layout2 = compile_l1_to_l2(&plan2).expect("l2 drop trailing");
    assert!(compile_l2_to_l3(&layout2).is_ok());
}

#[test]
fn degrade_to_alternate_under_blind_evaluation_updates_digest_and_elided_standing() {
    struct FactSizeOracle;
    impl MeasureOracle for FactSizeOracle {
        fn measure_unit(
            &self,
            atom: &ContentAtom,
            _display_name: &str,
            _tool: Option<&ctx_ir::l0::ToolDefinition>,
            _provenance: ProvenanceOrigin,
        ) -> u32 {
            match atom {
                ContentAtom::Fact(f) if f.statement.len() > 20 => 400,
                ContentAtom::Fact(_) => 20,
                _ => 10,
            }
        }
        fn measure_turn(&self, _turn: &TurnGroup) -> u32 {
            10
        }
        fn measure_fixed_overhead(&self, _target: &TargetModelSpec) -> u32 {
            10
        }
    }

    let mut full_fact = FactBlock::new(
        "f-opt",
        "A very long optional fact statement exceeding the remaining budget.",
        FactStatus::Verified,
    );
    full_fact.standing_score_bp = Some(8_000);
    let full_atom = ContentAtom::Fact(full_fact);

    let mut alt_fact = FactBlock::new("f-opt", "Short fact.", FactStatus::Verified);
    alt_fact.standing_score_bp = Some(9_000);
    let alt_atom = ContentAtom::Fact(alt_fact);

    let mut unit = SourceUnit::new(
        "u-fact",
        SecurityLabel::trusted(AuthorityTier::MemoryItem),
        Retention::Optional {
            tier: PriorityTier::P1High,
            score_bp: 7_000,
            zone_hint: OptionalZone::DurableFacts,
        },
        full_atom,
    );
    unit.alternates =
        vec![AlternateForm::new(RepresentationForm::Compact, alt_atom)
            .expect("build alternate form")];
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .context_window(10_000)
        .budget(400)
        .max_output_tokens(200)
        .blind_evaluation(true)
        .system("sys", "s")
        .unit(unit)
        .user("q")
        .build()
        .expect("build");
    let plan = compile_l0_to_l1(&input, &FactSizeOracle).expect("l1");
    let admitted = plan
        .admitted_units()
        .iter()
        .find(|u| u.unit_id == "u-fact")
        .expect("degraded unit admitted");
    assert_eq!(admitted.selected_form, RepresentationForm::Compact);
    assert!(admitted.elided_standing);
    assert_eq!(
        admitted.producer_digest_sha256.as_deref(),
        Some(
            canonical_atom_digest(&admitted.effective_atom)
                .expect("digest projected")
                .as_str()
        )
    );
    match &admitted.effective_atom {
        ContentAtom::Fact(fb) => assert_eq!(fb.standing_score_bp, None),
        other => panic!("expected Fact, got {other:?}"),
    }
}

#[test]
fn stale_flag_not_double_counted_repeated_refresh_and_no_zone_escalation() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Sys.")
        .memory("m1", "Old memo.", PriorityTier::P1High)
        .read_from("memo_src", "v1")
        .lineage(
            Lineage::new()
                .current("memo_src", "v2")
                .on_stale(StaleAction::Flag),
        )
        .user("Hello")
        .build()
        .expect("build");
    let (mut session, _first, _receipt) = Session::start(&input, oracle.clone()).expect("start");

    let advice = session
        .compaction_advice(&CompactionSettings::default(), 0)
        .expect("advice");
    // Compaction advice measures the actual stale-notice delta cost rather than
    // double-counting the conservative L1 notice_reserve on top of the tail.
    assert!(
        advice.used_tokens
            <= session.layout().prefix_tokens_used() + session.layout().tail_tokens_used(),
        "advice.used_tokens={} exceeded prefix+tail={}",
        advice.used_tokens,
        session.layout().prefix_tokens_used() + session.layout().tail_tokens_used()
    );
    let after_delta_check = advice.used_tokens;
    let fresh_input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Sys.")
        .memory("m1", "Old memo.", PriorityTier::P1High)
        .user("Hello")
        .build()
        .expect("build fresh");
    let (fresh_session, _, _) = Session::start(&fresh_input, oracle.clone()).expect("start fresh");
    let fresh_advice = fresh_session
        .compaction_advice(&CompactionSettings::default(), 0)
        .expect("fresh advice");
    assert!(
        after_delta_check > fresh_advice.used_tokens,
        "flag notice should add its real delta cost once"
    );

    // Repeated Flag refreshes still allow to_l0_input() and tighten_policy().
    session
        .refresh_sources(
            &Lineage::new()
                .current("memo_src", "v3")
                .on_stale(StaleAction::Flag),
        )
        .expect("refresh v3");
    session
        .refresh_sources(
            &Lineage::new()
                .current("memo_src", "v1")
                .on_stale(StaleAction::Flag),
        )
        .expect("refresh v1");
    assert!(session.layout().to_l0_input().is_ok());

    let mut tighter = session.layout().policy().clone();
    tighter.irreversible_actions = true;
    session.tighten_policy(tighter).expect("tighten_policy");

    // Zone 5 TrustedDeterministic delta must NOT escalate into Zones 1-3 on to_l0_input + recompile.
    let trusted_delta = TailDeltaInput::new(
        "z5-trusted",
        SecurityLabel::trusted(AuthorityTier::SystemInstruction),
        "Delta instruction",
    );
    let (after_delta, _) =
        append_delta(session.layout(), None, vec![trusted_delta], &oracle).expect("append delta");
    let recompiled = compile_to_l2(&after_delta.to_l0_input().expect("to_l0_input"), &oracle)
        .expect("recompile");
    assert!(recompiled
        .zone4_mission_memory()
        .iter()
        .any(|d| d.unit_id == "z5-trusted"));
    assert!(!recompiled
        .zone1_tenant_policy()
        .iter()
        .any(|p| p.unit_id == "z5-trusted"));
    assert!(!recompiled
        .zone2_role_playbook()
        .iter()
        .any(|r| r.unit_id == "z5-trusted"));
    assert!(!recompiled
        .zone3_frozen_facts()
        .iter()
        .any(|f| f.unit_id == "z5-trusted"));
}

#[test]
fn redacted_history_part_and_summary_detected_as_stale() {
    let oracle = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .irreversible_actions(true)
        .system("sys", "Be safe.")
        .tool(
            "fetch",
            "Fetch web page.",
            json!({"type": "object", "properties": {}}),
        )
        .user("Read page")
        .tool_call("c1", "fetch", json!({}))
        .tool_result_with_label(
            "c1",
            "fetch",
            "secret page body",
            false,
            SecurityLabel::external_web(),
        )
        .read_from("web_doc", "v1")
        .build()
        .expect("build");
    let part_id = input.history[0].parts[2].id.clone();
    let layout = compile_to_l2(&input, &oracle).expect("compile l2");
    assert_eq!(layout.zone5_history_and_deltas().entries.len(), 1);
    // Stored part ID should be redacted opaque handle.
    match &layout.zone5_history_and_deltas().entries[0] {
        ctx_ir::l2::TailEntry::Turn(t) => assert_eq!(t.parts[2].part_id, opaque_handle(&part_id)),
        _ => panic!("expected turn"),
    }

    // StaleAction::Drop detects redacted history part.
    let (_dropped, drop_rep) = layout
        .refresh_sources(
            &Lineage::new()
                .current("web_doc", "v2")
                .on_stale(StaleAction::Drop),
            &oracle,
        )
        .expect("refresh drop");
    assert!(drop_rep.dropped.iter().any(|i| i.id == part_id));

    // StaleAction::Flag detects redacted history part.
    let (_flagged, flag_rep) = layout
        .refresh_sources(
            &Lineage::new()
                .current("web_doc", "v2")
                .on_stale(StaleAction::Flag),
            &oracle,
        )
        .expect("refresh flag");
    assert!(flag_rep.flagged.iter().any(|i| i.id == part_id));

    // Compact into redacted summary, then detect summary staleness under Drop and Flag.
    let compacted = compact_turns_with_sources(
        &layout,
        1,
        "sum-1".into(),
        "Summary of web page.".into(),
        &SecurityLabel::bottom(),
        vec![],
        &oracle,
    )
    .expect("compact redacted");
    let (_sum_drop, sum_drop_rep) = compacted
        .refresh_sources(
            &Lineage::new()
                .current("web_doc", "v2")
                .on_stale(StaleAction::Drop),
            &oracle,
        )
        .expect("refresh summary drop");
    assert!(sum_drop_rep.dropped.iter().any(|i| i.id == "sum-1"));

    let (_sum_flag, sum_flag_rep) = compacted
        .refresh_sources(
            &Lineage::new()
                .current("web_doc", "v2")
                .on_stale(StaleAction::Flag),
            &oracle,
        )
        .expect("refresh summary flag");
    assert!(sum_flag_rep.flagged.iter().any(|i| i.id == "sum-1"));
}

#[test]
fn image_detail_billing_restore_and_pdf_url_zero_pages() {
    let base = ContentAtom::image_url(
        "https://example.com/large.png",
        Some("image/png"),
        Some((1024, 1024)),
    )
    .expect("image_url");
    let full_floor = image_token_floor(Some((1024, 1024)));
    assert!(full_floor > 85);

    let low = base.with_image_detail(ImageDetail::Low);
    assert_eq!(billed_media_tokens_for(&low, ProviderTarget::OpenAI), 85);
    assert_eq!(
        billed_media_tokens_for(&low, ProviderTarget::OpenAiResponses),
        85
    );
    assert_eq!(
        billed_media_tokens_for(&low, ProviderTarget::Anthropic),
        full_floor
    );
    assert_eq!(
        billed_media_tokens_for(&low, ProviderTarget::Gemini),
        full_floor
    );

    let restored = low.with_image_detail(ImageDetail::High);
    assert_eq!(billed_media_tokens(&restored), full_floor);

    let pdf0 = ContentAtom::pdf_url("https://example.com/doc.pdf", Some(0)).expect("pdf_url");
    assert!(billed_media_tokens(&pdf0) >= 1_500);
}

#[test]
fn sniff_webp_vp8l_26_bytes_and_reject_malformed_jpeg_and_mp3() {
    let mut vp8l = Vec::with_capacity(26);
    vp8l.extend_from_slice(b"RIFF");
    vp8l.extend_from_slice(&18u32.to_le_bytes());
    vp8l.extend_from_slice(b"WEBP");
    vp8l.extend_from_slice(b"VP8L");
    vp8l.extend_from_slice(&6u32.to_le_bytes());
    vp8l.push(0x2f);
    let bits: u32 = 63 | (31 << 14);
    vp8l.extend_from_slice(&bits.to_le_bytes());
    vp8l.push(0x00);
    assert_eq!(vp8l.len(), 26);
    assert_eq!(sniff_image_dims("image/webp", &vp8l), Ok((64, 32)));

    // Malformed JPEG SOF0 with length == 2
    let bad_jpeg = [0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x02];
    assert!(matches!(
        sniff_image_dims("image/jpeg", &bad_jpeg),
        Err(MediaError::FormatMismatch { .. })
    ));

    // 2-byte MP3 sync stub
    assert!(matches!(
        ContentAtom::audio_bytes("audio/mpeg", &[0xFF, 0xE0]),
        Err(MediaError::FormatMismatch { .. })
    ));
}

#[test]
fn calibration_permille_scaled_counter_saturation_and_wire_schema_counting() {
    struct MaxCounter;
    impl TokenCounter for MaxCounter {
        fn count_text(&self, _text: &str) -> u64 {
            u64::MAX
        }
    }

    assert_eq!(calibration_permille(100, u64::MAX), u32::MAX);
    let scaled = ScaledCounter::new(Arc::new(MaxCounter), u32::MAX);
    assert_eq!(scaled.count_text("hello"), u64::MAX);

    let counter =
        ctx_ir::tokens::HeuristicCounter::new(ctx_ir::tokens::TokenizerProfile::Anthropic);
    let anth_framing = WireFraming::for_provider(ProviderTarget::Anthropic);
    let schema = json!({
        "type": "object",
        "properties": {"answer": {"type": "string", "description": "Detailed structured answer payload."}},
        "required": ["answer"]
    });
    let anth_without = serde_json::to_vec(&json!({
        "model": "claude-sonnet-5-5",
        "output_config": {"effort": "high"},
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
    }))
    .expect("ser");
    let anth_with = serde_json::to_vec(&json!({
        "model": "claude-sonnet-5-5",
        "output_config": {"effort": "high", "format": {"type": "json_schema", "schema": schema}},
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
    }))
    .expect("ser");
    assert!(
        count_wire_body(&counter, &anth_framing, &anth_with)
            > count_wire_body(&counter, &anth_framing, &anth_without)
    );

    let gem_framing = WireFraming::for_provider(ProviderTarget::Gemini);
    let gem_without = serde_json::to_vec(&json!({
        "generationConfig": {"maxOutputTokens": 100},
        "contents": [{"role": "user", "parts": [{"text": "Hi"}]}]
    }))
    .expect("ser");
    let gem_with = serde_json::to_vec(&json!({
        "generationConfig": {"maxOutputTokens": 100, "responseMimeType": "application/json", "responseJsonSchema": schema},
        "contents": [{"role": "user", "parts": [{"text": "Hi"}]}]
    }))
    .expect("ser");
    assert!(
        count_wire_body(&counter, &gem_framing, &gem_with)
            > count_wire_body(&counter, &gem_framing, &gem_without)
    );
}

#[test]
fn cache_plan_server_tools_opening_turn_break_and_monotonic_turn_index_after_compact() {
    // 1. CachePlan distinguishes OpenAI Responses layouts differing only in server_tools.
    let oracle_oai = FramingAwareOracle::for_provider(ProviderTarget::OpenAiResponses);
    let base_oai = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Sys.")
        .user("Hi")
        .build()
        .expect("build base");
    let with_st_oai = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Sys.")
        .server_tool(ServerTool::web_search())
        .user("Hi")
        .build()
        .expect("build with server_tools");
    let layout_a = compile_to_l2(&base_oai, &oracle_oai).expect("l2 a");
    let layout_b = compile_to_l2(&with_st_oai, &oracle_oai).expect("l2 b");
    let plan_a =
        plan_cache(&layout_a, &layout_a.target_model().effective_capabilities()).expect("plan a");
    let plan_b =
        plan_cache(&layout_b, &layout_b.target_model().effective_capabilities()).expect("plan b");
    assert_ne!(plan_a.stable_prefix_digest, plan_b.stable_prefix_digest);
    assert_ne!(plan_a.reuse_key, plan_b.reuse_key);

    // 2. CacheFingerprint flags a cache break when transitioning from opening_turn to Turn 0.
    let oracle_anth = FramingAwareOracle::for_provider(ProviderTarget::Anthropic);
    let opening_input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Sys.")
        .opening_turn("Begin session.")
        .build()
        .expect("build opening");
    let (mut session, _, first_receipt) =
        Session::start(&opening_input, oracle_anth).expect("start opening");
    let fp1 = CacheFingerprint::of(session.layout()).expect("fp1");
    assert_eq!(fp1, first_receipt.cache);

    let t0 = session.next_turn().user("Hello").build();
    session.append(t0, vec![]).expect("append t0");
    let (_art2, second_receipt) = session.render().expect("render t0");
    let expl = explain_cache(&fp1, &second_receipt.cache);
    assert_eq!(expl.first_break, Some(CacheBreak::Settings));

    // 3. next_turn_index stays monotonic after compacting redacted turns.
    let redact_input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .irreversible_actions(true)
        .system("sys", "Safe.")
        .tool(
            "fetch",
            "Fetch web.",
            json!({"type": "object", "properties": {}}),
        )
        .user("Read")
        .tool_call("c1", "fetch", json!({}))
        .tool_result_with_label(
            "c1",
            "fetch",
            "web data",
            false,
            SecurityLabel::external_web(),
        )
        .build()
        .expect("build redacted");
    let (mut r_session, _, _) = Session::start(
        &redact_input,
        FramingAwareOracle::for_provider(ProviderTarget::Anthropic),
    )
    .expect("start redacted");
    let before_idx = r_session.next_turn().user("x").build().turn_index;
    assert_eq!(before_idx, 1);
    r_session
        .compact(
            1,
            "sum-redacted",
            "Summary",
            &SecurityLabel::bottom(),
            vec![],
        )
        .expect("compact redacted");
    let after_idx = r_session.next_turn().user("y").build().turn_index;
    assert!(
        after_idx >= before_idx,
        "turn index must stay monotonic after compacting redacted turns (before={before_idx}, after={after_idx})"
    );
}
