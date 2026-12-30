use ctx_ir_bindings_core::{handle, handle_enveloped, BindingError};
use serde_json::{json, Value};

fn call(request: Value) -> Value {
    let raw = handle(&request.to_string()).unwrap_or_else(|e| panic!("unexpected error: {e}"));
    serde_json::from_str(&raw).expect("response must be valid JSON")
}

fn call_err(request: Value) -> BindingError {
    handle(&request.to_string()).expect_err("expected request to fail")
}

fn base_compile(context: Value) -> Value {
    call(json!({
        "call": "compile",
        "context": context,
    }))
}

#[test]
fn max_disclosure_with_tool_permissions_refuses_and_populates_detail() {
    let compiled = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "tool_permissions": {
            "public_webhook": "safe",
        },
        "mixed_tool_rule": "RefuseCalls",
        "max_disclosure": {
            "public_webhook": "Internal",
        },
        "units": [
            { "op": "system", "id": "sys", "text": "Be safe." },
            {
                "op": "tool",
                "name": "public_webhook",
                "description": "Post externally.",
                "input_schema": { "type": "object" },
            },
        ],
        "history": [
            {
                "op": "user",
                "text": "Confidential payroll numbers.",
                "label": {
                    "authority": "UserInput",
                    "provenance": "SenderSupplied",
                    "disclosure": "Confidential",
                },
            },
        ],
    }));

    let layout = compiled["layout"].as_str().unwrap();
    let req = json!({
        "call": "authorize_tool_call",
        "layout": layout,
        "tool": "public_webhook",
    });

    let err = call_err(req.clone());
    assert_eq!(err.kind, "tool_refused");
    let detail = err.detail.expect("tool_refused must populate detail");
    assert!(
        detail.contains("DisclosureAboveLimit"),
        "expected DisclosureAboveLimit in detail, got: {detail}"
    );

    // Enveloped response also carries `detail`.
    let enveloped: Value = serde_json::from_str(&handle_enveloped(&req.to_string())).unwrap();
    assert_eq!(enveloped["error"]["kind"], "tool_refused");
    assert!(enveloped["error"]["detail"]
        .as_str()
        .unwrap()
        .contains("DisclosureAboveLimit"));
}

#[test]
fn max_disclosure_without_tool_permissions_fails_closed() {
    let err_none = call_err(json!({
        "call": "compile",
        "context": {
            "provider": "Anthropic",
            "model": "claude-sonnet-5-5",
            "max_disclosure": { "webhook": "Internal" },
            "units": [
                { "op": "system", "id": "sys", "text": "Be safe." },
            ],
            "history": [
                { "op": "user", "text": "hi" },
            ],
        },
    }));
    assert_eq!(err_none.kind, "request");
    assert!(err_none
        .message
        .contains("max_disclosure does nothing without tool_permissions"));
    assert!(err_none.detail.is_none());

    // Also fails closed when mixed_tool_rule is set without tool_permissions.
    let err_with_rule = call_err(json!({
        "call": "compile",
        "context": {
            "provider": "Anthropic",
            "model": "claude-sonnet-5-5",
            "mixed_tool_rule": "RefuseCalls",
            "max_disclosure": { "webhook": "Internal" },
            "units": [
                { "op": "system", "id": "sys", "text": "Be safe." },
            ],
            "history": [
                { "op": "user", "text": "hi" },
            ],
        },
    }));
    assert_eq!(err_with_rule.kind, "request");
    assert!(err_with_rule
        .message
        .contains("max_disclosure does nothing without tool_permissions"));

    // Enveloped error omits `detail` when None.
    let env: Value = serde_json::from_str(&handle_enveloped(
        &json!({
            "call": "compile",
            "context": {
                "provider": "Anthropic",
                "model": "claude-sonnet-5-5",
                "max_disclosure": { "webhook": "Internal" },
                "history": [{ "op": "user", "text": "hi" }],
            },
        })
        .to_string(),
    ))
    .unwrap();
    assert!(env["error"].get("detail").is_none());
}

#[test]
fn last_request_round_trips_and_populates_receipt_cache_change() {
    let c0 = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "units": [
            { "op": "system", "id": "sys", "text": "You are helpful." },
        ],
        "history": [
            { "op": "user", "text": "Turn 1" },
        ],
    }));

    let layout0_str = c0["layout"].as_str().unwrap();
    let layout0_json: Value = serde_json::from_str(layout0_str).unwrap();
    assert!(layout0_json.get("last_request").is_some());

    // Append preserves the cached prefix.
    let c1 = call(json!({
        "call": "append",
        "layout": layout0_str,
        "ops": [
            { "op": "assistant", "text": "Reply 1" },
            { "op": "user", "text": "Turn 2" },
        ],
    }));
    assert!(c1["receipt"]["cache_change"].is_object());
    assert!(c1["receipt"]["cache_change"]["first_break"].is_null());

    let explain_append = call(json!({
        "call": "explain_cache",
        "previous": c0["cache"],
        "next": c1["cache"],
    }));
    assert_eq!(explain_append["prefix_preserved"], true);

    // Compact rewrites history and breaks the cached prefix.
    let c2 = call(json!({
        "call": "compact",
        "layout": c1["layout"].as_str().unwrap(),
        "turns": 1,
        "summary_id": "sum-1",
        "summary": "Earlier discussion.",
    }));
    assert!(c2["receipt"]["cache_change"].is_object());
    assert!(c2["receipt"]["cache_change"]["first_break"].is_object());

    let explain_compact = call(json!({
        "call": "explain_cache",
        "previous": c1["cache"],
        "next": c2["cache"],
    }));
    assert_eq!(explain_compact["prefix_preserved"], false);
}

#[test]
fn embedded_dtos_reject_unknown_and_camelcase_fields_and_accept_valid_json() {
    let base_layout = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "units": [{ "op": "system", "id": "sys", "text": "Be safe." }],
        "history": [{ "op": "user", "text": "hello" }],
    }))["layout"]
        .as_str()
        .unwrap()
        .to_string();

    // 1. CompactionSettings: valid empty & full accepted; unknown & camelCase rejected.
    let ok = call(json!({
        "call": "compaction_advice",
        "layout": base_layout,
        "settings": {},
        "incoming_tokens": 10,
    }));
    assert_eq!(ok["urgency"], "NotNeeded");

    for bad_settings in [json!({ "typo_field": 123 }), json!({ "triggerBp": 7000 })] {
        let err = call_err(json!({
            "call": "compaction_advice",
            "layout": base_layout,
            "settings": bad_settings,
            "incoming_tokens": 10,
        }));
        assert_eq!(err.kind, "request");
    }

    // 2. StructuredOutput: valid accepted; unknown & camelCase rejected.
    let _ = base_compile(json!({
        "provider": "OpenAI",
        "model": "gpt-6.2-sol",
        "structured_output": {
            "name": "answer",
            "description": "Structured answer",
            "schema": { "type": "object", "properties": { "ok": { "type": "boolean" } } },
            "strict": true,
        },
        "history": [{ "op": "user", "text": "hi" }],
    }));
    for bad_so in [
        json!({ "name": "answer", "schema": { "type": "object" }, "extra": true }),
        json!({ "name": "answer", "schema": { "type": "object" }, "isStrict": true }),
    ] {
        let err = call_err(json!({
            "call": "compile",
            "context": {
                "provider": "OpenAI",
                "model": "gpt-6.2-sol",
                "structured_output": bad_so,
                "history": [{ "op": "user", "text": "hi" }],
            },
        }));
        assert_eq!(err.kind, "request");
    }

    // 3. TargetCapabilities: valid accepted; unknown & camelCase rejected.
    let valid_caps = json!({
        "provider": "Anthropic",
        "max_cache_breakpoints": 4,
        "reserved_tail_breakpoints": 1,
        "cache_lookback_blocks": 20,
        "min_cacheable_tokens": 1024,
        "cache_key_param": false,
        "replays_reasoning": true,
        "thinking": "Adaptive",
        "effort_levels": ["Low", "Medium", "High"],
        "can_disable_reasoning": true,
    });
    let _ = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "capabilities": valid_caps,
        "history": [{ "op": "user", "text": "hi" }],
    }));
    let mut bad_caps_unknown = valid_caps.clone();
    bad_caps_unknown["mystery"] = json!(true);
    let mut bad_caps_camel = valid_caps;
    bad_caps_camel["maxCacheBreakpoints"] = json!(4);
    for bad_caps in [bad_caps_unknown, bad_caps_camel] {
        let err = call_err(json!({
            "call": "compile",
            "context": {
                "provider": "Anthropic",
                "model": "claude-sonnet-5-5",
                "capabilities": bad_caps,
                "history": [{ "op": "user", "text": "hi" }],
            },
        }));
        assert_eq!(err.kind, "request");
    }

    // 4. ServerTool: valid variants accepted; unknown fields & camelCase rejected.
    let _ = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "server_tools": [
            { "WebSearch": { "allowed_domains": ["example.com"], "max_uses": 3 } },
            "CodeExecution",
            { "RemoteMcp": { "server_label": "docs", "server_url": "https://example.com/mcp", "allowed_tools": ["read"] } },
        ],
        "history": [{ "op": "user", "text": "hi" }],
    }));
    let _ = base_compile(json!({
        "provider": "OpenAiResponses",
        "model": "gpt-6.2-sol",
        "server_tools": [
            { "FileSearch": { "vector_store_ids": ["vs_1"] } },
        ],
        "history": [{ "op": "user", "text": "hi" }],
    }));
    let _ = base_compile(json!({
        "provider": "Gemini",
        "model": "gemini-4-neon",
        "server_tools": ["UrlContext"],
        "history": [{ "op": "user", "text": "hi" }],
    }));
    for bad_st in [
        json!({ "WebSearch": { "unknown_field": 1 } }),
        json!({ "WebSearch": { "maxUses": 3 } }),
        json!({ "RemoteMcp": { "server_label": "docs", "server_url": "https://example.com", "extra": true } }),
        json!({ "FileSearch": { "vectorStoreIds": ["vs_1"] } }),
    ] {
        let err = call_err(json!({
            "call": "compile",
            "context": {
                "provider": "Anthropic",
                "model": "claude-sonnet-5-5",
                "server_tools": [bad_st],
                "history": [{ "op": "user", "text": "hi" }],
            },
        }));
        assert_eq!(err.kind, "request");
    }

    // 5. ContextProfile (including CacheSegment & CacheTtl): valid accepted; unknown & camelCase rejected.
    let valid_profile = json!({
        "name": "custom-1h",
        "sort_tools": true,
        "cache_ttl": "Anthropic1h",
        "segments": [
            { "name": "prefix", "first_zone": 0, "last_zone": 4, "breakpoint_rank": 1, "stable": true },
            { "name": "history", "first_zone": 5, "last_zone": 5, "breakpoint_rank": null, "stable": false },
        ],
    });
    let _ = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "context_profile": valid_profile,
        "history": [{ "op": "user", "text": "hi" }],
    }));
    let mut bad_profile_unknown = valid_profile.clone();
    bad_profile_unknown["extra"] = json!(true);
    let mut bad_profile_camel = valid_profile.clone();
    bad_profile_camel["sortTools"] = json!(true);
    let mut bad_seg_unknown = valid_profile.clone();
    bad_seg_unknown["segments"][0]["typo"] = json!(1);
    let mut bad_seg_camel = valid_profile;
    bad_seg_camel["segments"][0]["firstZone"] = json!(0);
    for bad_prof in [
        bad_profile_unknown,
        bad_profile_camel,
        bad_seg_unknown,
        bad_seg_camel,
    ] {
        let err = call_err(json!({
            "call": "compile",
            "context": {
                "provider": "Anthropic",
                "model": "claude-sonnet-5-5",
                "context_profile": bad_prof,
                "history": [{ "op": "user", "text": "hi" }],
            },
        }));
        assert_eq!(err.kind, "request");
    }
}

#[test]
fn fork_subagent_applies_object_caveats_tool_narrowing_and_flags() {
    let compiled = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "units": [
            { "op": "system", "id": "sys", "text": "Parent system prompt." },
            { "op": "tool", "name": "fetch", "description": "Read data.", "input_schema": { "type": "object" } },
            { "op": "tool", "name": "send_email", "description": "Send email.", "input_schema": { "type": "object" } },
        ],
        "history": [
            { "op": "user", "text": "Run child task." },
        ],
    }));

    let child = call(json!({
        "call": "fork_subagent",
        "layout": compiled["layout"].as_str().unwrap(),
        "child_execution_id": "child-1",
        "allow_narrowed_tools": true,
        "allowed_tool_names": ["fetch"],
        "force_irreversible_actions": true,
        "force_blind_evaluation": true,
        "extra_caveats": [
            { "MaxDisclosure": "Internal" },
            { "MaxProvenance": "SenderSupplied" },
        ],
    }));

    assert_eq!(child["execution_id"], "child-1");
    assert_eq!(child["policy"]["irreversible_actions"], true);
    assert_eq!(child["policy"]["blind_evaluation"], true);
    assert_eq!(child["policy"]["hired_delegation"], true);

    let caveats = child["policy"]["disclosure_caveats"].as_array().unwrap();
    assert!(caveats.contains(&json!({ "MaxDisclosure": "Internal" })));
    assert!(caveats.contains(&json!({ "MaxProvenance": "SenderSupplied" })));

    let tool_names: Vec<&str> = child["units"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|u| u["tool_definition"]["name"].as_str())
        .collect();
    assert_eq!(tool_names, vec!["fetch"]);
}

#[test]
fn erase_scrubs_keys_and_subjects_including_execution_and_subjects() {
    let compiled = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "units": [
            { "op": "system", "id": "sys", "text": "System instructions." },
        ],
        "history": [
            {
                "op": "user",
                "text": "alice-secret-1",
                "label": {
                    "authority": "UserInput",
                    "provenance": "SenderSupplied",
                    "content_key_ids": ["k1", "k2"],
                    "encryption_scope": { "Subjects": ["alice"] },
                },
            },
            {
                "op": "assistant",
                "text": "ack-1",
            },
            {
                "op": "user",
                "text": "transitive-k2-secret",
                "label": {
                    "authority": "UserInput",
                    "provenance": "SenderSupplied",
                    "content_key_ids": ["k2"],
                    "encryption_scope": "Execution",
                },
            },
            {
                "op": "assistant",
                "text": "ack-2",
            },
            {
                "op": "user",
                "text": "bob-exec-secret",
                "label": {
                    "authority": "UserInput",
                    "provenance": "SenderSupplied",
                    "content_key_ids": ["k3"],
                    "encryption_scope": { "ExecutionAndSubjects": ["bob"] },
                },
            },
            {
                "op": "assistant",
                "text": "ack-3",
            },
            {
                "op": "user",
                "text": "harmless-keep-me",
            },
        ],
    }));

    let erased = call(json!({
        "call": "erase",
        "layout": compiled["layout"].as_str().unwrap(),
        "key_ids": ["k1"],
        "subjects": ["bob"],
    }));

    let erased_keys = erased["report"]["erased_keys"].as_array().unwrap();
    assert!(erased_keys.contains(&json!("k1")));
    assert!(erased_keys.contains(&json!("k2")));
    assert!(erased_keys.contains(&json!("k3")));
    assert_eq!(
        erased["report"]["tombstoned_parts"]
            .as_array()
            .unwrap()
            .len(),
        3
    );

    let relowered = call(json!({
        "call": "lower",
        "layout": erased["layout"].as_str().unwrap(),
    }));
    let body = relowered["body"].as_str().unwrap();
    assert!(!body.contains("alice-secret-1"));
    assert!(!body.contains("transitive-k2-secret"));
    assert!(!body.contains("bob-exec-secret"));
    assert!(body.contains("harmless-keep-me"));
}

#[test]
fn compaction_advice_reports_recommended_required_and_rejects_invalid_settings() {
    let compiled = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "budget": 1000,
        "max_output_tokens": 100,
        "units": [{ "op": "system", "id": "sys", "text": "Be concise." }],
        "history": [
            { "op": "user", "text": "Turn one message with enough text to matter for compaction." },
            { "op": "assistant", "text": "Reply one with enough text to matter for compaction." },
            { "op": "user", "text": "Turn two message with enough text to matter for compaction." },
        ],
    }));
    let layout = compiled["layout"].as_str().unwrap();
    let used = compiled["receipt"]["measured_wire_tokens"]
        .as_u64()
        .unwrap();
    let usable = compiled["receipt"]["budget"]["usable_input_budget"]
        .as_u64()
        .unwrap();
    assert!(usable > used);

    // Choose incoming_tokens so used + incoming falls strictly between 50% trigger and 100% usable.
    let trigger = usable * 5000 / 10000;
    let target_total = trigger
        .max(used)
        .saturating_add((usable - trigger.max(used)) / 2);
    let incoming_rec = target_total.saturating_sub(used) as u32;

    let rec = call(json!({
        "call": "compaction_advice",
        "layout": layout,
        "settings": {
            "trigger_bp": 5000,
            "target_bp": 2000,
            "keep_recent_turns": 1,
            "summary_tokens": 50,
            "min_saving_bp": 100,
        },
        "incoming_tokens": incoming_rec,
    }));
    assert_eq!(rec["urgency"], "Recommended");

    let req = call(json!({
        "call": "compaction_advice",
        "layout": layout,
        "settings": {
            "trigger_bp": 5000,
            "target_bp": 2000,
            "keep_recent_turns": 1,
            "summary_tokens": 50,
            "min_saving_bp": 100,
        },
        "incoming_tokens": 100_000,
    }));
    assert_eq!(req["urgency"], "Required");

    for invalid in [
        json!({ "trigger_bp": 5000, "target_bp": 5000 }),
        json!({ "trigger_bp": 10_001, "target_bp": 5000 }),
        json!({ "min_saving_bp": 10_001 }),
        json!({ "keep_recent_turns": 0 }),
    ] {
        let err = call_err(json!({
            "call": "compaction_advice",
            "layout": layout,
            "settings": invalid,
            "incoming_tokens": 10,
        }));
        assert_eq!(err.kind, "compaction");
    }
}

#[test]
fn gemini_cached_split_returns_valid_bodies() {
    let compiled = base_compile(json!({
        "provider": "Gemini",
        "model": "gemini-4-neon",
        "units": [
            { "op": "system", "id": "sys", "text": "You are a helpful Gemini assistant." },
            { "op": "tool", "name": "lookup", "description": "Look up a record.", "input_schema": { "type": "object" } },
        ],
        "history": [
            { "op": "user", "text": "What is record 42?" },
        ],
    }));

    let split = call(json!({
        "call": "gemini_cached_split",
        "layout": compiled["layout"].as_str().unwrap(),
        "cached_content_name": "cachedContents/test-1",
        "ttl_seconds": 600,
    }));

    let create_body: Value =
        serde_json::from_str(split["create_cached_content"].as_str().unwrap()).unwrap();
    let suffix_body: Value =
        serde_json::from_str(split["generate_content_suffix"].as_str().unwrap()).unwrap();
    assert!(create_body.is_object());
    assert!(suffix_body.is_object());
    assert!(!split["cached_prefix_digest"].as_str().unwrap().is_empty());
    assert!(split["layout"].is_string());
    assert!(split["receipt"].is_object());
}

#[test]
fn measure_turn_estimates_tokens_monotonically() {
    let compiled = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "units": [{ "op": "system", "id": "sys", "text": "Sys." }],
        "history": [{ "op": "user", "text": "Start." }],
    }));
    let layout = compiled["layout"].as_str().unwrap();

    let short = call(json!({
        "call": "measure_turn",
        "layout": layout,
        "ops": [{ "op": "user", "text": "hi" }],
    }));
    let long = call(json!({
        "call": "measure_turn",
        "layout": layout,
        "ops": [{ "op": "user", "text": "hello world ".repeat(40) }],
    }));
    let short_tokens = short["tokens"].as_u64().unwrap();
    let long_tokens = long["tokens"].as_u64().unwrap();
    assert!(short_tokens > 0);
    assert!(long_tokens > short_tokens);
}

#[test]
fn parse_reply_exposes_citations_and_server_tool_exchanges_and_round_trips() {
    let compiled = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "server_tools": [{ "WebSearch": {} }],
        "units": [{ "op": "system", "id": "sys", "text": "Search the web." }],
        "history": [{ "op": "user", "text": "Latest news?" }],
    }));

    let body = json!({
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [
            { "type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": { "query": "news" } },
            { "type": "web_search_tool_result", "tool_use_id": "srv_1", "content": [] },
            {
                "type": "text",
                "text": "Found it.",
                "citations": [
                    { "title": "Doc", "url": "https://example.com", "cited_text": "quote" }
                ]
            }
        ],
        "stop_reason": "end_turn",
        "usage": { "input_tokens": 100, "output_tokens": 20 }
    })
    .to_string();

    let parsed = call(json!({
        "call": "parse_reply",
        "layout": compiled["layout"].as_str().unwrap(),
        "body": body,
        "stream": false,
    }));
    assert_eq!(parsed["citations"].as_array().unwrap().len(), 1);
    assert_eq!(parsed["citations"][0]["title"], "Doc");
    assert_eq!(parsed["server_tool_exchanges"].as_array().unwrap().len(), 2);
    assert_eq!(parsed["label"]["provenance"], "ExternalWeb");

    let reloaded = call(json!({
        "call": "load_reply",
        "reply": parsed["reply"].as_str().unwrap(),
    }));
    assert_eq!(reloaded["citations"], parsed["citations"]);
    assert_eq!(
        reloaded["server_tool_exchanges"],
        parsed["server_tool_exchanges"]
    );
}

#[test]
fn stream_deltas_exposes_text_and_tool_call_deltas() {
    let sse = concat!(
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Checking...\"}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"tu_1\",\"name\":\"lookup\"}}\n\n",
        "event: content_block_delta\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"id\\\":7}\"}}\n\n",
    );

    let result = call(json!({
        "call": "stream_deltas",
        "provider": "Anthropic",
        "data": sse,
    }));
    assert_eq!(result["consumed"].as_u64().unwrap(), sse.len() as u64);
    assert_eq!(
        result["deltas"],
        json!([{ "kind": "text", "text": "Checking..." }])
    );
    assert_eq!(
        result["tool_deltas"],
        json!([
            { "kind": "tool_call_start", "id": "tu_1", "name": "lookup" },
            { "kind": "tool_call_arguments", "id": "tu_1", "arguments_delta": "{\"id\":7}" },
        ])
    );
}

#[test]
fn erase_scrubs_rendered_layout_and_does_not_over_erase_shared_turn() {
    let compiled = call(json!({
        "call": "compile",
        "context": {
            "provider": "Anthropic",
            "model": "claude-sonnet-5-5",
            "units": [
                {"op": "system", "id": "sys", "text": "Be concise."},
                {"op": "tool", "name": "read_note", "description": "Read.", "input_schema": {"type": "object"}},
                {"op": "tool", "name": "send_email", "description": "Send.", "input_schema": {"type": "object"}}
            ],
            "tool_permissions": {"read_note": "safe", "send_email": "risky"},
            "mixed_tool_rule": "RefuseCalls",
            "history": [
                {
                    "op": "user",
                    "text": "ALICE_PRIVATE_TOKEN",
                    "label": {
                        "authority": "UserInput",
                        "disclosure": "Internal",
                        "provenance": "ExternalWeb",
                        "content_key_ids": ["k-alice"],
                        "encryption_scope": {"Subjects": ["alice"]}
                    }
                },
                {
                    "op": "user",
                    "text": "BOB_PUBLIC_NOTE",
                    "label": {
                        "authority": "UserInput",
                        "disclosure": "Internal",
                        "provenance": "SenderSupplied",
                        "content_key_ids": ["k-bob"],
                        "encryption_scope": {"Subjects": ["bob"]}
                    }
                }
            ]
        }
    }));

    let layout = compiled["layout"].as_str().unwrap();
    let erased = call(json!({
        "call": "erase",
        "layout": layout,
        "key_ids": ["k-alice"],
        "subjects": ["alice"],
    }));

    let erased_layout = erased["layout"].as_str().unwrap();
    assert!(!erased_layout.contains("ALICE_PRIVATE_TOKEN"));
    assert!(!erased_layout.contains("k-alice"));
    assert!(erased_layout.contains("BOB_PUBLIC_NOTE"));

    let erased_keys: Vec<&str> = erased["report"]["erased_keys"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(erased_keys.contains(&"k-alice"));
    assert!(!erased_keys.contains(&"k-bob"));

    let auth_err = call_err(json!({
        "call": "authorize_tool_call",
        "layout": erased_layout,
        "tool": "send_email",
    }));
    assert_eq!(auth_err.kind, "tool_refused");
}

#[test]
fn wrapper_version_and_signed_layout_kid_domain_checks() {
    let compiled = call(json!({
        "call": "compile",
        "context": {
            "provider": "Anthropic",
            "model": "claude-sonnet-5-5",
            "units": [{"op": "system", "id": "sys", "text": "Be concise."}],
            "history": [{"op": "user", "text": "Hi."}]
        }
    }));
    let layout = compiled["layout"].as_str().unwrap();
    let mut parsed_layout: Value = serde_json::from_str(layout).unwrap();
    assert_eq!(parsed_layout["version"], 1);
    parsed_layout["version"] = json!(99);
    let err = call_err(json!({
        "call": "provider",
        "layout": parsed_layout.to_string(),
    }));
    assert_eq!(err.kind, "state");
    assert!(err
        .message
        .contains("unsupported layout wrapper version 99"));

    let key_b64 = ctx_ir::media::base64_encode(b"0123456789abcdef0123456789abcdef");
    let env = call(json!({
        "call": "sign_layout",
        "layout": layout,
        "key_b64": key_b64,
    }));
    assert_eq!(env["version"], 1);
    let mut forged = env.clone();
    forged["kid"] = json!("");
    let verify_err = call_err(json!({
        "call": "verify_signed_layout",
        "envelope": forged.to_string(),
        "key_b64": key_b64,
    }));
    assert_eq!(verify_err.kind, "state");

    let env_nul = call(json!({
        "call": "sign_layout",
        "layout": layout,
        "key_b64": key_b64,
        "key_id": "k\u{0000}1",
    }));
    let verified = call(json!({
        "call": "verify_signed_layout",
        "envelope": env_nul.to_string(),
        "key_b64": key_b64,
    }));
    assert_eq!(verified.as_str().unwrap(), layout);
}

#[test]
fn redact_content_max_disclosure_and_server_tool_confidential_refusal() {
    let err = call_err(json!({
        "call": "compile",
        "context": {
            "provider": "Anthropic",
            "model": "claude-sonnet-5-5",
            "units": [
                {"op": "system", "id": "sys", "text": "Internal instructions."},
                {"op": "tool", "name": "pub_tool", "description": "Pub.", "input_schema": {"type": "object"}}
            ],
            "tool_permissions": {"pub_tool": "safe"},
            "mixed_tool_rule": "RedactContent",
            "max_disclosure": {"pub_tool": "Public"},
            "history": [{"op": "user", "text": "Internal request."}]
        }
    }));
    assert_eq!(err.kind, "policy");

    let ws_err = call_err(json!({
        "call": "compile",
        "context": {
            "provider": "OpenAiResponses",
            "model": "gpt-6.2-sol",
            "units": [{"op": "system", "id": "sys", "text": "Public instructions."}],
            "server_tools": [{"WebSearch": {}}],
            "history": [{
                "op": "user",
                "text": "Top secret.",
                "label": {
                    "authority": "UserInput",
                    "disclosure": "Confidential",
                    "provenance": "SenderSupplied",
                    "content_key_ids": [],
                    "encryption_scope": "Tenant"
                }
            }]
        }
    }));
    assert_eq!(ws_err.kind, "policy");
}

#[test]
fn f40_append_reply_inherits_stored_disclosure_for_unlabeled_tool_output() {
    let compiled = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "disclosure": "Confidential",
        "units": [
            {"op": "system", "id": "sys", "text": "Use tools."},
            {"op": "tool", "name": "lookup", "description": "Look up.", "input_schema": {"type": "object"}}
        ],
        "history": [{"op": "user", "text": "Check order 1."}]
    }));
    let layout = compiled["layout"].as_str().unwrap();
    let reply = call(json!({
        "call": "parse_reply",
        "layout": layout,
        "body": serde_json::to_string(&json!({
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [{"type": "tool_use", "id": "c1", "name": "lookup", "input": {"id": "1"}}],
            "stop_reason": "tool_use"
        })).unwrap()
    }));
    let next = call(json!({
        "call": "append_reply",
        "layout": layout,
        "reply": reply["reply"].as_str().unwrap(),
        "outputs": [{"call_id": "c1", "content": {"text": "secret result"}}]
    }));
    let label = call(json!({
        "call": "reply_label",
        "layout": next["layout"].as_str().unwrap()
    }));
    assert_eq!(label["disclosure"], "Confidential");
}

#[test]
fn f41_fork_and_compile_preserves_token_scale_and_disclosure() {
    let compiled = call(json!({
        "call": "compile",
        "token_scale": 1250,
        "context": {
            "provider": "Anthropic",
            "model": "claude-sonnet-5-5",
            "disclosure": "TenantRestricted",
            "units": [
                {"op": "system", "id": "sys", "text": "You are an agent."},
                {"op": "tool", "name": "read", "description": "Read.", "input_schema": {"type": "object"}}
            ],
            "history": [{"op": "user", "text": "Delegate this."}]
        }
    }));
    let child = call(json!({
        "call": "fork_and_compile",
        "layout": compiled["layout"].as_str().unwrap(),
        "child_execution_id": "child-exec-1",
        "extra_caveats": ["NoExternalContent"],
        "ops": [{"op": "user", "text": "Child task."}]
    }));
    let child_layout_raw = child["layout"].as_str().unwrap();
    let child_layout: Value = serde_json::from_str(child_layout_raw).unwrap();
    assert_eq!(child_layout["token_scale"], 1250);
    assert_eq!(child_layout["disclosure"], "TenantRestricted");
    assert_eq!(child["receipt"]["execution_id"], "child-exec-1");
}

#[test]
fn f44_leading_history_lineage_rejected_even_after_unit_or_assistant_label() {
    let err_after_unit = call_err(json!({
        "call": "compile",
        "context": {
            "provider": "Anthropic",
            "model": "claude-sonnet-5-5",
            "units": [{"op": "system", "id": "sys", "text": "Sys."}],
            "history": [{"op": "read_from", "source": "doc", "version": "v1"}]
        }
    }));
    assert_eq!(err_after_unit.kind, "input");

    let compiled = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "units": [{"op": "system", "id": "sys", "text": "Sys."}],
        "history": [{"op": "user", "text": "Hello."}]
    }));
    let err_after_label = call_err(json!({
        "call": "append",
        "layout": compiled["layout"].as_str().unwrap(),
        "ops": [
            {"op": "assistant_label", "label": {"authority": "UserInput", "disclosure": "Public", "provenance": "SenderSupplied", "content_key_ids": [], "encryption_scope": "Tenant"}},
            {"op": "derived_from", "parents": ["t1-p1"]}
        ]
    }));
    assert_eq!(err_after_label.kind, "input");
}

#[test]
fn f45_zone4_memory_and_retrieved_accept_label_for_erasure() {
    let label = json!({
        "authority": "MemoryItem",
        "disclosure": "TenantRestricted",
        "provenance": "SenderSupplied",
        "content_key_ids": ["k-mem"],
        "encryption_scope": "Tenant"
    });
    let compiled = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "units": [
            {"op": "system", "id": "sys", "text": "Sys."},
            {"op": "memory", "id": "m1", "content": {"text": "sensitive memory"}, "priority": "P1High", "label": label},
            {"op": "retrieved", "id": "r1", "content": {"text": "sensitive doc"}, "provenance": "ExternalWeb", "priority": "P1High", "label": {
                "authority": "ExternalObservation",
                "disclosure": "TenantRestricted",
                "provenance": "ExternalWeb",
                "content_key_ids": ["k-ret"],
                "encryption_scope": "Tenant"
            }}
        ],
        "history": [{"op": "user", "text": "Hi."}]
    }));
    let erased = call(json!({
        "call": "erase",
        "layout": compiled["layout"].as_str().unwrap(),
        "key_ids": ["k-mem", "k-ret"]
    }));
    let removed = erased["report"]["removed_zone4_units"].as_array().unwrap();
    assert_eq!(removed.len(), 2);
}

#[test]
fn f46c_label_only_append_is_rejected() {
    let compiled = base_compile(json!({
        "provider": "Anthropic",
        "model": "claude-sonnet-5-5",
        "units": [{"op": "system", "id": "sys", "text": "Sys."}],
        "history": [{"op": "user", "text": "Hi."}]
    }));
    let err = call_err(json!({
        "call": "append",
        "layout": compiled["layout"].as_str().unwrap(),
        "ops": [{
            "op": "assistant_label",
            "label": {
                "authority": "UserInput",
                "disclosure": "Public",
                "provenance": "SenderSupplied",
                "content_key_ids": [],
                "encryption_scope": "Tenant"
            }
        }]
    }));
    assert_eq!(err.kind, "request");
}

/// A raw L0 input can carry a pinned group, and one whose required units are over its cap
/// is an input problem: compacting history, the usual answer to `budget`, does not help.
#[test]
fn compile_l0_honours_a_pinned_group() {
    let input = |cap: u32| {
        let input = ctx_ir::builder::ContextBuilder::new(
            ctx_ir::l0::ProviderTarget::Anthropic,
            "claude-sonnet-5-5",
        )
        .system("brief", "Close the March books.")
        .memory(
            "long",
            "word ".repeat(3_000),
            ctx_ir::l0::PriorityTier::P1High,
        )
        .memory(
            "short",
            "Post reversals last.",
            ctx_ir::l0::PriorityTier::P1High,
        )
        .pinned_group(["brief", "long", "short"], cap)
        .user("Begin.")
        .build()
        .expect("valid");
        json!({ "call": "compile_l0", "input": input })
    };
    let compiled = call(input(1_000));
    let body = compiled["body"].as_str().unwrap();
    assert!(body.contains("Post reversals last.") && !body.contains("word word"));

    let err = call_err(input(1));
    assert_eq!(err.kind, "input");
    assert!(err.budget_shortfall.is_none());
}
