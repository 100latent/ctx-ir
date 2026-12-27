use ctx_ir::builder::ContextBuilder;
use ctx_ir::l0::{DisclosureScope, ProviderTarget, SecurityLabel, ServerTool};
use ctx_ir::permissions::{MixedToolRule, ToolCallRefusal, ToolPermissions};
use ctx_ir::response::ResponseContext;
use ctx_ir::{compile, FramingAwareOracle, Session};
use serde_json::{json, Value};

fn wire_json(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

#[test]
fn server_tools_lower_on_anthropic_responses_and_gemini_and_reject_on_chat() {
    // Anthropic
    let ant = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Search if needed.")
        .server_tool(ServerTool::web_search())
        .server_tool(ServerTool::code_execution())
        .server_tool(ServerTool::remote_mcp(
            "docs",
            "https://mcp.example.com/sse",
            vec!["search".into()],
        ))
        .user("Find rust 1.75 notes.")
        .build()
        .unwrap();
    let ant_res = compile(&ant, &FramingAwareOracle::for_target(&ant.target_model)).unwrap();
    let ant_wire = wire_json(&ant_res.artifact.wire_body);
    let ant_tools = ant_wire["tools"].as_array().unwrap();
    assert!(ant_tools.iter().any(|t| t["type"] == "web_search_20250305"));
    assert!(ant_tools
        .iter()
        .any(|t| t["type"] == "code_execution_20250522"));
    assert!(ant_tools.iter().any(|t| t["type"] == "mcp_toolset"));

    // OpenAI Responses
    let resp = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Search if needed.")
        .server_tool(ServerTool::web_search())
        .server_tool(ServerTool::code_execution())
        .server_tool(ServerTool::file_search(vec!["vs_1".into()]))
        .server_tool(ServerTool::remote_mcp(
            "docs",
            "https://mcp.example.com/sse",
            vec![],
        ))
        .user("Find docs.")
        .build()
        .unwrap();
    let resp_res = compile(&resp, &FramingAwareOracle::for_target(&resp.target_model)).unwrap();
    let resp_wire = wire_json(&resp_res.artifact.wire_body);
    let resp_tools = resp_wire["tools"].as_array().unwrap();
    assert!(resp_tools.iter().any(|t| t["type"] == "web_search"));
    assert!(resp_tools.iter().any(|t| t["type"] == "code_interpreter"));
    assert!(resp_tools.iter().any(|t| t["type"] == "file_search"));
    assert!(resp_tools.iter().any(|t| t["type"] == "mcp"));

    // Gemini
    let gem = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .system("sys", "Search if needed.")
        .server_tool(ServerTool::web_search())
        .server_tool(ServerTool::code_execution())
        .server_tool(ServerTool::url_context())
        .user("Find docs.")
        .build()
        .unwrap();
    let gem_res = compile(&gem, &FramingAwareOracle::for_target(&gem.target_model)).unwrap();
    let gem_wire = wire_json(&gem_res.artifact.wire_body);
    let gem_tools = gem_wire["tools"].as_array().unwrap();
    assert!(gem_tools.iter().any(|t| t.get("googleSearch").is_some()));
    assert!(gem_tools.iter().any(|t| t.get("codeExecution").is_some()));
    assert!(gem_tools.iter().any(|t| t.get("urlContext").is_some()));

    // OpenAI Chat rejects server tools cleanly.
    let chat = ContextBuilder::new(ProviderTarget::OpenAI, "gpt-6.2-sol")
        .system("sys", "Search.")
        .server_tool(ServerTool::web_search())
        .user("Hi")
        .build()
        .unwrap();
    assert!(compile(&chat, &FramingAwareOracle::for_target(&chat.target_model)).is_err());
}

#[test]
fn web_server_tools_refused_under_irreversible_or_restricted_policy() {
    let irrev = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .irreversible_actions(true)
        .system("sys", "Safe.")
        .server_tool(ServerTool::web_search())
        .user("Go")
        .build()
        .unwrap();
    assert!(compile(&irrev, &FramingAwareOracle::for_target(&irrev.target_model)).is_err());

    let bad_url = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Safe.")
        .server_tool(ServerTool::remote_mcp(
            "bad",
            "http://user:pass@evil.example.com",
            vec![],
        ))
        .user("Go")
        .build()
        .unwrap();
    assert!(compile(
        &bad_url,
        &FramingAwareOracle::for_target(&bad_url.target_model)
    )
    .is_err());

    let perms = ToolPermissions::new()
        .risky("send")
        .when_mixed(MixedToolRule::RedactContent);
    let restricted = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Safe.")
        .tool("send", "Send.", json!({"type": "object"}))
        .tool_permissions(perms)
        .server_tool(ServerTool::web_search())
        .user("Go")
        .build()
        .unwrap();
    assert!(compile(
        &restricted,
        &FramingAwareOracle::for_target(&restricted.target_model)
    )
    .is_err());
}

#[test]
fn server_tool_responses_parse_citations_and_taint_external_web() {
    // Anthropic
    let ant = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Search.")
        .server_tool(ServerTool::web_search())
        .user("Latest?")
        .build()
        .unwrap();
    let ant_res = compile(&ant, &FramingAwareOracle::for_target(&ant.target_model)).unwrap();
    let ant_reply = ResponseContext::from_layout(&ant_res.layout)
        .parse(&json!({
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-5",
            "content": [
                {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"query": "x"}},
                {"type": "web_search_tool_result", "tool_use_id": "srv_1", "content": []},
                {"type": "text", "text": "Found it.", "citations": [{"title": "Doc", "url": "https://example.com", "cited_text": "quote"}]}
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 100, "output_tokens": 20}
        }))
        .unwrap();
    assert_eq!(ant_reply.citations.len(), 1);
    assert_eq!(ant_reply.server_tool_exchanges.len(), 2);
    assert_eq!(
        ant_reply.label().provenance,
        ctx_ir::l0::ProvenanceOrigin::ExternalWeb
    );

    // OpenAI Responses
    let resp = ContextBuilder::new(ProviderTarget::OpenAiResponses, "gpt-6.2-sol")
        .system("sys", "Search.")
        .server_tool(ServerTool::web_search())
        .user("Latest?")
        .build()
        .unwrap();
    let resp_res = compile(&resp, &FramingAwareOracle::for_target(&resp.target_model)).unwrap();
    let r_reply = ResponseContext::from_layout(&resp_res.layout)
        .parse(&json!({
            "id": "r1",
            "model": "gpt-6.2-sol",
            "status": "completed",
            "output": [
                {"type": "web_search_call", "id": "ws_1", "status": "completed"},
                {"type": "message", "role": "assistant", "content": [
                    {"type": "output_text", "text": "Here.", "annotations": [{"type": "url_citation", "title": "Ref", "url": "https://example.com"}]}
                ]}
            ],
            "usage": {"input_tokens": 50, "output_tokens": 10}
        }))
        .unwrap();
    assert_eq!(r_reply.citations.len(), 1);
    assert_eq!(r_reply.server_tool_exchanges.len(), 1);
    assert_eq!(
        r_reply.label().provenance,
        ctx_ir::l0::ProvenanceOrigin::ExternalWeb
    );

    // Gemini groundingMetadata
    let gem = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .system("sys", "Search.")
        .server_tool(ServerTool::web_search())
        .user("Latest?")
        .build()
        .unwrap();
    let gem_res = compile(&gem, &FramingAwareOracle::for_target(&gem.target_model)).unwrap();
    let g_reply = ResponseContext::from_layout(&gem_res.layout)
        .parse(&json!({
            "candidates": [{
                "finishReason": "STOP",
                "content": {"parts": [{"text": "Grounded answer."}]},
                "groundingMetadata": {
                    "groundingChunks": [{"web": {"uri": "https://example.com", "title": "Ex"}}]
                }
            }],
            "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 12}
        }))
        .unwrap();
    assert_eq!(g_reply.citations.len(), 1);
    assert_eq!(
        g_reply.label().provenance,
        ctx_ir::l0::ProvenanceOrigin::ExternalWeb
    );
}

#[test]
fn max_disclosure_refuses_egress_tool_after_confidential_content() {
    let perms = ToolPermissions::new()
        .safe("public_webhook")
        .max_disclosure("public_webhook", DisclosureScope::Internal)
        .when_mixed(MixedToolRule::RefuseCalls);
    let mut conf = SecurityLabel::sender_supplied(ctx_ir::l0::AuthorityTier::UserInput);
    conf.disclosure = DisclosureScope::Confidential;

    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be safe.")
        .tool(
            "public_webhook",
            "Post externally.",
            json!({"type": "object"}),
        )
        .tool_permissions(perms)
        .user_with_label("Top secret earnings", conf)
        .build()
        .unwrap();
    let (session, _, _) =
        Session::start(&input, FramingAwareOracle::for_target(&input.target_model)).unwrap();
    assert!(matches!(
        session.authorize_tool_call("public_webhook"),
        Err(ToolCallRefusal::DisclosureAboveLimit {
            max: DisclosureScope::Internal,
            visible: DisclosureScope::Confidential,
            ..
        })
    ));
}
