//! A multi-turn agent loop: compile the prefix once, then append each new turn with
//! `append_delta` so Zones 0-4 stay byte-identical and the provider's prompt cache keeps
//! hitting.
//!
//! Run with `cargo run --example agent_loop`.

use ctx_ir::{
    builder::ContextBuilder,
    compile_to_l2,
    l0::{ProviderTarget, SecurityLabel, TurnGroup, TurnPartNode, TurnPartRole},
    l1::FramingAwareOracle,
    l2::append_delta,
    l3::compile_l2_to_l3_checked,
};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let oracle = FramingAwareOracle::default();
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .tenant("acme")
        .execution("loop-1")
        .system("sys", "You are a support agent. Use tools when needed.")
        .tool(
            "lookup_order",
            "Fetch an order by ID.",
            json!({"type": "object", "properties": {"id": {"type": "string"}}}),
        )
        .user("Where is order 7?")
        .build()?;

    // Turn 1: compile the whole input once.
    let mut layout = compile_to_l2(&input, &oracle)?;
    let first = compile_l2_to_l3_checked(&layout, &oracle)?;
    println!("turn 1: {} bytes", first.wire_body.len());

    // The model answered with a tool call; we ran the tool. Append both as one turn.
    let tool_turn = TurnGroup {
        turn_index: 1,
        parts: vec![
            TurnPartNode {
                id: "t1-call".into(),
                role: TurnPartRole::AssistantToolUse {
                    call_id: "call_1".into(),
                    tool_name: "lookup_order".into(),
                    arguments: json!({"id": "7"}),
                },
                label: SecurityLabel::sender_supplied(ctx_ir::l0::AuthorityTier::UserInput),
                atom: "".into(),
            },
            TurnPartNode {
                id: "t1-result".into(),
                role: TurnPartRole::ToolResult {
                    call_id: "call_1".into(),
                    tool_name: "lookup_order".into(),
                    is_error: false,
                },
                label: SecurityLabel::tool_output(),
                atom: json!({"status": "shipped", "eta": "2026-12-05"}).into(),
            },
        ],
        aggregated_label: SecurityLabel::bottom(),
    };
    let (next, report) = append_delta(&layout, Some(tool_turn), vec![], &oracle)?;
    assert!(report.frozen_prefix_unchanged, "Zones 0-4 must not move");
    layout = next;

    // Turn 2: only the tail changed. Providers cache by prompt prefix (tools, then
    // system, then messages), so the tools, the system blocks and the earlier messages
    // must be identical to turn 1.
    let second = compile_l2_to_l3_checked(&layout, &oracle)?;
    let one: serde_json::Value = serde_json::from_slice(&first.wire_body)?;
    let two: serde_json::Value = serde_json::from_slice(&second.wire_body)?;
    assert_eq!(one["tools"], two["tools"]);
    assert_eq!(one["system"], two["system"]);
    assert_eq!(
        one["messages"][0]["content"][0]["text"],
        two["messages"][0]["content"][0]["text"]
    );
    println!(
        "turn 2: {} bytes; tools, system and the opening user message are unchanged",
        second.wire_body.len()
    );
    Ok(())
}
