//! A multi-turn agent loop with `Session`: compile the prefix once, then append each new
//! turn so Zones 0-4 stay byte-identical and the provider's prompt cache keeps hitting.
//!
//! Uses only the stable public API (no `unstable-internals` required).
//!
//! Run with `cargo run --example agent_loop`.

use ctx_ir::compaction::CompactionSettings;
use ctx_ir::l0::{ProviderTarget, SecurityLabel, TurnGroup};
use ctx_ir::prelude::*;
use ctx_ir::MeasureOracle;
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .tenant("acme")
        .execution("loop-1")
        .budget(8_000)
        .max_output_tokens(1_024)
        .system("sys", "You are a support agent. Use tools when needed.")
        .tool(
            "lookup_order",
            "Fetch an order by ID.",
            json!({"type": "object", "properties": {"id": {"type": "string"}}}),
        )
        .user("Where are my orders?")
        .build()?;
    let oracle = FramingAwareOracle::for_target(&input.target_model);

    // Turn 1: compile the whole input once. `request.wire_body` is what you send.
    let (mut session, request, _receipt) = Session::start(&input, oracle)?;
    println!("start: {} bytes", request.wire_body.len());

    for step in 1..=12 {
        // Pretend the model asked for an order and we ran the tool.
        let id = format!("call_{step}");
        let order = json!({"order": step, "status": "shipped", "log": "in transit; ".repeat(120)});
        let turn = session
            .next_turn()
            .tool_call(&id, "lookup_order", json!({"id": step.to_string()}))
            .tool_result(&id, "lookup_order", order, false)
            .build();
        append_or_compact(&mut session, turn)?;

        let (request, receipt) = session.render()?;
        let cache = receipt.cache_change.expect("there was an earlier request");
        println!(
            "step {step}: {} bytes, {} of {} tokens; {}",
            request.wire_body.len(),
            receipt.measured_wire_tokens,
            receipt.usable_input_budget,
            cache.summary()
        );
    }
    Ok(())
}

/// Appends `turn`, first replacing all but the newest turn with a summary when it does not
/// fit. Uses `Session::turn_count()` and `Session::turns_to_compact()` on the stable API.
fn append_or_compact<O: MeasureOracle>(
    session: &mut Session<O>,
    turn: TurnGroup,
) -> Result<(), CompilePipelineError> {
    let incoming = session.oracle().measure_turn(&turn);
    let _advice = session.compaction_advice(&CompactionSettings::default(), incoming)?;
    match session.append(turn.clone(), vec![]) {
        Err(e) if e.budget_shortfall().is_some() => {
            let to_compact = session.turn_count().saturating_sub(1);
            let _old_turns = session.turns_to_compact(to_compact);
            println!("compacting {to_compact} turns: {e}");
            session.compact(
                to_compact,
                format!("summary-{}", turn.turn_index),
                "The user asked where their orders are. Every order so far has shipped.",
                &SecurityLabel::bottom(),
                vec![],
            )?;
            session.append(turn, vec![])?;
        }
        other => {
            other?;
        }
    }
    Ok(())
}
