//! A multi-turn agent loop with `Session`: compile the prefix once, then append each new
//! turn so Zones 0-4 stay byte-identical and the provider's prompt cache keeps hitting.
//!
//! Run with `cargo run --example agent_loop`.

use ctx_ir::{
    builder::ContextBuilder,
    l0::{ProviderTarget, SecurityLabel, TurnGroup},
    l1::{FramingAwareOracle, MeasureOracle},
    session::Session,
    CompilePipelineError,
};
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
/// fit. A real agent would have a model write the summary.
fn append_or_compact<O: MeasureOracle>(
    session: &mut Session<O>,
    turn: TurnGroup,
) -> Result<(), CompilePipelineError> {
    match session.append(turn.clone(), vec![]) {
        Err(e) if e.budget_shortfall().is_some() => {
            let turns = session.layout().zone5_history_and_deltas().turn_count();
            println!("compacting {} turns: {e}", turns - 1);
            session.compact(
                turns - 1,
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
