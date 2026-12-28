"""Multi-turn agent loop with prompt-cache stability and automatic compaction.

Run from bindings/python:
    python examples/agent_loop.py
"""

from __future__ import annotations

from ctx_ir import Compiled, ContextBuilder, CtxIrError, Turn, explain_cache


def append_or_compact(current: Compiled, turns: int, turn: Turn, step: int) -> Compiled:
    try:
        return current.layout.append(turn)
    except CtxIrError as exc:
        if exc.kind != "budget":
            raise
        to_compact = turns - 1
        print(f"compacting {to_compact} turns: {exc}")
        compacted = current.layout.compact(
            to_compact,
            f"summary-{step}",
            "The user asked where their orders are. Every order so far has shipped.",
        )
        return compacted.layout.append(turn)


def main() -> None:
    current = (
        ContextBuilder(
            "Anthropic",
            "claude-sonnet-5-5",
            tenant="acme",
            execution="loop-1",
            budget=8_000,
            max_output_tokens=1_024,
        )
        .system("sys", "You are a support agent. Use tools when needed.")
        .tool(
            "lookup_order",
            "Fetch an order by ID.",
            {"type": "object", "properties": {"id": {"type": "string"}}},
        )
        .user("Where are my orders?")
        .compile()
    )
    print(f"start: {len(current.body)} bytes, {current.measured_tokens} tokens")
    turns = int(current.receipt.get("kept_turns", 1))

    for step in range(1, 13):
        call_id = f"call_{step}"
        order = {"order": step, "status": "shipped", "log": "in transit; " * 120}
        turn = (
            Turn()
            .tool_call(call_id, "lookup_order", {"id": str(step)})
            .tool_result(call_id, "lookup_order", order)
        )
        next_compiled = append_or_compact(current, turns, turn, step)
        cache = explain_cache(current.cache, next_compiled.cache)
        usable_budget = int(next_compiled.receipt["usable_input_budget"])
        print(
            f"step {step}: {len(next_compiled.body)} bytes, "
            f"{next_compiled.measured_tokens} of {usable_budget} tokens; "
            f"{cache['summary']}"
        )
        current = next_compiled
        turns = int(current.receipt["turns"])


if __name__ == "__main__":
    main()
