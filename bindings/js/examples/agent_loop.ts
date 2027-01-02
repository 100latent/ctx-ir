/**
 * Multi-turn agent loop with prompt-cache stability and automatic compaction.
 *
 * Run from bindings/js:
 *   node examples/agent_loop.ts
 */

import {
  type Compiled,
  ContextBuilder,
  CtxIrError,
  explainCache,
  type Receipt,
  Turn,
} from "@100latent/ctx-ir";

function readNumber(receipt: Receipt, field: string): number {
  const value = receipt[field];
  if (typeof value === "number") return value;
  throw new Error(`missing numeric field ${field} in receipt`);
}

function appendOrCompact(current: Compiled, turns: number, turn: Turn, step: number): Compiled {
  try {
    return current.layout.append(turn);
  } catch (err) {
    if (!(err instanceof CtxIrError) || err.kind !== "budget") {
      throw err;
    }
    const toCompact = turns - 1;
    console.log(`compacting ${toCompact} turns: ${err.message}`);
    const compacted = current.layout.compact(
      toCompact,
      `summary-${step}`,
      "The user asked where their orders are. Every order so far has shipped.",
    );
    return compacted.layout.append(turn);
  }
}

let current = new ContextBuilder("Anthropic", "claude-sonnet-5-5", {
  tenant: "acme",
  execution: "loop-1",
  budget: 8_000,
  maxOutputTokens: 1_024,
})
  .system("sys", "You are a support agent. Use tools when needed.")
  .tool("lookup_order", "Fetch an order by ID.", {
    type: "object",
    properties: { id: { type: "string" } },
  })
  .user("Where are my orders?")
  .compile();

console.log(
  `start: ${Buffer.byteLength(current.body, "utf8")} bytes, ${current.measuredTokens} tokens`,
);
let turns = current.receipt.kept_turns ?? 1;

for (let step = 1; step <= 12; step++) {
  const callId = `call_${step}`;
  const order = { order: step, status: "shipped", log: "in transit; ".repeat(120) };
  const turn = new Turn()
    .toolCall(callId, "lookup_order", { id: String(step) })
    .toolResult(callId, "lookup_order", order);
  const next = appendOrCompact(current, turns, turn, step);
  const cache = explainCache(current.cache, next.cache);
  const usableBudget = readNumber(next.receipt, "usable_input_budget");
  console.log(
    `step ${step}: ${Buffer.byteLength(next.body, "utf8")} bytes, ${next.measuredTokens} of ${usableBudget} tokens; ${cache.summary}`,
  );
  current = next;
  turns = readNumber(current.receipt, "turns");
}
