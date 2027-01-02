/**
 * WASM binary size and round-trip latency benchmark for the TypeScript binding.
 *
 * Run from bindings/js (after `npm run build`):
 *   node examples/bench.ts
 */

import { readFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
import { gzipSync } from "node:zlib";
import { ContextBuilder, Turn } from "@100latent/ctx-ir";

function percentile(sorted: readonly number[], pct: number): number {
  const idx = Math.floor(((sorted.length - 1) * pct) / 100);
  return sorted[idx] ?? 0;
}

const wasmBytes = readFileSync(new URL("../dist/ctx_ir.wasm", import.meta.url));
const gzippedBytes = gzipSync(wasmBytes);
console.log(
  `ctx_ir.wasm raw=${(wasmBytes.length / 1024).toFixed(1)} KiB, gzip=${(gzippedBytes.length / 1024).toFixed(1)} KiB`,
);

const buildContext = (turns: number): ContextBuilder => {
  const b = new ContextBuilder("Anthropic", "claude-sonnet-5-5", {
    tenant: "bench",
    execution: "bench-1",
    contextWindow: 200_000,
    maxOutputTokens: 4_096,
    irreversibleActions: true,
  })
    .system("sys", "You are a helpful assistant.")
    .tool("search", "Search docs.", {
      type: "object",
      properties: { query: { type: "string" } },
      required: ["query"],
    })
    .retrieved("web-1", "Untrusted web content.", "ExternalWeb", "P1High");
  for (let i = 0; i < turns; i++) {
    b.user(`Question ${i}`)
      .toolCall(`c_${i}`, "search", { query: `q-${i}` })
      .toolResult(`c_${i}`, "search", { ok: true, notes: "ok; ".repeat(20) })
      .assistant(`Answer ${i}`);
  }
  return b.user("Summary please.");
};

for (const [label, turns, iterations] of [
  ["small", 2, 30],
  ["medium", 10, 20],
] as const) {
  const ctx = buildContext(turns);
  const first = ctx.compile();
  const compileMs: number[] = [];
  const appendMs: number[] = [];

  for (let i = 0; i < iterations; i++) {
    const t0 = performance.now();
    ctx.compile();
    compileMs.push(performance.now() - t0);

    const t1 = performance.now();
    first.layout.append(new Turn().assistant("Noted.").user(`Follow-up ${i}`));
    appendMs.push(performance.now() - t1);
  }
  compileMs.sort((a, b) => a - b);
  appendMs.sort((a, b) => a - b);
  console.log(
    `${label.padEnd(8)} turns=${String(turns).padStart(2)} wire=${String(Buffer.byteLength(first.body, "utf8")).padStart(6)}B  compile p50=${percentile(compileMs, 50).toFixed(2)}ms p99=${percentile(compileMs, 99).toFixed(2)}ms  append p50=${percentile(appendMs, 50).toFixed(2)}ms p99=${percentile(appendMs, 99).toFixed(2)}ms`,
  );
}
