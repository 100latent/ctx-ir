# ctx-ir for TypeScript

TypeScript bindings for [ctx-ir](https://github.com/100latent/ctx-ir), a context compiler
for LLM agents. You label where each piece of content came from. ctx-ir redacts or drops
what the policy forbids, fits the budget, keeps the prompt-cache prefix stable, and returns
the exact request body for Anthropic, OpenAI (Chat Completions and Responses) or Gemini.

It is a WebAssembly module with no runtime dependencies. The package is not on npm yet;
build it from the repository (needs a Rust toolchain):

```bash
rustup target add wasm32-unknown-unknown
cd bindings/js && npm ci && npm run build && npm pack
npm install ./100latent-ctx-ir-0.4.0.tgz   # in your project, with the path to the file
```

```ts
import { ContextBuilder, type ToolOutput, Turn } from "@100latent/ctx-ir";

const first = new ContextBuilder("Anthropic", "claude-sonnet-5-5", {
  tenant: "acme",
  maxOutputTokens: 2_048,
  irreversibleActions: true, // redacts web content before the model can act on it
})
  .system("sys", "You are a careful billing assistant.")
  .tool("lookup_invoice", "Fetch an invoice by ID.", {
    type: "object",
    properties: { id: { type: "string" } },
  })
  .retrieved("kb-7", "Refunds take 5 days.", "ExternalWeb", "P1High")
  .user("Why was invoice 42 charged twice?")
  .compile();
// POST first.body to https://api.anthropic.com/v1/messages

// Read what came back, run the tools and add their output. The cached prefix does not change.
const reply = first.layout.parseReply(responseBody);
const outputs: ToolOutput[] = [];
for (const call of reply.toolCalls) {
  first.layout.authorizeToolCall(call.toolName); // throws when the call may not run
  outputs.push({ callId: call.callId, content: await run(call.toolName, call.arguments) });
}
const second = first.layout.appendReply(reply, outputs);
// After a reply with no tool calls:
//   appendReply(reply, [], { then: new Turn().user(nextMessage) })
```

- **Send `body` as it is.** Parsing and re-serializing it can break the prompt cache.
- **Existing conversations** go in with `anthropicMessages(...)` or `openaiMessages(...)`.
  Label tools that read the web with `toolLabels: { fetch: "external_web" }`.
- **Long conversations:** when `append` throws a `CtxIrError` whose `kind` is `"budget"`,
  call `layout.compact(turns, summaryId, summary)` and append again.
- **Storage:** `layout.toJson()` and `Layout.fromJson(text)`; a reply has the same two.
- **Streaming:** `layout.streamReply()` reads server-sent events. Give each chunk to `push`, which
  returns the text to show, then call `finish()` for the reply.
- **Changing sources:** note the version of what you put in with `.readFrom("README.md", "sha-1")`, or
  with `sources: {...}` on a tool output. When a file or page changes,
  `layout.refreshSources(new Lineage().current("README.md", "sha-2"))` drops what was read from the old
  version and everything derived from it, or flags it with `onStale("Flag")`.
  `compiled.stale` says what changed.
- **Safe and risky tools in one request:** list every tool with `toolPermissions: {
  search_web: "safe", send_payment: "risky" }`. By default, content a risky tool may not act
  on is redacted. With `mixedToolRule: "RefuseCalls"` it stays readable, and you must call
  `layout.authorizeToolCall(name)` before you run **every** tool call; it throws when the
  call may not run. If you move model output into another request, label it with
  `layout.replyLabel()`.
- **Diagnostics:** every result has a `receipt`; the first one says what was
  kept, redacted and dropped. `explainCache(first.cache, second.cache)` says why a prompt cache stopped hitting.
- **Token counts** are estimates that lean high. Correct them from billing with
  `calibrationPermille`. Custom tokenizers are only available from Rust.

The [adoption guide](https://github.com/100latent/ctx-ir/blob/main/docs/ADOPTING.md) covers
labels, budgets and persistence. Names such as `"P1High"` are the same as in Rust.

## Browsers and edge runtimes

`ctx-ir` loads its WebAssembly file from disk, which suits Node.js, Bun and Deno. Elsewhere,
import the same API from `@100latent/ctx-ir/web` and load it once:

```ts
import { ContextBuilder, init } from "@100latent/ctx-ir/web";
await init(); // or init(module), init(bytes), init(fetch(url))
```

## Examples

Runnable examples live in [`examples/`](./examples) (run after `npm run build`):

- [`examples/compile_demo.ts`](./examples/compile_demo.ts) — compiles across all four
  provider targets, checks web redaction under `irreversibleActions`, appends a delta,
  explains cache preservation, and compacts a turn.
- [`examples/agent_loop.ts`](./examples/agent_loop.ts) — runs a 12-step agent loop that
  preserves the cached prefix and compacts automatically on budget exhaustion.

```bash
node examples/compile_demo.ts
node examples/agent_loop.ts
```

## Development

```bash
npm ci
npm run build
npm test
```
