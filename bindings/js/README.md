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
npm install ./ctx-ir-0.1.0.tgz   # in your project, with the path to the file
```

```ts
import { ContextBuilder, Turn } from "ctx-ir";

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

// Run the tool the model asked for, then add both sides. The cached prefix does not change.
const second = first.layout.append(
  new Turn()
    .toolCall("call_1", "lookup_invoice", { id: "42" })
    .toolResult("call_1", "lookup_invoice", { status: "duplicate" }),
);
```

- **Send `body` as it is.** Parsing and re-serializing it can break the prompt cache.
- **Existing conversations** go in with `anthropicMessages(...)` or `openaiMessages(...)`.
  Label tools that read the web with `toolLabels: { fetch: "external_web" }`.
- **Long conversations:** when `append` throws a `CtxIrError` whose `kind` is `"budget"`,
  call `layout.compact(turns, summaryId, summary)` and append again.
- **Storage:** `layout.toJson()` and `Layout.fromJson(text)`.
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
import the same API from `ctx-ir/web` and load it once:

```ts
import { ContextBuilder, init } from "ctx-ir/web";
await init(); // or init(module), init(bytes), init(fetch(url))
```

## Development

```bash
npm ci
npm run build
npm test
```
