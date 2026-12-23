# ctx-ir for Java and Kotlin

JVM bindings for [ctx-ir](https://github.com/100latent/ctx-ir), a context compiler for LLM
agents. You label where each piece of content came from. ctx-ir redacts or drops what the
policy forbids, fits the budget, keeps the prompt-cache prefix stable, and returns the exact
request body for Anthropic, OpenAI (Chat Completions and Responses) or Gemini.

It needs Java 17 or later. The Rust library is compiled to JVM bytecode at build time with
[Endive](https://github.com/bytecodealliance/endive), so there is nothing native to load.

The package is not on Maven Central yet. Install it into your local repository from a clone
(needs a Rust toolchain):

```bash
rustup target add wasm32-unknown-unknown
cd bindings
cargo build --locked --profile wasm --target wasm32-unknown-unknown -p ctx-ir-wasm
mvn -f java install
```

```xml
<dependency>
  <groupId>io.github.100latent</groupId>
  <artifactId>ctx-ir</artifactId>
  <version>0.2.0</version>
</dependency>
```

```java
import ctxir.*;

Compiled first = new ContextBuilder(Provider.ANTHROPIC, "claude-sonnet-5-5")
    .tenant("acme")
    .maxOutputTokens(2_048)
    .irreversibleActions(true) // redacts web content before the model can act on it
    .system("sys", "You are a careful billing assistant.")
    .tool("lookup_invoice", "Fetch an invoice by ID.",
        Map.of("type", "object", "properties", Map.of("id", Map.of("type", "string"))))
    .retrieved("kb-7", "Refunds take 5 days.", Provenance.EXTERNAL_WEB, Priority.HIGH)
    .user("Why was invoice 42 charged twice?")
    .compile();
// POST first.bodyBytes() to https://api.anthropic.com/v1/messages

// Run the tool the model asked for, then add both sides. The cached prefix does not change.
Compiled second = first.layout().append(new Turn()
    .toolCall("call_1", "lookup_invoice", Map.of("id", "42"))
    .toolResult("call_1", "lookup_invoice", Map.of("status", "duplicate")));
```

Kotlin uses the same classes: `first.layout.append(Turn().user("Thanks"))`.

- **Send the body as it is.** Parsing and re-serializing it can break the prompt cache.
- **Existing conversations** go in with `anthropicMessages` or `openAiMessages`. Label tools
  that read the web with `Map.of("fetch", Label.EXTERNAL_WEB)`.
- **Long conversations:** when `append` throws a `CtxIrException` whose `kind()` is
  `BUDGET`, call `layout.compact(turns, summaryId, summary)` and append again.
- **Storage:** `layout.json()` and `new Layout(text)`.
- **Safe and risky tools in one request:** list every tool with
  `toolPermissions(Map.of("search_web", ToolLimit.SAFE, ...))`. By default, content a risky
  tool may not act on is redacted. With `MixedToolRule.REFUSE_CALLS` it stays readable, and
  you must call `layout.authorizeToolCall(name)` before you run **every** tool call; it
  throws when the call may not run. If you move model output into another request, label it
  with `layout.replyLabel()`.
- **Diagnostics:** every result has a `receipt`; the first one says what was kept, redacted
  and dropped. `CtxIr.explainCache` says why a prompt cache stopped hitting.
- **Token counts** are estimates that lean high. Correct them from billing with
  `CtxIr.calibrationPermille`. Custom tokenizers are only available from Rust.

The [adoption guide](https://github.com/100latent/ctx-ir/blob/main/docs/ADOPTING.md) covers
labels, budgets and persistence.

## Development

Build the WebAssembly file as above, then run `mvn -f java test`.
