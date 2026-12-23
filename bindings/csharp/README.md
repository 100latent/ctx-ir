# ctx-ir for .NET

C# bindings for [ctx-ir](https://github.com/100latent/ctx-ir), a context compiler for LLM
agents. You label where each piece of content came from. ctx-ir redacts or drops what the
policy forbids, fits the budget, keeps the prompt-cache prefix stable, and returns the exact
request body for Anthropic, OpenAI (Chat Completions and Responses) or Gemini.

It needs .NET 8 or later. The Rust library runs as an embedded WebAssembly module on
[Wasmtime](https://github.com/bytecodealliance/wasmtime-dotnet), whose NuGet package brings
native code for Linux, macOS and Windows on x64 and arm64.

The package is not on NuGet yet. Pack it from a clone (needs a Rust toolchain) into a folder
that your project uses as a package source:

```bash
rustup target add wasm32-unknown-unknown
cd bindings
cargo build --locked --profile wasm --target wasm32-unknown-unknown -p ctx-ir-wasm
dotnet pack csharp/src -o /path/to/local-packages
dotnet add package CtxIr --source /path/to/local-packages   # in your project
```

```csharp
using CtxIr;

var first = new ContextBuilder(Provider.Anthropic, "claude-sonnet-5-5", new Settings
    {
        Tenant = "acme",
        MaxOutputTokens = 2_048,
        IrreversibleActions = true, // redacts web content before the model can act on it
    })
    .System("sys", "You are a careful billing assistant.")
    .Tool("lookup_invoice", "Fetch an invoice by ID.",
        new { type = "object", properties = new { id = new { type = "string" } } })
    .Retrieved("kb-7", "Refunds take 5 days.", Provenance.ExternalWeb, Priority.High)
    .User("Why was invoice 42 charged twice?")
    .Compile();
// POST first.Body to https://api.anthropic.com/v1/messages

// Run the tool the model asked for, then add both sides. The cached prefix does not change.
var second = first.Layout.Append(new Turn()
    .ToolCall("call_1", "lookup_invoice", new { id = "42" })
    .ToolResult("call_1", "lookup_invoice", new { status = "duplicate" }));
```

- **Send `Body` as it is.** Parsing and re-serializing it can break the prompt cache.
- **Existing conversations** go in with `AnthropicMessages` or `OpenAiMessages`. Label tools
  that read the web by passing `Label.ExternalWeb` under the tool's name.
- **Long conversations:** when `Append` throws a `CtxIrException` whose `Kind` is `Budget`,
  call `Layout.Compact(turns, summaryId, summary)` and append again.
- **Storage:** `Layout.Json` and `new Layout(text)`.
- **Safe and risky tools in one request:** list every tool with `ToolPermissions` in
  `Settings`. By default, content a risky tool may not act on is redacted. With
  `MixedToolRule.RefuseCalls` it stays readable, and you must call
  `Layout.AuthorizeToolCall(name)` before you run **every** tool call; it throws when the
  call may not run. If you move model output into another request, label it with
  `Layout.ReplyLabel()`.
- **Diagnostics:** every result has a `Receipt`; the first one says what was kept, redacted
  and dropped. `Diagnostics.ExplainCache` says why a prompt cache stopped hitting.
- **Token counts** are estimates that lean high. Correct them from billing with
  `Diagnostics.CalibrationPermille`. Custom tokenizers are only available from Rust.

The [adoption guide](https://github.com/100latent/ctx-ir/blob/main/docs/ADOPTING.md) covers
labels, budgets and persistence.

## Development

Build the WebAssembly file as above, then run `dotnet test csharp/tests`.
