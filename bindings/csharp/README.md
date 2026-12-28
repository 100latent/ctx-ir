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

// Read what came back, run the tools and add their output. The cached prefix does not change.
var reply = first.Layout.ParseReply(responseBody);
var outputs = new List<ToolOutput>();
foreach (var call in reply.ToolCalls)
{
    first.Layout.AuthorizeToolCall(call.ToolName); // throws when the call may not run
    outputs.Add(new ToolOutput(call.CallId, Run(call.ToolName, call.Arguments)));
}
var second = first.Layout.AppendReply(reply, outputs);
// After a reply with no tool calls: AppendReply(reply, then: new Turn().User(nextMessage))
```

- **Send `Body` as it is.** Parsing and re-serializing it can break the prompt cache.
- **Existing conversations** go in with `AnthropicMessages` or `OpenAiMessages`. Label tools
  that read the web by passing `Label.ExternalWeb` under the tool's name.
- **Long conversations:** when `Append` throws a `CtxIrException` whose `Kind` is `Budget`,
  call `Layout.Compact(turns, summaryId, summary)` and append again.
- **Storage:** `Layout.Json` and `new Layout(text)`; `Reply.Json` and `Reply.FromJson(text)`.
- **Streaming:** `Layout.StreamReply()` reads server-sent events. Give each chunk to `Push`, which
  returns the text to show, then call `Finish()` for the reply.
- **Changing sources:** note the version of what you put in with `.ReadFrom("README.md", "sha-1")`, or
  with `Sources` on a tool output. When a file or page changes,
  `Layout.RefreshSources(new Lineage().Current("README.md", "sha-2"))` drops what was read from the old
  version and everything derived from it, or flags it with `OnStale(StaleAction.Flag)`.
  `Compiled.Stale` says what changed.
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

## Examples

Runnable examples live in [`examples/`](./examples) (build the WebAssembly module first):

- [`examples/CompileDemo/Program.cs`](./examples/CompileDemo/Program.cs) — compiles across
  all four provider targets, checks web redaction under `IrreversibleActions`, appends a
  delta, explains cache preservation, and compacts a turn.
- [`examples/AgentLoop/Program.cs`](./examples/AgentLoop/Program.cs) — runs a 12-step agent
  loop that preserves the cached prefix and compacts automatically on budget exhaustion.

```bash
dotnet run --project examples/CompileDemo
dotnet run --project examples/AgentLoop
```

## Development

Build the WebAssembly file as above, then run `dotnet test csharp/tests`.
