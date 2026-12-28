# ctx-ir for Go

Go bindings for [ctx-ir](https://github.com/100latent/ctx-ir), a context compiler for LLM
agents. You label where each piece of content came from. ctx-ir redacts or drops what the
policy forbids, fits the budget, keeps the prompt-cache prefix stable, and returns the exact
request body for Anthropic, OpenAI (Chat Completions and Responses) or Gemini.

It embeds a WebAssembly module and runs it with [wazero](https://wazero.io), so there is no
cgo and it cross-compiles like any Go package.

The module is not released yet, so `go get` does not work. Build the WebAssembly file from
a clone (needs a Rust toolchain) and point your project at it:

```bash
rustup target add wasm32-unknown-unknown
(cd bindings/go && go generate)
go mod edit -replace github.com/100latent/ctx-ir/bindings/go=/path/to/ctx-ir/bindings/go
go get github.com/100latent/ctx-ir/bindings/go   # in your project
```

```go
import ctxir "github.com/100latent/ctx-ir/bindings/go"

c := ctxir.New(ctxir.Anthropic, "claude-sonnet-5-5", ctxir.Settings{
	Tenant:              "acme",
	MaxOutputTokens:     2_048,
	IrreversibleActions: true, // redacts web content before the model can act on it
})
c.System("sys", "You are a careful billing assistant.")
c.Tool("lookup_invoice", "Fetch an invoice by ID.", map[string]any{
	"type":       "object",
	"properties": map[string]any{"id": map[string]any{"type": "string"}},
})
c.Retrieved("kb-7", "Refunds take 5 days.", ctxir.ExternalWeb, ctxir.High)
c.User("Why was invoice 42 charged twice?")
first, err := c.Compile()
// POST first.Body to https://api.anthropic.com/v1/messages

// Read what came back, run the tools and add their output. The cached prefix does not change.
reply, err := first.Layout.ParseReply(responseBody)
var outputs []ctxir.ToolOutput
for _, call := range reply.ToolCalls {
	if err := first.Layout.AuthorizeToolCall(call.ToolName); err != nil {
		return err // the call may not run
	}
	outputs = append(outputs, ctxir.ToolOutput{
		CallID: call.CallID, Content: run(call.ToolName, call.Arguments),
	})
}
second, err := first.Layout.AppendReply(ctxir.ReplyTurn{Reply: reply, Outputs: outputs})
// After a reply with no tool calls, set Then to a Turn with the user's next message.
```

- **Send `Body` as it is.** Parsing and re-serializing it can break the prompt cache.
- **Existing conversations** go in with `AnthropicMessages` or `OpenAIMessages`. Label tools
  that read the web with `map[string]ctxir.Label{"fetch": ctxir.LabelExternalWeb}`.
- **Long conversations:** when `Append` returns an error for which
  `ctxir.IsKind(err, ctxir.KindBudget)` is true, call `Layout.Compact` and append again.
- **Storage:** `Layout.String()` and `ctxir.ParseLayout(text)`; for a reply, `String()` and
  `ctxir.ParseStoredReply(text)`.
- **Streaming:** `Layout.StreamReply()` reads server-sent events. Give each chunk to `Push`, which
  returns the text to show, then call `Finish()` for the reply.
- **Changing sources:** note the version of what you put in with `c.ReadFrom("README.md", "sha-1")`, or
  with `Sources` on a tool output. When a file or page changes,
  `Layout.RefreshSources(lineage)` drops what was read from the old
  version and everything derived from it, or flags it with `OnStale(ctxir.Flag)`.
  `Compiled.Stale` says what changed.
- **Safe and risky tools in one request:** list every tool with `ToolPermissions` in
  `Settings`. By default, content a risky tool may not act on is redacted. With
  `MixedToolRule: ctxir.RefuseCalls` it stays readable, and you must call
  `Layout.AuthorizeToolCall(name)` before you run **every** tool call; it returns an error
  when the call may not run. If you move model output into another request, label it with
  `Layout.ReplyLabel()`.
- **Diagnostics:** every result has a `Receipt`; the first one says what was kept, redacted
  and dropped. `ExplainCache` says why a prompt cache stopped hitting.
- **Token counts** are estimates that lean high. Correct them from billing with
  `CalibrationPermille`. Custom tokenizers are only available from Rust.

The [adoption guide](https://github.com/100latent/ctx-ir/blob/main/docs/ADOPTING.md) covers
labels, budgets and persistence.

## Examples

Runnable examples live in [`examples/`](./examples) (run after `go generate`):

- [`examples/compile_demo/main.go`](./examples/compile_demo/main.go) — compiles across all
  four provider targets, checks web redaction under `IrreversibleActions`, appends a delta,
  explains cache preservation, and compacts a turn.
- [`examples/agent_loop/main.go`](./examples/agent_loop/main.go) — runs a 12-step agent loop
  that preserves the cached prefix and compacts automatically on budget exhaustion.

```bash
go run ./examples/compile_demo
go run ./examples/agent_loop
```

## Development

```bash
go generate && go vet ./... && go test -race ./...
```
