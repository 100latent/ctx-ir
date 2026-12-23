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

// Run the tool the model asked for, then add both sides. The cached prefix does not change.
var turn ctxir.Turn
turn.ToolCall("call_1", "lookup_invoice", map[string]any{"id": "42"})
turn.ToolResult("call_1", "lookup_invoice", map[string]any{"status": "duplicate"})
second, err := first.Layout.Append(&turn)
```

- **Send `Body` as it is.** Parsing and re-serializing it can break the prompt cache.
- **Existing conversations** go in with `AnthropicMessages` or `OpenAIMessages`. Label tools
  that read the web with `map[string]ctxir.Label{"fetch": ctxir.LabelExternalWeb}`.
- **Long conversations:** when `Append` returns an error for which
  `ctxir.IsKind(err, ctxir.KindBudget)` is true, call `Layout.Compact` and append again.
- **Storage:** `Layout.String()` and `ctxir.ParseLayout(text)`.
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

## Development

```bash
go generate && go vet ./... && go test -race ./...
```
