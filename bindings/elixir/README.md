# ctx-ir for Elixir

Elixir bindings for [ctx-ir](https://github.com/100latent/ctx-ir), a context compiler for LLM
agents. You label where each piece of content came from. ctx-ir redacts or drops what the
policy forbids, fits the budget, keeps the prompt-cache prefix stable, and returns the exact
request body for Anthropic, OpenAI (Chat Completions and Responses) or Gemini.

It needs Elixir 1.18 or later and has no Hex dependencies. The Rust library is a NIF that runs
on the dirty CPU schedulers, so a large context does not hold up other processes.

The package is not on Hex yet. Use it from the repository; `mix compile` builds the NIF, which
needs a Rust toolchain:

```elixir
{:ctx_ir, git: "https://github.com/100latent/ctx-ir", subdir: "bindings/elixir"}
```

```elixir
{:ok, first} =
  CtxIr.new(:anthropic, "claude-sonnet-5-5",
    tenant: "acme",
    max_output_tokens: 2_048,
    # Redacts web content before the model can act on it.
    irreversible_actions: true
  )
  |> CtxIr.system("sys", "You are a careful billing assistant.")
  |> CtxIr.tool("lookup_invoice", "Fetch an invoice by ID.", %{
    type: "object",
    properties: %{id: %{type: "string"}}
  })
  |> CtxIr.retrieved("kb-7", "Refunds take 5 days.", :external_web, :high)
  |> CtxIr.user("Why was invoice 42 charged twice?")
  |> CtxIr.compile()

# POST first.body to https://api.anthropic.com/v1/messages

# Run the tool the model asked for, then add both sides. The cached prefix does not change.
turn =
  CtxIr.turn()
  |> CtxIr.tool_call("call_1", "lookup_invoice", %{id: "42"})
  |> CtxIr.tool_result("call_1", "lookup_invoice", %{status: "duplicate"})

{:ok, second} = CtxIr.append(first.layout, turn)
```

- **Send `body` as it is.** Decoding and re-encoding it can break the prompt cache.
- **Existing conversations** go in with `CtxIr.anthropic_messages/3` or
  `CtxIr.openai_messages/3`. Label tools that read the web with
  `tool_labels: %{"fetch" => :external_web}`.
- **Long conversations:** when `CtxIr.append/3` returns
  `{:error, %CtxIr.Error{kind: :budget}}`, call `CtxIr.compact/5` and append again.
- **Storage:** `layout` is a string. Store it as it is.
- **Safe and risky tools in one request:** list every tool with `tool_permissions:
  %{"search_web" => :safe, "send_payment" => :risky}`. By default, content a risky tool may
  not act on is redacted. With `mixed_tool_rule: :refuse_calls` it stays readable, and you
  must call `CtxIr.authorize_tool_call/2` before you run **every** tool call; it returns an
  error when the call may not run. If you move model output into another request, label it
  with `CtxIr.reply_label/2`.
- **Diagnostics:** every result has a `receipt`; the first one says what was kept, redacted
  and dropped. `CtxIr.explain_cache/2` says why a prompt cache stopped hitting.
- **Token counts** are estimates that lean high. Correct them from billing with
  `CtxIr.calibration_permille/2`. Custom tokenizers are only available from Rust.

The [adoption guide](https://github.com/100latent/ctx-ir/blob/main/docs/ADOPTING.md) covers
labels, budgets and persistence.

## Development

```bash
mix format --check-formatted && mix test --warnings-as-errors
```
