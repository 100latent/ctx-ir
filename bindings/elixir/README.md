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

# Read what came back, run the tools and add their output. The cached prefix does not change.
{:ok, reply} = CtxIr.parse_reply(first.layout, response_body)

outputs =
  for call <- reply.tool_calls do
    # Fails when the call may not run.
    :ok = CtxIr.authorize_tool_call(first.layout, call.tool_name)
    {call.call_id, run(call.tool_name, call.arguments)}
  end

{:ok, second} = CtxIr.append_reply(first.layout, reply, outputs)
# After a reply with no tool calls:
#   CtxIr.append_reply(layout, reply, [], then: CtxIr.turn() |> CtxIr.user(next_message))
```

- **Send `body` as it is.** Decoding and re-encoding it can break the prompt cache.
- **Existing conversations** go in with `CtxIr.anthropic_messages/3` or
  `CtxIr.openai_messages/3`. Label tools that read the web with
  `tool_labels: %{"fetch" => :external_web}`.
- **Long conversations:** when `CtxIr.append/3` returns
  `{:error, %CtxIr.Error{kind: :budget}}`, call `CtxIr.compact/5` and append again.
- **Storage:** `layout` is a string. Store it as it is. For a reply, store `reply.json` and
  use `CtxIr.load_reply/1`.
- **Streaming:** `CtxIr.stream_reply/1` reads server-sent events. Give each chunk to `CtxIr.push/2`, which
  returns the text to show, then call `CtxIr.finish_stream/1` for the reply.
- **Changing sources:** note the version of what you put in with `CtxIr.read_from/3`, or
  with `:sources` on a tool output. When a file or page changes,
  `CtxIr.refresh_sources/2` drops what was read from the old
  version and everything derived from it, or flags it with `CtxIr.Lineage.on_stale/2`.
  `compiled.stale` says what changed.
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

## Examples

Runnable examples live in [`examples/`](./examples):

- [`examples/compile_demo.exs`](./examples/compile_demo.exs) — compiles across all four
  provider targets, checks web redaction under `irreversible_actions`, appends a delta,
  explains cache preservation, and compacts a turn.
- [`examples/agent_loop.exs`](./examples/agent_loop.exs) — runs a 12-step agent loop that
  preserves the cached prefix and compacts automatically on budget exhaustion.

```bash
mix run examples/compile_demo.exs
mix run examples/agent_loop.exs
```

## Development

```bash
mix format --check-formatted && mix test --warnings-as-errors
```
