# ctx-ir for Python

Python bindings for [ctx-ir](https://github.com/100latent/ctx-ir), a context compiler for
LLM agents. You label where each piece of content came from. ctx-ir redacts or drops what
the policy forbids, fits the budget, keeps the prompt-cache prefix stable, and returns the
exact request body for Anthropic, OpenAI (Chat Completions and Responses) or Gemini.

The package is not on PyPI yet. Install it from the repository (needs a Rust toolchain):

```bash
pip install "ctx-ir-compiler @ git+https://github.com/100latent/ctx-ir#subdirectory=bindings/python"
```

The distribution is `ctx-ir-compiler` and the import is `ctx_ir`. The PyPI package `ctxir` is
an unrelated project.

```python
from ctx_ir import ContextBuilder, ToolOutput, Turn

first = (
    ContextBuilder(
        "Anthropic",
        "claude-sonnet-5-5",
        tenant="acme",
        max_output_tokens=2_048,
        irreversible_actions=True,  # redacts web content before the model can act on it
    )
    .system("sys", "You are a careful billing assistant.")
    .tool("lookup_invoice", "Fetch an invoice by ID.", {
        "type": "object",
        "properties": {"id": {"type": "string"}},
    })
    .retrieved("kb-7", "Refunds take 5 days.", "ExternalWeb", "P1High")
    .user("Why was invoice 42 charged twice?")
    .compile()
)
# POST first.body to https://api.anthropic.com/v1/messages

# Read what came back, run the tools and add their output. The cached prefix does not change.
reply = first.layout.parse_reply(response_body)
outputs = []
for call in reply.tool_calls:
    first.layout.authorize_tool_call(call.tool_name)  # raises when the call may not run
    outputs.append(ToolOutput(call.call_id, run(call.tool_name, call.arguments)))
second = first.layout.append_reply(reply, outputs)
# After a reply with no tool calls: append_reply(reply, then=Turn().user(next_message))
```

- **Send `body` as it is.** Parsing and re-serializing it can break the prompt cache.
- **Existing conversations** go in with `anthropic_messages(...)` or `openai_messages(...)`.
  Label tools that read the web with `tool_labels={"fetch": "external_web"}`.
- **Long conversations:** when `append` raises a `CtxIrError` whose `kind` is `"budget"`,
  call `layout.compact(turns, summary_id, summary)` and append again.
- **Storage:** `layout.to_json()` and `Layout.from_json(text)`; a reply has the same two.
- **Streaming:** `layout.stream_reply()` reads server-sent events. Give each chunk to `push`, which
  returns the text to show, then call `finish()` for the reply.
- **Changing sources:** note the version of what you put in with `.read_from("README.md", "sha-1")`, or
  with `sources={...}` on a tool output. When a file or page changes,
  `layout.refresh_sources(Lineage().current("README.md", "sha-2"))` drops what was read from the old
  version and everything derived from it, or flags it with `on_stale("Flag")`.
  `compiled.stale` says what changed.
- **Safe and risky tools in one request:** list every tool with
  `tool_permissions={"search_web": "safe", "send_payment": "risky"}`. By default, content a
  risky tool may not act on is redacted. With `mixed_tool_rule="RefuseCalls"` it stays
  readable, and you must call `layout.authorize_tool_call(name)` before you run **every**
  tool call; it raises when the call may not run. If you move model output into another
  request, label it with `layout.reply_label()`.
- **Diagnostics:** every result has a `receipt`; the first one says what was
  kept, redacted and dropped. `explain_cache(first.cache, second.cache)` says why a prompt cache stopped hitting.
- **Token counts** are estimates that lean high. Correct them from billing with
  `calibration_permille`. Custom tokenizers are only available from Rust.

The [adoption guide](https://github.com/100latent/ctx-ir/blob/main/docs/ADOPTING.md) covers
labels, budgets and persistence. Names such as `"P1High"` are the same as in Rust.

## Examples

Runnable examples live in [`examples/`](./examples):

- [`examples/compile_demo.py`](./examples/compile_demo.py) — compiles across all four
  provider targets, checks web redaction under `irreversible_actions`, appends a delta,
  explains cache preservation, and compacts a turn.
- [`examples/agent_loop.py`](./examples/agent_loop.py) — runs a 12-step agent loop that
  preserves the cached prefix and compacts automatically on budget exhaustion.

```bash
python examples/compile_demo.py
python examples/agent_loop.py
```

## Development

```bash
uv venv && uv pip install maturin pytest mypy
uv run --no-project maturin develop
uv run --no-project pytest
uv run --no-project mypy python
```
