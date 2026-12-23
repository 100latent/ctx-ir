# ctx-ir for Python

Python bindings for [ctx-ir](https://github.com/100latent/ctx-ir), a context compiler for
LLM agents. You label where each piece of content came from. ctx-ir redacts or drops what
the policy forbids, fits the budget, keeps the prompt-cache prefix stable, and returns the
exact request body for Anthropic, OpenAI (Chat Completions and Responses) or Gemini.

The package is not on PyPI yet. Install it from the repository (needs a Rust toolchain):

```bash
pip install "ctx-ir @ git+https://github.com/100latent/ctx-ir#subdirectory=bindings/python"
```

```python
from ctx_ir import ContextBuilder, Turn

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

# Run the tool the model asked for, then add both sides. The cached prefix does not change.
second = first.layout.append(
    Turn()
    .tool_call("call_1", "lookup_invoice", {"id": "42"})
    .tool_result("call_1", "lookup_invoice", {"status": "duplicate"})
)
```

- **Send `body` as it is.** Parsing and re-serializing it can break the prompt cache.
- **Existing conversations** go in with `anthropic_messages(...)` or `openai_messages(...)`.
  Label tools that read the web with `tool_labels={"fetch": "external_web"}`.
- **Long conversations:** when `append` raises a `CtxIrError` whose `kind` is `"budget"`,
  call `layout.compact(turns, summary_id, summary)` and append again.
- **Storage:** `layout.to_json()` and `Layout.from_json(text)`.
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

## Development

```bash
uv venv && uv pip install maturin pytest mypy
uv run --no-project maturin develop
uv run --no-project pytest
uv run --no-project mypy python
```
