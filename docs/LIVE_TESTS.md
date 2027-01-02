# Live provider tests

`tests/live_providers.rs` sends real requests to OpenAI, Anthropic and Gemini, on small
made-up prompts. It costs money, so it never runs by itself: every test is `#[ignore]`d and
also needs `CTX_IR_LIVE=1`. CI compiles it and does nothing more.

Run it before a release, and after changing a provider's lowering, reply parsing or
capabilities:

```bash
CTX_IR_LIVE=1 cargo test --test live_providers -- --ignored --nocapture --test-threads=1
```

Add `anthropic::`, `gemini::`, `openai_chat::` or `openai_responses::` before the `--` to
run one provider.

| Variable | Meaning |
|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or `GOOGLE_API_KEY` | The keys. A test whose key is missing fails, so a pass means the provider answered |
| `CTX_IR_LIVE_MAX_USD` | Send nothing more once a run has cost this much (default 2) |
| `CTX_IR_LIVE_OPENAI_MODEL` | Default `gpt-6-luna` |
| `CTX_IR_LIVE_ANTHROPIC_MODEL` | Default `claude-sonnet-5-6` |
| `CTX_IR_LIVE_GEMINI_MODEL` | Default `gemini-3.6-flash` |
| `CTX_IR_LIVE_ROUNDS` | Rounds of the handwritten-prompt comparison, 1 to 9 (default 3) |

The cost is worked out from the usage each reply reports and the prices in the test file. A
model without a listed price is counted at a high one.

## What it checks

- **Tool loops**, whole and streamed: the model follows a chain of three lookups, and all
  the reasoning state it returned is in every later request.
- **Parallel calls** and their results, then another question.
- **Reasoning settings**: every setting ctx-ir says the model takes is accepted.
- **Output limits**: a reply that was cut short still parses.
- **Estimates**: no request is billed more input tokens than ctx-ir estimated.
- **OpenAI Chat Completions**: tools are tested with reasoning off, because OpenAI refuses
  them otherwise.
- **Caching**: a repeated prefix is read from the cache. For Gemini a miss is only reported,
  because Google does not promise implicit hits.
- **Comparison**: the same OpenAI and Anthropic tasks with ctx-ir and with a careful handwritten prompt.
  It reports billed cache reads and solved tasks and picks no winner; see
  [BENCHMARKS.md](./BENCHMARKS.md).
- **Anthropic**: a request after compacting in the middle of a tool loop is accepted, and the
  same request with the old thinking left in is refused.
- **Gemini**: a call without a thought signature is accepted with ctx-ir's stand-in and
  refused without it.

Models do not answer the same way every time. If a test fails on the answer rather than on
an HTTP error, run it again before looking for a bug.
