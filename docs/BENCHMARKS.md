# Benchmarks

## Does ctx-ir beat a careful prompt on caching?

No. It matches one. Anyone who keeps the system prompt fixed, puts the clock in the newest
message and only ever appends gets the same prefix reuse by hand.

`tests/cache_comparison.rs` builds one conversation three ways: 12 questions, 24 OpenAI Chat
Completions requests, one tool call per question. One tool result is a web page with an
injected instruction, and the agent also holds a payment tool.

| Arm | Bytes in 24 requests | Repeats the previous request | Injected text sent |
|---|---|---|---|
| Clock at the top of the system prompt | 215,647 | 53.3% | yes |
| Careful handwritten prompt | 220,399 | 96.8% | yes |
| ctx-ir, `irreversible_actions(true)` | 239,747 | 96.6% | no |

```bash
cargo test --test cache_comparison -- --nocapture
```

How to read it:

- The first arm is a common mistake, not a fair opponent. Compare ctx-ir with the second.
- ctx-ir sends about 9% more bytes here. That is the price of its data wrappers and labels.
- "Repeats the previous request" is the shared prefix of consecutive prompts, in bytes. It is
  the most a provider could reuse, **not a cache hit rate**. Providers also apply minimum
  lengths, block sizes and expiry.
- ctx-ir withheld the web page because the test labelled it `external_web` and turned on
  `irreversible_actions`. With a wrong label it would have been sent. Withholding also costs
  something: the model cannot use the facts on that page.
- A handwritten prompt can filter web text too. ctx-ir makes that a rule applied to every
  request instead of something each call site has to remember.

## Billed cache reads and task success

`openai_chat::comparison_with_handwritten_prompt` in `tests/live_providers.rs` runs the same
lookup tasks through both arms and reports the cached tokens OpenAI billed and how many tasks
were solved. Both arms use the same model settings and a fresh prompt each round, and they
take turns going first.

Two runs on 2027-01-01 with `gpt-6-luna`:

| Run | Arm | Tasks solved | Requests | Input tokens | Read from cache |
|---|---|---|---|---|---|
| 1 | Careful handwritten prompt | 9/9 | 27 | 98,436 | 86,814 (88.2%) |
| 1 | ctx-ir | 9/9 | 27 | 102,801 | 90,519 (88.1%) |
| 2 | Careful handwritten prompt | 9/9 | 27 | 98,436 | 86,814 (88.2%) |
| 2 | ctx-ir | 9/9 | 27 | 102,801 | 90,519 (88.1%) |

Caching and task success are a tie, and ctx-ir is billed for slightly more input tokens. The
tasks are easy enough that both arms solve them all, so this shows that ctx-ir does no harm
here, not that it helps.

To run it (this costs money and needs a key):

```bash
CTX_IR_LIVE=1 cargo test --test live_providers comparison -- --ignored --nocapture --test-threads=1
```

The default is 3 rounds of 3 tasks. That is enough to spot a broken arm and far too few to
claim a small difference in task success. It covers OpenAI Chat Completions with reasoning
off, and nothing else.
