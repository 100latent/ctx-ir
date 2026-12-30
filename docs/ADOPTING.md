# Adopting ctx-ir

This guide is for an application or agent runtime that already builds prompts and wants
ctx-ir to do it instead. It covers how to describe your content, how to run a
multi-turn agent loop, budgets, persistence, and how to move an existing context
pipeline over without a flag day.

## What ctx-ir does for you

You give ctx-ir everything that *could* go into a request, labelled with where it came
from and how much it matters. ctx-ir:

1. **Applies information-flow control (IFC).** Content is admitted, redacted or refused
   according to the attempt's policy. With `irreversible_actions` on, anything from the
   web is replaced by a digest-and-shape stub before the model can act on it, including
   tool-call arguments, IDs and tool names.
2. **Fits a budget.** Required content is checked first and fails closed. Optional content
   is water-filled across facts, memory and history by priority, and the newest turn is
   always kept. After lowering, the real request is measured again; if it runs over,
   ctx-ir recompiles with room held back.
3. **Lays out a cache-stable prefix.** Tools, tenant policy, role instructions and facts
   (all trusted) come first, then mission memory and retrieved data, then history. Adding a
   turn never changes the prefix, so provider prompt caches keep hitting. Anthropic cache
   breakpoints are placed for you.
4. **Lowers to the provider's wire format** for Anthropic Messages, OpenAI Chat
   Completions, OpenAI Responses and Gemini `GenerateContent`, and validates the result
   against each provider's rules before you send it.

It does no I/O. You send `L3WireArtifact::wire_body` with your own HTTP client.

## Describing your content

Use `ContextBuilder` (see the README quickstart). Each method picks a label; the label is
what IFC and the zone layout act on, so choose by **where the content came from**, not by
what it says.

| Content | Method | Lands in |
|---|---|---|
| Your own system prompt | `system` | system (Zone 2) |
| Tenant or org rules | `org_policy` | system (Zone 1) |
| Facts your app has verified | `fact` | system (Zone 3) |
| Tool definitions | `tool` | tools (Zone 0) |
| Memory your app wrote | `memory` | first user message (Zone 4) |
| Search results, fetched pages, documents | `retrieved` with `ProvenanceOrigin::ExternalWeb` | first user message (Zone 4), wrapped in `<retrieved-data>` |
| What the user typed | `user` | history |
| Earlier model output | `assistant`, `tool_call`, `reasoning` | history |
| Tool output | `tool_result`, or `tool_result_with_label(.., SecurityLabel::external_web())` for tools that read the web | history, wrapped in `<retrieved-data>` |

Only `TrustedDeterministic` content can reach the system zones. Anything else is placed in
user-role messages and escaped, so retrieved text cannot pose as instructions.

Rules of thumb:

- If a tool can return text an outsider controls (web fetch, search, email, tickets), label
  its results `external_web`. With `ImportLabels::with_tool_label` you can do this per tool
  when importing.
- When policy refuses an older history turn (for example web content under
  `NoExternalContent`), that turn and everything before it are left out and listed in the
  receipt. If it refuses the newest turn, the compile fails.
- Turn on `irreversible_actions` for any attempt that can spend money, send messages or
  change data. That is what makes web content get redacted. If the request also has tools
  that need web text, see [Safe and risky tools](#safe-and-risky-tools-in-one-request).
- `TurnGroup::aggregated_label` is a *floor*: every part in the group is judged at least
  that tainted. The builder and importers leave it at bottom. Raise it only when a whole
  turn should be treated as tainted.

From Python, TypeScript, Go, Java, Kotlin, C# or Elixir, the [bindings](../bindings) offer the same methods, and the rest
of this guide applies except where it plugs in a custom tokenizer.

## Sensitivity and privacy caveats

Each label also carries a disclosure tier (`DisclosureScope`): `Public`, `Internal` (the
builder's default), `TenantRestricted`, `Confidential` and `Secret`. Map your own
classification onto it, and add caveats to the policy for who will read the request:

| Need | Policy |
|---|---|
| Credentials, keys, anything whose digest matters | label it `Secret`; no policy ever admits it |
| The recipient may only see what could be published | `Caveat::DisclosableOnly` (`Public` only) |
| Cap sensitivity at some tier | `Caveat::MaxDisclosure(tier)` |
| No content from outside your trust boundary | `Caveat::NoExternalContent` (excludes `OutsideSupplied` and `ExternalWeb`) |
| Cap provenance at some origin | `Caveat::MaxProvenance(origin)` |
| A hired model, vendor or contractor agent | `hired_delegation: true` plus one side: `NoExternalContent` (it gets private content) or `DisclosableOnly` (it gets outside content). Never `Confidential`, never both |

Label content from a vendor, partner or hired agent `SecurityLabel::outside_supplied()`
(provenance `OutsideSupplied`), and web content `external_web()`. With the builder, set
`disclosure(DisclosureScope::Public)` when the content it labels itself may go outside
the organization, and use `caveat(..)` and `hired_delegation(..)` for the policy.

The rules hold for the whole attempt, not just at first compile: alternate forms,
`append_delta`, `compact_turns` and every stored plan or layout are checked against them
before lowering. If a compaction summary was written from more than the compacted turns,
pass the label of what else it read to `compact_turns_with_sources`.

## Safe and risky tools in one request

`irreversible_actions` is one switch for the whole request: with it on, nothing may read
web text. To let some tools use web text and keep others away from it, list every tool
the request offers:

```rust,ignore
use ctx_ir::permissions::{MixedToolRule, ToolPermissions};

let builder = builder.tool_permissions(
    ToolPermissions::new()
        .safe("search_web")     // may act on anything
        .risky("send_payment")  // may not act on vendor or web content
        .when_mixed(MixedToolRule::RefuseCalls),
);
```

One model reads the whole request, so web text shown for `search_web` can also steer a
call to `send_payment`. Marking the text as untrusted does not prevent that. When both are
present, `when_mixed` picks what gives:

| Rule | Web text | Risky tool | Enforced by |
|---|---|---|---|
| `RedactContent` (default) | redacted | callable | the compiler alone |
| `RefuseCalls` | readable | refused | your code, by calling `authorize_tool_call` (or `Session::authorize_tool_call`) |

You can also cap the highest disclosure tier visible when calling a tool with
`ToolPermissions::max_disclosure(tool, DisclosureScope::...)`.

Under `RefuseCalls`, ask before you run **every** tool call — prefer
`session.authorized_tool_calls(&reply)` (or `session.authorize_tool_call(name)`), which
checks against the exact layout snapshot from the last render so post-render appends
cannot cause TOCTOU drift:

```rust,ignore
let (allowed, refused) = session.authorized_tool_calls(&response);
for call in allowed {
    run(call);
}
for (call, refusal) in refused {
    return_tool_error(call, refusal.to_string());
}
```

The tool definitions stay in the request when a call would be refused, so web text
arriving mid-loop does not break the cached prefix. To act after reading, compile a new
request with `RedactContent`, or ask a person to approve the call. The labels matter
then: the model's notes on a web page are redacted in the new request only if they carry
the label of what the model read. The [response parser](#reading-the-reply) sets it, on the
calls and their results too. If you build turns yourself, use `response::output_label`.

This does not protect against:

- code that skips the check, or asks a different layout from the one that produced the
  response;
- wrong labels, such as a model reply left at the builder's default label;
- a tool wrongly marked safe. The limits cover what may influence a call, not what the
  call sends out: a "safe" fetch can still leak private data in its URL;
- tools the provider runs itself (use `ServerTool` so `ctx-ir` validates egress and taints replies when external web or remote MCP content is reachable), which run before you see a response;
- web text misleading a person who reads the answer;
- the little a redacted stub keeps: digests, sizes, field counts and listed tool names.

## Importing existing conversations

`import` provides four provider importers that turn a stored message list into turn groups:

- `import::import_anthropic_messages` (with optional `system`)
- `import::import_openai_chat`
- `import::import_openai_responses` (with optional `instructions`)
- `import::import_gemini_contents` (with optional `systemInstruction`)

A new group starts at each user message with text; tool results join the group of the
call they answer. Anthropic `thinking` and `redacted_thinking` blocks, OpenAI Responses
reasoning items, and Gemini thought signatures become reasoning parts. Supported image,
PDF, and audio blocks are kept as validated `ContentAtom::MediaRef` atoms; other
unmodeled items are refused with `ImportError::UnsupportedContent` rather than silently
dropped. Images keep their data or URL and are re-sent as the target provider's native
image block.

## Images, PDFs, and audio

Attach an image with `ContentAtom::image_bytes(mime, &bytes)`,
`ContentAtom::image_base64(mime, data)` or `ContentAtom::image_url(url, mime, dims)`, then
add it via `ContextBuilder::{user_image, user_image_with_detail, user_pdf, user_pdf_url,
user_audio}` (all honor `.disclosure(...)`), or pass it to `retrieved`, `memory` or
`tool_result`. PNG, JPEG, GIF and WebP are accepted (Gemini takes no GIF). Each provider
gets its own image block; Chat Completions tool messages and Gemini function responses
take text only, so an image returned by a tool reaches those two as its descriptor — on
Gemini 3 and later, enable `ContextBuilder::multimodal_tool_responses(true)` to send
images inside function responses natively. `MediaSource::Base64` and
`MediaSource::Url` carry optional `ImageDetail` (`Auto`, `Low`, `High`) and PDF
`page_count` metadata (constructed with `MediaSource::base64` / `url` and
`with_detail` / `with_page_count`).

PDFs and audio clips are attached with `ContentAtom::pdf_bytes(bytes, page_count)` and
`ContentAtom::audio_bytes(mime, bytes)` (`audio/mpeg`, `audio/wav`, `audio/ogg`,
`audio/mp4`, `audio/webm`, `audio/flac`), with format sniffing, size limits, and
conservative token floors. See [docs/COOKBOOK.md](./COOKBOOK.md) for streaming,
`tiktoken-rs`, HMAC-signed `SessionSnapshot` persistence, subagent forking, and gateway
presets (`TargetCapabilities::{openai_compatible, anthropic_bedrock, anthropic_vertex}`).

Base64 data is checked against the descriptor, so a receipt's digest names the bytes that
were sent. Images are budgeted by size, not by base64 length: give `image_dims` for a URL
image when you know it, or it is budgeted at 4,784 tokens. Models that bill images at
higher rates than current Claude, GPT and Gemini models (gpt-4o-mini, gpt-4.1-mini and
-nano, Gemini at `MEDIA_RESOLUTION_ULTRA_HIGH`) need a larger `media_tokens_estimate`.
Under `irreversible_actions`, web images, PDFs, and audio are redacted like web text:
neither their bytes nor their URL reach the request.

## Agent loops

`session::Session` holds the context of one loop:

```rust,ignore
let (mut session, request, receipt) = Session::start(&input, oracle)?;
loop {
    let body = send(&request.wire_body)?;             // your HTTP client
    let response = session.response_context().parse(&body)?;
    let outputs = run_tools(response.tool_calls())?;  // one `ToolOutput` per call
    session.append_response(&response, &outputs)?;
    if outputs.is_empty() { break; }                  // the model has answered
    (request, step_receipt) = session.render()?;
}
```

- `append_response` adds the model's reply and its tool outputs as one turn. `append` adds
  any other turn, such as the user's next message (`next_turn()` builds one).
- Both apply IFC to the new turn, leave Zones 0-4 byte-identical (the
  `KeptPrefixReport` proves it) and fail if the budget would be exceeded.
- `compact` replaces the oldest turns with a summary you supply. The summary inherits the
  taint of what it replaces. A reconciled fact replaces the earlier version with the same
  fact or unit ID, unless that version is more trusted.
- `render` lowers, validates and measures the request. Call it only when the model should
  answer next: a conversation that ends with an assistant message is refused for Claude
  4.6 and later. Its `StepReceipt` records the size, the taint, `visible_label` and what
  the provider's prompt cache can reuse from the request before.
- `render_gemini_cached_split(name, ttl)` lowers the layout as a Gemini explicit
  `cachedContent` prefix/suffix split.
- `authorize_tool_call(name)` authorizes a tool call against the exact layout snapshot
  from the last render (preventing TOCTOU drift after subsequent appends or refreshes).
- `erase(&key_ids, &subjects)` transitively removes encrypted/subject-scoped content from
  the live session.
- `tighten_policy(tighter)` monotonically strengthens flags, caveats, or tool permissions
  and recompiles from the current layout (refusing any attempt to loosen them).
- `fork(&spec)` spawns a privilege-attenuated `L0ContextInput` for a subagent.
- `observe_usage` and `apply_calibration` feed billed provider `TokenUsage` back into the
  session's oracle without compound scaling.

When the conversation no longer fits, `append`, `append_response` or `render` returns an
error whose `budget_shortfall()` is `Some`, with the tokens needed and available. Compact
and try again. Every other error is a failure to report. A step that fails leaves the session as
it was, so a turn that failed to append has to be appended again after compacting.

`session.layout()` is what to store between turns, and `Session::from_layout` resumes from
it. The functions underneath (`l2::append_delta`, `l2::compact_turns`,
`l3::compile_l2_to_l3_checked`) take and return layouts. They are internals: they need the
`unstable-internals` feature and can change in any release.

See `examples/agent_loop.rs`.

### Reading the reply

`response::ResponseContext::from_layout(&layout)` parses the reply to the request that
layout was lowered into. Use that exact layout, because the reply is labelled with what the
model could read in it. A `Session` keeps that context for the last request it rendered
(`response_context()`), and its `append_response` does the last two steps below.

- `parse(&body)` takes a whole JSON body. `stream()` takes server-sent event bytes in pieces
  of any size and returns text to show as it arrives; `finish()` gives the same result as
  `parse`, or `IncompleteStream` if the connection closed early.
- With per-tool limits set, call `session.authorize_tool_call(name)` (or
  `layout.authorize_tool_call(name)` on the layout the request was lowered from) just
  before running each tool. The parser does not check them. `Session::authorize_tool_call`
  checks the snapshot captured at the last render, avoiding TOCTOU drift.
- Run the calls in `tool_calls()`, then pass one `ToolOutput` per call to `into_turn` and the
  turn to `append_delta`. Label the output of a fetch or search tool with
  `SecurityLabel::external_web()`.
- Calls in a reply that was cut short or refused are not returned
  (`discarded_tool_calls` counts them). Check `stop_reason`.
- Everything the model wrote gets `output_label`: a summary of a web page is itself web
  content, so it is redacted wherever the page would be. Content that was already redacted
  in the request does not count. For imported or hand-built history, call
  `label_model_output`, since those paths label assistant text as user input.
- `usage` has the same meaning for every provider: `input_tokens` includes cached tokens and
  `output_tokens` includes reasoning. `Calibration::observe` turns it into a scale for
  `FramingAwareOracle::scaled`.
- Provider-executed server-tool exchanges (`ModelResponse::server_tool_exchanges` /
  `ServerToolExchange`) and grounding/search citations (`ModelResponse::citations` /
  `Citation`) are captured on the parsed reply. When citations are present or an exchange
  can read external web or remote MCP content (`ServerToolExchange::taints_external_web`),
  the reply is automatically tainted `SecurityLabel::external_web()`.

Generated audio and unsupported block kinds are refused with `UnsupportedContent`.
Only one choice or candidate per reply is supported.

### When to compact

Ask `Session::compaction_advice` before each append (`compaction::compaction_advice` for a
layout you manage yourself). Pass
`oracle.measure_turn(&turn)` as the incoming tokens, or an allowance for the next turn:

```rust,ignore
let settings = CompactionSettings::default();
let incoming = session.oracle().measure_turn(&turn);
if let Some(plan) = session.compaction_advice(&settings, incoming)?.plan {
    let summary = summarize(session.layout(), plan.compact_count, plan.summary_max_tokens);
    session.compact(plan.compact_count, id, summary, &SecurityLabel::bottom(), facts)?;
}
```

`advice.urgency` is `Recommended` from 80% of the usable budget and `Required` when the
append would fail. By default the plan compacts down to 50%, keeps the newest four turns
and sets aside 1,024 tokens for the summary; change these in `CompactionSettings`. Check
these fields of the plan:

- `covers_latest_user_turn`: the summary replaces the request being worked on, so it must
  restate it. This is normal in a long tool loop that answers one message.
- `summary`: `Redacted` means the compacted turns hold web content and the policy allows
  irreversible actions, so the model will not see your summary. The advice avoids this
  when a smaller compaction is enough.
- `drops_reasoning`: compacting removes thinking blocks from the turns it keeps. Recent
  Claude models refuse them with a 400 once the history before them has changed, so
  `compact_turns` drops them for every Claude model with adaptive thinking. In an open tool
  loop the model goes on without that reasoning.
- `makes_room`: false when compaction alone cannot fit the incoming content.

`plan` is `None` over the trigger when compacting would free little, for example because
the prefix itself fills the budget.

### Source versions and dependencies

Tell ctx-ir which version of a source each item was read from, and what was derived from
what, and it removes or flags content that has gone out of date. Versions are opaque
strings: a content hash, an ETag or a commit all work.

```rust
use ctx_ir::builder::ContextBuilder;
use ctx_ir::l0::{FactStatus, PriorityTier, ProviderTarget};
use ctx_ir::FramingAwareOracle;
use ctx_ir::lineage::Lineage;

let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-opus-5-5")
    .fact("price", "The price is 10.", FactStatus::Verified)
    .read_from("db/prices", "rev-1")
    .memory("margin", "The margin is 3.", PriorityTier::P1High)
    .derived_from(["price"])
    .user("Can we discount?")
    .build()?;
let oracle = FramingAwareOracle::for_target(&input.target_model);
let layout = ctx_ir::compile(&input, &oracle)?.layout;

// Later in the run the prices change.
let update = Lineage::new().current("db/prices", "rev-2");
let (layout, report) = layout.refresh_sources(&update, &oracle)?;
assert_eq!(report.dropped.len(), 2); // the price, and the margin derived from it
# let _ = layout;
# Ok::<(), Box<dyn std::error::Error>>(())
```

If the current versions are known before compiling, pass them with
`ContextBuilder::lineage`. After `append_delta`, call `refresh_sources` with
`Lineage::read` for the new parts to record where they came from.

`Session::refresh_sources` does the same for a session, and `StepReceipt::stale` lists what
is dropped or flagged so far. If the notice does not fit, the error is an over-budget one
(`budget_shortfall`), so compact and try again. If you use tool permissions, authorize the
calls in a response before refreshing, on the layout that produced it.

- `StaleAction::Drop` (the default) removes stale content, so the provider's cache is lost
  from the first removed item on. Stale history parts become a short stub. Claude models
  with adaptive thinking also lose the thinking blocks after that point, because they
  refuse them once earlier content has changed. A stale
  instruction, policy, tool or safety constraint fails with `CompileError::StaleRequired`
  instead, because leaving it out silently would be worse.
- `StaleAction::Flag` keeps the content and appends a notice that names it, so the cached
  prefix survives. The model can still see the old content and has to heed the notice.

ctx-ir does not work out dependencies itself. An assistant message is tied to a tool
result only if you record it with `Lineage::derived`. The exception is a compaction
summary, which is recorded as derived from everything it replaces, so it goes stale when
one of those sources changes. A source whose current version you never set counts as
unchanged. If you rebuild the input from scratch, start from `layout.lineage()` so that
earlier invalidations carry over.

### Reasoning replay

Providers want their own reasoning state back, unchanged, in the next request. Reasoning
parts (`TurnPartRole::AssistantReasoning`) hold it, and the `replay` module lists their
shapes. The response parser creates them; you do not need to build them by hand.

- **Anthropic**: `thinking` and `redacted_thinking` blocks.
- **OpenAI Responses**: whole reasoning items, when they carry `encrypted_content`. Current
  models return it by default; for a server that does not, set
  `extra_param("include", json!(["reasoning.encrypted_content"]))`. Message phases and the
  model's own spelling of tool arguments go back too. Requests do not set `store`, which
  OpenAI defaults to true; set `extra_param("store", json!(false))` if it should not keep them.
- **Gemini**: thought signatures, on the part they came with. Gemini 3 and later answer a
  tool loop without them with a 400. A call that has none (imported from another model, built
  by hand, or redacted) carries Google's documented stand-in,
  `skip_thought_signature_validator`. Gemini 3 calls and responses also carry their `id`.
- **OpenAI Chat Completions** has no field for reasoning, so none is sent.

Reasoning is dropped, not refused, when the target is a different provider or when IFC would
have to redact it. A readable summary with no provider state is kept for you but never sent.

Claude and newer OpenAI models tie reasoning to everything before it. OpenAI drops reasoning
after history that changed. Recent Claude models (Opus 5.6 and Sonnet 5.6 among them) can
answer with a 400 instead, so when a compile leaves out old turns for budget or policy, the
kept turns go to Claude models with adaptive thinking without their thinking blocks. Extending
a layout with `append_delta` keeps them. Changing the system prompt, tools, facts or data
between compiles of the same conversation has the same effect at the provider, and ctx-ir
cannot see that: remove the earlier reasoning parts yourself when you do.

## Budgets and tokenizers

Use `FramingAwareOracle::for_target(&input.target_model)`. It renders each unit the way
the compiler does (XML escaping, canonical JSON, `<retrieved-data>` wrappers) and counts
the text with a per-provider `tokens::HeuristicCounter`: words, digit groups,
punctuation, whitespace, CJK and other scripts are charged at rates tuned for OpenAI
`o200k`, Claude and Gemini, so an escape-heavy JSON tool result costs more per byte than
prose. It also adds each provider's framing (`tokens::WireFraming`): per message, per
tool, and Anthropic's ~350-token tool-use system prompt when tools are present.
`measure_wire` decodes the final JSON body and counts only billed content (not `model`,
`max_tokens`, `cache_control`, signatures and other settings). `FramingAwareOracle::default()`
uses the highest rates of every provider.

The heuristic is not a tokenizer. Its rates lean high, since the budget must not be
overrun. `tests/token_calibration.rs` checks every profile against exact counts on 43 samples
(prose, code, JSON tool results, logs, hashes, base64 and some twenty languages), saved from
`o200k_base`, the Gemma 3 tokenizer and Anthropic's `count_tokens` endpoint. In total they
come out about 1.2x the exact count for OpenAI and Gemini and 1.3x for Claude. English prose
is up to 1.8x for Claude, because German or Polish words cost that much and the heuristic
cannot tell the languages apart. The OpenAI and Gemini profiles are low on a few languages
(Polish, Finnish, Swedish, Greek and, for OpenAI, Italian, Turkish and Vietnamese), by up to
26%: use an exact tokenizer or a scale for those. `scripts/token_calibration.py` saves new
counts. To tighten the estimate:

- plug in an exact tokenizer with `FramingAwareOracle::with_counter(Arc::new(my_counter),
  WireFraming::for_provider(p))`, where `my_counter` implements `tokens::TokenCounter`
  (for example over `tiktoken` for OpenAI models, or the built-in zero-dependency
  `tokens::BpeCounter` given a merge table);
- or calibrate from billing: `oracle.scaled(tokens::calibration_permille(estimated,
  usage.input_tokens))`, with `estimated = oracle.measure_wire(&artifact.wire_body)` and
  the largest ratio seen over recent requests;
- or implement `MeasureOracle` yourself, for example over a token-count endpoint.

`measure_wire` is the one that matters most: it measures the final request, and
`compile_to_l3` uses it to recompile (up to `MAX_BUDGET_RETRIES` times) when the estimate
was low. `tokens::ByteRatioCounter` keeps the old 4-bytes-per-token estimate.

### A group with its own cap

Optional content is normally filled by priority, and filling a zone stops at the first item
that does not fit. That suits ranked content. It does not suit a short, ordered selection
you made yourself, such as the brief, handover notes and memory an agent starts with, where
one long note should not cost the shorter ones after it their place. Pin those as a group:

```rust
let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
    .system("brief", "Close the March books.")
    .memory("handover", "Accruals are posted.", PriorityTier::P1High)
    .memory("lesson", "Post reversals last.", PriorityTier::P1High)
    .pinned_group(["brief", "handover", "lesson"], 4_000)
    .user("Begin.")
    .build()?;
```

- Required units in the group take up its cap first. If they measure over it, the compile
  fails with `CompileError::PinnedGroupOverCap`; compacting history does not help.
- Each optional unit, in the order you gave, is then kept whole if it fits what is left of
  the cap and of the budget. If it does not, it is left out, listed in the receipt, and the
  next one is tried. Alternate forms are not used. Policy still comes first: it can refuse
  a unit or replace it with a redacted stub, which then counts at the stub's size.
- What the group does not use goes to the other content.

Leave room for the whole cap after overhead and other required content. With less, a larger
budget can admit a long unit early in the group and so leave out a shorter one that a
smaller budget kept. The group applies to the compile you pass it to and is not stored in the layout.

`max_output_tokens` and the reasoning reserve (below) are set aside before anything else is
admitted. The request's output limit is their sum on every provider, because providers
count reasoning against it.

## Reasoning

`TargetModelSpec::reasoning` says how much the model should reason:

| Setting | Builder | Reserved for reasoning |
|---|---|---|
| `Reasoning::ProviderDefault` | (default) | nothing |
| `Reasoning::Off` | `reasoning_mode(Reasoning::Off)` | nothing |
| `Reasoning::Effort(level)` | `reasoning_effort(level)` | 1,024 (minimal) to 65,536 (max) tokens |
| `Reasoning::Budget(tokens)` | `thinking_budget(tokens)` | the budget |

ctx-ir maps the setting to the field each model takes. A setting the model has no
equivalent for, such as turning reasoning off on a model that always reasons, fails with
`L3Error::UnsupportedReasoning` instead of being dropped or changed. What each model
accepts is in `TargetCapabilities::{effort_levels, can_disable_reasoning}`; override those
for a model ctx-ir has wrong.

In Chat Completions, OpenAI answers a request that has tools with a 400 unless reasoning is
off (checked 2026-12-24: an explicit effort from GPT-5.4 on, and the default too from GPT-5.6
on). GPT-6 Astra and GPT-6.1 Sol cannot turn it off, so they take no tools there. ctx-ir does
not check this, since other servers with the same API may accept it. Use
`ProviderTarget::OpenAiResponses` for reasoning with tools, or `Reasoning::Off`.

`ProviderDefault` reserves nothing, but many current models reason by default and count it
against the output limit. Set an effort, or a larger `max_output_tokens`, for those.

## Receipts and cache diagnostics

`ctx_ir::compile` does what `compile_to_l3` does and also returns the layout and a
`CompilationReceipt`. The receipt lists each kept unit with its zone, token estimate and
whether it was redacted; every omission with its reason; the budget split; the final
request measured with your oracle; and how many budget retries ran. It serializes with
serde, so you can log it next to the provider's response. It is a record built from the
compiler's own output, not a signed attestation.

`receipt.cache` is a `CacheFingerprint`: digests of the request settings, each prefix
zone and each history entry. Keep the previous one and call
`receipt::explain_cache(&previous, &next)` to see why a prompt cache stopped hitting:

```rust,ignore
let explanation = explain_cache(&last.receipt.cache, &now.receipt.cache);
if !explanation.prefix_preserved() {
    log::info!("cache break: {}", explanation.summary());
}
```

It names the first change (a different model, changed settings, a changed zone, or a
rewritten history entry) and how much is still reusable. Appending turns with
`append_delta` always preserves the prefix; recompiling from L0 preserves it only when
nothing ahead of the new turn changed. Providers add their own rules (minimum cacheable
length, breakpoints, expiry), so a preserved prefix is required for a hit, not a promise
of one. A `Session` makes this comparison for you (`StepReceipt::cache_change`); for a
layout you manage yourself, use `CacheFingerprint::of(&layout)`.

## Cache profiles and target capabilities

`ContextProfile` decides how the six zones are cut into cache segments. The zone order
never changes (trusted content first, then data, then history), but the profile picks
which segment ends get a breakpoint and in what order, and which segments identify a
cache group. The default, `ContextProfile::standard()`, breaks at the end of the system
prompt, the end of the instructions, the end of the data zone and the tools, in that
priority. `ContextProfile::two_segment()` treats the whole prefix as one segment, which
is a useful baseline when measuring cache hit rates. Extended retention durations are
configured via `CacheTtl` (`Default`, `Anthropic1h`, `OpenAi24h`). Set a profile with
`ContextBuilder::context_profile`.

`TargetCapabilities::for_target` holds the provider facts the planner needs: how many
explicit breakpoints (Anthropic: 4, one kept for the rolling history breakpoint), the
lookback window, the minimum cacheable prompt length per model, and whether the request
takes a routing key. If a provider changes a limit, or an OpenAI-compatible server lacks a
feature, change the field and set the result with `ContextBuilder::capabilities` (stored as
`TargetModelSpec::capabilities`). Lowering, the cache plan and the receipt then all use it.
`validate_wire_artifact` still holds Anthropic requests to 4 breakpoints.

`cache::plan_cache` combines the two into a `CachePlan`, which is also in every
receipt (`receipt.cache_plan`). It keeps two digests apart: `content_digest` changes
with any byte of the prefix and is what audits check, while `reuse_key` depends only on
the stable segments plus tenant and model. OpenAI requests send the reuse key as
`prompt_cache_key`, so requests that share tools and instructions route to the same
cache even when their facts or retrieved data differ. `below_minimum` tells you when the
prefix is too short for the provider to cache at all.

## Request settings

`temperature`, `top_p` and `stop_sequences` are mapped to each provider's field names
(inside `generationConfig` for Gemini). Strict JSON-schema responses use
`StructuredOutput` (`ContextBuilder::structured_output`), and tool-selection policy uses
`ToolChoice` (`ContextBuilder::tool_choice`). Other top-level fields, such as `metadata`
or `service_tier`, go through `extra_param`. A key ctx-ir writes itself (`model`,
`messages`, `tools`, token limits, thinking, and format fields when `structured_output`
is set) is rejected rather than overridden.

## OpenAI-compatible servers and open models

OpenAI lowering sends the trusted instructions (Zones 1-3) as one `developer` message per
block, OpenAI's recommended role for its own models. Servers that speak the OpenAI format
for open models (vLLM, SGLang, llama.cpp and gateways in front of them) render the
messages through the model's chat template, and most templates know only `system`. Some
skip a `developer` message without an error (Qwen 3, GLM), others raise one (Qwen 3.5,
Mistral). vLLM 0.34 and later rewrite `developer` to `system` themselves; earlier versions
do not.

For those servers, set the instruction role to `system`:

```rust,ignore
use ctx_ir::{builder::ContextBuilder, l0::{InstructionRole, ProviderTarget}};

let input = ContextBuilder::new(ProviderTarget::OpenAI, "glm-5.3-flash")
    .instruction_role(InstructionRole::System)
    .system("sys", "You are a build agent.")
    .user("Fix the failing parser test.")
    .build()?;
```

The instructions then go in one leading `system` message, blocks separated by a blank
line, which templates that take `system` only first or only once also accept. The message
is one envelope slot whose `producer_ref` lists every block's producer (`a+b+c`). The
setting lives on `TargetModelSpec::instruction_role`, applies to both OpenAI wire formats,
and is ignored for Anthropic and Gemini.

`scripts/chat_template_check.py` renders requests from both settings through the GLM-5.3
Flash, Qwen 3, Qwen 3.5, Llama 3.1, Mistral Small 3 and Gemma 3 templates, as sent and
with vLLM 0.34's rewriting, and checks that every message reaches the prompt. Gemma 3's
template also requires strictly alternating user and model turns and has no tool role,
which a request with Zone 4 items or tool results does not meet; that is not covered yet.

### Requests with only instructions

A request with instructions, facts and tools but no Zone 4 data and no history (a task
brief, say) has no user turn. Anthropic and Gemini reject such a request, and many chat
templates raise an error or drop the system prompt, so lowering fails with
`L3Error::EmptyConversation`. Set an opening turn to send instead:

```rust,ignore
let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
    .system("brief", "Upgrade the parser to the 2026 grammar and open a pull request.")
    .opening_turn("Begin.")
    .build()?;
```

The opening turn is a trusted user message sent only when there is no conversation,
including when budgeting dropped all of it. Its tokens are always counted in the fixed
overhead.

## Sending or storing a request

`L3WireArtifact` holds the request and the data to audit it: the envelope, the decoded
segments and where each one came from. To pass on only what is sent, use
`artifact.request()` or `into_request()`, which give a `WireRequest` (provider, body,
digest). Bodies and segments serialize as text. Artifacts stored by earlier versions, which
wrote them as arrays of numbers, still load.

## Persisting layouts and auditing

A long-running agent can store its layout between turns with `stored::to_json(session.layout())`
and load it with `stored::from_json`, then resume with `Session::from_layout`. To preserve
the full session state (last cache fingerprint, usage `Calibration`, and `l0_digest`), use
`stored::to_session_json(&session.snapshot())`, `stored::from_session_json`, and
`Session::from_snapshot` (`SessionSnapshot`). When you need authentication across an
untrusted storage boundary, wrap the layout or session with `stored::to_hmac_signed_json` /
`stored::to_hmac_signed_session_json` (or callback-verified `stored::to_signed_json`) and
verify it before loading with the matching `from_*signed*_json` helper.

The stored form carries a version. A release reads the older versions it still supports,
and returns `StoredLayoutError::UnsupportedVersion` for any other: compile the context
again in that case. Layouts saved without a version, by plain serde, also need a
recompile.

Every load re-checks the layout: redacted content must still be in redacted form, tool
definitions and system zones must be trusted, the policy must match its digest, the prefix
must match its digest, each history entry must match the source it was rendered from, the
attempt taint must cover every label, and no stale item may be left undealt with.

Unsigned checks catch accidental or partial edits. They do not authenticate: someone who
can rewrite an unsigned stored layout wholesale can make it consistent. Use
`to_signed_json` / `from_signed_json` or keep stored layouts where you trust the writer.

For independent gateway attestation and post-erasure verification, the `audit` module
(behind `unstable-internals`) builds canonical `AuditManifest`s (`build_audit_manifest`,
`Session::audit_manifest`), attests forwarded bytes (`attest_gateway_forwarding`), verifies
canonical rebuild and system trust boundaries (`verify_independent_audit`), and supports
transitive crypto-shredding (`plan_erasure`, `shred_bundle`, `verify_shredded_audit`).

## Moving an existing pipeline over

Most homegrown context pipelines have the same stages. They map onto ctx-ir like this:

| Your stage | ctx-ir |
|---|---|
| Gather sources | build `SourceUnit`s (or use `ContextBuilder`), one per source, with a label |
| Rank and filter | `Retention::Optional { tier, score_bp, zone_hint }` plus IFC; ctx-ir does the dropping |
| Budget | L1 (`compile_l0_to_l1`), with your tokenizer behind `MeasureOracle` |
| Format and compile | L2 layout and L3 lowering |
| Validate | `validate_wire_artifact`, which `compile_to_l3` runs for you |

Run it in shadow first. Keep your pipeline serving traffic, compile the same inputs with
ctx-ir alongside, and compare:

- tokens per request, and how many requests needed the budget retry
  (`CompilationReceipt::{measured_wire_tokens, budget_retries}`);
- what each side dropped (`CompilationReceipt::omissions` lists every omission with its reason);
- whether retrieved or tool text ever reached a system prompt on your side (it cannot in
  ctx-ir);
- prompt-cache hit rates once you switch a slice of traffic over.

Switch when the comparison holds up, starting with one consumer.

## Stability

Everything public without a cargo feature is the stable interface.
[STABILITY.md](../STABILITY.md) says what that promises, how versions work, and what an
upgrade can do to saved layouts and prompt caches.

Most public structs and enums are `#[non_exhaustive]`, so a new field or variant does not
break you. Build inputs with `ContextBuilder`, or with a constructor (`SourceUnit::new`,
`TurnGroup::new`, `L0ContextInput::new` and so on) and then set the fields you need. Give a
`match` on one of the enums a `_` arm.

`tests/golden/` holds the exact request each provider lowering produces for one
representative input. A change to those files changes the bytes every caller sends, which
can invalidate their prompt caches, so it is reviewed like an API change.
