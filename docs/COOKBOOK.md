# ctx-ir Cookbook

Copy-pasteable recipes for wiring `ctx-ir` into production LLM applications.
Because `ctx-ir` is zero-I/O and requires sending `body` **verbatim** (re-serializing
JSON can break prompt caches and invalidate digests), always pass raw bytes to
your HTTP client.

## 1. Endpoints, Headers & Streaming

Use `WireRequest::endpoint_path(model_id, streaming)` and `WireRequest::required_headers()`
in Rust, or match this table from any binding:

| Provider | Non-streaming path | Streaming path | Auth header | Static headers |
|---|---|---|---|---|
| Anthropic | `/v1/messages` | `/v1/messages` (`stream: true`) | `x-api-key: $ANTHROPIC_API_KEY` | `anthropic-version: 2023-06-01`, `anthropic-beta` (auto-detected) |
| OpenAI Chat | `/v1/chat/completions` | `/v1/chat/completions` (`stream: true` + `stream_options.include_usage: true`) | `Authorization: Bearer $OPENAI_API_KEY` | `content-type: application/json` |
| OpenAI Responses | `/v1/responses` | `/v1/responses` (`stream: true`) | `Authorization: Bearer $OPENAI_API_KEY` | `content-type: application/json` |
| Gemini | `/v1beta/models/{model}:generateContent` | `/v1beta/models/{model}:streamGenerateContent?alt=sse` | `x-goog-api-key: $GEMINI_API_KEY` | `content-type: application/json` |

Setting `ContextBuilder::stream(true)` (or `stream=True` / `stream: true` in bindings)
emits `"stream": true` on Anthropic/OpenAI, adds `stream_options.include_usage: true` on
OpenAI Chat, and leaves the Gemini request body untouched.

### Rust (`reqwest` + SSE streaming)

```rust,ignore
use ctx_ir::prelude::*;
use futures_util::StreamExt;

let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
    .stream(true)
    .irreversible_actions(true)
    .system("sys", "You are a careful assistant.")
    .user("Summarize the latest status.")
    .build()?;
let oracle = FramingAwareOracle::for_target(&input.target_model);
let (mut session, artifact, _receipt) = Session::start(&input, oracle)?;
let wire = artifact.request();

let mut req = client
    .post(format!("https://api.anthropic.com{}", wire.endpoint_path("claude-sonnet-5-5", true)))
    .header("x-api-key", std::env::var("ANTHROPIC_API_KEY")?)
    .body(wire.body);
for (k, v) in wire.required_headers() {
    req = req.header(k, v);
}

let mut stream = session.response_context().stream();
let mut bytes = req.send().await?.error_for_status()?.bytes_stream();
while let Some(chunk) = bytes.next().await {
    for delta in stream.push(&chunk?)? {
        if let StreamDelta::Text(t) = delta {
            print!("{t}");
        }
    }
}
let reply = stream.finish()?;
let (allowed, refused) = session.authorized_tool_calls(&reply);
```

### Python (`httpx` raw bytes + `PydanticAI` / `LangGraph`)

```python
import os, httpx
from ctx_ir import ContextBuilder, ToolOutput

compiled = (
    ContextBuilder("Anthropic", "claude-sonnet-5-5", stream=True, irreversible_actions=True)
    .system("sys", "Be concise.")
    .user("Hello")
    .compile()
)
with httpx.stream(
    "POST",
    "https://api.anthropic.com/v1/messages",
    headers={
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
        "x-api-key": os.environ["ANTHROPIC_API_KEY"],
    },
    content=compiled.body,  # send exact bytes
) as resp:
    resp.raise_for_status()
    stream = compiled.layout.stream_reply()
    for chunk in resp.iter_bytes():
        for delta in stream.push(chunk):
            if delta.kind == "text":
                print(delta.text, end="", flush=True)
    reply = stream.finish()
```

### TypeScript (`fetch` + Vercel AI SDK / Next.js Edge)

```ts
import { ContextBuilder } from "@100latent/ctx-ir";

const compiled = new ContextBuilder("Anthropic", "claude-sonnet-5-5", {
  stream: true,
  irreversibleActions: true,
})
  .system("sys", "Be concise.")
  .user("Hello")
  .compile();

const res = await fetch("https://api.anthropic.com/v1/messages", {
  method: "POST",
  headers: {
    "content-type": "application/json",
    "anthropic-version": "2023-06-01",
    "x-api-key": process.env.ANTHROPIC_API_KEY!,
  },
  body: compiled.body, // exact string, do not re-serialize
});
const stream = compiled.layout.streamReply();
for await (const chunk of res.body!) {
  for (const delta of stream.push(chunk)) {
    if (delta.kind === "text") process.stdout.write(delta.text);
  }
}
const reply = stream.finish();
```

In bundlers (Next.js, Vite, Cloudflare Workers), conditional `"exports"` in
`package.json` automatically route `"@100latent/ctx-ir"` to the browser/edge build (`@100latent/ctx-ir/web`).
Call `await init()` once before compiling.

### Go (`net/http`), Java (`HttpClient` / Spring AI), C# (`HttpClient` / `Microsoft.Extensions.AI`), Elixir (`Req` / `GenServer`)

- **Go**: `http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(compiled.Body))` — open `stream, err := compiled.Layout.StreamReply()`, feed SSE chunks to `stream.Push(chunk)`, and finalize with `stream.Finish()`.
- **Java / Kotlin**: `HttpRequest.BodyPublishers.ofByteArray(compiled.bodyBytes())` — wrap inside a Spring AI `ChatModel` advisor or Ktor client call.
- **C#**: `new ByteArrayContent(Encoding.UTF8.GetBytes(compiled.Body))` with `ContentType = "application/json"` — wrap inside a `Microsoft.Extensions.AI` `IChatClient` decorator.
- **Elixir**: `Req.post!(url, body: compiled.body, headers: headers, into: fn {:data, chunk}, {req, resp} -> ... end)` — hold `layout` inside a `GenServer` process for automatic compaction and telemetry.

## 2. Exact Token Counting with `tiktoken-rs`

The built-in `HeuristicCounter` is conservative and zero-dependency. (`BpeCounter` is a
simple char-level merge table without regex pre-tokenization and will **not** match
`o200k_base` / `cl100k_base`.) To count exact OpenAI tokens:

```rust,ignore
use ctx_ir::l0::ProviderTarget;
use ctx_ir::tokens::{TokenCounter, WireFraming};
use ctx_ir::FramingAwareOracle;
use std::sync::Arc;
use tiktoken_rs::CoreBPE;

struct TiktokenCounter(CoreBPE);

impl TokenCounter for TiktokenCounter {
    fn count_text(&self, text: &str) -> u64 {
        self.0.encode_ordinary(text).len() as u64
    }
}

let bpe = tiktoken_rs::o200k_base()?;
let oracle = FramingAwareOracle::with_counter(
    Arc::new(TiktokenCounter(bpe)),
    WireFraming::for_provider(ProviderTarget::OpenAI),
);
```

## 3. Authenticated Persistence Across Restarts (HMAC-SHA256)

Persist `SessionSnapshot` (including `rendered_layout`, `changed_since_request`,
`calibration`, and `last_request`) with built-in HS256 authentication:

```rust,ignore
use ctx_ir::stored::{from_hmac_signed_session_json, to_hmac_signed_session_json};

let key = load_secret_key(); // 32-byte key from KMS / env
let envelope = to_hmac_signed_session_json(&session.snapshot(), &key, Some("key-2026-q4"))?;
// Store `envelope` in Postgres / Redis

let snap = from_hmac_signed_session_json(&envelope, |kid| lookup_key(kid))?;
let session = Session::from_snapshot_calibrated(snap, oracle)?;
```

From Python, TypeScript, Go, Java, C#, or Elixir, use `sign_layout` / `verify_signed_layout`.

## 4. Privilege-Attenuated Subagents

```rust,ignore
use ctx_ir::{builder::ContextBuilder, FramingAwareOracle, Session, SubagentForkSpec};
use ctx_ir::l0::DisclosureScope;

let spec = SubagentForkSpec::new("researcher-1")
    .allow_tools(["search_docs"])
    .with_no_external_content() // or .with_disclosable_only()
    .force_irreversible_actions();

let child_l0 = parent_session.fork(&spec)?;
let child_input = ContextBuilder::from_input(child_l0)
    .disclosure(DisclosureScope::Internal)
    .user("Summarize the incident timeline.")
    .build()?;
let (mut child_session, child_req, _) =
    Session::start(&child_input, FramingAwareOracle::for_target(&child_input.target_model))?;
```

In bindings, pass the object returned by `fork_subagent` (with a `history` user prompt)
directly into `compile_l0` / `compileL0` / `CompileL0`.

## 5. Gateways & Self-Hosted Servers

- **vLLM / Ollama / llama.cpp / LiteLLM / older Azure**:
  ```rust,ignore
  ContextBuilder::new(ProviderTarget::OpenAI, "qwen-3.5-32b")
      .capabilities(TargetCapabilities::openai_compatible(ProviderTarget::OpenAI))
      .instruction_role(InstructionRole::System)
  ```
- **AWS Bedrock (Claude)**:
  ```rust,ignore
  ContextBuilder::new(ProviderTarget::Anthropic, "us.anthropic.claude-sonnet-4-6-20250929-v1:0")
      .capabilities(TargetCapabilities::anthropic_bedrock("us.anthropic.claude-sonnet-4-6-20250929-v1:0"))
  ```
- **Google Vertex AI (Claude)**:
  ```rust,ignore
  ContextBuilder::new(ProviderTarget::Anthropic, "claude-opus-4@20250514")
      .capabilities(TargetCapabilities::anthropic_vertex("claude-opus-4@20250514"))
  ```
- **Vertex AI (Gemini)**: full resource paths (`projects/.../locations/.../publishers/google/models/gemini-2.5-flash`) are supported directly without misclassifying `"projects"` as `"pro"`.
- **Gemini explicit `cachedContents`**: `session.render_gemini_cached_split(name, Some(3600))?` emits `models/<id>` and places `toolConfig` strictly on `create_cached_content`.
