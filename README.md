# ctx-ir

**Trust boundaries for LLM agents, enforced before the request is sent.**

ctx-ir is a Rust library that builds the requests your agent sends to **Anthropic**,
**OpenAI** (Chat Completions and Responses) and **Gemini**. You label where each piece of
content came from. ctx-ir then applies the rules in code, not in a prompt that asks the model
to behave:

- **Untrusted content never becomes an instruction.** Web pages, tool output and memory stay
  out of the system and developer instructions.
- **Web text can be withheld.** With `irreversible_actions` on, it is removed before a model
  that can pay, delete or send ever reads it.
- **Tool calls are checked against what the model saw.** `Session::authorize_tool_call`
  refuses a tool whose limits the visible content exceeds.
- **Labels survive summaries.** Compacting a conversation does not launder a web page into
  trusted text.

It depends on you for two things: correct labels, and calling `authorize_tool_call` before you
run a tool. ctx-ir cannot tell whether content is malicious. See the
[threat model](./docs/THREAT_MODEL.md) for what remains.

It also fits requests to a token budget and keeps the prompt-cache prefix stable. On caching it
[matches a careful handwritten prompt](./docs/BENCHMARKS.md) and does not beat one. It does no
I/O: you send the request.

See [SPEC.md](./SPEC.md) for the full architectural specification.

## Architecture

```mermaid
flowchart LR
    L0["L0: SourceUnit + TurnGroup + JCS Digest"] --> IFC["IFC: Finite Product Lattice"]
    IFC --> L1["L1: Headroom + 4-Way Monotonic Water-Fill"]
    L1 --> L2["L2: 6-Zone Prefix Layout + append_delta + compact_turns"]
    L2 --> L3["L3: Provider Lowering (Anthropic | OpenAI Chat/Responses | Gemini)"]
    L3 --> LENS["Invertible Lens: materialize() / lift_envelope() / validate_wire_artifact()"]
```

### Module Structure

| Module | Responsibility |
|---|---|
| `src/builder.rs` | `ContextBuilder`: fluent, validated construction of `L0ContextInput` with labelled defaults. |
| `src/response.rs` | Provider replies, whole or streamed, back into labelled `TurnGroup`s, with stop reason, billed usage, calibration, `Citation`, and `ServerToolExchange` capture. |
| `src/replay.rs` | Which reasoning state goes back to the provider that produced it, and in what shape. |
| `src/import.rs` | Importers from Anthropic Messages, OpenAI Chat Completions, OpenAI Responses, and Gemini `contents` JSON into `TurnGroup` history. |
| `src/l0.rs` | Canonical semantic inputs (`L0ContextInput`, `SourceUnit`, `FactBlock`, `TurnGroup`, `SecurityLabel`, `StructuredOutput`, `ToolChoice`), `validate_l0_input`, RFC 8785 JCS `canonical_json_l0`, and SHA-256 `digest_l0`. |
| `src/ifc.rs` | Finite product information-flow control lattice (`evaluate_ifc`, `project_atom`), `ToolDefinition` provenance gating, caveat enforcement (`Secret` never admitted, disclosure and provenance caps, hired-delegation side choice, attempt-level `check_attempt_taint`), irreversible-action web taint stripping, blind-evaluation elision, and exhaustive Cartesian tests. |
| `src/permissions.rs` | Per-tool provenance and disclosure (`max_disclosure`) limits, `L2Layout::authorize_tool_call` and `visible_label`, and what they do not protect against. |
| `src/l1.rs` | Headroom deduction (`min(requested, context_window) - output_headroom - reasoning reserve`), `MeasureOracle` / `FramingAwareOracle`, fail-closed required-unit checks, 4-way strictly monotonic integer water-filling, and narrow digest-verified boxes-and-glue. |
| `src/reasoning.rs` | `Reasoning`: off, an effort level or a token budget, fitted to what each model accepts. |
| `src/stored.rs` | Versioned storage for layouts and sessions: `to_json` / `from_json`, `SessionSnapshot` (`to_session_json` / `from_session_json`), and callback-verified `to_signed_json` / `from_signed_json`. |
| `src/session.rs` | `Session`: one agent loop's context. Append turns, compact, authorize tool calls TOCTOU-free, erase, tighten policy, fork subagents, calibrate usage, and render requests (including Gemini cached splits) with a `StepReceipt`. |
| `src/tokens.rs` | Pluggable `TokenCounter`, per-provider `HeuristicCounter` (OpenAI, Anthropic, Gemini, conservative), zero-dependency `BpeCounter`, `WireFraming`, `count_wire_body`, and usage calibration. |
| `src/l2.rs` | Explicit 6-zone prefix layout (`ToolCatalog -> TenantPolicy -> RolePlaybook -> FrozenFacts -> MissionMemory -> HistoryAndDeltas`), strict `TrustedDeterministic` gating on Zones 0–3, injective data escaping, chronological `TailEntry` `append_delta`, IFC-enforced `compact_turns`, live erasure, and subagent forking. |
| `src/lineage.rs` | Source versions and dependencies: finds items that are out of date, and whatever was derived from them, and drops or flags them. |
| `src/compaction.rs` | `compaction_advice`: whether to compact a layout before the next append, how many turns, and what policy will do to the summary. |
| `src/media.rs` | Image, PDF, and audio payloads for `MediaRef` (`MediaSource::{Base64, Url}` with optional `ImageDetail` and `page_count`), descriptor checks (digest, size, format, dimensions), and per-media token budgeting. |
| `src/profile.rs` | `ContextProfile`, `TargetCapabilities`, and `CacheTtl` configuration for prompt-cache segmentation and provider limits. |
| `src/cache.rs` | `plan_cache` / `CachePlan`: separates prefix `content_digest` from routing `reuse_key` and computes minimum-cacheable diagnostics. |
| `src/receipt.rs` | `CompilationReceipt`, `CacheFingerprint`, and `explain_cache` diagnostics for kept/redacted/omitted items and prompt-cache breaks. |
| `src/audit.rs` | (`unstable-internals`) Independent `AuditManifest`, gateway forwarding attestation, canonical rebuild & trust-boundary verification, and transitive crypto-shredding (`plan_erasure`, `shred_bundle`, `verify_shredded_audit`). |
| `src/l3.rs` | Entry points for pure provider wire lowering (`Anthropic`, `OpenAI`, `OpenAiResponses`, `Gemini`) keeping untrusted Zone 4 / deltas out of `system`/`developer`/`systemInstruction` (OpenAI instruction role selectable for vLLM and other chat-template servers), invertible `EnvelopeTemplate` lens (`materialize()`, `lift_envelope()`), and `validate_wire_artifact()`. |
| `src/providers/` | One private module per provider (`anthropic/`, `openai/`, `gemini/`) holding its capability defaults, lowering, request checks, importer and response parser. Shared helpers are in `wire.rs` and `check.rs`. |

## Quickstart

```toml
[dependencies]
ctx-ir = "0.4"
```

If 0.4.0 is not on [crates.io](https://crates.io/crates/ctx-ir) yet, depend on the repository:
`ctx-ir = { git = "https://github.com/100latent/ctx-ir" }`. The other language bindings are not
in any registry; install them from this repository.

Build an input with `ContextBuilder`, compile it, and send `wire_body` as the request
body. The builder labels each kind of content (trusted system prompt, tool output, web
content and so on) so IFC and the zone layout can do their job:

```rust
use ctx_ir::{
    builder::ContextBuilder,
    compile_to_l3,
    l0::{FactStatus, PriorityTier, ProvenanceOrigin, ProviderTarget},
    FramingAwareOracle,
};
use serde_json::json;

let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
    .tenant("acme")
    .execution("run-7")
    .max_output_tokens(2_048)
    .irreversible_actions(true) // redacts web content before the model can act on it
    .system("sys", "You are a careful billing assistant.")
    .fact("f-42", "Invoice 42 was issued on 2026-11-02.", FactStatus::Verified)
    .tool("lookup_invoice", "Fetch an invoice by ID.", json!({
        "type": "object",
        "properties": {"id": {"type": "string"}}
    }))
    .retrieved("kb-7", "Refunds take 5 days.", ProvenanceOrigin::ExternalWeb, PriorityTier::P1High)
    .user("Why was invoice 42 charged twice?")
    .tool_call("call_1", "lookup_invoice", json!({"id": "42"}))
    .tool_result("call_1", "lookup_invoice", json!({"status": "duplicate"}), false)
    .build()?;

let artifact = compile_to_l3(&input, &FramingAwareOracle::for_target(&input.target_model))?;
// POST artifact.wire_body to https://api.anthropic.com/v1/messages
assert!(!artifact.wire_body.is_empty());
# Ok::<(), Box<dyn std::error::Error>>(())
```

Change `ProviderTarget` to lower the same input for OpenAI Chat Completions, OpenAI
Responses or Gemini.

Use `ctx_ir::compile` instead to also get the layout for the next turn and a receipt of
what was kept, redacted and dropped, with prompt-cache diagnostics (see
[docs/ADOPTING.md](docs/ADOPTING.md#receipts-and-cache-diagnostics)).

Already store conversations as provider JSON? Import them:

```rust
use ctx_ir::{builder::ContextBuilder, import::{import_anthropic_messages, ImportLabels}, l0::{ProviderTarget, SecurityLabel}};
use serde_json::json;

let messages = json!([{"role": "user", "content": "Summarize https://example.com"}]);
// Results of the `fetch` tool come from the web; label them so IFC treats them as such.
let labels = ImportLabels::default().with_tool_label("fetch", SecurityLabel::external_web());
let conversation = import_anthropic_messages(&messages, None, &labels)?;
let input = ContextBuilder::new(ProviderTarget::OpenAI, "gpt-6.2-sol")
    .import(conversation)
    .build()?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

See [docs/ADOPTING.md](./docs/ADOPTING.md) for the integration guide,
[docs/COOKBOOK.md](./docs/COOKBOOK.md) for HTTP/streaming/framework/gateway recipes,
[docs/THREAT_MODEL.md](./docs/THREAT_MODEL.md) for attack walkthroughs and residual risks,
and [ROADMAP.md](./ROADMAP.md) for the publishing and 1.0 roadmap. Run benchmarks with
`cargo bench --bench compiler_bench` (and `node examples/bench.ts` in `bindings/js`).
The lower-level types (`L0ContextInput`, `SourceUnit`, `TurnGroup`) stay available when
you need full control.

### Other languages

The bindings for [Python](./bindings/python), [TypeScript](./bindings/js), [Go](./bindings/go),
[Java and Kotlin](./bindings/java), [C#](./bindings/csharp) and [Elixir](./bindings/elixir)
wrap the same builder, agent loop and diagnostics. None is on a package registry yet; their
READMEs show how to install them from this repository.

Run the end-to-end demo across all four provider targets, or the interactive agent-loop
example:

```bash
cargo run --example compile_demo --features unstable-internals
cargo run --example agent_loop
```

| Language | `compile_demo` | `agent_loop` | Run |
|---|---|---|---|
| Rust | [`examples/compile_demo.rs`](./examples/compile_demo.rs) | [`examples/agent_loop.rs`](./examples/agent_loop.rs) | `cargo run --example compile_demo --features unstable-internals` / `agent_loop` |
| Python | [`bindings/python/examples/compile_demo.py`](./bindings/python/examples/compile_demo.py) | [`bindings/python/examples/agent_loop.py`](./bindings/python/examples/agent_loop.py) | `python examples/compile_demo.py` / `agent_loop.py` |
| TypeScript | [`bindings/js/examples/compile_demo.ts`](./bindings/js/examples/compile_demo.ts) | [`bindings/js/examples/agent_loop.ts`](./bindings/js/examples/agent_loop.ts) | `node examples/compile_demo.ts` / `agent_loop.ts` |
| Go | [`bindings/go/examples/compile_demo/main.go`](./bindings/go/examples/compile_demo/main.go) | [`bindings/go/examples/agent_loop/main.go`](./bindings/go/examples/agent_loop/main.go) | `go run ./examples/compile_demo` / `./examples/agent_loop` |
| Java | [`bindings/java/examples/java/CompileDemo.java`](./bindings/java/examples/java/CompileDemo.java) | [`bindings/java/examples/java/AgentLoop.java`](./bindings/java/examples/java/AgentLoop.java) | See [`bindings/java/README.md`](./bindings/java/README.md#examples) |
| Kotlin | [`bindings/java/examples/kotlin/CompileDemo.kt`](./bindings/java/examples/kotlin/CompileDemo.kt) | [`bindings/java/examples/kotlin/AgentLoop.kt`](./bindings/java/examples/kotlin/AgentLoop.kt) | See [`bindings/java/README.md`](./bindings/java/README.md#examples) |
| C# | [`bindings/csharp/examples/CompileDemo/Program.cs`](./bindings/csharp/examples/CompileDemo/Program.cs) | [`bindings/csharp/examples/AgentLoop/Program.cs`](./bindings/csharp/examples/AgentLoop/Program.cs) | `dotnet run --project examples/CompileDemo` / `AgentLoop` |
| Elixir | [`bindings/elixir/examples/compile_demo.exs`](./bindings/elixir/examples/compile_demo.exs) | [`bindings/elixir/examples/agent_loop.exs`](./bindings/elixir/examples/agent_loop.exs) | `mix run examples/compile_demo.exs` / `agent_loop.exs` |

## Core Guarantees

1. **Zero I/O & Deterministic Replay:** Pure Rust over `serde`, `serde_json`, and `sha2`. `digest_l0` produces strict RFC 8785 JCS canonical JSON digests (including UTF-16 key ordering and ECMA-262 number formatting).
2. **Exhaustive Finite-Lattice IFC:** `evaluate_ifc` is total over the entire finite Cartesian product of `(AttemptPolicy, SecurityLabel, AtomClass, RetentionClass)` and verified across `2,764,800` states in unit tests.
3. **Fail-Closed Headroom & Strict Budget Monotonicity:** Reserves `output_headroom` plus the reasoning reserve up front, fails closed if required units overflow or exceed budget, and guarantees `selected(B1) <= selected(B2)` and `turns(B1) <= turns(B2)` for all `B1 < B2` (with a `pinned_group`, for budgets that leave room for its whole cap).
4. **Prompt-Cache Prefix Stability & Taint-Safe Compaction:** 6-zone layout prevents volatile tail changes (`append_delta`) or per-execution IDs from invalidating Zones 0–4; Zones 0–3 accept strictly `TrustedDeterministic` units; `compact_turns` enforces IFC on summaries/facts and preserves `SecurityLabel::join` and `content_key_ids`.
5. **Byte-Exact Invertible Wire Lens:** `materialize()` and `lift_envelope()` verify `slot_index` and `expected_decoded_digest` and account for 100% of `wire_body` bytes across Anthropic, OpenAI Chat Completions, OpenAI Responses, and Gemini (`GenerateContent`).

## Stability

`ContextBuilder`, `Session` and the other modules available without a cargo feature are the
stable interface. The compiler stages need `unstable-internals` and can change in any release.
See [STABILITY.md](./STABILITY.md) for the versioning rules.

## Non-Goals

- HTTP transport, API client retries, or secret management.
- Exact vendor-proprietary tokenizer tables. The built-in counter is a per-provider heuristic; exact tokenizers plug in through `tokens::TokenCounter` or `MeasureOracle`.
- Persistent storage or caching daemons.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](./LICENSE-APACHE))
- MIT License ([LICENSE-MIT](./LICENSE-MIT))

at your option.
