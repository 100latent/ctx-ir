# `ctx-ir` (`ctxir`)

A pure, zero-I/O Rust library implementing a multi-level **Context Compiler IR (`L0 -> IFC -> L1 -> L2 -> L3`)** with RFC 8785 JCS canonical digests, finite-lattice information-flow control, 4-way strictly monotonic budget water-filling, prompt-cache-stable 6-zone prefix layout, and an invertible wire `EnvelopeTemplate` lens for **Anthropic**, **OpenAI Chat Completions**, **OpenAI Responses (`/v1/responses`)**, and **Gemini (`GenerateContent`)**.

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
| `src/media.rs` | Image, PDF, and audio payloads for `MediaRef` (`MediaSource::{Base64, Url, Base64WithOptions, UrlWithOptions}`, `ImageDetail`), descriptor checks (digest, size, format, dimensions), and per-media token budgeting. |
| `src/profile.rs` | `ContextProfile`, `TargetCapabilities`, and `CacheTtl` configuration for prompt-cache segmentation and provider limits. |
| `src/cache.rs` | `plan_cache` / `CachePlan`: separates prefix `content_digest` from routing `reuse_key` and computes minimum-cacheable diagnostics. |
| `src/receipt.rs` | `CompilationReceipt`, `CacheFingerprint`, and `explain_cache` diagnostics for kept/redacted/omitted items and prompt-cache breaks. |
| `src/audit.rs` | (`unstable-internals`) Independent `AuditManifest`, gateway forwarding attestation, canonical rebuild & trust-boundary verification, and transitive crypto-shredding (`plan_erasure`, `shred_bundle`, `verify_shredded_audit`). |
| `src/l3.rs` | Entry points for pure provider wire lowering (`Anthropic`, `OpenAI`, `OpenAiResponses`, `Gemini`) keeping untrusted Zone 4 / deltas out of `system`/`developer`/`systemInstruction` (OpenAI instruction role selectable for vLLM and other chat-template servers), invertible `EnvelopeTemplate` lens (`materialize()`, `lift_envelope()`), and `validate_wire_artifact()`. |
| `src/providers/` | One private module per provider (`anthropic/`, `openai/`, `gemini/`) holding its capability defaults, lowering, request checks, importer and response parser. Shared helpers are in `wire.rs` and `check.rs`. |

## Quickstart

Tagging a release (`vX.Y.Z`) runs `.github/workflows/release.yml`, which builds release
artifacts and publishes `ctx-ir` to crates.io when `CARGO_REGISTRY_TOKEN` is configured.
Until a release is published there, depend on the repository:

```toml
[dependencies]
ctx-ir = { git = "https://github.com/100latent/ctx-ir", tag = "v0.2.0" }
```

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

let artifact = compile_to_l3(&input, &FramingAwareOracle::default())?;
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

See [docs/ADOPTING.md](./docs/ADOPTING.md) for the integration guide: labelling content,
multi-turn agent loops with `Session`, budgets and tokenizers, persisting layouts,
and moving an existing context pipeline onto ctx-ir. The lower-level types
(`L0ContextInput`, `SourceUnit`, `TurnGroup`) stay available when you need full control.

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

## Core Guarantees

1. **Zero I/O & Deterministic Replay:** Pure Rust over `serde`, `serde_json`, and `sha2`. `digest_l0` produces strict RFC 8785 JCS canonical JSON digests (including UTF-16 key ordering and ECMA-262 number formatting).
2. **Exhaustive Finite-Lattice IFC:** `evaluate_ifc` is total over the entire finite Cartesian product of `(AttemptPolicy, SecurityLabel, AtomClass, RetentionClass)` and verified across `2,764,800` states in unit tests.
3. **Fail-Closed Headroom & Strict Budget Monotonicity:** Reserves `output_headroom` plus the reasoning reserve up front, fails closed if required units overflow or exceed budget, and guarantees `selected(B1) <= selected(B2)` and `turns(B1) <= turns(B2)` for all `B1 < B2`.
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
