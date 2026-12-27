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
| `src/l0.rs` | Canonical semantic inputs (`L0ContextInput`, `SourceUnit`, `FactBlock`, `TurnGroup`, `SecurityLabel`, `InferenceConfig`, `BudgetWeights`, `ToolSideEffect`, `TurnPartRole::AssistantReasoning`), `validate_l0_input`, RFC 8785 JCS `canonical_json_l0`, and SHA-256 `digest_l0`. |
| `src/ifc.rs` | Finite product information-flow control lattice (`evaluate_ifc`, `evaluate_ifc_with_context`, `project_atom`, `redact_json_value`), `ConsumerProfile` and `RiskTier::Critical` gating, `ToolDefinition` provenance gating, caveat enforcement, irreversible-action web taint stripping, and blind-evaluation elision. |
| `src/l1.rs` | Headroom deduction, `MeasureOracle` v2 / `FramingAwareOracle`, `OracleCalibrator`, optional `bpe-oracle` (`BpeMeasureOracle`), fail-closed required-unit checks, Lethal-Trifecta guard, history-growth-invariant two-tier water-filling with `durable_zone_quantum` & `BudgetWeights`, and narrow digest-verified boxes-and-glue. |
| `src/l2.rs` | Explicit 6-zone prefix layout, canonical Zone 0/3/4 placement, `TrustedDeterministic` gating on Zones 0–3, injective XML escaping, `append_delta`, policy-re-evaluating `compact_turns_with_report`, and privilege-attenuating `fork_subagent`. |
| `src/l3.rs` | Pure provider wire lowering (`Anthropic`, `OpenAI`, `OpenAiResponses`, `Gemini`) with sealed `InferenceConfig`, multi-turn `AssistantReasoning` continuity, native multimodal lowering (`MediaBindingMap`, `SlotEncoding::Base64Media`), Gemini explicit `cachedContent` split, invertible `EnvelopeTemplate` lens (`materialize()`, `lift_envelope()`), and `validate_wire_artifact()`. |
| `src/audit.rs` | End-to-end `AuditManifest`, `GatewayAttestation`, `verify_independent_audit` (wire trust-boundary scan + canonical rebuild + `attempt_taint` check), and crypto-shredding post-erasure verification (`plan_erasure`, `shred_bundle`, `verify_shredded_audit`). |
| `src/response.rs` | Pure bidirectional `lift_provider_response` (text, thinking/signatures, encrypted reasoning, tool calls, normalized `ProviderUsage`) and `complete_turn`. |
| `src/diagnostics.rs` | Structural IR diffs (`diff_l0`, `diff_l1`), `analyze_prefix_reuse`, `reconcile_l3_budget`, and `verify_jcs_replay`. |
| `src/session.rs` | Fluent `L0Builder`, `SourceUnitBuilder`, and pure functional `CompiledSession`. |
| `crates/ctx-ir-wasm` & `crates/ctx-ir-py` | Zero-I/O JSON/bytes WebAssembly (TypeScript) and Python (PyO3) binding crates. |

## Quickstart

Add to `Cargo.toml`:

```toml
[dependencies]
ctx-ir = "0.1"
```

Compile an `L0ContextInput` through `IFC -> L1 -> L2 -> L3` and verify the wire artifact:

```rust
use ctx_ir::{
    compile_to_l3,
    l0::{
        AttemptPolicy, AuthorityTier, ConsumerProfile, ContentAtom, L0ContextInput,
        ProviderTarget, RequiredReason, Retention, RiskTier, SecurityLabel, SourceUnit,
        TargetModelSpec, TurnGroup, TurnPartNode, TurnPartRole,
    },
    l1::FramingAwareOracle,
    l3::validate_wire_artifact,
};

let input = L0ContextInput {
    schema_version: 1,
    tenant_id: "tenant-acme".into(),
    execution_id: "exec-1".into(),
    target_model: TargetModelSpec {
        provider: ProviderTarget::Anthropic,
        model_id: "claude-sonnet-5-5".into(),
        context_window: 128_000,
        requested_budget: Some(32_000),
        output_headroom: 4_096,
        thinking_budget: 1_024,
        durable_zone_quantum: 4_096,
    },
    consumer: ConsumerProfile::AgentExecution,
    policy: AttemptPolicy {
        irreversible_actions: true,
        risk_level: RiskTier::High,
        disclosure_caveats: vec![],
        blind_evaluation: false,
        hired_delegation: false,
    },
    state_revision: 1,
    units: vec![SourceUnit {
        id: "sys".into(),
        display_name: "System".into(),
        authority: AuthorityTier::SystemInstruction,
        label: SecurityLabel::bottom(),
        retention: Retention::Required(RequiredReason::SystemLayer),
        verifiable_claim: true,
        atom: ContentAtom::Text("Follow policy strictly.".into()),
        alternates: vec![],
        tool_definition: None,
    }],
    history: vec![TurnGroup {
        turn_index: 0,
        parts: vec![TurnPartNode {
            id: "u0".into(),
            role: TurnPartRole::UserText,
            label: SecurityLabel::bottom(),
            atom: ContentAtom::Text("Summarize status.".into()),
        }],
        aggregated_label: SecurityLabel::bottom(),
    }],
};

let oracle = FramingAwareOracle::default();
let artifact = compile_to_l3(&input, &oracle)?;
let report = validate_wire_artifact(&artifact)?;
assert!(report.byte_exact_rebuild);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Run the included end-to-end demo across all four provider targets:

```bash
cargo run --example compile_demo
```

## Core Guarantees

1. **Zero I/O & Deterministic Replay:** Pure Rust over `serde`, `serde_json`, and `sha2`. `digest_l0` produces strict RFC 8785 JCS canonical JSON digests (including UTF-16 key ordering and ECMA-262 number formatting).
2. **Exhaustive Finite-Lattice IFC:** `evaluate_ifc` is total over the entire finite Cartesian product of `(AttemptPolicy, SecurityLabel, AtomClass, RetentionClass)` and verified across `1,966,080` states in unit tests.
3. **Fail-Closed Headroom & Strict Budget Monotonicity:** Reserves `output_headroom + thinking_budget` up front, fails closed if required units overflow or exceed budget, and guarantees `selected(B1) <= selected(B2)` and `turns(B1) <= turns(B2)` for all `B1 < B2`.
4. **Prompt-Cache Prefix Stability & Taint-Safe Compaction:** 6-zone layout prevents volatile tail changes (`append_delta`) or per-execution IDs from invalidating Zones 0–4; Zones 0–3 accept strictly `TrustedDeterministic` units; `compact_turns` enforces IFC on summaries/facts and preserves `SecurityLabel::join` and `content_key_ids`.
5. **Byte-Exact Invertible Wire Lens:** `materialize()` and `lift_envelope()` verify `slot_index` and `expected_decoded_digest` and account for 100% of `wire_body` bytes across Anthropic, OpenAI Chat Completions, OpenAI Responses (`/v1/responses`), and Gemini (`GenerateContent`).

## Non-Goals

- HTTP transport, API client retries, or secret management.
- Exact vendor-proprietary tokenizer tables (custom tokenizers plug into `MeasureOracle`).
- Persistent storage or caching daemons.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](./LICENSE-APACHE))
- MIT License ([LICENSE-MIT](./LICENSE-MIT))

at your option.
