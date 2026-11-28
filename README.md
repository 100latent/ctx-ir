# `context-compiler-ir`

A pure, zero-I/O Rust library implementing a multi-level **Context Compiler IR (`L0 -> IFC -> L1 -> L2 -> L3`)** with deterministic canonical digests, finite-lattice information-flow control, strictly monotonic budget water-filling, prompt-cache-stable 6-zone prefix layout, and an invertible wire `EnvelopeTemplate` lens for **Anthropic**, **OpenAI**, and **Gemini (`GenerateContent`)**.

See [SPEC.md](./SPEC.md) for the full architectural specification.

## Architecture

```mermaid
flowchart LR
    L0["L0: SourceUnit + TurnGroup + JCS Digest"] --> IFC["IFC: Finite Product Lattice"]
    IFC --> L1["L1: Headroom + Monotonic Water-Fill + Narrow Boxes & Glue"]
    L1 --> L2["L2: 6-Zone Prefix Layout + append_delta + compact_turns"]
    L2 --> L3["L3: Provider Lowering (Anthropic | OpenAI | Gemini)"]
    L3 --> LENS["Invertible Lens: materialize() / lift_envelope() / validate_wire_artifact()"]
```

### Module Structure

| Module | Responsibility |
|---|---|
| `src/l0.rs` | Canonical semantic inputs (`L0ContextInput`, `SourceUnit`, `FactBlock`, `TurnGroup`, `SecurityLabel`), RFC 8785 JCS-style `canonical_json_l0`, and SHA-256 `digest_l0`. |
| `src/ifc.rs` | Finite product information-flow control lattice (`evaluate_ifc`), caveat enforcement, irreversible-action web taint stripping, blind-evaluation elision, and exhaustive Cartesian tests. |
| `src/l1.rs` | Headroom deduction (`min(requested, context_window) - output_headroom - thinking_budget`), `MeasureOracle` trait, fail-closed required-unit check, strictly monotonic integer water-filling, and narrow boxes-and-glue for non-verifiable producer spans. |
| `src/l2.rs` | Explicit 6-zone prefix layout (`ToolCatalog -> TenantPolicy -> RolePlaybook -> FrozenFacts -> MissionMemory -> HistoryAndDeltas`), injective data escaping, `append_delta`, and `compact_turns` with taint-join preservation. |
| `src/l3.rs` | Pure provider wire lowering (`Anthropic`, `OpenAI`, `Gemini`), invertible `EnvelopeTemplate` lens (`materialize()`, `lift_envelope()`), and `validate_wire_artifact()`. |

## Quickstart

Add to `Cargo.toml`:

```toml
[dependencies]
context-compiler-ir = "0.1"
```

Compile an `L0ContextInput` through `L1 -> L2 -> L3` and verify the wire artifact:

```rust
use context_compiler_ir::{
    compile_to_l3, l0::*, l1::FramingAwareOracle, l3::{lift_envelope, materialize, validate_wire_artifact},
};

// Build an L0ContextInput with target provider, policy, units, and history...
// let input: L0ContextInput = ...;
// let oracle = FramingAwareOracle::default();
// let artifact = compile_to_l3(&input, &oracle)?;
// let report = validate_wire_artifact(&artifact)?;
// assert!(report.byte_exact_rebuild);
```

Run the included end-to-end demo across all three providers:

```bash
cargo run --example compile_demo
```

## Core Guarantees

1. **Zero I/O & Deterministic Replay:** Pure Rust over `serde`, `serde_json`, and `sha2`. `digest_l0` produces RFC 8785 JCS-style canonical JSON digests independent of insertion order.
2. **Exhaustive Finite-Lattice IFC:** `evaluate_ifc` is total over the entire finite Cartesian product of `(AttemptPolicy, DisclosureScope, ProvenanceOrigin, AtomClass, RetentionClass)` and verified across every state in unit tests.
3. **Fail-Closed Headroom & Strict Budget Monotonicity:** Reserves `output_headroom + thinking_budget` up front, fails closed if required units exceed budget, and guarantees `selected(B1) <= selected(B2)` for all `B1 < B2`.
4. **Prompt-Cache Prefix Stability & Taint-Safe Compaction:** 6-zone layout prevents volatile tail changes (`append_delta`) from invalidating Zones 0–4; `compact_turns` cuts strictly at `TurnGroup` boundaries and preserves `SecurityLabel::join` and `content_key_ids`.
5. **Byte-Exact Invertible Wire Lens:** `materialize(&artifact.envelope, &decoded_refs) == artifact.wire_body` and `lift_envelope(&artifact.envelope, &artifact.wire_body)` accounts for 100% of wire bytes across Anthropic, OpenAI, and Gemini (`GenerateContent`).

## Non-Goals

- HTTP transport, API client retries, or secret management.
- Exact vendor-proprietary tokenizer tables (custom tokenizers plug into `MeasureOracle`).
- Persistent storage or caching daemons.

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](./LICENSE-APACHE))
- MIT License ([LICENSE-MIT](./LICENSE-MIT))

at your option.
