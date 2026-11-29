# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-28

### Added
- **`l0`**: Canonical semantic input (`L0ContextInput`, `SourceUnit`, `FactBlock`, `TurnGroup`, `SecurityLabel`), `validate_l0_input` (unique unit IDs, `unit.authority == unit.label.authority`, ordered 1:1 tool exchanges with globally unique `call_id`s), and strict RFC 8785 JCS `canonical_json_l0` / `digest_l0`.
- **`ifc`**: Total finite-product information-flow control evaluator (`evaluate_ifc`) and deterministic redactor/projector (`project_atom`) covering disclosure caveats, `ToolDefinition` provenance gating, irreversible-action `ExternalWeb` taint stripping, and blind evaluation standing elision.
- **`l1`**: Headroom reservation (`min(requested, context_window) - output_headroom - thinking_budget`), `MeasureOracle` / `FramingAwareOracle`, fail-closed overflow-checked required budgeting, 4-way strictly monotonic integer water-filling, and digest-verified narrow boxes-and-glue for non-verifiable spans.
- **`l2`**: Monotonic 6-zone prefix layout (`ToolCatalog -> TenantPolicy -> RolePlaybook -> FrozenFacts -> MissionMemory -> HistoryAndDeltas`), strict `TrustedDeterministic` restriction on Zones 0–3, injective XML data escaping, cache-stable Zone 1 header, chronological `TailEntry` `append_delta`, and IFC-enforced `compact_turns` with `SecurityLabel::join` taint preservation.
- **`l3`**: Pure wire lowering for `ProviderTarget::{Anthropic, OpenAI, Gemini}` keeping Zone 4 and deltas in user-role messages, invertible `EnvelopeTemplate` lens (`materialize()`, `lift_envelope()`) with slot-digest and index checks, and `validate_wire_artifact()`.
- **`examples/compile_demo.rs` & `tests/pipeline_e2e.rs`**: End-to-end compilation, verification, delta, and compaction demonstrations and integration tests.
