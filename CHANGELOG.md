# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **`l1`**: The newest `TurnGroup` (the request being answered) is now always required. Under budget pressure it could previously be dropped while compilation still succeeded, producing a request with no question; it now counts toward the mandatory budget and fails closed with `MandatoryBudgetExceeded` if it cannot fit. Removed `unreachable!` panics from library paths.
- **`ifc`**: Redaction under `irreversible_actions` + `ExternalWeb` now covers every model-visible field. JSON object keys are no longer echoed (only a field count), display names, unit IDs, fact IDs and MIME types are reduced to safe identifiers (`safe_identifier`), digest strings that are not SHA-256 hex are re-hashed (`safe_sha256_hex`), and tool-call arguments, `call_id` and `tool_name` are projected through the new `project_turn_part` (used by L1 and `append_delta`).
- **`l2`**: `escape_xml_text` now escapes only `&`, `<` and `>` in element content (attributes use the new `escape_xml_attr`), which removes the ~2.3x inflation of JSON tool results. `<retrieved-data id=…>` attributes use `safe_identifier`.
- **`l2`** (breaking): `compact_turns` no longer takes a `policy` argument; it always runs under the layout's own policy. Passing a different policy could relabel a layout and let previously admitted content through under rules it was never checked against. Recompile from L0 to change policy.
- **`l3`**: Anthropic lowering emits `thinking: {"type": "adaptive"}` for Claude 4.6 and later (a fixed `budget_tokens` is rejected by current models) and keeps `{"type": "enabled", "budget_tokens"}` for older model IDs.
- **`l3`**: Anthropic lowering now places a rolling `cache_control` breakpoint on the last content block of the conversation, so an agent loop's growing history is cached. Breakpoints are prioritised (conversation tail, end of system, Zone 4, tools) within the limit of 4.
- **`l3`**: `validate_wire_artifact` now rejects provider-invalid requests: duplicate or malformed tool names, non-object tool schemas, Anthropic conversations that do not start with `user` or do not alternate roles, empty Anthropic text blocks, Gemini conversations that do not start with `user`, and unknown Anthropic `thinking` types. OpenAI lowering no longer silently replaces a non-object schema with an empty one.

### Added
- **`l1`**: `MeasureOracle::measure_wire` (default: 4 bytes per token) for measuring a lowered request body.
- **`l3`**: `compile_l2_to_l3_checked` measures the final request with the oracle and fails closed with `L3Error::FinalBudgetExceeded`; `compile_to_l3` now uses it.
- **`tests/correctness_regressions.rs`**: Regression tests for each fix above.

### Changed
- Docs now list all four provider targets (Anthropic, OpenAI Chat Completions, OpenAI Responses, Gemini). The OpenAI Responses lowering landed after 0.1.0 and is part of this release.

## [0.1.0] - 2026-11-28

### Added
- **`l0`**: Canonical semantic input (`L0ContextInput`, `SourceUnit`, `FactBlock`, `TurnGroup`, `SecurityLabel`), `validate_l0_input` (unique unit IDs, `unit.authority == unit.label.authority`, ordered 1:1 tool exchanges with globally unique `call_id`s), and strict RFC 8785 JCS `canonical_json_l0` / `digest_l0`.
- **`ifc`**: Total finite-product information-flow control evaluator (`evaluate_ifc`) and deterministic redactor/projector (`project_atom`) covering disclosure caveats, `ToolDefinition` provenance gating, irreversible-action `ExternalWeb` taint stripping, and blind evaluation standing elision.
- **`l1`**: Headroom reservation (`min(requested, context_window) - output_headroom - thinking_budget`), `MeasureOracle` / `FramingAwareOracle`, fail-closed overflow-checked required budgeting, 4-way strictly monotonic integer water-filling, and digest-verified narrow boxes-and-glue for non-verifiable spans.
- **`l2`**: Monotonic 6-zone prefix layout (`ToolCatalog -> TenantPolicy -> RolePlaybook -> FrozenFacts -> MissionMemory -> HistoryAndDeltas`), strict `TrustedDeterministic` restriction on Zones 0–3, injective XML data escaping, cache-stable Zone 1 header, chronological `TailEntry` `append_delta`, and IFC-enforced `compact_turns` with `SecurityLabel::join` taint preservation.
- **`l3`**: Pure wire lowering for `ProviderTarget::{Anthropic, OpenAI, Gemini}` keeping Zone 4 and deltas in user-role messages, invertible `EnvelopeTemplate` lens (`materialize()`, `lift_envelope()`) with slot-digest and index checks, and `validate_wire_artifact()`.
- **`examples/compile_demo.rs` & `tests/pipeline_e2e.rs`**: End-to-end compilation, verification, delta, and compaction demonstrations and integration tests.
