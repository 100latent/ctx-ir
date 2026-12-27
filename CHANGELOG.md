# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **`l0`**: Added `ToolSideEffect`, `ToolChoice`, `StructuredOutputSpec`, `AnthropicCacheTtl`, `OpenAiCacheScope`, `OpenAiCacheRetention`, `InferenceConfig`, `BudgetWeights`, `TurnPartRole::AssistantReasoning`, and strengthened `validate_l0_input` (`schema_version == 1`, non-empty `tenant_id`, `DisputedFactMustBeRequired`, tool name/schema uniqueness, `RequiredReason::ToolCatalog`, `InferenceConfig` bounds, non-empty turns, unique `part.id`, strictly increasing `turn_index`).
- **`ifc`**: Added `evaluate_ifc_with_context` enforcing `ConsumerProfile` tool restrictions, `JudgeEvaluation` blind-eval defaults, and `RiskTier::Critical` + `irreversible_actions` redaction of `ToolSupplied` payloads; added recursive `summarize_json_shape`, `redact_json_value`, and sanitized redaction identifiers; expanded lattice tests across all 9 `AuthorityTier`s and 4 `EncryptionScope`s.
- **`l1`**: Added `MeasureOracle` v2 default methods, `OracleCalibrator`, `CalibratedOracle`, optional zero-I/O `bpe-oracle` (`BpeMeasureOracle`), `OmissionTarget`, `InvalidOutputHeadroom`, Lethal-Trifecta guard, `AssistantToolUse.arguments`/`AssistantReasoning`/`aggregated_label` IFC closure, and history-growth-invariant two-tier water-filling with `durable_zone_quantum` and configurable `BudgetWeights`.
- **`l2`**: Propagated `state_revision`, `consumer`, and `inference`; fixed Zone 0 double-counting in `measure_prefix_tokens`; included `standing_score_bp` & non-null `metadata` in Zone 3 `FactSegment.rendered_text`; canonically ordered Zones 0/3/4 independently of selection ranking; added `tokens_remaining`/`utilization_bp` to `KeptPrefixReport`; added `compact_turns_with_report` re-evaluating all surviving Zones 0–5 against escalated policy with `OmissionReason::CompactionPruned`, fact deduplication, and `compacted_label` taint joining; added privilege-attenuating `fork_subagent`.
- **`l3`**: Added sealed `InferenceConfig` lowering (`stream`, `tool_choice`, `parallel_tool_calls`, `response_format`/`text.format`/`output_config.format`/`responseJsonSchema`, basis-point `temperature`/`top_p`, `stop_sequences`, OpenAI Responses `store: false`); fixed OpenAI `max_completion_tokens`/`max_output_tokens`, `reasoning_effort`, coalesced `AssistantText + AssistantToolUse`, `prompt_cache_key <= 51` chars, and `ToolResult.is_error`; added Gemini `call_id`, `parametersJsonSchema`, `maxOutputTokens`, and `compile_l2_to_gemini_cached_split`; enforced Anthropic `thinking_budget >= 1024`, leading-user message checks, `strip_cache_control_from_schema`, Zone 5 breakpoints, and `ttl: "1h"`; added `AssistantReasoning` lowering with cross-provider signature stripping; added pure RFC 4648 base64, `SlotEncoding::Base64Media`, `MediaBindingMap`, and `compile_l2_to_l3_with_media` across all 4 providers (including Anthropic array `tool_result.content`).
- **`audit`**: Added `AuditManifest`, `CompiledBundle`, `compile_with_trace`, `GatewayAttestation`, `attest_gateway_forwarding`, `verify_independent_audit` (wire trust-boundary scan + canonical rebuild + `attempt_taint` join verification), `plan_erasure`, `shred_bundle`, and `verify_shredded_audit`.
- **`response`**: Added pure bidirectional `lift_provider_response` (text, thinking/signatures, encrypted reasoning, parallel tool calls, normalized `ProviderUsage`) and `complete_turn` across all 4 providers.
- **`diagnostics`**: Added `diff_l0`, `diff_l1`, `analyze_prefix_reuse`, `reconcile_l3_budget`, and `verify_jcs_replay`.
- **`session`**: Added fluent `L0Builder`, `SourceUnitBuilder`, and pure functional `CompiledSession`.
- **Bindings, Fuzzing & Property Tests**: Added `crates/ctx-ir-wasm` (TypeScript/WASM bridge + `types.d.ts`), `crates/ctx-ir-py` (PyO3 bridge + `pyproject.toml` + `ctx_ir.pyi`), `fuzz/` libFuzzer targets, RFC 8785 §3.2.3/float vectors, `proptest` suites (`tests/rfc8785_and_properties.rs`), and comprehensive roadmap e2e tests (`tests/roadmap_e2e.rs`).
- **CI**: Expanded `.github/workflows/ci.yml` to a 3-OS matrix (`ubuntu-latest`, `macos-latest`, `windows-latest`), added a `bindings` job, and kept MSRV 1.75 checks for the core crate.

## [0.1.0] - 2026-11-28

### Added
- **`l0`**: Canonical semantic input (`L0ContextInput`, `SourceUnit`, `FactBlock`, `TurnGroup`, `SecurityLabel`), `validate_l0_input` (unique unit IDs, `unit.authority == unit.label.authority`, ordered 1:1 tool exchanges with globally unique `call_id`s), and strict RFC 8785 JCS `canonical_json_l0` / `digest_l0`.
- **`ifc`**: Total finite-product information-flow control evaluator (`evaluate_ifc`) and deterministic redactor/projector (`project_atom`) covering disclosure caveats, `ToolDefinition` provenance gating, irreversible-action `ExternalWeb` taint stripping, and blind evaluation standing elision.
- **`l1`**: Headroom reservation (`min(requested, context_window) - output_headroom - thinking_budget`), `MeasureOracle` / `FramingAwareOracle`, fail-closed overflow-checked required budgeting, 4-way strictly monotonic integer water-filling, and digest-verified narrow boxes-and-glue for non-verifiable spans.
- **`l2`**: Monotonic 6-zone prefix layout (`ToolCatalog -> TenantPolicy -> RolePlaybook -> FrozenFacts -> MissionMemory -> HistoryAndDeltas`), strict `TrustedDeterministic` restriction on Zones 0–3, injective XML data escaping, cache-stable Zone 1 header, chronological `TailEntry` `append_delta`, and IFC-enforced `compact_turns` with `SecurityLabel::join` taint preservation.
- **`l3`**: Pure wire lowering for `ProviderTarget::{Anthropic, OpenAI, Gemini}` keeping Zone 4 and deltas in user-role messages, invertible `EnvelopeTemplate` lens (`materialize()`, `lift_envelope()`) with slot-digest and index checks, and `validate_wire_artifact()`.
- **`examples/compile_demo.rs` & `tests/pipeline_e2e.rs`**: End-to-end compilation, verification, delta, and compaction demonstrations and integration tests.
