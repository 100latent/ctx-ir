# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- **`l1`**: The newest `TurnGroup` (the request being answered) is now always required. Under budget pressure it could previously be dropped while compilation still succeeded, producing a request with no question; it now counts toward the mandatory budget and fails closed with `MandatoryBudgetExceeded` if it cannot fit. When the newest group opens on the assistant side (a tool call with its results), the pin reaches back to the nearest group that opens with user text. Leading assistant-opening turns are trimmed from the kept history and reported as omissions, so the history never starts with an assistant message. Removed `unreachable!` panics from library paths.
- **`l0`**: `validate_turn_group` rejects an empty `TurnGroup` (`L0Error::EmptyTurnGroup`).
- **`ifc`**: Redaction under `irreversible_actions` + `ExternalWeb` now covers every model-visible field. JSON object keys are no longer echoed (only a field count), display names, unit IDs and fact IDs become opaque handles (`opaque_handle`), so identifier-shaped attacker text cannot pass through. MIME types are limited to an allowlist (`safe_mime_type`), and digest strings that are not SHA-256 hex are re-hashed (`safe_sha256_hex`). History is projected a whole group at a time through the new `project_turn_group` (used by L1 and `append_delta`): each part is judged under the group's aggregated label joined with its own, both sides of a redacted tool call share one opaque `call_id`, and a redacted call keeps its `tool_name` only when a trusted tool catalog declares it. `<retrieved-data id=…>` attributes of redacted units and deltas also use opaque handles.
- **`l2`**: `escape_xml_text` now escapes only `&`, `<` and `>` in element content (attributes use the new `escape_xml_attr`), which removes the ~2.3x inflation of JSON tool results. `<retrieved-data id=…>` attributes use `safe_identifier` (now `[A-Za-z0-9_-]{1,64}`, else an opaque handle).
- **`l2`** (breaking): `compact_turns` no longer takes a `policy` argument; it always runs under the layout's own policy. Passing a different policy could relabel a layout and let previously admitted content through under rules it was never checked against. Recompile from L0 to change policy.
- **`l2`**: `L2Layout` records `policy_digest`; `append_delta` and `compact_turns` refuse a layout whose `policy` was changed after compilation.
- **`l3`**: Anthropic lowering emits `thinking: {"type": "adaptive"}` for Claude 4.6 and later (a fixed `budget_tokens` is rejected by current models) and keeps `{"type": "enabled", "budget_tokens"}` for older model IDs, including Bedrock (`us.anthropic.claude-…`), Vertex (`claude-…@date`) and `claude-3-x-family` forms. An older model with a thinking budget under 1024 now fails with `InvalidGenerationBudget`.
- **`l3`**: Anthropic lowering now places a rolling `cache_control` breakpoint on the last content block of the conversation, so an agent loop's growing history is cached. At most 3 breakpoints go on the static prefix (end of system, end of Zones 1–2, Zone 4, then tools), chosen without looking at history so they do not move when history first appears. When the newest history entry adds more than 20 blocks (the cache lookback window) and a slot is free, the end of the previous entry also gets a breakpoint.
- **`l3`**: `validate_wire_artifact` now rejects provider-invalid requests: duplicate or malformed tool names, non-object tool schemas, Anthropic conversations that do not start with `user` or do not alternate roles, empty Anthropic text blocks, Gemini conversations that do not start with `user`, and unknown Anthropic `thinking` types, adaptive thinking with `budget_tokens`, non-object `tool_use` input, whitespace-only system text, schema `type` other than exactly `"object"` (Gemini accepts any case), non-object `properties`, Gemini roles that do not alternate `user`/`model`, non-array Gemini `tools` or `functionDeclarations`, and Gemini function names over 128 characters. OpenAI lowering no longer silently replaces a non-object schema with an empty one.

### Added
- **`receipt`**: `compile` returns a `CompilationResult` with the request, the layout (for `append_delta`) and a serializable `CompilationReceipt`: units kept per zone, redactions, every omission with its reason, the budget split, the measured request size, budget retries and the reserve held back. `compile_to_l3` is now a thin wrapper over it.
- **`receipt`**: prompt-cache diagnostics. `CacheFingerprint` digests the request settings, each prefix zone and each history entry; `explain_cache` compares two fingerprints and names the first change (`Target`, `Settings`, a `Zone`, or a `History` entry) and how much is still reusable.
- **`builder`**: `ContextBuilder`, a fluent and validated way to build `L0ContextInput` with labelled defaults for system prompts, policies, facts, tools, memory, retrieved content and history.
- **`import`**: `import_anthropic_messages` and `import_openai_chat` turn stored provider conversations into `TurnGroup` history, with per-tool labels (`ImportLabels::with_tool_label`). Unsupported content is refused, not dropped.
- **`l0`** (breaking): `TurnPartRole::AssistantReasoning` for signed model reasoning. Anthropic `thinking` / `redacted_thinking` blocks are replayed verbatim to Anthropic targets, never wrapped, escaped or given a cache breakpoint, and dropped for other providers or when IFC would redact them. `project_turn_group` takes the target provider and reports `dropped_reasoning`.
- **`l0`** (breaking): `L0ContextInput::request_params` (`RequestParams`): `temperature`, `top_p` and `stop_sequences` mapped to each provider's names (Gemini inside `generationConfig`), plus `extra` top-level fields. Keys ctx-ir writes itself are rejected. The validator rejects Anthropic extended thinking with a temperature other than 1.
- **`l0`**: `SecurityLabel::{trusted, sender_supplied, tool_output, external_web, with}`, `TargetModelSpec::new`, `Default for AttemptPolicy`, and `From<&str | String | serde_json::Value> for ContentAtom`.
- **`ifc`**: `is_redacted_atom` and `is_redacted_json` recognise content in redacted form.
- **`l1`/`l2`**: `L1Plan::verify` and `L2Layout::verify` re-check a plan or layout loaded from storage (IFC decisions, redacted form, trusted zones, policy and prefix digests, taint coverage). `compile_l1_to_l2`, `append_delta`, `compact_turns` and `compile_l2_to_l3` run them. New `CompileError::InconsistentState`.
- **`tests/golden/`**: exact wire requests for all four providers; regenerate with `CTX_IR_UPDATE_GOLDEN=1`.
- **Docs**: README quickstart uses the builder and importer and is now doctested; new `docs/ADOPTING.md` integration guide and `examples/agent_loop.rs`.
- **`l1`**: `MeasureOracle::measure_wire` (default: 4 bytes per token) for measuring a lowered request body.
- **`l3`**: `compile_l2_to_l3_checked` runs `validate_wire_artifact`, measures the final request with the oracle and fails closed with `L3Error::FinalBudgetExceeded`. `compile_to_l3` uses it, and when the request runs over it recompiles up to `MAX_BUDGET_RETRIES` times with part of the budget reserved, so optional content is dropped to make room.
- **`l1`**: `FramingAwareOracle` counts JSON and XML escaping, the `<retrieved-data>` wrapper on every non-tool unit, and a larger media descriptor, so its estimates track the lowered request more closely.
- **`l0`**: `policy_digest`.
- **`tests/correctness_regressions.rs`**: Regression tests for each fix above.

### Changed
- **`l1`/`l2`** (breaking): `L1Plan` and `L2Layout` fields are private, with read-only getters of the same names. Persisted copies still round-trip through serde and are re-verified on use.
- Docs now list all four provider targets (Anthropic, OpenAI Chat Completions, OpenAI Responses, Gemini). The OpenAI Responses lowering landed after 0.1.0 and is part of this release.

## [0.1.0] - 2026-11-28

### Added
- **`l0`**: Canonical semantic input (`L0ContextInput`, `SourceUnit`, `FactBlock`, `TurnGroup`, `SecurityLabel`), `validate_l0_input` (unique unit IDs, `unit.authority == unit.label.authority`, ordered 1:1 tool exchanges with globally unique `call_id`s), and strict RFC 8785 JCS `canonical_json_l0` / `digest_l0`.
- **`ifc`**: Total finite-product information-flow control evaluator (`evaluate_ifc`) and deterministic redactor/projector (`project_atom`) covering disclosure caveats, `ToolDefinition` provenance gating, irreversible-action `ExternalWeb` taint stripping, and blind evaluation standing elision.
- **`l1`**: Headroom reservation (`min(requested, context_window) - output_headroom - thinking_budget`), `MeasureOracle` / `FramingAwareOracle`, fail-closed overflow-checked required budgeting, 4-way strictly monotonic integer water-filling, and digest-verified narrow boxes-and-glue for non-verifiable spans.
- **`l2`**: Monotonic 6-zone prefix layout (`ToolCatalog -> TenantPolicy -> RolePlaybook -> FrozenFacts -> MissionMemory -> HistoryAndDeltas`), strict `TrustedDeterministic` restriction on Zones 0–3, injective XML data escaping, cache-stable Zone 1 header, chronological `TailEntry` `append_delta`, and IFC-enforced `compact_turns` with `SecurityLabel::join` taint preservation.
- **`l3`**: Pure wire lowering for `ProviderTarget::{Anthropic, OpenAI, Gemini}` keeping Zone 4 and deltas in user-role messages, invertible `EnvelopeTemplate` lens (`materialize()`, `lift_envelope()`) with slot-digest and index checks, and `validate_wire_artifact()`.
- **`examples/compile_demo.rs` & `tests/pipeline_e2e.rs`**: End-to-end compilation, verification, delta, and compaction demonstrations and integration tests.
