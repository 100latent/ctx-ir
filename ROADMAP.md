# Roadmap

## v0.3.0 — Production Foundations (Done, never published)
- Soundness fixes: `L2Layout::erase` (`ExecutionAndSubjects`, Zones 0–3, opaque tool-arg tombstones), `fork_subagent` / `tighten_policy` `max_disclosure` enforcement, streaming citations & IFC taint preservation (Gemini & Anthropic), `ContextBuilder::user_image` disclosure fix, `TurnBuilder` lineage ergonomics.
- Stable API completeness: `Session::{turn_count, turns, turns_to_compact, authorized_tool_calls, append_turn}`, `ContextBuilder::{from_input, stream}`, `WireRequest::{endpoint_path, required_headers}`, `TargetCapabilities::{openai_compatible, anthropic_bedrock, anthropic_vertex}`, HMAC-SHA256 authenticated `SessionSnapshot` envelopes, `pub mod prelude`, `doc(cfg)` badges.
- Bindings parity: fix `StepReceipt.cache_change`, expose `compile_l0`, `tighten_policy`, `sign_layout`/`verify_signed_layout`, `budget_shortfall`, `citations`/`server_tool_exchanges`, structured `extra_caveats`, bounded WASM pools, JS conditional exports (`node`/`browser`/`worker`).
- Packaging & release readiness: `scripts/check_versions.py`, `scripts/bump_version.py`, shared `build-wasm` job in `release.yml`, `manylinux` Python wheels, Maven/NuGet/Hex metadata, `deny.toml`, `benches/compiler_bench.rs`, `docs/COOKBOOK.md`, `docs/THREAT_MODEL.md`.

## v0.4.0 — First Published Release (Current Cycle)
- Tag and publish the Rust crate to **crates.io**. No other registry: the bindings stay installable from the repository, and their builds are attached to the GitHub Release with `SHA256SUMS.txt`.
- Cut `v0.4.0-rc.1` first, so the tag-triggered release path runs once before the real tag.
- Live provider tests (28 of 28 passed on 2027-01-01) and the handwritten-prompt comparison in `docs/BENCHMARKS.md`.

## v0.5.0 — Binding Registries & Ecosystem Adapters
- Publish the bindings to **PyPI** (as `ctx-ir-compiler`), **npm** (as `@100latent/ctx-ir`, with provenance), **NuGet**, **Maven Central**, tagged **Go** module (`bindings/go/vX.Y.Z` with embedded `ctx_ir.wasm`), and **Hex.pm** (with `rustler_precompiled` NIFs).
- Add `MediaSource::FileId`, `gs://` URIs, video/audio URLs, per-segment Anthropic cache TTL (`1h` prefix + `5m` tail), and replayable server-tool exchanges in `ModelResponse::into_turn()`.
- Ship thin raw-body adapters/starters for **Vercel AI SDK**, **LangGraph / PydanticAI**, **Microsoft.Extensions.AI (`IChatClient`)**, **Spring AI**, and **Elixir `Req`**.

## v1.0.0 — Stable Production Release
- Stabilize `audit` (`AuditManifest`, gateway attestation, post-shred verification) behind a versioned public contract.
- Replace raw JSON bags in bindings with strongly-typed structs/records for `Receipt`, `CompactionAdvice`, `EraseReport`, `StructuredOutput`, `ToolChoice`, and `ServerTool`.
- Nightly scheduled fuzzing + checked-in regression corpus across all 8 `libFuzzer` targets.
- Published live-provider compatibility pass matrix and Criterion/WASM benchmark results per release.

## Support & EOL Policy
- **Pre-1.0 (`0.x.y`)**: The latest minor release receives bug fixes and security patches. The previous minor release receives critical security fixes for 60 days after the new minor ships.
- **1.0+**: Security fixes follow `STABILITY.md` with at least 6 months overlap on minor upgrades.
