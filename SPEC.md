# Context Compiler IR (CCIR): Multi-Level Compilation, Information-Flow Control, and Verifiable Wire Lowering for LLM Agents

> **Status:** Open Architecture & Reference Specification (v0.2 — covers `Anthropic`, `OpenAI` Chat Completions, `OpenAiResponses`, and `Gemini`, plus Waves 0–3 capabilities)  
> **Scope:** Vendor-neutral, runtime-agnostic, pure zero-I/O Rust specification for deterministic LLM context compilation, information-flow security enforcement, prompt-cache prefix stability, and gateway auditability.  
> **Implemented Wave 0–3 highlights beyond v0.1:** `OpenAiResponses` (`/v1/responses`) lowering & import, all four provider importers (`import_anthropic_messages`, `import_openai_chat`, `import_openai_responses`, `import_gemini_contents`), PDF/audio/`ImageDetail` media payloads & Gemini 3 `multimodal_tool_responses`, `Citation` & `ServerToolExchange` capture with automatic external-web tainting, `ToolPermissions::max_disclosure`, `StructuredOutput` / `ToolChoice` / `CacheTtl`, zero-dependency `BpeCounter`, `Session` lifecycle (`authorize_tool_call`, `erase`, `tighten_policy`, `fork`, `render_gemini_cached_split`, `observe_usage`, `apply_calibration`), `SessionSnapshot` & callback-signed layout persistence (`to_signed_json` / `from_signed_json`), and the `audit` verification / crypto-shredding module (`unstable-internals`).

---

## 1. Why Agent Context Needs a Real Compiler IR

Production LLM agents no longer assemble a single system string and a chat array. A serious agent runtime must combine:

- Static instructions, policies, playbooks, and tool schemas;
- Durable task specs, handover notes, and verified domain facts (including *disputed* facts that must never be dropped quietly);
- Dynamic memory, documents, web captures, code-sandbox outputs, and multimodal inputs (images with optional `ImageDetail`, PDFs, and audio);
- Multi-turn conversation history, compaction boundaries, and provider-specific prompt-cache controls (Anthropic `cache_control`, OpenAI `prompt_cache_key` + prefix routing, Gemini `systemInstruction` / `cachedContent`).

When systems jump straight from application objects to flat `String` templates—or emit provider JSON directly inside business logic—five failure modes appear reliably in production:

1. **Prompt-Cache Prefix Fragility:** Reordering a tool list, embedding volatile per-execution IDs into Zone 1 prefixes, formatting map keys nondeterministically, or shrinking a mid-prefix item as conversation history grows silently drops prompt-cache hit rates from >85% to ~0%.
2. **Untrusted Content & Taint Leakage:** Ad-hoc `<retrieved-data>` string wrapping happens too late. Screenshots, external web pages, or untrusted tool outputs slip into system instructions or into irreversible high-risk tool executions without machine-checkable information-flow guarantees.
3. **Budget Drift & Non-Monotonic Shedding:** Estimating `chars / 4` before escaping, tool schema serialization, and framing disagrees with actual provider bytes/tokens after lowering, causing either last-second silent truncation or opaque HTTP 400s when output + thinking-token headroom exceeds the context window.
4. **Tool-Call / Compaction Corruption:** Truncating or compacting history blindly can split an assistant tool call from its tool result (immediate provider 400), drop disputed domain knowledge, or launder untrusted provenance marks off summarized turns.
5. **Unverifiable Audit Trail:** Once text is flattened into one wire payload, neither the model gateway nor an offline auditor can reconstruct *which bytes came from a trusted deterministic renderer vs. a tool vs. user input*, nor which items were omitted and why.

The solution is **not** heavyweight C++/LLVM machinery (like LLVM/MLIR dialects or runtime SSA pass managers). LLM context has no loops, registers, or control-flow graphs; it is an ordered, provenance-tagged, budgeted document structure with strict deterministic serialization requirements.

Instead, CCIR adopts **the core compiler discipline in small, pure, zero-I/O Rust algebraic data types**: progressive lowering across statically checked boundaries, where each boundary makes an entire class of production bugs **unrepresentable**.

---

## 2. Architecture Overview

CCIR models context compilation as four pure strata (`L0 -> IFC -> L1 -> L2 -> L3`), paired with an **invertible wire lens** shared with the model gateway and offline verifier:

```mermaid
flowchart LR
    subgraph PureCore["Pure, Zero-I/O Compiler Core (In-Process or Worker)"]
        L0["L0: Semantic Inputs & Security Labels"] -->|"IFC Lattice + Caveats + 4-Way Water-Fill"| L1["L1: Projected & Budgeted Plan"]
        L1 -->|"Typed 6-Zone Placement + Injective Escaping"| L2["L2: Monotonic 6-Zone Prefix Layout"]
        L2 -->|"Deterministic append_delta / compact_turns"| L2
        L2 -->|"Provider Lowering (Anthropic / OpenAI / Gemini)"| L3["L3: Wire Body + EnvelopeTemplate + SegmentMap"]
    end

    L3 -->|"wire_body + envelope + segment_map"| GW["Model Gateway (lift_envelope / materialize)"]
    GW -->|"Actual Forwarded Digest + Kept-Prefix Manifest"| LOG["Immutable Audit Log"]
    LOG -->|"Verify Slot Digests + Static Envelope Chunks"| VER["Independent Verifier"]
    L0 -.->|"RFC 8785 JCS Replay & Digest Diff"| EVAL["Offline Eval & Cache Diagnostics"]
```

### The Legality Principle

Borrowed directly from multi-level compiler design: **a separate IR level is justified only if it makes a previously representable bug impossible or independently verifiable.** Every layer transition enforces concrete structural invariants by type:

| Transition | Enforced Invariants (Impossible by Type Downstream) |
|---|---|
| `L0 -> IFC -> L1` | Unique unit IDs & `unit.authority == unit.label.authority`, strict 1:1 ordered tool-call/result pairs with globally unique `call_id`s, finite-lattice IFC (`ToolDefinition` provenance gating, disclosure caveats, web-taint stripping across prose/JSON/media/metadata for irreversible actions), output/thinking headroom reservation, fail-closed required-unit checks, 4-way strictly monotonic integer water-filling, narrow boxes-and-glue only on digest-verified non-verifiable spans, and stripped raw payloads from `L1Plan`. |
| `L1 -> L2` | Strictly monotonic 6-zone ordering (`ToolCatalog -> TenantPolicy -> RolePlaybook -> FrozenFacts -> MissionMemory -> HistoryAndDeltas`), Zones 0–3 restricted **strictly** to `ProvenanceOrigin::TrustedDeterministic`, Zone 4 injective escaping for all `SenderSupplied`/`ToolSupplied`/`ExternalWeb`/memory items, cross-run cache-stable Zone 1 header (no `execution_id`, hashed tenant identity), chronological `TailEntry` ordering, budget enforcement in `append_delta`, and IFC-gated `compact_turns` with `SecurityLabel::join` taint preservation. |
| `L2 -> L3` | Provider-faithful lowering (output limit `output_headroom` plus the reasoning reserve on every provider, `Reasoning` mapped to each model's effort, level or budget field and refused with `UnsupportedReasoning` when the model has no equivalent, `StructuredOutput` / `ToolChoice` / `CacheTtl`, <= 4 top-level `cache_control` sites with a rolling breakpoint on the conversation tail, OpenAI tenant-hashed `prompt_cache_key`, OpenAI Responses `/v1/responses`, Gemini `GenerateContent` and explicit cached splits, Zone 4 and deltas placed strictly in user-role messages), paired **by construction** with an invertible `EnvelopeTemplate + SegmentSpan` lens (`materialize()` / `lift_envelope()`) enforcing `slot_index` and `expected_decoded_digest`, and `validate_wire_artifact()` (which also rejects provider-invalid requests: tool-name and schema errors, role order, empty text). `compile_l2_to_l3_checked` validates and re-measures the final request body with `MeasureOracle::measure_wire` and fails closed with `FinalBudgetExceeded`. |

---

## 3. Design Principles & Explicitly Rejected Alternatives

### Adopted Principles
- **Purity at the Core:** Selection, IFC admission, budgeting, layout, and provider lowering require **zero I/O, zero database access, and zero mutable global caches**.
- **Explicit Erasure / Key Propagation:** Every item derived from a decryptable secret or tenant record carries its `content_key_ids` and `EncryptionScope` (`Tenant | Execution | Subjects | ExecutionAndSubjects`) through to the gateway manifest so key-destruction erasure and per-subject retention work end-to-end.
- **Compiler Claims Are Never Self-Certified:** The gateway hashes the actual bytes it forwards; an independent verifier invokes `lift_envelope()` and `materialize()` to verify every `SlotIndexMismatch` / `SlotDigestMismatch` and account for 100% of `wire_body` bytes.

### Rejected Alternatives (and Why)

| Alternative | Why Rejected |
|---|---|
| **LLVM / MLIR / Dynamic Pass Manager** | Built for SSA value graphs, CFGs, and affine loops; drags C++ toolchains/FFI into a security-critical pure boundary without helping provenance, omission proofs, or prompt caching. |
| **Single Flat `Vec<Segment>` Only** | Lets callers insert volatile tail data ahead of static layers, mix instructions with unescaped data, or serialize untrusted prose before policy stripping runs. |
| **0/1 Knapsack / ILP Budget Optimizer** | Combinatorially unstable: a 50-byte shift in one item can flip unrelated items across the whole context, destroying prompt-cache prefix reuse and confounding audit explanations. Replaced by **4-way strictly monotonic integer water-filling** over fixed priority tiers. |
| **In-Core Reactive Query Database** | Embedding an in-RAM dependency DAG inside the pure compiler holds decrypted content across calls (violating stateless purity and complicating key-destruction revocation) and fails to cross FFI/process boundaries. Replaced by **explicit `L2Layout` + `append_delta` / `compact_turns` pure transitions**. |
| **Runtime Datalog Engine (in v0.1)** | Overkill when security rules span a finite product lattice; a total Rust evaluator over a finite product lattice can be **exhaustively unit-tested over the entire Cartesian state space**. |

---

## 4. Detailed IR Specification (`L0` through `L3`)

### 4.1 `L0`: Canonical Semantic Inputs & Security Metadata

`L0ContextInput` captures everything known *before* policy filtering, budgeting, or target-model layout:

- `TargetModelSpec` with `ProviderTarget::{Anthropic, OpenAI, OpenAiResponses, Gemini}`, `context_window`, `requested_budget: Option<u32>`, `output_headroom`, `reasoning: Reasoning` (`ProviderDefault`, `Off`, `Effort(level)`, `Budget(tokens)`).
- `AttemptPolicy` with `irreversible_actions`, `disclosure_caveats: Vec<Caveat>` (`DisclosableOnly`, `NoExternalContent`, `MaxDisclosure(scope)`, `MaxProvenance(origin)`), `blind_evaluation`, `hired_delegation`, `tool_permissions`.
- `SecurityLabel` with `authority: AuthorityTier`, `disclosure: DisclosureScope` (`Public < Internal < TenantRestricted < Confidential < Secret`), `provenance: ProvenanceOrigin` (`TrustedDeterministic < SenderSupplied < ToolSupplied < OutsideSupplied < ExternalWeb`), `content_key_ids: Vec<String>`, `encryption_scope: EncryptionScope`, and associative/commutative/idempotent `SecurityLabel::join`.
- `ContentAtom`: `Text(String)`, `TypedJson(serde_json::Value)`, `Fact(FactBlock)`, `MediaRef { ... }`, `DigestOnlyRef { ... }`. A `MediaRef` with `source: Some(MediaSource::{Base64, Url})` carries pixels: base64 data must match its descriptor (decoded length, SHA-256, format, dimensions) and URLs must be `https://`; `validate_l0_input` refuses one that does not (`L0Error::InvalidMedia`).
- `SourceUnit` with `Retention::{Required(RequiredReason), Optional { tier, score_bp, zone_hint }}`, `verifiable_claim: bool`, and optional `alternates: Vec<AlternateForm>` verified by `canonical_atom_digest`.
- `TurnGroup` enforcing strict ordered 1:1 `AssistantToolUse` -> `ToolResult` exchanges with globally unique `call_id`s across `history`.

`L0ContextInput` provides strict RFC 8785 JCS canonical JSON serialization (`canonical_json_l0`, including UTF-16 code-unit key sorting and ECMA-262 number formatting) and SHA-256 digest (`digest_l0`).

### 4.2 `IFC` & `L0 -> L1`: Finite-Lattice IFC & 4-Way Monotonic Water-Filling

1. **Finite-Lattice Information-Flow Control (`evaluate_ifc`):**
   Evaluates `(AttemptPolicy, SecurityLabel, AtomClass, RetentionClass) -> IfcDecision`:
   - **Rule A (Irreversible Actions vs. Web Taint):** If `policy.irreversible_actions && label.provenance == ProvenanceOrigin::ExternalWeb`, ALL atom classes (`Text`, `MediaRef`, `TypedJson`, `FactBlock`, `DigestOnlyRef`) are stripped/projected (`IfcDecision::AdmitRedactedProjection`) so zero untrusted free-text prose, JSON string values, metadata prose, or raw pixels survive into `L1Plan`.
   - **Rule A2 (Per-Tool Permissions):** `policy.tool_permissions` gives each tool the most tainted provenance it may act under; every offered tool must be listed. Under `MixedToolRule::RedactContent`, content above the strictest listed limit is redacted as in Rule A. Under `RefuseCalls` it is admitted, and `L2Layout::authorize_tool_call` refuses a tool whose limit is below the provenance of `L2Layout::visible_label` (the join over content the model can read). The compiler cannot enforce `RefuseCalls` by itself: the runtime must ask before running each call.
   - **Rule B (Attempt-Level Taint Tracking):** Tracks running `SecurityLabel` across all admitted items (`attempt_taint`) via `SecurityLabel::join`.
   - **Rule C (Disclosure Caveats, Hired Delegation, & Tool Provenance):** Enforces, in this order: `DisclosureScope::Secret` is excluded under every policy and before any redaction (no projection, digest or alternate form of it reaches the wire); `NoExternalContent` excludes outside provenance (`OutsideSupplied` and `ExternalWeb`) and `MaxProvenance(cap)` excludes provenance above `cap`; `DisclosableOnly` admits `Public` only and `MaxDisclosure(cap)` excludes disclosure above `cap`; under `hired_delegation`, `Confidential` and any label both private (above `Public`) and outside are excluded; `AtomClass::ToolDefinition` must be `TrustedDeterministic`. An excluded required item refuses the compile; an excluded optional item is omitted.
   - **Rule C2 (Attempt-Level Policy):** A `hired_delegation` policy must choose a side with its caveats, excluding either all private content or all outside content (`validate_policy`, `L0Error::HiredDelegationSideUnchosen`). `check_attempt_taint` holds the join of everything admitted to the same rules (no `Secret`, within the caveats' disclosure and provenance ceilings, never private together with outside for a hired delegate). It runs at the end of `compile_l0_to_l1`, in `append_delta` and `compact_turns`, and in `L1Plan::verify` and `L2Layout::verify` (so before every lowering), failing with `CompileError::AttemptRefusedByPolicy`.
   - **Rule C3 (No Bypass by Degradation or Compaction):** An alternate form is admitted only under the same verdict as its unit. A compaction summary is labelled with the join of the compacted entries and, through `compact_turns_with_sources`, of anything else its writer read, and is judged as required content; reconciled facts and incremental deltas are judged like units.
   - **Rule D (Blind Evaluation Mode):** When `policy.blind_evaluation == true`, `standing_score_bp` on `FactBlock` nodes is elided deterministically at `L0 -> L1` for both units and `TurnGroup` parts.

2. **Headroom Reservation:**
   ```text
   effective_window    = match requested_budget { Some(b) => min(b, context_window), None => context_window }
   usable_input_budget = effective_window - output_headroom - reasoning_reserve
   ```
   Checked `u64` arithmetic fails closed with `CompileError::HeadroomExceedsWindow` if `output_headroom + reasoning_reserve >= effective_window`. `reasoning_reserve` is the token budget, a fixed amount per effort level, or 0 for `Off` and `ProviderDefault`.

3. **4-Way Strict Monotonic Integer Water-Filling & Narrow Boxes-and-Glue:**
   - The newest `TurnGroup` in `history` (the request being answered) is pinned as `Required` and counted here; it is never shed. If it opens on the assistant side, the pin extends back to the nearest group that opens with user text. After suffix admission, leading assistant-opening turns are dropped so the kept history starts with a user turn.
   - First, measure all admitted `Required` units using `MeasureOracle` (accounting for full serialized `ToolDefinition` JSON, `AssistantToolUse` arguments, XML escaping expansion, and each image's `media::billed_media_tokens`) using overflow-checked `u64` sums. If `required_cost > usable_input_budget`, fail closed with `CompileError::MandatoryBudgetExceeded`.
   - Second, distribute remaining budget across **4 independent slots** (`[DurableFacts, MissionMemory, SupplementalHistoryUnits, TurnHistory]`) via weighted integer water-filling (`[4, 3, 2, 3]`), redistributing capacity only from slots whose full demand is satisfied. Because `TurnHistory` has its own independent slot, admitting an optional unit at `B2 > B1` can never evict a previously admitted turn.
   - Third, **strict prefix/suffix selection**: stop at the first item or turn that cannot fit and record every dropped unit and dropped turn in `L1Plan::omissions`, guaranteeing `selected(B1) <= selected(B2)` and `turns(B1) <= turns(B2)` for all `B1 < B2`.
   - **Pinned group (optional).** `L0ContextInput::pinned_group` names units that share a cap, `max_tokens`, and is fitted after the mandatory check and before water-filling. Its required units use the cap first, and measuring over it fails closed with `CompileError::PinnedGroupOverCap`. Then each optional unit, in the group's order, is kept whole if it fits what is left of both the cap and the budget, and is otherwise omitted (`BudgetExceeded`) and the next is tried. No alternate form is used. Units already left out by policy or lineage are passed over, and one that policy redacted counts at its stub's size. The tokens kept are `BudgetAllocation::pinned_group_used`; the remaining budget is water-filled over the other content. Within one fit, `selected(B1) <= selected(B2)` then holds only where `B1` leaves room for the whole cap after overhead and mandatory content: below that, a larger budget can admit a longer unit earlier in the group and displace a shorter one.
   - Fourth, **narrow boxes-and-glue**: alternate `RepresentationForm` (`Medium | Compact | CompressedSchema | ByteRangeExcerpt | Pointer`) is permitted **only** when `verifiable_claim == false` and `canonical_atom_digest(&alt.atom) == alt.producer_digest_sha256`. `L1Plan` strips unselected alternates and unredacted raw payloads.

### 4.3 `L1 -> L2`: Explicit 6-Zone Prefix Layout, `append_delta`, & `compact_turns`

`L2Layout` enforces strict monotonic prefix ordering and provenance isolation:

1. **Zone 0 (`zone0_tool_catalog`):** Attempt-frozen tool definitions (`TrustedDeterministic` only).
2. **Zone 1 (`zone1_tenant_header`, `zone1_tenant_policy`):** Hashed `TenantIsolationHeader` (without `execution_id`) + org/tenant policy segments (`TrustedDeterministic` only).
3. **Zone 2 (`zone2_role_playbook`):** Role identity, rules, playbooks (`TrustedDeterministic` only).
4. **Zone 3 (`zone3_frozen_facts`):** Frozen authoritative facts (`TrustedDeterministic` only).
5. **Zone 4 (`zone4_mission_memory`):** Mission, memory, and ALL `SenderSupplied`, `ToolSupplied`, and `ExternalWeb` segments wrapped strictly via injective XML escaping.
6. **Zone 5 (`zone5_history_and_deltas`):** Chronological `Vec<TailEntry>` (`Turn(LoweredTurnGroup)` | `Delta(TailDelta)`).

Pure incremental transitions:
- `append_delta(prior, new_turn, state_deltas, oracle)` enforces `prior.policy`, global `call_id` uniqueness, and `usable_input_budget`, returning a `KeptPrefixReport` proving `frozen_prefix_digest` is unchanged.
- `compact_turns(prior, compact_count, summary_id, summary_text, reconciled_facts, oracle)` always runs under `prior.policy` (a policy change requires recompiling from L0), cuts strictly at a `TurnGroup` boundary, folds `SecurityLabel::join` over all compacted turns and interleaved deltas, evaluates `summary_text` and `reconciled_facts` through `evaluate_ifc` + `project_atom`, routes non-`TrustedDeterministic` facts to Zone 4, replaces an equally or less trusted earlier version of a reconciled fact, and re-verifies `usable_input_budget`.
- Either one fails with `CompileError::TailBudgetExceeded` when the result does not fit; `CompilePipelineError::budget_shortfall` reports that and the other two over-budget errors in one shape.
- `Session` holds a layout and an oracle and runs these transitions in place. A failed step leaves it unchanged, and each `render` returns the request with a `StepReceipt`.

`compaction_advice(layout, settings, incoming_tokens, oracle)` is a read-only query over the same token counts. It returns `Required` exactly when appending `incoming_tokens` would exceed `usable_input_budget`, and `Recommended` from a configurable share of it, with the smallest `compact_count` that reaches the target size.

### 4.3.1 Source Versions & Dependencies (`lineage`)

`Lineage` maps item IDs (units, history parts, deltas) to the `(source, version)` pairs they were read from and the items they were derived from. `stale` is the least set that contains every invalidated item, every item with a source whose declared current version differs or is removed, and every item derived from a member. Versions compare by equality only; an undeclared current version counts as unchanged.

- **`Drop`:** `compile_l0_to_l1` removes stale units and stubs stale history parts before IFC and budgeting, so they cost nothing. Required facts are dropped; other required units fail with `CompileError::StaleRequired`.
- **`Flag`:** content stays and a trusted Zone 5 delta (`stale-notice`) names it, using only identifiers already reduced for the wire. L1 reserves the cost of naming every stale item, so admission stays monotone in the budget.
- **Invariant:** no stale item in an `L2Layout` is left neither dropped nor flagged. `refresh_sources`, `append_delta` and `compact_turns` restore it, and `L2Layout::verify` checks it before every lowering.
- **Compaction:** a summary is derived from the entries it replaces. A reconciled fact with changed content invalidates the dependents of the old version, except the summary written with it.

### 4.4 `L2 -> L3`: Provider Lowering & Invertible `EnvelopeTemplate` Lens

`L3` lowers `L2Layout` into an `L3WireArtifact` containing:
1. `wire_body: Vec<u8>` (exact canonical UTF-8 JSON bytes sent on the wire);
2. `envelope: EnvelopeTemplate` (static JSON syntax chunks + typed slots `SlotEncoding::{JsonString, RawJson}` covering all data payloads, identifiers, `model_id`, `tool.name`, and `call_id`);
3. `segment_map: Vec<SegmentSpan>` (for each slot: `origin`, `producer_ref`, `content_key_ids`, `security_label`, `decoded_digest`, exact `(wire_start, wire_end)` byte offsets);
4. `whole_request_digest: String` (SHA-256 of `wire_body`).

`L3WireArtifact::request` gives the body, provider and digest alone (`WireRequest`). Bodies and segments serialize as text; the older number arrays still load.

Trust boundary on wire:
- Only Zones 1–3 (`TrustedDeterministic`) enter Anthropic `system`, the OpenAI instruction role, or Gemini `systemInstruction`. The OpenAI instruction role is `TargetModelSpec::instruction_role`: `Developer` (default) sends one `developer` message per block, each its own slot; `System` sends one leading `system` message holding every block, separated by a blank line, as one slot whose `producer_ref` joins the block producers with `+` and whose label is the join of theirs.
- When Zones 4 and 5 are both empty, lowering fails with `L3Error::EmptyConversation` unless `L0ContextInput::opening_turn` is set; then that text is sent as a single trusted user message (`producer_ref` `opening_turn`, `TrustedDeterministic`). Its token cost is part of the fixed overhead whether or not it is sent.
- Zone 4 (`SenderSupplied` / `ToolSupplied` / `ExternalWeb` / memory) and Zone 5 `TailEntry::Delta` entries lower strictly inside user-role messages.
- Reasoning state goes back only to the provider that produced it, byte-equivalent, and only where IFC admits it in full: Anthropic thinking blocks, OpenAI Responses items with `encrypted_content`, Gemini thought signatures. For Gemini 3 and later, the first `functionCall` of a step without a signature carries `skip_thought_signature_validator`, and calls and responses carry matching `id`s.
- A parsed reply is labelled with the join of the labels of all content the model could read in the request (`response::output_label`), with at least `UserInput` authority and `SenderSupplied` provenance. Content redacted in that request contributes the rest of its label, but not its provenance.
- Images (`MediaRef` with a source) lower to native image blocks only in user-side content: Anthropic `image`, OpenAI Chat `image_url`, OpenAI Responses `input_image` (also in `function_call_output`), Gemini `inlineData` / `fileData`. A wrapped (web, tool or Zone 4) image keeps its `<retrieved-data>` text block in front of it. Pixels only come from content IFC admits in full; `L2Layout::verify` refuses a layout that breaks this.
- Image slots are listed in `L3WireArtifact::media_slots`; `measure_artifact` budgets each image by `billed_media_tokens` (pixel-based) instead of its encoded length.

Shared invertible lens primitives:
- `materialize(envelope: &EnvelopeTemplate, decoded_segments: &[&[u8]]) -> Result<Vec<u8>, L3Error>`
- `lift_envelope(envelope: &EnvelopeTemplate, wire_body: &[u8]) -> Result<LiftedEnvelope, L3Error>`
- `validate_wire_artifact(artifact: &L3WireArtifact) -> Result<ValidationReport, L3Error>`

**Translation Validation Laws:**
1. **Byte-Exact Rebuild & Slot Integrity:** `materialize` and `lift_envelope` enforce `slot.slot_index == idx` (`SlotIndexMismatch`) and `sha256(decoded) == slot.expected_decoded_digest` (`SlotDigestMismatch`), and `materialize(&artifact.envelope, &decoded_refs) == artifact.wire_body`.
2. **Total Coverage & Zero Unaccounted Bytes:** `lift_envelope` structurally parses every JSON slot token, verifies every static chunk byte-for-byte, and `validate_wire_artifact` verifies checked byte equality (`accounted_segment_bytes + chunk_bytes == wire_body.len()`).
3. **Adversarial Duplicate-Text Attribution:** Identical text appearing in untrusted tool output and trusted/sender prompts occupies distinct byte offsets and distinct `producer_ref` / `origin` entries.

---

## 5. Guarantees & Non-Goals

### Guarantees
- Zero I/O, zero ambient state, deterministic output across platforms.
- Exhaustively tested finite-lattice IFC rules across `2,764,800` Cartesian states.
- Fail-closed headroom and required-unit budgeting with overflow-checked `u64` arithmetic.
- Strictly monotonic 4-way integer water-filling (`selected(B1) <= selected(B2)` and `turns(B1) <= turns(B2)` for all `B1 < B2`; with a pinned group, for budgets that leave room for its whole cap).
- Byte-for-byte invertible `EnvelopeTemplate` round-trips with cryptographic slot-digest enforcement across Anthropic, OpenAI Chat Completions, OpenAI Responses, and Gemini (`GenerateContent`).

### Non-Goals
- Network HTTP clients, retry loops, or provider SDK bindings.
- Exact vendor-proprietary BPE/SentencePiece tokenizer tables (the default `tokens::HeuristicCounter` estimates per provider; exact tokenizers plug in via `tokens::TokenCounter` or `MeasureOracle`).
- Persistent databases or secret key storage (the compiler propagates `content_key_ids` and `EncryptionScope` so external gateways/stores can enforce erasure).
