# Context Compiler IR (CCIR): Multi-Level Compilation, Information-Flow Control, and Verifiable Wire Lowering for LLM Agents

> **Status:** Open Architecture & Reference Specification (v0.1)  
> **Scope:** Vendor-neutral, runtime-agnostic, pure zero-I/O Rust specification for deterministic LLM context compilation, information-flow security enforcement, prompt-cache prefix stability, and gateway auditability.

---

## 1. Why Agent Context Needs a Real Compiler IR

Production LLM agents no longer assemble a single system string and a chat array. A serious agent runtime must combine:

- Static instructions, policies, playbooks, and tool schemas;
- Durable task specs, handover notes, and verified domain facts (including *disputed* facts that must never be dropped quietly);
- Dynamic memory, documents, web captures, code-sandbox outputs, and multimodal inputs (images, PDFs);
- Multi-turn conversation history, compaction boundaries, and provider-specific prompt-cache controls (Anthropic `cache_control`, OpenAI `prompt_cache_key` + prefix routing, Gemini `systemInstruction` / `cachedContent`).

When systems jump straight from application objects to flat `String` templates—or emit provider JSON directly inside business logic—five failure modes appear reliably in production:

1. **Prompt-Cache Prefix Fragility:** Reordering a tool list, inserting a volatile timestamp ahead of durable context, formatting map keys nondeterministically, or shrinking a mid-prefix item as conversation history grows silently drops prompt-cache hit rates from >85% to ~0%.
2. **Untrusted Content & Taint Leakage:** Ad-hoc `<retrieved-data>` string wrapping happens too late. Screenshots, external web pages, or untrusted tool outputs slip into system instructions or into irreversible high-risk tool executions without machine-checkable information-flow guarantees.
3. **Budget Drift & Non-Monotonic Shedding:** Estimating `chars / 4` before escaping and framing disagrees with actual provider bytes/tokens after lowering, causing either last-second silent truncation or opaque HTTP 400s when output + thinking-token headroom exceeds the context window.
4. **Tool-Call / Compaction Corruption:** Truncating or compacting history blindly can split an assistant tool call from its tool result (immediate provider 400), drop disputed domain knowledge, or launder untrusted provenance marks off summarized turns.
5. **Unverifiable Audit Trail:** Once text is flattened into one wire payload, neither the model gateway nor an offline auditor can reconstruct *which bytes came from a trusted deterministic renderer vs. an external tool vs. user input*, nor which items were omitted and why.

The solution is **not** heavyweight C++/LLVM machinery (like LLVM/MLIR dialects or runtime SSA pass managers). LLM context has no loops, registers, or control-flow graphs; it is an ordered, provenance-tagged, budgeted document structure with strict deterministic serialization requirements.

Instead, CCIR adopts **the core compiler discipline in small, pure, zero-I/O Rust algebraic data types**: progressive lowering across statically checked boundaries, where each boundary makes an entire class of production bugs **unrepresentable**.

---

## 2. Architecture Overview

CCIR models context compilation as four pure strata (`L0 -> IFC -> L1 -> L2 -> L3`), paired with an **invertible wire lens** shared with the model gateway and offline verifier:

```mermaid
flowchart LR
    subgraph PureCore["Pure, Zero-I/O Compiler Core (In-Process or Worker)"]
        L0["L0: Semantic Inputs & Security Labels"] -->|"IFC Lattice + Caveats + Water-Fill Budget"| L1["L1: Policy-Admitted & Budgeted Plan"]
        L1 -->|"Typed 6-Zone Placement + Injective Escaping"| L2["L2: Monotonic 6-Zone Prefix Layout"]
        L2 -->|"Deterministic append_delta / compact_turns"| L2
        L2 -->|"Provider Lowering (Anthropic / OpenAI / Gemini)"| L3["L3: Wire Body + EnvelopeTemplate + SegmentMap"]
    end

    L3 -->|"wire_body + envelope + segment_map"| GW["Model Gateway (lift_envelope / materialize)"]
    GW -->|"Actual Forwarded Digest + Kept-Prefix Manifest"| LOG["Immutable Audit Log"]
    LOG -->|"Re-render Deterministic Segments + Verify Producer Digests"| VER["Independent Verifier"]
    L0 -.->|"Canonical JCS Replay & Digest Diff"| EVAL["Offline Eval & Cache Diagnostics"]
```

### The Legality Principle

Borrowed directly from multi-level compiler design: **a separate IR level is justified only if it makes a previously representable bug impossible or independently verifiable.** Every layer transition enforces concrete structural invariants by type:

| Transition | Enforced Invariants (Impossible by Type Downstream) |
|---|---|
| `L0 -> IFC -> L1` | Finite-lattice information-flow control (IFC), disclosure caveats, web-taint free-text/screenshot stripping for irreversible actions, output/thinking headroom reservation, required-item fail-closed refusal, strict monotonic integer water-filling, narrow boxes-and-glue only on non-verifiable producer spans, exhaustive omission log. |
| `L1 -> L2` | Strictly monotonic 6-zone ordering (`ToolCatalog -> TenantPolicy -> RolePlaybook -> FrozenFacts -> MissionMemory -> HistoryAndDeltas`), separation of instructions vs. injectively escaped data, atomic `TurnGroup` tool-call/result pairs, frozen prefix digest boundary, `SecurityLabel` supremum join on compaction. |
| `L2 -> L3` | Provider-faithful lowering (Anthropic cache-breakpoint cap <= 4, strict tool pairing, OpenAI tenant-isolated `prompt_cache_key`, Gemini `GenerateContent` parts), paired **by construction** with an invertible `EnvelopeTemplate + SegmentSpan` lens (`materialize()` / `lift_envelope()`) and `validate_wire_artifact()`. |

---

## 3. Design Principles & Explicitly Rejected Alternatives

### Adopted Principles
- **Purity at the Core:** Selection, IFC admission, budgeting, layout, and provider lowering require **zero I/O, zero database access, and zero mutable global caches**.
- **Explicit Erasure / Key Propagation:** Every item derived from a decryptable secret or tenant record carries its `content_key_ids` and `EncryptionScope` through to the gateway manifest so key-destruction erasure and per-subject retention work end-to-end.
- **Compiler Claims Are Never Self-Certified:** The gateway hashes the actual bytes it forwards; an independent verifier invokes `lift_envelope()` and `materialize()` to account for 100% of `wire_body` bytes and check producer digests.

### Rejected Alternatives (and Why)

| Alternative | Why Rejected |
|---|---|
| **LLVM / MLIR / Dynamic Pass Manager** | Built for SSA value graphs, CFGs, and affine loops; drags C++ toolchains/FFI into a security-critical pure boundary without helping provenance, omission proofs, or prompt caching. |
| **Single Flat `Vec<Segment>` Only** | Lets callers insert volatile tail data ahead of static layers, mix instructions with unescaped data, or serialize untrusted prose before policy stripping runs. |
| **0/1 Knapsack / ILP Budget Optimizer** | Combinatorially unstable: a 50-byte shift in one item can flip unrelated items across the whole context, destroying prompt-cache prefix reuse and confounding audit explanations. Replaced by **strict monotonic integer water-filling** over fixed priority tiers. |
| **In-Core Reactive Query Database** | Embedding an in-RAM dependency DAG inside the pure compiler holds decrypted content across calls (violating stateless purity and complicating key-destruction revocation) and fails to cross FFI/process boundaries. Replaced by **explicit `L2Layout` + `append_delta` / `compact_turns` pure transitions**. |
| **Runtime Datalog Engine (in v0.1)** | Overkill when security rules span a finite product lattice; a total Rust evaluator over a finite product lattice can be **exhaustively unit-tested over every Cartesian state in milliseconds**. |

---

## 4. Detailed IR Specification (`L0` through `L3`)

### 4.1 `L0`: Canonical Semantic Inputs & Security Metadata

`L0ContextInput` captures everything known *before* policy filtering, budgeting, or target-model layout:

- `TargetModelSpec` with `ProviderTarget::{Anthropic, OpenAI, Gemini}`, `context_window`, `requested_budget`, `output_headroom`, `thinking_budget`, `durable_zone_quantum`.
- `AttemptPolicy` with `irreversible_actions`, `risk_level: RiskTier`, `disclosure_caveats: Vec<Caveat>`, `blind_evaluation`, `hired_delegation`.
- `SecurityLabel` with `authority: AuthorityTier`, `disclosure: DisclosureScope`, `provenance: ProvenanceOrigin`, `content_key_ids: Vec<String>`, `encryption_scope: EncryptionScope`, and associative/commutative/idempotent `SecurityLabel::join`.
- `ContentAtom`: `Text(String)`, `TypedJson(serde_json::Value)`, `Fact(FactBlock)`, `MediaRef { ... }`, `DigestOnlyRef { ... }`.
- `SourceUnit` with `Retention::{Required(RequiredReason), Optional { tier, score_bp, zone_hint }}`, `verifiable_claim: bool`, and optional `alternates: Vec<AlternateForm>`.
- `TurnGroup` keeping `AssistantToolUse` + `ToolResult` inseparable across truncation and compaction.

`L0ContextInput` provides strict RFC 8785 JCS-style deterministic canonical JSON serialization (`canonical_json_l0`) and SHA-256 digest (`digest_l0`) so offline test suites can replay historical compiles and bisect regressions identically.

### 4.2 `IFC` & `L0 -> L1`: Finite-Lattice IFC & Monotonic Water-Filling

1. **Finite-Lattice Information-Flow Control (`evaluate_ifc`):**
   Evaluates `(AttemptPolicy, SecurityLabel, AtomClass, RetentionClass) -> IfcDecision`:
   - **Rule A (Irreversible Actions vs. Web Taint):** If `policy.irreversible_actions && label.provenance == ProvenanceOrigin::ExternalWeb`, free-text prose (`AtomClass::FreeText`) and raw web media (`AtomClass::MediaRef`) are **stripped** (`IfcDecision::AdmitRedactedProjection`). Only identifier, semantic display name, status tag, `TypedJson` fields, and digest references survive into `L1`.
   - **Rule B (Attempt-Level Taint Tracking):** Tracks running `SecurityLabel` across all admitted items (`attempt_taint`) via `SecurityLabel::join`.
   - **Rule C (Disclosure Caveats & Hired Delegation):** Enforces `NoExternalContent`, `DisclosableOnly`, `MaxDisclosure(scope)`, and `hired_delegation` guards uniformly. Blocked `Optional` units enter `L1Plan::omissions`; blocked `Required` units fail closed with `CompileError::RequiredRefusedByPolicy`.
   - **Rule D (Blind Evaluation Mode):** When `policy.blind_evaluation == true`, `standing_score_bp` on `FactBlock` nodes is elided deterministically at `L0 -> L1`.

2. **Headroom Reservation:**
   ```text
   effective_window    = min(requested_budget, context_window)
   usable_input_budget = effective_window - output_headroom - thinking_budget
   ```
   Checked subtraction fails closed with `CompileError::HeadroomExceedsWindow` if `output_headroom + thinking_budget >= effective_window`.

3. **Strict Monotonic Integer Water-Filling & Narrow Boxes-and-Glue:**
   - First, measure all admitted `Required` units using `MeasureOracle` (accounting for framing overhead, escaping, and `media_tokens_estimate`). If `required_cost > usable_input_budget`, fail closed with `CompileError::MandatoryBudgetExceeded`.
   - Second, distribute remaining budget across optional zones (`DurableFacts`, `MissionMemory`, `SupplementalHistory`) via weighted integer water-filling, redistributing capacity only from zones whose full demand is satisfied.
   - Third, **strict prefix selection**: within each priority-ordered zone, stop at the first item that cannot fit (never skip an oversized higher-priority item to admit a smaller lower-priority item), guaranteeing `selected(B1) <= selected(B2)` for all `B1 < B2`.
   - Fourth, **narrow boxes-and-glue**: alternate `RepresentationForm` (`Medium | Compact | CompressedSchema | ByteRangeExcerpt | Pointer`) is permitted **only** when `verifiable_claim == false` and a producer-backed digest is attached. Verifiable facts remain single-form (`Full`).

### 4.3 `L1 -> L2`: Explicit 6-Zone Prefix Layout, `append_delta`, & `TurnGroup` Compaction

`L2Layout` enforces strict monotonic prefix ordering in its struct fields:

1. **Zone 0 (`zone0_tool_catalog`):** Attempt-frozen tool definitions.
2. **Zone 1 (`zone1_tenant_policy`):** `TenantIsolationHeader` + org/tenant policy segments (prevents cross-tenant prefix cache collisions).
3. **Zone 2 (`zone2_role_playbook`):** Role identity, rules, playbooks.
4. **Zone 3 (`zone3_frozen_facts`):** Frozen authoritative facts and anchored specs.
5. **Zone 4 (`zone4_mission_memory`):** Mission, memory, and task context (marked data constructed strictly via injective escaping).
6. **Zone 5 (`zone5_history_and_deltas`):** Append-only `TurnGroup` history and incremental `TailDelta`s.

Pure incremental transitions:
- `append_delta(prior, new_turn, state_deltas, policy)` appends only to Zone 5 while keeping Zones 0–4 untouched and returning a `KeptPrefixReport` proving `frozen_prefix_digest` is unchanged.
- `compact_turns(prior, compact_count, summary_text, reconciled_facts)` cuts strictly at a `TurnGroup` boundary, folds `SecurityLabel::join` over all compacted turns and reconciled deltas (preserving taint and `content_key_ids` monotonically), and produces a fresh compacted layout.

### 4.4 `L2 -> L3`: Provider Lowering & Invertible `EnvelopeTemplate` Lens

`L3` lowers `L2Layout` into an `L3WireArtifact` containing:
1. `wire_body: Vec<u8>` (exact canonical UTF-8 JSON bytes sent on the wire);
2. `envelope: EnvelopeTemplate` (static structural chunks + typed slot metadata `SlotEncoding::{JsonString, RawJson}`);
3. `segment_map: Vec<SegmentSpan>` (for each slot: `origin`, `producer_ref`, `content_key_ids`, `security_label`, `decoded_digest`, exact `(wire_start, wire_end)` byte offsets);
4. `whole_request_digest: String` (SHA-256 of `wire_body`).

Shared invertible lens primitives:
- `materialize(envelope: &EnvelopeTemplate, decoded_segments: &[&[u8]]) -> Result<Vec<u8>, L3Error>`
- `lift_envelope(envelope: &EnvelopeTemplate, wire_body: &[u8]) -> Result<LiftedEnvelope, L3Error>`
- `validate_wire_artifact(artifact: &L3WireArtifact) -> Result<ValidationReport, L3Error>`

**Translation Validation Laws:**
1. **Byte-Exact Rebuild:** `materialize(&artifact.envelope, &decoded_refs) == artifact.wire_body`.
2. **Total Coverage & Zero Unaccounted Bytes:** `lift_envelope` structurally parses every JSON slot token and matches every static structural chunk byte-for-byte across the entire `wire_body` with zero unaccounted bytes.
3. **Adversarial Duplicate-Text Attribution:** Identical text appearing in untrusted tool output and trusted prompts occupies distinct byte offsets and distinct `producer_ref` / `origin` entries.

---

## 5. Guarantees & Non-Goals

### Guarantees
- Zero I/O, zero ambient state, deterministic output across platforms.
- Exhaustively tested finite-lattice IFC rules.
- Fail-closed headroom and required-unit budgeting.
- Strictly monotonic integer water-filling (`selected(B1) <= selected(B2)` for all `B1 < B2`).
- Byte-for-byte invertible `EnvelopeTemplate` round-trips across Anthropic, OpenAI, and Gemini (`GenerateContent`).

### Non-Goals
- Network HTTP clients, retry loops, or provider SDK bindings.
- Exact provider BPE/SentencePiece tokenizer implementations (plug in via `MeasureOracle`).
- Persistent databases or secret key storage (the compiler propagates `content_key_ids` and `EncryptionScope` so external gateways/stores can enforce erasure).
