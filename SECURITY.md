# Security Policy

## Scope & Guarantees

`ctx-ir` is a pure, zero-I/O compiler library enforcing:

- Finite-lattice information-flow control (`evaluate_ifc`) and deterministic redaction (`project_atom`).
- Strict `ProvenanceOrigin::TrustedDeterministic` restriction for Zones 0–3 (`ToolCatalog`, `TenantPolicy`, `RolePlaybook`, `FrozenFacts`), keeping `SenderSupplied`, `ToolSupplied`, and `ExternalWeb` content out of provider `system`, `developer`, and `systemInstruction` slots (with `InstructionRole::System`, out of the single OpenAI `system` message). The optional opening turn is caller-configured trusted text sent in the user role, never in an instruction slot.
- Per-tool action permissions (`AttemptPolicy::tool_permissions`). Under `MixedToolRule::RedactContent` the compiler enforces them. Under `RefuseCalls` they hold only if the application calls `Session::authorized_tool_calls` (or `authorize_tool_call` on the exact rendered snapshot) before running each tool.
- Authenticated persistence: use `stored::to_hmac_signed_session_json` / `from_hmac_signed_session_json` (Rust) or `sign_layout` / `verify_signed_layout` (bindings) to authenticate stored layouts and sessions (`alg`, `kid`, version, and payload) in constant time.
- Complete live erasure: `L2Layout::erase` expands `content_key_ids` transitively across all zones (0–5), matches both `Subjects` and `ExecutionAndSubjects`, fails closed on required Zones 0–2, drops matching Zone 3 facts, and replaces erased tool-call arguments with opaque tombstones without payload digests.
- Streaming IFC taint preservation: Gemini `groundingMetadata` / `urlContextMetadata` and Anthropic `citations_delta` are preserved through streaming so web-grounded replies carry `ExternalWeb` taint.
- Cryptographic slot-digest and structural envelope verification (`materialize`, `lift_envelope`, `validate_wire_artifact`).

See [docs/THREAT_MODEL.md](./docs/THREAT_MODEL.md) for concrete attack walkthroughs and residual risks.

Out of scope for this library:

- HTTP transport, TLS, API credentials, and provider runtime execution.
- Running tools, choosing which tools are risky, what a permitted tool sends out, and tools the provider runs itself.
- Labelling: the compiler trusts the labels it is given. A model reply not labelled with `L2Layout::visible_label` can carry web text into a later request as clean.
- Storage and key-destruction backends (callers are responsible for honoring `content_key_ids` and `EncryptionScope` emitted in `SegmentSpan`).

## Supported Versions

| Version | Supported | Notes |
|---|---|---|
| `0.2.x` | Yes | Current minor release |
| `0.1.x` | Security fixes (60-day EOL window after next minor) | Upgrade to latest minor |

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via [GitHub Security Advisories](https://github.com/100latent/ctx-ir/security/advisories/new) rather than opening a public issue.

Include:
- A minimal reproduction (`L0ContextInput` JSON or Rust test case)
- Which invariant or boundary is bypassed (`IFC`, `L1` budget/monotonicity, `L2` zone separation, or `L3` wire lens)
- Expected vs. actual output

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
