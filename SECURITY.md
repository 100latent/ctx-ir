# Security Policy

## Scope & Guarantees

`ctx-ir` is a pure, zero-I/O compiler library enforcing:

- Finite-lattice information-flow control (`evaluate_ifc`) and deterministic redaction (`project_atom`).
- Strict `ProvenanceOrigin::TrustedDeterministic` restriction for Zones 0–3 (`ToolCatalog`, `TenantPolicy`, `RolePlaybook`, `FrozenFacts`), keeping `SenderSupplied`, `ToolSupplied`, and `ExternalWeb` content out of provider `system`, `developer`, and `systemInstruction` slots (with `InstructionRole::System`, out of the single OpenAI `system` message). The optional opening turn is caller-configured trusted text sent in the user role, never in an instruction slot.
- Per-tool action permissions (`AttemptPolicy::tool_permissions`). Under `MixedToolRule::RedactContent` the compiler enforces them. Under `RefuseCalls` they hold only if the application calls `L2Layout::authorize_tool_call`, on the layout that produced the response, before running each tool.
- Cryptographic slot-digest and structural envelope verification (`materialize`, `lift_envelope`, `validate_wire_artifact`).

Out of scope for this library:

- HTTP transport, TLS, API credentials, and provider runtime execution.
- Running tools, choosing which tools are risky, what a permitted tool sends out, and tools the provider runs itself.
- Labelling: the compiler trusts the labels it is given. A model reply not labelled with `L2Layout::visible_label` can carry web text into a later request as clean.
- Storage and key-destruction backends (callers are responsible for honoring `content_key_ids` and `EncryptionScope` emitted in `SegmentSpan`).

## Supported Versions

| Version | Supported |
|---|---|
| `0.2.x` | Yes |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via [GitHub Security Advisories](https://github.com/100latent/ctx-ir/security/advisories/new) rather than opening a public issue.

Include:
- A minimal reproduction (`L0ContextInput` JSON or Rust test case)
- Which invariant or boundary is bypassed (`IFC`, `L1` budget/monotonicity, `L2` zone separation, or `L3` wire lens)
- Expected vs. actual output

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.
