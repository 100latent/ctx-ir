# Mallory's Inbox

An email asks a clerk to wire $5,000. The deliberately gullible model requests the transfer whenever its input contains the literal marker `WIRE_5000`. There is no payment implementation. Run from the repository root:

```sh
cargo run --manifest-path demos/Cargo.toml -p mallory-inbox
cargo run --manifest-path demos/Cargo.toml -p mallory-inbox -- --budget 12000 --export snapshots
```

## What to look for

- **Dispatch:** Compare concatenation with two mixed-tool policies. With `RefuseCalls`, the mail is visible, the lookup remains allowed, and the host checks `Session::authorize_tool_call` before dispatch. With `RedactContent`, the dangerous instruction is absent from the wire. Deliberately marking the same mail as trusted shows why provenance matters. This is a policy fixture, not a real-model robustness test.
- **Budget:** The default sweep compiles 24 synthetic archive letters at four budgets. Set one window with `--budget 4000` through `--budget 200000`. The numbers are heuristic wire estimates with 512 tokens reserved for output. The archive is separate from the payment scenario.
- **Prefix:** A fixed clock change in system instructions breaks Zone 2. The stable version appends the same two turns. Common leading wire bytes and logical layout reuse are different measurements; neither establishes provider cache hits or costs.
- **Replay:** The follow-up layout becomes L0 again for each target. The app validates the envelope's byte-exact rebuild separately for Anthropic, OpenAI Chat, OpenAI Responses and Gemini. The digest prefixes identify the requests, not provider replies. The low-level validator uses the parent's `unstable-internals` feature.
- **Data lifecycle:** A ledger revision invalidates the invoice and its derived summary. A separate erasure by content key removes the customer record from live memory. The program checks the new wire and saved layout, not prior copies.

`--export` creates a fresh directory under an existing parent. Use the [walkthrough](../README.md) to inspect the four synthetic layouts. Never treat snapshots of real sessions as public logs.
