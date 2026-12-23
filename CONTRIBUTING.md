# Contributing to `ctx-ir`

Thank you for your interest in contributing to `ctx-ir`!

## Architectural Principles

1. **Zero-I/O Pure Core:** All IR transitions (`L0 -> IFC -> L1 -> L2 -> L3`) and lens operations (`materialize`, `lift_envelope`, `validate_wire_artifact`) must remain 100% pure, deterministic, and free of network, filesystem, or ambient mutable state.
2. **Legality by Type:** Prefer making invariant violations unrepresentable across layer boundaries rather than adding runtime warnings downstream.
3. **Minimal Dependencies:** Keep the dependency tree minimal and MSRV-compatible (`rust-version = "1.75"`).

## Local Checks Before Opening a PR

Run the full check suite locally (or on your build host):

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test --all-targets
cargo test --doc
cargo run --example compile_demo
cargo package --list
```

If you change the builder, an L0 type or an error enum, also build the bindings, which are a
separate workspace: each directory in `bindings/` has a README with its test command. A new
`CompileError` variant needs a `kind` in `bindings/core/src/lib.rs`.

## Pull Request Process

- Keep PRs focused and include unit or integration tests covering new invariants or edge cases.
- Update `SPEC.md`, `README.md`, and `CHANGELOG.md` when changing public IR behavior or wire formats.
- Ensure CI passes on both stable Rust and MSRV `1.75`.

## Licensing

By submitting a contribution, you agree that your work will be dual-licensed under the [MIT License](./LICENSE-MIT) and [Apache License, Version 2.0](./LICENSE-APACHE).
