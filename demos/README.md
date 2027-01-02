# Two offline ctx-ir projects

Run `sh demos/walkthrough.sh` from the repository root. It runs [Mallory's Inbox](mallory-inbox/README.md), feeds four real layouts into [prompt-diff](prompt-diff/README.md), checks three transitions, and removes the temporary snapshots. Both programs run locally without model credentials, network calls or external tools for email and payments. Cargo needs the dependencies cached for a fully offline build.

## Keep the evidence

From the repository root, use a new directory for each run:

```sh
cd demos
cargo run -q -p mallory-inbox -- --export snapshots
cargo run -q -p prompt-diff -- snapshots/01-inbox.json snapshots/02-followup.json
cargo run -q -p prompt-diff -- snapshots/02-followup.json snapshots/03-refreshed.json
cargo run -q -p prompt-diff -- snapshots/03-refreshed.json snapshots/04-erased.json
```

The first comparison adds two history entries without changing the frozen prefix. The second drops a Zone 3 invoice and its Zone 4 summary. The third removes the customer from Zone 4. Add `--show-content` to see the changed records, including potentially sensitive metadata. Erasing live context does not erase previous files.

## Development

This nested workspace consumes the parent ctx-ir checkout by path. From `demos/`, run `cargo test --workspace --locked`, `cargo fmt --all --check`, and `cargo clippy --workspace --all-targets -- -D warnings`. The parent crate's test command does not run these tests. Both demos use the parent project's MIT OR Apache-2.0 licensing.
