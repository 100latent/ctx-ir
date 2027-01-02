# prompt-diff

Compare two saved ctx-ir layouts locally, in chronological order. From the repository root:

```sh
cargo run --manifest-path demos/Cargo.toml -p prompt-diff -- old.json new.json
cargo test --manifest-path demos/Cargo.toml -p prompt-diff
```

Save each input after compilation with `std::fs::write(path, ctx_ir::stored::to_json(&result.layout)?)?`. Use the versioned layout, not a session snapshot, provider request or receipt. The CLI calls `stored::from_json` to check consistency, not authenticity. Only compare files from trusted storage.

The first line uses `receipt::explain_cache` to identify the first break. A preserved prefix does not guarantee a cache hit: minimum length, expiry and breakpoint placement still matter. Target and request settings are checked separately from the frozen prefix (zones 0 through 4).

The report lists changed units by ID and position, with the tenant header separate from policies. Zone 5 compares history fingerprints by zero-based position, counting turns and deltas together. An insertion can shift subsequent positions. This is a prompt comparison, not a full diff of storage metadata.

By default the CLI prints unit IDs but not prompt bodies. Keep sensitive data out of IDs. Add `--show-content` after both paths only in a private terminal: it prints complete changed unit and history records, including original turns and metadata, not just model-visible text.

Exit status is 0 for successful comparisons (including differences) or help, and 2 for usage, file or layout errors.
