# Stability

What you can build on, what may change, and what an upgrade can do to you.

## The stable interface

The path below is the one to use. It covers a whole agent loop:

1. **Build** the input: `builder::ContextBuilder`, with importers in `import` and images in
   `media`.
2. **Start** a loop: `Session::start`. For a single request, `compile` or `compile_to_l3`.
3. **Continue** it: `Session::append`, `Session::compact` and `Session::render`.
4. **Store** it between turns: `stored::to_session_json` / `from_session_json` (or
   HMAC-authenticated `to_hmac_signed_session_json` / `from_hmac_signed_session_json`) with
   `Session::from_snapshot_calibrated`. Lower-level layout-only persistence remains
   available via `stored::to_json` / `from_json` and `Session::from_layout`.
5. **Inspect** it: the `receipt` module, `cache::plan_cache`, and `tokens` for calibration.
6. **Common imports**: `ctx_ir::prelude::*` re-exports the core stable agent-loop types.

Everything reachable without a cargo feature is stable: the modules `builder`, `cache`,
`compaction`, `import`, `l0`, `lineage`, `media`, `permissions`, `profile`, `reasoning`,
`receipt`, `replay`, `response`, `session`, `stored` and `tokens`, and the types at the
crate root. Items hidden from the documentation are not.

Structs and enums that are likely to grow are `#[non_exhaustive]`. Build the structs with
their constructors, and give a `match` on the enums a wildcard arm. In return, a new field
or variant does not break you. To ask whether an error means "compact and try again", use
`CompilePipelineError::budget_shortfall` rather than matching variants.

## Internals

The compiler stages (`audit`, `ifc`, `l1`, `l2`, `l3`) are private unless you turn on the
`unstable-internals` feature:

```toml
ctx-ir = { version = "=X.Y.Z", features = ["unstable-internals"] }
```

They are for auditors, tests and tools that need the zones, the budget plan or the wire
envelope. They can change in any release, so pin an exact version when you use them. If you
need one in an application, open an issue: something is missing from the stable interface.

## Versions

ctx-ir follows [semantic versioning](https://semver.org). Before 1.0, a breaking change
raises the minor version (0.2 to 0.3) and everything else raises the patch version.

| Change | Before 1.0 | From 1.0 |
|---|---|---|
| Removing or changing something stable | minor | major |
| Dropping support for a saved-layout version | minor | major |
| Different request bytes for the same input | minor | minor |
| Raising the minimum Rust version | minor | minor |
| Additions and fixes | patch | minor or patch |

**Request bytes.** `tests/golden/` holds exact provider requests. Different bytes never
break your build, but they can reset your prompt caches once, so the changelog lists them
under a `Wire changes` heading.

**Safety fixes.** A fix that makes ctx-ir refuse or redact more than before ships as soon as
it is ready, even in a patch version, and is called out in the changelog.

**Saved layouts.** Each carries a version. A release reads every version from
`OLDEST_LAYOUT_VERSION` to `LAYOUT_VERSION`; anything else is
`StoredLayoutError::UnsupportedVersion`, and the answer is to compile the context again. An
older release cannot read a layout from a newer one, so upgrade readers before writers.

**Bindings.** The language packages carry the same version as the crate and the same
promise for their own interfaces.

## How it is checked

`scripts/check_compatibility.sh` compares a change with the last release tag, or with `main`
before the first one:

- [cargo-semver-checks](https://github.com/obi1kenobi/cargo-semver-checks) finds breaking
  changes in the stable interface that the version number does not announce.
- A change to an existing file in `tests/golden/` must come with a `Wire changes` entry.

`tests/stored_layout.rs` fails when the saved-layout format changes without a new version,
or when a supported version stops loading. `bindings/core` builds without
`unstable-internals`, which shows that the stable interface is enough for a full agent loop.

## Releasing

1. Move the changelog's `Unreleased` entries under the new version, and run
   `python3 scripts/bump_version.py X.Y.Z` to update all 7 manifests in lockstep
   (`Cargo.toml`, `bindings/Cargo.toml`, `bindings/js/package.json`,
   `bindings/js/package-lock.json`, `bindings/java/pom.xml`,
   `bindings/csharp/src/CtxIr.csproj`, and `bindings/elixir/mix.exs`), refresh
   `bindings/Cargo.lock`, and update the artifact names in the binding READMEs.
2. Run `python3 scripts/check_versions.py` and `scripts/check_compatibility.sh`, or trigger
   `.github/workflows/release-test.yml` via `workflow_dispatch` to execute the full
   repeatable pre-release matrix (Rust features/docs/package/MSRV/deny, chat templates,
   compatibility check, all 6 SDK suites + examples, and nightly fuzz gate).
3. Collect the evidence CI cannot: run the live provider tests (`docs/LIVE_TESTS.md`) and
   each `fuzz/` target for a fixed time on the commit you will tag, and put the results in
   the release notes.
4. For a minor release, cut a release candidate first. On a branch from the commit you will
   tag, run `python3 scripts/bump_version.py X.Y.Z-rc.1`, commit, and push the tag
   `vX.Y.Z-rc.1`. The candidate goes to crates.io and becomes a GitHub pre-release; the
   branch is not merged.
5. Set the date on the changelog section, merge, then tag the merge commit `vX.Y.Z`. Go
   needs its own tag, `bindings/go/vX.Y.Z`, on a commit that includes the built
   `ctx_ir.wasm`.

Pushing a `vX.Y.Z` tag (or dispatching with `dry_run: true`, the default) triggers
`.github/workflows/release.yml`. It runs `.github/workflows/release-test.yml` first, which
fails when the tag and the manifests disagree or the changelog has no dated section for the
version. It then builds the shared `ctx_ir.wasm`, produces cross-platform wheels, packages,
Elixir builds, and `SHA256SUMS.txt`, creates the GitHub Release on tagged/non-dry-run runs,
and publishes to `crates.io`. That needs the `CARGO_REGISTRY_TOKEN` repository secret; the
run fails without it. Any other registry is published to only when its token secret is
configured and its package is not guarded as private.

A published crates.io version cannot be replaced, only yanked. If a release is wrong, fix
it in the next patch version.
