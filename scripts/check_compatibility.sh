#!/usr/bin/env bash
# Compares the working tree with a baseline and fails on an unannounced breaking change.
# See STABILITY.md. Usage: scripts/check_compatibility.sh [baseline-git-ref]
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -n "${1:-}" ]]; then
  baseline="$1"
else
  head_sha="$(git rev-parse HEAD)"
  tag="$(git describe --tags --match 'v[0-9]*' --abbrev=0 2>/dev/null || true)"
  if [[ -n "$tag" && "$(git rev-parse "$tag^{commit}")" != "$head_sha" ]]; then
    baseline="$tag"
  elif [[ -n "$tag" ]]; then
    # Running on the tagged commit itself: compare against the previous release tag if any,
    # otherwise the parent commit.
    prev_tag="$(git describe --tags --match 'v[0-9]*' --abbrev=0 "${tag}^" 2>/dev/null || true)"
    baseline="${prev_tag:-HEAD~1}"
  elif git rev-parse --verify origin/main >/dev/null 2>&1 && [[ "$(git rev-parse origin/main)" != "$head_sha" ]]; then
    baseline="origin/main"
  else
    baseline="HEAD~1"
  fi
fi

echo "Baseline: $baseline"
failed=0

changed_goldens="$(git diff --name-only --diff-filter=MDRT "$baseline" -- tests/golden)"
if [[ -n "$changed_goldens" ]]; then
  # Pass if CHANGELOG.md adds a 'Wire changes' heading OR adds lines under an existing
  # '### Wire changes' heading in the diff (e.g. second PR adding bullets under [Unreleased]).
  if git diff "$baseline" -- CHANGELOG.md | grep -Eq '^\+#{2,4} Wire changes[[:space:]]*$'; then
    echo "Provider requests changed, and the changelog adds a 'Wire changes' section."
  elif awk '/^## \[Unreleased\]/{u=1; next} /^## \[/{u=0} u && /^### Wire changes/{w=1; next} w && /^###/{w=0} w && /^- /{found=1} END{exit !found}' CHANGELOG.md \
    && git diff "$baseline" -- CHANGELOG.md | grep -Eq '^\+- '; then
    echo "Provider requests changed, and CHANGELOG.md adds entries under [Unreleased] / Wire changes."
  else
    echo "Provider requests changed, which can reset callers' prompt caches:" >&2
    echo "$changed_goldens" >&2
    echo "Describe the change under a 'Wire changes' heading in CHANGELOG.md." >&2
    failed=1
  fi
fi

cargo semver-checks --package ctx-ir --baseline-rev "$baseline" || failed=1
exit "$failed"
