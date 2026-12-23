#!/usr/bin/env bash
# Compares the working tree with a baseline and fails on an unannounced breaking change.
# See STABILITY.md. Usage: scripts/check_compatibility.sh [baseline-git-ref]
set -euo pipefail
cd "$(dirname "$0")/.."

baseline="${1:-$(git describe --tags --match 'v[0-9]*' --abbrev=0 2>/dev/null || echo origin/main)}"
echo "Baseline: $baseline"
failed=0

changed_goldens="$(git diff --name-only --diff-filter=MDR "$baseline" -- tests/golden)"
if [[ -n "$changed_goldens" ]]; then
  if git diff "$baseline" -- CHANGELOG.md | grep -Eq '^\+#+ Wire changes'; then
    echo "Provider requests changed, and the changelog says so."
  else
    echo "Provider requests changed, which can reset callers' prompt caches:" >&2
    echo "$changed_goldens" >&2
    echo "Describe the change under a 'Wire changes' heading in CHANGELOG.md." >&2
    failed=1
  fi
fi

cargo semver-checks --package ctx-ir --baseline-rev "$baseline" || failed=1
exit "$failed"
