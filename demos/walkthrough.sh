#!/bin/sh
# Run both programs and verify their shared snapshot format.
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cargo run --quiet --locked -p mallory-inbox -- --export "$tmp/run"
compare() {
    printf '\n%s -> %s\n' "$1" "$2"
    report=$(cargo run --quiet --locked -p prompt-diff -- "$tmp/run/$1.json" "$tmp/run/$2.json")
    printf '%s\n' "$report"
    printf '%s\n' "$report" | grep -Fq "$3"
}
compare 01-inbox 02-followup 'added history entry 2'
compare 02-followup 03-refreshed 'removed "invoice"'
compare 03-refreshed 04-erased 'removed "customer"'
