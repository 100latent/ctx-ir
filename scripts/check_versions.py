#!/usr/bin/env python3
"""Verify that ctx-ir and all 6 language binding manifests share the exact same version."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_versions() -> dict[str, str]:
    versions: dict[str, str] = {}

    cargo_toml = (ROOT / "Cargo.toml").read_text()
    m = re.search(r'^version\s*=\s*"([^"]+)"', cargo_toml, re.MULTILINE)
    assert m, "Cargo.toml missing version"
    versions["Cargo.toml"] = m.group(1)

    bindings_toml = (ROOT / "bindings/Cargo.toml").read_text()
    m = re.search(r'^version\s*=\s*"([^"]+)"', bindings_toml, re.MULTILINE)
    assert m, "bindings/Cargo.toml missing workspace version"
    versions["bindings/Cargo.toml"] = m.group(1)

    pkg_json = json.loads((ROOT / "bindings/js/package.json").read_text())
    versions["bindings/js/package.json"] = pkg_json["version"]

    lock_json = json.loads((ROOT / "bindings/js/package-lock.json").read_text())
    versions["bindings/js/package-lock.json"] = lock_json["version"]
    root_pkg = lock_json.get("packages", {}).get("", {})
    if "version" in root_pkg:
        versions["bindings/js/package-lock.json:packages[\"\"]"] = root_pkg["version"]

    cargo_lock = (ROOT / "bindings/Cargo.lock").read_text()
    for crate in (
        "ctx-ir",
        "ctx-ir-bindings-core",
        "ctx-ir-python",
        "ctx-ir-wasm",
        "ctx-ir-elixir",
    ):
        m = re.search(
            rf'\[\[package\]\]\s*\nname\s*=\s*"{re.escape(crate)}"\s*\nversion\s*=\s*"([^"]+)"',
            cargo_lock,
        )
        assert m, f"bindings/Cargo.lock missing package {crate}"
        versions[f"bindings/Cargo.lock:{crate}"] = m.group(1)

    pom_xml = (ROOT / "bindings/java/pom.xml").read_text()
    m = re.search(r"<artifactId>ctx-ir</artifactId>\s*<version>([^<]+)</version>", pom_xml)
    assert m, "bindings/java/pom.xml missing ctx-ir version"
    versions["bindings/java/pom.xml"] = m.group(1)

    csproj = (ROOT / "bindings/csharp/src/CtxIr.csproj").read_text()
    m = re.search(r"<Version>([^<]+)</Version>", csproj)
    assert m, "bindings/csharp/src/CtxIr.csproj missing Version"
    versions["bindings/csharp/src/CtxIr.csproj"] = m.group(1)

    mix_exs = (ROOT / "bindings/elixir/mix.exs").read_text()
    m = re.search(r'version:\s*"([^"]+)"', mix_exs)
    assert m, "bindings/elixir/mix.exs missing version"
    versions["bindings/elixir/mix.exs"] = m.group(1)

    return versions


def main() -> int:
    versions = read_versions()
    unique = set(versions.values())
    for path, version in versions.items():
        print(f"  {path}: {version}")
    if len(unique) != 1:
        print(f"\nERROR: version mismatch detected: {sorted(unique)}", file=sys.stderr)
        return 1
    version = next(iter(unique))
    if len(sys.argv) > 1:
        expected = sys.argv[1].lstrip("v")
        if version != expected:
            print(
                f"\nERROR: tag/expected version {expected} does not match manifests ({version})",
                file=sys.stderr,
            )
            return 1
    print(f"\nOK: all {len(versions)} manifests are at version {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
