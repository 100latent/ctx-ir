#!/usr/bin/env python3
"""Bump ctx-ir's version in lockstep across Rust and all 6 language binding manifests."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def replace_once(path: Path, pattern: str, replacement: str) -> None:
    text = path.read_text()
    new_text, count = re.subn(pattern, replacement, text, count=1, flags=re.MULTILINE)
    if count != 1:
        raise RuntimeError(f"Expected 1 match in {path} for {pattern!r}, got {count}")
    path.write_text(new_text)


def replace_all(path: Path, pattern: str, replacement: str) -> None:
    text = path.read_text()
    new_text, count = re.subn(pattern, replacement, text)
    if count == 0:
        raise RuntimeError(f"Expected at least 1 match in {path} for {pattern!r}")
    path.write_text(new_text)


def main() -> int:
    if len(sys.argv) != 2 or not re.match(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$", sys.argv[1]):
        print("Usage: scripts/bump_version.py <semver>", file=sys.stderr)
        return 1
    new_version = sys.argv[1]

    replace_once(ROOT / "Cargo.toml", r'^version\s*=\s*"[^"]+"', f'version = "{new_version}"')
    replace_once(ROOT / "bindings/Cargo.toml", r'^version\s*=\s*"[^"]+"', f'version = "{new_version}"')

    pkg_path = ROOT / "bindings/js/package.json"
    pkg = json.loads(pkg_path.read_text())
    pkg["version"] = new_version
    pkg_path.write_text(json.dumps(pkg, indent=2) + "\n")

    lock_path = ROOT / "bindings/js/package-lock.json"
    lock = json.loads(lock_path.read_text())
    lock["version"] = new_version
    if "" in lock.get("packages", {}):
        lock["packages"][""]["version"] = new_version
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")

    replace_once(
        ROOT / "bindings/java/pom.xml",
        r"(<artifactId>ctx-ir</artifactId>\s*<version>)[^<]+(</version>)",
        rf"\g<1>{new_version}\g<2>",
    )
    replace_once(
        ROOT / "bindings/csharp/src/CtxIr.csproj",
        r"(<Version>)[^<]+(</Version>)",
        rf"\g<1>{new_version}\g<2>",
    )
    replace_once(
        ROOT / "bindings/elixir/mix.exs",
        r'(version:\s*")[^"]+(")',
        rf"\g<1>{new_version}\g<2>",
    )

    # The READMEs name the files a local build produces.
    version_in_name = r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+?)?"
    replace_all(
        ROOT / "bindings/js/README.md",
        rf"(ctx-ir-){version_in_name}(\.tgz)",
        rf"\g<1>{new_version}\g<2>",
    )
    replace_all(
        ROOT / "bindings/java/README.md",
        rf"(ctx-ir-){version_in_name}(\.jar)",
        rf"\g<1>{new_version}\g<2>",
    )

    subprocess.run(
        [
            "cargo",
            "update",
            "--workspace",
            "--offline",
            "--manifest-path",
            str(ROOT / "bindings/Cargo.toml"),
        ],
        check=True,
    )
    print(f"Bumped all manifests and lockfiles to {new_version}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
