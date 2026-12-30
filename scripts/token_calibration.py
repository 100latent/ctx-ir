#!/usr/bin/env python3
"""Regenerate tests/data/token_calibration.json: exact token counts for the samples in
token_calibration_samples.py, which tests/token_calibration.rs compares with the
built-in heuristic.

  openai     o200k_base via tiktoken (GPT-4o and later).
  gemini     Gemma 3 SentencePiece (gemma3_cleaned_262144_v2), the tokenizer the
             google-genai SDK's LocalTokenizer uses for Gemini 2.x and 3.
  anthropic  Anthropic's /v1/messages/count_tokens, when ANTHROPIC_API_KEY is set.
             Claude's tokenizer is not public. Counts already in the file are kept
             when no key is given.

Usage:
  pip install tiktoken sentencepiece requests
  python3 scripts/token_calibration.py [--gemma-model PATH] [--anthropic-model MODEL]
"""

import argparse
import hashlib
import json
import os
import pathlib
import sys

import requests

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from token_calibration_samples import SAMPLES  # noqa: E402

OUT = pathlib.Path(__file__).parent.parent / "tests" / "data" / "token_calibration.json"
GEMMA3_URL = (
    "https://raw.githubusercontent.com/google/gemma_pytorch/"
    "014acb7ac4563a5f77c76d7ff98f31b568c16508/tokenizer/gemma3_cleaned_262144_v2.spiece.model"
)
GEMMA3_SHA256 = "1299c11d7cf632ef3b4e11937501358ada021bbdf7c47638d13c0ee982f2e79c"


def gemma_processor(path):
    import sentencepiece

    if path:
        data = pathlib.Path(path).read_bytes()
    else:
        data = requests.get(GEMMA3_URL, timeout=60).content
    if hashlib.sha256(data).hexdigest() != GEMMA3_SHA256:
        sys.exit("gemma3 tokenizer hash mismatch")
    return sentencepiece.SentencePieceProcessor(model_proto=data)


def anthropic_counter(model):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None

    def raw(text):
        r = requests.post(
            "https://api.anthropic.com/v1/messages/count_tokens",
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={"model": model, "messages": [{"role": "user", "content": text}]},
            timeout=60,
        )
        r.raise_for_status()
        return r.json()["input_tokens"]

    # The endpoint counts a whole request. Subtract the framing measured on a
    # one-token message ("a"), so each count is the text alone.
    framing = raw("a") - 1
    return lambda text: raw(text) - framing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemma-model", help="local copy of the Gemma 3 .spiece.model")
    ap.add_argument("--anthropic-model", default="claude-opus-5-5")
    args = ap.parse_args()

    import tiktoken

    o200k = tiktoken.get_encoding("o200k_base")
    gemma = gemma_processor(args.gemma_model)
    claude = anthropic_counter(args.anthropic_model)

    old_data = {}
    old = {}
    if OUT.exists():
        old_data = json.loads(OUT.read_text())
        old = {s["name"]: s for s in old_data.get("samples", [])}

    samples = []
    for name, text in SAMPLES.items():
        entry = {
            "name": name,
            "text": text,
            "openai": len(o200k.encode(text)),
            "gemini": len(gemma.encode(text)),
        }
        if claude:
            entry["anthropic"] = claude(text)
        elif old.get(name, {}).get("text") == text and "anthropic" in old[name]:
            entry["anthropic"] = old[name]["anthropic"]
        samples.append(entry)

    old_anthropic_meta = old_data.get("sources", {}).get("anthropic")
    meta = {
        "openai": "tiktoken o200k_base",
        "gemini": "gemma3_cleaned_262144_v2.spiece.model (sentencepiece, no BOS)",
        "anthropic": (
            f"/v1/messages/count_tokens, model {args.anthropic_model}, "
            "minus the framing of a one-token message"
            if claude or not old_anthropic_meta
            else old_anthropic_meta
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps({"sources": meta, "samples": samples}, ensure_ascii=False, indent=1) + "\n"
    )
    print(f"wrote {OUT} ({len(samples)} samples, anthropic={'yes' if claude else 'kept'})")


if __name__ == "__main__":
    main()
