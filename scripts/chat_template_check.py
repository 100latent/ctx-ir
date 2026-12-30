#!/usr/bin/env python3
"""Render ctx-ir's OpenAI Chat Completions requests through real open-model chat
templates, the way an OpenAI-compatible server such as vLLM does, and check that every
instruction, user message and assistant message reaches the prompt.

Inputs:
  tests/data/chat_template_requests.json  requests from tests/instruction_role.rs
  tests/data/chat_templates/*.jinja        templates (see the README there)

Each request is rendered two ways:
  passthrough  plain `apply_chat_template` without rewriting `developer` messages,
               with tool-call arguments parsed to objects (templates iterate them with
               `.items()` / `|items`).
  vllm-0.34    vLLM 0.34's preprocessing: `developer` messages become one leading
               `system` message when the template does not mention `developer`
               (vllm/renderers/hf.py, _convert_developer_to_system and
               _consolidate_system_messages), and tool-call arguments are parsed to
               objects (vllm/renderers/chat_utils/chat_message.py).

Requests lowered with InstructionRole::System must render completely under both. The
`developer_*` requests and an instruction-only probe (the opening turn removed) are
reported for comparison: they show why System and the opening turn exist.

Usage:
  pip install jinja2
  python3 scripts/chat_template_check.py [-v]
Exit status 1 if any System request fails.
"""

import argparse
import copy
import json
import pathlib
import sys
from datetime import datetime

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = pathlib.Path(__file__).resolve().parent.parent
REQUESTS = ROOT / "tests" / "data" / "chat_template_requests.json"
TEMPLATES = ROOT / "tests" / "data" / "chat_templates"


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    # transformers' chat-template `tojson` filter.
    return json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys
    )


def environment():
    # transformers.utils.chat_template_utils._compile_jinja_template
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime(2026, 12, 5).strftime(fmt)
    return env


def parse_tool_arguments(messages):
    for m in messages:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            args = fn.get("arguments")
            fn["arguments"] = json.loads(args) if args else {}
    return messages


def vllm_034(messages, template_source):
    messages = copy.deepcopy(messages)
    if any(m["role"] == "developer" for m in messages) and not (
        '"developer"' in template_source or "'developer'" in template_source
    ):
        for m in messages:
            if m["role"] == "developer":
                m["role"] = "system"
                m.pop("tools", None)
        systems, rest, needs = [], [], False
        for i, m in enumerate(messages):
            if m["role"] == "system":
                if i > 0 or systems:
                    needs = True
                if m.get("content"):
                    systems.append(m["content"])
            else:
                rest.append(m)
        if needs:
            messages = [{"role": "system", "content": "\n\n".join(systems)}, *rest]
    return parse_tool_arguments(messages)


def passthrough(messages, _template_source):
    return parse_tool_arguments(copy.deepcopy(messages))


MODES = {"passthrough": passthrough, "vllm-0.34": vllm_034}

# Gaps outside the instruction role, reported instead of failed. Gemma's template takes
# strictly alternating user/model turns and no tool role, while ctx-ir sends each Zone 4
# item as its own user message ahead of the first user turn, and tool results as `tool`
# messages.
KNOWN_GAPS = {
    ("gemma-3", "system_conversation"): "strict user/model alternation",
    ("gemma-3", "system_conversation_no_tools"): "strict user/model alternation",
}


def expected_texts(messages):
    """Text that must survive into the prompt: every instruction block, user message and
    assistant message, and every tool result's content."""
    out = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, str) or not content:
            continue
        if m["role"] in ("system", "developer"):
            out.extend(b for b in content.split("\n\n") if b)
        else:
            out.append(content)
    return out


def render(env, source, messages, tools):
    template = env.from_string(source)
    kwargs = dict(
        messages=messages,
        add_generation_prompt=True,
        bos_token="<bos>",
        eos_token="<eos>",
    )
    if tools:
        kwargs["tools"] = tools
    return template.render(**kwargs)


def check(env, source, request, mode):
    messages = MODES[mode](request["messages"], source)
    try:
        prompt = render(env, source, messages, request.get("tools"))
    except jinja2.exceptions.TemplateError as e:
        return f"error: {e}"
    # Templates differ in whether they trim, so compare stripped text.
    # Some templates write tool results with `tojson`, so accept the JSON-escaped form.
    missing = [
        t
        for t in expected_texts(request["messages"])
        if t.strip() not in prompt and json.dumps(t, ensure_ascii=False) not in prompt
    ]
    if missing:
        return f"dropped {len(missing)}: " + "; ".join(repr(t[:50]) for t in missing)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    requests = json.loads(REQUESTS.read_text())
    # The instruction-only probe: the System opening-turn request without its opening
    # turn, which ctx-ir refuses to send (EmptyConversation).
    probe = copy.deepcopy(requests["system_opening_turn"])
    probe["messages"] = [m for m in probe["messages"] if m["role"] != "user"]
    requests["probe_instructions_only"] = probe

    env = environment()
    failures = 0
    for path in sorted(TEMPLATES.glob("*.jinja")):
        source = path.read_text()
        print(f"\n{path.stem}")
        for name, request in requests.items():
            for mode in MODES:
                result = check(env, source, request, mode)
                required = name.startswith("system_")
                gap = KNOWN_GAPS.get((path.stem, name))
                if required and gap and result != "ok":
                    flag = "known"
                    result = f"{result} ({gap})"
                elif required and result != "ok":
                    failures += 1
                    flag = "FAIL"
                elif required:
                    flag = "pass"
                else:
                    flag = "info"
                if args.verbose or flag != "pass":
                    print(f"  {flag}  {name:30} {mode:12} {result}")
    if failures:
        print(f"\n{failures} System request render(s) failed", file=sys.stderr)
        return 1
    print("\nAll System requests render every message on every template.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
