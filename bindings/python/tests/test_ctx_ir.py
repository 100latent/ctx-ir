import hashlib
import json
from pathlib import Path

import pytest

from ctx_ir import (
    ContextBuilder,
    CtxIrError,
    Delta,
    Fact,
    Image,
    Layout,
    Lineage,
    Pdf,
    Reply,
    ToolOutput,
    Turn,
    calibration_permille,
    explain_cache,
)

GOLDEN = Path(__file__).parents[3] / "tests" / "golden"
PNG_1X1 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)
TARGETS = [
    ("anthropic", "Anthropic", "claude-sonnet-5-5"),
    ("openai_chat", "OpenAI", "gpt-6.2-sol"),
    ("openai_responses", "OpenAiResponses", "gpt-6.2-sol"),
    ("gemini", "Gemini", "gemini-4-neon"),
]


def golden(name):
    return json.loads((GOLDEN / f"{name}.json").read_text())


@pytest.mark.parametrize("name,provider,model", TARGETS)
def test_matches_the_rust_golden_request(name, provider, model):
    compiled = (
        ContextBuilder(
            provider,
            model,
            tenant="acme",
            execution="golden-1",
            context_window=128_000,
            max_output_tokens=2_048,
            temperature=0.2,
        )
        .org_policy("policy", "Never reveal card numbers.")
        .system("sys", "You are a billing assistant. Answer in one paragraph.")
        .fact("f-42", "Invoice 42 was issued on 2026-11-02 for $120.")
        .tool(
            "lookup_invoice",
            "Fetch an invoice by ID.",
            {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
        )
        .memory("m-1", "Customer prefers email.")
        .retrieved(
            "kb-7",
            'Duplicate charges are refunded within <5> business days & "automatically".',
            "ExternalWeb",
            "P1High",
        )
        .user("Why was invoice 42 charged twice?")
        .tool_call("call_1", "lookup_invoice", {"id": "42"})
        .tool_result("call_1", "lookup_invoice", {"charges": 2, "status": "duplicate"})
        .assistant("It was a duplicate charge; a refund is on its way.")
        .user("When will the refund arrive?")
        .compile()
    )
    assert json.loads(compiled.body) == golden(name)
    assert compiled.digest == hashlib.sha256(compiled.body).hexdigest()


@pytest.mark.parametrize("name,provider,model", TARGETS)
def test_matches_the_rust_golden_request_with_images(name, provider, model):
    import base64

    png = Image.from_bytes(base64.b64decode(PNG_1X1), "image/png")
    chart = Image.from_url("https://images.example.com/charts/q3.png", "image/png", (800, 600))
    compiled = (
        ContextBuilder(
            provider,
            model,
            tenant="acme",
            execution="golden-images-1",
            context_window=128_000,
            max_output_tokens=2_048,
        )
        .system("sys", "You describe images in one sentence.")
        .tool("screenshot", "Capture the screen.", {"type": "object", "properties": {}})
        .retrieved("chart-q3", chart, "ExternalWeb", "P1High")
        .user("What is in this picture?")
        .user_image(png)
        .tool_call("call_1", "screenshot", {})
        .tool_result("call_1", "screenshot", png)
        .assistant("A single pixel, twice.")
        .user("And the chart?")
        .compile()
    )
    assert json.loads(compiled.body) == golden(f"{name}_images")


def agent(**settings):
    return (
        ContextBuilder("Anthropic", "claude-sonnet-5-5", **settings)
        .system("sys", "You are a support agent.")
        .tool(
            "lookup",
            "Fetch an order.",
            # A float in the schema: the prefix digest must survive the JSON round trip.
            {"type": "object", "properties": {"id": {"type": "string"}, "p": {"maximum": 0.1 + 0.2}}},
        )
        .user("Where is order 7?")
    )


def test_agent_loop_keeps_the_cached_prefix():
    first = agent().compile()
    stored = Layout.from_json(first.layout.to_json())
    second = stored.append(
        Turn()
        .tool_call("c1", "lookup", {"id": "7"})
        .tool_result("c1", "lookup", {"status": "shipped"})
        .assistant("It has shipped.")
        .user("When does it arrive?")
    )
    one, two = json.loads(first.body), json.loads(second.body)
    assert (one["tools"], one["system"]) == (two["tools"], two["system"])
    assert two["messages"][-1]["content"][-1]["text"] == "When does it arrive?"
    assert explain_cache(first.cache, second.cache)["prefix_preserved"]
    assert second.layout.lower().body == second.body
    assert [u["unit_id"] for u in first.receipt["kept_units"]] == ["tool:lookup", "sys"]
    assert second.receipt["turns"] == 3

    third = second.layout.append(deltas=[Delta("eta", {"days": 2}, "app_state")])
    assert b"eta" in third.body
    compacted = third.layout.compact(1, "s1", "Asked about order 7.", facts=[Fact("f", "Order 7 shipped.")])
    assert b"Order 7 shipped." in compacted.body


def test_web_content_is_redacted_before_irreversible_actions():
    turn = lambda: (
        Turn().tool_call("c1", "lookup", {}).tool_result("c1", "lookup", "EVIL", label="external_web")
    )
    assert b"EVIL" in agent().compile().layout.append(turn()).body
    strict = agent(irreversible_actions=True).compile()
    assert b"EVIL" not in strict.layout.append(turn()).body
    assert b"EVIL" not in strict.layout.append(deltas=[Delta("d", "EVIL", "external_web")]).body
    labels = {"lookup": "external_web"}
    messages = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "EVIL"},
    ]
    imported = agent(irreversible_actions=True).openai_messages(messages, tool_labels=labels)
    assert b"EVIL" not in imported.compile().body


def kind(call):
    with pytest.raises(CtxIrError) as e:
        call()
    return e.value.kind


def test_errors_say_what_kind_they_are():
    layout = agent().compile().layout
    assert kind(agent(policy={"irreversible_action": True}).compile) == "request"
    assert kind(agent(policy={"blind_evaluation": "yes"}).compile) == "request"
    assert kind(agent(reasoning="Hard").compile) == "request"
    assert kind(agent(context_window=5_000, max_output_tokens=4_900).compile) == "budget"
    assert kind(agent().tool_call("c1", "lookup", {}).compile) == "input"
    assert kind(agent().openai_messages([{"role": "robot"}]).compile) == "import"
    assert kind(lambda: agent().compile(token_scale=0)) == "request"
    assert kind(lambda: layout.append(Turn().user("x " * 400_000))) == "budget"
    assert kind(lambda: layout.append(Turn())) == "request"
    assert kind(lambda: layout.append(Turn().user("hi", label="web"))) == "request"
    assert kind(lambda: layout.append(Turn().openai_messages([{"role": "system", "content": "x"}]))) == "request"
    assert kind(lambda: layout.compact(9, "s", "x")) == "compaction"
    assert kind(Layout.from_json("{}").lower) == "state"
    tampered = layout.to_json().replace("support agent", "root agent")
    assert kind(Layout.from_json(tampered).lower) == "state"
    tampered = layout.to_json().replace('"irreversible_actions":false', '"irreversible_actions":true')
    assert kind(lambda: Layout.from_json(tampered).append(Turn().user("x"))) == "state"
    with pytest.raises(ValueError):
        agent(temperature=float("nan")).compile()


def test_token_scale_carries_through_the_loop():
    scale = calibration_permille(100, 150)
    assert scale == 1_500
    plain, scaled = agent().compile(), agent().compile(token_scale=scale)
    assert scaled.measured_tokens > plain.measured_tokens
    turn = Turn().user("ok")
    stored = Layout.from_json(scaled.layout.to_json())
    assert stored.append(turn).measured_tokens > plain.layout.append(turn).measured_tokens
    rescaled = plain.layout.with_token_scale(scale).append(turn)
    assert rescaled.measured_tokens == stored.append(turn).measured_tokens
    assert kind(lambda: plain.layout.with_token_scale(0)) == "request"


def test_disclosure_holds_for_the_whole_conversation():
    policy = {"hired_delegation": True, "disclosure_caveats": ["DisclosableOnly"]}
    assert kind(agent(policy={"hired_delegation": True}).compile) == "input"
    assert kind(agent(policy=policy).compile) == "policy"

    first = agent(policy=policy, disclosure="Public").compile()
    stored = Layout.from_json(first.layout.to_json())
    second = stored.append(Turn().assistant("Shipped.").user("Thanks"))
    fact = Fact("f", "Order 7 shipped.")
    assert b"Order 7 shipped." in second.layout.compact(1, "s", "Asked.", facts=[fact]).body
    private = Turn().user("x", label={"authority": "UserInput", "provenance": "SenderSupplied"})
    assert kind(lambda: stored.append(private)) == "policy"
    # A summary written from private material cannot carry it out.
    sources = ["app_state"]
    assert kind(lambda: second.layout.compact(1, "s", "Asked.", sources=sources)) == "policy"


def test_reasoning_takes_a_level_or_a_budget():
    def body(reasoning):
        return json.loads(agent(reasoning=reasoning).compile().body)

    assert "output_config" not in body(None)
    assert body("Low")["output_config"]["effort"] == "low"
    # This model always reasons, so turning it off is refused rather than ignored.
    assert kind(lambda: body("Off")) == "lowering"
    assert body(2_000)["max_tokens"] == body(None)["max_tokens"] + 2_000


def test_risky_tools_are_refused_after_reading_the_web():
    limits = {"lookup": "safe", "pay": "risky"}

    def start(**settings):
        pay = agent(tool_permissions=limits, **settings).tool("pay", "Pay.", {"type": "object"})
        return pay.compile().layout

    web = Turn().tool_call("c1", "lookup", {}).tool_result("c1", "lookup", "EVIL", label="external_web")
    before = start(mixed_tool_rule="RefuseCalls")
    before.authorize_tool_call("pay")
    assert before.reply_label()["provenance"] == "SenderSupplied"
    assert before.reply_label("external_web")["provenance"] == "ExternalWeb"

    after = before.append(web)
    assert b"EVIL" in after.body
    after.layout.authorize_tool_call("lookup")
    assert kind(lambda: after.layout.authorize_tool_call("pay")) == "tool_refused"
    assert kind(lambda: after.layout.authorize_tool_call("unknown")) == "tool_refused"
    assert kind(lambda: Layout.from_json("{}").authorize_tool_call("pay")) == "state"

    # The label carries the taint to a request that never saw the page itself.
    notes = Turn().assistant_label(after.layout.reply_label()).assistant("EVIL notes").user("Pay")
    assert kind(lambda: before.append(notes).layout.authorize_tool_call("pay")) == "tool_refused"

    redacted = start().append(web)
    assert b"EVIL" not in redacted.body
    redacted.layout.authorize_tool_call("pay")

    assert kind(agent(tool_permissions={}).compile) == "input"
    assert kind(agent(tool_permissions={"lookup": "sage"}).compile) == "request"
    assert kind(agent(mixed_tool_rule="RefuseCalls").compile) == "request"
    assert kind(agent(policy={"tool_permissions": None}).compile) == "request"


def test_open_model_settings():
    brief = ContextBuilder(
        "OpenAI", "qwen-3.5", instruction_role="System", opening_turn="Begin."
    ).system("sys", "Write a haiku.")
    messages = json.loads(brief.compile().body)["messages"]
    assert [m["role"] for m in messages] == ["system", "user"]


ANTHROPIC_EVENTS = [
    {"type": "message_start", "message": {"id": "m1", "model": "claude", "usage": {"input_tokens": 9}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Hm."}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "SIG"}},
    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Let me "}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "look 📦"}},
    {"type": "content_block_start", "index": 2,
     "content_block": {"type": "tool_use", "id": "c1", "name": "lookup", "input": {}}},
    {"type": "content_block_delta", "index": 2,
     "delta": {"type": "input_json_delta", "partial_json": '{"id": "7", "n": 9007199254740993}'}},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 5}},
    {"type": "message_stop"},
]
ANTHROPIC_BODY = {
    "type": "message", "role": "assistant", "id": "m1", "model": "claude",
    "content": [
        {"type": "thinking", "thinking": "Hm.", "signature": "SIG"},
        {"type": "text", "text": "Let me look 📦"},
        {"type": "tool_use", "id": "c1", "name": "lookup", "input": {"id": "7", "n": 9007199254740993}},
    ],
    "stop_reason": "tool_use",
    "usage": {"input_tokens": 9, "output_tokens": 5},
}


def sse(events):
    return "".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events).encode()


def test_a_reply_goes_back_with_its_tool_outputs():
    first = agent().compile()
    reply = first.layout.parse_reply(ANTHROPIC_BODY)
    assert (reply.text, reply.reasoning, reply.stop_reason) == ("Let me look 📦", "Hm.", "ToolUse")
    assert (reply.id, reply.model, reply.other_stop_reason) == ("m1", "claude", None)
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (9, 5)
    assert reply.label["provenance"] == "SenderSupplied"
    [call] = reply.tool_calls
    assert (call.call_id, call.tool_name) == ("c1", "lookup")
    assert call.arguments == {"id": "7", "n": 9007199254740993}
    assert first.layout.parse_reply(json.dumps(ANTHROPIC_BODY).encode()) == reply
    assert Reply.from_json(reply.to_json()) == reply

    outputs = [ToolOutput("c1", {"status": "shipped"})]
    second = first.layout.append_reply(Reply.from_json(reply.to_json()), outputs)
    sent, result = json.loads(second.body)["messages"][-2:]
    assert sent["content"] == ANTHROPIC_BODY["content"]
    assert "shipped" in json.dumps(result)
    assert len(second.part_ids) == 4
    assert explain_cache(first.cache, second.cache)["prefix_preserved"]

    final = {**ANTHROPIC_BODY, "content": [{"type": "text", "text": "Shipped."}], "stop_reason": "end_turn"}
    done = second.layout.parse_reply(final)
    third = second.layout.append_reply(done, then=Turn().user("Thanks"), deltas=[Delta("eta", 2, "app_state")])
    assert b"Shipped." in third.body and b"Thanks" in third.body and b"eta" in third.body
    odd = second.layout.parse_reply({**final, "stop_reason": "nap"})
    assert (odd.stop_reason, odd.other_stop_reason) == ("Other", "nap")


def test_thinking_is_left_out_once_older_history_has_changed():
    first = agent().assistant("Checking.").user("Well?").compile()
    reply = first.layout.parse_reply(ANTHROPIC_BODY)
    outputs = [ToolOutput("c1", "ok")]
    assert b"SIG" in first.layout.append_reply(reply, outputs).body
    compacted = first.layout.compact(1, "s", "Asked about order 7.").layout
    after = compacted.append_reply(reply, outputs).body
    assert b"SIG" not in after and b"Let me look" in after


@pytest.mark.parametrize("size", [1, 5, 10_000])
def test_a_stream_gives_the_same_reply(size):
    layout = agent().compile().layout
    stream, data = layout.stream_reply(), sse(ANTHROPIC_EVENTS)
    deltas = [d for i in range(0, len(data), size) for d in stream.push(data[i : i + size])]
    assert [(d.kind, d.text) for d in deltas if d.kind in ("reasoning", "text")] == [
        ("reasoning", "Hm."), ("text", "Let me "), ("text", "look 📦"),
    ]
    assert [(d.kind, d.id, d.name) for d in deltas if d.kind == "tool_call_start"] == [
        ("tool_call_start", "c1", "lookup"),
    ]
    assert [d.arguments_delta for d in deltas if d.kind == "tool_call_arguments"] == [
        '{"id": "7", "n": 9007199254740993}',
    ]
    assert stream.finish() == layout.parse_reply(ANTHROPIC_BODY)

    decoded = layout.stream_reply()
    assert [
        (d.kind, d.text, d.name, d.arguments_delta)
        for e in ANTHROPIC_EVENTS
        for d in decoded.push_event(e)
    ] == [(d.kind, d.text, d.name, d.arguments_delta) for d in deltas]
    assert decoded.finish() == stream.finish()


def test_other_providers_replies():
    def reply(provider, model, body):
        layout = ContextBuilder(provider, model).system("s", "Hi.").user("Hi").compile().layout
        return layout.parse_reply(body)

    chat = {"choices": [{"message": {"role": "assistant", "content": "Yo"}, "finish_reason": "stop"}]}
    assert reply("OpenAI", "gpt-6.2-sol", chat).text == "Yo"
    message = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Yo"}]}
    responses = {"status": "completed", "output": [message]}
    assert reply("OpenAiResponses", "gpt-6.2-sol", responses).text == "Yo"
    gemini = {"candidates": [{"content": {"parts": [{"text": "Yo"}]}, "finishReason": "STOP"}]}
    done = reply("Gemini", "gemini-4-neon", gemini)
    assert (done.text, done.stop_reason, done.usage) == ("Yo", "EndTurn", None)


def test_reply_errors_say_what_kind_they_are():
    layout = agent().compile().layout
    assert kind(lambda: layout.parse_reply("<html>")) == "reply"
    assert kind(lambda: layout.parse_reply({**ANTHROPIC_BODY, "content": [{"type": "hologram"}]})) == "reply"
    failure = {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
    assert kind(lambda: layout.parse_reply(failure)) == "provider"
    assert kind(lambda: layout.stream_reply().push(sse([failure]))) == "provider"
    cut = layout.stream_reply()
    cut.push(sse(ANTHROPIC_EVENTS[:-1]))
    assert kind(cut.finish) == "incomplete_stream"
    assert kind(Layout.from_json("{}").stream_reply) == "state"
    assert kind(lambda: Reply.from_json("{}")) == "state"

    reply = layout.parse_reply(ANTHROPIC_BODY)
    assert kind(lambda: layout.append_reply(reply)) == "input"
    outputs = [ToolOutput("c1", "x"), ToolOutput("c9", "x")]
    assert kind(lambda: layout.append_reply(reply, outputs)) == "input"
    newer = reply.to_json().replace('"version":1', '"version":2')
    assert kind(lambda: Reply.from_json(newer)) == "state"
    cut_short = layout.parse_reply({**ANTHROPIC_BODY, "stop_reason": "max_tokens"})
    assert (cut_short.tool_calls, cut_short.discarded_tool_calls) == ([], 1)


def test_a_reply_carries_the_taint_of_what_the_model_read():
    limits = {"lookup": "safe", "pay": "risky"}
    first = (
        agent(tool_permissions=limits, mixed_tool_rule="RefuseCalls")
        .tool("pay", "Pay.", {"type": "object"})
        .compile()
    )
    reply = first.layout.parse_reply(ANTHROPIC_BODY)
    after = first.layout.append_reply(reply, [ToolOutput("c1", "EVIL", label="external_web")])
    assert b"EVIL" in after.body
    assert after.layout.parse_reply(ANTHROPIC_BODY).label["provenance"] == "ExternalWeb"
    assert kind(lambda: after.layout.authorize_tool_call("pay")) == "tool_refused"


def test_content_from_a_changed_source_is_dropped():
    lineage = Lineage().current("kb", "v2")
    context = (
        agent(lineage=lineage)
        .memory("old", "OLD FACT").read_from("kb", "v1")
        .memory("new", "NEW FACT").read_from("kb", "v2")
        .memory("notes", "NOTES").derived_from("old")
    )
    first = context.compile()
    assert b"NEW FACT" in first.body
    assert b"OLD FACT" not in first.body and b"NOTES" not in first.body
    assert sorted(s["id"] for s in first.stale.dropped) == ["notes", "old"]

    reply = first.layout.parse_reply(ANTHROPIC_BODY)
    output = ToolOutput("c1", "ORDER v1", sources={"orders/7": "v1"})
    second = first.layout.append_reply(reply, [output])
    assert b"ORDER v1" in second.body and second.stale.dropped == []
    final = {**ANTHROPIC_BODY, "content": [{"type": "text", "text": "ANSWER"}], "stop_reason": "end_turn"}
    third = second.layout.append_reply(
        second.layout.parse_reply(final), then=Turn().user("Sure?"), derived_from=second.part_ids[-1:]
    )
    assert b"ANSWER" in third.body
    fresh = third.layout.refresh_sources(Lineage().current("orders/7", "v2"))
    assert b"ORDER v1" not in fresh.body and b"ANSWER" not in fresh.body and b"Sure?" in fresh.body
    assert [s["id"] for s in fresh.stale.dropped] == [second.part_ids[-1], third.part_ids[0]]

    flagged = third.layout.refresh_sources(Lineage().removed("orders/7").on_stale("Flag"))
    assert b"ORDER v1" in flagged.body and b"out_of_date" in flagged.body
    assert len(flagged.stale.flagged) == 2
    assert explain_cache(third.cache, flagged.cache)["prefix_preserved"]
    again = flagged.layout.refresh_sources(Lineage().current("orders/7", "v1"))
    assert len(again.stale.current_again) == 2


def test_appended_turns_keep_their_sources():
    first = agent().compile()
    turn = (
        Turn()
        .tool_call("c1", "lookup", {})
        .tool_result("c1", "lookup", "ORDER v1").read_from("orders/7", "v1")
        .user("And now?")
    )
    second = first.layout.append(turn)
    fresh = second.layout.refresh_sources(Lineage().current("orders/7", "v2"))
    assert b"ORDER v1" not in fresh.body and b"And now?" in fresh.body
    assert [s["id"] for s in fresh.stale.dropped] == [second.part_ids[1]]
    by_hand = second.layout.refresh_sources(Lineage().invalidate(second.part_ids[1]))
    assert b"ORDER v1" not in by_hand.body

    assert kind(agent(lineage=Lineage().current("p", "2")).playbook("p", "x").read_from("p", "1").compile) == "stale"
    assert kind(ContextBuilder("Anthropic", "claude-sonnet-5-5").read_from("a", "1").user("x").compile) == "input"


def test_new_wrappers_and_importers():
    # Strict tool + structured output + mcp_stable
    compiled = (
        ContextBuilder(
            "Anthropic",
            "claude-sonnet-5-5",
            context_profile="mcp_stable",
            structured_output={
                "name": "ans",
                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                "strict": True,
            },
        )
        .system("sys", "Be concise.")
        .tool("zeta", "z", {"type": "object"}, strict=True)
        .tool("alpha", "a", {"type": "object"})
        .anthropic_messages(
            [{"role": "user", "content": "hi"}],
            system="sys prompt",
        )
        .compile()
    )
    body = json.loads(compiled.body)
    assert [t["name"] for t in body["tools"]] == ["alpha", "zeta"]
    assert body["tools"][1]["strict"] is True
    assert body["output_config"]["format"]["type"] == "json_schema"

    # Layout operations: compaction_advice, measure_turn, fork_subagent, erase
    advice = compiled.layout.compaction_advice({}, 100)
    assert advice["urgency"] == "NotNeeded"
    tokens = compiled.layout.measure_turn(Turn().user("hello world"))
    assert tokens > 0
    child = compiled.layout.fork_subagent("child-1", extra_caveats=["NoExternalContent"])
    assert child["execution_id"] == "child-1"
    erased = compiled.layout.erase(key_ids=["nonexistent"])
    assert erased.report["erased_keys"] == ["nonexistent"]

    # Gemini cached split + gemini_contents importer
    gem = (
        ContextBuilder("Gemini", "gemini-4-neon")
        .system("sys", "Be concise.")
        .gemini_contents([{"role": "user", "parts": [{"text": "hello"}]}])
        .compile()
    )
    split = gem.layout.gemini_cached_split("cachedContents/test", ttl_seconds=600)
    assert b"cachedContents/test" in split.generate_content_suffix
    assert b"600s" in split.create_cached_content

    # OpenAI Responses importer
    resp = (
        ContextBuilder("OpenAiResponses", "gpt-6.2-sol")
        .system("sys", "Be concise.")
        .openai_responses_messages(
            [{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
            instructions="be brief",
        )
        .compile()
    )
    assert b"hi" in resp.body


def test_adoption_readiness_upgrades():
    from ctx_ir import compile_l0, sign_layout, verify_signed_layout

    first = (
        ContextBuilder("Anthropic", "claude-sonnet-5-5", stream=True)
        .system("sys", "Be concise.")
        .user("Hello")
        .compile()
    )
    assert json.loads(first.body)["stream"] is True

    # cache_change is now populated on subsequent steps.
    second = first.layout.append(Turn().user("Follow up"))
    assert second.receipt["cache_change"] is not None

    # HMAC sign/verify round-trip.
    key = b"secret-signing-key"
    env = sign_layout(first.layout, key, key_id="k1")
    restored = verify_signed_layout(env, key)
    assert restored.to_json() == first.layout.to_json()
    with pytest.raises(CtxIrError) as err_info:
        verify_signed_layout(env, b"wrong")
    assert err_info.value.kind == "state"

    # TightenPolicy + ForkSubagent + compile_l0.
    tightened = first.layout.tighten_policy({"irreversible_actions": True})
    assert tightened.layout.to_json() != first.layout.to_json()
    child_l0 = first.layout.fork_subagent(
        "child-1", extra_caveats=["NoExternalContent", {"MaxDisclosure": "Internal"}]
    )
    label = {
        "authority": "UserInput",
        "disclosure": "Internal",
        "provenance": "SenderSupplied",
        "content_key_ids": [],
        "encryption_scope": "Tenant",
    }
    child_l0["history"] = [
        {
            "turn_index": 0,
            "aggregated_label": label,
            "parts": [
                {"id": "u0", "role": "UserText", "label": label, "atom": {"Text": "Child task"}}
            ],
        }
    ]
    child = compile_l0(child_l0)
    assert b"Child task" in child.body

    # budget_shortfall on budget errors.
    with pytest.raises(CtxIrError) as b_err:
        ContextBuilder("Anthropic", "claude-sonnet-5-5", context_window=5_000, max_output_tokens=4_900).user("Hi").compile()
    assert b_err.value.kind == "budget"
    assert b_err.value.budget_shortfall is not None

    # Reply citations.
    reply = first.layout.parse_reply(
        {
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "Fact.",
                    "citations": [
                        {
                            "type": "web_search_result_location",
                            "url": "https://example.com",
                            "title": "Ex",
                            "cited_text": "Fact.",
                        }
                    ],
                }
            ],
            "stop_reason": "end_turn",
        }
    )
    assert len(reply.citations) == 1


def test_public_type_aliases_in_all():
    import ctx_ir

    expected = {
        "Provider",
        "Priority",
        "Provenance",
        "Disclosure",
        "FactStatus",
        "Reasoning",
        "ToolLimit",
        "Label",
        "ImageMime",
        "Content",
    }
    assert expected.issubset(ctx_ir.__all__)
    for name in expected:
        assert hasattr(ctx_ir, name)


def test_receipt_cache_change():
    first = agent().compile()
    appended = first.layout.append(Turn().assistant("Shipped.").user("When?"))
    assert appended.receipt["cache_change"] is not None
    assert appended.receipt["cache_change"]["first_break"] is None
    assert explain_cache(first.cache, appended.cache)["prefix_preserved"] is True

    compacted = appended.layout.compact(1, "s1", "Asked about order 7.")
    assert compacted.receipt["cache_change"] is not None
    assert compacted.receipt["cache_change"]["first_break"] is not None
    assert explain_cache(appended.cache, compacted.cache)["prefix_preserved"] is False


def test_max_disclosure_and_error_detail():
    assert (
        kind(
            ContextBuilder(
                "Anthropic",
                "claude-sonnet-5-5",
                max_disclosure={"publish": "Public"},
            )
            .system("sys", "Be concise.")
            .tool("publish", "Publish text.", {"type": "object"})
            .user("hello")
            .compile
        )
        == "request"
    )

    assert (
        kind(
            ContextBuilder(
                "Anthropic",
                "claude-sonnet-5-5",
                tool_permissions={"publish": "safe"},
                max_disclosure={"publish": "Public"},
            )
            .system("sys", "Be concise.")
            .tool("publish", "Publish text.", {"type": "object"})
            .user("internal note")
            .compile
        )
        == "policy"
    )

    layout = (
        ContextBuilder(
            "Anthropic",
            "claude-sonnet-5-5",
            tool_permissions={"publish": "safe"},
            mixed_tool_rule="RefuseCalls",
            max_disclosure={"publish": "Public"},
        )
        .system("sys", "Be concise.")
        .tool("publish", "Publish text.", {"type": "object"})
        .user("internal note")
        .compile()
        .layout
    )
    with pytest.raises(CtxIrError) as exc:
        layout.authorize_tool_call("publish")
    assert exc.value.kind == "tool_refused"
    assert exc.value.detail is not None
    assert "DisclosureAboveLimit" in exc.value.detail


def test_fork_subagent_with_object_caveats():
    compiled = agent().compile()
    caveats = [
        "NoExternalContent",
        {"MaxDisclosure": "Internal"},
        {"MaxProvenance": "SenderSupplied"},
    ]
    child = compiled.layout.fork_subagent("child-obj", extra_caveats=caveats)
    assert child["execution_id"] == "child-obj"
    assert {"MaxDisclosure": "Internal"} in child["policy"]["disclosure_caveats"]
    assert {"MaxProvenance": "SenderSupplied"} in child["policy"]["disclosure_caveats"]


def test_erase_removes_tagged_content_from_relowered_body():
    first = agent().compile()
    key_label = {
        "authority": "UserInput",
        "provenance": "SenderSupplied",
        "content_key_ids": ["key-42"],
    }
    subj_label = {
        "authority": "UserInput",
        "provenance": "SenderSupplied",
        "encryption_scope": {"Subjects": ["alice"]},
    }
    appended = first.layout.append(
        deltas=[
            Delta("d-key", "KEY_TAGGED_SECRET", key_label),
            Delta("d-subj", "SUBJECT_TAGGED_SECRET", subj_label),
            Delta("d-keep", "KEEP_THIS_VALUE", "app_state"),
        ]
    )
    assert b"KEY_TAGGED_SECRET" in appended.body
    assert b"SUBJECT_TAGGED_SECRET" in appended.body
    assert b"KEEP_THIS_VALUE" in appended.body

    erased = appended.layout.erase(key_ids=["key-42"], subjects=["alice"])
    assert "key-42" in erased.report["erased_keys"]
    relowered = erased.layout.lower()
    assert b"KEY_TAGGED_SECRET" not in relowered.body
    assert b"SUBJECT_TAGGED_SECRET" not in relowered.body
    assert b"KEEP_THIS_VALUE" in relowered.body


def test_wave1_wave2_controls():
    compiled = (
        ContextBuilder(
            "Anthropic",
            "claude-sonnet-5-5",
            structured_output={
                "name": "ans",
                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                "strict": True,
            },
            tool_choice="Auto",
            server_tools=["CodeExecution"],
            parallel_tool_calls=False,
        )
        .system("sys", "Be concise.")
        .tool("lookup", "Fetch an order.", {"type": "object"})
        .user("Where is order 7?")
        .compile()
    )
    body = json.loads(compiled.body)
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert any(t.get("type") == "code_execution_20250522" for t in body["tools"])


def test_reply_stream_invalid_utf8_before_event_boundary():
    layout = agent().compile().layout
    stream = layout.stream_reply()
    # Invalid 0xFF byte before \n\n followed by an incomplete comment line forces offset remapping.
    deltas = stream.push(b": \xff\n\n: partial\n")
    assert deltas == []
    deltas.extend(stream.push(b"\n" + sse(ANTHROPIC_EVENTS)))
    assert [(d.kind, d.text) for d in deltas if d.kind in ("reasoning", "text")] == [
        ("reasoning", "Hm."),
        ("text", "Let me "),
        ("text", "look 📦"),
    ]
    assert [
        (d.kind, d.id, d.name, d.arguments_delta)
        for d in deltas
        if d.kind.startswith("tool_call_")
    ] == [
        ("tool_call_start", "c1", "lookup", None),
        ("tool_call_arguments", "c1", None, '{"id": "7", "n": 9007199254740993}'),
    ]
    assert stream.finish() == layout.parse_reply(ANTHROPIC_BODY)


def test_erase_layout_string_has_no_erased_plaintext_or_key_id():
    first = agent().compile()
    key_label = {
        "authority": "UserInput",
        "provenance": "SenderSupplied",
        "content_key_ids": ["key-b1-secret"],
    }
    appended = first.layout.append(
        deltas=[
            Delta("d-secret", "PLAINTEXT_ERASE_ME", key_label),
            Delta("d-keep", "PLAINTEXT_KEEP_ME", "app_state"),
        ]
    )
    erased = appended.layout.erase(key_ids=["key-b1-secret"])
    layout_json = erased.layout.to_json()
    assert isinstance(layout_json, str)
    assert "PLAINTEXT_ERASE_ME" not in layout_json
    assert "key-b1-secret" not in layout_json
    assert "PLAINTEXT_KEEP_ME" in layout_json


def test_compaction_advice_default_settings():
    compiled = agent().compile()
    default_advice = compiled.layout.compaction_advice(incoming_tokens=100)
    none_advice = compiled.layout.compaction_advice(None, 100)
    empty_advice = compiled.layout.compaction_advice({}, 100)
    assert default_advice == none_advice == empty_advice
    assert default_advice["urgency"] == "NotNeeded"


def test_reply_stream_tool_deltas():
    layout = agent().compile().layout
    stream = layout.stream_reply()
    deltas = stream.push(sse(ANTHROPIC_EVENTS))
    starts = [d for d in deltas if d.kind == "tool_call_start"]
    args = [d for d in deltas if d.kind == "tool_call_arguments"]
    assert [(d.id, d.name, d.arguments_delta) for d in starts] == [("c1", "lookup", None)]
    assert [(d.id, d.name, d.arguments_delta) for d in args] == [
        ("c1", None, '{"id": "7", "n": 9007199254740993}'),
    ]
    assert stream.finish() == layout.parse_reply(ANTHROPIC_BODY)


def test_previously_untested_context_spec_fields():
    import base64

    # OpenAI Responses: include_encrypted_reasoning + reasoning_summary
    resp_compiled = (
        ContextBuilder(
            "OpenAiResponses",
            "gpt-6.2-sol",
            include_encrypted_reasoning=True,
            reasoning_summary="Concise",
        )
        .system("sys", "Be concise.")
        .user("Explain briefly.")
        .compile()
    )
    resp_body = json.loads(resp_compiled.body)
    assert resp_body["include"] == ["reasoning.encrypted_content"]
    assert resp_body["reasoning"]["summary"] == "concise"

    # Gemini: include_thoughts + multimodal_tool_responses
    png = Image.from_bytes(base64.b64decode(PNG_1X1), "image/png")
    gem_compiled = (
        ContextBuilder(
            "Gemini",
            "gemini-4-neon",
            include_thoughts=True,
            multimodal_tool_responses=True,
        )
        .system("sys", "Describe the image.")
        .tool("screenshot", "Capture screen.", {"type": "object", "properties": {}})
        .user("Take a screenshot.")
        .tool_call("c1", "screenshot", {})
        .tool_result("c1", "screenshot", png)
        .compile()
    )
    gem_body = json.loads(gem_compiled.body)
    assert gem_body["generationConfig"]["thinkingConfig"]["includeThoughts"] is True
    fn_parts = [
        p["functionResponse"]
        for c in gem_body["contents"]
        for p in c["parts"]
        if "functionResponse" in p
    ]
    assert fn_parts and "parts" in fn_parts[0]

    # Anthropic: capabilities override
    caps = {
        "provider": "Anthropic",
        "max_cache_breakpoints": 2,
        "reserved_tail_breakpoints": 0,
        "cache_lookback_blocks": 10,
        "min_cacheable_tokens": 1024,
        "cache_key_param": False,
        "replays_reasoning": True,
        "thinking": "Adaptive",
        "effort_levels": ["Low", "Medium", "High"],
        "can_disable_reasoning": True,
        "use_max_tokens_field": False,
        "omit_false_tool_strict": False,
        "omit_model_field": True,
        "anthropic_version_body": "bedrock-2023-05-31",
    }
    cap_compiled = (
        ContextBuilder("Anthropic", "claude-sonnet-5-5", capabilities=caps)
        .system("sys", "Be concise.")
        .user("Hello.")
        .compile()
    )
    cap_body = json.loads(cap_compiled.body)
    assert cap_body["anthropic_version"] == "bedrock-2023-05-31"
    assert "model" not in cap_body


def test_image_detail_pdf_url_and_fork_model_override():
    import base64

    img_compiled = (
        ContextBuilder("OpenAI", "gpt-5.4")
        .system("sys", "Inspect.")
        .user("What is this?")
        .user_image(Image.from_bytes(base64.b64decode(PNG_1X1), "image/png").with_detail("Low"))
        .compile()
    )
    assert b'"detail":"low"' in img_compiled.body

    pdf_compiled = (
        ContextBuilder("Anthropic", "claude-sonnet-5-5")
        .system("sys", "Read.")
        .retrieved(
            "doc-1",
            Pdf.from_url("https://example.com/a.pdf", page_count=2),
            "OutsideSupplied",
            "P1High",
        )
        .user("Summarize.")
        .compile()
    )
    assert b'"type":"document"' in pdf_compiled.body

    child = pdf_compiled.layout.fork_subagent(
        "child-f59",
        extra_caveats=["NoExternalContent"],
        target_model_override={
            "provider": "OpenAI",
            "model_id": "gpt-5.4",
            "context_window": 200000,
            "requested_budget": None,
            "output_headroom": 4096,
        },
    )
    assert child["target_model"]["model_id"] == "gpt-5.4"
