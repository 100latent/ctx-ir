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
