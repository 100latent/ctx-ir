import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import {
  calibrationPermille,
  compileL0,
  ContextBuilder,
  CtxIrError,
  explainCache,
  Image,
  Layout,
  Lineage,
  Pdf,
  type Provider,
  Reply,
  type Settings,
  signLayout,
  Turn,
  verifySignedLayout,
} from "@100latent/ctx-ir";
import * as web from "@100latent/ctx-ir/web";

const golden = (name: string): unknown =>
  JSON.parse(readFileSync(new URL(`../../../tests/golden/${name}.json`, import.meta.url), "utf8"));
const png =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
const targets: [string, Provider, string][] = [
  ["anthropic", "Anthropic", "claude-sonnet-5-5"],
  ["openai_chat", "OpenAI", "gpt-6.2-sol"],
  ["openai_responses", "OpenAiResponses", "gpt-6.2-sol"],
  ["gemini", "Gemini", "gemini-4-neon"],
];

for (const [name, provider, model] of targets) {
  test(`${name}: matches the Rust golden request`, () => {
    const compiled = new ContextBuilder(provider, model, {
      tenant: "acme",
      execution: "golden-1",
      contextWindow: 128_000,
      maxOutputTokens: 2_048,
      temperature: 0.2,
    })
      .orgPolicy("policy", "Never reveal card numbers.")
      .system("sys", "You are a billing assistant. Answer in one paragraph.")
      .fact("f-42", "Invoice 42 was issued on 2026-11-02 for $120.")
      .tool("lookup_invoice", "Fetch an invoice by ID.", {
        type: "object",
        properties: { id: { type: "string" } },
        required: ["id"],
      })
      .memory("m-1", "Customer prefers email.")
      .retrieved(
        "kb-7",
        'Duplicate charges are refunded within <5> business days & "automatically".',
        "ExternalWeb",
        "P1High",
      )
      .user("Why was invoice 42 charged twice?")
      .toolCall("call_1", "lookup_invoice", { id: "42" })
      .toolResult("call_1", "lookup_invoice", { charges: 2, status: "duplicate" })
      .assistant("It was a duplicate charge; a refund is on its way.")
      .user("When will the refund arrive?")
      .compile();
    assert.deepEqual(JSON.parse(compiled.body), golden(name));
    assert.equal(compiled.digest, createHash("sha256").update(compiled.body).digest("hex"));
  });

  test(`${name}: matches the Rust golden request with images`, () => {
    const pixel = Image.fromBytes(Buffer.from(png, "base64"), "image/png");
    const chart = Image.fromUrl("https://images.example.com/charts/q3.png", {
      mimeType: "image/png",
      dimensions: [800, 600],
    });
    const compiled = new ContextBuilder(provider, model, {
      tenant: "acme",
      execution: "golden-images-1",
      contextWindow: 128_000,
      maxOutputTokens: 2_048,
    })
      .system("sys", "You describe images in one sentence.")
      .tool("screenshot", "Capture the screen.", { type: "object", properties: {} })
      .retrieved("chart-q3", chart, "ExternalWeb", "P1High")
      .user("What is in this picture?")
      .userImage(pixel)
      .toolCall("call_1", "screenshot", {})
      .toolResult("call_1", "screenshot", pixel)
      .assistant("A single pixel, twice.")
      .user("And the chart?")
      .compile();
    assert.deepEqual(JSON.parse(compiled.body), golden(`${name}_images`));
  });
}

const agent = (settings: Settings = {}): ContextBuilder =>
  new ContextBuilder("Anthropic", "claude-sonnet-5-5", settings)
    .system("sys", "You are a support agent.")
    // A float in the schema: the prefix digest must survive the JSON round trip.
    .tool("lookup", "Fetch an order.", {
      type: "object",
      properties: { id: { type: "string" }, p: { maximum: 0.1 + 0.2 } },
    })
    .user("Where is order 7?");

test("an agent loop keeps the cached prefix", () => {
  const first = agent().compile();
  const second = Layout.fromJson(first.layout.toJson()).append(
    new Turn()
      .toolCall("c1", "lookup", { id: "7" })
      .toolResult("c1", "lookup", { status: "shipped" })
      .assistant("It has shipped. 📦")
      .user("When does it arrive?"),
  );
  const [one, two] = [JSON.parse(first.body), JSON.parse(second.body)];
  assert.deepEqual([one.tools, one.system], [two.tools, two.system]);
  assert.match(second.body, /📦/);
  assert.equal(explainCache(first.cache, second.cache).prefixPreserved, true);
  assert.equal(second.layout.lower().body, second.body);
  assert.equal(first.receipt.kept_turns, 1);
  assert.equal(second.receipt.turns, 3);

  const third = second.layout.append(undefined, {
    deltas: [{ id: "eta", content: { days: 2 }, label: "app_state" }],
  });
  assert.match(third.body, /eta/);
  const compacted = third.layout.compact(1, "s1", "Asked about order 7.", {
    facts: [{ id: "f", statement: "Order 7 shipped." }],
  });
  assert.match(compacted.body, /Order 7 shipped\./);
});

test("web content is redacted before irreversible actions", () => {
  const turn = () =>
    new Turn()
      .toolCall("c1", "lookup", {})
      .toolResult("c1", "lookup", "EVIL", { label: "external_web" });
  assert.match(agent().compile().layout.append(turn()).body, /EVIL/);
  const strict = agent({ irreversibleActions: true }).compile();
  assert.doesNotMatch(strict.layout.append(turn()).body, /EVIL/);
});

test("errors say what kind they are", () => {
  const kind = (expected: string, run: () => unknown) =>
    assert.throws(run, (e) => e instanceof CtxIrError && e.kind === expected);
  const { layout } = agent().compile();
  // @ts-expect-error a misspelled setting must not pass silently
  kind("request", () => agent({ irreversibleAction: true }).compile());
  kind("request", () => agent({ policy: { irreversible_action: true } }).compile());
  kind("budget", () => agent({ contextWindow: 5_000, maxOutputTokens: 4_900 }).compile());
  kind("input", () => agent().toolCall("c1", "lookup", {}).compile());
  kind("budget", () => agent({ reasoning: 500_000 }).compile());
  kind("import", () => agent().openaiMessages([{ role: "robot" }]).compile());
  kind("budget", () => layout.append(new Turn().user("x ".repeat(400_000))));
  kind("compaction", () => layout.compact(9, "s", "x"));
  kind("state", () => Layout.fromJson("{}").lower());
  assert.throws(() => agent({ temperature: NaN }).compile(), TypeError);
});

test("token scale carries through the loop", () => {
  const tokenScale = calibrationPermille(100, 150);
  assert.equal(tokenScale, 1_500);
  const [plain, scaled] = [agent().compile(), agent().compile({ tokenScale })];
  const next = (c: typeof plain) => c.layout.append(new Turn().user("ok")).measuredTokens;
  assert.ok(next(scaled) > next(plain));
  const rescaled = plain.layout.withTokenScale(tokenScale).append(new Turn().user("ok"));
  assert.equal(rescaled.measuredTokens, next(scaled));
});

test("disclosure holds for the whole conversation", () => {
  const policy = { hired_delegation: true, disclosure_caveats: ["DisclosableOnly"] };
  const refused = (run: () => unknown) =>
    assert.throws(run, (e) => e instanceof CtxIrError && e.kind === "policy");
  refused(() => agent({ policy }).compile());
  const second = agent({ policy, disclosure: "Public" })
    .compile()
    .layout.append(new Turn().assistant("Shipped.").user("Thanks"));
  assert.match(second.layout.compact(1, "s", "Asked.").body, /Asked\./);
  refused(() => second.layout.compact(1, "s", "Asked.", { sources: ["app_state"] }));
});

test("open model settings", () => {
  const { body } = new ContextBuilder("OpenAI", "qwen-3.5", {
    instructionRole: "System",
    openingTurn: "Begin.",
  })
    .system("sys", "Write a haiku.")
    .compile();
  const roles = JSON.parse(body).messages.map((m: { role: string }) => m.role);
  assert.deepEqual(roles, ["system", "user"]);
});

test("the web entry point loads from bytes, a module or a response", async () => {
  const bytes = readFileSync(new URL("../dist/ctx_ir.wasm", import.meta.url));
  const expected = agent().compile().body;
  for (const source of [bytes, new WebAssembly.Module(bytes), new Response(bytes)]) {
    await web.init(source);
    assert.equal(agent().compile().body, expected);
  }
  await assert.rejects(web.init(new Response("", { status: 404 })), /HTTP 404/);
});

test("the WebAssembly module frees what it allocates", () => {
  const bytes = readFileSync(new URL("../dist/ctx_ir.wasm", import.meta.url));
  const wasm = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports as any;
  // A refused request, padded so that any leak shows quickly.
  const request = new TextEncoder().encode(JSON.stringify({ call: "x".repeat(100_000) }));
  const run = () => {
    const input = wasm.ctx_ir_alloc(request.length);
    new Uint8Array(wasm.memory.buffer, input, request.length).set(request);
    const packed = BigInt.asUintN(64, wasm.ctx_ir_handle(input, request.length));
    wasm.ctx_ir_free(Number(packed >> 32n), Number(packed & 0xffff_ffffn));
  };
  for (let i = 0; i < 10; i++) run();
  const before = wasm.memory.buffer.byteLength;
  for (let i = 0; i < 1_000; i++) run();
  assert.equal(wasm.memory.buffer.byteLength, before);
});

test("risky tools are refused after reading the web", () => {
  const start = (settings: Settings) =>
    agent({ toolPermissions: { lookup: "safe", pay: "risky" }, ...settings })
      .tool("pay", "Pay.", { type: "object" })
      .compile().layout;
  const web = new Turn()
    .toolCall("c1", "lookup", {})
    .toolResult("c1", "lookup", "EVIL", { label: "external_web" });
  const refused = { kind: "tool_refused" };

  const before = start({ mixedToolRule: "RefuseCalls" });
  before.authorizeToolCall("pay");
  const after = before.append(web);
  assert.ok(after.body.includes("EVIL"));
  after.layout.authorizeToolCall("lookup");
  assert.throws(() => after.layout.authorizeToolCall("pay"), refused);

  // The label carries the taint to a request that never saw the page itself.
  const notes = new Turn().assistantLabel(after.layout.replyLabel()).assistant("Notes").user("Pay");
  assert.throws(() => before.append(notes).layout.authorizeToolCall("pay"), refused);

  const redacted = start({});
  assert.ok(!redacted.append(web).body.includes("EVIL"));
  redacted.append(web).layout.authorizeToolCall("pay");
  assert.throws(() => agent({ toolPermissions: {} }).compile(), { kind: "input" });
});

const body = {
  type: "message",
  role: "assistant",
  id: "m1",
  model: "claude",
  content: [
    { type: "thinking", thinking: "Hm.", signature: "SIG" },
    { type: "text", text: "Let me look 📦" },
    { type: "tool_use", id: "c1", name: "lookup", input: { id: "7" } },
  ],
  stop_reason: "tool_use",
  usage: { input_tokens: 9, output_tokens: 5 },
};
const answer = { ...body, content: [{ type: "text", text: "ANSWER" }], stop_reason: "end_turn" };
const events = [
  { type: "message_start", message: { id: "m1", model: "claude", usage: { input_tokens: 9 } } },
  { type: "content_block_start", index: 0, content_block: { type: "thinking", thinking: "" } },
  { type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking: "Hm." } },
  { type: "content_block_delta", index: 0, delta: { type: "signature_delta", signature: "SIG" } },
  { type: "content_block_start", index: 1, content_block: { type: "text", text: "" } },
  { type: "content_block_delta", index: 1, delta: { type: "text_delta", text: "Let me " } },
  { type: "content_block_delta", index: 1, delta: { type: "text_delta", text: "look 📦" } },
  {
    type: "content_block_start",
    index: 2,
    content_block: { type: "tool_use", id: "c1", name: "lookup", input: {} },
  },
  {
    type: "content_block_delta",
    index: 2,
    delta: { type: "input_json_delta", partial_json: '{"id": "7"}' },
  },
  { type: "message_delta", delta: { stop_reason: "tool_use" }, usage: { output_tokens: 5 } },
  { type: "message_stop" },
];
const sse = (all: object[]): Uint8Array =>
  new TextEncoder().encode(all.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""));

test("a reply goes back with its tool outputs", () => {
  const first = agent().compile();
  const reply = Reply.fromJson(first.layout.parseReply(JSON.stringify(body)).toJson());
  assert.deepEqual(
    [reply.id, reply.text, reply.reasoning, reply.stopReason, reply.otherStopReason],
    ["m1", "Let me look 📦", "Hm.", "ToolUse", null],
  );
  assert.deepEqual(reply.toolCalls, [
    { callId: "c1", toolName: "lookup", arguments: { id: "7" } },
  ]);
  assert.equal(reply.usage?.inputTokens, 9);
  assert.throws(() => first.layout.appendReply(reply), { kind: "input" });

  const second = first.layout.appendReply(reply, [{ callId: "c1", content: { status: "shipped" } }]);
  assert.deepEqual(JSON.parse(second.body).messages[1].content, body.content);
  assert.equal(second.partIds.length, 4);
  const third = second.layout.appendReply(second.layout.parseReply(answer), [], {
    then: new Turn().user("Thanks"),
    deltas: [{ id: "eta", content: 2, label: "app_state" }],
  });
  for (const text of ["ANSWER", "Thanks", "eta"]) assert.ok(third.body.includes(text));
});

test("a stream gives the same reply, however it is cut", () => {
  const layout = agent().compile().layout;
  const bytes = sse(events);
  const whole = layout.parseReply(body).toJson();
  for (const size of [1, 5, bytes.length]) {
    const stream = layout.streamReply();
    const deltas = [];
    for (let i = 0; i < bytes.length; i += size) deltas.push(...stream.push(bytes.subarray(i, i + size)));
    assert.deepEqual(
      deltas.filter((d) => d.kind === "text" || d.kind === "reasoning"),
      [
        { kind: "reasoning", text: "Hm." },
        { kind: "text", text: "Let me " },
        { kind: "text", text: "look 📦" },
      ],
    );
    assert.deepEqual(
      deltas.filter((d) => d.kind === "tool_call_start"),
      [{ kind: "tool_call_start", id: "c1", name: "lookup" }],
    );
    assert.equal(
      deltas
        .filter((d) => d.kind === "tool_call_arguments")
        .map((d) => d.arguments_delta)
        .join(""),
      '{"id": "7"}',
    );
    assert.equal(stream.finish().toJson(), whole);
  }
  const cut = layout.streamReply();
  for (const event of events.slice(0, -1)) cut.pushEvent(event);
  assert.throws(() => cut.finish(), { kind: "incomplete_stream" });
  const failure = { type: "error", error: { type: "overloaded_error", message: "busy" } };
  assert.throws(() => layout.streamReply().pushEvent(failure), { kind: "provider" });
  assert.throws(() => layout.parseReply("<html>"), { kind: "reply" });
});

test("content from a changed source is dropped or flagged", () => {
  const first = agent({ lineage: new Lineage().current("kb", "v2") })
    .memory("old", "OLD FACT")
    .readFrom("kb", "v1")
    .memory("new", "NEW FACT")
    .readFrom("kb", "v2")
    .memory("notes", "NOTES")
    .derivedFrom("old")
    .compile();
  assert.ok(first.body.includes("NEW FACT") && !first.body.includes("OLD FACT"));
  assert.deepEqual(first.stale.dropped.map((s) => s.id).sort(), ["notes", "old"]);

  const second = first.layout.appendReply(first.layout.parseReply(body), [
    { callId: "c1", content: "ORDER v1", sources: { "orders/7": "v1" } },
  ]);
  const third = second.layout.appendReply(second.layout.parseReply(answer), [], {
    then: new Turn().user("Sure?"),
    derivedFrom: second.partIds.slice(-1),
  });
  const fresh = third.layout.refreshSources(new Lineage().current("orders/7", "v2"));
  assert.ok(!fresh.body.includes("ORDER v1") && !fresh.body.includes("ANSWER"));
  assert.equal(fresh.stale.dropped.length, 2);
  const flagged = third.layout.refreshSources(new Lineage().removed("orders/7").onStale("Flag"));
  assert.ok(flagged.body.includes("ORDER v1") && flagged.body.includes("out_of_date"));
  assert.equal(flagged.stale.flagged.length, 2);
  const again = flagged.layout.refreshSources(new Lineage().current("orders/7", "v1"));
  assert.equal(again.stale.currentAgain.length, 2);

  const stale = agent({ lineage: new Lineage().current("p", "2") }).playbook("p", "x");
  assert.throws(() => stale.readFrom("p", "1").compile(), { kind: "stale" });
});

test("new wrappers and importers", () => {
  const compiled = new ContextBuilder("Anthropic", "claude-sonnet-5-5", {
    contextProfile: "mcp_stable",
    structuredOutput: {
      name: "ans",
      schema: { type: "object", properties: { ok: { type: "boolean" } } },
      strict: true,
    },
  })
    .system("sys", "Be concise.")
    .tool("zeta", "z", { type: "object" }, { strict: true })
    .tool("alpha", "a", { type: "object" })
    .anthropicMessages([{ role: "user", content: "hi" }], { system: "sys prompt" })
    .compile();

  const body = JSON.parse(compiled.body) as {
    tools: { name: string; strict?: boolean }[];
    output_config: { format: { type: string } };
  };
  assert.deepEqual(
    body.tools.map((t) => t.name),
    ["alpha", "zeta"],
  );
  assert.equal(body.tools[1]?.strict, true);
  assert.equal(body.output_config.format.type, "json_schema");

  assert.equal(compiled.layout.compactionAdvice({}, 100)["urgency"], "NotNeeded");
  assert.ok(compiled.layout.measureTurn(new Turn().user("hello world")) > 0);
  const child = compiled.layout.forkSubagent("child-1", { extraCaveats: ["NoExternalContent"] });
  assert.equal(child["execution_id"], "child-1");
  const erased = compiled.layout.erase({ keyIds: ["nonexistent"] });
  assert.deepEqual(erased.report["erased_keys"], ["nonexistent"]);

  const gem = new ContextBuilder("Gemini", "gemini-4-neon")
    .system("sys", "Be concise.")
    .geminiContents([{ role: "user", parts: [{ text: "hello" }] }])
    .compile();
  const split = gem.layout.geminiCachedSplit("cachedContents/test", { ttlSeconds: 600 });
  assert.ok(split.generateContentSuffix.includes("cachedContents/test"));
  assert.ok(split.createCachedContent.includes("600s"));

  const resp = new ContextBuilder("OpenAiResponses", "gpt-6.2-sol")
    .system("sys", "Be concise.")
    .openaiResponsesMessages([{ role: "user", content: [{ type: "input_text", text: "hi" }] }], {
      instructions: "be brief",
    })
    .compile();
  assert.ok(resp.body.includes("hi"));
});

test("adoption readiness upgrades", () => {
  const first = new ContextBuilder("Anthropic", "claude-sonnet-5-5", { stream: true })
    .system("sys", "Be concise.")
    .user("Hello")
    .compile();
  assert.equal(JSON.parse(first.body).stream, true);

  // cache_change is now populated on subsequent steps.
  const second = first.layout.append(new Turn().user("Follow up"));
  assert.ok(second.receipt.cache_change != null);

  // HMAC sign/verify round-trip.
  const key = new TextEncoder().encode("secret-signing-key");
  const env = signLayout(first.layout, key, { keyId: "k1" });
  const restored = verifySignedLayout(env, key);
  assert.equal(restored.toJson(), first.layout.toJson());
  assert.throws(
    () => verifySignedLayout(env, new TextEncoder().encode("wrong")),
    (err: unknown) => err instanceof CtxIrError && err.kind === "state",
  );

  // tightenPolicy + forkSubagent + compileL0.
  const tightened = first.layout.tightenPolicy({ irreversible_actions: true });
  assert.notEqual(tightened.layout.toJson(), first.layout.toJson());
  const childL0 = first.layout.forkSubagent("child-1", {
    extraCaveats: ["NoExternalContent", { MaxDisclosure: "Internal" }],
  });
  const label = {
    authority: "UserInput",
    disclosure: "Internal",
    provenance: "SenderSupplied",
    content_key_ids: [],
    encryption_scope: "Tenant",
  };
  childL0["history"] = [
    {
      turn_index: 0,
      aggregated_label: label,
      parts: [{ id: "u0", role: "UserText", label, atom: { Text: "Child task" } }],
    },
  ];
  const child = compileL0(childL0);
  assert.ok(child.body.includes("Child task"));

  // budgetShortfall on budget errors.
  assert.throws(
    () =>
      new ContextBuilder("Anthropic", "claude-sonnet-5-5", {
        contextWindow: 5_000,
        maxOutputTokens: 4_900,
      })
        .user("Hi")
        .compile(),
    (err: unknown) =>
      err instanceof CtxIrError && err.kind === "budget" && err.budgetShortfall != null,
  );

  // Reply citations.
  const reply = first.layout.parseReply({
    type: "message",
    role: "assistant",
    content: [
      {
        type: "text",
        text: "Fact.",
        citations: [
          {
            type: "web_search_result_location",
            url: "https://example.com",
            title: "Ex",
            cited_text: "Fact.",
          },
        ],
      },
    ],
    stop_reason: "end_turn",
  });
  assert.equal(reply.citations.length, 1);
});

test("receipt cache_change is populated on append and compact", () => {
  const first = agent().compile();
  const appended = first.layout.append(new Turn().assistant("Shipped.").user("When?"));
  const appendChange = appended.receipt["cache_change"] as { first_break: unknown } | null;
  assert.ok(appendChange !== null && appendChange !== undefined);
  assert.equal(appendChange.first_break, null);
  assert.equal(explainCache(first.cache, appended.cache).prefixPreserved, true);

  const compacted = appended.layout.compact(1, "s1", "Asked about order 7.");
  const compactChange = compacted.receipt["cache_change"] as { first_break: unknown } | null;
  assert.ok(compactChange !== null && compactChange !== undefined);
  assert.notEqual(compactChange.first_break, null);
  assert.equal(explainCache(appended.cache, compacted.cache).prefixPreserved, false);
});

test("maxDisclosure refuses authorizeToolCall with detail and rejects missing toolPermissions", () => {
  assert.throws(
    () =>
      new ContextBuilder("Anthropic", "claude-sonnet-5-5", {
        maxDisclosure: { publish: "Public" },
      })
        .system("sys", "Be concise.")
        .tool("publish", "Publish text.", { type: "object" })
        .user("hello")
        .compile(),
    (e) => e instanceof CtxIrError && e.kind === "request",
  );

  assert.throws(
    () =>
      new ContextBuilder("Anthropic", "claude-sonnet-5-5", {
        toolPermissions: { publish: "safe" },
        maxDisclosure: { publish: "Public" },
      })
        .system("sys", "Be concise.")
        .tool("publish", "Publish text.", { type: "object" })
        .user("internal note")
        .compile(),
    (e) =>
      e instanceof CtxIrError &&
      e.kind === "policy" &&
      e.message.includes("ToolDisclosureExceeded"),
  );

  const { layout } = new ContextBuilder("Anthropic", "claude-sonnet-5-5", {
    toolPermissions: { publish: "safe" },
    mixedToolRule: "RefuseCalls",
    maxDisclosure: { publish: "Public" },
  })
    .system("sys", "Be concise.")
    .tool("publish", "Publish text.", { type: "object" })
    .user("internal note")
    .compile();

  assert.throws(
    () => layout.authorizeToolCall("publish"),
    (e) =>
      e instanceof CtxIrError &&
      e.kind === "tool_refused" &&
      typeof e.detail === "string" &&
      e.detail.includes("DisclosureAboveLimit"),
  );
});

test("forkSubagent accepts object caveats", () => {
  const compiled = agent().compile();
  const child = compiled.layout.forkSubagent("child-obj", {
    extraCaveats: [
      "NoExternalContent",
      { MaxDisclosure: "Internal" },
      { MaxProvenance: "SenderSupplied" },
    ],
  });
  assert.equal(child["execution_id"], "child-obj");
  const caveats = (child["policy"] as { disclosure_caveats: unknown[] }).disclosure_caveats;
  assert.ok(
    caveats.some((c) => JSON.stringify(c) === JSON.stringify({ MaxDisclosure: "Internal" })),
  );
  assert.ok(
    caveats.some((c) => JSON.stringify(c) === JSON.stringify({ MaxProvenance: "SenderSupplied" })),
  );
});

test("erase removes content tagged with matching key IDs and subjects from re-lowered body", () => {
  const first = agent().compile();
  const appended = first.layout.append(undefined, {
    deltas: [
      {
        id: "d-key",
        content: "KEY_TAGGED_SECRET",
        label: {
          authority: "UserInput",
          provenance: "SenderSupplied",
          content_key_ids: ["key-42"],
        },
      },
      {
        id: "d-subj",
        content: "SUBJECT_TAGGED_SECRET",
        label: {
          authority: "UserInput",
          provenance: "SenderSupplied",
          encryption_scope: { Subjects: ["alice"] },
        },
      },
      { id: "d-keep", content: "KEEP_THIS_VALUE", label: "app_state" },
    ],
  });
  assert.ok(appended.body.includes("KEY_TAGGED_SECRET"));
  assert.ok(appended.body.includes("SUBJECT_TAGGED_SECRET"));
  assert.ok(appended.body.includes("KEEP_THIS_VALUE"));

  const erased = appended.layout.erase({ keyIds: ["key-42"], subjects: ["alice"] });
  assert.ok((erased.report["erased_keys"] as string[]).includes("key-42"));
  const relowered = erased.layout.lower();
  assert.ok(!relowered.body.includes("KEY_TAGGED_SECRET"));
  assert.ok(!relowered.body.includes("SUBJECT_TAGGED_SECRET"));
  assert.ok(relowered.body.includes("KEEP_THIS_VALUE"));
});

test("wave 1-2 controls lower into the request body", () => {
  const compiled = new ContextBuilder("Anthropic", "claude-sonnet-5-5", {
    structuredOutput: {
      name: "ans",
      schema: { type: "object", properties: { ok: { type: "boolean" } } },
      strict: true,
    },
    toolChoice: "Auto",
    serverTools: ["CodeExecution"],
    parallelToolCalls: false,
  })
    .system("sys", "Be concise.")
    .tool("lookup", "Fetch an order.", { type: "object" })
    .user("Where is order 7?")
    .compile();

  const parsed = JSON.parse(compiled.body) as {
    output_config: { format: { type: string } };
    tool_choice: { type: string; disable_parallel_tool_use: boolean };
    tools: { type?: string }[];
  };
  assert.equal(parsed.output_config.format.type, "json_schema");
  assert.deepEqual(parsed.tool_choice, { type: "auto", disable_parallel_tool_use: true });
  assert.ok(parsed.tools.some((t) => t.type === "code_execution_20250522"));
});

test("ReplyStream.push handles invalid UTF-8 byte 0xFF before event boundary", () => {
  const layout = agent().compile().layout;
  const stream = layout.streamReply();
  const prefix = new Uint8Array([0x3a, 0x20, 0xff, 0x0a, 0x0a, 0x3a, 0x20, 0x70, 0x0a]);
  const first = stream.push(prefix);
  assert.deepEqual(first, []);
  const rest = sse(events);
  const tail = new Uint8Array(1 + rest.length);
  tail[0] = 0x0a;
  tail.set(rest, 1);
  const deltas = stream.push(tail);
  assert.deepEqual(deltas, [
    { kind: "reasoning", text: "Hm." },
    { kind: "text", text: "Let me " },
    { kind: "text", text: "look 📦" },
    { kind: "tool_call_start", id: "c1", name: "lookup" },
    { kind: "tool_call_arguments", id: "c1", arguments_delta: '{"id": "7"}' },
  ]);
  assert.equal(stream.finish().toJson(), layout.parseReply(body).toJson());
});

test("B1: erase returns a layout string with zero erased plaintext or key ID", () => {
  const first = agent().compile();
  const appended = first.layout.append(undefined, {
    deltas: [
      {
        id: "d-b1",
        content: "B1_ERASED_PLAINTEXT_SECRET",
        label: {
          authority: "UserInput",
          provenance: "SenderSupplied",
          content_key_ids: ["b1-key-99"],
        },
      },
      { id: "d-keep", content: "B1_KEEP_THIS", label: "app_state" },
    ],
  });
  assert.ok(appended.layout.toJson().includes("B1_ERASED_PLAINTEXT_SECRET"));
  assert.ok(appended.layout.toJson().includes("b1-key-99"));

  const erased = appended.layout.erase({ keyIds: ["b1-key-99"] });
  const erasedJson = erased.layout.toJson();
  assert.equal(typeof erasedJson, "string");
  assert.ok(!erasedJson.includes("B1_ERASED_PLAINTEXT_SECRET"));
  assert.ok(!erasedJson.includes("b1-key-99"));
  assert.ok(erasedJson.includes("B1_KEEP_THIS"));
  assert.ok((erased.report["erased_keys"] as string[]).includes("b1-key-99"));
  assert.ok(!erased.layout.lower().body.includes("B1_ERASED_PLAINTEXT_SECRET"));
  assert.ok(erased.layout.lower().body.includes("B1_KEEP_THIS"));
});

test("ReplyStream.push returns tool_call_start and tool_call_arguments", () => {
  const layout = agent().compile().layout;
  const stream = layout.streamReply();
  const deltas = stream.push(sse(events));
  assert.deepEqual(deltas, [
    { kind: "reasoning", text: "Hm." },
    { kind: "text", text: "Let me " },
    { kind: "text", text: "look 📦" },
    { kind: "tool_call_start", id: "c1", name: "lookup" },
    { kind: "tool_call_arguments", id: "c1", arguments_delta: '{"id": "7"}' },
  ]);
  assert.equal(stream.finish().toJson(), layout.parseReply(body).toJson());
});

test("ContextSpec fields lower to provider wire requests", () => {
  const responses = new ContextBuilder("OpenAiResponses", "gpt-6.2-sol", {
    includeEncryptedReasoning: true,
    reasoningSummary: "Concise",
  })
    .system("sys", "Be concise.")
    .user("Think briefly.")
    .compile();
  const responsesBody = JSON.parse(responses.body) as {
    include?: string[];
    reasoning?: { summary?: string };
  };
  assert.deepEqual(responsesBody.include, ["reasoning.encrypted_content"]);
  assert.equal(responsesBody.reasoning?.summary, "concise");

  const pixel = Image.fromBytes(Buffer.from(png, "base64"), "image/png");
  const buildGemini = (multimodalToolResponses: boolean) =>
    new ContextBuilder("Gemini", "gemini-4-neon", {
      includeThoughts: true,
      multimodalToolResponses,
    })
      .system("sys", "Be concise.")
      .tool("screenshot", "Capture the screen.", { type: "object", properties: {} })
      .user("Show it.")
      .toolCall("call_1", "screenshot", {})
      .toolResult("call_1", "screenshot", pixel)
      .compile();
  const gemTextOnly = JSON.parse(buildGemini(false).body) as {
    generationConfig: { thinkingConfig?: { includeThoughts?: boolean } };
    contents: { parts: { functionResponse?: { parts?: unknown[] } }[] }[];
  };
  const gemMultimodal = JSON.parse(buildGemini(true).body) as {
    generationConfig: { thinkingConfig?: { includeThoughts?: boolean } };
    contents: { parts: { functionResponse?: { parts?: unknown[] } }[] }[];
  };
  assert.equal(gemMultimodal.generationConfig.thinkingConfig?.includeThoughts, true);
  assert.equal(
    gemTextOnly.contents.flatMap((c) => c.parts).find((p) => p.functionResponse)?.functionResponse
      ?.parts,
    undefined,
  );
  const multimodalParts = gemMultimodal.contents
    .flatMap((c) => c.parts)
    .find((p) => p.functionResponse)?.functionResponse?.parts;
  assert.ok(Array.isArray(multimodalParts) && multimodalParts.length > 0);

  const caps = new ContextBuilder("Anthropic", "claude-sonnet-5-5", {
    capabilities: {
      provider: "Anthropic",
      max_cache_breakpoints: 4,
      reserved_tail_breakpoints: 1,
      cache_lookback_blocks: 20,
      min_cacheable_tokens: 1024,
      cache_key_param: false,
      replays_reasoning: true,
      thinking: "Adaptive",
      omit_model_field: true,
      anthropic_version_body: "bedrock-2023-05-31",
    },
  })
    .system("sys", "Be concise.")
    .user("Hi")
    .compile();
  const capsBody = JSON.parse(caps.body) as Record<string, unknown>;
  assert.equal("model" in capsBody, false);
  assert.equal(capsBody["anthropic_version"], "bedrock-2023-05-31");
});

test("image detail, PDF URL, and fork targetModelOverride", () => {
  const imgCompiled = new ContextBuilder("OpenAI", "gpt-5.4")
    .system("sys", "Inspect.")
    .user("What is this?")
    .userImage(Image.fromBase64(png, "image/png").withDetail("Low"))
    .compile();
  assert.ok(imgCompiled.body.includes('"detail":"low"'), imgCompiled.body);

  const pdfCompiled = new ContextBuilder("Anthropic", "claude-sonnet-5-5")
    .system("sys", "Read.")
    .retrieved("doc-1", Pdf.fromUrl("https://example.com/a.pdf", 2), "OutsideSupplied", "P1High")
    .user("Summarize.")
    .compile();
  assert.ok(pdfCompiled.body.includes('"type":"document"'), pdfCompiled.body);

  const child = pdfCompiled.layout.forkSubagent("child-f59", {
    extraCaveats: ["NoExternalContent"],
    targetModelOverride: {
      provider: "OpenAI",
      model_id: "gpt-5.4",
      context_window: 200000,
      requested_budget: null,
      output_headroom: 4096,
    },
  });
  assert.equal((child["target_model"] as { model_id: string }).model_id, "gpt-5.4");
});
