import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import {
  calibrationPermille,
  ContextBuilder,
  CtxIrError,
  explainCache,
  Image,
  Layout,
  type Provider,
  type Settings,
  Turn,
} from "ctx-ir";
import * as web from "ctx-ir/web";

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
