/**
 * The ctx-ir API. Nothing here does I/O. Labels, limits and checks all come from the Rust
 * library; names such as `"ExternalWeb"` are the ones it uses, so its docs and receipts
 * read the same way.
 */

import { call, refuseNonFinite } from "./core.js";

export { CtxIrError, type BudgetShortfall, type ErrorKind } from "./core.js";

export type Provider = "Anthropic" | "OpenAI" | "OpenAiResponses" | "Gemini";
export type Priority = "P0Critical" | "P1High" | "P2Normal" | "P3Low";
export type Provenance =
  | "TrustedDeterministic"
  | "SenderSupplied"
  | "ToolSupplied"
  | "OutsideSupplied"
  | "ExternalWeb";
export type Disclosure = "Public" | "Internal" | "TenantRestricted" | "Confidential" | "Secret";
export type FactStatus = "Verified" | "Disputed" | "Provisional";
export type ImageMime = "image/png" | "image/jpeg" | "image/gif" | "image/webp";
export type ImageDetail = "Auto" | "Low" | "High";
export type AudioMime =
  | "audio/wav"
  | "audio/mpeg"
  | "audio/mp3"
  | "audio/ogg"
  | "audio/flac"
  | "audio/mp4"
  | "audio/webm";

/**
 * Where content came from: a preset, or fields of the Rust `SecurityLabel`. Both forms are
 * `Internal` unless the object sets `disclosure`.
 */
export type Label =
  | "external_web"
  | "outside_supplied"
  | "tool_output"
  | "user_input"
  | "app_state"
  | { authority: string; provenance: Provenance; disclosure?: Disclosure; [field: string]: unknown };

/**
 * `"safe"` tools may act on anything, web content included. `"risky"` tools may not act on
 * vendor or web content. A provenance is the most tainted content the tool may act on.
 */
export type ToolLimit = "safe" | "risky" | Provenance;

/** An image. Build one with `Image.fromBytes`, `Image.fromBase64` or `Image.fromUrl`. */
export class Image {
  /** @internal */
  readonly spec: object;

  private constructor(spec: object) {
    this.spec = spec;
  }

  /** An image from its raw bytes. The format is checked when the context compiles. */
  static fromBytes(data: Uint8Array, mimeType: ImageMime): Image {
    return Image.fromBase64(encodeBase64(data), mimeType);
  }

  /** An image from base64 text, without a `data:` prefix. */
  static fromBase64(data: string, mimeType: ImageMime): Image {
    return new Image({ base64: { mime_type: mimeType, data } });
  }

  /**
   * An `https://` image the provider fetches. Gemini needs `mimeType`, and `dimensions`
   * lowers the token estimate from the worst case.
   */
  static fromUrl(
    url: string,
    options: { mimeType?: ImageMime; dimensions?: [width: number, height: number] } = {},
  ): Image {
    return new Image({
      url: { url, mime_type: options.mimeType, dimensions: options.dimensions },
    });
  }

  /** Returns a copy of this image with the given provider detail tier. */
  withDetail(detail: ImageDetail): Image {
    const out: Record<string, Record<string, unknown>> = {};
    for (const [kind, inner] of Object.entries(
      this.spec as Record<string, Record<string, unknown>>,
    )) {
      out[kind] = { ...inner, detail };
    }
    return new Image(out);
  }
}

function encodeBase64(data: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < data.length; i += 0x8000) {
    binary += String.fromCharCode(...data.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

/** A PDF document. Build one with `Pdf.fromBytes`, `Pdf.fromBase64` or `Pdf.fromUrl`. */
export class Pdf {
  /** @internal */
  readonly spec: object;

  private constructor(spec: object) {
    this.spec = spec;
  }

  /** A PDF document from raw bytes. The `%PDF-` signature is checked when compiling. */
  static fromBytes(data: Uint8Array, pageCount?: number): Pdf {
    return Pdf.fromBase64(encodeBase64(data), pageCount);
  }

  /** A PDF document from base64 text, without a `data:` prefix. */
  static fromBase64(data: string, pageCount?: number): Pdf {
    const inner: Record<string, unknown> = { data };
    if (pageCount !== undefined) inner.page_count = pageCount;
    return new Pdf({ base64: inner });
  }

  /** An `https://` PDF document the provider fetches. */
  static fromUrl(url: string, pageCount?: number): Pdf {
    const inner: Record<string, unknown> = { url };
    if (pageCount !== undefined) inner.page_count = pageCount;
    return new Pdf({ url: inner });
  }
}

/** An audio clip. Build one with `Audio.fromBytes` or `Audio.fromBase64`. */
export class Audio {
  /** @internal */
  readonly spec: object;

  private constructor(spec: object) {
    this.spec = spec;
  }

  /** An audio clip from raw bytes. Container magic bytes are checked when compiling. */
  static fromBytes(data: Uint8Array, mimeType: AudioMime): Audio {
    return Audio.fromBase64(encodeBase64(data), mimeType);
  }

  /** An audio clip from base64 text, without a `data:` prefix. */
  static fromBase64(data: string, mimeType: AudioMime): Audio {
    return new Audio({ base64: { mime_type: mimeType, data } });
  }
}

/** A string, an `Image`, a `Pdf`, an `Audio`, or any JSON value. */
export type Content = unknown;

function contentSpec(content: Content): object {
  if (typeof content === "string") return { text: content };
  if (content instanceof Image) return { image: content.spec };
  if (content instanceof Pdf) return { pdf: content.spec };
  if (content instanceof Audio) return { audio: content.spec };
  return { json: content };
}

/** A verified fact to keep when compacting history. */
export interface Fact {
  id: string;
  statement: string;
  /** Default: `"Verified"`. */
  status?: FactStatus;
}

/** A state change to add after the history, such as a new balance. */
export interface Delta {
  id: string;
  content: Content;
  label: Label;
}

/** The result of running one `ToolCall`. */
export interface ToolOutput {
  callId: string;
  content: Content;
  isError?: boolean;
  /**
   * What the tool returns; `"tool_output"` by default. Use `"external_web"` for text an
   * outsider controls. The reply's own label is always added to it.
   */
  label?: Label;
  /** The version of each source the tool read, such as `{ "README.md": "sha-1" }`. */
  sources?: Readonly<Record<string, string>>;
}

/**
 * Which version of which source each item was read from, and what was derived from what. An
 * item goes stale when its source changes or an item it was derived from does.
 *
 * Items are named by unit ID, delta ID, or an ID from `Compiled.partIds`. Versions are any
 * strings that change when the source does, such as a hash or an ETag.
 */
export class Lineage {
  /** @internal */
  readonly ops: object[] = [];

  private add(op: string, fields: object): this {
    this.ops.push({ op, ...fields });
    return this;
  }

  /** `item` was read from `source` at `version`. */
  read(item: string, source: string, version: string): this {
    return this.add("read", { item, source, version });
  }

  /** `item` was derived from `parents`. */
  derived(item: string, ...parents: string[]): this {
    return this.add("derived", { item, parents });
  }

  /** The version `source` has now. A source never mentioned counts as unchanged. */
  current(source: string, version: string): this {
    return this.add("current", { source, version });
  }

  /** `source` no longer exists. */
  removed(source: string): this {
    return this.add("removed", { source });
  }

  /** `item` is out of date for some other reason. */
  invalidate(item: string): this {
    return this.add("invalidate", { item });
  }

  /**
   * `"Drop"` (the default) removes stale items. `"Flag"` keeps them and tells the model that
   * they are out of date, which also keeps the prompt cache.
   */
  onStale(action: "Drop" | "Flag"): this {
    return this.add("on_stale", { action });
  }
}

type ToolLabels = Record<string, Label>;

/** Conversation history in order. A new turn starts at each `user` call. */
export class Turn {
  /** @internal */
  readonly history: object[] = [];
  /** @internal The list that holds the item just added. */
  protected last: object[] = this.history;

  private add(op: string, fields: object): this {
    this.history.push({ op, ...fields });
    this.last = this.history;
    return this;
  }

  /** The item just added was read from `source` at `version`. See `Lineage`. */
  readFrom(source: string, version: string): this {
    this.last.push({ op: "read_from", source, version });
    return this;
  }

  /** The item just added was derived from the items with these IDs. */
  derivedFrom(...parents: string[]): this {
    this.last.push({ op: "derived_from", parents });
    return this;
  }

  /** What the user typed. */
  user(text: string, options: { label?: Label } = {}): this {
    return this.add("user", { text, label: options.label });
  }

  /** An image from the user, joined to the user text just before it. */
  userImage(image: Image, options: { label?: Label } = {}): this {
    return this.add("user_image", { image: image.spec, label: options.label });
  }

  /** Labels the model output added after this. See `Layout.replyLabel`. */
  assistantLabel(label: Label): this {
    return this.add("assistant_label", { label });
  }

  /** Earlier model output. */
  assistant(text: string): this {
    return this.add("assistant", { text });
  }

  /** A tool call the model made. `args` is the parsed object, not JSON text. */
  toolCall(callId: string, toolName: string, args: object): this {
    return this.add("tool_call", { call_id: callId, tool_name: toolName, arguments: args });
  }

  /**
   * The answer to a tool call. Pass `label: "external_web"` for tools that return text an
   * outsider controls, so that it is redacted when it has to be.
   */
  toolResult(
    callId: string,
    toolName: string,
    content: Content,
    options: { isError?: boolean; label?: Label } = {},
  ): this {
    return this.add("tool_result", {
      call_id: callId,
      tool_name: toolName,
      content: contentSpec(content),
      is_error: options.isError,
      label: options.label,
    });
  }

  /** Signed model reasoning, replayed unchanged to the provider it came from. */
  reasoning(
    origin: Provider,
    text: string,
    options: { signature?: string; redacted?: boolean } = {},
  ): this {
    return this.add("reasoning", { origin, text, ...options });
  }

  /** Imports an Anthropic Messages list. `toolLabels` labels results by tool name. */
  anthropicMessages(
    messages: readonly object[],
    options: { system?: string | readonly object[]; toolLabels?: ToolLabels } = {},
  ): this {
    return this.add("anthropic_messages", {
      messages,
      system: options.system,
      tool_labels: options.toolLabels,
    });
  }

  /** Imports an OpenAI Chat Completions list. `toolLabels` labels results by tool name. */
  openaiMessages(messages: readonly object[], options: { toolLabels?: ToolLabels } = {}): this {
    return this.add("openai_messages", { messages, tool_labels: options.toolLabels });
  }

  /** Imports an OpenAI Responses API item list. `toolLabels` labels results by tool name. */
  openaiResponsesMessages(
    items: readonly object[],
    options: { instructions?: string; toolLabels?: ToolLabels } = {},
  ): this {
    return this.add("openai_responses_messages", {
      items,
      instructions: options.instructions,
      tool_labels: options.toolLabels,
    });
  }

  /** Imports a Gemini `contents` list. `toolLabels` labels results by tool name. */
  geminiContents(
    contents: readonly object[],
    options: { systemInstruction?: string | object; toolLabels?: ToolLabels } = {},
  ): this {
    return this.add("gemini_contents", {
      contents,
      system_instruction: options.systemInstruction,
      tool_labels: options.toolLabels,
    });
  }
}

export type Reasoning =
  | "ProviderDefault"
  | "Off"
  | "Minimal"
  | "Low"
  | "Medium"
  | "High"
  | "XHigh"
  | "Max";

/** Request settings. Any left out use the Rust defaults. */
export interface Settings {
  tenant?: string;
  execution?: string;
  stateRevision?: number;
  contextWindow?: number;
  budget?: number;
  maxOutputTokens?: number;
  /** A level or a token budget. Its room is reserved on top of `maxOutputTokens`. */
  reasoning?: Reasoning | number;
  /**
   * Redacts web content. Set it for any run that can spend money, send messages or change
   * data.
   */
  irreversibleActions?: boolean;
  /** Other fields of the Rust `AttemptPolicy`. A field it does not have is an error. */
  policy?: Record<string, unknown>;
  /** A limit for every tool the request offers. */
  toolPermissions?: Readonly<Record<string, ToolLimit>>;
  /**
   * What gives when the request mixes content with tools that may not act on it.
   * `"RedactContent"` (the default) redacts the content. `"RefuseCalls"` keeps it, and works
   * only if you ask `Layout.authorizeToolCall` before you run every tool call.
   */
  mixedToolRule?: "RedactContent" | "RefuseCalls";
  /**
   * Sensitivity of everything added without a label (`Internal` by default), here and in
   * later turns. Imported messages keep `Internal`.
   */
  disclosure?: Disclosure;
  /** Use `"System"` for OpenAI-compatible servers that run open models. */
  instructionRole?: "Developer" | "System";
  /** Sent as the user message when there is no conversation. */
  openingTurn?: string;
  contextProfile?: "standard" | "two_segment" | "mcp_stable" | Record<string, unknown>;
  temperature?: number;
  topP?: number;
  stopSequences?: readonly string[];
  extraParams?: Record<string, unknown>;
  structuredOutput?: Record<string, unknown>;
  toolChoice?: string | Record<string, unknown>;
  parallelToolCalls?: boolean;
  includeEncryptedReasoning?: boolean;
  reasoningSummary?: "Auto" | "Concise" | "Detailed";
  includeThoughts?: boolean;
  multimodalToolResponses?: boolean;
  /** Portable streaming toggle (ignored in body on Gemini; use `:streamGenerateContent?alt=sse`). */
  stream?: boolean;
  capabilities?: Record<string, unknown>;
  serverTools?: readonly (string | Record<string, unknown>)[];
  maxDisclosure?: Readonly<Record<string, Disclosure>>;
  /** Which source versions are current, and what to do with stale items. */
  lineage?: Lineage;
}

/** Everything that could go into a request. */
export class ContextBuilder extends Turn {
  private readonly units: object[] = [];
  private readonly settings: object;

  constructor(provider: Provider, model: string, { lineage, ...settings }: Settings = {}) {
    super();
    // Settings are single words or camelCase; the Rust side refuses any it does not know.
    const snakeCase = Object.entries(settings).map(([key, value]) => [
      key.replace(/[A-Z]/g, (c) => `_${c.toLowerCase()}`),
      value,
    ]);
    this.settings = { ...Object.fromEntries(snakeCase), provider, model, lineage: lineage?.ops };
  }

  private unit(op: string, fields: object): this {
    this.units.push({ op, ...fields });
    this.last = this.units;
    return this;
  }

  /** Your own system prompt. */
  system(id: string, text: string): this {
    return this.unit("system", { id, text });
  }

  /** Tenant or organization rules. */
  orgPolicy(id: string, text: string): this {
    return this.unit("org_policy", { id, text });
  }

  /** Instructions for the role the agent plays. */
  playbook(id: string, text: string): this {
    return this.unit("playbook", { id, text });
  }

  /** A fact your application has checked. */
  fact(id: string, statement: string, status: FactStatus = "Verified"): this {
    return this.unit("fact", { id, statement, status });
  }

  /** A tool definition, with a JSON Schema for its input. */
  tool(
    name: string,
    description: string,
    inputSchema: object,
    options: { strict?: boolean } = {},
  ): this {
    const fields: Record<string, unknown> = { name, description, input_schema: inputSchema };
    if (options.strict) fields["strict"] = true;
    return this.unit("tool", fields);
  }

  /** Memory your application wrote. Dropped by priority when the budget is tight. */
  memory(
    id: string,
    content: Content,
    priority: Priority = "P2Normal",
    options: { label?: Label } = {},
  ): this {
    const fields: Record<string, unknown> = { id, content: contentSpec(content), priority };
    if (options.label !== undefined) fields["label"] = options.label;
    return this.unit("memory", fields);
  }

  /** Search results, pages or documents. Use `"ExternalWeb"` for anything from the web. */
  retrieved(
    id: string,
    content: Content,
    provenance: Provenance,
    priority: Priority = "P2Normal",
    options: { label?: Label } = {},
  ): this {
    const fields: Record<string, unknown> = {
      id,
      content: contentSpec(content),
      provenance,
      priority,
    };
    if (options.label !== undefined) fields["label"] = options.label;
    return this.unit("retrieved", fields);
  }

  /**
   * Compiles the request. `tokenScale` corrects the token estimate, in thousandths; see
   * `calibrationPermille`. The layout keeps using it.
   */
  compile(options: { tokenScale?: number } = {}): Compiled {
    const context = { ...this.settings, units: this.units, history: this.history };
    return toCompiled(call("compile", { context, token_scale: options.tokenScale }));
  }
}

function turnOps(turn?: Turn): object[] | undefined {
  if (turn instanceof ContextBuilder) {
    throw new TypeError("pass a Turn, not a ContextBuilder");
  }
  return turn?.history;
}

function deltaSpecs(deltas?: readonly Delta[]): object[] | undefined {
  return deltas?.map((d) => ({ ...d, content: contentSpec(d.content) }));
}

/** A tool call the model made. Nothing has checked it: see `Layout.authorizeToolCall`. */
export interface ToolCall {
  callId: string;
  toolName: string;
  /** Integers above 2^53 are rounded here, but go back to the model exactly. */
  arguments: unknown;
}

/** Tokens billed, with every provider's fields mapped to the same meaning. */
export interface Usage {
  /** The whole prompt, cached or not. */
  inputTokens: number;
  /** The part of `inputTokens` read from the cache. */
  cachedInputTokens: number;
  /** The part of `inputTokens` written to the cache, where it is reported. */
  cacheWriteTokens: number;
  /** Everything generated, reasoning included. */
  outputTokens: number;
  /** The part of `outputTokens` spent on reasoning, where it is reported. */
  reasoningTokens: number;
}

export type StopReason =
  | "EndTurn"
  | "ToolUse"
  | "StopSequence"
  | "MaxTokens"
  | "ContextWindowExceeded"
  | "Refusal"
  | "Other";

interface WireReply {
  id: string | null;
  model: string | null;
  text: string;
  reasoning: string;
  tool_calls: { call_id: string; tool_name: string; arguments: unknown }[];
  stop_reason: StopReason;
  other_stop_reason: string | null;
  usage: Record<string, number> | null;
  discarded_tool_calls: number;
  label: Label;
  citations?: Record<string, unknown>[];
  server_tool_exchanges?: Record<string, unknown>[];
  reply: string;
}

/** A model's reply. Store it with `toJson`, for example while its tools run. */
export class Reply {
  readonly text: string;
  /** Readable reasoning to show, where the provider returns any. */
  readonly reasoning: string;
  readonly toolCalls: readonly ToolCall[];
  /** Why the model stopped. More reasons can be added. */
  readonly stopReason: StopReason;
  /** The provider's own word, when `stopReason` is `"Other"`. */
  readonly otherStopReason: string | null;
  readonly usage: Usage | null;
  /** Calls left out because the reply was cut short or refused. They must not run. */
  readonly discardedToolCalls: number;
  /** How tainted the reply is, for moving it into another request. */
  readonly label: Label;
  readonly citations: readonly Record<string, unknown>[];
  readonly serverToolExchanges: readonly Record<string, unknown>[];
  readonly id: string | null;
  readonly model: string | null;
  readonly #json: string;

  /** @internal */
  constructor(wire: WireReply) {
    this.text = wire.text;
    this.reasoning = wire.reasoning;
    this.toolCalls = wire.tool_calls.map((c) => ({
      callId: c.call_id,
      toolName: c.tool_name,
      arguments: c.arguments,
    }));
    this.stopReason = wire.stop_reason;
    this.otherStopReason = wire.other_stop_reason;
    this.usage = wire.usage && {
      inputTokens: wire.usage["input_tokens"]!,
      cachedInputTokens: wire.usage["cached_input_tokens"]!,
      cacheWriteTokens: wire.usage["cache_write_tokens"]!,
      outputTokens: wire.usage["output_tokens"]!,
      reasoningTokens: wire.usage["reasoning_tokens"]!,
    };
    this.discardedToolCalls = wire.discarded_tool_calls;
    this.label = wire.label;
    this.citations = wire.citations ?? [];
    this.serverToolExchanges = wire.server_tool_exchanges ?? [];
    this.id = wire.id;
    this.model = wire.model;
    this.#json = wire.reply;
  }

  /** The reply as JSON text. Keep it where only you can write. */
  toJson(): string {
    return this.#json;
  }

  /** A reply from `toJson`. */
  static fromJson(json: string): Reply {
    return new Reply(call("load_reply", { reply: json }));
  }
}

/** Text, reasoning, or tool-call progress to show while a reply is still arriving. */
export type StreamDelta =
  | { kind: "text" | "reasoning"; text: string }
  | { kind: "tool_call_start"; id: string; name: string }
  | { kind: "tool_call_arguments"; id: string; arguments_delta: string };

interface WireToolDelta {
  kind: string;
  id?: string;
  name?: string;
  arguments_delta?: string;
}

interface WireDeltasResult {
  deltas: { kind: string; text?: string }[];
  tool_deltas?: WireToolDelta[];
  consumed: number;
}

/**
 * Reads a server-sent event stream. Pass in the bytes as `fetch` yields them, in pieces of any
 * size.
 *
 * Gemini streams events only with `?alt=sse`. OpenAI Chat Completions reports usage only when
 * the request sets `stream_options`: pass
 * `extraParams: { stream_options: { include_usage: true } }`.
 */
export class ReplyStream {
  readonly #layout: string;
  readonly #provider: Provider;
  #received = "";
  /** The end of `#received`, which may not be a whole event yet. */
  #pending = "";
  readonly #decoder = new TextDecoder();

  /** @internal */
  constructor(layout: string) {
    this.#layout = layout;
    this.#provider = call("provider", { layout });
  }

  /** Takes the next bytes and returns the text, reasoning, or tool deltas they completed. */
  push(data: Uint8Array): StreamDelta[] {
    const text = this.#decoder.decode(data, { stream: true });
    this.#received += text;
    this.#pending += text;
    if (!text.includes("\n")) return [];
    const result = call<WireDeltasResult>("stream_deltas", {
      provider: this.#provider,
      data: this.#pending,
    });
    // `consumed` counts bytes of UTF-8, not characters.
    const rest = new TextEncoder().encode(this.#pending).subarray(result.consumed);
    this.#pending = new TextDecoder("utf-8", { ignoreBOM: true }).decode(rest);
    const out: StreamDelta[] = [];
    for (const d of result.deltas) {
      if ((d.kind === "text" || d.kind === "reasoning") && typeof d.text === "string") {
        out.push({ kind: d.kind, text: d.text });
      }
    }
    for (const td of result.tool_deltas ?? []) {
      if (td.kind === "tool_call_start" && typeof td.id === "string" && typeof td.name === "string") {
        out.push({ kind: "tool_call_start", id: td.id, name: td.name });
      } else if (
        td.kind === "tool_call_arguments" &&
        typeof td.id === "string" &&
        typeof td.arguments_delta === "string"
      ) {
        out.push({
          kind: "tool_call_arguments",
          id: td.id,
          arguments_delta: td.arguments_delta,
        });
      }
    }
    return out;
  }

  /** Takes one event that a client library has already decoded. */
  pushEvent(event: object): StreamDelta[] {
    return this.push(
      new TextEncoder().encode(`data: ${JSON.stringify(event, refuseNonFinite)}\n\n`),
    );
  }

  /**
   * Ends the stream. Throws an `incomplete_stream` error when the connection closed too early.
   */
  finish(): Reply {
    const body = this.#received + this.#decoder.decode();
    return new Reply(call("parse_reply", { layout: this.#layout, body, stream: true }));
  }
}

/**
 * A compiled context to continue from. Store it with `toJson`, somewhere only you can
 * write: ctx-ir detects damage, not forgery.
 */
export class Layout {
  readonly #json: string;

  private constructor(json: string) {
    this.#json = json;
  }

  /** The layout as JSON text. Store the text itself; do not parse and re-write it. */
  toJson(): string {
    return this.#json;
  }

  /** A layout from `toJson`. It is checked when it is next used. */
  static fromJson(json: string): Layout {
    return new Layout(json);
  }

  /**
   * This layout with a new token scale, once billing shows the estimate is off. See
   * `calibrationPermille`.
   */
  withTokenScale(tokenScale: number): Layout {
    return new Layout(call("set_token_scale", { layout: this.#json, token_scale: tokenScale }));
  }

  /**
   * Adds turns, then deltas, leaving the cached prefix untouched. Throws a `budget` error
   * when they do not fit; `compact` first.
   */
  append(turn?: Turn, options: { deltas?: readonly Delta[] } = {}): Compiled {
    return this.#next("append", { ops: turnOps(turn), deltas: deltaSpecs(options.deltas) });
  }

  /**
   * Reads the model's reply to this request, as text, UTF-8 bytes, or parsed JSON. Parse it
   * with the layout whose request you sent: that decides how far the reply is trusted.
   */
  parseReply(body: string | Uint8Array | object): Reply {
    const text =
      typeof body === "string"
        ? body
        : body instanceof Uint8Array
          ? new TextDecoder().decode(body)
          : JSON.stringify(body, refuseNonFinite);
    return new Reply(call("parse_reply", { layout: this.#json, body: text }));
  }

  /** Reads the reply to this request while it streams in. */
  streamReply(): ReplyStream {
    return new ReplyStream(this.#json);
  }

  /**
   * Adds the model's reply with the output of every tool it called, then `then` and `deltas`.
   * After a reply with no tool calls, wait for the user's next message and pass it as `then`.
   * `derivedFrom` names the items the reply is based on; it goes stale with them.
   *
   * On a `budget` error, `compact` and append the reply to the result.
   */
  appendReply(
    reply: Reply,
    outputs: readonly ToolOutput[] = [],
    options: {
      then?: Turn;
      deltas?: readonly Delta[];
      derivedFrom?: readonly string[];
    } = {},
  ): Compiled {
    return this.#next("append_reply", {
      reply: reply.toJson(),
      outputs: outputs.map((o) => ({
        call_id: o.callId,
        content: contentSpec(o.content),
        is_error: o.isError,
        label: o.label,
        sources: o.sources,
      })),
      derived_from: options.derivedFrom,
      ops: turnOps(options.then),
      deltas: deltaSpecs(options.deltas),
    });
  }

  /**
   * Records source versions and dependencies, and drops or flags what is out of date now.
   * `Compiled.stale` says what changed. Authorize the tool calls of a reply before you refresh
   * the layout it answers.
   */
  refreshSources(lineage: Lineage): Compiled {
    return this.#next("refresh_sources", { lineage: lineage.ops });
  }

  /**
   * Replaces the oldest `turns` turns with a summary you wrote. The summary inherits the
   * taint of what it replaces. If its author also read anything else, such as dropped
   * content, pass the labels of that as `sources`.
   */
  compact(
    turns: number,
    summaryId: string,
    summary: string,
    options: { facts?: readonly Fact[]; sources?: readonly Label[] } = {},
  ): Compiled {
    return this.#next("compact", {
      turns,
      summary_id: summaryId,
      summary,
      sources: options.sources,
      facts: options.facts?.map((f) => ({ status: "Verified", ...f })),
    });
  }

  /**
   * Throws a `tool_refused` error unless a call to this tool may run. With
   * `mixedToolRule: "RefuseCalls"`, ask before you run every tool call, on the layout whose
   * request the model answered.
   */
  authorizeToolCall(toolName: string): void {
    call("authorize_tool_call", { layout: this.#json, tool: toolName });
  }

  /**
   * The label of the model's reply to this request, which says how tainted the content it
   * read was. For a tool's result, pass the tool's own label too.
   */
  replyLabel(...sources: Label[]): Label {
    return call("reply_label", { layout: this.#json, sources });
  }

  /** The request for this layout again, for example after loading it. */
  lower(): Compiled {
    return this.#next("lower", {});
  }

  /** Reports whether and how far to compact before appending `incomingTokens`. */
  compactionAdvice(
    settings: Record<string, unknown>,
    incomingTokens: number,
  ): Record<string, unknown> {
    const keyMap: Record<string, string> = {
      triggerBp: "trigger_bp",
      targetBp: "target_bp",
      keepRecentTurns: "keep_recent_turns",
      summaryTokens: "summary_tokens",
      minSavingBp: "min_saving_bp",
    };
    const normalized: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(settings)) {
      normalized[keyMap[k] ?? k] = v;
    }
    return call("compaction_advice", {
      layout: this.#json,
      settings: normalized,
      incoming_tokens: incomingTokens,
    });
  }

  /** Monotonically tightens this layout's `AttemptPolicy` and re-renders. */
  tightenPolicy(policy: Record<string, unknown>): Compiled {
    return this.#next("tighten_policy", { policy });
  }

  /** Spawns a privilege-attenuated child L0 input JSON object from this layout. */
  forkSubagent(
    childExecutionId: string,
    options: ForkSubagentOptions = {},
  ): Record<string, unknown> {
    return call("fork_subagent", {
      layout: this.#json,
      child_execution_id: childExecutionId,
      allow_narrowed_tools: options.allowNarrowedTools ?? false,
      allowed_tool_names: options.allowedToolNames ?? [],
      force_irreversible_actions: options.forceIrreversibleActions ?? false,
      force_blind_evaluation: options.forceBlindEvaluation ?? false,
      extra_caveats: options.extraCaveats ?? [],
      handover_units: options.handoverUnits ?? [],
      ...(options.targetModelOverride !== undefined
        ? { target_model_override: options.targetModelOverride }
        : {}),
    });
  }

  /**
   * Forks a privilege-attenuated child session, optionally appends `turn`/`deltas`, and
   * compiles it while preserving this layout's `tokenScale` and `disclosure`.
   */
  forkAndCompile(
    childExecutionId: string,
    options: ForkSubagentOptions & { turn?: Turn; deltas?: readonly Delta[] } = {},
  ): Compiled {
    return this.#next("fork_and_compile", {
      child_execution_id: childExecutionId,
      allow_narrowed_tools: options.allowNarrowedTools ?? false,
      allowed_tool_names: options.allowedToolNames ?? [],
      force_irreversible_actions: options.forceIrreversibleActions ?? false,
      force_blind_evaluation: options.forceBlindEvaluation ?? false,
      extra_caveats: options.extraCaveats ?? [],
      handover_units: options.handoverUnits ?? [],
      ...(options.targetModelOverride !== undefined
        ? { target_model_override: options.targetModelOverride }
        : {}),
      ops: turnOps(options.turn),
      deltas: deltaSpecs(options.deltas),
    });
  }

  /** Lowers a Gemini layout as an explicit `cachedContents` split. */
  geminiCachedSplit(
    cachedContentName: string,
    options: { ttlSeconds?: number } = {},
  ): GeminiCachedSplit {
    const result = call<{
      create_cached_content: string;
      generate_content_suffix: string;
      cached_prefix_digest: string;
      layout: string;
      receipt: Receipt;
    }>("gemini_cached_split", {
      layout: this.#json,
      cached_content_name: cachedContentName,
      ttl_seconds: options.ttlSeconds,
    });
    return {
      createCachedContent: result.create_cached_content,
      generateContentSuffix: result.generate_content_suffix,
      cachedPrefixDigest: result.cached_prefix_digest,
      layout: Layout.fromJson(result.layout),
      receipt: result.receipt,
    };
  }

  /** Estimates the tokens for `turn` using this layout's oracle. */
  measureTurn(turn: Turn): number {
    const result = call<{ tokens: number }>("measure_turn", {
      layout: this.#json,
      ops: turnOps(turn) ?? [],
    });
    return result.tokens;
  }

  /** Transitively erases matching key IDs and subjects from this layout. */
  erase(options: { keyIds?: readonly string[]; subjects?: readonly string[] } = {}): EraseResult {
    const result = call<{ layout: string; report: Record<string, unknown> }>("erase", {
      layout: this.#json,
      key_ids: options.keyIds ?? [],
      subjects: options.subjects ?? [],
    });
    return {
      layout: Layout.fromJson(result.layout),
      report: result.report,
    };
  }

  #next(name: string, args: object): Compiled {
    return toCompiled(call(name, { layout: this.#json, ...args }));
  }
}

export interface ForkSubagentOptions {
  allowNarrowedTools?: boolean;
  allowedToolNames?: readonly string[];
  forceIrreversibleActions?: boolean;
  forceBlindEvaluation?: boolean;
  extraCaveats?: readonly (string | Record<string, unknown>)[];
  handoverUnits?: readonly Record<string, unknown>[];
  targetModelOverride?: Record<string, unknown>;
}

export interface GeminiCachedSplit {
  createCachedContent: string;
  generateContentSuffix: string;
  cachedPrefixDigest: string;
  layout: Layout;
  receipt: Receipt;
}

export interface EraseResult {
  layout: Layout;
  report: Record<string, unknown>;
}

/** A provider request, and what is needed to continue from it. */
export interface Compiled {
  /**
   * The exact request body. Send this string: re-serializing it can break the prompt cache
   * and no longer matches `digest`.
   */
  body: string;
  /** SHA-256 of `body` as UTF-8. */
  digest: string;
  /** Estimated input tokens of the final request. */
  measuredTokens: number;
  /** Keep this to add the next turn. */
  layout: Layout;
  /** Prompt-cache fingerprint, for `explainCache`. */
  cache: CacheFingerprint;
  /**
   * What happened. A full compile returns the Rust `CompilationReceipt`: what was kept,
   * redacted and dropped, and why. Later steps return the shorter `StepReceipt`.
   */
  receipt: Receipt;
  /** IDs of deltas the policy left out. */
  omittedDeltas: string[];
  /** IDs of the history parts this call added, in order, for `Lineage`. */
  partIds: string[];
  /** What this call dropped or flagged as out of date. */
  stale: Stale;
}

/** An item that is out of date. `causes` has the form of the Rust `StaleCause`. */
export interface StaleItem {
  id: string;
  causes: unknown[];
}

/** Items that are out of date, by what was done with them. */
export interface Stale {
  dropped: StaleItem[];
  flagged: StaleItem[];
  /** Flagged earlier, and current again. */
  currentAgain: string[];
}

/** The Rust `CacheFingerprint`. */
export interface CacheFingerprint {
  provider: Provider;
  model_id: string;
  settings_digest: string;
  zone_digests: string[];
  history_digests: string[];
}

/** A receipt; the most used fields are typed. */
export interface Receipt {
  measured_wire_tokens: number;
  whole_request_digest: string;
  policy_digest: string;
  /** Only from a full compile, like the next two. */
  kept_units?: { unit_id: string; zone: string; token_cost: number; redacted: boolean }[];
  omissions?: Record<string, unknown>[];
  kept_turns?: number;
  /** Turns in the request. Only from a later step. */
  turns?: number;
  usable_input_budget?: number;
  budget?: { usable_input_budget: number; total_used: number; [field: string]: unknown };
  cache_plan?: Record<string, unknown>;
  cache_change?: Record<string, unknown> | null;
  attempt_taint?: Label;
  visible_label?: Label | null;
  l0_digest?: string | null;
  [field: string]: unknown;
}

interface WireCompiled {
  body: string;
  digest: string;
  measured_tokens: number;
  layout: string;
  cache: CacheFingerprint;
  receipt: Receipt;
  omitted_deltas: string[];
  part_ids: string[];
  stale: { dropped: StaleItem[]; flagged: StaleItem[]; current_again: string[] };
}

function toCompiled(result: WireCompiled): Compiled {
  return {
    body: result.body,
    digest: result.digest,
    measuredTokens: result.measured_tokens,
    layout: Layout.fromJson(result.layout),
    cache: result.cache,
    receipt: result.receipt,
    omittedDeltas: result.omitted_deltas,
    partIds: result.part_ids,
    stale: {
      dropped: result.stale.dropped,
      flagged: result.stale.flagged,
      currentAgain: result.stale.current_again,
    },
  };
}

export interface CacheExplanation {
  prefixPreserved: boolean;
  summary: string;
  unchangedPrefixZones: number;
  unchangedHistoryEntries: number;
  appendedHistoryEntries: number;
  firstBreak: unknown;
}

/** Says why a prompt cache stopped hitting, given two `Compiled.cache` values. */
export function explainCache(previous: CacheFingerprint, next: CacheFingerprint): CacheExplanation {
  const result = call<Record<string, never>>("explain_cache", { previous, next });
  return {
    prefixPreserved: result["prefix_preserved"]!,
    summary: result["summary"]!,
    unchangedPrefixZones: result["unchanged_prefix_zones"]!,
    unchangedHistoryEntries: result["unchanged_history_entries"]!,
    appendedHistoryEntries: result["appended_history_entries"]!,
    firstBreak: result["first_break"],
  };
}

/**
 * The `tokenScale` that maps `Compiled.measuredTokens` onto the input tokens the provider
 * billed. Use the largest value seen over recent requests.
 */
export function calibrationPermille(estimated: number, actual: number): number {
  return call("calibration_permille", { estimated, actual });
}

/** Compiles a raw `L0ContextInput` JSON object (e.g. returned by `Layout.forkSubagent`). */
export function compileL0(
  input: Record<string, unknown>,
  options: { tokenScale?: number } = {},
): Compiled {
  return toCompiled(call("compile_l0", { input, token_scale: options.tokenScale }));
}

function bytesToBase64(data: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < data.length; i += 0x8000) {
    binary += String.fromCharCode(...data.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

/** Authenticates a layout string using HMAC-SHA256 (HS256). */
export function signLayout(
  layout: Layout,
  key: Uint8Array,
  options: { keyId?: string } = {},
): string {
  const envelope = call<Record<string, unknown>>("sign_layout", {
    layout: layout.toJson(),
    key_b64: bytesToBase64(key),
    key_id: options.keyId,
  });
  return JSON.stringify(envelope);
}

/** Verifies an HMAC-SHA256 signed layout envelope returned by `signLayout`. */
export function verifySignedLayout(envelope: string, key: Uint8Array): Layout {
  const payload = call<string>("verify_signed_layout", {
    envelope,
    key_b64: bytesToBase64(key),
  });
  return Layout.fromJson(payload);
}
