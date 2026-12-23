/**
 * The ctx-ir API. Nothing here does I/O. Labels, limits and checks all come from the Rust
 * library; names such as `"ExternalWeb"` are the ones it uses, so its docs and receipts
 * read the same way.
 */

import { call } from "./core.js";

export { CtxIrError, type ErrorKind } from "./core.js";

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
    let binary = "";
    for (let i = 0; i < data.length; i += 0x8000) {
      binary += String.fromCharCode(...data.subarray(i, i + 0x8000));
    }
    return Image.fromBase64(btoa(binary), mimeType);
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
}

/** A string, an `Image`, or any JSON value. */
export type Content = unknown;

function contentSpec(content: Content): object {
  if (typeof content === "string") return { text: content };
  if (content instanceof Image) return { image: content.spec };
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

type ToolLabels = Record<string, Label>;

/** Conversation history in order. A new turn starts at each `user` call. */
export class Turn {
  /** @internal */
  readonly history: object[] = [];

  private add(op: string, fields: object): this {
    this.history.push({ op, ...fields });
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
  contextProfile?: "standard" | "two_segment" | Record<string, unknown>;
  temperature?: number;
  topP?: number;
  stopSequences?: readonly string[];
  extraParams?: Record<string, unknown>;
}

/** Everything that could go into a request. */
export class ContextBuilder extends Turn {
  private readonly units: object[] = [];
  private readonly settings: object;

  constructor(provider: Provider, model: string, settings: Settings = {}) {
    super();
    // Settings are single words or camelCase; the Rust side refuses any it does not know.
    const snakeCase = Object.entries(settings).map(([key, value]) => [
      key.replace(/[A-Z]/g, (c) => `_${c.toLowerCase()}`),
      value,
    ]);
    this.settings = { ...Object.fromEntries(snakeCase), provider, model };
  }

  private unit(op: string, fields: object): this {
    this.units.push({ op, ...fields });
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
  tool(name: string, description: string, inputSchema: object): this {
    return this.unit("tool", { name, description, input_schema: inputSchema });
  }

  /** Memory your application wrote. Dropped by priority when the budget is tight. */
  memory(id: string, content: Content, priority: Priority = "P2Normal"): this {
    return this.unit("memory", { id, content: contentSpec(content), priority });
  }

  /** Search results, pages or documents. Use `"ExternalWeb"` for anything from the web. */
  retrieved(
    id: string,
    content: Content,
    provenance: Provenance,
    priority: Priority = "P2Normal",
  ): this {
    return this.unit("retrieved", { id, content: contentSpec(content), provenance, priority });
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
    if (turn instanceof ContextBuilder) {
      throw new TypeError("append takes a Turn, not a ContextBuilder");
    }
    return this.#next("append", {
      ops: turn?.history,
      deltas: options.deltas?.map((d) => ({ ...d, content: contentSpec(d.content) })),
    });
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

  #next(name: string, args: object): Compiled {
    return toCompiled(call(name, { layout: this.#json, ...args }));
  }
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
