/** Loads the WebAssembly module and passes JSON through it. */

export type ErrorKind =
  | "request"
  | "input"
  | "import"
  | "policy"
  | "budget"
  | "compaction"
  | "state"
  | "lowering"
  | "tool_refused"
  | "stale"
  | "reply"
  | "incomplete_stream"
  | "provider";

/**
 * A context that ctx-ir refused. Branch on `kind`:
 *
 * - `request`: a setting or argument is misspelled or has the wrong type
 * - `input`: the content breaks a rule, such as an unanswered tool call or a bad image
 * - `import`: a provider message list could not be imported
 * - `policy`: the attempt policy refuses content that is required
 * - `budget`: the required content does not fit; compact the history or raise the budget
 * - `compaction`: the compaction is invalid
 * - `state`: a stored layout is damaged, was edited, or comes from an unsupported release
 * - `lowering`: the provider would reject the request
 * - `tool_refused`: the tool call may not run; see `Layout.authorizeToolCall`
 * - `stale`: an instruction, policy or tool was read from a source that has changed; compile
 *   again with the new version
 * - `reply`: the model's reply has a shape or content that ctx-ir does not support, or says
 *   nothing
 * - `incomplete_stream`: the stream ended early; do not keep the reply
 * - `provider`: the provider answered with an error
 */
export interface BudgetShortfall {
  requiredTokens: number;
  usableBudget: number;
}

export class CtxIrError extends Error {
  readonly kind: ErrorKind;
  readonly detail: string | undefined;
  readonly budgetShortfall: BudgetShortfall | undefined;

  constructor(
    kind: ErrorKind,
    message: string,
    detail?: string,
    budgetShortfall?: BudgetShortfall,
  ) {
    super(message);
    this.name = "CtxIrError";
    this.kind = kind;
    this.detail = detail;
    this.budgetShortfall = budgetShortfall;
  }
}

interface Exports {
  memory: WebAssembly.Memory;
  ctx_ir_alloc(length: number): number;
  ctx_ir_free(pointer: number, length: number): void;
  ctx_ir_handle(pointer: number, length: number): bigint;
}

let compiled: WebAssembly.Module | undefined;
let instance: Exports | undefined;

export function setModule(module: WebAssembly.Module): void {
  compiled = module;
  instance = undefined;
}

function exports(): Exports {
  if (!compiled) throw new Error("ctx-ir is not loaded yet: await init() first");
  instance ??= new WebAssembly.Instance(compiled).exports as unknown as Exports;
  return instance;
}

/** JSON.stringify turns NaN and Infinity into null, which would drop a setting silently. */
export function refuseNonFinite(key: string, value: unknown): unknown {
  if (typeof value === "number" && !Number.isFinite(value)) {
    throw new TypeError(`${key} must be a finite number`);
  }
  return value;
}

export function call<T>(name: string, args: object): T {
  const request = new TextEncoder().encode(
    JSON.stringify({ call: name, ...args }, refuseNonFinite),
  );
  const wasm = exports();
  let text: string;
  try {
    // Addresses are unsigned; WebAssembly returns them as signed numbers.
    const input = wasm.ctx_ir_alloc(request.length) >>> 0;
    new Uint8Array(wasm.memory.buffer, input, request.length).set(request);
    const packed = BigInt.asUintN(64, wasm.ctx_ir_handle(input, request.length));
    const pointer = Number(packed >> 32n);
    const length = Number(packed & 0xffff_ffffn);
    text = new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, pointer, length));
    wasm.ctx_ir_free(pointer, length);
  } catch (error) {
    // A trap leaves the instance unusable. It holds no state, so start a new one next time.
    instance = undefined;
    throw error;
  }
  const response = JSON.parse(text) as
    | { ok: T }
    | {
        error: {
          kind: ErrorKind;
          message: string;
          detail?: string;
          budget_shortfall?: { required_tokens: number; usable_budget: number };
        };
      };
  if ("error" in response) {
    const shortfall = response.error.budget_shortfall
      ? {
          requiredTokens: response.error.budget_shortfall.required_tokens,
          usableBudget: response.error.budget_shortfall.usable_budget,
        }
      : undefined;
    throw new CtxIrError(response.error.kind, response.error.message, response.error.detail, shortfall);
  }
  return response.ok;
}
