/** Entry point for browsers and edge runtimes, which load the WebAssembly file their own way. */

import { setModule } from "./core.js";

export * from "./api.js";

/**
 * Loads ctx-ir. Await it once before anything else.
 *
 * With no argument it fetches `ctx_ir.wasm` from next to this file. Pass a compiled module
 * (Cloudflare Workers import `@100latent/ctx-ir/ctx_ir.wasm` as one), the bytes, or a response.
 */
export async function init(
  source?: WebAssembly.Module | BufferSource | Response | Promise<Response>,
): Promise<void> {
  const input = await (source ?? fetch(new URL("./ctx_ir.wasm", import.meta.url)));
  if (input instanceof Response) {
    if (!input.ok) throw new Error(`could not load ctx_ir.wasm: HTTP ${input.status}`);
    return setModule(await WebAssembly.compile(await input.arrayBuffer()));
  }
  setModule(
    input instanceof WebAssembly.Module
      ? input
      : await WebAssembly.compile(input as BufferSource),
  );
}
