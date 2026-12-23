/** Entry point for Node.js, Bun and Deno: loads the WebAssembly file from disk. */

import { readFileSync } from "node:fs";
import { setModule } from "./core.js";

setModule(new WebAssembly.Module(readFileSync(new URL("./ctx_ir.wasm", import.meta.url))));

export * from "./api.js";
