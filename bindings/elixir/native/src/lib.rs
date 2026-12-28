//! Native module behind the `ctx_ir` Elixir package. The API lives in `lib/ctx_ir.ex`; this
//! only passes JSON through.

/// Runs one JSON request and returns `{:ok, json}` or `{:error, {kind, message, detail}}`. A
/// large context can take longer than the millisecond a normal scheduler allows.
#[rustler::nif(schedule = "DirtyCpu")]
fn handle(request: &str) -> Result<String, (String, String, Option<String>)> {
    ctx_ir_bindings_core::handle(request).map_err(|e| (e.kind.to_string(), e.message, e.detail))
}

rustler::init!("Elixir.CtxIr.Native");
