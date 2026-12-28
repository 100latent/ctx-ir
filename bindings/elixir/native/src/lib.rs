//! Native module behind the `ctx_ir` Elixir package. The API lives in `lib/ctx_ir.ex`; this
//! only passes JSON through.

/// Runs one JSON request and returns `{:ok, json}` or `{:error, error_json}`. A large
/// context can take longer than the millisecond a normal scheduler allows.
#[rustler::nif(schedule = "DirtyCpu")]
fn handle(request: &str) -> Result<String, String> {
    ctx_ir_bindings_core::handle(request).map_err(|e| ctx_ir_bindings_core::error_to_json(&e))
}

rustler::init!("Elixir.CtxIr.Native");
