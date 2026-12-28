//! Native module behind the `ctx_ir` Python package. The API lives in
//! `python/ctx_ir/__init__.py`; this only passes JSON through.

use pyo3::prelude::*;

/// Runs one JSON request. Raises `CtxIrError(kind, message, detail)`.
#[pyfunction]
fn handle(py: Python<'_>, request: &str) -> PyResult<String> {
    match py.detach(|| ctx_ir_bindings_core::handle(request)) {
        Ok(response) => Ok(response),
        Err(e) => {
            let shortfall = e
                .budget_shortfall
                .map(|s| (s.required_tokens, s.usable_budget));
            let error = py
                .import("ctx_ir._errors")?
                .getattr("CtxIrError")?
                .call1((e.kind, e.message, e.detail, shortfall))?;
            Err(PyErr::from_value(error))
        }
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(handle, m)?)
}
