#![no_main]

use ctx_ir::l0::canonicalize_json_value;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(data) {
        let _ = canonicalize_json_value(&val);
    }
});
