#![no_main]

use ctx_ir::stored::{from_json, from_session_json, from_signed_json};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(text) = std::str::from_utf8(data) {
        let _ = from_json(text);
        let _ = from_session_json(text);
        let _ = from_signed_json(text, |_, _| true);
    }
});
