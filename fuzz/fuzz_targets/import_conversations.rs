#![no_main]

use ctx_ir::import::{
    import_anthropic_messages, import_gemini_contents, import_openai_chat, import_openai_responses,
    ImportLabels,
};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(data) else {
        return;
    };
    let labels = ImportLabels::default();
    let _ = import_anthropic_messages(&val, None, &labels);
    let _ = import_openai_chat(&val, &labels);
    let _ = import_openai_responses(&val, None, &labels);
    let _ = import_gemini_contents(&val, None, &labels);
});
