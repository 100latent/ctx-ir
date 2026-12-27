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
    let empty = serde_json::Value::Array(Vec::new());
    let _ = import_anthropic_messages(&val, None, &labels);
    let _ = import_anthropic_messages(&val, Some(&val), &labels);
    let _ = import_anthropic_messages(&empty, Some(&val), &labels);
    let _ = import_openai_chat(&val, &labels);
    let _ = import_openai_responses(&val, None, &labels);
    let _ = import_openai_responses(&val, Some(&val), &labels);
    let _ = import_openai_responses(&empty, Some(&val), &labels);
    let _ = import_gemini_contents(&val, None, &labels);
    let _ = import_gemini_contents(&val, Some(&val), &labels);
    let _ = import_gemini_contents(&empty, Some(&val), &labels);
    if val.is_object() {
        let msgs = val.get("messages").unwrap_or(&empty);
        let _ = import_anthropic_messages(msgs, val.get("system"), &labels);
        let _ = import_openai_chat(msgs, &labels);
        let input = val.get("input").unwrap_or(&empty);
        let _ = import_openai_responses(input, val.get("instructions"), &labels);
        let contents = val.get("contents").unwrap_or(&empty);
        let _ = import_gemini_contents(contents, val.get("systemInstruction"), &labels);
    }
});
