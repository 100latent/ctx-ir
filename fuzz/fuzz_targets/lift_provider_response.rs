#![no_main]

use ctx_ir::builder::ContextBuilder;
use ctx_ir::l0::ProviderTarget;
use ctx_ir::response::{stream_deltas, ResponseContext};
use ctx_ir::{compile_to_l2, FramingAwareOracle};
use libfuzzer_sys::fuzz_target;
use std::sync::OnceLock;

const PROVIDERS: [ProviderTarget; 4] = [
    ProviderTarget::Anthropic,
    ProviderTarget::OpenAI,
    ProviderTarget::OpenAiResponses,
    ProviderTarget::Gemini,
];

fn contexts() -> &'static [ResponseContext; 4] {
    static CTXS: OnceLock<[ResponseContext; 4]> = OnceLock::new();
    CTXS.get_or_init(|| {
        let build = |provider: ProviderTarget, model: &str| {
            let input = ContextBuilder::new(provider, model)
                .tenant("fuzz")
                .execution("fuzz-run")
                .system("sys", "Be concise.")
                .user("hello")
                .build()
                .unwrap();
            let oracle = FramingAwareOracle::for_target(&input.target_model);
            let layout = compile_to_l2(&input, &oracle).unwrap();
            ResponseContext::from_layout(&layout)
        };
        [
            build(ProviderTarget::Anthropic, "claude-sonnet-5-5"),
            build(ProviderTarget::OpenAI, "gpt-6.2-sol"),
            build(ProviderTarget::OpenAiResponses, "gpt-6.2-sol"),
            build(ProviderTarget::Gemini, "gemini-4-neon"),
        ]
    })
}

fuzz_target!(|data: &[u8]| {
    let ctxs = contexts();
    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(data) {
        for ctx in ctxs {
            let _ = ctx.parse(&val);
        }
    }
    for provider in PROVIDERS {
        let _ = stream_deltas(provider, data);
    }
    for ctx in ctxs {
        let mut parser = ctx.stream();
        let _ = parser.push(data);
        let _ = parser.finish();
    }
    if let Some((&selector, rest)) = data.split_first() {
        let raw_chunk = (selector as usize % 16) + 1;
        let chunk_size = raw_chunk.max(rest.len().div_ceil(64)).max(1);
        for ctx in ctxs {
            let mut parser = ctx.stream();
            for chunk in rest.chunks(chunk_size) {
                let _ = parser.push(chunk);
            }
            let _ = parser.finish();
        }
    }
});
