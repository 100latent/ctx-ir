#![no_main]

use ctx_ir::l0::ProviderTarget;
use ctx_ir::tokens::{
    count_wire_body, BpeCounter, HeuristicCounter, TokenizerProfile, WireFraming,
};
use libfuzzer_sys::fuzz_target;
use std::collections::BTreeMap;
use std::sync::OnceLock;

const PROVIDERS: [ProviderTarget; 4] = [
    ProviderTarget::Anthropic,
    ProviderTarget::OpenAI,
    ProviderTarget::OpenAiResponses,
    ProviderTarget::Gemini,
];

fn static_bpe() -> &'static BpeCounter {
    static BPE: OnceLock<BpeCounter> = OnceLock::new();
    BPE.get_or_init(|| {
        let mut vocab = BTreeMap::new();
        for (rank, pair) in ["th", "he", "in", "er", "an", "  ", "ab", "aa", "{}", "\":"]
            .into_iter()
            .enumerate()
        {
            vocab.insert(pair.to_string(), rank as u32);
        }
        BpeCounter::new(vocab)
    })
}

fuzz_target!(|data: &[u8]| {
    let bpe = static_bpe();
    for provider in PROVIDERS {
        let framing = WireFraming::for_provider(provider);
        let heuristic = HeuristicCounter::new(TokenizerProfile::for_provider(provider));
        let _ = count_wire_body(&heuristic, &framing, data);
        let _ = count_wire_body(bpe, &framing, data);
    }

    if let Ok(text) = std::str::from_utf8(data) {
        let _ = bpe.count_tokens(text);

        let mut vocab = BTreeMap::new();
        let mut rest = text;
        if let Some((header, body)) = text.split_once("\n\n") {
            for (rank, token) in header.lines().take(32).enumerate() {
                if !token.is_empty() {
                    vocab.insert(token.to_string(), rank as u32);
                }
            }
            rest = body;
        }
        if !vocab.is_empty() {
            let custom = BpeCounter::new(vocab);
            let _ = custom.count_tokens(rest);
            let _ = count_wire_body(&custom, &WireFraming::conservative(), rest.as_bytes());
        }
    }
});
