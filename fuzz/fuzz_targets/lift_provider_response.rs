#![no_main]

use ctx_ir::l0::{ProviderTarget, SecurityLabel};
use ctx_ir::response::lift_provider_response;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    for provider in [
        ProviderTarget::Anthropic,
        ProviderTarget::OpenAI,
        ProviderTarget::OpenAiResponses,
        ProviderTarget::Gemini,
    ] {
        let _ = lift_provider_response(provider, data, 0, SecurityLabel::bottom());
    }
});
