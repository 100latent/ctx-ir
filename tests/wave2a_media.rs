use ctx_ir::builder::ContextBuilder;
use ctx_ir::import::{
    import_anthropic_messages, import_gemini_contents, import_openai_chat, import_openai_responses,
    ImportLabels,
};
use ctx_ir::l0::{ContentAtom, ProvenanceOrigin, ProviderTarget};
use ctx_ir::media::{base64_decode, base64_encode, billed_media_tokens, ImageDetail};
use ctx_ir::{compile, FramingAwareOracle};
use serde_json::{json, Value};

const MINIMAL_PDF: &[u8] = b"%PDF-1.4\n1 0 obj <<>> endobj\ntrailer <<>>\n%%EOF\n";
const MINIMAL_WAV: &[u8] = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00";
const PNG_1X1_B64: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

fn wire_json(bytes: &[u8]) -> Value {
    serde_json::from_slice(bytes).unwrap()
}

#[test]
fn pdf_lowers_across_all_four_providers_and_redacts_under_web_taint() {
    for provider in [
        ProviderTarget::Anthropic,
        ProviderTarget::OpenAI,
        ProviderTarget::OpenAiResponses,
        ProviderTarget::Gemini,
    ] {
        let model = match provider {
            ProviderTarget::Anthropic => "claude-sonnet-5-5",
            ProviderTarget::Gemini => "gemini-4-neon",
            _ => "gpt-6.2-sol",
        };
        let input = ContextBuilder::new(provider, model)
            .system("sys", "Read the PDF.")
            .user_pdf(MINIMAL_PDF, Some(2))
            .unwrap()
            .build()
            .unwrap();
        let res = compile(&input, &FramingAwareOracle::for_target(&input.target_model)).unwrap();
        let wire = wire_json(&res.artifact.wire_body);
        let text = serde_json::to_string(&wire).unwrap();
        match provider {
            ProviderTarget::Anthropic => {
                assert!(text.contains("\"type\":\"document\""));
                assert!(text.contains("\"media_type\":\"application/pdf\""));
            }
            ProviderTarget::OpenAI => {
                assert!(text.contains("\"type\":\"file\""));
                assert!(text.contains("data:application/pdf;base64,"));
            }
            ProviderTarget::OpenAiResponses => {
                assert!(text.contains("\"type\":\"input_file\""));
                assert!(text.contains("data:application/pdf;base64,"));
            }
            ProviderTarget::Gemini => {
                assert!(text.contains("\"inlineData\""));
                assert!(text.contains("\"mimeType\":\"application/pdf\""));
            }
            _ => unreachable!(),
        }

        // Under irreversible_actions + ExternalWeb, PDF bytes MUST NOT reach the wire.
        let pdf = ContentAtom::pdf_bytes(MINIMAL_PDF, Some(1)).unwrap();
        let tainted = ContextBuilder::new(provider, model)
            .irreversible_actions(true)
            .system("sys", "Safe.")
            .retrieved(
                "pdf-web",
                pdf,
                ProvenanceOrigin::ExternalWeb,
                ctx_ir::l0::PriorityTier::P1High,
            )
            .user("Summarize.")
            .build()
            .unwrap();
        let tres = compile(
            &tainted,
            &FramingAwareOracle::for_target(&tainted.target_model),
        )
        .unwrap();
        let twire = String::from_utf8(tres.artifact.wire_body).unwrap();
        assert!(!twire.contains(&base64_encode(MINIMAL_PDF)));
    }
}

#[test]
fn audio_lowers_on_openai_chat_and_gemini_and_rejects_on_anthropic() {
    // OpenAI Chat
    let oai = ContextBuilder::new(ProviderTarget::OpenAI, "gpt-6.2-sol")
        .system("sys", "Transcribe.")
        .user_audio("audio/wav", MINIMAL_WAV)
        .unwrap()
        .build()
        .unwrap();
    let oai_res = compile(&oai, &FramingAwareOracle::for_target(&oai.target_model)).unwrap();
    let oai_text = String::from_utf8(oai_res.artifact.wire_body).unwrap();
    assert!(oai_text.contains("\"type\":\"input_audio\""));
    assert!(oai_text.contains("\"format\":\"wav\""));

    // Gemini
    let gem = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .system("sys", "Transcribe.")
        .user_audio("audio/wav", MINIMAL_WAV)
        .unwrap()
        .build()
        .unwrap();
    let gem_res = compile(&gem, &FramingAwareOracle::for_target(&gem.target_model)).unwrap();
    let gem_text = String::from_utf8(gem_res.artifact.wire_body).unwrap();
    assert!(gem_text.contains("\"mimeType\":\"audio/wav\""));

    // Anthropic rejects audio cleanly.
    let ant = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Transcribe.")
        .user_audio("audio/wav", MINIMAL_WAV)
        .unwrap()
        .build()
        .unwrap();
    assert!(compile(&ant, &FramingAwareOracle::for_target(&ant.target_model)).is_err());
}

#[test]
fn image_detail_low_uses_85_token_floor_and_honors_wire_detail() {
    let png = base64_decode(PNG_1X1_B64).unwrap();
    let img_high = ContentAtom::image_bytes("image/png", &png).unwrap();
    let img_low = img_high.clone().with_image_detail(ImageDetail::Low);
    assert_eq!(billed_media_tokens(&img_low), 85);
    assert!(billed_media_tokens(&img_high) >= 1_120);

    let oai_low = ContextBuilder::new(ProviderTarget::OpenAI, "gpt-6.2-sol")
        .system("sys", "Inspect.")
        .user_image_with_detail(img_high.clone(), ImageDetail::Low)
        .build()
        .unwrap();
    let oai_low_res = compile(
        &oai_low,
        &FramingAwareOracle::for_target(&oai_low.target_model),
    )
    .unwrap();
    assert!(String::from_utf8(oai_low_res.artifact.wire_body)
        .unwrap()
        .contains("\"detail\":\"low\""));

    let oai_default = ContextBuilder::new(ProviderTarget::OpenAI, "gpt-6.2-sol")
        .system("sys", "Inspect.")
        .user_image(img_high)
        .build()
        .unwrap();
    let oai_def_res = compile(
        &oai_default,
        &FramingAwareOracle::for_target(&oai_default.target_model),
    )
    .unwrap();
    assert!(String::from_utf8(oai_def_res.artifact.wire_body)
        .unwrap()
        .contains("\"detail\":\"high\""));
}

#[test]
fn gemini_3_tool_result_media_emits_function_response_parts_and_importers_round_trip() {
    let png = base64_decode(PNG_1X1_B64).unwrap();
    let img = ContentAtom::image_bytes("image/png", &png).unwrap();
    let gem = ContextBuilder::new(ProviderTarget::Gemini, "gemini-4-neon")
        .system("sys", "Inspect.")
        .multimodal_tool_responses(true)
        .tool("shot", "Screenshot.", json!({"type": "object"}))
        .user("Take a screenshot.")
        .tool_call("c1", "shot", json!({}))
        .tool_result("c1", "shot", img, false)
        .build()
        .unwrap();
    let res = compile(&gem, &FramingAwareOracle::for_target(&gem.target_model)).unwrap();
    let wire = wire_json(&res.artifact.wire_body);
    let fr = &wire["contents"][2]["parts"][0]["functionResponse"];
    assert_eq!(fr["parts"][0]["inlineData"]["mimeType"], "image/png");

    // Round-trip Gemini importer.
    let imported =
        import_gemini_contents(&wire["contents"], None, &ImportLabels::default()).unwrap();
    assert!(matches!(
        &imported.history[0].parts.last().unwrap().atom,
        ContentAtom::MediaRef { mime_type, .. } if mime_type == "image/png"
    ));

    // Anthropic document import.
    let pdf_b64 = base64_encode(MINIMAL_PDF);
    let ant_conv = import_anthropic_messages(
        &json!([{
            "role": "user",
            "content": [{"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64}}]
        }]),
        None,
        &ImportLabels::default(),
    )
    .unwrap();
    assert!(matches!(
        &ant_conv.history[0].parts[0].atom,
        ContentAtom::MediaRef { mime_type, .. } if mime_type == "application/pdf"
    ));

    // OpenAI Chat file + audio import.
    let wav_b64 = base64_encode(MINIMAL_WAV);
    let chat_conv = import_openai_chat(
        &json!([{
            "role": "user",
            "content": [
                {"type": "file", "file": {"file_data": format!("data:application/pdf;base64,{pdf_b64}")}},
                {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}
            ]
        }]),
        &ImportLabels::default(),
    )
    .unwrap();
    assert_eq!(chat_conv.history[0].parts.len(), 2);

    // OpenAI Responses input_file import.
    let resp_conv = import_openai_responses(
        &json!([{
            "role": "user",
            "content": [{"type": "input_file", "file_url": "https://example.com/a.pdf"}]
        }]),
        None,
        &ImportLabels::default(),
    )
    .unwrap();
    assert!(matches!(
        &resp_conv.history[0].parts[0].atom,
        ContentAtom::MediaRef { mime_type, .. } if mime_type == "application/pdf"
    ));
}
