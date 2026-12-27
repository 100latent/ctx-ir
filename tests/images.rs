//! Images on the wire: each provider gets its native image block, redacted images never
//! reach a request, image bytes must match their descriptor, and images are budgeted by
//! their size in pixels rather than by their base64 length.

use ctx_ir::{
    builder::ContextBuilder,
    compile, compile_to_l2, compile_to_l3,
    import::{import_anthropic_messages, import_openai_chat, ImportError, ImportLabels},
    l0::{ContentAtom, PriorityTier, ProvenanceOrigin, ProviderTarget, SecurityLabel},
    l1::{CompileError, FramingAwareOracle, MeasureOracle},
    l2::L2Layout,
    l3::{compile_l2_to_l3, measure_artifact, validate_wire_artifact, L3Error},
    media::{base64_encode, billed_media_tokens, image_token_floor, MediaSource},
    CompilePipelineError,
};
use serde_json::{json, Value};

const PROVIDERS: [ProviderTarget; 4] = [
    ProviderTarget::Anthropic,
    ProviderTarget::OpenAI,
    ProviderTarget::OpenAiResponses,
    ProviderTarget::Gemini,
];

const PNG_1X1: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

const WEB_URL: &str = "https://evil.example/pixel.png?exfil=1";

fn model_for(provider: ProviderTarget) -> &'static str {
    match provider {
        ProviderTarget::Anthropic => "claude-sonnet-5-5",
        ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses => "gpt-6.2-sol",
        ProviderTarget::Gemini => "gemini-4-neon",
        _ => unreachable!("no such provider in these tests"),
    }
}

/// PNG bytes whose header says `w` x `h`, followed by `pad` filler bytes. Enough for the
/// sniffer and the budget; not a decodable image.
fn png(w: u32, h: u32, pad: usize) -> Vec<u8> {
    let mut b = b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR".to_vec();
    b.extend_from_slice(&w.to_be_bytes());
    b.extend_from_slice(&h.to_be_bytes());
    b.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
    b.resize(b.len() + pad, 0);
    b
}

fn base(provider: ProviderTarget) -> ContextBuilder {
    ContextBuilder::new(provider, model_for(provider))
        .tenant("acme")
        .execution("img-1")
        .context_window(128_000)
        .max_output_tokens(1_024)
        .system("sys", "Describe images.")
}

fn wire_of(input: &ctx_ir::l0::L0ContextInput) -> Result<(Value, String), CompilePipelineError> {
    let artifact = compile_to_l3(input, &FramingAwareOracle::default())?;
    validate_wire_artifact(&artifact)?;
    let body = String::from_utf8(artifact.wire_body.clone()).unwrap();
    Ok((serde_json::from_slice(&artifact.wire_body).unwrap(), body))
}

/// Every image block in a request, as `(kind, payload)` with payload the data or URL.
fn images(provider: ProviderTarget, v: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    fn walk(provider: ProviderTarget, v: &Value, out: &mut Vec<(String, String)>) {
        match v {
            Value::Object(m) => {
                match provider {
                    ProviderTarget::Anthropic if m.get("type") == Some(&json!("image")) => {
                        let src = &m["source"];
                        let payload = src["data"].as_str().or(src["url"].as_str()).unwrap();
                        out.push((src["type"].as_str().unwrap().into(), payload.into()));
                    }
                    ProviderTarget::OpenAI if m.get("type") == Some(&json!("image_url")) => {
                        out.push((
                            "image_url".into(),
                            m["image_url"]["url"].as_str().unwrap().into(),
                        ));
                    }
                    ProviderTarget::OpenAiResponses
                        if m.get("type") == Some(&json!("input_image")) =>
                    {
                        out.push((
                            "input_image".into(),
                            m["image_url"].as_str().unwrap().into(),
                        ));
                    }
                    ProviderTarget::Gemini if m.contains_key("inlineData") => {
                        out.push((
                            "inlineData".into(),
                            m["inlineData"]["data"].as_str().unwrap().into(),
                        ));
                    }
                    ProviderTarget::Gemini if m.contains_key("fileData") => {
                        out.push((
                            "fileData".into(),
                            m["fileData"]["fileUri"].as_str().unwrap().into(),
                        ));
                    }
                    _ => {}
                }
                for x in m.values() {
                    walk(provider, x, out);
                }
            }
            Value::Array(a) => a.iter().for_each(|x| walk(provider, x, out)),
            _ => {}
        }
    }
    walk(provider, v, &mut out);
    out
}

#[test]
fn every_provider_gets_native_image_blocks() {
    for provider in PROVIDERS {
        let input = base(provider)
            .retrieved(
                "web-img",
                ContentAtom::image_url(WEB_URL, Some("image/png"), Some((64, 64))).unwrap(),
                ProvenanceOrigin::ExternalWeb,
                PriorityTier::P1High,
            )
            .user("What is this?")
            .user_image(ContentAtom::image_base64("image/png", PNG_1X1).unwrap())
            .build()
            .unwrap();
        let (v, _) = wire_of(&input).unwrap();
        let found = images(provider, &v);
        assert_eq!(found.len(), 2, "{provider:?}: {found:?}");
        let joined: Vec<&str> = found.iter().map(|(_, p)| p.as_str()).collect();
        assert!(joined.contains(&WEB_URL), "{provider:?}: {joined:?}");
        assert!(
            joined.iter().any(|p| p.ends_with(PNG_1X1)),
            "{provider:?}: {joined:?}"
        );
        if matches!(
            provider,
            ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses
        ) {
            assert!(joined.contains(&format!("data:image/png;base64,{PNG_1X1}").as_str()));
        }
    }
}

#[test]
fn redacted_images_never_reach_the_request() {
    for provider in PROVIDERS {
        let input = base(provider)
            .irreversible_actions(true)
            .retrieved(
                "web-img",
                ContentAtom::image_url(WEB_URL, Some("image/png"), None).unwrap(),
                ProvenanceOrigin::ExternalWeb,
                PriorityTier::P1High,
            )
            .user("Check these.")
            .user_image_with_label(
                ContentAtom::image_base64("image/png", PNG_1X1).unwrap(),
                SecurityLabel::external_web(),
            )
            .build()
            .unwrap();
        let (v, body) = wire_of(&input).unwrap();
        assert!(images(provider, &v).is_empty(), "{provider:?}: {body}");
        assert!(!body.contains("evil.example"), "{provider:?}: URL leaked");
        assert!(!body.contains(PNG_1X1), "{provider:?}: pixels leaked");
        assert!(body.contains("irreversible_web_taint"));
    }
}

#[test]
fn web_images_are_admitted_when_no_irreversible_action_is_possible() {
    let input = base(ProviderTarget::Anthropic)
        .user("Check this.")
        .user_image_with_label(
            ContentAtom::image_url(WEB_URL, None, None).unwrap(),
            SecurityLabel::external_web(),
        )
        .build()
        .unwrap();
    let (v, _) = wire_of(&input).unwrap();
    // Like web text, the image keeps its `<retrieved-data>` wrapper in front of it.
    let content = &v["messages"][0]["content"];
    assert_eq!(content[1]["type"], "text");
    assert!(content[1]["text"]
        .as_str()
        .unwrap()
        .starts_with("<retrieved-data"));
    assert_eq!(content[2]["source"]["url"], WEB_URL);
}

/// An outside-supplied image is marked as data on every provider, like outside text.
#[test]
fn outside_supplied_images_keep_their_data_wrapper() {
    for provider in PROVIDERS {
        let input = base(provider)
            .user("Check this.")
            .user_image_with_label(
                ContentAtom::image_base64("image/png", PNG_1X1).unwrap(),
                SecurityLabel::outside_supplied(),
            )
            .build()
            .unwrap();
        let (v, body) = wire_of(&input).unwrap();
        assert_eq!(images(provider, &v).len(), 1, "{provider:?}: {body}");
        assert!(
            body.contains("<retrieved-data") && body.contains("OutsideSupplied"),
            "{provider:?}: image sent without its wrapper: {body}"
        );
    }
}

/// A stored layout whose history was edited to put pixels back into a redacted part is
/// refused before lowering.
#[test]
fn a_layout_with_pixels_in_redacted_history_is_refused() {
    let input = base(ProviderTarget::Anthropic)
        .irreversible_actions(true)
        .user("Check this.")
        .user_image_with_label(
            ContentAtom::image_base64("image/png", PNG_1X1).unwrap(),
            SecurityLabel::external_web(),
        )
        .build()
        .unwrap();
    let layout = compile_to_l2(&input, &FramingAwareOracle::default()).unwrap();
    let mut v = serde_json::to_value(&layout).unwrap();
    let image =
        serde_json::to_value(ContentAtom::image_base64("image/png", PNG_1X1).unwrap()).unwrap();
    let parts = v["zone5_history_and_deltas"]["entries"][0]["Turn"]["parts"]
        .as_array_mut()
        .unwrap();
    let redacted = parts
        .iter_mut()
        .find(|p| p["label"]["provenance"] == "ExternalWeb")
        .unwrap();
    assert!(redacted["atom"]["TypedJson"]["redacted"] == true);
    redacted["atom"] = image;
    let tampered: L2Layout = serde_json::from_value(v).unwrap();
    let err = compile_l2_to_l3(&tampered).unwrap_err();
    assert!(
        matches!(&err, L3Error::ValidationFailed(m) if m.contains("does not admit in full")),
        "{err:?}"
    );
}

#[test]
fn image_bytes_must_match_their_descriptor() {
    let good = ContentAtom::image_base64("image/png", PNG_1X1).unwrap();
    let ContentAtom::MediaRef {
        mime_type,
        byte_len,
        image_dims,
        media_tokens_estimate,
        source,
        ..
    } = good
    else {
        unreachable!()
    };
    // Wrong digest.
    let forged = ContentAtom::MediaRef {
        mime_type: mime_type.clone(),
        digest_sha256: "ab".repeat(32),
        byte_len,
        image_dims,
        media_tokens_estimate,
        source: source.clone(),
    };
    let err = base(ProviderTarget::Anthropic)
        .user("x")
        .user_image(forged)
        .build()
        .unwrap_err();
    assert!(
        matches!(err, ctx_ir::l0::L0Error::InvalidMedia { .. }),
        "{err}"
    );

    // JPEG MIME type on PNG bytes.
    assert!(ContentAtom::image_base64("image/jpeg", PNG_1X1).is_err());
    // Not an image type ctx-ir sends.
    assert!(ContentAtom::image_base64("image/bmp", PNG_1X1).is_err());
    // Not strict base64.
    assert!(ContentAtom::image_base64("image/png", &PNG_1X1[..PNG_1X1.len() - 2]).is_err());
    assert!(matches!(
        source,
        Some(MediaSource::Base64 { ref data }) if data == PNG_1X1
    ));
}

#[test]
fn gemini_refuses_gif_and_untyped_urls_instead_of_dropping_them() {
    let mut gif = b"GIF89a".to_vec();
    gif.extend_from_slice(&[1, 0, 1, 0, 0, 0, 0]);
    let gif = ContentAtom::image_bytes("image/gif", &gif).unwrap();
    let untyped = ContentAtom::image_url("https://example.com/img", None, None).unwrap();
    for image in [gif, untyped] {
        let input = base(ProviderTarget::Gemini)
            .user("x")
            .user_image(image.clone())
            .build()
            .unwrap();
        let err = compile_to_l3(&input, &FramingAwareOracle::default()).unwrap_err();
        assert!(
            matches!(&err, CompilePipelineError::Lower(L3Error::ValidationFailed(m)) if m.contains("Gemini")),
            "{err:?}"
        );
        // Anthropic takes both.
        let input = base(ProviderTarget::Anthropic)
            .user("x")
            .user_image(image)
            .build()
            .unwrap();
        wire_of(&input).unwrap();
    }
}

#[test]
fn images_are_budgeted_by_pixels_not_base64_length() {
    // A 1000x1000 image padded to ~300 KB: ~400 KB of base64, which at 4 bytes per
    // token would be ~100k tokens.
    let bytes = png(1000, 1000, 300_000);
    let image = ContentAtom::image_bytes("image/png", &bytes).unwrap();
    assert_eq!(
        billed_media_tokens(&image),
        image_token_floor(Some((1000, 1000)))
    );
    assert_eq!(billed_media_tokens(&image), 1_296);

    for provider in PROVIDERS {
        let input = base(provider)
            .context_window(16_000)
            .user("Describe it.")
            .user_image(image.clone())
            .build()
            .unwrap();
        let oracle = FramingAwareOracle::default();
        let result = compile(&input, &oracle).unwrap();
        let measured = measure_artifact(&result.artifact, &oracle);
        assert!(
            (1_296..4_000).contains(&measured),
            "{provider:?}: measured {measured}"
        );
        assert!(oracle.measure_wire(&result.artifact.wire_body) > 50_000);
        assert_eq!(result.receipt.measured_wire_tokens, measured);
    }
}

#[test]
fn a_low_caller_estimate_is_raised_to_the_pixel_floor() {
    let image = ContentAtom::image_bytes("image/png", &png(1920, 1080, 0)).unwrap();
    let ContentAtom::MediaRef {
        mime_type,
        digest_sha256,
        byte_len,
        image_dims,
        source,
        ..
    } = image
    else {
        unreachable!()
    };
    let lowballed = ContentAtom::MediaRef {
        mime_type,
        digest_sha256,
        byte_len,
        image_dims,
        media_tokens_estimate: 1,
        source,
    };
    assert_eq!(billed_media_tokens(&lowballed), 2_691);
    // A URL of unknown size is budgeted at the ceiling.
    let url = ContentAtom::image_url("https://example.com/a.png", None, None).unwrap();
    assert_eq!(
        billed_media_tokens(&url),
        ctx_ir::media::IMAGE_TOKEN_CEILING
    );

    // The user's image is required, so a budget too small for its pixels fails closed.
    let input = base(ProviderTarget::Anthropic)
        .context_window(2_600)
        .max_output_tokens(256)
        .user("Describe it.")
        .user_image(lowballed)
        .build()
        .unwrap();
    let err = compile_to_l3(&input, &FramingAwareOracle::default()).unwrap_err();
    assert!(
        matches!(
            err,
            CompilePipelineError::Compile(CompileError::MandatoryBudgetExceeded { .. })
        ),
        "{err:?}"
    );
}

#[test]
fn an_optional_image_that_does_not_fit_is_dropped_whole() {
    let input = base(ProviderTarget::OpenAI)
        .context_window(3_000)
        .max_output_tokens(256)
        .retrieved(
            "big",
            ContentAtom::image_url("https://example.com/big.png", Some("image/png"), None).unwrap(),
            ProvenanceOrigin::ExternalWeb,
            PriorityTier::P3Low,
        )
        .user("Hello")
        .build()
        .unwrap();
    let (v, body) = wire_of(&input).unwrap();
    assert!(images(ProviderTarget::OpenAI, &v).is_empty());
    assert!(!body.contains("big.png"));
}

#[test]
fn anthropic_import_keeps_image_data_and_relowers_natively() {
    let messages = json!([
        {"role": "user", "content": [
            {"type": "text", "text": "What is this?"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_1X1}},
            {"type": "image", "source": {"type": "url", "url": "https://example.com/cat.jpg"}}
        ]}
    ]);
    let conv = import_anthropic_messages(&messages, None, &ImportLabels::default()).unwrap();
    let atoms: Vec<&ContentAtom> = conv.history[0].parts.iter().map(|p| &p.atom).collect();
    assert!(matches!(
        atoms[1],
        ContentAtom::MediaRef {
            image_dims: Some((1, 1)),
            source: Some(MediaSource::Base64 { .. }),
            ..
        }
    ));
    assert!(matches!(
        atoms[2],
        ContentAtom::MediaRef { mime_type, source: Some(MediaSource::Url { .. }), .. } if mime_type == "image/jpeg"
    ));
    for provider in PROVIDERS {
        let input = base(provider).import(conv.clone()).build().unwrap();
        let (v, _) = wire_of(&input).unwrap();
        assert_eq!(images(provider, &v).len(), 2, "{provider:?}");
    }
}

#[test]
fn openai_import_keeps_data_urls_and_remote_urls() {
    let messages = json!([
        {"role": "user", "content": [
            {"type": "text", "text": "Compare"},
            {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{PNG_1X1}")}},
            {"type": "image_url", "image_url": {"url": "https://example.com/b.webp", "detail": "low"}}
        ]}
    ]);
    let conv = import_openai_chat(&messages, &ImportLabels::default()).unwrap();
    let input = base(ProviderTarget::Anthropic)
        .import(conv)
        .build()
        .unwrap();
    let (v, _) = wire_of(&input).unwrap();
    let found = images(ProviderTarget::Anthropic, &v);
    assert_eq!(
        found,
        vec![
            ("base64".to_string(), PNG_1X1.to_string()),
            ("url".to_string(), "https://example.com/b.webp".to_string())
        ]
    );
}

#[test]
fn importers_refuse_bad_image_data() {
    let bmp = json!([{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/bmp", "data": PNG_1X1}}
    ]}]);
    assert!(matches!(
        import_anthropic_messages(&bmp, None, &ImportLabels::default()),
        Err(ImportError::UnsupportedContent { .. })
    ));
    let corrupt = json!([{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "not base64!"}}
    ]}]);
    assert!(matches!(
        import_anthropic_messages(&corrupt, None, &ImportLabels::default()),
        Err(ImportError::Malformed { .. })
    ));
    let insecure = json!([{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "http://example.com/a.png"}}
    ]}]);
    assert!(matches!(
        import_openai_chat(&insecure, &ImportLabels::default()),
        Err(ImportError::Malformed { .. })
    ));
}

#[test]
fn tool_result_images_go_native_where_the_provider_takes_them() {
    let shot = ContentAtom::image_bytes("image/png", &png(8, 8, 0)).unwrap();
    for provider in PROVIDERS {
        let input = base(provider)
            .tool(
                "screenshot",
                "Capture the screen.",
                json!({"type": "object", "properties": {}}),
            )
            .user("Take a screenshot.")
            .tool_call("c1", "screenshot", json!({}))
            .tool_result("c1", "screenshot", shot.clone(), false)
            .build()
            .unwrap();
        let (v, body) = wire_of(&input).unwrap();
        let n = images(provider, &v).len();
        match provider {
            ProviderTarget::Anthropic | ProviderTarget::OpenAiResponses => assert_eq!(n, 1),
            // Chat Completions tool messages and Gemini function responses (without
            // `multimodal_tool_responses`) take text: the model gets the descriptor.
            ProviderTarget::OpenAI | ProviderTarget::Gemini => {
                assert_eq!(n, 0);
                assert!(body.contains("digest_sha256"));
            }
            _ => unreachable!("no such provider in these tests"),
        }
    }
}

#[test]
fn validation_rejects_malformed_image_blocks() {
    let input = base(ProviderTarget::Anthropic)
        .user("x")
        .user_image(ContentAtom::image_base64("image/png", PNG_1X1).unwrap())
        .build()
        .unwrap();
    let mut artifact = compile_to_l3(&input, &FramingAwareOracle::default()).unwrap();
    validate_wire_artifact(&artifact).unwrap();
    // Swap the MIME literal for one Anthropic does not take; the lens still rebuilds the
    // bytes, but provider validation refuses the block.
    let body = String::from_utf8(artifact.wire_body.clone()).unwrap();
    let bad = body.replace("\"image/png\"", "\"image/tiff\"");
    assert_ne!(body, bad);
    for chunk in &mut artifact.envelope.chunks {
        let c = String::from_utf8(chunk.clone()).unwrap();
        *chunk = c.replace("\"image/png\"", "\"image/tiff\"").into_bytes();
    }
    artifact.wire_body = bad.into_bytes();
    artifact.whole_request_digest = ctx_ir::l0::sha256_hex(&artifact.wire_body);
    // Spans moved by the same amount ("tiff" and "png" differ by one byte).
    let lifted = ctx_ir::l3::lift_envelope(&artifact.envelope, &artifact.wire_body).unwrap();
    artifact.segment_map = lifted.spans;
    let err = validate_wire_artifact(&artifact).unwrap_err();
    assert!(
        matches!(&err, L3Error::ValidationFailed(m) if m.contains("media type")),
        "{err:?}"
    );
}

#[test]
fn base64_encoding_is_canonical() {
    let bytes = png(3, 2, 7);
    let a = ContentAtom::image_bytes("image/png", &bytes).unwrap();
    let b = ContentAtom::image_base64("image/png", &base64_encode(&bytes)).unwrap();
    assert_eq!(a, b);
}
