#![no_main]

use ctx_ir::l0::ContentAtom;
use ctx_ir::media::{base64_decode, sniff_image_dims};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    for mime in ["image/png", "image/jpeg", "image/gif", "image/webp"] {
        let _ = sniff_image_dims(mime, data);
        let _ = ContentAtom::image_bytes(mime, data);
    }
    if let Ok(text) = std::str::from_utf8(data) {
        let _ = base64_decode(text);
        for mime in ["image/png", "image/jpeg", "image/gif", "image/webp"] {
            let _ = ContentAtom::image_base64(mime, text);
        }
        let _ = ContentAtom::image_url(text, None, None);
        let _ = ContentAtom::image_url(text, Some("image/png"), Some((1, 1)));
        let _ = ContentAtom::image_url(text, Some("image/webp"), None);
    }
    let _ = ContentAtom::pdf_bytes(data, None);
    for mime in [
        "audio/wav",
        "audio/mpeg",
        "audio/ogg",
        "audio/mp4",
        "audio/webm",
        "audio/flac",
    ] {
        let _ = ContentAtom::audio_bytes(mime, data);
    }
});
