#![no_main]

use ctx_ir::l0::ContentAtom;
use ctx_ir::media::sniff_image_dims;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    for mime in ["image/png", "image/jpeg", "image/gif", "image/webp"] {
        let _ = sniff_image_dims(mime, data);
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
