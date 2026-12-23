//! Image payloads for [`ContentAtom::MediaRef`]: what a caller attaches, how it is checked,
//! and how many input tokens it is budgeted at.
//!
//! A `MediaRef` with a [`MediaSource`] lowers to each provider's native image block
//! (Anthropic `image`, OpenAI `image_url` / `input_image`, Gemini `inlineData` /
//! `fileData`). Without a source it stays a JSON descriptor (digest, size, type), as before.
//!
//! Everything here is pure: a URL is never fetched. Base64 data is checked against the
//! descriptor (decoded length, SHA-256 digest, format magic and pixel dimensions), so the
//! digest a receipt records is the digest of the bytes that were sent. A URL source cannot
//! be checked that way; its `digest_sha256` is the SHA-256 of the URL text.
//!
//! ```rust
//! use ctx_ir::l0::ContentAtom;
//!
//! // A 1x1 PNG.
//! let png = ctx_ir::media::base64_decode(
//!     "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC",
//! ).unwrap();
//! let atom = ContentAtom::image_bytes("image/png", &png).unwrap();
//! let ContentAtom::MediaRef { image_dims, byte_len, .. } = &atom else { unreachable!() };
//! assert_eq!(*image_dims, Some((1, 1)));
//! assert_eq!(*byte_len, png.len() as u64);
//! assert!(ctx_ir::media::validate_media_atom(&atom).is_ok());
//! ```

use crate::l0::{sha256_hex, ContentAtom};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Where an image's pixels come from.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum MediaSource {
    /// The image bytes, standard base64 with padding (RFC 4648 section 4), no data-URL prefix.
    Base64 { data: String },
    /// An `https://` URL the provider fetches. Gemini fetches it as `fileData`.
    Url { url: String },
}

/// Image MIME types that can carry a [`MediaSource`]: the formats every provider but
/// Gemini accepts (Gemini has no GIF; its lowering refuses one).
pub const WIRE_IMAGE_MIME_TYPES: [&str; 4] = ["image/gif", "image/jpeg", "image/png", "image/webp"];

/// MIME type recorded for a URL image whose type is not known. Anthropic and OpenAI do
/// not need it; the Gemini lowering refuses such an image.
pub const UNKNOWN_MIME_TYPE: &str = "application/octet-stream";

/// Longest URL accepted in a [`MediaSource::Url`].
pub const MAX_IMAGE_URL_LEN: usize = 2_048;

/// Largest base64 payload accepted for one image: Anthropic's 10 MB per-image limit, the
/// strictest of the four first-party APIs.
pub const MAX_IMAGE_BASE64_LEN: usize = 10 * 1024 * 1024;

/// Largest width or height accepted (Anthropic's 8000 px limit).
pub const MAX_IMAGE_SIDE: u32 = 8_000;

/// Tokens budgeted for an image whose dimensions are unknown (a URL image without
/// `image_dims`): the most a current-generation model bills for one image at the detail
/// ctx-ir requests, which is Anthropic's high-resolution tier (4,784 visual tokens).
pub const IMAGE_TOKEN_CEILING: u32 = 4_784;

/// Why an image could not be attached or failed its checks.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MediaError {
    /// The MIME type cannot carry pixels on the wire.
    UnsupportedMimeType(String),
    /// The base64 text is not strict standard base64.
    InvalidBase64(String),
    /// The bytes are not the image format the MIME type names, or are truncated.
    FormatMismatch { mime_type: String, detail: String },
    /// The decoded bytes do not match the descriptor.
    DescriptorMismatch(String),
    /// The URL is not an acceptable `https://` URL.
    InvalidUrl(String),
    /// The image is larger than a provider accepts.
    TooLarge(String),
}

impl fmt::Display for MediaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedMimeType(m) => write!(
                f,
                "MIME type {m:?} cannot be sent as an image (supported: {})",
                WIRE_IMAGE_MIME_TYPES.join(", ")
            ),
            Self::InvalidBase64(d) => write!(f, "invalid base64 image data: {d}"),
            Self::FormatMismatch { mime_type, detail } => {
                write!(f, "image bytes are not valid {mime_type}: {detail}")
            }
            Self::DescriptorMismatch(d) => write!(f, "image descriptor mismatch: {d}"),
            Self::InvalidUrl(d) => write!(f, "invalid image URL: {d}"),
            Self::TooLarge(d) => write!(f, "image too large: {d}"),
        }
    }
}

impl std::error::Error for MediaError {}

impl ContentAtom {
    /// An image from its raw bytes. Checks the format, reads the dimensions, and sets
    /// the digest, size and token estimate from them.
    pub fn image_bytes(mime_type: &str, bytes: &[u8]) -> Result<Self, MediaError> {
        let mime = normalize_wire_mime(mime_type)?;
        let dims = sniff_image_dims(&mime, bytes)?;
        let data = base64_encode(bytes);
        let atom = ContentAtom::MediaRef {
            mime_type: mime,
            digest_sha256: sha256_hex(bytes),
            byte_len: bytes.len() as u64,
            image_dims: Some(dims),
            media_tokens_estimate: image_token_floor(Some(dims)),
            source: Some(MediaSource::Base64 { data }),
        };
        validate_media_atom(&atom)?;
        Ok(atom)
    }

    /// An image from base64 text (standard alphabet, padded; no `data:` prefix).
    pub fn image_base64(mime_type: &str, data: &str) -> Result<Self, MediaError> {
        let bytes = base64_decode(data)?;
        Self::image_bytes(mime_type, &bytes)
    }

    /// An image the provider fetches from an `https://` URL. Pass the MIME type when
    /// known (Gemini needs it) and the pixel size when known (it lowers the token
    /// budget from [`IMAGE_TOKEN_CEILING`] to the size's real cost). The digest is the
    /// SHA-256 of the URL text and `byte_len` is 0: ctx-ir does no I/O.
    pub fn image_url(
        url: &str,
        mime_type: Option<&str>,
        image_dims: Option<(u32, u32)>,
    ) -> Result<Self, MediaError> {
        let mime = match mime_type {
            Some(m) => normalize_wire_mime(m)?,
            None => UNKNOWN_MIME_TYPE.to_string(),
        };
        let atom = ContentAtom::MediaRef {
            mime_type: mime,
            digest_sha256: sha256_hex(url.as_bytes()),
            byte_len: 0,
            image_dims,
            media_tokens_estimate: image_token_floor(image_dims),
            source: Some(MediaSource::Url {
                url: url.to_string(),
            }),
        };
        validate_media_atom(&atom)?;
        Ok(atom)
    }
}

fn normalize_wire_mime(raw: &str) -> Result<String, MediaError> {
    let lower = raw.trim().to_ascii_lowercase();
    let lower = if lower == "image/jpg" {
        "image/jpeg".to_string()
    } else {
        lower
    };
    if WIRE_IMAGE_MIME_TYPES.contains(&lower.as_str()) {
        Ok(lower)
    } else {
        Err(MediaError::UnsupportedMimeType(raw.to_string()))
    }
}

/// Checks a `MediaRef` that carries a [`MediaSource`]; any other atom passes.
///
/// - Base64: strict base64, at most [`MAX_IMAGE_BASE64_LEN`]; decoded length equals
///   `byte_len`; SHA-256 of the decoded bytes equals `digest_sha256`; the bytes are the
///   format `mime_type` names; `image_dims` equals the dimensions read from the bytes.
/// - URL: `https://`, at most [`MAX_IMAGE_URL_LEN`] bytes, printable ASCII without spaces,
///   no `user:pass@`; `digest_sha256` is the SHA-256 of the URL and `byte_len` is 0.
/// - Both: an image MIME type from [`WIRE_IMAGE_MIME_TYPES`] (a URL may also use
///   [`UNKNOWN_MIME_TYPE`]), dimensions within [`MAX_IMAGE_SIDE`].
pub fn validate_media_atom(atom: &ContentAtom) -> Result<(), MediaError> {
    let ContentAtom::MediaRef {
        mime_type,
        digest_sha256,
        byte_len,
        image_dims,
        source: Some(source),
        ..
    } = atom
    else {
        return Ok(());
    };
    if let Some((w, h)) = image_dims {
        if *w == 0 || *h == 0 || *w > MAX_IMAGE_SIDE || *h > MAX_IMAGE_SIDE {
            return Err(MediaError::TooLarge(format!(
                "{w}x{h} px; each side must be 1..={MAX_IMAGE_SIDE}"
            )));
        }
    }
    match source {
        MediaSource::Base64 { data } => {
            if !WIRE_IMAGE_MIME_TYPES.contains(&mime_type.as_str()) {
                return Err(MediaError::UnsupportedMimeType(mime_type.clone()));
            }
            if data.len() > MAX_IMAGE_BASE64_LEN {
                return Err(MediaError::TooLarge(format!(
                    "{} base64 bytes; the limit is {MAX_IMAGE_BASE64_LEN}",
                    data.len()
                )));
            }
            let bytes = base64_decode(data)?;
            if bytes.len() as u64 != *byte_len {
                return Err(MediaError::DescriptorMismatch(format!(
                    "byte_len is {byte_len} but the data decodes to {} bytes",
                    bytes.len()
                )));
            }
            if sha256_hex(&bytes) != *digest_sha256 {
                return Err(MediaError::DescriptorMismatch(
                    "digest_sha256 is not the SHA-256 of the decoded data".into(),
                ));
            }
            let dims = sniff_image_dims(mime_type, &bytes)?;
            if *image_dims != Some(dims) {
                return Err(MediaError::DescriptorMismatch(format!(
                    "image_dims is {image_dims:?} but the image is {}x{} px",
                    dims.0, dims.1
                )));
            }
            if dims.0 > MAX_IMAGE_SIDE || dims.1 > MAX_IMAGE_SIDE {
                return Err(MediaError::TooLarge(format!(
                    "{}x{} px; each side must be at most {MAX_IMAGE_SIDE}",
                    dims.0, dims.1
                )));
            }
        }
        MediaSource::Url { url } => {
            if mime_type != UNKNOWN_MIME_TYPE
                && !WIRE_IMAGE_MIME_TYPES.contains(&mime_type.as_str())
            {
                return Err(MediaError::UnsupportedMimeType(mime_type.clone()));
            }
            validate_image_url(url)?;
            if *digest_sha256 != sha256_hex(url.as_bytes()) || *byte_len != 0 {
                return Err(MediaError::DescriptorMismatch(
                    "a URL image's digest_sha256 must be the SHA-256 of the URL and byte_len 0"
                        .into(),
                ));
            }
        }
    }
    Ok(())
}

fn validate_image_url(url: &str) -> Result<(), MediaError> {
    if url.len() > MAX_IMAGE_URL_LEN {
        return Err(MediaError::InvalidUrl(format!(
            "{} bytes; the limit is {MAX_IMAGE_URL_LEN}",
            url.len()
        )));
    }
    let rest = url
        .strip_prefix("https://")
        .ok_or_else(|| MediaError::InvalidUrl("only https:// URLs are accepted".into()))?;
    if !url.bytes().all(|b| (0x21..0x7f).contains(&b)) {
        return Err(MediaError::InvalidUrl(
            "URL must be printable ASCII without spaces (percent-encode the rest)".into(),
        ));
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() {
        return Err(MediaError::InvalidUrl("URL has no host".into()));
    }
    if authority.contains('@') {
        return Err(MediaError::InvalidUrl(
            "URL must not carry credentials (user:pass@)".into(),
        ));
    }
    Ok(())
}

/// Input tokens an image is budgeted at: the caller's `media_tokens_estimate`, raised to
/// [`image_token_floor`] when the image carries pixels on the wire. A descriptor-only
/// `MediaRef` (no source) is budgeted at its estimate as before. Other atoms: 0.
pub fn billed_media_tokens(atom: &ContentAtom) -> u32 {
    match atom {
        ContentAtom::MediaRef {
            media_tokens_estimate,
            image_dims,
            source,
            ..
        } => match source {
            Some(_) => (*media_tokens_estimate).max(image_token_floor(*image_dims)),
            None => *media_tokens_estimate,
        },
        _ => 0,
    }
}

/// The most any supported provider bills for an image of this size at the detail ctx-ir
/// requests, or [`IMAGE_TOKEN_CEILING`] when the size is unknown.
///
/// The bound is the largest of:
/// - Anthropic, high-resolution tier (Claude 4.7 and later): `ceil(w/28) * ceil(h/28)`
///   visual tokens after scaling the long edge to 2,576 px, at most 4,784.
/// - OpenAI patch-based models at `detail: "high"` (multiplier 1.2): `ceil(w/32) *
///   ceil(h/32)` patches after fitting 2,048 px, at most 2,500 patches.
/// - OpenAI tile-based models at `detail: "high"` (gpt-4o / gpt-4.1 rates): 85 + 170 per
///   512 px tile after fitting 2,048 px and scaling the short side to 768 px.
/// - Gemini 3 at the default media resolution: 1,120 tokens.
///
/// Models with higher per-image rates (gpt-4o-mini, gpt-4.1-mini and -nano, Gemini
/// `MEDIA_RESOLUTION_ULTRA_HIGH`) need a larger `media_tokens_estimate` from the caller.
pub fn image_token_floor(image_dims: Option<(u32, u32)>) -> u32 {
    let Some((w, h)) = image_dims else {
        return IMAGE_TOKEN_CEILING;
    };
    let (w, h) = (u64::from(w.max(1)), u64::from(h.max(1)));

    // Anthropic high-resolution tier.
    let (aw, ah) = fit_long_edge(w, h, 2_576);
    let anthropic = (aw.div_ceil(28) * ah.div_ceil(28)).min(u64::from(IMAGE_TOKEN_CEILING));

    // OpenAI patch models at detail "high".
    let (pw, ph) = fit_long_edge(w, h, 2_048);
    let patches = (pw.div_ceil(32) * ph.div_ceil(32)).min(2_500);
    let openai_patch = (patches * 12).div_ceil(10);

    // OpenAI tile models at detail "high".
    let (tw, th) = fit_long_edge(w, h, 2_048);
    let (tw, th) = if tw.min(th) > 768 {
        let s = tw.min(th);
        ((tw * 768).div_ceil(s), (th * 768).div_ceil(s))
    } else {
        (tw, th)
    };
    let openai_tile = 85 + 170 * (tw.div_ceil(512) * th.div_ceil(512));

    let gemini = 1_120;
    let worst = anthropic.max(openai_patch).max(openai_tile).max(gemini);
    u32::try_from(worst).unwrap_or(u32::MAX)
}

fn fit_long_edge(w: u64, h: u64, max: u64) -> (u64, u64) {
    let long = w.max(h);
    if long <= max {
        (w, h)
    } else {
        // Round up so the estimate never undercounts.
        ((w * max).div_ceil(long), (h * max).div_ceil(long))
    }
}

// ----- format sniffing -------------------------------------------------------------------

/// Reads `(width, height)` from PNG, GIF, JPEG or WebP bytes, checking that they are the
/// format `mime_type` names.
pub fn sniff_image_dims(mime_type: &str, bytes: &[u8]) -> Result<(u32, u32), MediaError> {
    let mismatch = |detail: &str| MediaError::FormatMismatch {
        mime_type: mime_type.to_string(),
        detail: detail.to_string(),
    };
    let be16 = |i: usize| u32::from(u16::from_be_bytes([bytes[i], bytes[i + 1]]));
    let le16 = |i: usize| u32::from(u16::from_le_bytes([bytes[i], bytes[i + 1]]));
    let le24 = |i: usize| {
        u32::from(bytes[i]) | u32::from(bytes[i + 1]) << 8 | u32::from(bytes[i + 2]) << 16
    };
    let dims = match mime_type {
        "image/png" => {
            if bytes.len() < 24 || !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
                return Err(mismatch("missing PNG signature"));
            }
            if &bytes[12..16] != b"IHDR" {
                return Err(mismatch("first chunk is not IHDR"));
            }
            let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
            let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
            (w, h)
        }
        "image/gif" => {
            if bytes.len() < 10 || !(bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")) {
                return Err(mismatch("missing GIF signature"));
            }
            (le16(6), le16(8))
        }
        "image/jpeg" => {
            if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
                return Err(mismatch("missing JPEG SOI marker"));
            }
            let mut i = 2;
            loop {
                // Skip fill bytes before a marker.
                while i < bytes.len() && bytes[i] == 0xFF && bytes.get(i + 1) == Some(&0xFF) {
                    i += 1;
                }
                if i + 4 > bytes.len() || bytes[i] != 0xFF {
                    return Err(mismatch("no frame header (SOF) found"));
                }
                let marker = bytes[i + 1];
                // Markers without a length field.
                if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
                    i += 2;
                    continue;
                }
                let len = be16(i + 2) as usize;
                if len < 2 {
                    return Err(mismatch("bad segment length"));
                }
                let is_sof = (0xC0..=0xCF).contains(&marker)
                    && marker != 0xC4
                    && marker != 0xC8
                    && marker != 0xCC;
                if is_sof {
                    if i + 9 > bytes.len() {
                        return Err(mismatch("truncated frame header"));
                    }
                    break (be16(i + 7), be16(i + 5));
                }
                if marker == 0xD9 || marker == 0xDA {
                    return Err(mismatch("no frame header (SOF) before image data"));
                }
                i += 2 + len;
            }
        }
        "image/webp" => {
            if bytes.len() < 30 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
                return Err(mismatch("missing RIFF/WEBP header"));
            }
            match &bytes[12..16] {
                b"VP8 " => {
                    if bytes[23..26] != [0x9d, 0x01, 0x2a] {
                        return Err(mismatch("bad VP8 start code"));
                    }
                    (le16(26) & 0x3fff, le16(28) & 0x3fff)
                }
                b"VP8L" => {
                    if bytes[20] != 0x2f {
                        return Err(mismatch("bad VP8L signature"));
                    }
                    let b = &bytes[21..25];
                    let w = 1 + (u32::from(b[0]) | (u32::from(b[1]) & 0x3f) << 8);
                    let h = 1
                        + (u32::from(b[1]) >> 6
                            | u32::from(b[2]) << 2
                            | (u32::from(b[3]) & 0x0f) << 10);
                    (w, h)
                }
                b"VP8X" => (1 + le24(24), 1 + le24(27)),
                _ => return Err(mismatch("unknown WebP chunk")),
            }
        }
        other => return Err(MediaError::UnsupportedMimeType(other.to_string())),
    };
    if dims.0 == 0 || dims.1 == 0 {
        return Err(mismatch("zero width or height"));
    }
    Ok(dims)
}

// ----- base64 ----------------------------------------------------------------------------

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard padded base64 (RFC 4648 section 4).
pub fn base64_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = u32::from(chunk[0]) << 16
            | u32::from(*chunk.get(1).unwrap_or(&0)) << 8
            | u32::from(*chunk.get(2).unwrap_or(&0));
        let sextets = [n >> 18, n >> 12, n >> 6, n];
        for (i, s) in sextets.iter().enumerate() {
            if i <= chunk.len() {
                out.push(B64[(*s & 0x3f) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Strict standard base64: padded, no whitespace, zero trailing bits. Strictness keeps
/// one encoding per byte string, so the digest in a descriptor names exactly one payload.
pub fn base64_decode(text: &str) -> Result<Vec<u8>, MediaError> {
    let bytes = text.as_bytes();
    if bytes.len() % 4 != 0 {
        return Err(MediaError::InvalidBase64(
            "length is not a multiple of 4".into(),
        ));
    }
    let value = |c: u8| -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some(u32::from(c - b'A')),
            b'a'..=b'z' => Some(u32::from(c - b'a') + 26),
            b'0'..=b'9' => Some(u32::from(c - b'0') + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let quads = bytes.len() / 4;
    for (qi, quad) in bytes.chunks(4).enumerate() {
        let last = qi + 1 == quads;
        let pad = quad.iter().rev().take_while(|&&c| c == b'=').count();
        if pad > 2 || (pad > 0 && !last) {
            return Err(MediaError::InvalidBase64("misplaced padding".into()));
        }
        let mut n = 0u32;
        for &c in &quad[..4 - pad] {
            let v = value(c).ok_or_else(|| {
                MediaError::InvalidBase64(format!("invalid character {:?}", c as char))
            })?;
            n = n << 6 | v;
        }
        n <<= 6 * pad as u32;
        let decoded = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        let keep = 3 - pad;
        // Non-zero bits after the last whole byte would make a second encoding of the
        // same bytes.
        if decoded[keep..].iter().any(|&b| b != 0) {
            return Err(MediaError::InvalidBase64("non-zero trailing bits".into()));
        }
        out.extend_from_slice(&decoded[..keep]);
    }
    Ok(out)
}

/// Splits a `data:<mime>;base64,<data>` URL into its MIME type and base64 text.
pub fn parse_data_url(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let mime = meta.strip_suffix(";base64")?;
    Some((mime, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    const PNG_1X1: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

    #[test]
    fn base64_round_trips_and_is_strict() {
        for len in 0..40 {
            let bytes: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            let enc = base64_encode(&bytes);
            assert_eq!(base64_decode(&enc).unwrap(), bytes);
        }
        assert!(base64_decode("QQ").is_err()); // unpadded
        assert!(base64_decode("QR==").is_err()); // non-zero trailing bits
        assert!(base64_decode("QQ==QQ==").is_err()); // padding mid-stream
        assert!(base64_decode("Q Q=").is_err()); // whitespace
        assert_eq!(base64_decode("QQ==").unwrap(), b"A");
    }

    #[test]
    fn sniffs_each_format() {
        let png = base64_decode(PNG_1X1).unwrap();
        assert_eq!(sniff_image_dims("image/png", &png).unwrap(), (1, 1));
        assert!(sniff_image_dims("image/jpeg", &png).is_err());

        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&[0x40, 0x01, 0xF0, 0x00]);
        assert_eq!(sniff_image_dims("image/gif", &gif).unwrap(), (320, 240));

        // SOI, APP0 (len 4), SOF0 with height 480, width 640.
        let jpeg = [
            0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x01,
            0xE0, 0x02, 0x80, 0x03,
        ];
        assert_eq!(sniff_image_dims("image/jpeg", &jpeg).unwrap(), (640, 480));

        let mut webp = b"RIFF\0\0\0\0WEBPVP8X".to_vec();
        webp.extend_from_slice(&[0; 8]);
        webp.extend_from_slice(&[0x7F, 0x02, 0x00, 0xDF, 0x01, 0x00]); // 640 x 480
        assert_eq!(sniff_image_dims("image/webp", &webp).unwrap(), (640, 480));
    }

    #[test]
    fn token_floor_matches_published_examples() {
        // Anthropic's table: 1000x1000 -> 1,296; 1920x1080 -> 2,691 (high-res tier).
        assert_eq!(image_token_floor(Some((1000, 1000))), 1_296);
        assert_eq!(image_token_floor(Some((1920, 1080))), 2_691);
        // 3840x2160 is capped at the tier maximum.
        assert_eq!(image_token_floor(Some((3840, 2160))), IMAGE_TOKEN_CEILING);
        // Small images are floored by Gemini 3's fixed per-image cost.
        assert_eq!(image_token_floor(Some((200, 200))), 1_120);
        assert_eq!(image_token_floor(None), IMAGE_TOKEN_CEILING);
    }

    #[test]
    fn descriptor_must_match_the_bytes() {
        let atom = ContentAtom::image_base64("image/png", PNG_1X1).unwrap();
        let ContentAtom::MediaRef {
            mime_type,
            byte_len,
            image_dims,
            media_tokens_estimate,
            source,
            ..
        } = atom.clone()
        else {
            unreachable!()
        };
        let forged = ContentAtom::MediaRef {
            mime_type: mime_type.clone(),
            digest_sha256: "0".repeat(64),
            byte_len,
            image_dims,
            media_tokens_estimate,
            source: source.clone(),
        };
        assert!(matches!(
            validate_media_atom(&forged),
            Err(MediaError::DescriptorMismatch(_))
        ));
        let ContentAtom::MediaRef { digest_sha256, .. } = &atom else {
            unreachable!()
        };
        let wrong_dims = ContentAtom::MediaRef {
            mime_type,
            digest_sha256: digest_sha256.clone(),
            byte_len,
            image_dims: Some((2, 2)),
            media_tokens_estimate,
            source,
        };
        assert!(validate_media_atom(&wrong_dims).is_err());
    }

    #[test]
    fn urls_are_https_without_credentials() {
        assert!(ContentAtom::image_url("https://example.com/a.png", None, None).is_ok());
        assert!(ContentAtom::image_url("http://example.com/a.png", None, None).is_err());
        assert!(ContentAtom::image_url("https://u:p@example.com/a.png", None, None).is_err());
        assert!(ContentAtom::image_url("https://example.com/a b.png", None, None).is_err());
        assert!(ContentAtom::image_url("data:image/png;base64,AAAA", None, None).is_err());
        assert!(
            ContentAtom::image_url("https://example.com/a.pdf", Some("application/pdf"), None)
                .is_err()
        );
    }
}
