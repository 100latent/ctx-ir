//! Checks a Gemini `generateContent` request.

use crate::l3::{L3Error, L3WireArtifact};
use crate::providers::check::*;

/// Gemini's limit on a request that carries inline data.
const GEMINI_MAX_INLINE_REQUEST_BYTES: usize = 20_000_000;

/// Gemini caps the whole request at 20 MB when images go inline.
pub(crate) fn validate_size(artifact: &L3WireArtifact) -> Result<(), L3Error> {
    if !artifact.media_slots.is_empty()
        && artifact.wire_body.len() > GEMINI_MAX_INLINE_REQUEST_BYTES
    {
        return Err(L3Error::ValidationFailed(format!(
            "Gemini request with inline images is {} bytes; the limit is {GEMINI_MAX_INLINE_REQUEST_BYTES}",
            artifact.wire_body.len()
        )));
    }
    Ok(())
}

fn validate_contents(contents_val: Option<&serde_json::Value>) -> Result<(), L3Error> {
    if contents_val
        .and_then(|v| v.as_array())
        .map_or(true, Vec::is_empty)
    {
        return Err(L3Error::EmptyConversation);
    }
    validate_alternating_roles(contents_val, "role", "user", "model", "Gemini")?;
    for content in contents_val
        .and_then(|v| v.as_array())
        .into_iter()
        .flatten()
    {
        let parts = content
            .get("parts")
            .and_then(|v| v.as_array())
            .filter(|p| !p.is_empty())
            .ok_or_else(|| {
                L3Error::ValidationFailed(
                    "Gemini content entries must have non-empty `parts`".into(),
                )
            })?;
        for part in parts {
            let nested = part
                .get("functionResponse")
                .and_then(|fr| fr.get("parts"))
                .and_then(|p| p.as_array());
            for candidate in std::iter::once(part).chain(nested.into_iter().flatten()) {
                let image = candidate
                    .get("inlineData")
                    .or_else(|| candidate.get("fileData"));
                let Some(image) = image else { continue };
                if content["role"] != "user" {
                    return Err(L3Error::ValidationFailed(
                        "Gemini image parts may only appear in user contents".into(),
                    ));
                }
                check_image_mime(
                    image["mimeType"].as_str(),
                    &[
                        "image/png",
                        "image/jpeg",
                        "image/webp",
                        "image/heic",
                        "image/heif",
                        "application/pdf",
                        "audio/mpeg",
                        "audio/wav",
                        "audio/ogg",
                        "audio/mp4",
                        "audio/webm",
                        "audio/flac",
                    ],
                    "Gemini media part",
                )?;
                let payload = if candidate.get("inlineData").is_some() {
                    image["data"].as_str()
                } else {
                    image["fileUri"].as_str()
                };
                if payload.map_or(true, str::is_empty) {
                    return Err(L3Error::ValidationFailed(
                        "Gemini image part has no data or fileUri".into(),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn is_positive_duration_s(s: &str) -> bool {
    let Some(num) = s.strip_suffix('s') else {
        return false;
    };
    let mut parts = num.split('.');
    let valid_chars = match (parts.next(), parts.next(), parts.next()) {
        (Some(whole), None, None) => !whole.is_empty() && whole.bytes().all(|b| b.is_ascii_digit()),
        (Some(whole), Some(frac), None) => {
            !whole.is_empty()
                && !frac.is_empty()
                && whole.bytes().all(|b| b.is_ascii_digit())
                && frac.bytes().all(|b| b.is_ascii_digit())
        }
        _ => false,
    };
    valid_chars && num.bytes().any(|b| matches!(b, b'1'..=b'9'))
}

/// Checks the parsed request body.
pub(crate) fn validate(obj: &serde_json::Map<String, serde_json::Value>) -> Result<(), L3Error> {
    let is_create_cache = obj.contains_key("model")
        && obj.contains_key("systemInstruction")
        && !obj.contains_key("generationConfig")
        && !obj.contains_key("cachedContent");
    let has_cache_ref = obj
        .get("cachedContent")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.trim().is_empty());

    if is_create_cache {
        if obj.contains_key("contents") {
            validate_contents(obj.get("contents"))?;
        }
    } else {
        if has_cache_ref {
            for forbidden in ["systemInstruction", "tools", "toolConfig"] {
                if obj.contains_key(forbidden) {
                    return Err(L3Error::ValidationFailed(format!(
                        "Gemini request with `cachedContent` must not include `{forbidden}`"
                    )));
                }
            }
        }
        if (!has_cache_ref && !obj.contains_key("systemInstruction"))
            || !obj.contains_key("contents")
            || !obj.contains_key("generationConfig")
        {
            return Err(L3Error::ValidationFailed(
                "Gemini GenerateContent payload missing required top-level fields".into(),
            ));
        }
        validate_contents(obj.get("contents"))?;
    }
    if let Some(ttl_val) = obj.get("ttl") {
        let ttl_ok = ttl_val.as_str().is_some_and(is_positive_duration_s);
        if !ttl_ok {
            return Err(L3Error::ValidationFailed(
                "Gemini cached content `ttl` must be a positive duration string ending in `s`"
                    .into(),
            ));
        }
    }
    if let Some(gc) = obj.get("generationConfig") {
        if let Some(schema) = gc.get("responseJsonSchema") {
            if !schema.is_object() {
                return Err(L3Error::ValidationFailed(
                    "Gemini `generationConfig.responseJsonSchema` must be a JSON object".into(),
                ));
            }
        }
    }
    if let Some(tc) = obj.get("toolConfig") {
        if !tc.is_object() {
            return Err(L3Error::ValidationFailed(
                "Gemini `toolConfig` must be a JSON object".into(),
            ));
        }
    }
    if let Some(tools_val) = obj.get("tools") {
        let tools = tools_val
            .as_array()
            .ok_or_else(|| L3Error::ValidationFailed("Gemini `tools` must be an array".into()))?;
        let mut names = Vec::new();
        for tool in tools {
            let decls = match tool.get("functionDeclarations") {
                None => None,
                Some(serde_json::Value::Array(d)) => Some(d),
                Some(_) => {
                    return Err(L3Error::ValidationFailed(
                        "Gemini `functionDeclarations` must be an array".into(),
                    ))
                }
            };
            for decl in decls.into_iter().flatten() {
                names.push(decl.get("name").and_then(|v| v.as_str()).unwrap_or(""));
                if let Some(params) = decl.get("parameters") {
                    validate_object_schema(
                        Some(params),
                        "Gemini function parameters",
                        SchemaTypeCase::Insensitive,
                    )?;
                }
            }
        }
        validate_tool_names(&names, ToolNameRule::Gemini, "Gemini")?;
    }
    Ok(())
}
