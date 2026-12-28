//! Request checks shared by the providers' `validate` modules.

use crate::l3::L3Error;
use std::collections::HashSet;

/// Checks an image block against each provider's shape. `allowed_mime` lists the MIME
/// types the provider takes.
pub(crate) fn check_image_mime(
    mime: Option<&str>,
    allowed: &[&str],
    what: &str,
) -> Result<(), L3Error> {
    match mime {
        Some(m) if allowed.contains(&m) => Ok(()),
        other => Err(L3Error::ValidationFailed(format!(
            "{what} has unsupported media type {other:?}"
        ))),
    }
}

/// Validates a strict credential-free printable ASCII `https://` URL without spaces,
/// CRLF, or backslashes, matching `crate::media::validate_image_url` rules plus backslash
/// rejection.
pub(crate) fn check_https_url(url: Option<&str>, what: &str) -> Result<(), L3Error> {
    let u =
        url.ok_or_else(|| L3Error::ValidationFailed(format!("{what} must be an https:// URL")))?;
    if u.len() > crate::media::MAX_IMAGE_URL_LEN {
        return Err(L3Error::ValidationFailed(format!(
            "{what} exceeds maximum length of {} bytes",
            crate::media::MAX_IMAGE_URL_LEN
        )));
    }
    let rest = u
        .strip_prefix("https://")
        .ok_or_else(|| L3Error::ValidationFailed(format!("{what} must start with `https://`")))?;
    if !u.bytes().all(|b| (0x21..0x7f).contains(&b) && b != b'\\') {
        return Err(L3Error::ValidationFailed(format!(
            "{what} must be printable ASCII without spaces, control characters, or backslashes"
        )));
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() {
        return Err(L3Error::ValidationFailed(format!("{what} has no host")));
    }
    if authority.contains('@') {
        return Err(L3Error::ValidationFailed(format!(
            "{what} must not carry credentials (user:pass@)"
        )));
    }
    Ok(())
}

pub(crate) fn check_image_url(
    url: Option<&str>,
    data_url_ok: bool,
    what: &str,
) -> Result<(), L3Error> {
    if let Some(u) = url {
        if u.starts_with("https://") {
            return check_https_url(Some(u), what);
        }
        if data_url_ok
            && crate::media::parse_data_url(u).is_some_and(|(m, d)| {
                crate::media::WIRE_IMAGE_MIME_TYPES.contains(&m) && !d.is_empty()
            })
        {
            return Ok(());
        }
    }
    Err(L3Error::ValidationFailed(format!(
        "{what} must be an https:// URL{}",
        if data_url_ok {
            " or a base64 image data: URL"
        } else {
            ""
        }
    )))
}

#[derive(Clone, Copy)]
pub(crate) enum ToolNameRule {
    /// Anthropic and OpenAI: `^[a-zA-Z0-9_-]{1,64}$`.
    Standard,
    /// Gemini: starts with a letter or underscore; `[a-zA-Z0-9_.:-]`, at most 128.
    Gemini,
}

pub(crate) fn validate_tool_names(
    names: &[&str],
    rule: ToolNameRule,
    provider: &str,
) -> Result<(), L3Error> {
    let mut seen = HashSet::new();
    for name in names {
        let valid = match rule {
            ToolNameRule::Standard => {
                (1..=64).contains(&name.len())
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            }
            ToolNameRule::Gemini => {
                (1..=128).contains(&name.len())
                    && name
                        .bytes()
                        .next()
                        .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
                    && name.bytes().all(|b| {
                        b.is_ascii_alphanumeric()
                            || b == b'_'
                            || b == b'.'
                            || b == b':'
                            || b == b'-'
                    })
            }
        };
        if !valid {
            return Err(L3Error::ValidationFailed(format!(
                "{provider} tool name {name:?} is not a valid tool name"
            )));
        }
        if !seen.insert(*name) {
            return Err(L3Error::ValidationFailed(format!(
                "{provider} tool name {name:?} is declared more than once"
            )));
        }
    }
    Ok(())
}

/// How strictly the schema's `type` keyword is compared with `"object"`.
#[derive(Clone, Copy)]
pub(crate) enum SchemaTypeCase {
    /// Anthropic and OpenAI (JSON Schema): exactly `"object"`.
    Exact,
    /// Gemini (OpenAPI subset): `"OBJECT"` and `"object"` are both accepted.
    Insensitive,
}

pub(crate) fn validate_object_schema(
    schema: Option<&serde_json::Value>,
    what: &str,
    case: SchemaTypeCase,
) -> Result<(), L3Error> {
    let obj = schema
        .and_then(|v| v.as_object())
        .ok_or_else(|| L3Error::ValidationFailed(format!("{what} must be a JSON object schema")))?;
    let type_ok = match (obj.get("type").and_then(|v| v.as_str()), case) {
        (Some(t), SchemaTypeCase::Exact) => t == "object",
        (Some(t), SchemaTypeCase::Insensitive) => t.eq_ignore_ascii_case("object"),
        (None, _) => false,
    };
    if !type_ok {
        return Err(L3Error::ValidationFailed(format!(
            "{what} must have `type: \"object\"`, got {:?}",
            obj.get("type")
        )));
    }
    if obj.get("properties").is_some_and(|p| !p.is_object()) {
        return Err(L3Error::ValidationFailed(format!(
            "{what} `properties` must be a JSON object"
        )));
    }
    Ok(())
}

/// Checks that a message list starts with `first` and alternates `first`/`second` roles.
pub(crate) fn validate_alternating_roles(
    messages: Option<&serde_json::Value>,
    role_key: &str,
    first: &str,
    second: &str,
    provider: &str,
) -> Result<(), L3Error> {
    let mut expected = first;
    for msg in messages.and_then(|v| v.as_array()).into_iter().flatten() {
        let role = msg.get(role_key).and_then(|v| v.as_str()).unwrap_or("");
        if role != expected {
            return Err(L3Error::ValidationFailed(format!(
                "{provider} messages must start with `{first}` and alternate roles; found `{role}` where `{expected}` was expected"
            )));
        }
        expected = if expected == first { second } else { first };
    }
    Ok(())
}
