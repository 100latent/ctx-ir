//! Checks an OpenAI Chat Completions or Responses request body.

use crate::l0::ProviderTarget;
use crate::l3::L3Error;
use crate::providers::check::*;
use crate::replay::is_encrypted_reasoning_item;

/// OpenAI message content: a string, or an array of text and image parts (Chat
/// Completions `text` / `image_url`, Responses `input_text` / `input_image`), images only
/// in user messages and (Responses) `function_call_output` items.
fn validate_openai_content<'a>(
    provider: ProviderTarget,
    items: impl Iterator<Item = &'a serde_json::Value>,
) -> Result<(), L3Error> {
    let (text_type, image_type) = if provider == ProviderTarget::OpenAI {
        ("text", "image_url")
    } else {
        ("input_text", "input_image")
    };
    for item in items {
        // Goes back exactly as OpenAI sent it, and OpenAI sends `"content": []`.
        if provider == ProviderTarget::OpenAiResponses && is_encrypted_reasoning_item(item) {
            continue;
        }
        let is_output = item["type"] == "function_call_output";
        let field = if is_output { "output" } else { "content" };
        let Some(parts) = item.get(field).and_then(|c| c.as_array()) else {
            continue;
        };
        if is_output && provider == ProviderTarget::OpenAI {
            return Err(L3Error::ValidationFailed(
                "Chat Completions has no function_call_output items".into(),
            ));
        }
        if parts.is_empty() {
            return Err(L3Error::ValidationFailed(
                "OpenAI content arrays must not be empty".into(),
            ));
        }
        for part in parts {
            let ty = part["type"].as_str().unwrap_or("");
            if ty == text_type {
                if part["text"].as_str().is_none() {
                    return Err(L3Error::ValidationFailed(
                        "OpenAI text part has no `text`".into(),
                    ));
                }
            } else if ty == image_type {
                if item["role"] != "user" && !is_output {
                    return Err(L3Error::ValidationFailed(
                        "OpenAI image parts may only appear in user messages and function call outputs".into(),
                    ));
                }
                let (url, detail) = if provider == ProviderTarget::OpenAI {
                    (&part["image_url"]["url"], &part["image_url"]["detail"])
                } else {
                    (&part["image_url"], &part["detail"])
                };
                check_image_url(url.as_str(), true, "OpenAI image url")?;
                if !matches!(
                    detail.as_str(),
                    None | Some("low" | "high" | "auto" | "original")
                ) {
                    return Err(L3Error::ValidationFailed(format!(
                        "OpenAI image detail {detail} is not low, high, auto or original"
                    )));
                }
            } else if (provider == ProviderTarget::OpenAI && ty == "file")
                || (provider == ProviderTarget::OpenAiResponses && ty == "input_file")
            {
                if item["role"] != "user" && !is_output {
                    return Err(L3Error::ValidationFailed(
                        "OpenAI file parts may only appear in user messages and function call outputs".into(),
                    ));
                }
            } else if provider == ProviderTarget::OpenAI && ty == "input_audio" {
                if item["role"] != "user" {
                    return Err(L3Error::ValidationFailed(
                        "OpenAI input_audio parts may only appear in user messages".into(),
                    ));
                }
                let fmt = part["input_audio"]["format"].as_str().unwrap_or("");
                if !matches!(fmt, "wav" | "mp3")
                    || part["input_audio"]["data"]
                        .as_str()
                        .map_or(true, str::is_empty)
                {
                    return Err(L3Error::ValidationFailed(
                        "OpenAI input_audio requires non-empty data and format wav or mp3".into(),
                    ));
                }
            } else {
                return Err(L3Error::ValidationFailed(format!(
                    "OpenAI content part type {ty:?} is not `{text_type}` or `{image_type}`"
                )));
            }
        }
    }
    Ok(())
}

/// Checks the parsed request body for `provider` (`OpenAI` or `OpenAiResponses`).
pub(crate) fn validate(
    provider: ProviderTarget,
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Result<(), L3Error> {
    let items_key = if provider == ProviderTarget::OpenAI {
        "messages"
    } else {
        "input"
    };
    if !obj.contains_key("model") || !obj.contains_key(items_key) {
        return Err(L3Error::ValidationFailed(
            "OpenAI payload missing required top-level fields".into(),
        ));
    }
    if provider == ProviderTarget::OpenAiResponses && !obj.contains_key("max_output_tokens") {
        return Err(L3Error::ValidationFailed(
            "OpenAI Responses payload missing `max_output_tokens`".into(),
        ));
    }
    if obj
        .get(items_key)
        .and_then(|v| v.as_array())
        .map_or(true, Vec::is_empty)
    {
        return Err(L3Error::EmptyConversation);
    }
    validate_openai_content(provider, obj[items_key].as_array().into_iter().flatten())?;
    if let Some(tools_val) = obj.get("tools") {
        let tools = tools_val
            .as_array()
            .ok_or_else(|| L3Error::ValidationFailed("OpenAI `tools` must be an array".into()))?;
        let mut names = Vec::with_capacity(tools.len());
        for tool in tools {
            let tool_obj = tool.as_object().ok_or_else(|| {
                L3Error::ValidationFailed("OpenAI tool entry must be a JSON object".into())
            })?;
            let ty = tool_obj.get("type").and_then(|v| v.as_str());
            if provider == ProviderTarget::OpenAiResponses
                && matches!(
                    ty,
                    Some("web_search" | "code_interpreter" | "file_search" | "mcp")
                )
            {
                continue;
            }
            if ty != Some("function") {
                return Err(L3Error::ValidationFailed(
                    "OpenAI tool entry must have `type: \"function\"`".into(),
                ));
            }
            let fn_obj = if provider == ProviderTarget::OpenAI {
                tool_obj
                    .get("function")
                    .and_then(|v| v.as_object())
                    .ok_or_else(|| {
                        L3Error::ValidationFailed(
                            "OpenAI tool entry must contain a `function` object".into(),
                        )
                    })?
            } else {
                tool_obj
            };
            if fn_obj
                .get("name")
                .and_then(|v| v.as_str())
                .map_or(true, |s| s.trim().is_empty())
            {
                return Err(L3Error::ValidationFailed(
                    "OpenAI function tool must have non-empty `name`".into(),
                ));
            }
            validate_object_schema(
                fn_obj.get("parameters"),
                "OpenAI function parameters",
                SchemaTypeCase::Exact,
            )?;
            names.push(fn_obj.get("name").and_then(|v| v.as_str()).unwrap_or(""));
        }
        validate_tool_names(&names, ToolNameRule::Standard, "OpenAI")?;
    }
    Ok(())
}
