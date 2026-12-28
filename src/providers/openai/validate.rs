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
    let mut call_ids = std::collections::HashSet::new();
    let mut output_ids = std::collections::HashSet::new();
    for item in items {
        // Goes back exactly as OpenAI sent it, and OpenAI sends `"content": []`.
        if provider == ProviderTarget::OpenAiResponses && is_encrypted_reasoning_item(item) {
            continue;
        }
        let item_type = item.get("type").and_then(|v| v.as_str());
        let is_output = item_type == Some("function_call_output");
        if is_output && provider == ProviderTarget::OpenAI {
            return Err(L3Error::ValidationFailed(
                "Chat Completions has no function_call_output items".into(),
            ));
        }
        if provider == ProviderTarget::OpenAiResponses {
            match item_type {
                Some("function_call") => {
                    let call_id = item
                        .get("call_id")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            L3Error::ValidationFailed(
                                "OpenAI Responses function_call requires non-empty `call_id`"
                                    .into(),
                            )
                        })?;
                    if item
                        .get("name")
                        .and_then(|v| v.as_str())
                        .map_or(true, |s| s.trim().is_empty())
                    {
                        return Err(L3Error::ValidationFailed(
                            "OpenAI Responses function_call requires non-empty `name`".into(),
                        ));
                    }
                    if !item.get("arguments").is_some_and(|v| v.is_string()) {
                        return Err(L3Error::ValidationFailed(
                            "OpenAI Responses function_call requires string `arguments`".into(),
                        ));
                    }
                    call_ids.insert(call_id);
                    continue;
                }
                Some("function_call_output") => {
                    let call_id = item
                        .get("call_id")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            L3Error::ValidationFailed(
                                "OpenAI Responses function_call_output requires non-empty `call_id`"
                                    .into(),
                            )
                        })?;
                    if !item
                        .get("output")
                        .is_some_and(|v| v.is_string() || v.is_array())
                    {
                        return Err(L3Error::ValidationFailed(
                            "OpenAI Responses function_call_output requires string or array `output`".into(),
                        ));
                    }
                    output_ids.insert(call_id);
                }
                _ => {}
            }
        } else {
            if let Some(tool_calls) = item.get("tool_calls") {
                let calls = tool_calls.as_array().ok_or_else(|| {
                    L3Error::ValidationFailed(
                        "OpenAI Chat Completions `tool_calls` must be an array".into(),
                    )
                })?;
                for call in calls {
                    let id = call
                        .get("id")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            L3Error::ValidationFailed(
                                "OpenAI Chat Completions tool_call requires non-empty `id`".into(),
                            )
                        })?;
                    if call.get("type").and_then(|v| v.as_str()) != Some("function") {
                        return Err(L3Error::ValidationFailed(
                            "OpenAI Chat Completions tool_call must have `type: \"function\"`"
                                .into(),
                        ));
                    }
                    let func = call
                        .get("function")
                        .and_then(|v| v.as_object())
                        .ok_or_else(|| {
                            L3Error::ValidationFailed(
                                "OpenAI Chat Completions tool_call requires `function` object"
                                    .into(),
                            )
                        })?;
                    if func
                        .get("name")
                        .and_then(|v| v.as_str())
                        .map_or(true, |s| s.trim().is_empty())
                    {
                        return Err(L3Error::ValidationFailed(
                            "OpenAI Chat Completions tool_call function requires non-empty `name`"
                                .into(),
                        ));
                    }
                    if !func.get("arguments").is_some_and(|v| v.is_string()) {
                        return Err(L3Error::ValidationFailed(
                            "OpenAI Chat Completions tool_call function requires string `arguments`"
                                .into(),
                        ));
                    }
                    call_ids.insert(id);
                }
            }
            if item.get("role").and_then(|v| v.as_str()) == Some("tool") {
                let id = item
                    .get("tool_call_id")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .ok_or_else(|| {
                        L3Error::ValidationFailed(
                            "OpenAI Chat Completions tool message requires non-empty `tool_call_id`"
                                .into(),
                        )
                    })?;
                output_ids.insert(id);
            }
        }
        let field = if is_output { "output" } else { "content" };
        let Some(parts) = item.get(field).and_then(|c| c.as_array()) else {
            continue;
        };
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
            } else if provider == ProviderTarget::OpenAI && ty == "file" {
                if item["role"] != "user" {
                    return Err(L3Error::ValidationFailed(
                        "OpenAI file parts may only appear in user messages".into(),
                    ));
                }
                let file_obj = part.get("file").and_then(|v| v.as_object());
                let ok = file_obj.is_some_and(|f| {
                    f.get("file_data")
                        .and_then(|v| v.as_str())
                        .is_some_and(|s| !s.is_empty())
                        || f.get("file_id")
                            .and_then(|v| v.as_str())
                            .is_some_and(|s| !s.is_empty())
                });
                if !ok {
                    return Err(L3Error::ValidationFailed(
                        "OpenAI file part requires non-empty `file.file_data` or `file.file_id`"
                            .into(),
                    ));
                }
            } else if provider == ProviderTarget::OpenAiResponses && ty == "input_file" {
                if item["role"] != "user" && !is_output {
                    return Err(L3Error::ValidationFailed(
                        "OpenAI file parts may only appear in user messages and function call outputs".into(),
                    ));
                }
                let has_data = part
                    .get("file_data")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.is_empty());
                let has_url = part
                    .get("file_url")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| s.starts_with("https://"));
                let has_id = part
                    .get("file_id")
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.is_empty());
                if !has_data && !has_url && !has_id {
                    return Err(L3Error::ValidationFailed(
                        "OpenAI Responses input_file requires non-empty `file_data`, https:// `file_url`, or `file_id`".into(),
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
    if call_ids != output_ids {
        return Err(L3Error::ValidationFailed(
            "OpenAI tool call IDs and tool output IDs do not match".into(),
        ));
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
    let has_conversation = obj[items_key]
        .as_array()
        .into_iter()
        .flatten()
        .any(|item| !matches!(item["role"].as_str(), Some("system" | "developer")));
    if !has_conversation {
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
                if ty == Some("file_search") {
                    let valid = tool_obj
                        .get("vector_store_ids")
                        .and_then(|v| v.as_array())
                        .is_some_and(|arr| {
                            !arr.is_empty()
                                && arr
                                    .iter()
                                    .all(|id| id.as_str().is_some_and(|s| !s.trim().is_empty()))
                        });
                    if !valid {
                        return Err(L3Error::ValidationFailed(
                            "OpenAI Responses file_search requires a non-empty `vector_store_ids` array".into(),
                        ));
                    }
                }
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
