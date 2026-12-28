//! Checks an Anthropic Messages API request body.

use super::capabilities::anthropic_model_uses_budget_thinking;
use crate::l3::L3Error;
use crate::providers::check::*;

/// Most image blocks one Anthropic request may carry (100 on models with a 200k-token
/// window; the API rejects more).
const ANTHROPIC_MAX_IMAGES: usize = 600;

/// Anthropic `image` or `document` (PDF) block: base64 with an allowed `media_type` and data, or an https URL.
fn validate_anthropic_image(block: &serde_json::Value) -> Result<(), L3Error> {
    let is_doc = block["type"] == "document";
    let src = &block["source"];
    match src["type"].as_str() {
        Some("base64") => {
            let allowed: &[&str] = if is_doc {
                &crate::media::WIRE_DOCUMENT_MIME_TYPES
            } else {
                &crate::media::WIRE_IMAGE_MIME_TYPES
            };
            check_image_mime(
                src["media_type"].as_str(),
                allowed,
                if is_doc {
                    "Anthropic document"
                } else {
                    "Anthropic image"
                },
            )?;
            if src["data"].as_str().map_or(true, str::is_empty) {
                return Err(L3Error::ValidationFailed(
                    "Anthropic base64 media block has no data".into(),
                ));
            }
            Ok(())
        }
        Some("url") => check_image_url(src["url"].as_str(), false, "Anthropic media url"),
        other => Err(L3Error::ValidationFailed(format!(
            "Anthropic media source type {other:?} is not `base64` or `url`"
        ))),
    }
}

/// Counts Anthropic `cache_control` blocks ONLY at valid top-level provider breakpoint sites:
/// `tools[*].cache_control`, `system[*].cache_control`, and `messages[*].content[*].cache_control`.
fn count_anthropic_breakpoint_sites(obj: &serde_json::Map<String, serde_json::Value>) -> usize {
    let mut count = 0usize;
    if let Some(serde_json::Value::Array(tools)) = obj.get("tools") {
        for tool in tools {
            if tool
                .as_object()
                .is_some_and(|m| m.contains_key("cache_control"))
            {
                count += 1;
            }
        }
    }
    if let Some(serde_json::Value::Array(system)) = obj.get("system") {
        for block in system {
            if block
                .as_object()
                .is_some_and(|m| m.contains_key("cache_control"))
            {
                count += 1;
            }
        }
    }
    if let Some(serde_json::Value::Array(messages)) = obj.get("messages") {
        for msg in messages {
            if let Some(serde_json::Value::Array(content)) = msg.get("content") {
                for block in content {
                    if block
                        .as_object()
                        .is_some_and(|m| m.contains_key("cache_control"))
                    {
                        count += 1;
                    }
                }
            }
        }
    }
    count
}

/// Checks the parsed request body. `reported_breakpoints` is the lowering's own count.
pub(crate) fn validate(
    obj: &serde_json::Map<String, serde_json::Value>,
    reported_breakpoints: usize,
) -> Result<(), L3Error> {
    if (!obj.contains_key("model") && !obj.contains_key("anthropic_version"))
        || !obj.contains_key("max_tokens")
        || !obj.contains_key("system")
        || !obj.contains_key("messages")
    {
        return Err(L3Error::ValidationFailed(
            "Anthropic payload missing required top-level fields".into(),
        ));
    }
    if obj
        .get("messages")
        .and_then(|v| v.as_array())
        .map_or(true, Vec::is_empty)
    {
        return Err(L3Error::EmptyConversation);
    }
    if let Some(thinking) = obj.get("thinking") {
        match thinking.get("type").and_then(|v| v.as_str()) {
            Some("adaptive") => {
                if thinking.get("budget_tokens").is_some() {
                    return Err(L3Error::ValidationFailed(
                        "Anthropic adaptive thinking does not take `budget_tokens`".into(),
                    ));
                }
            }
            Some("disabled") => {}
            Some("enabled") => {
                let budget = thinking
                    .get("budget_tokens")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0);
                let max_tokens = obj.get("max_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
                if budget < 1024 {
                    return Err(L3Error::InvalidGenerationBudget(format!(
                        "Anthropic thinking.budget_tokens ({budget}) must be at least 1024"
                    )));
                }
                if max_tokens <= budget {
                    return Err(L3Error::InvalidGenerationBudget(format!(
                                "Anthropic max_tokens ({max_tokens}) must exceed thinking.budget_tokens ({budget})"
                            )));
                }
            }
            other => {
                return Err(L3Error::ValidationFailed(format!(
                    "Anthropic thinking.type {other:?} is not `adaptive`, `enabled` or `disabled`"
                )));
            }
        }
    }
    if obj.contains_key("temperature") && obj.contains_key("top_p") {
        return Err(L3Error::ValidationFailed(
            "Anthropic does not accept both `temperature` and `top_p` in the same request".into(),
        ));
    }
    let thinks = obj
        .get("thinking")
        .is_some_and(|t| t["type"].as_str() != Some("disabled"));
    if thinks
        && obj
            .get("temperature")
            .is_some_and(|t| t.as_f64() != Some(1.0))
    {
        return Err(L3Error::ValidationFailed(
            "Anthropic extended thinking requires temperature to be unset or 1".into(),
        ));
    }
    if thinks {
        if obj.contains_key("top_k") {
            return Err(L3Error::ValidationFailed(
                "Anthropic extended thinking does not support `top_k`".into(),
            ));
        }
        let is_adaptive = obj
            .get("thinking")
            .and_then(|t| t.get("type"))
            .and_then(|v| v.as_str())
            == Some("adaptive");
        if let Some(top_p) = obj.get("top_p") {
            if is_adaptive {
                return Err(L3Error::ValidationFailed(
                    "Anthropic adaptive thinking does not support `top_p`".into(),
                ));
            }
            let valid = top_p.as_f64().is_some_and(|p| (0.95..=1.0).contains(&p));
            if !valid {
                return Err(L3Error::ValidationFailed(
                    "Anthropic extended thinking requires `top_p` in 0.95..=1.0".into(),
                ));
            }
        }
        if let Some(tc_type) = obj
            .get("tool_choice")
            .and_then(|v| v.get("type"))
            .and_then(|v| v.as_str())
        {
            if matches!(tc_type, "any" | "tool") {
                return Err(L3Error::ValidationFailed(
                    "Anthropic extended thinking does not support forced tool_choice (`any` or `tool`)".into(),
                ));
            }
        }
    }
    if obj.contains_key("tool_choice") {
        let has_tools = obj
            .get("tools")
            .and_then(|v| v.as_array())
            .is_some_and(|t| !t.is_empty());
        if !has_tools {
            return Err(L3Error::ValidationFailed(
                "Anthropic `tool_choice` requires a non-empty `tools` array".into(),
            ));
        }
    }
    validate_alternating_roles(
        obj.get("messages"),
        "role",
        "user",
        "assistant",
        "Anthropic",
    )?;
    // Claude 4.6 and later, and any active thinking request, reject assistant prefill with a 400.
    let model = obj.get("model").and_then(|v| v.as_str()).unwrap_or("");
    let last_role = obj["messages"]
        .as_array()
        .and_then(|m| m.last())
        .and_then(|m| m["role"].as_str());
    if last_role == Some("assistant") && (thinks || !anthropic_model_uses_budget_thinking(model)) {
        return Err(L3Error::ValidationFailed(format!(
            "Anthropic conversation must end with a user message: '{model}' does not support assistant prefill"
        )));
    }
    let mut image_count = 0usize;
    for msg in obj["messages"].as_array().into_iter().flatten() {
        let content = msg
            .get("content")
            .and_then(|v| v.as_array())
            .filter(|c| !c.is_empty())
            .ok_or_else(|| {
                L3Error::ValidationFailed(
                    "Anthropic message content must be a non-empty array".into(),
                )
            })?;
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("");
        for block in content {
            let block_type = block.get("type").and_then(|v| v.as_str());
            if matches!(block_type, Some("thinking" | "redacted_thinking"))
                && block.get("cache_control").is_some()
            {
                return Err(L3Error::ValidationFailed(
                    "Anthropic `cache_control` cannot be placed on `thinking` or `redacted_thinking` blocks".into(),
                ));
            }
            let nested = block
                .get("content")
                .and_then(|v| v.as_array())
                .filter(|_| block["type"] == "tool_result");
            let images = std::iter::once(block)
                .chain(nested.into_iter().flatten())
                .filter(|b| b["type"] == "image" || b["type"] == "document");
            for image in images {
                if role != "user" {
                    return Err(L3Error::ValidationFailed(
                        "Anthropic image and document blocks may only appear in user messages"
                            .into(),
                    ));
                }
                validate_anthropic_image(image)?;
                if image["type"] == "image" {
                    image_count += 1;
                }
            }
            if let Some(nested) = nested {
                for inner in nested {
                    match inner["type"].as_str() {
                                Some("image") | Some("document") => {}
                                Some("text")
                                    if inner["text"]
                                        .as_str()
                                        .is_some_and(|t| !t.trim().is_empty()) => {}
                                _ => {
                                    return Err(L3Error::ValidationFailed(
                                        "Anthropic tool_result content holds only non-empty text, image, and document blocks".into(),
                                    ))
                                }
                            }
                }
            }
            if block.get("type").and_then(|v| v.as_str()) == Some("tool_use")
                && !block.get("input").is_some_and(|v| v.is_object())
            {
                return Err(L3Error::ValidationFailed(
                    "Anthropic tool_use `input` must be a JSON object".into(),
                ));
            }
            if block.get("type").and_then(|v| v.as_str()) == Some("text")
                && block
                    .get("text")
                    .and_then(|v| v.as_str())
                    .map_or(true, |t| t.trim().is_empty())
            {
                return Err(L3Error::ValidationFailed(
                    "Anthropic text content blocks must contain non-whitespace text".into(),
                ));
            }
        }
    }
    if image_count > ANTHROPIC_MAX_IMAGES {
        return Err(L3Error::ValidationFailed(format!(
            "Anthropic request carries {image_count} images; the limit is {ANTHROPIC_MAX_IMAGES}"
        )));
    }
    let system_ok = match obj.get("system") {
        Some(serde_json::Value::String(t)) => !t.trim().is_empty(),
        Some(serde_json::Value::Array(blocks)) => {
            !blocks.is_empty()
                && blocks.iter().all(|blk| {
                    blk.get("text")
                        .and_then(|v| v.as_str())
                        .is_some_and(|t| !t.trim().is_empty())
                })
        }
        _ => false,
    };
    if !system_ok {
        return Err(L3Error::ValidationFailed(
            "Anthropic system blocks must contain non-whitespace text".into(),
        ));
    }
    let mut declared_mcp_servers = std::collections::HashSet::new();
    if let Some(servers_val) = obj.get("mcp_servers") {
        let servers = servers_val.as_array().ok_or_else(|| {
            L3Error::ValidationFailed("Anthropic `mcp_servers` must be an array".into())
        })?;
        for server in servers {
            let srv_obj = server.as_object().ok_or_else(|| {
                L3Error::ValidationFailed("Anthropic `mcp_servers` entry must be an object".into())
            })?;
            let name = srv_obj
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    L3Error::ValidationFailed(
                        "Anthropic `mcp_servers` entry must have a non-empty `name`".into(),
                    )
                })?;
            if srv_obj.get("type").and_then(|v| v.as_str()) != Some("url") {
                return Err(L3Error::ValidationFailed(
                    "Anthropic `mcp_servers` entry must have `type: \"url\"`".into(),
                ));
            }
            let url = srv_obj.get("url").and_then(|v| v.as_str()).unwrap_or("");
            if !url.starts_with("https://") {
                return Err(L3Error::ValidationFailed(
                    "Anthropic `mcp_servers` entry `url` must start with `https://`".into(),
                ));
            }
            declared_mcp_servers.insert(name);
        }
    }
    if let Some(tools_val) = obj.get("tools") {
        let tools = tools_val.as_array().ok_or_else(|| {
            L3Error::ValidationFailed("Anthropic `tools` must be an array".into())
        })?;
        let mut names = Vec::with_capacity(tools.len());
        for tool in tools {
            match tool.get("type").and_then(|v| v.as_str()) {
                Some("web_search_20250305") => {
                    let has_allowed = tool
                        .get("allowed_domains")
                        .and_then(|v| v.as_array())
                        .is_some_and(|a| !a.is_empty());
                    let has_blocked = tool
                        .get("blocked_domains")
                        .and_then(|v| v.as_array())
                        .is_some_and(|a| !a.is_empty());
                    if has_allowed && has_blocked {
                        return Err(L3Error::ValidationFailed(
                            "Anthropic web_search_20250305 cannot specify both `allowed_domains` and `blocked_domains`".into(),
                        ));
                    }
                    continue;
                }
                Some("code_execution_20250522") => continue,
                Some("mcp_toolset") => {
                    let srv_name = tool
                        .get("mcp_server_name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.trim().is_empty())
                        .ok_or_else(|| {
                            L3Error::ValidationFailed(
                                "Anthropic mcp_toolset must specify non-empty `mcp_server_name`"
                                    .into(),
                            )
                        })?;
                    if !declared_mcp_servers.contains(srv_name) {
                        return Err(L3Error::ValidationFailed(format!(
                            "Anthropic mcp_toolset references undeclared mcp_server_name '{srv_name}'"
                        )));
                    }
                    continue;
                }
                _ => {}
            }
            names.push(tool.get("name").and_then(|v| v.as_str()).unwrap_or(""));
            validate_object_schema(
                tool.get("input_schema"),
                "Anthropic input_schema",
                SchemaTypeCase::Exact,
            )?;
        }
        validate_tool_names(&names, ToolNameRule::Standard, "Anthropic")?;
    }
    let bp = count_anthropic_breakpoint_sites(obj);
    if bp > 4 {
        return Err(L3Error::ValidationFailed(format!(
            "Anthropic cache_control count ({bp}) exceeds limit of 4"
        )));
    }
    if bp != reported_breakpoints {
        return Err(L3Error::ValidationFailed(format!(
            "Anthropic cache_breakpoints_used ({reported_breakpoints}) != actual ({bp})"
        )));
    }
    Ok(())
}
