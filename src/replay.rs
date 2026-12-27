//! What a provider wants back from its own earlier replies.
//!
//! Reasoning models return opaque state next to their answers and expect it in the next
//! request. ctx-ir keeps that state as [`TurnPartRole::AssistantReasoning`] parts, in one
//! of these shapes by `origin`:
//!
//! | Origin | `redacted` | `signature` | Atom | Sent as |
//! |---|---|---|---|---|
//! | `Anthropic` | false | the signature | thinking text | a `thinking` block |
//! | `Anthropic` | true | none | opaque payload | a `redacted_thinking` block |
//! | `OpenAiResponses` | true | none | the whole reasoning item, as JSON | that item |
//! | `OpenAiResponses` | false | a message `phase` | empty | `phase` on the next message |
//! | `OpenAiResponses` | false | a call's arguments as written | empty | the next call's `arguments`, if they mean the same |
//! | `Gemini` | false | a thought signature | empty | `thoughtSignature` on the next part |
//! | `Gemini` | true | none | a whole signed text part, as JSON | that part |
//!
//! State that belongs to the part after it ("bound" state) is sent only when an assistant
//! part of the same turn directly follows. Any other shape, such as a readable reasoning
//! summary with no signature, is for the application to show and is never sent. The same
//! goes for reasoning from Chat Completions, which has no field to return it in.
//!
//! [`crate::response`] builds these parts from provider replies, and
//! [`crate::ifc::project_turn_group`] drops every part that [`is_replayable`] refuses.

use crate::l0::{ContentAtom, ProviderTarget, TargetModelSpec, TurnPartRole};
use crate::profile::ThinkingMode;
use serde_json::Value;

/// True when a reasoning part has a shape that can be sent back to `target`: it came from
/// that provider and carries the state the provider checks. Always false for other roles.
pub fn is_replayable(role: &TurnPartRole, atom: &ContentAtom, target: ProviderTarget) -> bool {
    let TurnPartRole::AssistantReasoning {
        origin,
        signature,
        redacted,
    } = role
    else {
        return false;
    };
    if *origin != target {
        return false;
    }
    match target {
        ProviderTarget::Anthropic if !redacted => signature.as_ref().is_some_and(|s| !s.is_empty()),
        ProviderTarget::Anthropic => {
            matches!(atom, ContentAtom::Text(s) if !s.is_empty())
        }
        ProviderTarget::OpenAI => false,
        ProviderTarget::OpenAiResponses | ProviderTarget::Gemini if !redacted => {
            signature.as_ref().is_some_and(|s| !s.is_empty())
        }
        ProviderTarget::OpenAiResponses => {
            matches!(atom, ContentAtom::TypedJson(v) if is_encrypted_reasoning_item(v))
        }
        ProviderTarget::Gemini => {
            matches!(atom, ContentAtom::TypedJson(v) if is_signed_text_part(v))
        }
    }
}

/// True when reasoning must not be sent once the history before it has changed. Recent
/// Claude models tie each thinking block to everything before it and can answer with a 400.
/// Anthropic's fix for a summary the caller writes is to remove the kept turns' thinking.
/// They accept assistant messages without thinking in adaptive mode. Models with a fixed
/// thinking budget do not check, and need the thinking of an open tool loop.
///
/// [`crate::Session`] applies this by itself; check it when you append a parsed reply to
/// another layout than the one it answers.
pub fn needs_unchanged_history(target: &TargetModelSpec) -> bool {
    target.provider == ProviderTarget::Anthropic
        && target.effective_capabilities().thinking == ThinkingMode::Adaptive
}

/// The string that belongs on the next assistant part (a Gemini thought signature, or a
/// Responses message phase or argument text), if this part is bound state.
pub(crate) fn bound_state(role: &TurnPartRole) -> Option<&str> {
    match role {
        TurnPartRole::AssistantReasoning {
            origin: ProviderTarget::Gemini | ProviderTarget::OpenAiResponses,
            signature: Some(s),
            redacted: false,
        } if !s.is_empty() => Some(s),
        _ => None,
    }
}

/// Like [`bound_state`], but only matches when the reasoning originated from `target`.
#[allow(dead_code)]
pub(crate) fn bound_state_for(role: &TurnPartRole, target: ProviderTarget) -> Option<&str> {
    match role {
        TurnPartRole::AssistantReasoning {
            origin,
            signature: Some(s),
            redacted: false,
        } if *origin == target
            && matches!(
                origin,
                ProviderTarget::Gemini | ProviderTarget::OpenAiResponses
            )
            && !s.is_empty() =>
        {
            Some(s)
        }
        _ => None,
    }
}

/// A Responses reasoning item that can be sent back without relying on state stored at
/// OpenAI: only the encrypted content makes it self-contained.
pub(crate) fn is_encrypted_reasoning_item(item: &Value) -> bool {
    item.as_object().is_some_and(|m| {
        m.keys().all(|k| {
            matches!(
                k.as_str(),
                "id" | "type" | "summary" | "encrypted_content" | "content" | "status"
            )
        })
    }) && item["type"] == "reasoning"
        && item["encrypted_content"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
}

/// A Gemini text part that carries its own thought signature and nothing else, so opaque
/// state can never smuggle in a call or a file.
pub(crate) fn is_signed_text_part(part: &Value) -> bool {
    part.as_object().is_some_and(|m| {
        m.keys()
            .all(|k| matches!(k.as_str(), "text" | "thought" | "thoughtSignature"))
    }) && part["text"].is_string()
        && part["thoughtSignature"]
            .as_str()
            .is_some_and(|s| !s.is_empty())
}
