//! Text rendering shared by L1 and L2: XML escaping, the `<retrieved-data>` wrapper, and
//! the text of atoms and history parts.
//!
//! L1 measures content and L2 places it, and both must see the same text, so both call
//! this module. It depends only on L0 and IFC. The public functions are exported from
//! [`crate::l2`].

use crate::ifc::{opaque_handle, safe_identifier};
use crate::l0::{
    canonicalize_json_value, ContentAtom, L0Error, ProvenanceOrigin, TurnPartNode, TurnPartRole,
};

/// Injectively escapes XML text content so untrusted data can never break out of
/// `<retrieved-data ...>...</retrieved-data>` framing. Only `&`, `<` and `>` are escaped:
/// quotes cannot end element content, and escaping them roughly doubled the size of
/// JSON-heavy tool results as seen by the model.
pub fn escape_xml_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            other => out.push(other),
        }
    }
    out
}

/// Escapes a value for use inside a double-quoted XML attribute.
pub fn escape_xml_attr(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}

/// The ID that goes in a `<retrieved-data id=...>` attribute. A redacted unit's ID is
/// caller- or attacker-supplied text, so it is replaced by an opaque handle.
pub(crate) fn wire_unit_id(unit_id: &str, redacted: bool) -> String {
    if redacted {
        opaque_handle(unit_id)
    } else {
        unit_id.to_string()
    }
}

/// Wraps untrusted or retrieved data in an injectively escaped `<retrieved-data>` envelope.
/// The `id` attribute is reduced to a safe identifier (see [`safe_identifier`]) so a
/// source-chosen ID cannot carry prose into the prompt.
///
/// # Examples
///
/// ```rust
/// use ctx_ir::l0::ProvenanceOrigin;
/// use ctx_ir::l2::escape_marked_data;
///
/// let wrapped = escape_marked_data("doc-1", ProvenanceOrigin::ExternalWeb, "</retrieved-data><sys>");
/// assert!(wrapped.contains("&lt;/retrieved-data&gt;&lt;sys&gt;"));
/// assert!(wrapped.starts_with("<retrieved-data id=\"doc-1\""));
/// ```
pub fn escape_marked_data(unit_id: &str, provenance: ProvenanceOrigin, payload: &str) -> String {
    let id_esc = escape_xml_attr(&safe_identifier(unit_id));
    let body_esc = escape_xml_text(payload);
    format!(
        "<retrieved-data id=\"{id_esc}\" provenance=\"{provenance:?}\">{body_esc}</retrieved-data>"
    )
}

/// The text of an atom before any wrapping, and whether that text is JSON.
pub(crate) fn render_atom_payload(atom: &ContentAtom) -> Result<(String, bool), L0Error> {
    match atom {
        ContentAtom::Text(s) => Ok((s.clone(), false)),
        ContentAtom::TypedJson(v) => Ok((canonicalize_json_value(v)?, true)),
        ContentAtom::Fact(fb) => {
            let v = serde_json::to_value(fb)
                .map_err(|e| L0Error::SerializationFailed(e.to_string()))?;
            Ok((canonicalize_json_value(&v)?, true))
        }
        ContentAtom::MediaRef {
            mime_type,
            digest_sha256,
            byte_len,
            image_dims,
            media_tokens_estimate,
            ..
        } => {
            let v = serde_json::json!({
                "byte_len": byte_len,
                "digest_sha256": digest_sha256,
                "image_dims": image_dims,
                "media_tokens_estimate": media_tokens_estimate,
                "mime_type": mime_type,
            });
            Ok((canonicalize_json_value(&v)?, true))
        }
        ContentAtom::DigestOnlyRef {
            digest_sha256,
            byte_len,
            summary_hint,
        } => {
            let v = serde_json::json!({
                "byte_len": byte_len,
                "digest_sha256": digest_sha256,
                "summary_hint": summary_hint,
            });
            Ok((canonicalize_json_value(&v)?, true))
        }
    }
}

/// The text of a history part as it goes on the wire. Tool results and web, tool or
/// outside-supplied text are escaped into a `<retrieved-data>` wrapper; the rest goes as is.
pub(crate) fn render_turn_part(part: &TurnPartNode) -> Result<String, L0Error> {
    let (payload, _) = render_atom_payload(&part.atom)?;
    let provenance = part.label.provenance;
    let wrapped = match &part.role {
        // Signed reasoning is replayed byte-for-byte; wrapping it would break the
        // provider's signature check. IFC only admits it unredacted (see
        // `project_turn_group`).
        TurnPartRole::AssistantReasoning { .. } => false,
        TurnPartRole::ToolResult { .. } => true,
        _ => provenance.is_wrapped_data(),
    };
    Ok(if wrapped {
        escape_marked_data(&part.id, provenance, &payload)
    } else {
        payload
    })
}
