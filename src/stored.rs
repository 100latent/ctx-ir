//! Saving a layout and loading it again, across ctx-ir releases.
//!
//! [`to_json`] writes a versioned envelope around an [`L2Layout`] and [`from_json`] reads
//! it. The version is read before anything else, so a layout from a release this one
//! cannot read is reported as [`StoredLayoutError::UnsupportedVersion`] rather than as a
//! parse failure. Recompile from L0 when that happens.
//!
//! ```rust
//! use ctx_ir::{builder::ContextBuilder, compile, l0::ProviderTarget, FramingAwareOracle, stored};
//!
//! let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
//!     .user("Where is order 7?")
//!     .build()?;
//! let result = compile(&input, &FramingAwareOracle::for_target(&input.target_model))?;
//! let saved = stored::to_json(&result.layout)?;
//! assert_eq!(stored::from_json(&saved)?, result.layout);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Loading detects damage, not forgery: keep saved layouts where only you can write.

use crate::{l1::CompileError, l2::L2Layout};
use serde::{Deserialize, Serialize};
use std::fmt;

/// The version [`to_json`] writes. It goes up whenever the JSON of a layout changes in a
/// way an earlier release could misread; `tests/stored_layout.rs` fails when it should.
pub const LAYOUT_VERSION: u32 = 1;

/// The oldest version [`from_json`] reads.
pub const OLDEST_LAYOUT_VERSION: u32 = 1;

#[derive(Serialize)]
struct Envelope<'a> {
    layout_version: u32,
    layout: &'a L2Layout,
}

#[derive(Deserialize)]
struct Header {
    layout_version: Option<u32>,
}

#[derive(Deserialize)]
struct Body {
    layout: L2Layout,
}

/// The version [`to_session_json`] writes.
pub const SESSION_VERSION: u32 = 1;

/// Portable snapshot of a [`crate::session::Session`] across restarts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SessionSnapshot {
    pub layout: L2Layout,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_request: Option<crate::receipt::CacheFingerprint>,
    #[serde(default)]
    pub calibration: crate::response::Calibration,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l0_digest: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendered_layout: Option<L2Layout>,
    #[serde(default)]
    pub changed_since_request: bool,
}

impl SessionSnapshot {
    /// Creates a snapshot containing only `layout`.
    pub fn new(layout: L2Layout) -> Self {
        Self {
            layout,
            last_request: None,
            calibration: crate::response::Calibration::new(),
            l0_digest: None,
            rendered_layout: None,
            changed_since_request: false,
        }
    }
}

#[derive(Serialize)]
struct SessionEnvelope<'a> {
    session_version: u32,
    snapshot: &'a SessionSnapshot,
}

#[derive(Deserialize)]
struct SessionHeader {
    session_version: Option<u32>,
}

#[derive(Deserialize)]
struct SessionBody {
    snapshot: SessionSnapshot,
}

#[derive(Serialize, Deserialize)]
struct SignedEnvelope {
    layout_version: u32,
    payload: String,
    signature: String,
}

/// Why a saved layout could not be used.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StoredLayoutError {
    /// Not JSON, or not a layout.
    Malformed(String),
    /// Written by a release this one cannot read. `found` is `None` for a layout saved
    /// without a version, before this module existed. Recompile from L0.
    UnsupportedVersion {
        found: Option<u32>,
        oldest: u32,
        newest: u32,
    },
    /// The layout parsed but fails [`L2Layout::verify`]: it was damaged or edited.
    Inconsistent(CompileError),
    /// The signature callback rejected the signed envelope payload.
    InvalidSignature,
}

impl fmt::Display for StoredLayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(detail) => write!(f, "not a saved layout: {detail}"),
            Self::UnsupportedVersion {
                found,
                oldest,
                newest,
            } => {
                match found {
                    Some(v) => write!(f, "saved layout has version {v}")?,
                    None => write!(f, "saved layout has no version")?,
                }
                write!(
                    f,
                    "; this release reads versions {oldest} to {newest}, so compile the context again"
                )
            }
            Self::Inconsistent(e) => write!(f, "saved layout is damaged: {e}"),
            Self::InvalidSignature => write!(f, "saved layout signature is invalid"),
        }
    }
}

impl std::error::Error for StoredLayoutError {}

/// Writes `layout` as versioned JSON.
pub fn to_json(layout: &L2Layout) -> Result<String, StoredLayoutError> {
    serde_json::to_string(&Envelope {
        layout_version: LAYOUT_VERSION,
        layout,
    })
    .map_err(|e| StoredLayoutError::Malformed(e.to_string()))
}

/// Reads and verifies a layout written by [`to_json`].
pub fn from_json(json: &str) -> Result<L2Layout, StoredLayoutError> {
    let malformed = |e: serde_json::Error| StoredLayoutError::Malformed(e.to_string());
    let header: Header = serde_json::from_str(json).map_err(malformed)?;
    match header.layout_version {
        Some(OLDEST_LAYOUT_VERSION..=LAYOUT_VERSION) => {}
        found => {
            return Err(StoredLayoutError::UnsupportedVersion {
                found,
                oldest: OLDEST_LAYOUT_VERSION,
                newest: LAYOUT_VERSION,
            })
        }
    }
    let body: Body = serde_json::from_str(json).map_err(malformed)?;
    body.layout
        .verify()
        .map_err(StoredLayoutError::Inconsistent)?;
    Ok(body.layout)
}

/// Writes a [`SessionSnapshot`] as versioned JSON.
pub fn to_session_json(snapshot: &SessionSnapshot) -> Result<String, StoredLayoutError> {
    serde_json::to_string(&SessionEnvelope {
        session_version: SESSION_VERSION,
        snapshot,
    })
    .map_err(|e| StoredLayoutError::Malformed(e.to_string()))
}

/// Reads and verifies a [`SessionSnapshot`] written by [`to_session_json`].
pub fn from_session_json(json: &str) -> Result<SessionSnapshot, StoredLayoutError> {
    let malformed = |e: serde_json::Error| StoredLayoutError::Malformed(e.to_string());
    let header: SessionHeader = serde_json::from_str(json).map_err(malformed)?;
    match header.session_version {
        Some(SESSION_VERSION) => {}
        found => {
            return Err(StoredLayoutError::UnsupportedVersion {
                found,
                oldest: SESSION_VERSION,
                newest: SESSION_VERSION,
            })
        }
    }
    let body: SessionBody = serde_json::from_str(json).map_err(malformed)?;
    body.snapshot
        .layout
        .verify()
        .map_err(StoredLayoutError::Inconsistent)?;
    if let Some(ref rendered) = body.snapshot.rendered_layout {
        rendered.verify().map_err(StoredLayoutError::Inconsistent)?;
    }
    if body.snapshot.calibration.has_zero_permille() {
        return Err(StoredLayoutError::Malformed(
            "calibration has observations > 0 with max_permille == 0".into(),
        ));
    }
    Ok(body.snapshot)
}

/// Zero-I/O signed layout serialization. The caller supplies the signing function over
/// the exact versioned layout JSON bytes.
pub fn to_signed_json(
    layout: &L2Layout,
    sign: impl FnOnce(&[u8]) -> String,
) -> Result<String, StoredLayoutError> {
    let payload = to_json(layout)?;
    let signature = sign(payload.as_bytes());
    serde_json::to_string(&SignedEnvelope {
        layout_version: LAYOUT_VERSION,
        payload,
        signature,
    })
    .map_err(|e| StoredLayoutError::Malformed(e.to_string()))
}

/// Verifies a signed envelope with `verify(payload_bytes, signature)` before parsing and
/// verifying the layout.
pub fn from_signed_json(
    json: &str,
    verify: impl FnOnce(&[u8], &str) -> bool,
) -> Result<L2Layout, StoredLayoutError> {
    let malformed = |e: serde_json::Error| StoredLayoutError::Malformed(e.to_string());
    let header: Header = serde_json::from_str(json).map_err(malformed)?;
    match header.layout_version {
        Some(OLDEST_LAYOUT_VERSION..=LAYOUT_VERSION) => {}
        found => {
            return Err(StoredLayoutError::UnsupportedVersion {
                found,
                oldest: OLDEST_LAYOUT_VERSION,
                newest: LAYOUT_VERSION,
            })
        }
    }
    let env: SignedEnvelope = serde_json::from_str(json).map_err(malformed)?;
    if !verify(env.payload.as_bytes(), &env.signature) {
        return Err(StoredLayoutError::InvalidSignature);
    }
    let inner_header: Header = serde_json::from_str(&env.payload).map_err(malformed)?;
    if inner_header.layout_version != Some(env.layout_version) {
        return Err(StoredLayoutError::UnsupportedVersion {
            found: inner_header.layout_version,
            oldest: env.layout_version,
            newest: env.layout_version,
        });
    }
    from_json(&env.payload)
}
