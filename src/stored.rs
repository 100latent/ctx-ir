//! Saving a layout and loading it again, across ctx-ir releases.
//!
//! [`to_json`] writes a versioned envelope around an [`L2Layout`] and [`from_json`] reads
//! it. The version is read before anything else, so a layout from a release this one
//! cannot read is reported as [`StoredLayoutError::UnsupportedVersion`] rather than as a
//! parse failure. Recompile from L0 when that happens.
//!
//! ```rust
//! use ctx_ir::{builder::ContextBuilder, compile, l0::ProviderTarget, l1::FramingAwareOracle, stored};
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
