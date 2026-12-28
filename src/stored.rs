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
pub const LAYOUT_VERSION: u32 = 2;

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

/// The oldest version [`from_session_json`] reads.
pub const OLDEST_SESSION_VERSION: u32 = 1;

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
    /// Layout from the last rendered request, used for TOCTOU-free `authorize_tool_call`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendered_layout: Option<L2Layout>,
    /// True if `layout` was mutated after the last render.
    #[serde(default)]
    pub changed_since_request: bool,
    /// Join of pre-erasure visible labels from the last rendered layout, preserved so
    /// TOCTOU tool authorization does not weaken after `Session::erase` scrubs plaintext.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendered_visible_floor: Option<crate::l0::SecurityLabel>,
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
            rendered_visible_floor: None,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alg: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    kid: Option<String>,
    payload: String,
    signature: String,
}

#[derive(Serialize, Deserialize)]
struct SignedSessionEnvelope {
    session_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    alg: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    kid: Option<String>,
    payload: String,
    signature: String,
}

fn hmac_signing_input(
    domain: &str,
    alg: &str,
    kid: Option<&str>,
    version: u32,
    payload: &str,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(domain.len() + alg.len() + payload.len() + 64);
    out.extend_from_slice(b"ctx-ir-hmac-v2\0");
    out.extend_from_slice(&(domain.len() as u64).to_be_bytes());
    out.extend_from_slice(domain.as_bytes());
    out.extend_from_slice(&(alg.len() as u64).to_be_bytes());
    out.extend_from_slice(alg.as_bytes());
    match kid {
        Some(k) => {
            out.push(1);
            out.extend_from_slice(&(k.len() as u64).to_be_bytes());
            out.extend_from_slice(k.as_bytes());
        }
        None => out.push(0),
    }
    out.extend_from_slice(&version.to_be_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_be_bytes());
    out.extend_from_slice(payload.as_bytes());
    out
}

/// Computes lowercase hex HMAC-SHA256 using the existing `sha2` dependency (RFC 2104).
pub fn hmac_sha256_hex(key: &[u8], data: &[u8]) -> String {
    use sha2::{Digest, Sha256};

    const BLOCK_SIZE: usize = 64;
    let mut key_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let hashed = Sha256::digest(key);
        key_block[..hashed.len()].copy_from_slice(&hashed);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0u8; BLOCK_SIZE];
    let mut opad = [0u8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] = key_block[i] ^ 0x36;
        opad[i] = key_block[i] ^ 0x5c;
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(data);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    let mac = outer.finalize();

    let mut hex = String::with_capacity(mac.len() * 2);
    for b in mac {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Constant-time verification of a hex-encoded HMAC-SHA256 tag.
pub fn verify_hmac_sha256_hex(key: &[u8], data: &[u8], expected_hex: &str) -> bool {
    let actual = hmac_sha256_hex(key, data);
    let a = actual.as_bytes();
    let b = expected_hex.as_bytes();
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y.to_ascii_lowercase();
    }
    diff == 0
}

/// Why a saved layout could not be used.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StoredLayoutError {
    /// Not JSON, or not a layout.
    Malformed(String),
    /// Written by a release this one cannot read. `found` is `None` for a layout saved
    /// without a version, before this module existed. Recompile from L0.
    #[non_exhaustive]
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
        Some(OLDEST_SESSION_VERSION..=SESSION_VERSION) => {}
        found => {
            return Err(StoredLayoutError::UnsupportedVersion {
                found,
                oldest: OLDEST_SESSION_VERSION,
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
    layout.verify().map_err(StoredLayoutError::Inconsistent)?;
    let payload = to_json(layout)?;
    let signature = sign(payload.as_bytes());
    serde_json::to_string(&SignedEnvelope {
        layout_version: LAYOUT_VERSION,
        alg: None,
        kid: None,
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
    let env: SignedEnvelope = serde_json::from_str(json).map_err(malformed)?;
    if !verify(env.payload.as_bytes(), &env.signature) {
        return Err(StoredLayoutError::InvalidSignature);
    }
    if !(OLDEST_LAYOUT_VERSION..=LAYOUT_VERSION).contains(&env.layout_version) {
        return Err(StoredLayoutError::UnsupportedVersion {
            found: Some(env.layout_version),
            oldest: OLDEST_LAYOUT_VERSION,
            newest: LAYOUT_VERSION,
        });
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

/// Writes `layout` inside an HMAC-SHA256 authenticated envelope covering domain, `alg`,
/// optional `kid`, `layout_version`, and payload bytes.
pub fn to_hmac_signed_json(
    layout: &L2Layout,
    key: &[u8],
    key_id: Option<&str>,
) -> Result<String, StoredLayoutError> {
    layout.verify().map_err(StoredLayoutError::Inconsistent)?;
    let payload = to_json(layout)?;
    let alg = "HS256";
    let signing_input = hmac_signing_input("layout", alg, key_id, LAYOUT_VERSION, &payload);
    let signature = hmac_sha256_hex(key, &signing_input);
    serde_json::to_string(&SignedEnvelope {
        layout_version: LAYOUT_VERSION,
        alg: Some(alg.to_owned()),
        kid: key_id.map(str::to_owned),
        payload,
        signature,
    })
    .map_err(|e| StoredLayoutError::Malformed(e.to_string()))
}

/// Verifies an HMAC-SHA256 authenticated layout envelope using `resolve_key(kid)`.
pub fn from_hmac_signed_json(
    json: &str,
    resolve_key: impl FnOnce(Option<&str>) -> Option<Vec<u8>>,
) -> Result<L2Layout, StoredLayoutError> {
    let malformed = |e: serde_json::Error| StoredLayoutError::Malformed(e.to_string());
    let env: SignedEnvelope = serde_json::from_str(json).map_err(malformed)?;
    if env.alg.as_deref() != Some("HS256") {
        return Err(StoredLayoutError::InvalidSignature);
    }
    let key = resolve_key(env.kid.as_deref()).ok_or(StoredLayoutError::InvalidSignature)?;
    let signing_input = hmac_signing_input(
        "layout",
        "HS256",
        env.kid.as_deref(),
        env.layout_version,
        &env.payload,
    );
    if !verify_hmac_sha256_hex(&key, &signing_input, &env.signature) {
        return Err(StoredLayoutError::InvalidSignature);
    }
    if !(OLDEST_LAYOUT_VERSION..=LAYOUT_VERSION).contains(&env.layout_version) {
        return Err(StoredLayoutError::UnsupportedVersion {
            found: Some(env.layout_version),
            oldest: OLDEST_LAYOUT_VERSION,
            newest: LAYOUT_VERSION,
        });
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

/// Zero-I/O signed session snapshot serialization.
pub fn to_signed_session_json(
    snapshot: &SessionSnapshot,
    sign: impl FnOnce(&[u8]) -> String,
) -> Result<String, StoredLayoutError> {
    let payload = to_session_json(snapshot)?;
    let signature = sign(payload.as_bytes());
    serde_json::to_string(&SignedSessionEnvelope {
        session_version: SESSION_VERSION,
        alg: None,
        kid: None,
        payload,
        signature,
    })
    .map_err(|e| StoredLayoutError::Malformed(e.to_string()))
}

/// Verifies a signed session snapshot envelope before parsing and verifying the snapshot.
pub fn from_signed_session_json(
    json: &str,
    verify: impl FnOnce(&[u8], &str) -> bool,
) -> Result<SessionSnapshot, StoredLayoutError> {
    let malformed = |e: serde_json::Error| StoredLayoutError::Malformed(e.to_string());
    let env: SignedSessionEnvelope = serde_json::from_str(json).map_err(malformed)?;
    if !verify(env.payload.as_bytes(), &env.signature) {
        return Err(StoredLayoutError::InvalidSignature);
    }
    if !(OLDEST_SESSION_VERSION..=SESSION_VERSION).contains(&env.session_version) {
        return Err(StoredLayoutError::UnsupportedVersion {
            found: Some(env.session_version),
            oldest: OLDEST_SESSION_VERSION,
            newest: SESSION_VERSION,
        });
    }
    let inner_header: SessionHeader = serde_json::from_str(&env.payload).map_err(malformed)?;
    if inner_header.session_version != Some(env.session_version) {
        return Err(StoredLayoutError::UnsupportedVersion {
            found: inner_header.session_version,
            oldest: env.session_version,
            newest: env.session_version,
        });
    }
    from_session_json(&env.payload)
}

/// Writes `snapshot` inside an HMAC-SHA256 authenticated envelope covering domain, `alg`,
/// optional `kid`, `session_version`, and payload bytes.
pub fn to_hmac_signed_session_json(
    snapshot: &SessionSnapshot,
    key: &[u8],
    key_id: Option<&str>,
) -> Result<String, StoredLayoutError> {
    let payload = to_session_json(snapshot)?;
    let alg = "HS256";
    let signing_input = hmac_signing_input("session", alg, key_id, SESSION_VERSION, &payload);
    let signature = hmac_sha256_hex(key, &signing_input);
    serde_json::to_string(&SignedSessionEnvelope {
        session_version: SESSION_VERSION,
        alg: Some(alg.to_owned()),
        kid: key_id.map(str::to_owned),
        payload,
        signature,
    })
    .map_err(|e| StoredLayoutError::Malformed(e.to_string()))
}

/// Verifies an HMAC-SHA256 authenticated session snapshot envelope using `resolve_key(kid)`.
pub fn from_hmac_signed_session_json(
    json: &str,
    resolve_key: impl FnOnce(Option<&str>) -> Option<Vec<u8>>,
) -> Result<SessionSnapshot, StoredLayoutError> {
    let malformed = |e: serde_json::Error| StoredLayoutError::Malformed(e.to_string());
    let env: SignedSessionEnvelope = serde_json::from_str(json).map_err(malformed)?;
    if env.alg.as_deref() != Some("HS256") {
        return Err(StoredLayoutError::InvalidSignature);
    }
    let key = resolve_key(env.kid.as_deref()).ok_or(StoredLayoutError::InvalidSignature)?;
    let signing_input = hmac_signing_input(
        "session",
        "HS256",
        env.kid.as_deref(),
        env.session_version,
        &env.payload,
    );
    if !verify_hmac_sha256_hex(&key, &signing_input, &env.signature) {
        return Err(StoredLayoutError::InvalidSignature);
    }
    if !(OLDEST_SESSION_VERSION..=SESSION_VERSION).contains(&env.session_version) {
        return Err(StoredLayoutError::UnsupportedVersion {
            found: Some(env.session_version),
            oldest: OLDEST_SESSION_VERSION,
            newest: SESSION_VERSION,
        });
    }
    let inner_header: SessionHeader = serde_json::from_str(&env.payload).map_err(malformed)?;
    if inner_header.session_version != Some(env.session_version) {
        return Err(StoredLayoutError::UnsupportedVersion {
            found: inner_header.session_version,
            oldest: env.session_version,
            newest: env.session_version,
        });
    }
    from_session_json(&env.payload)
}
