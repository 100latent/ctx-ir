//! JSON facade over `ctx-ir`, shared by the Python and TypeScript bindings.
//!
//! [`handle`] takes one JSON request and returns one JSON response. It holds no state: a
//! layout leaves as an opaque JSON string ([`StoredLayout`]) and is passed back to add the
//! next turn, and ctx-ir verifies it each time. The host languages only record what the caller asked for;
//! every default label, limit and check comes from the Rust [`ContextBuilder`], so the
//! bindings cannot drift from the library.
//!
//! Unknown fields are errors everywhere. A misspelled `irreversible_actions` must not
//! silently turn redaction off.

mod spec;

use ctx_ir::{
    compile,
    import::ImportError,
    l0::{AuthorityTier, DisclosureScope, L0Error, SecurityLabel, TargetModelSpec},
    l1::{CompileError, FramingAwareOracle},
    l2::{append_delta, compact_turns_with_sources, FactSegmentInput, L2Layout},
    l3::{compile_l2_to_l3_checked, measure_artifact, L3Error, L3WireArtifact},
    media::MediaError,
    receipt::{explain_cache, CacheFingerprint, CompilationReceipt},
    stored,
    tokens::calibration_permille,
    CompilePipelineError,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, value::RawValue, Value};
use spec::{ContextSpec, DeltaSpec, FactSpec, HistoryOp};
use std::fmt;

/// A failure, with a stable `kind` that callers can branch on.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct BindingError {
    /// One of `request`, `input`, `import`, `policy`, `budget`, `compaction`, `state` or
    /// `lowering`.
    pub kind: &'static str,
    pub message: String,
}

impl BindingError {
    fn new(kind: &'static str, message: impl fmt::Display) -> Self {
        Self {
            kind,
            message: message.to_string(),
        }
    }

    pub(crate) fn request(message: impl fmt::Display) -> Self {
        Self::new("request", message)
    }
}

impl fmt::Display for BindingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}

impl std::error::Error for BindingError {}

impl From<L0Error> for BindingError {
    fn from(e: L0Error) -> Self {
        Self::new("input", e)
    }
}

impl From<MediaError> for BindingError {
    fn from(e: MediaError) -> Self {
        Self::new("input", e)
    }
}

impl From<ImportError> for BindingError {
    fn from(e: ImportError) -> Self {
        Self::new("import", e)
    }
}

impl From<CompileError> for BindingError {
    fn from(e: CompileError) -> Self {
        let kind = match &e {
            CompileError::InvalidL0(_) | CompileError::InvalidAlternateForm { .. } => "input",
            CompileError::RequiredRefusedByPolicy { .. }
            | CompileError::AttemptRefusedByPolicy(_) => "policy",
            // Layouts are verified before use, which leaves an over-budget tail as the only
            // way `append_delta` raises DeltaError.
            CompileError::HeadroomExceedsWindow { .. }
            | CompileError::MandatoryBudgetExceeded { .. }
            | CompileError::DeltaError(_) => "budget",
            CompileError::CompactionError(_) => "compaction",
            CompileError::InconsistentState(_) => "state",
        };
        Self::new(kind, e)
    }
}

impl From<L3Error> for BindingError {
    fn from(e: L3Error) -> Self {
        let kind = match &e {
            L3Error::FinalBudgetExceeded { .. } | L3Error::InvalidGenerationBudget(_) => "budget",
            _ => "lowering",
        };
        Self::new(kind, e)
    }
}

impl From<CompilePipelineError> for BindingError {
    fn from(e: CompilePipelineError) -> Self {
        match e {
            CompilePipelineError::Compile(e) => e.into(),
            CompilePipelineError::Lower(e) => e.into(),
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "call", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    /// Compile a whole context.
    Compile {
        context: ContextSpec,
        #[serde(default)]
        token_scale: Option<u32>,
    },
    /// Add turns, then state deltas, to a layout.
    Append {
        layout: String,
        #[serde(default)]
        ops: Vec<HistoryOp>,
        #[serde(default)]
        deltas: Vec<DeltaSpec>,
    },
    /// Replace the oldest turns with a summary.
    Compact {
        layout: String,
        turns: usize,
        summary_id: String,
        summary: String,
        /// Labels of whatever the summarizer read beyond the compacted turns.
        #[serde(default)]
        sources: Vec<Value>,
        #[serde(default)]
        facts: Vec<FactSpec>,
    },
    /// Lower a stored layout again.
    Lower {
        layout: String,
    },
    /// Change the token scale a layout carries.
    SetTokenScale {
        layout: String,
        token_scale: u32,
    },
    ExplainCache {
        previous: CacheFingerprint,
        next: CacheFingerprint,
    },
    CalibrationPermille {
        estimated: u64,
        actual: u64,
    },
}

/// The JSON form of [`StoredLayout`].
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredLayoutJson {
    /// Written and read by [`ctx_ir::stored`], which versions it.
    saved: Box<RawValue>,
    token_scale: Option<u32>,
    disclosure: Option<DisclosureScope>,
}

/// A layout with the caller's settings that later calls need and `L2Layout` does not hold.
struct StoredLayout {
    layout: L2Layout,
    /// Correction to token estimates, in thousandths.
    token_scale: Option<u32>,
    /// Disclosure tier of content added without an explicit label.
    disclosure: Option<DisclosureScope>,
}

impl StoredLayout {
    fn parse(text: &str) -> Result<Self, BindingError> {
        let state = |e: &dyn fmt::Display| BindingError::new("state", e);
        let json: StoredLayoutJson =
            serde_json::from_str(text).map_err(|e| state(&format!("not a ctx-ir layout: {e}")))?;
        Ok(Self {
            layout: stored::from_json(json.saved.get()).map_err(|e| state(&e))?,
            token_scale: json.token_scale,
            disclosure: json.disclosure,
        })
    }

    fn to_text(&self) -> Result<String, BindingError> {
        let saved = stored::to_json(&self.layout).map_err(|e| BindingError::new("state", e))?;
        to_json(&StoredLayoutJson {
            saved: RawValue::from_string(saved).map_err(|e| BindingError::new("state", e))?,
            token_scale: self.token_scale,
            disclosure: self.disclosure,
        })
    }

    fn oracle(&self) -> Result<FramingAwareOracle, BindingError> {
        oracle(self.layout.target_model(), self.token_scale)
    }

    fn lower(self, omitted_deltas: Vec<String>) -> Result<String, BindingError> {
        let oracle = self.oracle()?;
        let artifact = compile_l2_to_l3_checked(&self.layout, &oracle)?;
        to_json(&Compiled {
            measured_tokens: measure_artifact(&artifact, &oracle),
            digest: artifact.whole_request_digest.clone(),
            body: body_text(artifact)?,
            layout: self.to_text()?,
            cache: CacheFingerprint::of(&self.layout)?,
            receipt: None,
            omitted_deltas,
        })
    }
}

/// A provider request and what is needed to continue from it.
#[derive(Serialize)]
struct Compiled {
    /// The exact request body. Hosts must send it as is, not re-serialize it.
    body: String,
    digest: String,
    measured_tokens: u32,
    /// [`StoredLayout`] JSON, kept as a string so no host JSON parser rewrites its numbers.
    layout: String,
    cache: CacheFingerprint,
    /// Only a full compile has a receipt.
    receipt: Option<CompilationReceipt>,
    omitted_deltas: Vec<String>,
}

/// Runs one JSON request and returns the JSON response.
pub fn handle(request: &str) -> Result<String, BindingError> {
    let request: Request = serde_json::from_str(request).map_err(BindingError::request)?;
    match request {
        Request::Compile {
            context,
            token_scale,
        } => {
            let disclosure = context.disclosure;
            let input = context.into_input()?;
            let oracle = oracle(&input.target_model, token_scale)?;
            let result = compile(&input, &oracle)?;
            let stored = StoredLayout {
                layout: result.layout,
                token_scale,
                disclosure,
            };
            to_json(&Compiled {
                body: body_text(result.artifact)?,
                digest: result.receipt.whole_request_digest.clone(),
                measured_tokens: result.receipt.measured_wire_tokens,
                layout: stored.to_text()?,
                cache: result.receipt.cache.clone(),
                receipt: Some(result.receipt),
                omitted_deltas: Vec::new(),
            })
        }
        Request::Append {
            layout,
            ops,
            deltas,
        } => {
            let mut stored = StoredLayout::parse(&layout)?;
            let oracle = stored.oracle()?;
            let first_index = stored
                .layout
                .zone5_history_and_deltas()
                .turns()
                .map(|t| t.turn_index + 1)
                .max()
                .unwrap_or(0);
            let mut turns = spec::turns(ops, first_index, stored.disclosure)?;
            let deltas = deltas
                .into_iter()
                .map(DeltaSpec::into_input)
                .collect::<Result<Vec<_>, _>>()?;
            if turns.is_empty() && deltas.is_empty() {
                return Err(BindingError::request("nothing to append"));
            }
            let last = turns.pop();
            for turn in turns {
                stored.layout = append_delta(&stored.layout, Some(turn), Vec::new(), &oracle)?.0;
            }
            let (layout, report) = append_delta(&stored.layout, last, deltas, &oracle)?;
            stored.layout = layout;
            stored.lower(report.omitted_deltas)
        }
        Request::Compact {
            layout,
            turns,
            summary_id,
            summary,
            sources,
            facts,
        } => {
            let mut stored = StoredLayout::parse(&layout)?;
            let oracle = stored.oracle()?;
            let mut read = SecurityLabel::bottom();
            for source in sources {
                read = read.join(&spec::label(source)?);
            }
            let facts = facts
                .into_iter()
                .map(|f| fact_segment(f, stored.disclosure))
                .collect();
            stored.layout = compact_turns_with_sources(
                &stored.layout,
                turns,
                summary_id,
                summary,
                &read,
                facts,
                &oracle,
            )?;
            stored.lower(Vec::new())
        }
        Request::Lower { layout } => StoredLayout::parse(&layout)?.lower(Vec::new()),
        Request::SetTokenScale {
            layout,
            token_scale,
        } => {
            let mut stored = StoredLayout::parse(&layout)?;
            stored.token_scale = Some(token_scale);
            stored.oracle()?; // refuses an invalid scale
            to_json(&stored.to_text()?)
        }
        Request::ExplainCache { previous, next } => {
            let explanation = explain_cache(&previous, &next);
            to_json(&json!({
                "prefix_preserved": explanation.prefix_preserved(),
                "summary": explanation.summary(),
                "unchanged_prefix_zones": explanation.unchanged_prefix_zones,
                "unchanged_history_entries": explanation.unchanged_history_entries,
                "appended_history_entries": explanation.appended_history_entries,
                "first_break": explanation.first_break,
            }))
        }
        Request::CalibrationPermille { estimated, actual } => {
            to_json(&calibration_permille(estimated, actual))
        }
    }
}

/// Like [`handle`], for hosts without native exceptions: `{"ok": ..}` or `{"error": ..}`.
pub fn handle_enveloped(request: &str) -> String {
    match handle(request) {
        Ok(response) => format!("{{\"ok\":{response}}}"),
        Err(e) => json!({ "error": e }).to_string(),
    }
}

fn oracle(
    target: &TargetModelSpec,
    token_scale: Option<u32>,
) -> Result<FramingAwareOracle, BindingError> {
    let oracle = FramingAwareOracle::for_target(target);
    match token_scale {
        None => Ok(oracle),
        // Zero would count every request as free and disable the budget.
        Some(0) => Err(BindingError::request("token_scale must be at least 1")),
        Some(permille) => Ok(oracle.scaled(permille)),
    }
}

fn fact_segment(fact: FactSpec, disclosure: Option<DisclosureScope>) -> FactSegmentInput {
    let mut label = SecurityLabel::trusted(AuthorityTier::AuthoritativeFact);
    if let Some(scope) = disclosure {
        label.disclosure = scope;
    }
    FactSegmentInput {
        unit_id: fact.id.clone(),
        display_name: fact.id.clone(),
        fact: fact.into_block(),
        label,
        required: true,
    }
}

fn body_text(artifact: L3WireArtifact) -> Result<String, BindingError> {
    String::from_utf8(artifact.wire_body).map_err(|e| BindingError::new("lowering", e))
}

fn to_json<T: Serialize>(value: &T) -> Result<String, BindingError> {
    serde_json::to_string(value).map_err(|e| BindingError::new("lowering", e))
}

/// Applies `overrides` to the JSON form of `base`, refusing keys `base` does not have.
pub(crate) fn overlay<T>(base: T, overrides: Value, what: &str) -> Result<T, BindingError>
where
    T: Serialize + serde::de::DeserializeOwned,
{
    let Value::Object(overrides) = overrides else {
        return Err(BindingError::request(format!("{what} must be an object")));
    };
    let mut merged = serde_json::to_value(base).map_err(BindingError::request)?;
    for (key, value) in overrides {
        match merged.get_mut(&key) {
            Some(slot) => *slot = value,
            None => {
                return Err(BindingError::request(format!(
                    "{what} has no field `{key}`"
                )))
            }
        }
    }
    serde_json::from_value(merged).map_err(|e| BindingError::request(format!("{what}: {e}")))
}
