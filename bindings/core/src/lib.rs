//! JSON facade over `ctx-ir`, shared by the Python and TypeScript bindings.
//!
//! [`handle`] takes one JSON request and returns one JSON response. It holds no state: a
//! layout leaves as an opaque JSON string and is passed back to add the next turn, and
//! ctx-ir verifies it each time. The host languages only record what the caller asked for;
//! every default label, limit and check comes from the Rust [`ContextBuilder`], so the
//! bindings cannot drift from the library.
//!
//! Unknown fields are errors everywhere. A misspelled `irreversible_actions` must not
//! silently turn redaction off.

mod spec;

use ctx_ir::{
    compile,
    import::ImportError,
    l0::{AuthorityTier, L0Error, SecurityLabel, TargetModelSpec},
    l1::{CompileError, FramingAwareOracle},
    l2::{append_delta, compact_turns, FactSegmentInput, L2Layout},
    l3::{compile_l2_to_l3_checked, measure_artifact, L3Error, L3WireArtifact},
    media::MediaError,
    receipt::{explain_cache, CacheFingerprint, CompilationReceipt},
    tokens::calibration_permille,
    CompilePipelineError,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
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
            CompileError::RequiredRefusedByPolicy { .. } => "policy",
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
        #[serde(default)]
        token_scale: Option<u32>,
    },
    /// Replace the oldest turns with a summary.
    Compact {
        layout: String,
        turns: usize,
        summary_id: String,
        summary: String,
        #[serde(default)]
        facts: Vec<FactSpec>,
        #[serde(default)]
        token_scale: Option<u32>,
    },
    /// Lower a stored layout again.
    Lower {
        layout: String,
        #[serde(default)]
        token_scale: Option<u32>,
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

/// A provider request and what is needed to continue from it.
#[derive(Serialize)]
struct Compiled {
    /// The exact request body. Hosts must send it as is, not re-serialize it.
    body: String,
    digest: String,
    measured_tokens: u32,
    /// `L2Layout` JSON, kept as a string so no host JSON parser rewrites its numbers.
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
            let input = context.into_input()?;
            let oracle = oracle(&input.target_model, token_scale)?;
            let result = compile(&input, &oracle)?;
            to_json(&Compiled {
                body: body_text(result.artifact)?,
                digest: result.receipt.whole_request_digest.clone(),
                measured_tokens: result.receipt.measured_wire_tokens,
                layout: to_json(&result.layout)?,
                cache: result.receipt.cache.clone(),
                receipt: Some(result.receipt),
                omitted_deltas: Vec::new(),
            })
        }
        Request::Append {
            layout,
            ops,
            deltas,
            token_scale,
        } => {
            let mut layout = parse_layout(&layout)?;
            let oracle = oracle(layout.target_model(), token_scale)?;
            let first_index = layout
                .zone5_history_and_deltas()
                .turns()
                .map(|t| t.turn_index + 1)
                .max()
                .unwrap_or(0);
            let mut turns = spec::turns(ops, first_index)?;
            let deltas = deltas
                .into_iter()
                .map(DeltaSpec::into_input)
                .collect::<Result<Vec<_>, _>>()?;
            if turns.is_empty() && deltas.is_empty() {
                return Err(BindingError::request("nothing to append"));
            }
            let last = turns.pop();
            for turn in turns {
                layout = append_delta(&layout, Some(turn), Vec::new(), &oracle)?.0;
            }
            let (layout, report) = append_delta(&layout, last, deltas, &oracle)?;
            lower(&layout, &oracle, report.omitted_deltas)
        }
        Request::Compact {
            layout,
            turns,
            summary_id,
            summary,
            facts,
            token_scale,
        } => {
            let layout = parse_layout(&layout)?;
            let oracle = oracle(layout.target_model(), token_scale)?;
            let facts = facts.into_iter().map(fact_segment).collect();
            let layout = compact_turns(&layout, turns, summary_id, summary, facts, &oracle)?;
            lower(&layout, &oracle, Vec::new())
        }
        Request::Lower {
            layout,
            token_scale,
        } => {
            let layout = parse_layout(&layout)?;
            let oracle = oracle(layout.target_model(), token_scale)?;
            lower(&layout, &oracle, Vec::new())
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

fn lower(
    layout: &L2Layout,
    oracle: &FramingAwareOracle,
    omitted_deltas: Vec<String>,
) -> Result<String, BindingError> {
    let artifact = compile_l2_to_l3_checked(layout, oracle)?;
    to_json(&Compiled {
        measured_tokens: measure_artifact(&artifact, oracle),
        digest: artifact.whole_request_digest.clone(),
        body: body_text(artifact)?,
        layout: to_json(layout)?,
        cache: CacheFingerprint::of(layout)?,
        receipt: None,
        omitted_deltas,
    })
}

fn fact_segment(fact: FactSpec) -> FactSegmentInput {
    FactSegmentInput {
        unit_id: fact.id.clone(),
        display_name: fact.id.clone(),
        fact: fact.into_block(),
        label: SecurityLabel::trusted(AuthorityTier::AuthoritativeFact),
        required: true,
    }
}

fn parse_layout(layout: &str) -> Result<L2Layout, BindingError> {
    let layout: L2Layout = serde_json::from_str(layout)
        .map_err(|e| BindingError::new("state", format!("not a ctx-ir layout: {e}")))?;
    // Checked here as well as in ctx-ir, so a damaged layout always reports `state`.
    layout.verify().map_err(|e| BindingError::new("state", e))?;
    Ok(layout)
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
