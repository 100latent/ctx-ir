//! Calibration of the built-in heuristic against real tokenizers.
//!
//! `tests/data/token_calibration.json` holds exact counts for a fixed set of samples:
//! `o200k_base` (tiktoken) for OpenAI, the Gemma 3 SentencePiece model the Gemini SDK
//! counts with for Gemini, and Anthropic's `count_tokens` endpoint.
//! `scripts/token_calibration.py` regenerates it. Saved counts keep this test offline
//! and keep tokenizer crates (and their newer MSRVs) out of the build.
//!
//! The heuristic is a budget bound, so it must never count fewer tokens than the real
//! tokenizer, for any sample outside the short lists of known gaps. It should also stay usefully tight on the text agents
//! mostly carry.

use ctx_ir::tokens::{HeuristicCounter, TokenCounter, TokenizerProfile};
use serde_json::Value;

const DATA: &str = include_str!("data/token_calibration.json");

/// Over this ratio on a sample, the estimate wastes too much of the window.
const MAX_OVER: f64 = 2.5;

/// The lowest ratio allowed for the languages a profile is known to undercount.
const KNOWN_LOW_FLOOR: f64 = 0.7;

struct Row {
    name: String,
    text: String,
    exact: u64,
}

fn rows(provider: &str) -> Vec<Row> {
    let v: Value = serde_json::from_str(DATA).expect("calibration data parses");
    v["samples"]
        .as_array()
        .expect("samples")
        .iter()
        .filter_map(|s| {
            Some(Row {
                name: s["name"].as_str()?.to_owned(),
                text: s["text"].as_str()?.to_owned(),
                exact: s[provider].as_u64()?,
            })
        })
        .collect()
}

/// Checks every sample and prints a report, failing on any undercount or on an
/// overcount past `MAX_OVER`. The samples in `known_low` are undercounted today: they may
/// not get worse than `KNOWN_LOW_FLOOR`, and must leave the list once they are covered.
fn check(provider: &str, profile: TokenizerProfile, min_samples: usize, known_low: &[&str]) {
    let counter = HeuristicCounter::new(profile);
    let rows = rows(provider);
    assert!(
        rows.len() >= min_samples,
        "{provider}: only {} samples with saved counts",
        rows.len()
    );
    let mut report = String::new();
    let mut failures = Vec::new();
    let (mut est_total, mut exact_total) = (0u64, 0u64);
    for r in &rows {
        let est = counter.count_text(&r.text);
        let ratio = est as f64 / r.exact as f64;
        est_total += est;
        exact_total += r.exact;
        report.push_str(&format!(
            "  {:<28} exact {:>5}  est {:>5}  x{ratio:.2}\n",
            r.name, r.exact, est
        ));
        let bad = if known_low.contains(&r.name.as_str()) {
            !(KNOWN_LOW_FLOOR..1.0).contains(&ratio)
        } else {
            est < r.exact || ratio > MAX_OVER
        };
        if bad {
            failures.push(r.name.clone());
        }
    }
    let total_ratio = est_total as f64 / exact_total as f64;
    report.push_str(&format!(
        "  {:<28} exact {exact_total:>5}  est {est_total:>5}  x{total_ratio:.2}\n",
        "TOTAL"
    ));
    println!("{provider} ({profile:?}):\n{report}");
    assert!(
        failures.is_empty(),
        "{provider}: off on {failures:?}\n{report}"
    );
}

#[test]
fn openai_heuristic_undercounts_only_known_languages() {
    let low = [
        "italian",
        "swedish",
        "polish",
        "turkish",
        "vietnamese",
        "finnish",
        "greek",
    ];
    check("openai", TokenizerProfile::OpenAi, 40, &low);
}

#[test]
fn gemini_heuristic_undercounts_only_known_languages() {
    let low = ["swedish", "polish", "finnish", "greek"];
    check("gemini", TokenizerProfile::Gemini, 40, &low);
}

#[test]
fn anthropic_heuristic_never_undercounts_count_tokens() {
    check("anthropic", TokenizerProfile::Anthropic, 40, &[]);
}

/// The profile for an unknown target covers every tokenizer with saved counts.
#[test]
fn conservative_covers_every_saved_count() {
    let c = HeuristicCounter::new(TokenizerProfile::Conservative);
    for provider in ["openai", "gemini", "anthropic"] {
        for r in rows(provider) {
            assert!(
                c.count_text(&r.text) >= r.exact,
                "{provider} {}: {} < {}",
                r.name,
                c.count_text(&r.text),
                r.exact
            );
        }
    }
}
