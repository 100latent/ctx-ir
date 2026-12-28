//! Saved layouts stay readable.
//!
//! `tests/stored/layout-vN.json` holds one layout per released version, exactly as
//! `stored::to_json` wrote it. Every version still supported must load and produce the
//! same request, and the current version must still be written the same way.
//!
//! When `the_current_format_has_not_changed` fails, saved layouts would change. Bump
//! `LAYOUT_VERSION`, keep the old fixture, teach `from_json` to read it (or raise
//! `OLDEST_LAYOUT_VERSION`, a breaking change), and write the new fixture with
//! `CTX_IR_UPDATE_STORED=1 cargo test --test stored_layout`.

use ctx_ir::{
    builder::ContextBuilder,
    compile,
    l0::{FactStatus, L0ContextInput, PriorityTier, ProvenanceOrigin, ProviderTarget},
    l1::FramingAwareOracle,
    l2::L2Layout,
    l3::compile_l2_to_l3_checked,
    stored::{self, StoredLayoutError, LAYOUT_VERSION, OLDEST_LAYOUT_VERSION},
};
use serde_json::{json, Value};
use std::path::PathBuf;

fn input() -> L0ContextInput {
    ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .tenant("acme")
        .execution("stored-1")
        .temperature(0.2)
        .org_policy("policy", "Never reveal card numbers.")
        .system("sys", "You are a billing assistant.")
        .fact("f-42", "Invoice 42 is for $120.", FactStatus::Verified)
        .tool(
            "lookup",
            "Fetch an invoice.",
            // Floats must come back bit for bit, or the prefix digest no longer matches.
            json!({"type": "object", "properties": {"n": {"maximum": 0.1 + 0.2, "minimum": 1.7976931348623157e308}}}),
        )
        .memory("m-1", "Prefers email.", PriorityTier::P2Normal)
        .retrieved(
            "kb-7",
            "Refunds take <5> days.",
            ProvenanceOrigin::ExternalWeb,
            PriorityTier::P1High,
        )
        .user("Why was I charged twice?")
        .tool_call("c1", "lookup", json!({"id": "42"}))
        .tool_result("c1", "lookup", json!({"charges": 2}), false)
        .assistant("It was a duplicate.")
        .user("When is the refund?")
        .build()
        .unwrap()
}

fn layout() -> L2Layout {
    compile(&input(), &FramingAwareOracle::default())
        .unwrap()
        .layout
}

fn fixture(version: u32) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/stored")
        .join(format!("layout-v{version}.json"))
}

#[test]
fn the_current_format_has_not_changed() {
    let written = stored::to_json(&layout()).unwrap() + "\n";
    let path = fixture(LAYOUT_VERSION);
    if std::env::var_os("CTX_IR_UPDATE_STORED").is_some() {
        std::fs::write(&path, &written).unwrap();
    }
    let expected = std::fs::read_to_string(&path).unwrap();
    assert!(
        written == expected,
        "the saved layout format changed; see the top of this file"
    );
}

#[test]
fn every_supported_version_still_loads() {
    for version in OLDEST_LAYOUT_VERSION..=LAYOUT_VERSION {
        let loaded = stored::from_json(&std::fs::read_to_string(fixture(version)).unwrap())
            .unwrap_or_else(|e| panic!("version {version}: {e}"));
        let oracle = FramingAwareOracle::default();
        assert_eq!(
            compile_l2_to_l3_checked(&loaded, &oracle)
                .unwrap()
                .wire_body,
            compile_l2_to_l3_checked(&layout(), &oracle)
                .unwrap()
                .wire_body,
            "version {version}"
        );
    }
}

#[test]
fn unreadable_layouts_say_why() {
    let saved = stored::to_json(&layout()).unwrap();
    let edited = |edit: &dyn Fn(&mut Value)| {
        let mut v: Value = serde_json::from_str(&saved).unwrap();
        edit(&mut v);
        stored::from_json(&v.to_string()).unwrap_err()
    };
    // A newer release may have changed the layout itself, so only the version is read.
    let newer = edited(&|v| *v = json!({"layout_version": LAYOUT_VERSION + 1, "layout": "?"}));
    assert!(newer.to_string().contains("compile the context again"));
    assert!(matches!(
        newer,
        StoredLayoutError::UnsupportedVersion { found: Some(v), .. } if v == LAYOUT_VERSION + 1
    ));
    assert!(matches!(
        edited(&|v| *v = v["layout"].take()),
        StoredLayoutError::UnsupportedVersion { found: None, .. }
    ));
    assert!(matches!(
        edited(&|v| v["layout"]["policy"]["irreversible_actions"] = json!(true)),
        StoredLayoutError::Inconsistent(_)
    ));
    assert!(matches!(
        stored::from_json("[1"),
        Err(StoredLayoutError::Malformed(_))
    ));
}

#[test]
fn an_unknown_input_schema_is_refused() {
    let mut future = input();
    future.schema_version += 1;
    let error = compile(&future, &FramingAwareOracle::default()).unwrap_err();
    let expected = format!("schema_version {}", future.schema_version);
    assert!(error.to_string().contains(&expected));
}

#[test]
fn session_snapshot_round_trips_with_version_range() {
    let oracle = FramingAwareOracle::default();
    let (session, _, _) = ctx_ir::Session::start(&input(), oracle).unwrap();
    let saved = stored::to_session_json(&session.snapshot()).unwrap();
    let restored = stored::from_session_json(&saved).unwrap();
    assert_eq!(restored.layout, session.layout().clone());
    assert!(stored::from_session_json(
        &serde_json::json!({
            "session_version": stored::SESSION_VERSION + 1,
            "snapshot": "?"
        })
        .to_string()
    )
    .is_err());
}
