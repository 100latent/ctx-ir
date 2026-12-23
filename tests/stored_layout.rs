//! Layouts stored by earlier versions still load.

use ctx_ir::{
    builder::ContextBuilder, compile, l0::ProviderTarget, l1::FramingAwareOracle, l2::L2Layout,
    l3::compile_l2_to_l3_checked,
};
use serde_json::{json, Value};

/// Layouts used to carry `cache_breakpoints`, a list nothing read. One stored with it
/// loads, passes verification and lowers to the same request.
#[test]
fn a_layout_stored_with_cache_breakpoints_still_loads() {
    let input = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("sys", "Be precise.")
        .user("first")
        .assistant("ok")
        .user("second")
        .build()
        .unwrap();
    let oracle = FramingAwareOracle::for_target(&input.target_model);
    let compiled = compile(&input, &oracle).unwrap();

    let mut stored: Value = serde_json::to_value(&compiled.layout).unwrap();
    assert!(stored.get("cache_breakpoints").is_none());
    stored["cache_breakpoints"] =
        json!([{"zone_index": 2, "segment_count": 1, "anchor_digest": "00"}]);

    let loaded: L2Layout = serde_json::from_value(stored).unwrap();
    assert_eq!(loaded, compiled.layout);
    loaded.verify().unwrap();
    let artifact = compile_l2_to_l3_checked(&loaded, &oracle).unwrap();
    assert_eq!(artifact.wire_body, compiled.artifact.wire_body);
}
