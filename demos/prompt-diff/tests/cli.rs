use ctx_ir::{builder::ContextBuilder, compile, l0::ProviderTarget, stored, FramingAwareOracle};
use std::{
    env, fs,
    process::{self, Command},
    sync::atomic::{AtomicUsize, Ordering},
};

fn layout(instruction: &str, append: bool, temperature: f64) -> String {
    let mut builder = ContextBuilder::new(ProviderTarget::Anthropic, "claude-sonnet-5-5")
        .system("guide", instruction)
        .temperature(temperature)
        .user("private question");
    if append {
        builder = builder.user("private follow-up");
    }
    let input = builder.build().unwrap();
    let result = compile(&input, &FramingAwareOracle::for_target(&input.target_model)).unwrap();
    stored::to_json(&result.layout).unwrap()
}

fn diff(old: &str, new: &str, show: bool, expected: i32) -> String {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let dir = env::temp_dir().join(format!(
        "prompt-diff-{}-{}",
        process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_prompt-diff"));
    for (name, data) in [("old", old), ("new", new)] {
        let file = dir.join(name);
        fs::write(&file, data).unwrap();
        cmd.arg(file);
    }
    if show {
        cmd.arg("--show-content");
    }
    let output = cmd.output().unwrap();
    fs::remove_dir_all(dir).unwrap();
    assert_eq!(output.status.code(), Some(expected), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    if expected == 0 {
        assert!(stderr.is_empty());
        stdout
    } else {
        assert!(stdout.is_empty());
        stderr
    }
}

#[test]
fn malformed_is_not_echoed() {
    let err = diff(
        &layout("first", false, 0.3),
        r#"{"layout_version":"private"}"#,
        false,
        2,
    );
    assert!(err.contains("NEW: invalid"));
    assert!(!err.contains("private"));
}

#[test]
fn identical() {
    let a = layout("first", false, 0.3);
    let out = diff(&a, &a, false, 0);
    assert!(out.contains("prefix preserved"));
    for i in 0..6 {
        assert!(out.contains(&format!("Zone {i} ")));
    }
    assert!(!out.contains(": changed"));
}

#[test]
fn appended_turn() {
    let out = diff(
        &layout("first", false, 0.3),
        &layout("first", true, 0.3),
        false,
        0,
    );
    assert!(out.contains("prefix preserved"), "{out}");
    assert!(out.contains("added history entry 1"));
    assert!(!out.contains("private"));
}

#[test]
fn prefix_edit_requires_opt_in_for_content() {
    let a = layout("private old", false, 0.3);
    let b = layout("private new", false, 0.3);
    let out = diff(&a, &b, false, 0);
    assert!(out.contains("Cache: zone 2"), "{out}");
    assert!(out.contains("modified \"guide\""));
    assert!(!out.contains("private"));
    let shown = diff(&a, &b, true, 0);
    assert!(shown.contains("private old") && shown.contains("private new"));
}

#[test]
fn settings_do_not_hide_history() {
    let out = diff(
        &layout("first", false, 0.3),
        &layout("first", true, 0.5),
        false,
        0,
    );
    assert!(out.contains("Settings: changed"));
    assert!(out.contains("added history entry 1"));
}
