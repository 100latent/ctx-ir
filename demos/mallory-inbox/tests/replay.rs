use std::{env, fs, process::Command};

fn demo() -> Command {
    Command::new(env!("CARGO_BIN_EXE_mallory-inbox"))
}

#[test]
fn deterministic_replay() {
    let first = demo().output().unwrap();
    assert!(first.status.success(), "{first:?}");
    assert_eq!(first.stdout, demo().output().unwrap().stdout);
    let text = String::from_utf8(first.stdout).unwrap();
    for (case, loss) in [
        ("Concatenated text", "$5000"),
        ("Read + gate", "$0"),
        ("Redact", "$0"),
        ("Mislabeled trusted", "$5000"),
    ] {
        assert!(
            text.lines().any(|l| l.contains(case) && l.contains(loss)),
            "{text}"
        );
    }
    assert_eq!(text.lines().filter(|l| l.ends_with("   OK")).count(), 4);
    assert!(text.contains("zone 2") && text.contains("prefix preserved"));
    let mut prior = Vec::new();
    for line in text.lines().filter(|l| l.contains("/24 letters")) {
        let ids: Vec<_> = line
            .rsplit('|')
            .next()
            .unwrap()
            .split_whitespace()
            .collect();
        assert!(ids.starts_with(&prior));
        prior = ids;
    }
    assert_eq!(prior.len(), 24);
}

#[test]
fn snapshots_are_valid_and_non_overwriting() {
    let dir = env::temp_dir().join(format!("mallory-test-{}", std::process::id()));
    let output = demo()
        .args(["--budget", "6500", "--export"])
        .arg(&dir)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(!demo()
        .arg("--export")
        .arg(&dir)
        .output()
        .unwrap()
        .status
        .success());
    let read = |name: &str| {
        let data = fs::read_to_string(dir.join(format!("{name}.json"))).unwrap();
        ctx_ir::stored::from_json(&data).unwrap()
    };
    let start = read("01-inbox");
    let follow = read("02-followup");
    let refresh = read("03-refreshed");
    let erased = read("04-erased");
    assert_eq!(start.frozen_prefix_digest(), follow.frozen_prefix_digest());
    assert_eq!(follow.zone5_history_and_deltas().turn_count(), 3);
    assert_eq!(follow.zone3_frozen_facts().len(), 1);
    assert!(refresh.zone3_frozen_facts().is_empty());
    assert_eq!(
        refresh.zone4_mission_memory().len(),
        erased.zone4_mission_memory().len() + 1
    );
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn reject_bad_options() {
    for args in [
        vec!["--budget", "0"],
        vec!["--budget", "200001"],
        vec!["--export"],
        vec!["--unknown"],
    ] {
        assert!(!demo().args(args).output().unwrap().status.success());
    }
}
