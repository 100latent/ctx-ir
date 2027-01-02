use ctx_ir::{
    receipt::{explain_cache, CacheFingerprint},
    stored, L2Layout,
};
use std::{collections::BTreeMap, env, fmt::Debug, fs, path::Path, process::ExitCode};

const USAGE: &str = "Usage: prompt-diff OLD NEW [--show-content]\nCompare two ctx_ir::stored::to_json layouts. --show-content prints sensitive changed records.";

fn load(path: &Path, side: &str) -> Result<(L2Layout, CacheFingerprint), String> {
    let json = fs::read_to_string(path).map_err(|e| format!("{side}: cannot read layout: {e}"))?;
    // Deserializer and verification errors can quote the offending input.
    let layout = stored::from_json(&json)
        .map_err(|_| format!("{side}: invalid, unsupported or inconsistent stored layout"))?;
    let fp =
        CacheFingerprint::of(&layout).map_err(|_| format!("{side}: cannot fingerprint layout"))?;
    Ok((layout, fp))
}

fn status(same: bool) -> &'static str {
    if same {
        "unchanged"
    } else {
        "changed"
    }
}

fn detail<T: Debug>(show: bool, old: Option<&T>, new: Option<&T>) {
    if show {
        if let Some(v) = old {
            println!("    - {v:?}");
        }
        if let Some(v) = new {
            println!("    + {v:?}");
        }
    }
}

fn units<T: Eq + Debug>(name: &str, old: &[T], new: &[T], id: fn(&T) -> &str, show: bool) {
    println!(
        "{name}: {} ({} -> {})",
        status(old == new),
        old.len(),
        new.len()
    );
    if old == new {
        return;
    }
    let mut previous: BTreeMap<_, _> = old
        .iter()
        .enumerate()
        .map(|(i, v)| (id(v), (i, v)))
        .collect();
    for (i, item) in new.iter().enumerate() {
        let key = id(item);
        match previous.remove(key) {
            None => {
                println!("  added {key:?} at {i}");
                detail(show, None, Some(item));
            }
            Some((j, before)) => {
                if before != item {
                    println!("  modified {key:?} at {i}");
                    detail(show, Some(before), Some(item));
                }
                if j != i {
                    println!("  position {key:?}: {j} -> {i}");
                }
            }
        }
    }
    for (key, (i, item)) in previous {
        println!("  removed {key:?} at {i}");
        detail(show, Some(item), None);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let (a, b, show) = match args.as_slice() {
        [arg] if arg == "--help" || arg == "-h" => {
            println!("{USAGE}");
            return Ok(());
        }
        [a, b] => (a, b, false),
        [a, b, opt] if opt == "--show-content" => (a, b, true),
        _ => return Err(USAGE.into()),
    };
    let (old, a) = load(Path::new(a), "OLD")?;
    let (new, b) = load(Path::new(b), "NEW")?;
    println!(
        "Cache: {} (estimate, not a provider hit guarantee)",
        explain_cache(&a, &b).summary()
    );
    println!(
        "Target: {}",
        status(a.provider == b.provider && a.model_id == b.model_id)
    );
    println!(
        "Settings: {}",
        status(a.settings_digest == b.settings_digest)
    );
    println!(
        "Frozen prefix: {}",
        status(old.frozen_prefix_digest() == new.frozen_prefix_digest())
    );
    units(
        "Zone 0 tools",
        old.zone0_tool_catalog(),
        new.zone0_tool_catalog(),
        |s| &s.unit_id,
        show,
    );
    println!(
        "Zone 1 tenant header: {}",
        status(old.zone1_tenant_header() == new.zone1_tenant_header())
    );
    units(
        "Zone 1 policy",
        old.zone1_tenant_policy(),
        new.zone1_tenant_policy(),
        |s| &s.unit_id,
        show,
    );
    units(
        "Zone 2 instructions",
        old.zone2_role_playbook(),
        new.zone2_role_playbook(),
        |s| &s.unit_id,
        show,
    );
    units(
        "Zone 3 facts",
        old.zone3_frozen_facts(),
        new.zone3_frozen_facts(),
        |s| &s.unit_id,
        show,
    );
    units(
        "Zone 4 memory/data",
        old.zone4_mission_memory(),
        new.zone4_mission_memory(),
        |s| &s.unit_id,
        show,
    );

    let (left, right) = (&a.history_digests, &b.history_digests);
    println!(
        "Zone 5 history: {} ({} -> {})",
        status(left == right),
        left.len(),
        right.len()
    );
    for i in 0..left.len().max(right.len()) {
        let change = match (left.get(i), right.get(i)) {
            (None, Some(_)) => "added",
            (Some(_), None) => "removed",
            (Some(x), Some(y)) if x != y => "modified",
            _ => continue,
        };
        println!("  {change} history entry {i}");
        detail(
            show,
            old.zone5_history_and_deltas().entries.get(i),
            new.zone5_history_and_deltas().entries.get(i),
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("prompt-diff: {e}");
            ExitCode::from(2)
        }
    }
}
