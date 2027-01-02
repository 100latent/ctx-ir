//! Prompt-cache planning: where the breakpoints go and which key identifies the cache
//! group, from a layout's [`ContextProfile`] and the target's [`TargetCapabilities`].
//!
//! Two digests are kept apart here:
//!
//! - the **content digest** ([`L2Layout::frozen_prefix_digest`]) changes whenever any
//!   byte of Zones 0-4 changes, and is what audit and replay check;
//! - the **reuse key** is derived only from the profile's stable segments (by default
//!   tools and instructions) plus tenant and model, so requests that share those but
//!   carry different facts, memory or retrieved data still route to the same provider
//!   cache. OpenAI uses it as `prompt_cache_key`, which steers routing and should stay
//!   the same for related requests; keying it on the full content digest gave nearly
//!   every request its own key.

use crate::l0::{canonicalize_json_value, sha256_hex, ProviderTarget};
use crate::l1::CompileError;
use crate::l2::L2Layout;
use crate::profile::{ContextProfile, TargetCapabilities};
use serde::{Deserialize, Serialize};

/// One static breakpoint: the end of a segment, placed after its last non-empty zone.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PlannedBreakpoint {
    pub segment: String,
    pub zone: u8,
}

/// Where the cache breakpoints go and how the cache group is identified.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct CachePlan {
    pub profile: String,
    /// Static breakpoints in request order (tools, then system, then data).
    pub static_breakpoints: Vec<PlannedBreakpoint>,
    /// Breakpoints held for the rolling history breakpoint.
    pub tail_breakpoints: u8,
    /// Key for the provider's cache routing parameter, when it has one.
    pub reuse_key: Option<String>,
    /// Digest of the stable segments the reuse key is derived from.
    pub stable_prefix_digest: String,
    /// Digest of all of Zones 0-4 (changes with any prefix content).
    pub content_digest: String,
    pub min_cacheable_tokens: u32,
    /// Estimated tokens in Zones 0-4.
    pub prefix_tokens_estimate: u32,
    /// The prefix is shorter than the provider caches, so it will run uncached unless
    /// history makes the request long enough.
    pub below_minimum: bool,
}

fn zone_non_empty(layout: &L2Layout, zone: u8) -> bool {
    match zone {
        0 => !layout.zone0_tool_catalog().is_empty(),
        // The tenant header is always present.
        1 => true,
        2 => !layout.zone2_role_playbook().is_empty(),
        3 => !layout.zone3_frozen_facts().is_empty(),
        4 => !layout.zone4_mission_memory().is_empty(),
        _ => false,
    }
}

fn zone_value(layout: &L2Layout, zone: u8) -> serde_json::Value {
    match zone {
        0 => serde_json::json!(layout.zone0_tool_catalog()),
        1 => serde_json::json!({
            "header": layout.zone1_tenant_header(),
            "policy": layout.zone1_tenant_policy(),
        }),
        2 => serde_json::json!(layout.zone2_role_playbook()),
        3 => serde_json::json!(layout.zone3_frozen_facts()),
        _ => serde_json::json!(layout.zone4_mission_memory()),
    }
}

/// Plans breakpoints and the reuse key for `layout` under its own profile.
pub fn plan_cache(layout: &L2Layout, caps: &TargetCapabilities) -> Result<CachePlan, CompileError> {
    plan_cache_with(layout, layout.context_profile(), caps)
}

/// Plans with an explicit profile (to compare profiles on the same layout).
pub fn plan_cache_with(
    layout: &L2Layout,
    profile: &ContextProfile,
    caps: &TargetCapabilities,
) -> Result<CachePlan, CompileError> {
    profile.validate()?;

    let mut ranked: Vec<_> = profile
        .segments
        .iter()
        .filter_map(|s| s.breakpoint_rank.map(|r| (r, s)))
        .collect();
    ranked.sort_by_key(|(r, _)| *r);
    let mut static_breakpoints = Vec::new();
    for (_, s) in ranked {
        if static_breakpoints.len() >= caps.static_breakpoints() {
            break;
        }
        if let Some(zone) = (s.first_zone..=s.last_zone.min(4))
            .rev()
            .find(|z| zone_non_empty(layout, *z))
        {
            static_breakpoints.push(PlannedBreakpoint {
                segment: s.name.clone(),
                zone,
            });
        }
    }
    static_breakpoints.sort_by_key(|b| b.zone);

    let mut stable_zones: Vec<serde_json::Value> = profile
        .segments
        .iter()
        .filter(|s| s.stable)
        .flat_map(|s| s.first_zone..=s.last_zone.min(4))
        .map(|z| zone_value(layout, z))
        .collect();
    let stable_includes_z0 = profile
        .segments
        .iter()
        .any(|s| s.stable && s.first_zone == 0);
    if stable_includes_z0 && !layout.server_tools().is_empty() {
        stable_zones.push(serde_json::json!(layout.server_tools()));
    }
    // Mix non-default `instruction_role` only on OpenAI wire targets where it changes the
    // rendered prefix (Zones 1-3). `frozen_prefix_digest` stays a pure content digest of
    // Zones 0-4, and `cache_ttl` is intentionally excluded because retention duration does
    // not change prefix bytes (`CacheFingerprint` already covers TTL).
    let stable_includes_instructions = profile
        .segments
        .iter()
        .any(|s| s.stable && s.first_zone <= 3 && s.last_zone >= 1);
    let instruction_role = layout.target_model().instruction_role;
    if stable_includes_instructions
        && !instruction_role.is_default()
        && matches!(
            layout.target_model().provider,
            ProviderTarget::OpenAI | ProviderTarget::OpenAiResponses
        )
    {
        stable_zones.push(serde_json::json!({ "instruction_role": instruction_role }));
    }
    let stable_prefix_digest =
        sha256_hex(canonicalize_json_value(&serde_json::Value::Array(stable_zones))?.as_bytes());

    let reuse_key = caps.cache_key_param.then(|| {
        let tenant = layout.zone1_tenant_header().tenant_hash.as_str();
        format!(
            "th:{}:model:{}:stable:{}",
            &tenant[..16.min(tenant.len())],
            layout.target_model().model_id,
            &stable_prefix_digest[..16]
        )
    });

    let prefix_tokens_estimate = layout.prefix_tokens_used();
    Ok(CachePlan {
        profile: profile.name.clone(),
        static_breakpoints,
        tail_breakpoints: if caps.max_cache_breakpoints > 0 {
            caps.reserved_tail_breakpoints
                .min(caps.max_cache_breakpoints)
        } else {
            0
        },
        reuse_key,
        stable_prefix_digest,
        content_digest: layout.frozen_prefix_digest().to_owned(),
        min_cacheable_tokens: caps.min_cacheable_tokens,
        prefix_tokens_estimate,
        below_minimum: prefix_tokens_estimate < caps.min_cacheable_tokens,
    })
}
