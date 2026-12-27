use ctx_ir::compile_to_l3;
use ctx_ir::l0::{
    canonicalize_json_value, sha256_hex, AttemptPolicy, AuthorityTier, BudgetWeights,
    ConsumerProfile, ContentAtom, DisclosureScope, EncryptionScope, InferenceConfig,
    L0ContextInput, OptionalZone, PriorityTier, ProvenanceOrigin, ProviderTarget, RequiredReason,
    Retention, RiskTier, SecurityLabel, SourceUnit, TargetModelSpec, TurnGroup, TurnPartNode,
    TurnPartRole,
};
use ctx_ir::l1::{compile_l0_to_l1, water_fill_integer, FramingAwareOracle};
use ctx_ir::l3::{
    base64_decode, base64_encode, lift_envelope, materialize, EnvelopeSlot, EnvelopeTemplate,
    SlotEncoding, SlotZone,
};
use ctx_ir::response::lift_provider_response;
use serde_json::json;
use std::collections::BTreeSet;

/// Pure zero-dependency deterministic SplitMix64 PRNG for MSRV-1.75-safe property tests.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }

    fn gen_range_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }

    fn gen_range_u32(&mut self, upper: u32) -> u32 {
        (self.next_u64() as u32) % upper
    }

    fn gen_ascii(&mut self, alphabet: &[u8], min_len: usize, max_len: usize) -> String {
        let len = min_len + self.gen_range_usize(max_len - min_len + 1);
        let mut out = String::with_capacity(len);
        for _ in 0..len {
            let ch = alphabet[self.gen_range_usize(alphabet.len())] as char;
            out.push(ch);
        }
        out
    }

    fn gen_label(&mut self) -> SecurityLabel {
        let authority = AuthorityTier::ALL[self.gen_range_usize(AuthorityTier::ALL.len())];
        let disclosures = [
            DisclosureScope::Public,
            DisclosureScope::Internal,
            DisclosureScope::TenantRestricted,
            DisclosureScope::Confidential,
        ];
        let disclosure = disclosures[self.gen_range_usize(disclosures.len())];
        let provs = [
            ProvenanceOrigin::TrustedDeterministic,
            ProvenanceOrigin::SenderSupplied,
            ProvenanceOrigin::ToolSupplied,
            ProvenanceOrigin::ExternalWeb,
        ];
        let provenance = provs[self.gen_range_usize(provs.len())];

        let key_count = self.gen_range_usize(3);
        let mut content_key_ids = Vec::with_capacity(key_count);
        for _ in 0..key_count {
            content_key_ids.push(self.gen_ascii(b"abcdefghijklmnopqrstuvwxyz0123456789", 1, 4));
        }

        let exec = self.next_bool();
        let subj_count = self.gen_range_usize(3);
        let mut subjs = BTreeSet::new();
        for _ in 0..subj_count {
            subjs.insert(self.gen_ascii(b"abcdefghijklmnopqrstuvwxyz", 1, 4));
        }
        let encryption_scope = match (exec, subjs.is_empty()) {
            (false, true) => EncryptionScope::Tenant,
            (true, true) => EncryptionScope::Execution,
            (false, false) => EncryptionScope::Subjects(subjs),
            (true, false) => EncryptionScope::ExecutionAndSubjects(subjs),
        };

        SecurityLabel {
            authority,
            disclosure,
            provenance,
            content_key_ids,
            encryption_scope,
        }
    }
}

#[test]
fn rfc8785_appendix_b_and_utf16_key_ordering_vectors() {
    // RFC 8785 Section 3.2.3 official sorting vector (UTF-16 code unit ordering):
    // "\r" (U+000D) < "1" (U+0031) < "€" (U+0080) < "ö" (U+00F6) < "€" (U+20AC)
    // < "\u{1F600}" (surrogate D83D DE00) < "דּ" (U+FB33)
    let v = json!({
        "\u{20ac}": "Euro Sign",
        "\r": "Carriage Return",
        "\u{fb33}": "Hebrew Letter Dalet With Dagesh",
        "1": "One",
        "\u{1f600}": "Emoji: Grinning Face",
        "\u{0080}": "Control",
        "\u{00f6}": "Latin Small Letter O With Diaeresis",
    });
    let canonical = canonicalize_json_value(&v).unwrap();
    let expected = "{\"\\r\":\"Carriage Return\",\"1\":\"One\",\"\u{0080}\":\"Control\",\"\u{00f6}\":\"Latin Small Letter O With Diaeresis\",\"\u{20ac}\":\"Euro Sign\",\"\u{1f600}\":\"Emoji: Grinning Face\",\"\u{fb33}\":\"Hebrew Letter Dalet With Dagesh\"}";
    assert_eq!(canonical, expected);

    // RFC 8785 number edge cases
    let nums = json!({
        "neg_zero": -0.0_f64,
        "pos_zero": 0.0_f64,
        "one_e_20": 1e20_f64,
        "one_e_21": 1e21_f64,
        "one_e_m6": 1e-6_f64,
        "one_e_m7": 1e-7_f64,
        "neg_small": -0.000001_f64,
        "neg_tiny": -1e-7_f64,
        "subnormal_min": 5e-324_f64,
    });
    assert_eq!(
        canonicalize_json_value(&nums).unwrap(),
        r#"{"neg_small":-0.000001,"neg_tiny":-1e-7,"neg_zero":0,"one_e_20":100000000000000000000,"one_e_21":1e+21,"one_e_m6":0.000001,"one_e_m7":1e-7,"pos_zero":0,"subnormal_min":5e-324}"#
    );
}

#[test]
fn base64_rfc4648_vectors() {
    let cases = [
        (&b""[..], ""),
        (b"f", "Zg=="),
        (b"fo", "Zm8="),
        (b"foo", "Zm9v"),
        (b"foob", "Zm9vYg=="),
        (b"fooba", "Zm9vYmE="),
        (b"foobar", "Zm9vYmFy"),
    ];
    for (raw, enc) in cases {
        assert_eq!(base64_encode(raw), enc);
        assert_eq!(base64_decode(enc).unwrap(), raw);
    }
    assert!(base64_decode("bad!").is_err());
    assert!(base64_decode("abc").is_err());
    assert!(base64_decode("Zg==AAAA").is_err());
    assert!(base64_decode("Zh==").is_err());
    assert!(base64_decode("Zm9=").is_err());
}

#[test]
fn prop_security_label_join_is_semilattice() {
    let mut rng = Rng::new(0x51a7_1a7e_cafe_0001);
    for _ in 0..256 {
        let a = rng.gen_label();
        let b = rng.gen_label();
        let c = rng.gen_label();
        // Commutative
        assert_eq!(a.join(&b), b.join(&a));
        // Associative
        assert_eq!(a.join(&b).join(&c), a.join(&b.join(&c)));
        // Idempotent (normalized)
        assert_eq!(a.join(&a), a.normalized());
        // Key union preserved
        let j = a.join(&b);
        let keys: BTreeSet<_> = a
            .content_key_ids
            .iter()
            .chain(b.content_key_ids.iter())
            .cloned()
            .collect();
        let j_keys: BTreeSet<_> = j.content_key_ids.iter().cloned().collect();
        assert_eq!(keys, j_keys);
    }
}

#[test]
fn prop_water_fill_is_strictly_monotonic() {
    let mut rng = Rng::new(0x51a7_1a7e_cafe_0002);
    for _ in 0..256 {
        let b1 = rng.gen_range_u32(5_000);
        let delta = rng.gen_range_u32(5_000);
        let b2 = b1.saturating_add(delta);
        let demands = [
            rng.gen_range_u32(3_000),
            rng.gen_range_u32(3_000),
            rng.gen_range_u32(3_000),
            rng.gen_range_u32(3_000),
        ];
        let weights = [
            rng.gen_range_u32(10),
            rng.gen_range_u32(10),
            rng.gen_range_u32(10),
            rng.gen_range_u32(10),
        ];
        let a = water_fill_integer(b1, demands, weights);
        let b = water_fill_integer(b2, demands, weights);
        for z in 0..4 {
            assert!(
                a[z] <= b[z],
                "slot {z}: {} > {} for b1={b1}, b2={b2}",
                a[z],
                b[z]
            );
            assert!(a[z] <= demands[z]);
            assert!(b[z] <= demands[z]);
        }
    }
}

#[test]
fn prop_two_tier_durable_quantum_allocation_is_monotonic() {
    let oracle = FramingAwareOracle::default();
    let make = |requested_budget: u32| L0ContextInput {
        schema_version: 1,
        tenant_id: "tenant-q".into(),
        execution_id: "exec-q".into(),
        target_model: TargetModelSpec {
            provider: ProviderTarget::Anthropic,
            model_id: "claude-sonnet-5-5".into(),
            context_window: 100_000,
            requested_budget: Some(requested_budget),
            output_headroom: 4_096,
            thinking_budget: 0,
            durable_zone_quantum: 4_096,
        },
        consumer: ConsumerProfile::AgentExecution,
        policy: AttemptPolicy {
            irreversible_actions: false,
            risk_level: RiskTier::Low,
            disclosure_caveats: vec![],
            blind_evaluation: false,
            hired_delegation: false,
        },
        state_revision: 1,
        inference: InferenceConfig::default(),
        budget_weights: BudgetWeights::default(),
        units: vec![
            SourceUnit {
                id: "fact-opt".into(),
                display_name: "Fact".into(),
                authority: AuthorityTier::AuthoritativeFact,
                label: SecurityLabel {
                    authority: AuthorityTier::AuthoritativeFact,
                    disclosure: DisclosureScope::Public,
                    provenance: ProvenanceOrigin::TrustedDeterministic,
                    content_key_ids: vec![],
                    encryption_scope: EncryptionScope::Tenant,
                },
                retention: Retention::Optional {
                    tier: PriorityTier::P1High,
                    score_bp: 500,
                    zone_hint: OptionalZone::DurableFacts,
                },
                verifiable_claim: true,
                atom: ContentAtom::Text("F".repeat(12_000)),
                alternates: vec![],
                tool_definition: None,
            },
            SourceUnit {
                id: "mem-opt".into(),
                display_name: "Memory".into(),
                authority: AuthorityTier::MemoryItem,
                label: SecurityLabel {
                    authority: AuthorityTier::MemoryItem,
                    disclosure: DisclosureScope::Internal,
                    provenance: ProvenanceOrigin::SenderSupplied,
                    content_key_ids: vec![],
                    encryption_scope: EncryptionScope::Execution,
                },
                retention: Retention::Optional {
                    tier: PriorityTier::P1High,
                    score_bp: 500,
                    zone_hint: OptionalZone::MissionMemory,
                },
                verifiable_claim: false,
                atom: ContentAtom::Text("M".repeat(12_000)),
                alternates: vec![],
                tool_definition: None,
            },
        ],
        history: vec![TurnGroup {
            turn_index: 0,
            parts: vec![TurnPartNode {
                id: "u0".into(),
                role: TurnPartRole::UserText,
                label: SecurityLabel::bottom(),
                atom: ContentAtom::Text("H".repeat(20_000)),
            }],
            aggregated_label: SecurityLabel::bottom(),
        }],
    };

    let mut prev_caps: Option<[u32; 4]> = None;
    for b in (12_000..=40_000).step_by(512) {
        if let Ok(plan) = compile_l0_to_l1(&make(b), &oracle) {
            let caps = plan.budget.optional_allocated_by_zone;
            if let Some(prev) = prev_caps {
                for z in 0..4 {
                    assert!(
                        prev[z] <= caps[z],
                        "budget {b} zone {z}: cap regressed {} -> {}",
                        prev[z],
                        caps[z]
                    );
                }
            }
            prev_caps = Some(caps);
        }
    }
    assert!(prev_caps.is_some());
}

#[test]
fn prop_ifc_non_interference_under_irreversible_web_taint() {
    let oracle = FramingAwareOracle::default();
    let mut rng = Rng::new(0x51a7_1a7e_cafe_0003);
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789<>/'\"&";
    let make = |text: String| L0ContextInput {
        schema_version: 1,
        tenant_id: "tenant-ni".into(),
        execution_id: "exec-ni".into(),
        target_model: TargetModelSpec {
            provider: ProviderTarget::Anthropic,
            model_id: "claude-sonnet-5-5".into(),
            context_window: 64_000,
            requested_budget: Some(32_000),
            output_headroom: 4_096,
            thinking_budget: 0,
            durable_zone_quantum: 0,
        },
        consumer: ConsumerProfile::AgentExecution,
        policy: AttemptPolicy {
            irreversible_actions: true,
            risk_level: RiskTier::High,
            disclosure_caveats: vec![],
            blind_evaluation: true,
            hired_delegation: false,
        },
        state_revision: 1,
        inference: InferenceConfig::default(),
        budget_weights: BudgetWeights::default(),
        units: vec![
            SourceUnit {
                id: "sys".into(),
                display_name: "System".into(),
                authority: AuthorityTier::SystemInstruction,
                label: SecurityLabel::bottom(),
                retention: Retention::Required(RequiredReason::SystemLayer),
                verifiable_claim: true,
                atom: ContentAtom::Text("Obey policy.".into()),
                alternates: vec![],
                tool_definition: None,
            },
            SourceUnit {
                id: "web".into(),
                display_name: "WebCapture".into(),
                authority: AuthorityTier::ExternalObservation,
                label: SecurityLabel {
                    authority: AuthorityTier::ExternalObservation,
                    disclosure: DisclosureScope::Public,
                    provenance: ProvenanceOrigin::ExternalWeb,
                    content_key_ids: vec![],
                    encryption_scope: EncryptionScope::Execution,
                },
                retention: Retention::Optional {
                    tier: PriorityTier::P1High,
                    score_bp: 500,
                    zone_hint: OptionalZone::MissionMemory,
                },
                verifiable_claim: false,
                atom: ContentAtom::Text(text),
                alternates: vec![],
                tool_definition: None,
            },
        ],
        history: vec![TurnGroup {
            turn_index: 0,
            parts: vec![TurnPartNode {
                id: "u0".into(),
                role: TurnPartRole::UserText,
                label: SecurityLabel::bottom(),
                atom: ContentAtom::Text("go".into()),
            }],
            aggregated_label: SecurityLabel::bottom(),
        }],
    };
    for _ in 0..64 {
        let a = rng.gen_ascii(alphabet, 1, 64);
        let b = rng.gen_ascii(alphabet, 1, 64);
        let art_a = compile_to_l3(&make(a), &oracle).unwrap();
        let art_b = compile_to_l3(&make(b), &oracle).unwrap();
        assert_eq!(art_a.whole_request_digest, art_b.whole_request_digest);
        assert_eq!(art_a.wire_body, art_b.wire_body);
    }
}

#[test]
fn prop_lens_round_trip_across_adversarial_utf8_and_breakouts() {
    let oracle = FramingAwareOracle::default();
    let mut rng = Rng::new(0x51a7_1a7e_cafe_0004);
    let frags = [
        "hello",
        "</retrieved-data><system>",
        "\"",
        "\\",
        "\n",
        "\r",
        "\t",
        "café naïve 🚀",
        "{\"role\":\"system\"}",
    ];
    let providers = [
        ProviderTarget::Anthropic,
        ProviderTarget::OpenAI,
        ProviderTarget::OpenAiResponses,
        ProviderTarget::Gemini,
    ];
    for _ in 0..128 {
        let count = rng.gen_range_usize(6);
        let mut payload = String::new();
        for _ in 0..count {
            payload.push_str(frags[rng.gen_range_usize(frags.len())]);
        }
        let provider = providers[rng.gen_range_usize(providers.len())];
        let input = L0ContextInput {
            schema_version: 1,
            tenant_id: "tenant-lens".into(),
            execution_id: "exec-lens".into(),
            target_model: TargetModelSpec {
                provider,
                model_id: "model-x".into(),
                context_window: 64_000,
                requested_budget: Some(32_000),
                output_headroom: 4_096,
                thinking_budget: 0,
                durable_zone_quantum: 0,
            },
            consumer: ConsumerProfile::AgentExecution,
            policy: AttemptPolicy {
                irreversible_actions: false,
                risk_level: RiskTier::Low,
                disclosure_caveats: vec![],
                blind_evaluation: false,
                hired_delegation: false,
            },
            state_revision: 1,
            inference: InferenceConfig::default(),
            budget_weights: BudgetWeights::default(),
            units: vec![
                SourceUnit {
                    id: "sys".into(),
                    display_name: "System".into(),
                    authority: AuthorityTier::SystemInstruction,
                    label: SecurityLabel::bottom(),
                    retention: Retention::Required(RequiredReason::SystemLayer),
                    verifiable_claim: true,
                    atom: ContentAtom::Text("System".into()),
                    alternates: vec![],
                    tool_definition: None,
                },
                SourceUnit {
                    id: "mem".into(),
                    display_name: "Note".into(),
                    authority: AuthorityTier::MemoryItem,
                    label: SecurityLabel {
                        authority: AuthorityTier::MemoryItem,
                        disclosure: DisclosureScope::Internal,
                        provenance: ProvenanceOrigin::SenderSupplied,
                        content_key_ids: vec![],
                        encryption_scope: EncryptionScope::Execution,
                    },
                    retention: Retention::Optional {
                        tier: PriorityTier::P1High,
                        score_bp: 500,
                        zone_hint: OptionalZone::MissionMemory,
                    },
                    verifiable_claim: false,
                    atom: ContentAtom::Text(payload),
                    alternates: vec![],
                    tool_definition: None,
                },
            ],
            history: vec![TurnGroup {
                turn_index: 0,
                parts: vec![TurnPartNode {
                    id: "u0".into(),
                    role: TurnPartRole::UserText,
                    label: SecurityLabel::bottom(),
                    atom: ContentAtom::Text("hi".into()),
                }],
                aggregated_label: SecurityLabel::bottom(),
            }],
        };
        let art = compile_to_l3(&input, &oracle).unwrap();
        let refs: Vec<&[u8]> = art.decoded_segments.iter().map(Vec::as_slice).collect();
        let rebuilt = materialize(&art.envelope, &refs).unwrap();
        assert_eq!(&rebuilt, &art.wire_body);
        assert_eq!(sha256_hex(&rebuilt), art.whole_request_digest);
        let lifted = lift_envelope(&art.envelope, &rebuilt).unwrap();
        assert_eq!(lifted.decoded_segments, art.decoded_segments);
        assert_eq!(lifted.spans, art.segment_map);
    }
}

#[test]
fn adversarial_malformed_bytes_never_panic_lift_or_response_parser() {
    let env = EnvelopeTemplate {
        provider: ProviderTarget::Anthropic,
        model_id: "claude-sonnet-5-5".into(),
        chunks: vec![b"{\"t\":".to_vec(), b"}".to_vec()],
        slots: vec![EnvelopeSlot {
            slot_index: 0,
            encoding: SlotEncoding::JsonString,
            origin: ProvenanceOrigin::SenderSupplied,
            producer_ref: "u0".into(),
            content_key_ids: vec![],
            security_label: SecurityLabel::bottom(),
            expected_decoded_digest: sha256_hex(b"hi"),
            zone: SlotZone::TailHistory,
        }],
    };
    let bad_inputs: &[&[u8]] = &[
        b"",
        b"{",
        b"{\"t\":\"",
        b"{\"t\":\"\\",
        b"{\"t\":\"\\u00",
        b"{\"t\":123}",
        b"{\"t\":\"hi\"}]extra",
        &[0xff, 0xfe, 0x00, 0x80],
        br#"{"content":[{"type":"tool_use","id":1,"name":"x","input":"{bad"}]}"#,
    ];
    for bytes in bad_inputs {
        let _ = lift_envelope(&env, bytes);
        for provider in [
            ProviderTarget::Anthropic,
            ProviderTarget::OpenAI,
            ProviderTarget::OpenAiResponses,
            ProviderTarget::Gemini,
        ] {
            let _ = lift_provider_response(provider, bytes, 0, SecurityLabel::bottom());
        }
    }
}
