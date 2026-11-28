//! Finite product information-flow control (IFC) lattice and total policy evaluator.

use crate::l0::{
    AttemptPolicy, Caveat, ContentAtom, DisclosureScope, FactBlock, ProvenanceOrigin, Retention,
    SecurityLabel,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Coarse atom classification used by the finite IFC product lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AtomClass {
    FreeText,
    TypedJson,
    FactBlock,
    MediaRef,
    DigestOnlyRef,
}

impl AtomClass {
    pub const ALL: [AtomClass; 5] = [
        AtomClass::FreeText,
        AtomClass::TypedJson,
        AtomClass::FactBlock,
        AtomClass::MediaRef,
        AtomClass::DigestOnlyRef,
    ];

    pub fn from_atom(atom: &ContentAtom) -> Self {
        match atom {
            ContentAtom::Text(_) => Self::FreeText,
            ContentAtom::TypedJson(_) => Self::TypedJson,
            ContentAtom::Fact(_) => Self::FactBlock,
            ContentAtom::MediaRef { .. } => Self::MediaRef,
            ContentAtom::DigestOnlyRef { .. } => Self::DigestOnlyRef,
        }
    }
}

/// Coarse retention class used by the finite IFC product lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RetentionClass {
    Required,
    Optional,
}

impl RetentionClass {
    pub const ALL: [RetentionClass; 2] = [RetentionClass::Required, RetentionClass::Optional];

    pub fn from_retention(r: &Retention) -> Self {
        match r {
            Retention::Required(_) => Self::Required,
            Retention::Optional { .. } => Self::Optional,
        }
    }
}

/// Reasons an optional unit may be omitted by IFC or budgeting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum OmissionReason {
    CaveatRefused,
    ConfidentialDelegationBlocked,
    BudgetExceeded,
    CompactionPruned,
}

/// Reasons a required unit fails compilation closed under IFC.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum IfcRefusalReason {
    NoExternalContentCaveat,
    DisclosableOnlyCaveat,
    MaxDisclosureExceeded,
    HiredDelegationConfidential,
}

/// Reason an admitted atom had free text and raw media stripped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RedactionReason {
    IrreversibleWebTaint,
}

/// Total output of evaluating one unit against the finite IFC product lattice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IfcDecision {
    AdmitFull {
        elide_standing: bool,
    },
    AdmitRedactedProjection {
        reason: RedactionReason,
        elide_standing: bool,
    },
    Omit(OmissionReason),
    RefuseRequired(IfcRefusalReason),
}

/// Total finite-lattice IFC evaluator over `(AttemptPolicy, SecurityLabel, AtomClass, RetentionClass)`.
///
/// Rules enforced in deterministic priority order:
/// 1. `Caveat::NoExternalContent` rejects `ProvenanceOrigin::ExternalWeb`.
/// 2. `Caveat::DisclosableOnly` rejects `TenantRestricted` and `Confidential` scopes.
/// 3. `Caveat::MaxDisclosure(cap)` rejects `disclosure > cap`.
/// 4. `policy.hired_delegation` blocks `DisclosureScope::Confidential` data.
/// 5. `policy.irreversible_actions && provenance == ExternalWeb` strips free text, prose hints,
///    and raw web media (`MediaRef`) to safe structured/digest projections (`AdmitRedactedProjection`).
/// 6. `policy.blind_evaluation` flags `elide_standing = true` for `FactBlock` atoms.
pub fn evaluate_ifc(
    policy: &AttemptPolicy,
    label: &SecurityLabel,
    atom_class: AtomClass,
    retention: RetentionClass,
) -> IfcDecision {
    // 1. NoExternalContent caveat
    if policy.disclosure_caveats.contains(&Caveat::NoExternalContent)
        && label.provenance == ProvenanceOrigin::ExternalWeb
    {
        return match retention {
            RetentionClass::Required => IfcDecision::RefuseRequired(IfcRefusalReason::NoExternalContentCaveat),
            RetentionClass::Optional => IfcDecision::Omit(OmissionReason::CaveatRefused),
        };
    }

    // 2. DisclosableOnly caveat (blocks TenantRestricted and Confidential)
    if policy.disclosure_caveats.contains(&Caveat::DisclosableOnly)
        && label.disclosure >= DisclosureScope::TenantRestricted
    {
        return match retention {
            RetentionClass::Required => IfcDecision::RefuseRequired(IfcRefusalReason::DisclosableOnlyCaveat),
            RetentionClass::Optional => IfcDecision::Omit(OmissionReason::CaveatRefused),
        };
    }

    // 3. Explicit MaxDisclosure caveat
    for caveat in &policy.disclosure_caveats {
        if let Caveat::MaxDisclosure(cap) = caveat {
            if label.disclosure > *cap {
                return match retention {
                    RetentionClass::Required => IfcDecision::RefuseRequired(IfcRefusalReason::MaxDisclosureExceeded),
                    RetentionClass::Optional => IfcDecision::Omit(OmissionReason::CaveatRefused),
                };
            }
        }
    }

    // 4. Cross-boundary hired delegation cannot carry Confidential data
    if policy.hired_delegation && label.disclosure == DisclosureScope::Confidential {
        return match retention {
            RetentionClass::Required => {
                IfcDecision::RefuseRequired(IfcRefusalReason::HiredDelegationConfidential)
            }
            RetentionClass::Optional => IfcDecision::Omit(OmissionReason::ConfidentialDelegationBlocked),
        };
    }

    let elide_standing = policy.blind_evaluation && atom_class == AtomClass::FactBlock;

    // 5. Irreversible action vs. ExternalWeb taint: strip free text & raw screenshots/media
    if policy.irreversible_actions && label.provenance == ProvenanceOrigin::ExternalWeb {
        match atom_class {
            AtomClass::FreeText | AtomClass::MediaRef | AtomClass::FactBlock | AtomClass::DigestOnlyRef => {
                return IfcDecision::AdmitRedactedProjection {
                    reason: RedactionReason::IrreversibleWebTaint,
                    elide_standing,
                };
            }
            AtomClass::TypedJson => {
                return IfcDecision::AdmitFull { elide_standing };
            }
        }
    }

    IfcDecision::AdmitFull { elide_standing }
}

/// Applies deterministic redaction and blind-evaluation elision to a `ContentAtom`.
pub fn project_atom(
    atom: &ContentAtom,
    unit_id: &str,
    display_name: &str,
    decision: IfcDecision,
) -> ContentAtom {
    let (redact_web_taint, elide_standing) = match decision {
        IfcDecision::AdmitFull { elide_standing } => (false, elide_standing),
        IfcDecision::AdmitRedactedProjection { elide_standing, .. } => (true, elide_standing),
        IfcDecision::Omit(_) | IfcDecision::RefuseRequired(_) => return atom.clone(),
    };

    match atom {
        ContentAtom::Text(_) if redact_web_taint => ContentAtom::TypedJson(json!({
            "display_name": display_name,
            "redacted": true,
            "redaction_reason": "irreversible_web_taint",
            "unit_id": unit_id,
        })),
        ContentAtom::MediaRef {
            mime_type,
            digest_sha256,
            byte_len,
            ..
        } if redact_web_taint => ContentAtom::TypedJson(json!({
            "byte_len": byte_len,
            "digest_sha256": digest_sha256,
            "display_name": display_name,
            "mime_type": mime_type,
            "redacted": true,
            "redaction_reason": "irreversible_web_taint",
            "unit_id": unit_id,
        })),
        ContentAtom::DigestOnlyRef {
            digest_sha256,
            byte_len,
            ..
        } if redact_web_taint => ContentAtom::DigestOnlyRef {
            digest_sha256: digest_sha256.clone(),
            byte_len: *byte_len,
            summary_hint: None,
        },
        ContentAtom::Fact(fact) => ContentAtom::Fact(FactBlock {
            fact_id: fact.fact_id.clone(),
            statement: if redact_web_taint {
                format!("[REDACTED: {display_name}]")
            } else {
                fact.statement.clone()
            },
            status: fact.status,
            standing_score_bp: if elide_standing {
                None
            } else {
                fact.standing_score_bp
            },
            metadata: fact.metadata.clone(),
        }),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::l0::{AuthorityTier, EncryptionScope, RiskTier};

    #[test]
    fn exhaustive_finite_product_lattice_coverage() {
        let bools = [false, true];
        let risks = [
            RiskTier::Low,
            RiskTier::Medium,
            RiskTier::High,
            RiskTier::Critical,
        ];
        let disclosures = [
            DisclosureScope::Public,
            DisclosureScope::Internal,
            DisclosureScope::TenantRestricted,
            DisclosureScope::Confidential,
        ];
        let provenances = [
            ProvenanceOrigin::TrustedDeterministic,
            ProvenanceOrigin::SenderSupplied,
            ProvenanceOrigin::ToolSupplied,
            ProvenanceOrigin::ExternalWeb,
        ];

        let max_disclosures = [
            None,
            Some(DisclosureScope::Public),
            Some(DisclosureScope::Internal),
            Some(DisclosureScope::TenantRestricted),
            Some(DisclosureScope::Confidential),
        ];

        let mut total_states = 0usize;
        for &irreversible_actions in &bools {
            for &risk_level in &risks {
                for &disclosable_only in &bools {
                    for &no_external in &bools {
                        for &blind_evaluation in &bools {
                            for &hired_delegation in &bools {
                                for &max_disc in &max_disclosures {
                                    let mut caveats = Vec::new();
                                    if disclosable_only {
                                        caveats.push(Caveat::DisclosableOnly);
                                    }
                                    if no_external {
                                        caveats.push(Caveat::NoExternalContent);
                                    }
                                    if let Some(cap) = max_disc {
                                        caveats.push(Caveat::MaxDisclosure(cap));
                                    }
                                    let policy = AttemptPolicy {
                                        irreversible_actions,
                                        risk_level,
                                        disclosure_caveats: caveats,
                                        blind_evaluation,
                                        hired_delegation,
                                    };

                                    for &disclosure in &disclosures {
                                        for &provenance in &provenances {
                                            let label = SecurityLabel {
                                                authority: AuthorityTier::ToolOutput,
                                                disclosure,
                                                provenance,
                                                content_key_ids: vec![],
                                                encryption_scope: EncryptionScope::Tenant,
                                            };
                                            for &atom_class in &AtomClass::ALL {
                                                for &retention in &RetentionClass::ALL {
                                                    total_states += 1;
                                                    let decision = evaluate_ifc(
                                                        &policy,
                                                        &label,
                                                        atom_class,
                                                        retention,
                                                    );

                                                    // Invariant 1: NoExternalContent never admits ExternalWeb
                                                    if no_external
                                                        && provenance == ProvenanceOrigin::ExternalWeb
                                                    {
                                                        assert!(matches!(
                                                            decision,
                                                            IfcDecision::Omit(_)
                                                                | IfcDecision::RefuseRequired(_)
                                                        ));
                                                    }

                                                    // Invariant 2: DisclosableOnly never admits TenantRestricted/Confidential
                                                    if disclosable_only
                                                        && disclosure
                                                            >= DisclosureScope::TenantRestricted
                                                    {
                                                        assert!(matches!(
                                                            decision,
                                                            IfcDecision::Omit(_)
                                                                | IfcDecision::RefuseRequired(_)
                                                        ));
                                                    }

                                                    // Invariant 2b: MaxDisclosure never admits disclosure > cap
                                                    if let Some(cap) = max_disc {
                                                        if disclosure > cap {
                                                            assert!(matches!(
                                                                decision,
                                                                IfcDecision::Omit(_)
                                                                    | IfcDecision::RefuseRequired(_)
                                                            ));
                                                        }
                                                    }

                                                    // Invariant 3: Hired delegation never admits Confidential
                                                    if hired_delegation
                                                        && disclosure == DisclosureScope::Confidential
                                                    {
                                                        assert!(matches!(
                                                            decision,
                                                            IfcDecision::Omit(_)
                                                                | IfcDecision::RefuseRequired(_)
                                                        ));
                                                    }

                                                    // Invariant 4: Irreversible actions never admit unredacted ExternalWeb prose or raw media
                                                    if irreversible_actions
                                                        && provenance == ProvenanceOrigin::ExternalWeb
                                                        && matches!(
                                                            atom_class,
                                                            AtomClass::FreeText | AtomClass::MediaRef
                                                        )
                                                    {
                                                        assert!(!matches!(
                                                            decision,
                                                            IfcDecision::AdmitFull { .. }
                                                        ));
                                                    }

                                                    // Invariant 5: Required units are never silently Omitted
                                                    if retention == RetentionClass::Required {
                                                        assert!(!matches!(
                                                            decision,
                                                            IfcDecision::Omit(_)
                                                        ));
                                                    }

                                                    // Invariant 6: Optional units never produce RefuseRequired
                                                    if retention == RetentionClass::Optional {
                                                        assert!(!matches!(
                                                            decision,
                                                            IfcDecision::RefuseRequired(_)
                                                        ));
                                                    }

                                                    // Invariant 7: Blind evaluation always sets elide_standing on admitted FactBlocks
                                                    if blind_evaluation
                                                        && atom_class == AtomClass::FactBlock
                                                    {
                                                        match decision {
                                                            IfcDecision::AdmitFull { elide_standing }
                                                            | IfcDecision::AdmitRedactedProjection {
                                                                elide_standing,
                                                                ..
                                                            } => assert!(elide_standing),
                                                            IfcDecision::Omit(_)
                                                            | IfcDecision::RefuseRequired(_) => {}
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        assert_eq!(total_states, 102_400);
    }

    #[test]
    fn project_atom_strips_web_prose_and_pixels_and_elides_standing() {
        let media = ContentAtom::MediaRef {
            mime_type: "image/png".into(),
            digest_sha256: "abc123".into(),
            byte_len: 4096,
            image_dims: Some((1280, 720)),
            media_tokens_estimate: 800,
        };
        let projected = project_atom(
            &media,
            "img-1",
            "Captured Page",
            IfcDecision::AdmitRedactedProjection {
                reason: RedactionReason::IrreversibleWebTaint,
                elide_standing: false,
            },
        );
        assert!(matches!(projected, ContentAtom::TypedJson(_)));

        let fact = ContentAtom::Fact(FactBlock {
            fact_id: "f1".into(),
            statement: "Verified claim".into(),
            status: crate::l0::FactStatus::Verified,
            standing_score_bp: Some(9200),
            metadata: json!({"source": "registry"}),
        });
        let blinded = project_atom(
            &fact,
            "fact-1",
            "Claim",
            IfcDecision::AdmitFull {
                elide_standing: true,
            },
        );
        match blinded {
            ContentAtom::Fact(fb) => {
                assert_eq!(fb.standing_score_bp, None);
                assert_eq!(fb.statement, "Verified claim");
            }
            other => panic!("unexpected atom: {other:?}"),
        }
    }
}
