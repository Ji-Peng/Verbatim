//! Public-claim C2PA manifest extraction, verification, and provenance glue for Verbatim
//! JPEG edit proofs.
//!
//! In the public-claim configuration, the editor extracts only the active manifest's claim
//! CBOR bytes, its COSE_Sign1 signature bytes, and the `c2pa.hash.data` / `c2pa.hash.boxes` /
//! `c2pa.hash.multi-asset` hard-binding assertion's JUMBF superbox content bytes into a compact
//! `.c2pa-claim` file ([`PublicClaim`]). The verifier checks the claim, signature, certificate
//! chain, trust anchor (required by default unless explicitly opted out), and mandatory validity
//! window outside the zero-knowledge proof, then binds the manifest's asset digest(s) and
//! exclusion ranges to the `verbatim-jpeg` proof statement under the verifier's `ProofMode` policy.

pub mod claim;
pub mod cose;
pub mod error;
pub mod jumbf;
pub mod provenance;
pub mod verify;
pub mod x509;

pub use claim::{
    AssetBinding, BoxExclusion, BoxHashEntry, ClaimAction, ClaimVersion, ClaimView,
    HardBindingKind, HashedUri, MultiAssetPart, PUBLIC_CLAIM_VERSION, ParsedBoxHash, ParsedClaim,
    ParsedMultiAsset, PartHashRef, PublicClaim, VerifiedTimestampToken,
    is_actions_assertion_label, is_actions_uri, is_digital_capture_source_type,
    parse_actions_assertion, strict_action_rejection_reason,
};
pub use cose::{
    CoseAlgorithm, ExtractedTimestamp, X5ChainLocation, canonicalize_cose_sign1,
    strip_cose_unprotected_extras,
};
pub use error::C2paError;
pub use jumbf::{ResolvedBoxEntry, ResolvedJpegBoxes, extract_public_claim, resolve_jpeg_boxes};
pub use provenance::{
    ProvenanceError, ProvenanceOutcome, ProvenanceReport, VerifyOptions, claim_policy_rejection,
    verify_provenance,
    verify_provenance_parsed, verify_provenance_parsed_with_options,
    verify_provenance_with_options,
};
pub use verify::{
    AssertionHashStatus, ChainStatus, ClaimDetails, ClaimVerification, ClaimVerifyOptions,
    SignatureStatus, TimeStatus, TrustAnchorStatus, compute_asset_hash, compute_binding_hash,
    verify_jpeg_box_hashes, verify_public_claim, verify_public_claim_with_options,
};
pub use x509::{
    OID_KP_DOCUMENT_SIGNING, OID_KP_EMAIL_PROTECTION, OID_KP_TIME_STAMPING,
    load_trust_anchors_pem,
};
