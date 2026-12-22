//! Error types for C2PA manifest extraction, verification, and provenance checking.

use std::fmt;

/// Errors produced when parsing a JPEG/JUMBF manifest store, decoding a `PublicClaim`,
/// loading trust anchors, or checking a claim.
#[derive(Debug)]
pub enum C2paError {
    /// Input does not begin with a JPEG SOI marker (`FF D8`).
    NotAJpeg,
    /// Input is a JPEG with no C2PA manifest store in APP11/JUMBF segments.
    NoManifest,
    /// Malformed JPEG APP11 framing or JUMBF box structure.
    InvalidJumbf(String),
    /// A required C2PA box or field was absent from the active manifest.
    MissingComponent(&'static str),
    /// Malformed CBOR encoding.
    InvalidCbor(String),
    /// Malformed COSE_Sign1 structure.
    InvalidCose(String),
    /// Malformed C2PA claim payload.
    InvalidClaim(String),
    /// Malformed hard-binding assertion payload.
    InvalidAssertion(String),
    /// A C2PA hard-binding mode or hash configuration that cannot be mapped soundly to the
    /// single-chain SHA-256 byte-range statement.
    UnsupportedBinding(String),
    /// Malformed PEM or DER trust anchor input.
    InvalidTrustAnchor(String),
    /// Unsupported container version or serialization error for `.c2pa-claim`.
    Serialization(String),
}

impl fmt::Display for C2paError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAJpeg => write!(f, "input is not a JPEG file (missing SOI marker)"),
            Self::NoManifest => write!(f, "no C2PA manifest found in JPEG"),
            Self::InvalidJumbf(msg) => write!(f, "invalid JUMBF structure: {msg}"),
            Self::MissingComponent(what) => write!(f, "missing C2PA component: {what}"),
            Self::InvalidCbor(msg) => write!(f, "invalid CBOR: {msg}"),
            Self::InvalidCose(msg) => write!(f, "invalid COSE_Sign1: {msg}"),
            Self::InvalidClaim(msg) => write!(f, "invalid C2PA claim: {msg}"),
            Self::InvalidAssertion(msg) => write!(f, "invalid hard-binding assertion: {msg}"),
            Self::UnsupportedBinding(msg) => write!(f, "unsupported C2PA hard binding: {msg}"),
            Self::InvalidTrustAnchor(msg) => write!(f, "invalid trust anchor: {msg}"),
            Self::Serialization(msg) => write!(f, "public claim serialization error: {msg}"),
        }
    }
}

impl std::error::Error for C2paError {}
