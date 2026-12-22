//! Serialize / deserialize proofs to bytes (and files).
//!
//! Bundle types: [`R1csProofBundleLigerito`] for the base R1CS proof,
//! [`MixedProofBundleLigerito`] for the multi-table mixed proof, and
//! [`ZkCircuitProofBundle`] for a zero-knowledge circuit proof. All pair a
//! proof with its commitment (which the verifier needs); the mixed bundle
//! additionally carries its registry id + counts vector.
//!
//! On-disk format:
//! ```text
//!   bytes 0..5    "FLOCK"                  (5-byte magic)
//!   byte  5       VERSION                  (currently 24)
//!   bytes 6..7    flavor: 2 = R1cs, 4 = Mixed, 6 = R1csAg,
//!                 7 = zero-knowledge circuit proof
//!                 (0, 1, 3 and 5 are reserved and never reused)
//!   bytes 7..     bincode-serialized payload
//! ```
//!
//! The zero-knowledge circuit bundle ([`ZkCircuitProofBundle`]) adds two
//! bytes before its payload: the zero-knowledge format version
//! ([`ZK_FORMAT_VERSION`]) and the proof mode ([`ProofMode`]). The mode is
//! what restores `PcsParams::zk` on the decoded commitment (the flag is not
//! part of the commitment's own encoding, so the bytes of every bundle made
//! with the flag off are unchanged).
//!
//! Versioning is here to make schema changes detectable cleanly: bump
//! `VERSION` whenever a payload field is added/removed/reordered. Forward
//! compatibility is NOT promised — `from_bytes` of a different version is
//! rejected (`UnsupportedVersion`).
//!
//! ## Round-trip example
//! ```ignore
//! let bundle = R1csProofBundleLigerito { commitment, proof };
//! let bytes = bundle.to_bytes();
//! std::fs::write("proof.bin", &bytes)?;
//! ...
//! let bytes = std::fs::read("proof.bin")?;
//! let bundle = R1csProofBundleLigerito::from_bytes(&bytes)?;
//! // Then call e.g. `setup.verify(&bundle.commitment, &bundle.proof, ...)`.
//! ```

use std::{
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
    fs::{File, rename, write},
    io::{Error as IoError, ErrorKind as IoErrorKind, Read, Result as IoResult},
    path::Path,
};

use bincode::{DefaultOptions, Error as BincodeError, Options, serialize_into};
use flock_core::{pcs::Commitment, proof::R1csProofMergedLigerito, verifier::R1csProofCircuitZk};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::mixed::MixedRegistryId;

/// Magic bytes prepended to every serialized proof. Lets readers reject
/// random binary data early.
const MAGIC: [u8; 5] = *b"FLOCK";

/// Maximum accepted proof-bundle size, including the seven-byte header.
/// Current bundles are well below this ceiling; bounding both file reads and
/// bincode prevents malformed length prefixes or oversized files from turning
/// verification into an unbounded allocation.
const MAX_BUNDLE_BYTES: usize = 64 * 1024 * 1024;

/// Format version for the current proof schemas and transcript rules; bump
/// it whenever a payload field or a transcript rule changes.
const VERSION: u8 = 25;

/// Flavor discriminator (1 byte). Lets a generic reader peek what kind of
/// bundle a file holds without parsing the payload first (see
/// [`peek_flavor`]). Values 0, 1, 3, and 5 are reserved.
const FLAVOR_R1CS_LIGERITO: u8 = 2;
const FLAVOR_MIXED_LIGERITO: u8 = 4;
/// The AG-skip twin of [`FLAVOR_R1CS_LIGERITO`]. A separate byte because the
/// payload struct differs (`R1csProofMergedLigeritoAg` carries
/// `BooleanPiopProofAg`), so a reader must not try to parse one as the other.
const FLAVOR_R1CS_LIGERITO_AG: u8 = 6;
/// A zero-knowledge union circuit proof ([`ZkCircuitProofBundle`]).
const FLAVOR_CIRCUIT_ZK: u8 = 7;

/// Version of the zero-knowledge circuit bundle's payload and transcript
/// rules, independent of [`VERSION`] (so that the bytes of the other bundle
/// flavors stay unchanged when it moves).
/// v3: dual-fingerprint grand-product roots are one-time padded with
/// dedicated free-region pads and proven nonzero via `(top_inv, top_inv2)`
/// and two multiplication triples per grand product.
/// v4: the padded wiring and tuple-bus gather values are absorbed on the
/// wiring transcript right after their grand-product replay, before the
/// triple-check and pad-batching challenges.
pub const ZK_FORMAT_VERSION: u8 = 4;

/// The mode of a proof, carried on the wire by the bundles that support
/// more than one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ProofMode {
    /// Zero-knowledge mode: the commitment's parameters carry
    /// `PcsParams::zk = true`.
    ZeroKnowledge = 1,
}

/// What kind of bundle a byte buffer holds. Returned by [`peek_flavor`] so
/// generic readers (the CLI) can dispatch before parsing the payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BundleFlavor {
    R1cs,
    /// The AG-skip boolean zerocheck flavor (aarch64 only). The library's
    /// `prove_fast` still emits the RS flavor; the BLAKE3 benchmark is what
    /// defaults to AG on aarch64.
    R1csAg,
    Mixed,
    /// A zero-knowledge union circuit proof.
    CircuitZk,
}

/// Validate the header (magic + version) and return the bundle flavor,
/// without touching the payload.
pub fn peek_flavor(bytes: &[u8]) -> Result<BundleFlavor, DeserializeError> {
    check_bundle_size(bytes.len())?;
    if bytes.len() < HEADER_LEN {
        return Err(DeserializeError::Truncated);
    }
    if bytes[0..5] != MAGIC {
        return Err(DeserializeError::BadMagic);
    }
    if bytes[5] != VERSION {
        return Err(DeserializeError::UnsupportedVersion(bytes[5]));
    }
    match bytes[6] {
        FLAVOR_R1CS_LIGERITO => Ok(BundleFlavor::R1cs),
        FLAVOR_R1CS_LIGERITO_AG => Ok(BundleFlavor::R1csAg),
        FLAVOR_MIXED_LIGERITO => Ok(BundleFlavor::Mixed),
        FLAVOR_CIRCUIT_ZK => Ok(BundleFlavor::CircuitZk),
        other => Err(DeserializeError::UnknownFlavor(other)),
    }
}

/// Header size = 5-byte magic + 1-byte version + 1-byte flavor.
const HEADER_LEN: usize = 7;

/// Errors from `from_bytes` / `read_from_file`.
#[derive(Debug)]
pub enum DeserializeError {
    /// The 5-byte magic prefix did not match `FLOCK`.
    BadMagic,
    /// The version byte didn't match this build's `VERSION`. The number is
    /// the version found in the file.
    UnsupportedVersion(u8),
    /// The flavor byte was none of `2` (R1cs Ligerito), `4` (Mixed
    /// Ligerito), `6` (R1cs AG), `7` (zero-knowledge circuit).
    UnknownFlavor(u8),
    /// `from_bytes` was called with a slice shorter than `HEADER_LEN`.
    Truncated,
    /// The encoded bundle exceeds [`MAX_BUNDLE_BYTES`].
    TooLarge { len: usize, max: usize },
    /// The expected flavor and the file's flavor disagree (e.g. trying to
    /// load a `MixedProofBundleLigerito` from an R1CS bundle file).
    FlavorMismatch { expected: u8, found: u8 },
    /// The bincode-deserialization step failed (corrupted payload, etc.).
    Bincode(BincodeError),
    /// A zero-knowledge bundle of another zero-knowledge format version.
    UnsupportedZkFormat(u8),
    /// A mode byte this build does not know.
    UnknownMode(u8),
}

impl Display for DeserializeError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::BadMagic => write!(f, "bad magic: not a FLOCK proof file"),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported version {v} (this build expects {VERSION})")
            }
            Self::UnknownFlavor(v) => write!(f, "unknown flavor byte: {v}"),
            Self::Truncated => write!(f, "input shorter than header ({HEADER_LEN} bytes)"),
            Self::TooLarge { len, max } => {
                write!(f, "proof bundle is {len} bytes; maximum is {max}")
            }
            Self::FlavorMismatch { expected, found } => {
                write!(f, "flavor mismatch: expected {expected}, found {found}")
            }
            Self::Bincode(e) => write!(f, "bincode error: {e}"),
            Self::UnsupportedZkFormat(v) => write!(
                f,
                "unsupported zero-knowledge format {v} (this build expects {ZK_FORMAT_VERSION})"
            ),
            Self::UnknownMode(m) => write!(f, "unknown proof mode byte: {m}"),
        }
    }
}

impl Error for DeserializeError {}

impl From<BincodeError> for DeserializeError {
    fn from(e: BincodeError) -> Self {
        Self::Bincode(e)
    }
}

/// Bundles a base R1CS proof with its commitment for self-contained
/// serialization. Verification still needs the relevant [`flock_core::r1cs::BlockR1cs`]
/// (or a `*Setup`) on the verifier side — that's a public artifact derived
/// from the setup parameters, not part of the proof.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct R1csProofBundleLigerito {
    pub commitment: Commitment,
    pub proof: R1csProofMergedLigerito,
}

impl R1csProofBundleLigerito {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + 1024);
        write_header(&mut out, FLAVOR_R1CS_LIGERITO);
        serialize_into(&mut out, self).expect("bincode serialize R1csProofBundleLigerito");
        out
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DeserializeError> {
        let payload = parse_header(bytes, FLAVOR_R1CS_LIGERITO)?;
        deserialize_payload(payload)
    }
}

/// [`R1csProofBundleLigerito`] with the **AG-skip** boolean zerocheck. The
/// AG round-1 kernel is NEON, so this flavor exists on aarch64 only; the
/// BLAKE3 benchmark defaults to it there, while the library's `prove_fast`
/// stays on the RS bundle everywhere (x86 until the AVX-512 port,
/// docs/ag-recursion-plan.md Phase F.1).
/// Same commitment and merged opening; only the boolean zerocheck differs.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct R1csProofBundleLigeritoAg {
    pub commitment: Commitment,
    pub proof: flock_core::proof::R1csProofMergedLigeritoAg,
}

impl R1csProofBundleLigeritoAg {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + 1024);
        write_header(&mut out, FLAVOR_R1CS_LIGERITO_AG);
        bincode::serialize_into(&mut out, self)
            .expect("bincode serialize R1csProofBundleLigeritoAg");
        out
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DeserializeError> {
        let payload = parse_header(bytes, FLAVOR_R1CS_LIGERITO_AG)?;
        deserialize_payload(payload)
    }
}

/// Bundles a multi-table MIXED proof (wire format v6): the built-in
/// registry id — which pins the FULL registry, type list and uniform
/// capacity `nu` included (see [`crate::mixed::MixedRegistryId`]) — the
/// declared counts vector (one `u64` per type, **in slot order**), the
/// commitment to the dense stack, and the merged union proof.
/// The statement proves well-formedness. The commitment opens to tables with the
/// declared counts, every declared row satisfying its type's hash relation
/// — no per-invocation I/O binding.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MixedProofBundleLigerito {
    pub registry_id: MixedRegistryId,
    /// Declared invocation counts, in the registry's slot order.
    pub counts: Vec<u64>,
    pub commitment: Commitment,
    pub proof: R1csProofMergedLigerito,
}

impl MixedProofBundleLigerito {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + 1024);
        write_header(&mut out, FLAVOR_MIXED_LIGERITO);
        serialize_into(&mut out, self).expect("bincode serialize MixedProofBundleLigerito");
        out
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DeserializeError> {
        let payload = parse_header(bytes, FLAVOR_MIXED_LIGERITO)?;
        deserialize_payload(payload)
    }
}

/// A zero-knowledge union circuit proof with its commitment
/// ([`flock_core::verifier::R1csProofCircuitZk`]). Encoded as the header
/// (flavor 7), the zero-knowledge format version, the mode byte, then the
/// bincode payload. Decoding sets `commitment.params.zk` from the mode.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ZkCircuitProofBundle {
    pub commitment: Commitment,
    pub proof: R1csProofCircuitZk,
}

impl ZkCircuitProofBundle {
    pub fn to_bytes(&self) -> Vec<u8> {
        assert!(
            self.commitment.params.zk,
            "a zero-knowledge bundle carries a zero-knowledge commitment"
        );
        let mut out = Vec::with_capacity(HEADER_LEN + 2 + 1024);
        write_header(&mut out, FLAVOR_CIRCUIT_ZK);
        out.push(ZK_FORMAT_VERSION);
        out.push(ProofMode::ZeroKnowledge as u8);
        serialize_into(&mut out, self).expect("bincode serialize ZkCircuitProofBundle");
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, DeserializeError> {
        let payload = parse_header(bytes, FLAVOR_CIRCUIT_ZK)?;
        let [format, mode, rest @ ..] = payload else {
            return Err(DeserializeError::Truncated);
        };
        if *format != ZK_FORMAT_VERSION {
            return Err(DeserializeError::UnsupportedZkFormat(*format));
        }
        if *mode != ProofMode::ZeroKnowledge as u8 {
            return Err(DeserializeError::UnknownMode(*mode));
        }
        let mut bundle: Self = deserialize_payload(rest)?;
        bundle.commitment.params.zk = true;
        Ok(bundle)
    }
}

/// Write a mixed bundle to `path`.
pub fn write_mixed_bundle_ligerito_to_file<P: AsRef<Path>>(
    path: P,
    bundle: &MixedProofBundleLigerito,
) -> IoResult<()> {
    write_bytes_to_file(path, &bundle.to_bytes())
}

/// Read a mixed bundle from `path`.
pub fn read_mixed_bundle_ligerito_from_file<P: AsRef<Path>>(
    path: P,
) -> Result<MixedProofBundleLigerito, BundleReadError> {
    let bytes = read_bytes_from_file(path).map_err(BundleReadError::Io)?;
    MixedProofBundleLigerito::from_bytes(&bytes).map_err(BundleReadError::Deserialize)
}

// ---------------------------------------------------------------------------
// Encoding helpers
// ---------------------------------------------------------------------------

fn write_header(out: &mut Vec<u8>, flavor: u8) {
    out.extend_from_slice(&MAGIC);
    out.push(VERSION);
    out.push(flavor);
}

fn parse_header(bytes: &[u8], expected_flavor: u8) -> Result<&[u8], DeserializeError> {
    check_bundle_size(bytes.len())?;
    if bytes.len() < HEADER_LEN {
        return Err(DeserializeError::Truncated);
    }
    if bytes[0..5] != MAGIC {
        return Err(DeserializeError::BadMagic);
    }
    let v = bytes[5];
    if v != VERSION {
        return Err(DeserializeError::UnsupportedVersion(v));
    }
    let flavor = bytes[6];
    if flavor != FLAVOR_R1CS_LIGERITO
        && flavor != FLAVOR_R1CS_LIGERITO_AG
        && flavor != FLAVOR_MIXED_LIGERITO
        && flavor != FLAVOR_CIRCUIT_ZK
    {
        return Err(DeserializeError::UnknownFlavor(flavor));
    }
    if flavor != expected_flavor {
        return Err(DeserializeError::FlavorMismatch {
            expected: expected_flavor,
            found: flavor,
        });
    }
    Ok(&bytes[HEADER_LEN..])
}

fn check_bundle_size(len: usize) -> Result<(), DeserializeError> {
    if len > MAX_BUNDLE_BYTES {
        Err(DeserializeError::TooLarge {
            len,
            max: MAX_BUNDLE_BYTES,
        })
    } else {
        Ok(())
    }
}

fn deserialize_payload<T: DeserializeOwned>(payload: &[u8]) -> Result<T, DeserializeError> {
    Ok(DefaultOptions::new()
        // Preserve the wire encoding used by bincode's top-level helpers.
        .with_fixint_encoding()
        .with_limit((MAX_BUNDLE_BYTES - HEADER_LEN) as u64)
        .reject_trailing_bytes()
        .deserialize(payload)?)
}

// ---------------------------------------------------------------------------
// File-IO conveniences
// ---------------------------------------------------------------------------

/// Atomically write `bytes` to `path` (write-then-rename via the
/// stdlib — best-effort; on error the rename may leave a temp file behind).
pub fn write_bytes_to_file<P: AsRef<Path>>(path: P, bytes: &[u8]) -> IoResult<()> {
    let path = path.as_ref();
    let tmp = match path.parent() {
        Some(dir) => dir.join(format!(
            ".{}.tmp",
            path.file_name()
                .and_then(|f| f.to_str())
                .unwrap_or("flock-proof")
        )),
        None => Path::new(".flock-proof.tmp").to_path_buf(),
    };
    write(&tmp, bytes)?;
    rename(&tmp, path)
}

/// Read proof bytes from a file without ever buffering more than
/// [`MAX_BUNDLE_BYTES`]. The `take` guard also handles a file growing between
/// its metadata check and the read.
pub fn read_bytes_from_file<P: AsRef<Path>>(path: P) -> IoResult<Vec<u8>> {
    let mut file = File::open(path)?;
    let declared_len = file.metadata()?.len();
    if declared_len > MAX_BUNDLE_BYTES as u64 {
        return Err(IoError::new(
            IoErrorKind::InvalidData,
            format!("proof bundle is {declared_len} bytes; maximum is {MAX_BUNDLE_BYTES}"),
        ));
    }
    let mut bytes = Vec::with_capacity(declared_len as usize);
    file.by_ref()
        .take(MAX_BUNDLE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_BUNDLE_BYTES {
        return Err(IoError::new(
            IoErrorKind::InvalidData,
            format!("proof bundle exceeded the {MAX_BUNDLE_BYTES}-byte maximum while reading"),
        ));
    }
    Ok(bytes)
}

/// Combined error returned by file-read helpers: either IO failed or the
/// bytes weren't a valid bundle.
#[derive(Debug)]
pub enum BundleReadError {
    Io(IoError),
    Deserialize(DeserializeError),
}

impl Display for BundleReadError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Deserialize(e) => write!(f, "deserialize error: {e}"),
        }
    }
}

impl Error for BundleReadError {}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::{array::from_fn, env::temp_dir, fs::remove_file};

    use bincode::serialize;
    use flock_core::{pcs::ligerito::LigeritoProfile, test_rng::Rng};
    use flock_hash::blake3_compress;
    use flock_prover_test_inputs::{random_blake3_inputs, random_sha2_inputs};
    use flock_transcript::challenger::FsChallenger;

    use crate::{
        mixed::{MixedCounts, MixedRegistryId, MixedSetup},
        proof_io::{
            BundleFlavor, DeserializeError, FLAVOR_MIXED_LIGERITO, FLAVOR_R1CS_LIGERITO,
            HEADER_LEN, MAGIC, MAX_BUNDLE_BYTES, MixedProofBundleLigerito,
            R1csProofBundleLigerito, VERSION, check_bundle_size,
            deserialize_payload, peek_flavor, read_bytes_from_file,
            read_mixed_bundle_ligerito_from_file, write_bytes_to_file,
            write_mixed_bundle_ligerito_to_file,
        },
        r1cs_hashes::blake3::{Blake3Setup, Compression},
    };

    /// Build a small honest BLAKE3 chain (n=8) for the bundle tests.
    fn honest_chain(n: usize, seed: u64) -> (Vec<Compression>, [u32; 8], [u32; 8]) {
        let mut rng = Rng::new(seed);
        let mut cv: [u32; 8] = from_fn(|_| rng.next_u64() as u32);
        let cv0 = cv;
        let mut blocks = Vec::with_capacity(n);
        for _ in 0..n {
            let m: [u32; 16] = from_fn(|_| rng.next_u64() as u32);
            let counter = 0u64;
            let block_len = 64u32;
            let flags = 0u32;
            blocks.push((cv, m, counter, block_len, flags));
            let st = blake3_compress(&cv, &m, counter, block_len, flags);
            cv = st[0..8].try_into().unwrap();
        }
        (blocks, cv0, cv)
    }

    /// Default Ligerito bundle roundtrip, byte-flip rejection, and file
    /// roundtrip. Requires m ≥ 21 — use n_blocks=256 (m=22 with K_LOG=14).
    #[test]
    #[ignore] // Heavier — run with `cargo test r1cs_bundle_roundtrip -- --ignored --nocapture`
    fn r1cs_bundle_roundtrip() {
        // K=256 → n_log=8 → m=22 with BLAKE3 K_LOG=14 (smallest Ligerito target).
        let setup = Blake3Setup::new(256);
        let (blocks, _, _) = honest_chain(256, 0xDEAD_5170);
        let mut ch = FsChallenger::new(b"flock-proofio-lig");
        let (proof, commitment, _claim) = setup.prove_fast(&blocks, &mut ch);

        let bundle = R1csProofBundleLigerito {
            commitment: commitment.clone(),
            proof: proof.clone(),
        };
        let bytes = bundle.to_bytes();
        assert_eq!(&bytes[0..5], &MAGIC);
        assert_eq!(bytes[5], VERSION);
        assert_eq!(bytes[6], FLAVOR_R1CS_LIGERITO);

        let bundle2 = R1csProofBundleLigerito::from_bytes(&bytes).expect("must round-trip");
        assert_eq!(bundle2.commitment.cap, commitment.cap);

        let mut chv = FsChallenger::new(b"flock-proofio-lig");
        setup
            .verify(&bundle2.commitment, &bundle2.proof, &mut chv)
            .expect("verify round-tripped Ligerito R1cs proof");

        // Byte-flipping inside the payload should make verification reject.
        // The flip can either fail deserialization OR succeed-then-fail-at-
        // verify; either is acceptable evidence the proof was consumed.
        let flip_at = HEADER_LEN + (bytes.len() - HEADER_LEN) / 2;
        let mut mutated = bytes.clone();
        mutated[flip_at] ^= 0xFF;
        match R1csProofBundleLigerito::from_bytes(&mutated) {
            Err(_) => {}
            Ok(bundle3) => {
                let mut chv = FsChallenger::new(b"flock-proofio-lig");
                let res = setup.verify(&bundle3.commitment, &bundle3.proof, &mut chv);
                assert!(res.is_err(), "verify must reject byte-mutated proof");
            }
        }

        // File roundtrip.
        let path = temp_dir().join("flock-proofio-roundtrip.bin");
        write_bytes_to_file(&path, &bytes).expect("write");
        let read_back = read_bytes_from_file(&path).expect("read");
        let _ = remove_file(&path);
        let bundle4 = R1csProofBundleLigerito::from_bytes(&read_back).expect("file round-trip");
        let mut chv = FsChallenger::new(b"flock-proofio-lig");
        setup
            .verify(&bundle4.commitment, &bundle4.proof, &mut chv)
            .expect("verify after file round-trip");

        eprintln!(
            "Ligerito R1csProofBundle: {} bytes ({:.1} KB)",
            bytes.len(),
            bytes.len() as f64 / 1024.0
        );
    }

    /// Mixed bundle (current wire version, merged transport) end-to-end:
    /// prove a small partial-count mixed
    /// instance on the nu7 tier, serialize, roundtrip, verify from the
    /// deserialized bundle (registry rebuilt from the id, counts from the
    /// bundle), and reject count tampering.
    #[test]
    #[ignore] // Heavier — run with `cargo test mixed_bundle_roundtrip -- --ignored`
    fn mixed_bundle_roundtrip_and_verify() {
        let setup = MixedSetup::new(MixedRegistryId::Blake3Sha2Nu7);
        let mut rng = Rng::new(0x0511_31ED);
        let sha2_inputs = random_sha2_inputs(&mut rng, 100);
        let blake3_inputs = random_blake3_inputs(&mut rng, 37);

        let mut ch = FsChallenger::new(b"flock-proofio-mixed");
        let (proof, commitment, _claim) =
            setup.prove(&sha2_inputs, &blake3_inputs, Default::default(), &mut ch);

        let bundle = MixedProofBundleLigerito {
            registry_id: setup.id,
            counts: vec![100, 37],
            commitment,
            proof,
        };
        let bytes = bundle.to_bytes();
        assert_eq!(&bytes[0..5], &MAGIC);
        assert_eq!(bytes[5], VERSION);
        assert_eq!(bytes[6], FLAVOR_MIXED_LIGERITO);
        assert!(matches!(peek_flavor(&bytes), Ok(BundleFlavor::Mixed)));

        let bundle2 = MixedProofBundleLigerito::from_bytes(&bytes).expect("must round-trip");
        assert_eq!(bundle2.registry_id, bundle.registry_id);
        assert_eq!(bundle2.counts, bundle.counts);
        assert_eq!(bundle2.commitment.cap, bundle.commitment.cap);

        let mut bytes_with_suffix = bytes.clone();
        bytes_with_suffix.push(0);
        assert!(
            MixedProofBundleLigerito::from_bytes(&bytes_with_suffix).is_err(),
            "a valid bundle with trailing bytes must be rejected"
        );

        // Verify from the deserialized bundle alone (+ the rebuilt tier).
        let setup2 = MixedSetup::new(bundle2.registry_id);
        let counts = MixedCounts {
            sha2: bundle2.counts[0] as usize,
            blake3: bundle2.counts[1] as usize,
        };
        let mut chv = FsChallenger::new(b"flock-proofio-mixed");
        setup2
            .verify(
                counts,
                bundle2.commitment.params.profile,
                &bundle2.commitment,
                &bundle2.proof,
                &mut chv,
            )
            .expect("verify round-tripped mixed proof");

        // Verification policy is caller-selected. A valid Fast proof must
        // not be accepted when the caller requests a compatibility profile.
        let mut chv = FsChallenger::new(b"flock-proofio-mixed");
        assert!(
            setup2
                .verify(
                    counts,
                    LigeritoProfile::Fast100,
                    &bundle2.commitment,
                    &bundle2.proof,
                    &mut chv,
                )
                .is_err(),
            "proof-carried profile must not override verifier policy"
        );

        // Tampered counts must reject (they bind before any challenge).
        let mut chv = FsChallenger::new(b"flock-proofio-mixed");
        assert!(
            setup2
                .verify(
                    MixedCounts {
                        sha2: 101,
                        blake3: 37
                    },
                    bundle2.commitment.params.profile,
                    &bundle2.commitment,
                    &bundle2.proof,
                    &mut chv,
                )
                .is_err(),
            "tampered counts must reject"
        );

        // File roundtrip.
        let path = temp_dir().join("flock-proofio-mixed-roundtrip.bin");
        write_mixed_bundle_ligerito_to_file(&path, &bundle).expect("write");
        let bundle3 = read_mixed_bundle_ligerito_from_file(&path).expect("file round-trip");
        let _ = remove_file(&path);
        assert_eq!(bundle3.counts, bundle.counts);

        eprintln!(
            "Mixed proof bundle ({}, counts sha2=100 blake3=37): {} bytes ({:.1} KB)",
            bundle.registry_id.as_str(),
            bytes.len(),
            bytes.len() as f64 / 1024.0
        );
    }

    /// Deterministic input generators shared with the mixed bundle test.
    mod flock_prover_test_inputs {
        use std::array::from_fn;

        use flock_core::test_rng::Rng;

        use crate::r1cs_hashes::{
            blake3::Compression as Blake3Compression, sha2::Compression as Sha2Compression,
        };

        pub fn random_blake3_inputs(rng: &mut Rng, n: usize) -> Vec<Blake3Compression> {
            (0..n)
                .map(|_| {
                    let cv: [u32; 8] = from_fn(|_| rng.next_u64() as u32);
                    let m: [u32; 16] = from_fn(|_| rng.next_u64() as u32);
                    (cv, m, rng.next_u64(), 64u32, 11u32)
                })
                .collect()
        }

        pub fn random_sha2_inputs(rng: &mut Rng, n: usize) -> Vec<Sha2Compression> {
            (0..n)
                .map(|_| {
                    (
                        from_fn(|_| rng.next_u64() as u32),
                        from_fn(|_| rng.next_u64() as u32),
                    )
                })
                .collect()
        }
    }

    /// Mixed flavor header mechanics (cheap): peek_flavor on both flavors,
    /// mixed-vs-R1cs flavor mismatch, and version strictness for the mixed
    /// reader.
    #[test]
    fn mixed_flavor_header_checks() {
        let mut bytes = vec![0u8; HEADER_LEN + 10];
        bytes[0..5].copy_from_slice(&MAGIC);
        bytes[5] = VERSION;
        for (flavor, expect) in [
            (FLAVOR_R1CS_LIGERITO, BundleFlavor::R1cs),
            (FLAVOR_MIXED_LIGERITO, BundleFlavor::Mixed),
        ] {
            bytes[6] = flavor;
            assert!(matches!(peek_flavor(&bytes), Ok(f) if f == expect));
        }

        // R1cs-flavored header read as Mixed: flavor mismatch.
        bytes[6] = FLAVOR_R1CS_LIGERITO;
        assert!(matches!(
            MixedProofBundleLigerito::from_bytes(&bytes),
            Err(DeserializeError::FlavorMismatch {
                expected: FLAVOR_MIXED_LIGERITO,
                found: FLAVOR_R1CS_LIGERITO
            })
        ));

        // Old version (v20) rejected — strict versioning.
        bytes[5] = VERSION - 1;
        bytes[6] = FLAVOR_MIXED_LIGERITO;
        assert!(matches!(
            MixedProofBundleLigerito::from_bytes(&bytes),
            Err(DeserializeError::UnsupportedVersion(v)) if v == VERSION - 1
        ));
        assert!(matches!(
            peek_flavor(&bytes),
            Err(DeserializeError::UnsupportedVersion(v)) if v == VERSION - 1
        ));
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = vec![0u8; HEADER_LEN + 10];
        bytes[0..5].copy_from_slice(b"NOPE!");
        bytes[5] = VERSION;
        bytes[6] = FLAVOR_R1CS_LIGERITO;
        let res = R1csProofBundleLigerito::from_bytes(&bytes);
        assert!(matches!(res, Err(DeserializeError::BadMagic)));
    }

    #[test]
    fn rejects_unsupported_version() {
        let mut bytes = vec![0u8; HEADER_LEN + 10];
        bytes[0..5].copy_from_slice(&MAGIC);
        bytes[5] = VERSION.wrapping_add(1);
        bytes[6] = FLAVOR_R1CS_LIGERITO;
        let res = R1csProofBundleLigerito::from_bytes(&bytes);
        assert!(matches!(res, Err(DeserializeError::UnsupportedVersion(_))));
    }

    #[test]
    fn rejects_flavor_mismatch() {
        // Mixed-flavored header — try to read as R1cs. Header validation
        // fails before any payload deserialization, so zero payload is fine.
        let mut bytes = vec![0u8; HEADER_LEN + 10];
        bytes[0..5].copy_from_slice(&MAGIC);
        bytes[5] = VERSION;
        bytes[6] = FLAVOR_MIXED_LIGERITO;
        let res = R1csProofBundleLigerito::from_bytes(&bytes);
        assert!(matches!(
            res,
            Err(DeserializeError::FlavorMismatch {
                expected: FLAVOR_R1CS_LIGERITO,
                found: FLAVOR_MIXED_LIGERITO
            })
        ));
    }

    #[test]
    fn rejects_legacy_basefold_flavor() {
        // Flavor bytes 0/1 were the legacy BaseFold bundles — now unknown.
        for legacy in [0u8, 1u8] {
            let mut bytes = vec![0u8; HEADER_LEN + 10];
            bytes[0..5].copy_from_slice(&MAGIC);
            bytes[5] = VERSION;
            bytes[6] = legacy;
            let res = R1csProofBundleLigerito::from_bytes(&bytes);
            assert!(matches!(res, Err(DeserializeError::UnknownFlavor(f)) if f == legacy));
        }
    }

    #[test]
    fn rejects_truncated() {
        let res = R1csProofBundleLigerito::from_bytes(&[0u8; 3]);
        assert!(matches!(res, Err(DeserializeError::Truncated)));
    }

    #[test]
    fn bounded_decoder_rejects_trailing_bytes() {
        let mut payload = serialize(&0x1280_u64).expect("serialize test value");
        payload.push(0);
        assert!(deserialize_payload::<u64>(&payload).is_err());
    }

    #[test]
    fn bounded_decoder_rejects_impossible_vector_length() {
        // Fixed-width bincode represents a Vec length as a little-endian u64.
        // The byte limit rejects this before attempting the requested
        // allocation.
        let payload = u64::MAX.to_le_bytes();
        assert!(deserialize_payload::<Vec<u8>>(&payload).is_err());
    }

    #[test]
    fn rejects_bundle_above_size_ceiling() {
        assert!(matches!(
            check_bundle_size(MAX_BUNDLE_BYTES + 1),
            Err(DeserializeError::TooLarge {
                len,
                max: MAX_BUNDLE_BYTES
            }) if len == MAX_BUNDLE_BYTES + 1
        ));
    }
}
