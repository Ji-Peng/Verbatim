//! One Flock proof that binds a hashed JPEG file to its hidden quantized coefficients and
//! publishes the coefficients selected by a coefficient-domain edit (crop, lossless grayscale,
//! rectangular block redaction, or compositions thereof).
//!
//! Statement: "I know a file F whose SHA-256 over the covered byte ranges is the public digest,
//! whose header (layout and decoding segments) is the public one, and whose entropy-coded
//! segment is the baseline-JPEG encoding of hidden quantized coefficients; the coefficients of
//! the blocks selected by the public edit are the public blocks."
//!
//! - [`layout`]: the public layout and the header check the verifier runs in the clear;
//! - [`gates`]: the gate types and their bit-bus ports;
//! - [`edit`]: the edit abstraction (`Edit`, `EditPlan`), grayscale/redaction/crop writers and checks;
//! - [`crop`]: the pixel rectangle type and backwards-compatible crop helpers;
//! - [`circuit`]: the union circuit, prover and verifier;
//! - [`witness`]: the prover's witness from a file.
//!
//! See `NOTES-jpeg-proof.md` and `NOTES-edits.md` at the workspace root.

pub mod circuit;
pub mod crop;
pub mod edit;
pub mod gates;
pub mod layout;
pub mod util;
pub mod witness;

pub use circuit::{
    CircuitPlan, JpegCircuit, JpegProof, Kind, MAX_NU, MAX_SLOTS, MIN_NU, McuRect, ProofMode, nu_bounds, plan_circuit,
    validate_nu,
};
pub use crop::CropRect;
pub use edit::{
    Edit, EditPlan, MAX_REDACT_RECTS, MAX_RESIZE_DENSE_M, MAX_RESIZE_MCU_COUNT, MAX_WINDOW_DENSE_M, McuPub,
    OutputQuant, OutputSlot, PublishedBlock, REDACTED_BLOCK, ResizeFilter, ResizePlan, ToneMap, parse_rect_list,
};
pub use layout::{DecodeParams, PublicHeader};
pub use util::peak_rss_kib;
pub use witness::Witness;

use flock_prover::proof_io::ZkCircuitProofBundle;
use serde::{Deserialize, Serialize};

/// The public statement of an edit proof.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EditStatement {
    pub header: PublicHeader,
    pub edit: Edit,
    /// Row-capacity exponent `nu` (row capacity `2^nu`). `None` selects the planned value
    /// (raised to the mask table's minimum in zero-knowledge mode); `Some(nu)` pins that exact
    /// exponent and is validated before circuit setup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nu: Option<usize>,
}

/// The public values of an edit proof: the digest and the edit's published coefficient blocks
/// (in canonical ascending `(mcu, blk)` order, with absolute DC values).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditPublic {
    pub digest: [u8; 32],
    pub blocks: Vec<[i16; 64]>,
}

/// The public values of a box-hashed edit proof (`c2pa.hash.boxes`): per-box SHA-256 digests
/// matching `PublicHeader::boxes` 1-to-1 and the edit's published coefficient blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditPublicBoxes {
    pub box_digests: Vec<[u8; 32]>,
    pub blocks: Vec<[i16; 64]>,
}

impl EditStatement {
    /// Domain-separated SHA-256 digest of the public statement `(header, edit, nu)`, binding the
    /// header, edit parameters (including `edit.resize_filter`), and `nu`.
    pub fn digest(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(b"verbatim-edit-statement-v1\0");
        let bytes = serde_json::to_vec(self).expect("EditStatement serializes");
        h.update(&bytes);
        h.finalize().into()
    }

    /// Header check in the clear, edit validation, `nu` range check, and layout derivation.
    /// Rejects invalid `nu` and oversized statements before allocating `Layout::words` or
    /// compiling any gates.
    pub fn prepare(&self, mode: ProofMode) -> Result<(DecodeParams, circuit::Layout), String> {
        let trace = flock_core::setup_trace_enabled();
        let t0 = std::time::Instant::now();
        let params = self.header.check()?;
        let plan = self.edit.plan(&params)?;
        match self.nu {
            Some(n) => circuit::validate_nu_for_header(&self.header, &params, &plan, mode, n)?,
            None => {
                let _ = circuit::nu_bounds_for_header(&self.header, &params, &plan, mode)?;
            }
        }
        let layout = circuit::Layout::try_new(&self.header, &params, plan)?;
        if trace {
            eprintln!(
                "  [setup] prepare (header, edit, layout): +{:.3} s",
                t0.elapsed().as_secs_f64()
            );
        }
        Ok((params, layout))
    }

    fn check_circuit(&self, circuit: &JpegCircuit) -> Result<(), String> {
        if circuit.layout.header != self.header {
            return Err("circuit header does not match statement header".into());
        }
        if circuit.layout.plan.edit != self.edit {
            return Err("circuit edit does not match statement edit".into());
        }
        if let Some(nu) = self.nu
            && circuit.nu != nu
        {
            return Err(format!("circuit nu {} does not match statement nu {nu}", circuit.nu));
        }
        Ok(())
    }

    /// The header check in the clear, edit validation, and circuit setup.
    pub fn setup(&self) -> Result<(DecodeParams, JpegCircuit), String> {
        self.setup_mode(ProofMode::default())
    }

    /// The verifier: header check, edit check, setup, public segment, proof.
    pub fn verify(&self, public: &EditPublic, proof: &JpegProof) -> Result<(), String> {
        let (_, circuit) = self.setup_verifier_mode(ProofMode::default())?;
        self.verify_with(&circuit, public, proof)
    }

    /// The verifier with a circuit already set up for this statement.
    pub(crate) fn verify_with(&self, circuit: &JpegCircuit, public: &EditPublic, proof: &JpegProof) -> Result<(), String> {
        self.header.check()?;
        self.check_circuit(circuit)?;
        if circuit.is_zk() {
            return Err("the proof's mode is not the circuit's".into());
        }
        let segment = circuit.public_segment(&public.digest, &public.blocks)?;
        circuit.verify_segment(&segment, proof).map_err(|e| format!("proof rejected: {e:?}"))
    }

    /// The header check in the clear, edit validation, `nu` check, and the circuit for `mode`.
    pub fn setup_mode(&self, mode: ProofMode) -> Result<(DecodeParams, JpegCircuit), String> {
        let (params, layout) = self.prepare(mode)?;
        let circuit = JpegCircuit::try_with_mode(layout, self.nu, mode)?;
        Ok((params, circuit))
    }

    /// Verifier-only circuit setup for `mode`, omitting prover-only execution plans.
    pub fn setup_verifier_mode(&self, mode: ProofMode) -> Result<(DecodeParams, JpegCircuit), String> {
        let (params, layout) = self.prepare(mode)?;
        let circuit = JpegCircuit::try_for_verifier(layout, self.nu, mode)?;
        Ok((params, circuit))
    }

    /// The verifier of either mode with a circuit set up for this statement in the proof's mode.
    pub(crate) fn verify_proof_with(&self, circuit: &JpegCircuit, public: &EditPublic, proof: &EditProof) -> Result<(), String> {
        self.header.check()?;
        self.check_circuit(circuit)?;
        let _ = circuit.try_pcs_params(&circuit.union_instance())?;
        let segment = circuit.public_segment(&public.digest, &public.blocks)?;
        match (proof, circuit.is_zk()) {
            (EditProof::Clear(p), false) => circuit.verify_segment(&segment, p).map_err(|e| format!("proof rejected: {e:?}")),
            (EditProof::Zk(b), true) => circuit.verify_segment_zk(&segment, b).map_err(|e| format!("proof rejected: {e:?}")),
            _ => Err("the proof's mode is not the circuit's".into()),
        }
    }

    /// The verifier without the original file: header check, setup for the proof's mode, the
    /// published blocks read off `published_file` (which must be exactly the edited JPEG of
    /// those blocks), the public segment from `digest` and those blocks, and the proof.
    /// Returns the verified public values.
    pub fn verify_published(
        &self,
        mode: ProofMode,
        digest: &[u8; 32],
        published_file: &[u8],
        proof: &EditProof,
    ) -> Result<EditPublic, String> {
        let (params, layout) = self.prepare(mode)?;
        let blocks = layout.plan.published_from_file(published_file, &params)?;
        let circuit = JpegCircuit::try_for_verifier(layout, self.nu, mode)?;
        let public = EditPublic { digest: *digest, blocks };
        self.verify_proof_with(&circuit, &public, proof)?;
        Ok(public)
    }

    /// Clear-mode verifier for a box-hashed statement (`c2pa.hash.boxes`).
    pub fn verify_boxes(&self, public: &EditPublicBoxes, proof: &JpegProof) -> Result<(), String> {
        let (_, circuit) = self.setup_verifier_mode(ProofMode::default())?;
        self.header.check()?;
        self.check_circuit(&circuit)?;
        if circuit.is_zk() {
            return Err("the proof's mode is not the circuit's".into());
        }
        let segment = circuit.public_segment_boxes(&public.box_digests, &public.blocks)?;
        circuit.verify_segment(&segment, proof).map_err(|e| format!("proof rejected: {e:?}"))
    }

    /// Verifier without the original file for a box-hashed statement (`c2pa.hash.boxes`).
    pub fn verify_published_boxes(
        &self,
        mode: ProofMode,
        box_digests: &[[u8; 32]],
        published_file: &[u8],
        proof: &EditProof,
    ) -> Result<EditPublicBoxes, String> {
        let (params, layout) = self.prepare(mode)?;
        let blocks = layout.plan.published_from_file(published_file, &params)?;
        let circuit = JpegCircuit::try_for_verifier(layout, self.nu, mode)?;
        self.check_circuit(&circuit)?;
        let _ = circuit.try_pcs_params(&circuit.union_instance())?;
        let segment = circuit.public_segment_boxes(box_digests, &blocks)?;
        match (proof, circuit.is_zk()) {
            (EditProof::Clear(p), false) => {
                circuit.verify_segment(&segment, p).map_err(|e| format!("proof rejected: {e:?}"))?
            }
            (EditProof::Zk(b), true) => {
                circuit.verify_segment_zk(&segment, b).map_err(|e| format!("proof rejected: {e:?}"))?
            }
            _ => return Err("the proof's mode is not the circuit's".into()),
        }
        Ok(EditPublicBoxes {
            box_digests: box_digests.to_vec(),
            blocks,
        })
    }

    /// Verify both the proof and that `published_file` is the edited baseline JPEG matching the
    /// verified public blocks.
    pub fn verify_file(&self, published_file: &[u8], public: &EditPublic, proof: &JpegProof) -> Result<(), String> {
        let (params, circuit) = self.setup_verifier_mode(ProofMode::default())?;
        self.verify_with(&circuit, public, proof)?;
        circuit.layout.plan.check_file(published_file, &params, &public.blocks)
    }
}

/// The prover for any [`Edit`]: returns the statement, the public values and the proof for `file`.
pub fn prove_edit(
    file: &[u8],
    exclusions: &[(usize, usize)],
    edit: Edit,
) -> Result<(EditStatement, EditPublic, JpegProof), String> {
    match prove_edit_mode_with_nu(file, exclusions, edit, ProofMode::default(), None)? {
        (stmt, public, EditProof::Clear(proof)) => Ok((stmt, public, proof)),
        _ => unreachable!("the clear mode gives a clear proof"),
    }
}

/// Maximum wire byte size accepted for a serialized proof bundle (`64 MiB`).
pub const MAX_PROOF_BYTES: usize = 64 * 1024 * 1024;

/// An edit proof of either mode.
#[derive(Clone, Debug)]
pub enum EditProof {
    Clear(JpegProof),
    Zk(ZkCircuitProofBundle),
}

impl EditProof {
    /// Wire bytes: bincode of the commitment and proof (clear), or the zero-knowledge proof
    /// bundle's own format (`ZkCircuitProofBundle::to_bytes`).
    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::Clear(p) => bincode::serialize(&(&p.commitment, &p.proof)).expect("the proof serializes"),
            Self::Zk(b) => b.to_bytes(),
        }
    }

    /// Decode a proof of `mode` from its wire bytes, enforcing [`MAX_PROOF_BYTES`], bounding
    /// internal collection preallocations against `bytes.len()`, and rejecting trailing bytes.
    pub fn from_bytes(mode: ProofMode, bytes: &[u8]) -> Result<Self, String> {
        use bincode::Options as _;
        if bytes.len() > MAX_PROOF_BYTES {
            return Err(format!(
                "proof size {} bytes exceeds maximum {MAX_PROOF_BYTES}",
                bytes.len()
            ));
        }
        match mode {
            ProofMode::Clear(_) => bincode::DefaultOptions::new()
                .with_fixint_encoding()
                .with_limit(bytes.len() as u64)
                .reject_trailing_bytes()
                .deserialize::<Box<(flock_core::pcs::Commitment, flock_core::proof::R1csProofCircuitMerged)>>(bytes)
                .map(|boxed| {
                    let (commitment, proof) = *boxed;
                    Self::Clear(JpegProof { commitment, proof })
                })
                .map_err(|e| format!("proof does not decode: {e}")),
            ProofMode::ZeroKnowledge => ZkCircuitProofBundle::from_bytes(bytes)
                .map(Self::Zk)
                .map_err(|e| format!("proof bundle does not decode: {e:?}")),
        }
    }

    pub fn size(&self) -> usize {
        self.to_bytes().len()
    }
}

/// Everything a verifier receives besides the proof and the published JPEG, as one JSON file:
/// the proof mode, the public header (layout and decoding segments), the edit, the row-capacity
/// exponent `nu`, and the SHA-256 digest (or per-box digests when `header.boxes` is non-empty).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatementFile {
    pub mode: ProofMode,
    pub header: PublicHeader,
    pub edit: Edit,
    /// Row-capacity exponent `nu` (row capacity `2^nu`) the circuit was built with.
    pub nu: usize,
    /// The SHA-256 digest over the covered bytes, lowercase hex (empty when `box_digests` is used).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub digest: String,
    /// Per-box SHA-256 digests (64 lowercase hex digits each, 1-to-1 with `header.boxes`) when
    /// bound via `c2pa.hash.boxes`; empty for single-chain statements.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub box_digests: Vec<String>,
}

#[derive(Deserialize)]
struct RawStatementFile {
    mode: ProofMode,
    header: PublicHeader,
    edit: Edit,
    #[serde(default)]
    nu: Option<usize>,
    #[serde(default)]
    digest: String,
    #[serde(default)]
    box_digests: Vec<String>,
}

fn parse_hex32(hex_str: &str) -> Result<[u8; 32], String> {
    let d = hex_str.as_bytes();
    if d.len() != 64 {
        return Err("the digest is not 64 hex digits".into());
    }
    let nib = |c: u8| (c as char).to_digit(16).map(|v| v as u8).ok_or("the digest is not hex");
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = nib(d[2 * i])? << 4 | nib(d[2 * i + 1])?;
    }
    Ok(out)
}

impl StatementFile {
    /// Build a statement file from a statement whose `nu` is recorded (as returned by
    /// [`prove_edit`], [`prove_edit_mode`], [`prove_edit_mode_with_nu`], and [`prove_edit_zk`]).
    pub fn new(mode: ProofMode, stmt: &EditStatement, digest: &[u8; 32]) -> Self {
        let nu = stmt.nu.expect("StatementFile::new requires EditStatement::nu (use StatementFile::with_nu to supply it explicitly)");
        Self::with_nu(mode, stmt, nu, digest)
    }

    /// Build a statement file with an explicit row-capacity exponent `nu`.
    pub fn with_nu(mode: ProofMode, stmt: &EditStatement, nu: usize, digest: &[u8; 32]) -> Self {
        Self {
            mode,
            header: stmt.header.clone(),
            edit: stmt.edit.clone(),
            nu,
            digest: digest.iter().map(|b| format!("{b:02x}")).collect(),
            box_digests: Vec::new(),
        }
    }

    /// Build a box-hashed statement file (`c2pa.hash.boxes`) from a statement whose `nu` is recorded.
    pub fn new_boxes(mode: ProofMode, stmt: &EditStatement, box_digests: &[[u8; 32]]) -> Self {
        let nu = stmt.nu.expect("StatementFile::new_boxes requires EditStatement::nu");
        Self {
            mode,
            header: stmt.header.clone(),
            edit: stmt.edit.clone(),
            nu,
            digest: String::new(),
            box_digests: box_digests
                .iter()
                .map(|d| d.iter().map(|b| format!("{b:02x}")).collect())
                .collect(),
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("the statement serializes")
    }

    pub fn from_json(s: &str) -> Result<Self, String> {
        let raw: RawStatementFile = serde_json::from_str(s).map_err(|e| format!("statement does not decode: {e}"))?;
        let nu = raw.nu.ok_or_else(|| {
            "statement is missing required field `nu` (row-capacity exponent); older statement files without `nu` are rejected — re-prove with the current prover".to_string()
        })?;
        if raw.header.boxes.is_empty() {
            if !raw.box_digests.is_empty() {
                return Err("statement carries box_digests without header.boxes".into());
            }
            if raw.digest.is_empty() {
                return Err("statement is missing required field `digest`".into());
            }
        } else if raw.box_digests.len() != raw.header.boxes.len() {
            return Err(format!(
                "statement has {} box_digests, expected {} to match header.boxes",
                raw.box_digests.len(),
                raw.header.boxes.len()
            ));
        }
        Ok(Self {
            mode: raw.mode,
            header: raw.header,
            edit: raw.edit,
            nu,
            digest: raw.digest,
            box_digests: raw.box_digests,
        })
    }

    pub fn statement(&self) -> EditStatement {
        EditStatement { header: self.header.clone(), edit: self.edit.clone(), nu: Some(self.nu) }
    }

    pub fn digest_bytes(&self) -> Result<[u8; 32], String> {
        parse_hex32(&self.digest)
    }

    pub fn box_digest_bytes(&self) -> Result<Vec<[u8; 32]>, String> {
        if self.box_digests.len() != self.header.boxes.len() {
            return Err(format!(
                "statement has {} box_digests, expected {}",
                self.box_digests.len(),
                self.header.boxes.len()
            ));
        }
        self.box_digests.iter().map(|s| parse_hex32(s)).collect()
    }
}

/// The prover of either mode with an optional row-capacity exponent override `nu`: returns the
/// statement (recording the exact `nu` used), the public values, and the proof for `file`.
pub fn prove_edit_mode_with_nu(
    file: &[u8],
    exclusions: &[(usize, usize)],
    edit: Edit,
    mode: ProofMode,
    nu: Option<usize>,
) -> Result<(EditStatement, EditPublic, EditProof), String> {
    prove_edit_mode_with_nu_covered(file, exclusions, None, edit, mode, nu)
}

/// [`prove_edit_mode_with_nu`] with an optional `covered_len` restricting SHA-256 coverage to
/// the primary JPEG part `[0, primary_end)` of a multi-asset file (`file_len >= primary_end`).
pub fn prove_edit_mode_with_nu_covered(
    file: &[u8],
    exclusions: &[(usize, usize)],
    covered_len: Option<usize>,
    edit: Edit,
    mode: ProofMode,
    nu: Option<usize>,
) -> Result<(EditStatement, EditPublic, EditProof), String> {
    let header = PublicHeader::from_file_covered(file, exclusions, covered_len)?;
    let base_stmt = EditStatement { header, edit, nu };
    let (_, layout) = base_stmt.prepare(mode)?;
    let (circuit, wit) = rayon::join(
        || JpegCircuit::try_with_mode(layout.clone(), nu, mode),
        || Witness::new(file, &layout),
    );
    drop(layout);
    let mut circuit = circuit?;
    let wit = wit?;
    let stmt = EditStatement { header: base_stmt.header, edit: base_stmt.edit, nu: Some(circuit.nu) };
    let public = EditPublic { digest: wit.digest, blocks: wit.published_blocks(&circuit.layout) };
    let w = circuit.run(&wit);
    drop(wit);
    circuit.release_setup_buffers();
    let segment = circuit.public_segment(&public.digest, &public.blocks)?;
    let proof = if circuit.is_zk() {
        EditProof::Zk(circuit.prove_witness_zk_owned(w, &segment).map_err(|e| format!("zero-knowledge prover: {e}"))?)
    } else {
        EditProof::Clear(circuit.prove_witness_owned(w, &segment))
    };
    Ok((stmt, public, proof))
}

/// The prover of either mode with an optional multi-asset primary-part `covered_len`.
pub fn prove_edit_mode_covered(
    file: &[u8],
    exclusions: &[(usize, usize)],
    covered_len: Option<usize>,
    edit: Edit,
    mode: ProofMode,
) -> Result<(EditStatement, EditPublic, EditProof), String> {
    prove_edit_mode_with_nu_covered(file, exclusions, covered_len, edit, mode, None)
}

/// The prover for a box-hashed JPEG (`c2pa.hash.boxes`) in either mode with optional `nu`.
pub fn prove_edit_boxes_mode_with_nu(
    file: &[u8],
    exclusions: &[(usize, usize)],
    covered_len: Option<usize>,
    boxes: &[(usize, usize)],
    edit: Edit,
    mode: ProofMode,
    nu: Option<usize>,
) -> Result<(EditStatement, EditPublicBoxes, EditProof), String> {
    if boxes.is_empty() {
        return Err("prove_edit_boxes_mode_with_nu requires a non-empty boxes list".into());
    }
    let header = PublicHeader::from_file_boxes(file, exclusions, covered_len, boxes)?;
    let base_stmt = EditStatement { header, edit, nu };
    let (_, layout) = base_stmt.prepare(mode)?;
    let (circuit, wit) = rayon::join(
        || JpegCircuit::try_with_mode(layout.clone(), nu, mode),
        || Witness::new(file, &layout),
    );
    drop(layout);
    let mut circuit = circuit?;
    let wit = wit?;
    let stmt = EditStatement {
        header: base_stmt.header,
        edit: base_stmt.edit,
        nu: Some(circuit.nu),
    };
    let public = EditPublicBoxes {
        box_digests: wit.box_digests.clone(),
        blocks: wit.published_blocks(&circuit.layout),
    };
    let w = circuit.run(&wit);
    drop(wit);
    circuit.release_setup_buffers();
    let segment = circuit.public_segment_boxes(&public.box_digests, &public.blocks)?;
    let proof = if circuit.is_zk() {
        EditProof::Zk(
            circuit
                .prove_witness_zk_owned(w, &segment)
                .map_err(|e| format!("zero-knowledge prover: {e}"))?,
        )
    } else {
        EditProof::Clear(circuit.prove_witness_owned(w, &segment))
    };
    Ok((stmt, public, proof))
}

/// The prover for a box-hashed JPEG (`c2pa.hash.boxes`) in either mode.
pub fn prove_edit_boxes_mode(
    file: &[u8],
    exclusions: &[(usize, usize)],
    covered_len: Option<usize>,
    boxes: &[(usize, usize)],
    edit: Edit,
    mode: ProofMode,
) -> Result<(EditStatement, EditPublicBoxes, EditProof), String> {
    prove_edit_boxes_mode_with_nu(file, exclusions, covered_len, boxes, edit, mode, None)
}

/// The prover of either mode: returns the statement, the public values and the proof for `file`.
pub fn prove_edit_mode(
    file: &[u8],
    exclusions: &[(usize, usize)],
    edit: Edit,
    mode: ProofMode,
) -> Result<(EditStatement, EditPublic, EditProof), String> {
    prove_edit_mode_with_nu(file, exclusions, edit, mode, None)
}

/// The zero-knowledge prover for any [`Edit`].
///
/// Reveals nothing beyond the public statement (`EditStatement` and `EditPublic`). Note that
/// custom `DHT` tables are public statement data (signed header bytes in [`PublicHeader`]) and
/// may reveal symbol statistics of the whole source image, including hidden regions; Annex K
/// files reveal nothing extra.
pub fn prove_edit_zk(
    file: &[u8],
    exclusions: &[(usize, usize)],
    edit: Edit,
) -> Result<(EditStatement, EditPublic, ZkCircuitProofBundle), String> {
    match prove_edit_mode(file, exclusions, edit, ProofMode::ZeroKnowledge)? {
        (s, p, EditProof::Zk(b)) => Ok((s, p, b)),
        _ => unreachable!("the zero-knowledge mode gives a bundle"),
    }
}

/// The public statement of a crop proof (thin wrapper over [`EditStatement`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CropStatement {
    pub header: PublicHeader,
    pub crop: CropRect,
}

/// The public values of a crop proof: the digest and the crop's coefficient blocks (crop MCUs in
/// raster order, blocks in MCU order, absolute DC values).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CropPublic {
    pub digest: [u8; 32],
    pub blocks: Vec<[i16; 64]>,
}

impl CropStatement {
    fn as_edit(&self) -> EditStatement {
        EditStatement { header: self.header.clone(), edit: Edit::crop(self.crop), nu: None }
    }

    /// The header check in the clear, the crop's MCUs, and the circuit (setup).
    pub fn setup(&self) -> Result<(DecodeParams, JpegCircuit), String> {
        self.as_edit().setup()
    }

    /// The verifier: header check, setup, public segment, proof.
    pub fn verify(&self, public: &CropPublic, proof: &JpegProof) -> Result<(), String> {
        let (_, circuit) = self.setup()?;
        self.verify_with(&circuit, public, proof)
    }

    /// The verifier with a circuit already set up for this statement.
    pub(crate) fn verify_with(&self, circuit: &JpegCircuit, public: &CropPublic, proof: &JpegProof) -> Result<(), String> {
        self.header.check()?;
        self.as_edit().check_circuit(circuit)?;
        if circuit.is_zk() {
            return Err("the proof's mode is not the circuit's".into());
        }
        let segment = circuit.public_segment(&public.digest, &public.blocks)?;
        circuit.verify_segment(&segment, proof).map_err(|e| format!("proof rejected: {e:?}"))
    }
}

/// The prover for a crop edit: thin wrapper over [`prove_edit`].
pub fn prove_crop(
    file: &[u8],
    exclusions: &[(usize, usize)],
    crop: CropRect,
) -> Result<(CropStatement, CropPublic, JpegProof), String> {
    let (stmt, public, proof) = prove_edit(file, exclusions, Edit::crop(crop))?;
    Ok((
        CropStatement { header: stmt.header, crop },
        CropPublic { digest: public.digest, blocks: public.blocks },
        proof,
    ))
}

#[cfg(test)]
mod tests {
    use jpeg_ref::entropy::{EncodeTables, TokenKind, decode_ecs, encode_tokens, restuff_ecs};
    use jpeg_ref::parse::{
        ANNEX_K_AC_CHROMINANCE_BITS, ANNEX_K_AC_CHROMINANCE_VALS, ANNEX_K_AC_LUMINANCE_BITS,
        ANNEX_K_AC_LUMINANCE_VALS, ANNEX_K_DC_CHROMINANCE_BITS, ANNEX_K_DC_CHROMINANCE_VALS,
        ANNEX_K_DC_LUMINANCE_BITS, ANNEX_K_DC_LUMINANCE_VALS, parse_jpeg,
    };

    use super::*;

    fn minimal_jpeg_32x32() -> Vec<u8> {
        let mut hdr = vec![0xFF, 0xD8];
        for (id, val) in [(0u8, 16u8), (1u8, 17u8)] {
            hdr.extend([0xFF, 0xDB, 0x00, 67, id]);
            hdr.extend([val; 64]);
        }
        hdr.extend([0xFF, 0xC0, 0x00, 17, 8, 0, 32, 0, 32, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        for (tc_th, bits, vals) in [
            (0x00u8, &ANNEX_K_DC_LUMINANCE_BITS, &ANNEX_K_DC_LUMINANCE_VALS[..]),
            (0x01u8, &ANNEX_K_DC_CHROMINANCE_BITS, &ANNEX_K_DC_CHROMINANCE_VALS[..]),
            (0x10u8, &ANNEX_K_AC_LUMINANCE_BITS, &ANNEX_K_AC_LUMINANCE_VALS[..]),
            (0x11u8, &ANNEX_K_AC_CHROMINANCE_BITS, &ANNEX_K_AC_CHROMINANCE_VALS[..]),
        ] {
            let len = (2 + 1 + 16 + vals.len()) as u16;
            hdr.extend([0xFF, 0xC4]);
            hdr.extend(len.to_be_bytes());
            hdr.push(tc_th);
            hdr.extend_from_slice(bits);
            hdr.extend_from_slice(vals);
        }
        hdr.extend([0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3F, 0x00]);
        let mut skel = hdr.clone();
        skel.extend([0xFF, 0xD9]);
        let parsed = parse_jpeg(&skel).unwrap();
        let blocks = vec![[0i16; 64]; 4 * 6];
        let enc = encode_tokens(&blocks, &EncodeTables::from_parsed(&parsed)).unwrap();
        hdr.extend(restuff_ecs(&enc.bytes, &[]));
        hdr.extend([0xFF, 0xD9]);
        hdr
    }

    #[test]
    fn verify_with_rejects_mismatched_statement() {
        let file = minimal_jpeg_32x32();
        let crop = CropRect { x: 0, y: 0, w: 16, h: 16 };
        let (stmt, public, proof) = prove_edit(&file, &[], Edit::crop(crop)).expect("prove");
        let (_, circuit) = stmt.setup().expect("setup");

        stmt.verify_with(&circuit, &public, &proof).expect("matching statement accepted");
        stmt.verify_proof_with(&circuit, &public, &EditProof::Clear(proof.clone()))
            .expect("matching statement accepted via verify_proof_with");

        // Mismatched header (altered DQT byte).
        let mut bad_hdr = stmt.header.clone();
        let dqt = bad_hdr.segments.iter_mut().find(|s| s.marker == layout::DQT).unwrap();
        dqt.payload.as_mut().unwrap()[1] += 1;
        let stmt_bad_hdr = EditStatement { header: bad_hdr.clone(), edit: stmt.edit.clone(), nu: stmt.nu };
        let err = stmt_bad_hdr.verify_with(&circuit, &public, &proof).unwrap_err();
        assert!(err.contains("header"), "unexpected error: {err}");
        let err = stmt_bad_hdr
            .verify_proof_with(&circuit, &public, &EditProof::Clear(proof.clone()))
            .unwrap_err();
        assert!(err.contains("header"), "unexpected error: {err}");

        // Mismatched edit (different crop rectangle).
        let other_crop = CropRect { x: 16, y: 0, w: 16, h: 16 };
        let stmt_bad_edit = EditStatement { header: stmt.header.clone(), edit: Edit::crop(other_crop), nu: stmt.nu };
        let err = stmt_bad_edit.verify_with(&circuit, &public, &proof).unwrap_err();
        assert!(err.contains("edit"), "unexpected error: {err}");
        let err = stmt_bad_edit
            .verify_proof_with(&circuit, &public, &EditProof::Clear(proof.clone()))
            .unwrap_err();
        assert!(err.contains("edit"), "unexpected error: {err}");

        // Mismatched nu.
        let stmt_bad_nu = EditStatement { header: stmt.header.clone(), edit: stmt.edit.clone(), nu: Some(circuit.nu + 1) };
        let err = stmt_bad_nu.verify_with(&circuit, &public, &proof).unwrap_err();
        assert!(err.contains("nu"), "unexpected error: {err}");

        // CropStatement::verify_with rejects both header and crop mismatches.
        let cpub = CropPublic { digest: public.digest, blocks: public.blocks.clone() };
        let cstmt_ok = CropStatement { header: stmt.header.clone(), crop };
        cstmt_ok.verify_with(&circuit, &cpub, &proof).expect("matching crop statement accepted");
        let cstmt_bad_hdr = CropStatement { header: bad_hdr, crop };
        assert!(cstmt_bad_hdr.verify_with(&circuit, &cpub, &proof).unwrap_err().contains("header"));
        let cstmt_bad_crop = CropStatement { header: stmt.header.clone(), crop: other_crop };
        assert!(cstmt_bad_crop.verify_with(&circuit, &cpub, &proof).unwrap_err().contains("edit"));
        flock_core::scratch::clear();
    }

    #[test]
    fn mcu_subspace_compaction_metrics_and_zk_roundtrip() {
        let file = minimal_jpeg_32x32();
        let edit = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });
        let (stmt, public, clear_proof) = prove_edit(&file, &[], edit.clone()).expect("clear prove");
        let (params, clear_circuit) = stmt.setup().expect("clear setup");
        let rep = clear_circuit.report();
        let mcu_row = rep.rows.iter().find(|r| r.kind == Kind::Mcu).expect("MCU scan table");
        assert_eq!(mcu_row.k_log, 15, "4:2:0 McuScan table must fit in k_log = 15");
        assert!(mcu_row.constraints < 13_000, "expected < 13,000 lowered R1CS rows per 4:2:0 McuScan");
        assert!(mcu_row.useful_bits <= 142 * 128, "expected <= 142 committed words per 4:2:0 McuScan");
        let tok_row = rep.rows.iter().find(|r| r.kind == Kind::Token).expect("TokenBatch table");
        assert_eq!(tok_row.k_log, 14, "TokenBatch (K=31) table must fit in k_log = 14");
        assert!(tok_row.useful_bits <= 93 * 128, "expected <= 93 committed words per 31-token batch");
        assert!(tok_row.constraints < 325 * 31, "expected < 325 lowered R1CS rows per packed token");

        let edited = clear_circuit.layout.plan.write_jpeg(&params, &public.blocks).expect("write edited");
        stmt.verify_published(ProofMode::default(), &public.digest, &edited, &EditProof::Clear(clear_proof))
            .expect("clear verify_published");

        let (zk_stmt, zk_public, zk_bundle) = prove_edit_zk(&file, &[], edit).expect("zk prove");
        zk_stmt
            .verify_published(ProofMode::ZeroKnowledge, &zk_public.digest, &edited, &EditProof::Zk(zk_bundle))
            .expect("zk verify_published");
        flock_core::scratch::clear();
    }

    #[test]
    fn in_mcu_offset_wraparound_rejected_end_to_end() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use circuits_entropy::tables::ScanTables;
        use circuits_entropy::token::{COEF_WORDS, OFF_BITS, WIN_BITS, WIN_WORDS};
        use circuits_entropy::witness::encode_block;
        use crate::circuit::SlotRows;
        use crate::util::{f128, u128_of};
        use crate::witness::coef_words;

        let panic_msg = |err: Box<dyn std::any::Any + Send>| -> String {
            if let Some(s) = err.downcast_ref::<String>() {
                s.clone()
            } else if let Some(s) = err.downcast_ref::<&str>() {
                (*s).to_string()
            } else {
                String::from("<non-string panic>")
            }
        };

        // Part 1: Direct test on `GateKey::Mcu` (`jpeg.mcu`, 122 input words) proving that
        // the single hoisted MSB boundary check `offset_in[27] & ~offset_out[27] = 0` accepts
        // the exact non-wrapping ceiling `2^28 - 81` (`+ 80 == 2^28 - 1`) and rejects final-slot
        // (`2^28 - 80`), mid-MCU (`2^28 - 16`, wrapping inside Y0), and first-slot (`2^28 - 1`)
        // wraparounds on the identical `coef`/`win` words.
        let mcu_cg = crate::gates::compile_jpeg_gate(
            crate::gates::GateKey::Mcu { components: vec![0, 0, 0, 0, 1, 2] },
            7,
            true,
        );
        let tables = ScanTables::annex_k();
        let mask28 = (1u128 << OFF_BITS) - 1;
        let mut mcu_inp = vec![f128(0); 2 + 6 * (COEF_WORDS + WIN_WORDS)];
        mcu_inp[0] = f128(1); // active = 1
        let mut mcu_bits = 0u128;
        for b in 0..6usize {
            let mut blk = [0i16; 64];
            if b < 4 {
                for k in 1..=4 {
                    blk[k] = 1; // Annex K luma `0/1` = 3 bits each (+12 bits/block)
                }
            }
            let cw = coef_words(&blk);
            let base = 2 + b * (COEF_WORDS + WIN_WORDS);
            for (wi, &word_val) in cw.iter().enumerate() {
                mcu_inp[base + wi] = f128(word_val);
            }
            let comp = [0usize, 0, 0, 0, 1, 2][b];
            let toks = encode_block(&blk, &tables.per_component[comp]).unwrap();
            let mut ww = [0u128; WIN_WORDS];
            for (k, tok_opt) in toks.iter().enumerate() {
                if let Some(tok) = tok_opt {
                    mcu_bits += tok.len as u128;
                    let at = WIN_BITS * k;
                    let val = tok.value as u128;
                    ww[at / 128] |= val << (at % 128);
                    if at % 128 + WIN_BITS > 128 {
                        ww[at / 128 + 1] |= val >> (128 - at % 128);
                    }
                }
            }
            for (wi, &word_val) in ww.iter().enumerate() {
                mcu_inp[base + COEF_WORDS + wi] = f128(word_val);
            }
        }
        assert_eq!(mcu_bits, 80);

        // Positive ceiling control (`off_in + 80 == 2^28 - 1`): accepted!
        mcu_inp[1] = f128((1u128 << OFF_BITS) - 81);
        let mut out = Vec::new();
        mcu_cg.gate.eval_walk(&mcu_inp, &mut out);
        assert_eq!(u128_of(out[0]) & mask28, (1u128 << OFF_BITS) - 1);

        // Final-slot, mid-MCU, and first-slot wraparounds: all rejected by `jpeg.mcu`!
        for bad_in in [(1u128 << OFF_BITS) - 80, (1u128 << OFF_BITS) - 16, (1u128 << OFF_BITS) - 1] {
            mcu_inp[1] = f128(bad_in);
            let err = catch_unwind(AssertUnwindSafe(|| {
                mcu_cg.gate.eval_walk(&mcu_inp, &mut Vec::new());
            }))
            .expect_err("jpeg.mcu WalkPlan must reject 28-bit offset wraparound");
            let msg = panic_msg(err);
            assert!(
                msg.contains("jpeg.mcu: the gadget's constraints reject"),
                "unexpected panic message: {msg}"
            );
        }

        // Part 2: End-to-end test on the compacted `JpegCircuit` (`Kind::Token`): tamper token
        // row 1's incoming 28-bit offset to `2^28 - 1` so it wraps past 2^28 while keeping
        // `Tail` untouched, and verify `prove_rows` / `verify_segment` rejects it.
        let file = minimal_jpeg_32x32();
        let edit = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });
        let header = PublicHeader::from_file(&file, &[]).unwrap();
        let stmt = EditStatement { header, edit, nu: None };
        let (_, circuit) = stmt.setup().unwrap();
        let wit = Witness::new(&file, &circuit.layout).unwrap();
        let public = EditPublic { digest: wit.digest, blocks: wit.published_blocks(&circuit.layout) };
        let seg = circuit.public_segment(&public.digest, &public.blocks).unwrap();
        let w = circuit.run(&wit);

        let mut rows = circuit.slot_rows(&w);
        let tok_st_idx = circuit.input_index(Kind::Token, "state_in");
        let (tok_slot, tok_r) = circuit.locate(Kind::Token, 1);
        {
            let SlotRows::Bool(v) = &mut rows[tok_slot] else { unreachable!() };
            let cur = u128_of(v[tok_r][tok_st_idx]);
            v[tok_r][tok_st_idx] = f128((cur & !mask28) | ((1u128 << OFF_BITS) - 1));
        }
        let outcome = catch_unwind(AssertUnwindSafe(|| circuit.prove_rows(&rows, &seg)));
        match outcome {
            Err(err) => {
                let msg = panic_msg(err);
                assert!(
                    msg.contains("jpeg.token") || msg.contains("scoped thread panicked"),
                    "unexpected prover panic: {msg}"
                );
            }
            Ok(forged_proof) => {
                assert!(
                    circuit.verify_segment(&seg, &forged_proof).is_err(),
                    "forged proof with 28-bit token offset wraparound was accepted"
                );
            }
        }
        flock_core::scratch::clear();
    }

    #[test]
    fn forged_token_row_satisfying_local_r1cs_rejected_by_verifier_bit_bus() {
        use circuits_entropy::compact::TOK_IN_AMP;
        use crate::circuit::SlotRows;
        use crate::util::{f128, u128_of};

        // Flip `amp[0]` inside `tok_in0` of `Kind::Token` batch 0: every local R1CS constraint of
        // `TokenRow` and every copy constraint (`state_in` / `state_out`) still holds, so
        // `prove_rows` produces a complete proof without panicking, which `verify_segment` MUST
        // reject via `BitBus` (`SCAN_CHANNEL` / `TOKEN_CHANNEL` multiset mismatch).
        let file = minimal_jpeg_32x32();
        let edit = Edit::crop(CropRect { x: 0, y: 0, w: 16, h: 16 });
        let header = PublicHeader::from_file(&file, &[]).unwrap();
        let stmt = EditStatement { header, edit, nu: None };
        let (_, circuit) = stmt.setup().unwrap();
        let wit = Witness::new(&file, &circuit.layout).unwrap();
        let public = EditPublic { digest: wit.digest, blocks: wit.published_blocks(&circuit.layout) };
        let seg = circuit.public_segment(&public.digest, &public.blocks).unwrap();
        let w = circuit.run(&wit);

        let mut rows = circuit.slot_rows(&w);
        let tok_in0_idx = circuit.input_index(Kind::Token, "tok_in0");
        let (tok_slot, tok_r) = circuit.locate(Kind::Token, 0);
        {
            let SlotRows::Bool(v) = &mut rows[tok_slot] else { unreachable!() };
            let cur = u128_of(v[tok_r][tok_in0_idx]);
            v[tok_r][tok_in0_idx] = f128(cur ^ (1u128 << TOK_IN_AMP));
        }
        let forged_proof = circuit.prove_rows(&rows, &seg);
        assert!(
            circuit.verify_segment(&seg, &forged_proof).is_err(),
            "verifier accepted forged TokenRow proof violating BitBus multiset equality"
        );
        flock_core::scratch::clear();
    }

    #[test]
    fn non_canonical_published_jpeg_rejected() {
        // Build a 32x32 4:2:0 source JPEG whose first luma block has AC[1] = 1 so the cropped
        // canonical bitstream is non-byte-aligned (leaving >= 1 `1`-padding bit at EOF) while
        // still ending with >= 16 trailing zeros (`k = 2..64`) where a redundant ZRL is decodable.
        let mut src = minimal_jpeg_32x32();
        let src_parsed = parse_jpeg(&src).unwrap();
        let mut src_blocks = decode_ecs(&src, &src_parsed).unwrap().blocks;
        src_blocks[0][1] = 1;
        let src_enc = encode_tokens(&src_blocks, &EncodeTables::from_parsed(&src_parsed)).unwrap();
        src.truncate(src_parsed.ecs_range.start);
        src.extend(restuff_ecs(&src_enc.bytes, &[]));
        src.extend([0xFF, 0xD9]);

        let crop = CropRect { x: 0, y: 0, w: 16, h: 16 };
        let (stmt, public, proof) = prove_edit(&src, &[], Edit::crop(crop)).expect("prove crop");
        let (params, circuit) = stmt.setup().expect("setup");
        let plan = &circuit.layout.plan;
        let canonical = plan.write_jpeg(&params, &public.blocks).expect("write canonical JPEG");

        // Positive control: canonical edited JPEG passes every verifier check.
        assert_eq!(plan.published_from_file(&canonical, &params).unwrap(), public.blocks);
        plan.check_file(&canonical, &params, &public.blocks).expect("canonical check_file");
        stmt.verify_file(&canonical, &public, &proof).expect("canonical verify_file");
        stmt.verify_published(
            ProofMode::default(),
            &public.digest,
            &canonical,
            &EditProof::Clear(proof.clone()),
        )
        .expect("canonical verify_published");

        let canon_parsed = parse_jpeg(&canonical).unwrap();
        let canon_decoded = decode_ecs(&canonical, &canon_parsed).unwrap();
        let header_prefix = &canonical[..canon_parsed.ecs_range.start];

        let pack_bits_with_pad = |bits: &[u8], pad_bit: u8| -> Vec<u8> {
            let mut out = Vec::new();
            let mut cur = 0u8;
            let mut n = 0u8;
            for &b in bits {
                cur = (cur << 1) | (b & 1);
                n += 1;
                if n == 8 {
                    out.push(cur);
                    cur = 0;
                    n = 0;
                }
            }
            if n > 0 {
                while n < 8 {
                    cur = (cur << 1) | (pad_bit & 1);
                    n += 1;
                }
                out.push(cur);
            }
            out
        };

        let push_msb = |dst: &mut Vec<u8>, val: u16, len: u8| {
            for shift in (0..len).rev() {
                dst.push(((val >> shift) & 1) as u8);
            }
        };

        // 1. Non-canonical ZRL (`0xF0`, Annex K luma AC code `0b11111111001`, 11 bits) inserted
        //    immediately before Block 0's EOB (`0x00`). `decode_ecs` advances `k` from 2 to 18
        //    (`<= 64`) and decodes the exact same `blocks`, yet `F' != Enc_dct(blocks)`.
        let mut zrl_bits = Vec::new();
        let mut injected_zrl = false;
        for tok in &canon_decoded.tokens {
            if !injected_zrl
                && tok.mcu_index == 0
                && tok.block_index == 0
                && tok.kind == TokenKind::Ac
                && tok.symbol == 0x00
            {
                // Annex K Table K.5 luminance AC ZRL (0xF0) = 11-bit code 11111111001 (0x7F9).
                push_msb(&mut zrl_bits, 0b111_1111_1001, 11);
                injected_zrl = true;
            }
            push_msb(&mut zrl_bits, tok.code_bits, tok.code_len);
            push_msb(&mut zrl_bits, tok.amplitude_bits, tok.amplitude_len);
        }
        assert!(injected_zrl, "expected EOB token in block 0");
        let mut non_canon_zrl = header_prefix.to_vec();
        non_canon_zrl.extend(restuff_ecs(&pack_bits_with_pad(&zrl_bits, 1), &[]));
        non_canon_zrl.extend([0xFF, 0xD9]);

        // 2. Non-canonical `0`-bit final-byte padding instead of Annex F `1`-bit padding.
        let mut orig_bits = Vec::new();
        for tok in &canon_decoded.tokens {
            push_msb(&mut orig_bits, tok.code_bits, tok.code_len);
            push_msb(&mut orig_bits, tok.amplitude_bits, tok.amplitude_len);
        }
        assert_ne!(orig_bits.len() % 8, 0, "expected partial final byte for padding test");
        let mut non_canon_pad = header_prefix.to_vec();
        non_canon_pad.extend(restuff_ecs(&pack_bits_with_pad(&orig_bits, 0), &[]));
        non_canon_pad.extend([0xFF, 0xD9]);

        // 3. Extra unread byte (`0x7F`) appended inside ECS right before `EOI`.
        let mut non_canon_extra_ecs = canonical[..canonical.len() - 2].to_vec();
        non_canon_extra_ecs.push(0x7F);
        non_canon_extra_ecs.extend([0xFF, 0xD9]);

        for (label, bad_file) in [
            ("redundant ZRL before EOB", &non_canon_zrl),
            ("zero-bit final-byte padding", &non_canon_pad),
            ("unread trailing byte in ECS", &non_canon_extra_ecs),
        ] {
            assert_ne!(bad_file.as_slice(), canonical.as_slice(), "{label}");
            // Confirm `decode_ecs` itself still decodes `bad_file` to the exact same coefficients!
            let bad_parsed = parse_jpeg(bad_file).expect("bad_file parses as JPEG");
            assert_eq!(bad_parsed.trailing_bytes, 0, "{label}");
            let bad_decoded = decode_ecs(bad_file, &bad_parsed).expect("bad_file decodes");
            assert_eq!(bad_decoded.blocks, canon_decoded.blocks, "{label}: decodes identically");

            // Every verifier entry point MUST reject the non-canonical encoding!
            let err1 = plan
                .published_from_file(bad_file, &params)
                .expect_err(&format!("{label}: published_from_file must reject"));
            assert!(err1.contains("canonical"), "{label}: unexpected error: {err1}");

            let err2 = plan
                .check_file(bad_file, &params, &public.blocks)
                .expect_err(&format!("{label}: check_file must reject"));
            assert!(err2.contains("canonical"), "{label}: unexpected error: {err2}");

            assert!(
                stmt.verify_file(bad_file, &public, &proof).is_err(),
                "{label}: verify_file must reject"
            );
            assert!(
                stmt.verify_published(
                    ProofMode::default(),
                    &public.digest,
                    bad_file,
                    &EditProof::Clear(proof.clone()),
                )
                .is_err(),
                "{label}: verify_published must reject"
            );
        }
        flock_core::scratch::clear();
    }

    #[test]
    fn resize_filter_statement_and_digest_binding() {
        let file = minimal_jpeg_32x32();
        let hdr = PublicHeader::from_file(&file, &[]).expect("header");
        let stmt_box = EditStatement {
            header: hdr.clone(),
            edit: Edit::resize(2),
            nu: Some(7),
        };
        let stmt_half = EditStatement {
            header: hdr.clone(),
            edit: Edit::resize_with_filter(2, ResizeFilter::HalfScaleIdct),
            nu: Some(7),
        };
        assert_ne!(stmt_box.edit, stmt_half.edit);
        assert_ne!(
            stmt_box.digest(),
            stmt_half.digest(),
            "statement digest must distinguish Box from HalfScaleIdct"
        );
        assert_eq!(stmt_box.edit.describe(), "resize(1/2, box)");
        assert_eq!(stmt_half.edit.describe(), "resize(1/2, halfscale)");

        // StatementFile JSON omits resize_filter for Box (backwards compatibility) and binds
        // "halfscale" for HalfScaleIdct.
        let zero_digest = [0u8; 32];
        let sf_box = StatementFile::new(ProofMode::default(), &stmt_box, &zero_digest);
        let sf_half = StatementFile::new(ProofMode::default(), &stmt_half, &zero_digest);
        let json_box = sf_box.to_json();
        let json_half = sf_half.to_json();
        assert!(!json_box.contains("resize_filter"), "Box JSON must omit resize_filter: {json_box}");
        assert!(json_half.contains("\"resize_filter\":\"halfscale\""), "HalfScaleIdct JSON must carry resize_filter: {json_half}");
        assert_eq!(StatementFile::from_json(&json_box).unwrap().statement(), stmt_box);
        assert_eq!(StatementFile::from_json(&json_half).unwrap().statement(), stmt_half);

        // `resize_filter: HalfScaleIdct` without `resize` is rejected during planning.
        let bad_edit = Edit {
            resize_filter: ResizeFilter::HalfScaleIdct,
            ..Edit::grayscale()
        };
        let params = hdr.check().unwrap();
        assert!(bad_edit.plan(&params).is_err());

        // Both Box and HalfScaleIdct plan, setup, prove, and verify cleanly, have distinct
        // circuit digests, and reject cross-filter verification in both directions.
        let (_, layout) = stmt_half.prepare(ProofMode::default()).expect("prepare halfscale");
        let _ = plan_circuit(&layout, stmt_half.nu, ProofMode::default()).expect("plan halfscale");
        let _ = Witness::new(&file, &layout).expect("witness halfscale");
        let (_, box_circuit) = stmt_box.setup().expect("box setup");
        let (_, half_circuit) = stmt_half.setup().expect("halfscale setup");
        assert_ne!(
            box_circuit.circuit_digest(),
            half_circuit.circuit_digest(),
            "circuit digest must distinguish Box from HalfScaleIdct"
        );

        let (box_stmt, box_pub, box_proof) = prove_edit(&file, &[], Edit::resize(2)).expect("prove box");
        let (half_stmt, half_pub, half_proof) =
            prove_edit(&file, &[], Edit::resize_with_filter(2, ResizeFilter::HalfScaleIdct))
                .expect("prove halfscale");
        box_stmt.verify_with(&box_circuit, &box_pub, &box_proof).expect("box verifies");
        half_stmt.verify_with(&half_circuit, &half_pub, &half_proof).expect("halfscale verifies");

        // Box proof under HalfScaleIdct statement (both with box circuit and halfscale circuit) must fail.
        let mismatch1 = stmt_half.verify_with(&box_circuit, &box_pub, &box_proof).unwrap_err();
        assert!(mismatch1.contains("edit"), "unexpected mismatch error: {mismatch1}");
        assert!(half_stmt.verify_with(&half_circuit, &box_pub, &box_proof).is_err());

        // HalfScaleIdct proof under Box statement (both with halfscale circuit and box circuit) must fail.
        let mismatch2 = stmt_box.verify_with(&half_circuit, &half_pub, &half_proof).unwrap_err();
        assert!(mismatch2.contains("edit"), "unexpected mismatch error: {mismatch2}");
        assert!(box_stmt.verify_with(&box_circuit, &half_pub, &half_proof).is_err());
        flock_core::scratch::clear();
    }
}
