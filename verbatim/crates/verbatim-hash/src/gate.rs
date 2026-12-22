//! Wireable Flock gate types for SHA-256 compression and sub-word padding.
//!
//! - [`Sha256Gate`] wraps Flock's existing hand-tuned SHA-256 compression R1CS
//!   (`flock_prover::r1cs_hashes::sha2`) without duplicating any constraints,
//!   exposing `H_in` (2 words), `M` (4 words), and `H_out` (2 words) in its
//!   128-bit `IoWord` schema and reusing `generate_witness_batch_major_partial_into`.
//! - [`pad_word_gate`] constructs a tiny pure-linear [`BooleanGate`] (`k_log = 9`,
//!   0 AND constraints) that splices `rem` private message bytes (`1..=15`) with
//!   `16 - rem` fixed public padding bytes inside a single 128-bit boundary word.

use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

use flock_core::{
    circuit::{
        boolean::{
            BooleanCircuit, BooleanGate, BooleanGateError, CircuitBuilder, ColumnRole,
            ColumnSchema, ColumnVisitor,
        },
        builder::{GateType, SlotWitness},
    },
    lincheck::LincheckCircuit,
    r1cs::BlockR1cs,
    schedule::{IoWord, TableType},
    union::SlotWitnessDest,
};
use flock_field::F128;
use flock_prover::r1cs_hashes::sha2::{self, Compression};

use crate::encoding::{
    byte_bit_position, pack_state, prefix_bit_mask, unpack_state, unpack_u32x4,
};

/// `k_log` of [`pad_word_gate`]: 3 × 128 wired bits + 1 constant-one bit = 385
/// useful bits, which fits in `2^9 = 512` bits (4 committed words per row).
pub const PAD_WORD_K_LOG: usize = 9;

/// `cell.get_or_init(init)` without holding the cell while `init` runs. The initializers
/// here compile circuits with rayon; a rayon worker that waits inside an initializer can
/// steal a job that waits on the same cell, which deadlocks. Racing callers build the same
/// value and the first one stored wins.
fn init_once<T>(cell: &OnceLock<T>, init: impl FnOnce() -> T) -> &T {
    if let Some(v) = cell.get() {
        return v;
    }
    let v = init();
    let _ = cell.set(v);
    cell.get().expect("set above")
}

/// Process-wide cached SHA-256 base `BlockR1cs` (the block matrices `A_0, B_0`
/// are independent of `nu`; CSC transpose is warmed on demand via
/// [`warm_sha256_gate_for`]).
fn sha256_base_r1cs() -> &'static BlockR1cs {
    static R1CS: OnceLock<BlockR1cs> = OnceLock::new();
    init_once(&R1CS, || {
        flock_core::setup_prof::stage("r1cs", || {
            if BASE_WITH_CSC.load(Ordering::Relaxed) {
                sha2::build_block_r1cs(7)
            } else {
                sha2::build_block_r1cs_rows(7)
            }
        })
    })
}

/// Whether the base R1CS is built together with its column-form CSC (provers)
/// or from rows only (verifier setups that fold row-major and never read the
/// CSC). Cleared by `warm_sha256_gate_for(false)` before the first build.
static BASE_WITH_CSC: AtomicBool = AtomicBool::new(true);

fn sha256_table_with_zeroed() -> &'static TableType {
    static TABLE: OnceLock<TableType> = OnceLock::new();
    init_once(&TABLE, || {
        TableType::from_block_r1cs(sha256_base_r1cs())
            .with_io_schema(sha256_io_schema())
            .with_zeroed_linear_words()
    })
}

fn sha256_table_full() -> &'static TableType {
    static TABLE: OnceLock<TableType> = OnceLock::new();
    init_once(&TABLE, || {
        TableType::from_block_r1cs(sha256_base_r1cs()).with_io_schema(sha256_io_schema())
    })
}

/// Pre-build the process-wide SHA-256 base R1CS, CSC transpose, and zeroed-word
/// table metadata so callers can overlap SHA-256 setup with other gate builds.
pub fn warm_sha256_gate() {
    warm_sha256_gate_for(true);
}

/// Pre-build the process-wide SHA-256 base R1CS and zeroed-word table metadata,
/// optionally warming the CSC transpose (`warm_csc = false` for verifier setups
/// using row-major lincheck folds).
pub fn warm_sha256_gate_for(warm_csc: bool) {
    if !warm_csc {
        BASE_WITH_CSC.store(false, Ordering::Relaxed);
    }
    let _ = sha256_table_with_zeroed();
    if warm_csc {
        flock_core::setup_prof::stage("csc", || {
            let _ = sha256_base_r1cs().csc_lincheck_circuit();
        });
    }
}

/// IO schema for [`Sha256Gate`], matching the bit offsets of
/// `flock_prover::r1cs_hashes::sha2`:
/// - Inputs: `H_in` (word cols `0, 1`, bits `0..256`), `M` (word cols `4..8`, bits `512..1024`)
/// - Outputs: `H_out` (word cols `2, 3`, bits `256..512`)
pub fn sha256_io_schema() -> Vec<IoWord> {
    debug_assert_eq!(sha2::H_BASE, 0);
    debug_assert_eq!(sha2::H_OUT_BASE, 256);
    debug_assert_eq!(sha2::M_BASE, 512);
    vec![
        IoWord::input(0),
        IoWord::input(1),
        IoWord::input(4),
        IoWord::input(5),
        IoWord::input(6),
        IoWord::input(7),
        IoWord::output(2),
        IoWord::output(3),
    ]
}

/// Wireable SHA-256 compression gate backed by `flock_prover::r1cs_hashes::sha2`.
///
/// Inputs (6 words): `[H_in_0, H_in_1, M_0, M_1, M_2, M_3]`.
/// Outputs (2 words): `[H_out_0, H_out_1]`.
#[derive(Clone, Copy, Debug)]
pub struct Sha256Gate {
    zero_linear_words: bool,
}

impl Default for Sha256Gate {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Gate {
    /// Construct a `Sha256Gate` with degree-one word columns dropped from the
    /// zerocheck and checked by the lincheck linear identity instead.
    pub fn new() -> Self {
        Self {
            zero_linear_words: true,
        }
    }

    /// Keep all degree-one word columns inside the zerocheck (useful for
    /// differential testing against the unoptimized table).
    pub fn without_zeroed_linear_words(mut self) -> Self {
        self.zero_linear_words = false;
        self
    }

    /// Cached CSC lincheck circuit shared across every SHA-256 slot. Returning
    /// the same `&'static` reference lets Flock's union lincheck deduplicate
    /// the matrix fold across multiple SHA-256 slots.
    pub fn lincheck_circuit() -> &'static dyn LincheckCircuit {
        sha256_base_r1cs().csc_lincheck_circuit()
    }

    /// Row-major lincheck circuit shared across every SHA-256 slot without
    /// transposing `(A_0, B_0)` to CSC.
    pub fn row_major_lincheck_circuit() -> &'static dyn LincheckCircuit {
        sha256_base_r1cs().row_major_lincheck_circuit()
    }

    /// Pack live compression rows directly into a union slot's BatchMajor
    /// witness buffers and return the lincheck byte stripe.
    pub fn pack_into(rows: &[Compression], nu: usize, dst: SlotWitnessDest<'_>) -> Vec<u8> {
        sha2::generate_witness_batch_major_partial_into(rows, nu, dst)
    }
}

impl GateType for Sha256Gate {
    type Row = Compression;
    type Hint = ();

    fn table(&self) -> TableType {
        if self.zero_linear_words {
            sha256_table_with_zeroed().clone()
        } else {
            sha256_table_full().clone()
        }
    }

    fn eval(&self, inputs: &[F128], _hint: &(), outputs: &mut Vec<F128>) -> Self::Row {
        debug_assert_eq!(inputs.len(), 6);
        let h_in = unpack_state([inputs[0], inputs[1]]);
        let mut m = [0u32; 16];
        for i in 0..4 {
            m[4 * i..4 * i + 4].copy_from_slice(&unpack_u32x4(inputs[2 + i]));
        }
        let h_out = sha2::sha256_compress(&h_in, &m);
        outputs.extend_from_slice(&pack_state(&h_out));
        (h_in, m)
    }

    fn witness(&self, _rows: &[Self::Row], _nu: usize) -> SlotWitness {
        SlotWitness::DeferredToRows
    }
}

// ---------------------------------------------------------------------------
// Sub-word padding splice gate
// ---------------------------------------------------------------------------

/// Columns of the sub-word padding splice gate: `raw` supplies the private
/// message prefix bytes `0..rem`, `pad` supplies the fixed public padding bytes
/// `rem..16`, and `out` is the combined 128-bit message word wired into the
/// SHA-256 compression gate.
struct PadWordCols<T> {
    raw: [T; 128],
    pad: [T; 128],
    out: [T; 128],
}

struct PadWordSchema;

impl ColumnSchema for PadWordSchema {
    type Cols<T> = PadWordCols<T>;

    fn columns<V: ColumnVisitor>(&self, v: &mut V) -> PadWordCols<V::Value> {
        PadWordCols {
            raw: v.word_aligned("raw", ColumnRole::Input, 128),
            pad: v.word_aligned("pad", ColumnRole::Input, 128),
            out: v.word_aligned("out", ColumnRole::Output, 128),
        }
    }
}

fn pad_word_circuit(rem: usize) -> BooleanCircuit {
    assert!(
        (1..16).contains(&rem),
        "pad_word_circuit requires 1 <= rem <= 15, got {rem}"
    );
    CircuitBuilder::compile(PadWordSchema, |b, c| {
        for byte in 0..16 {
            for bit in 0..8 {
                let p = byte_bit_position(byte, bit);
                let src = if byte < rem { c.raw[p] } else { c.pad[p] };
                b.define_linear(c.out[p], src);
            }
        }
    })
    .circuit()
    .clone()
}

/// Pure-linear [`BooleanGate`] enforcing the byte boundary inside a partial
/// 128-bit SHA-256 message word (`1 <= rem <= 15`).
///
/// Inputs: `[raw, pad]`. Output: `[out]`.
/// For every byte `b < rem`, `out`'s 8 bits equal `raw`'s corresponding bits;
/// for every byte `b >= rem`, `out`'s 8 bits equal `pad`'s corresponding bits.
/// Because `pad` is wired to a digest-bound `fixed_public_input`, the prover
/// cannot alter any padding byte (`0x80`, zero fill, or 64-bit bit length)
/// while remaining free to choose all `rem` private message bytes.
pub fn pad_word_gate(rem: usize, nu: usize) -> Result<BooleanGate, BooleanGateError> {
    pad_word_gate_for(rem, nu, true)
}

/// [`pad_word_gate`] cached per `rem` (`1..=15`) across the process, optionally
/// warming the structural [`WalkPlan`] for prover witness packing.
pub fn pad_word_gate_for(
    rem: usize,
    nu: usize,
    warm_walk: bool,
) -> Result<BooleanGate, BooleanGateError> {
    assert!(
        (1..16).contains(&rem),
        "pad_word_circuit requires 1 <= rem <= 15, got {rem}"
    );
    static CACHE: [OnceLock<BooleanGate>; 15] = [const { OnceLock::new() }; 15];
    let base = if let Some(g) = CACHE[rem - 1].get() {
        g
    } else {
        let circuit = pad_word_circuit(rem);
        let mask = prefix_bit_mask(rem);
        let g = BooleanGate::new(
            &format!("verbatim.pad_word_{rem}"),
            &circuit,
            &["raw", "pad"],
            &["out"],
            7,
        )?
        .with_native(move |inputs, outputs| {
            let raw = inputs[0];
            let pad = inputs[1];
            outputs.push(F128::new(
                (raw.lo & mask.lo) | (pad.lo & !mask.lo),
                (raw.hi & mask.hi) | (pad.hi & !mask.hi),
            ));
        })
        .with_zeroed_linear_words();
        let _ = CACHE[rem - 1].set(g);
        CACHE[rem - 1].get().expect("just initialized")
    };
    if warm_walk || !flock_core::verifier_sparse_lc_enabled() {
        let _ = base.r1cs().csc_lincheck_circuit();
    }
    if warm_walk {
        base.warm_walk_plan();
    }
    let gate = base.with_nu(nu);
    debug_assert_eq!(gate.k_log(), PAD_WORD_K_LOG);
    Ok(gate)
}
