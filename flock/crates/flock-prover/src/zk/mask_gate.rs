//! The mask table: a Boolean table of uniformly random rows that blind what
//! a zero-knowledge prover must send in the clear.
//!
//! Three things leave the prover unpadded: the wiring argument's grand-product
//! root, the tuple bus's grand-product root, and the ring-switching vectors
//! `s_hat_v`. Each is a deterministic function of the committed witness. The
//! mask table puts committed random words where each of them reads:
//!
//! - **Wiring blinding word** (word column 1). An io word that no wire
//!   touches. Each live cell is a σ-fixed point and multiplies BOTH wiring
//!   products by `w + α·x + β`. The copy constraints are untouched, and for a
//!   uniform `w` the factor is uniform. So the root (the product of all
//!   leaves) is uniform and independent of the rest of the witness, as long as
//!   the rest of the product is non-zero. The column must stay in the
//!   product when the circuit prunes unwired words, so the table registers it
//!   with [`ShapeBuilder::keep_in_wiring`].
//! - **Bus blinding word** (word column 2). The table owns one Send port and
//!   one Recv port with identical terms that read this word. Every live row
//!   adds the same tuple to both sides, so the multiset statement of the
//!   application's ports is unchanged (equal multisets stay equal after
//!   adding the same tuples to both, and unequal ones stay unequal). Each row
//!   multiplies both bus products by `β + Γ·r`, with `Γ` the sum of the
//!   coordinate challenges, which is uniform for uniform `r` and `Γ ≠ 0`.
//!   A circuit with a bit bus in place of the tuple bus reads the same
//!   column through two bit ports ([`MaskTable::add_bit_bus_blinding`]):
//!   a circuit has one bus or the other, so the column is free for it, and
//!   the wiring blinding column stays exclusive to the wiring.
//! - **Bit masks** (word columns 3–15). Plain committed words that nothing
//!   reads but the Boolean claims. Their uniform bits enter `s_hat_v`; a
//!   prover that checks the rank of their contribution makes `s_hat_v`
//!   uniform. [`MaskTable::bit_mask_classes`] lists them grouped the way
//!   that rank check needs.
//!
//! **The two blinding words must be different columns.** If one column fed
//! both products, each row's bus leaf would be an affine function of its
//! wiring leaf with public coefficients, and the two roots would be
//! correlated. With distinct columns the wiring root is uniform given
//! everything the bus reads, and the bus root is uniform given the witness:
//! the two are independent. The bus word is also an io word, so when the
//! circuit does not prune it, it multiplies the wiring products as well; that
//! does not matter, because column 1 alone already makes the wiring root
//! uniform.
//!
//! - **Degree and dual-fingerprint blinding.** Each live row adds one leaf per
//!   product, so row 0's `WIRING_WORD` and `BUS_WORD` make each unpadded
//!   grand-product root non-vanishing with probability `≥ 1 − L/2^128`
//!   independently of the witness. In dual-fingerprint zero-knowledge mode,
//!   both root pairs `(top_lhs, top_lhs2)` are additionally one-time-padded
//!   with independent free-region pads `(h_root0, h_root1)` and proven nonzero
//!   via multiplicative witnesses `(top_inv, top_inv2)` and two multiplication
//!   triples, making the sent roots and nonzero witnesses jointly, exactly
//!   uniform on `F_{2^128}^2 × (F_{2^128}^×)^2` for every bus width `w ≥ 1`.
//!
//! ## Rows
//!
//! The rows are prover randomness, not a function of the circuit's inputs.
//! The gate's native evaluation therefore records nothing and returns zero
//! on its output wires; those wires are never handed to the application, so
//! no other cell can be tied to them. The committed rows come from
//! [`MaskTable::slot_input`], which writes caller-supplied [`MaskRow`]s.
//! They must be fresh for every proof (and for every restart of a proof)
//! and drawn from a cryptographic generator: reusing rows across two proofs
//! of different witnesses reveals the ratio of their unblinded products.
//!
//! ## Layout
//!
//! `k_log = 11`: sixteen 128-bit word columns. Every bit `i` has the identity
//! constraint `z_i · z_pin = z_i`, so any bit is allowed. The pin is bit 0 of
//! word column 0. The other bits of column 0 are zero and carry no
//! randomness.

use std::sync::OnceLock;

use flock_core::{
    circuit::{
        CellSlot,
        bitbus::BitTerm,
        builder::{CircuitShape, GateType, ShapeBuilder, SlotId, SlotWitness},
        bus::{BusDirection, BusTerm},
    },
    lincheck::{CscCircuit, LincheckCircuit},
    r1cs::{BlockR1cs, SparseBinaryMatrix, WitnessLayout},
    schedule::{IoWord, TableType},
    union::{SlotWitnessDest, UnionInstance},
    zerocheck::K_SKIP,
    zk::{WipeOnDrop, WipeWord, ZkRandomness, ZkStream},
};
use flock_field::F128;

use crate::{
    prover::UnionSlotProverInput,
    r1cs_hashes::common::{BmRow, drive_witness_batch_major_partial_into, identity},
};

/// The mask table's gate type: a Boolean table of free bits whose io schema
/// exposes the two blinding words. See the module docs.
#[derive(Clone, Copy, Debug)]
pub struct MaskGate {
    nu: usize,
}

impl MaskGate {
    pub const K_LOG: usize = 11;
    /// Word columns per row.
    pub const WORDS: usize = 1 << (Self::K_LOG - 7);
    /// Every bit of the row is constrained.
    pub const USEFUL_BITS: usize = 1 << Self::K_LOG;
    /// Bit index of the constant pin.
    pub const PIN: usize = 0;
    /// The word column that holds the pin; not random.
    pub const PIN_WORD: usize = 0;
    /// The word column of the wiring blinding word.
    pub const WIRING_WORD: usize = 1;
    /// The word column of the bus blinding word.
    pub const BUS_WORD: usize = 2;
    /// The word columns of the bit masks.
    pub const BIT_MASK_WORDS: core::ops::Range<usize> = 3..Self::WORDS;
    /// Io-schema index of the wiring blinding word.
    pub const WIRING_IO: usize = 0;
    /// Io-schema index of the bus blinding word.
    pub const BUS_IO: usize = 1;
    /// The live row count the zero-knowledge layer uses for a circuit
    /// without a bit bus (two ring-switched claims): two classes of 64 rows
    /// per bit-mask column.
    pub const DEFAULT_ROWS: usize = 128;
    /// The live row count for a circuit with a bit bus (three ring-switched
    /// claims): eight classes of 64 rows per bit-mask column. The rank
    /// bound needs seven fresh class coordinates per claim point; rows of
    /// 512 give row bits 6, 7 and 8 on top of the four column bits. Needs a
    /// row capacity `2^ν ≥ 512`.
    pub const BIT_BUS_ROWS: usize = 512;

    /// The live rows the bit-mask placement needs for `claims`
    /// ring-switched claims (2, or 3 with a bit bus).
    pub const fn rows_for_claims(claims: usize) -> usize {
        if claims <= 2 {
            Self::DEFAULT_ROWS
        } else {
            Self::BIT_BUS_ROWS
        }
    }

    pub fn new(nu: usize) -> Self {
        Self { nu }
    }

    /// Two output words: the wiring blinding word, then the bus blinding
    /// word. Outputs, because no gate produces them.
    pub fn io_schema() -> Vec<IoWord> {
        vec![
            IoWord::output(Self::WIRING_WORD),
            IoWord::output(Self::BUS_WORD),
        ]
    }

    /// `A_0`, `B_0`: row `i` reads `z_i · z_pin`, which with `C_0 = I` is the
    /// identity constraint `z_i · z_pin = z_i` (the pin's own row is
    /// `z_pin · z_pin = z_pin`).
    pub fn build_matrices() -> (SparseBinaryMatrix, SparseBinaryMatrix) {
        let k = 1usize << Self::K_LOG;
        let a: Vec<Vec<usize>> = (0..k).map(|i| vec![i]).collect();
        let b: Vec<Vec<usize>> = (0..k).map(|_| vec![Self::PIN]).collect();
        (
            SparseBinaryMatrix::new(k, k, a),
            SparseBinaryMatrix::new(k, k, b),
        )
    }

    pub fn build_block_r1cs(n_log: usize) -> BlockR1cs {
        static BASE: OnceLock<BlockR1cs> = OnceLock::new();
        let base = flock_core::once::init_once(&BASE, || {
            let (a_0, b_0) = Self::build_matrices();
            let r1cs = BlockR1cs {
                m: Self::K_LOG,
                k_log: Self::K_LOG,
                k_skip: K_SKIP,
                useful_bits: Self::USEFUL_BITS,
                a_0,
                b_0,
                c_0: identity(1 << Self::K_LOG),
                layout: WitnessLayout::BatchMajor,
                const_pin: Some(Self::PIN),
                digest_cache: OnceLock::new(),
                csc_cache: OnceLock::new(),
            };
            let _ = r1cs.csc_lincheck_circuit();
            r1cs
        });
        base.with_n_log(n_log)
    }
}

impl GateType for MaskGate {
    /// The rows are prover randomness supplied at proving time
    /// ([`MaskTable::slot_input`]), so the circuit run records nothing.
    type Row = ();
    type Hint = ();

    fn table(&self) -> TableType {
        TableType::from_block_r1cs(&Self::build_block_r1cs(self.nu))
            .with_io_schema(Self::io_schema())
    }

    /// The output wires are never connected (the table does not return them
    /// to the application), so their run-time value is unused; zero is
    /// written.
    fn eval(&self, _inputs: &[F128], _hint: &(), outputs: &mut Vec<F128>) {
        outputs.extend_from_slice(&[F128::ZERO, F128::ZERO]);
    }

    fn witness(&self, _rows: &[()], _nu: usize) -> SlotWitness {
        SlotWitness::DeferredToRows
    }
}

/// One committed row of the mask table: sixteen words, the pin word first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskRow([F128; MaskGate::WORDS]);

/// Mask rows are prover randomness; buffers of them are wiped on release.
impl WipeWord for MaskRow {
    const WIPED: Self = Self([F128::ZERO; MaskGate::WORDS]);
}

impl MaskRow {
    /// The pin word: bit [`MaskGate::PIN`] set, every other bit zero.
    pub const PIN_WORD: F128 = F128 { lo: 1, hi: 0 };

    /// A row from its random words.
    pub fn new(wiring: F128, bus: F128, bit_masks: [F128; MaskGate::WORDS - 3]) -> Self {
        let mut w = [F128::ZERO; MaskGate::WORDS];
        w[MaskGate::PIN_WORD] = Self::PIN_WORD;
        w[MaskGate::WIRING_WORD] = wiring;
        w[MaskGate::BUS_WORD] = bus;
        w[MaskGate::BIT_MASK_WORDS].copy_from_slice(&bit_masks);
        Self(w)
    }

    /// A row whose fifteen random words are drawn from `next`, in column
    /// order (wiring word, bus word, then the bit masks).
    pub fn sample(next: &mut impl FnMut() -> F128) -> Self {
        let wiring = next();
        let bus = next();
        Self::new(wiring, bus, std::array::from_fn(|_| next()))
    }

    pub fn words(&self) -> &[F128; MaskGate::WORDS] {
        &self.0
    }
    pub fn wiring(&self) -> F128 {
        self.0[MaskGate::WIRING_WORD]
    }
    pub fn bus(&self) -> F128 {
        self.0[MaskGate::BUS_WORD]
    }
    pub fn set_wiring(&mut self, v: F128) {
        self.0[MaskGate::WIRING_WORD] = v;
    }
    pub fn set_bus(&mut self, v: F128) {
        self.0[MaskGate::BUS_WORD] = v;
    }
}

/// The mask table in one circuit: its slot, its live row count, and the
/// lincheck circuit the prover and verifier need for its slot.
pub struct MaskTable {
    slot: SlotId,
    nu: usize,
    rows: usize,
    bus_width: Option<usize>,
    r1cs: BlockR1cs,
}

impl MaskTable {
    /// Declare the mask table in `b` (whose row capacity is `2^nu`), emit
    /// its `rows` live rows and keep its wiring blinding word in the wiring
    /// argument. Call [`Self::add_bus_blinding`] as well when the circuit
    /// has a tuple bus.
    pub fn add(b: &mut ShapeBuilder, nu: usize, rows: usize) -> Self {
        assert!(
            (1..=1usize << nu).contains(&rows),
            "the mask table needs between 1 and 2^nu live rows"
        );
        let slot = b.slot(MaskGate::new(nu));
        for _ in 0..rows {
            b.gate(slot, &[]);
        }
        b.keep_in_wiring(slot, MaskGate::WIRING_IO);
        Self {
            slot,
            nu,
            rows,
            bus_width: None,
            r1cs: MaskGate::build_block_r1cs(nu),
        }
    }

    /// Give the table one Send and one Recv port of the bus, each tuple
    /// being the bus blinding word in every one of the `width` coordinates
    /// (`width` must be the application's bus width). A row then adds the
    /// leaf `β + (Σ_k γ_k)·r` to both sides. Repeating the word keeps the
    /// ports to plain word terms and adds no gather: the gather is per
    /// distinct word.
    pub fn add_bus_blinding(&mut self, b: &mut ShapeBuilder, width: usize) {
        assert!(width >= 1, "a bus tuple needs a coordinate");
        assert!(self.bus_width.is_none(), "bus blinding added twice");
        let terms = vec![BusTerm::word(MaskGate::BUS_IO); width];
        b.bus_port(self.slot, BusDirection::Send, terms.clone());
        b.bus_port(self.slot, BusDirection::Recv, terms);
        self.bus_width = Some(width);
    }

    /// [`Self::add_bus_blinding`] for a circuit with a bit bus: one Send and
    /// one Recv bit port without a selector, each coordinate being the bus
    /// blinding word read as a 128-bit integer (its 128 bits with
    /// coefficients `x^0..x^127`, i.e. the word itself). A row adds the
    /// leaf `β + (Σ_k γ_k)·r` to both sides of the bit bus, as on the tuple
    /// bus; the ports read no other column, so the wiring blinding word is
    /// still read by the wiring alone.
    ///
    /// A bit bus adds a third ring-switched claim, whose rank bound needs
    /// [`MaskGate::BIT_BUS_ROWS`] live rows: the table is topped up to that
    /// many rows (the row capacity `2^ν` must hold them).
    pub fn add_bit_bus_blinding(&mut self, b: &mut ShapeBuilder, width: usize) {
        assert!(width >= 1, "a bus tuple needs a coordinate");
        assert!(self.bus_width.is_none(), "bus blinding added twice");
        let need = MaskGate::rows_for_claims(3);
        assert!(
            need <= 1usize << self.nu,
            "a mask table for a bit bus needs 2^nu >= {need} rows"
        );
        for _ in self.rows..need {
            b.gate(self.slot, &[]);
        }
        self.rows = self.rows.max(need);
        let first = (MaskGate::BUS_WORD * 128) as u32;
        let term = BitTerm::integer(first..first + 128, 0);
        let terms = vec![term; width];
        b.bit_port(self.slot, BusDirection::Send, None, terms.clone());
        b.bit_port(self.slot, BusDirection::Recv, None, terms);
        self.bus_width = Some(width);
    }

    pub fn slot(&self) -> SlotId {
        self.slot
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    /// The row capacity exponent `ν` the table was built for.
    pub fn nu(&self) -> usize {
        self.nu
    }

    /// The mask slot's lincheck circuit, for the verifier's per-slot list
    /// (at index `shape.registry_slot(self.slot())`).
    pub fn lincheck_circuit(&self) -> &CscCircuit {
        self.r1cs.csc_lincheck_circuit()
    }

    /// The mask slot's row-major lincheck circuit without building a CSC transpose.
    pub fn row_major_lincheck_circuit(&self) -> &dyn LincheckCircuit {
        self.r1cs.row_major_lincheck_circuit()
    }

    /// `rows()` rows from a cryptographic generator: `next` must return
    /// independent uniform words.
    pub fn sample_rows(&self, mut next: impl FnMut() -> F128) -> Vec<MaskRow> {
        (0..self.rows).map(|_| MaskRow::sample(&mut next)).collect()
    }

    /// `rows()` rows from the proof's randomness: stream
    /// [`ZkStream::MaskTableRows`], row `r` taking words `15r .. 15r + 15`
    /// (wiring word, bus word, then the thirteen bit masks). `rand` must be
    /// the fresh instance of the current proof attempt. The rows are wiped
    /// when the returned buffer drops.
    pub fn rows_from(&self, rand: &ZkRandomness) -> WipeOnDrop<Vec<MaskRow>> {
        let words = rand.words(
            ZkStream::MaskTableRows,
            0,
            self.rows * (MaskGate::WORDS - 1),
        );
        let mut next = words.iter().copied();
        WipeOnDrop::new(self.sample_rows(|| next.next().expect("one word per random cell")))
    }

    /// The slot's prover input: writes `rows` into the slot's block in place.
    pub fn slot_input<'a>(&'a self, rows: &'a [MaskRow]) -> UnionSlotProverInput<'a> {
        assert_eq!(rows.len(), self.rows, "one mask row per live row");
        UnionSlotProverInput::in_place_replayable(
            move |dst: SlotWitnessDest<'_>| write_witness(rows, dst),
            self.r1cs.csc_lincheck_circuit() as &dyn LincheckCircuit,
        )
    }

    /// The gate cell-slot of io word `io` of the table in `shape`.
    fn cell_slot(&self, shape: &CircuitShape, io: usize) -> usize {
        let ty = shape.registry_slot(self.slot);
        let types = shape.registry.types();
        let iota = types[..ty].iter().map(|t| t.io_schema.len()).sum::<usize>() + io;
        debug_assert!(matches!(
            shape.circuit.cells().slots()[iota],
            CellSlot::Gate { ty: t, word } if t == ty && word == MaskGate::io_schema()[io]
        ));
        iota
    }

    /// The wiring blinding word's gate cell-slot.
    pub fn wiring_cell_slot(&self, shape: &CircuitShape) -> usize {
        self.cell_slot(shape, MaskGate::WIRING_IO)
    }

    /// The bus blinding word's gate cell-slot.
    pub fn bus_cell_slot(&self, shape: &CircuitShape) -> usize {
        self.cell_slot(shape, MaskGate::BUS_IO)
    }

    /// Padded union word index of word column `col`, row `row` of the table:
    /// the slot's block start plus the BatchMajor offset `(col << ν) + row`.
    pub fn word_index(
        &self,
        shape: &CircuitShape,
        union: &UnionInstance<'_>,
        col: usize,
        row: usize,
    ) -> usize {
        assert!(col < MaskGate::WORDS && row < self.rows);
        union.slot_word_range(shape.registry_slot(self.slot)).start + (col << self.nu) + row
    }

    /// The bit-mask words grouped into rank classes: one class per bit-mask
    /// column and per block of 64 consecutive rows (`row >> 6`), each class
    /// listing padded word indices in row order. Within a class the words
    /// differ only in the six lowest row bits, which is the unit the
    /// ring-switching rank condition is stated over.
    pub fn bit_mask_classes(
        &self,
        shape: &CircuitShape,
        union: &UnionInstance<'_>,
    ) -> Vec<Vec<usize>> {
        let mut classes = Vec::new();
        for col in MaskGate::BIT_MASK_WORDS {
            for start in (0..self.rows).step_by(64) {
                let end = (start + 64).min(self.rows);
                classes.push(
                    (start..end)
                        .map(|row| self.word_index(shape, union, col, row))
                        .collect(),
                );
            }
        }
        classes
    }
}

/// Write the mask slot's `(z, a, b)` block and return its lincheck stripe.
/// For a row of free bits `a = z` and `b` is all ones on live rows; dummy
/// rows are zero, as for every Boolean slot.
pub fn write_witness(rows: &[MaskRow], dst: SlotWitnessDest<'_>) -> Vec<u8> {
    let n_blocks_log = (dst.z.len() / MaskGate::WORDS).trailing_zeros() as usize;
    drive_witness_batch_major_partial_into(
        rows,
        n_blocks_log,
        MaskGate::K_LOG,
        MaskGate::USEFUL_BITS,
        dst,
        |group, rz: &mut [BmRow], ra: &mut [BmRow], rb: &mut [BmRow]| {
            for (lane, row) in group.iter().enumerate() {
                for (w, v) in row.words().iter().enumerate() {
                    rz[2 * w][lane] = v.lo;
                    rz[2 * w + 1][lane] = v.hi;
                    ra[2 * w][lane] = v.lo;
                    ra[2 * w + 1][lane] = v.hi;
                    rb[2 * w][lane] = u64::MAX;
                    rb[2 * w + 1][lane] = u64::MAX;
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use flock_core::test_rng::Rng;

    use super::*;

    fn random_row(rng: &mut Rng) -> MaskRow {
        MaskRow::sample(&mut || rng.f128())
    }

    /// Every row the table accepts is a satisfying assignment, with the
    /// expected `a = z` and `b = 1`.
    #[test]
    fn random_rows_satisfy_the_table() {
        let r1cs = MaskGate::build_block_r1cs(0);
        let mut rng = Rng::new(0x3A5C_0001);
        for _ in 0..8 {
            let row = random_row(&mut rng);
            assert!(r1cs.satisfies_packed(row.words()));
            assert_eq!(&r1cs.apply_a_packed(row.words())[..], row.words());
            assert!(
                r1cs.apply_b_packed(row.words())
                    .iter()
                    .all(|w| *w == F128::new(u64::MAX, u64::MAX))
            );
        }
        // The pin must be set: a row without it violates the pin's own row.
        let mut words = *random_row(&mut rng).words();
        words[MaskGate::PIN_WORD] = F128::ZERO;
        words[MaskGate::WIRING_WORD] = F128::ONE;
        assert!(!r1cs.satisfies_packed(&words));
    }

    /// The in-place writer puts row `j`'s word `w` at `(w << ν) + j`,
    /// zeroes dummy rows over a dirty destination, and its stripe holds
    /// bit `r` of byte `c` of group `g` = bit `c` of row `8g + r`.
    #[test]
    fn writer_places_rows_and_zeroes_dummy_rows() {
        let nu = 5;
        let mut rng = Rng::new(0x3A5C_0002);
        let rows: Vec<MaskRow> = (0..19).map(|_| random_row(&mut rng)).collect();
        let len = MaskGate::WORDS << nu;
        let dirt = F128::new(0xDEAD, 0xBEEF);
        let (mut z, mut a, mut b) = (vec![dirt; len], vec![dirt; len], vec![dirt; len]);
        let stripe = write_witness(
            &rows,
            SlotWitnessDest {
                z: &mut z,
                a: &mut a,
                b: &mut b,
                elide_padding_writes: false,
                dead_padding_unread: false,
            },
        );
        let ones = F128::new(u64::MAX, u64::MAX);
        for w in 0..MaskGate::WORDS {
            for j in 0..1usize << nu {
                let at = (w << nu) + j;
                let (zw, bw) = match rows.get(j) {
                    Some(r) => (r.words()[w], ones),
                    None => (F128::ZERO, F128::ZERO),
                };
                assert_eq!(z[at], zw, "z word {w} row {j}");
                assert_eq!(a[at], zw, "a word {w} row {j}");
                assert_eq!(b[at], bw, "b word {w} row {j}");
            }
        }
        let k = 1usize << MaskGate::K_LOG;
        assert_eq!(stripe.len(), (1usize << nu) / 8 * k);
        for g in 0..(1usize << nu) / 8 {
            for c in 0..k {
                let mut want = 0u8;
                for r in 0..8 {
                    if let Some(row) = rows.get(8 * g + r) {
                        let v = row.words()[c / 128];
                        let bit = if c % 128 < 64 {
                            v.lo >> (c % 64)
                        } else {
                            v.hi >> (c % 64)
                        };
                        want |= ((bit & 1) as u8) << r;
                    }
                }
                assert_eq!(stripe[g * k + c], want, "stripe group {g} bit {c}");
            }
        }
    }

    /// Rows from the randomness are deterministic per seed, differ across
    /// seeds, carry the pin word, and are the mask-table stream read as
    /// keyed BLAKE3 of its label and index 0.
    #[test]
    fn seeded_rows_are_deterministic_and_pinned() {
        let table_rows = |seed: [u8; 32]| {
            let mut xof = blake3::Hasher::new_keyed(&seed)
                .update(ZkStream::MaskTableRows.label())
                .update(&0u64.to_le_bytes())
                .finalize_xof();
            let mut words = Vec::new();
            for _ in 0..3 * 15 {
                let mut b = [0u8; 16];
                xof.fill(&mut b);
                words.push(F128::new(
                    u64::from_le_bytes(b[..8].try_into().unwrap()),
                    u64::from_le_bytes(b[8..].try_into().unwrap()),
                ));
            }
            words
        };
        let mut b = ShapeBuilder::new(3);
        let table = MaskTable::add(&mut b, 3, 3);
        let rows_of = |seed: [u8; 32]| table.rows_from(&ZkRandomness::from_seed(seed));
        let rows = rows_of([7; 32]);
        assert_eq!(*rows, *rows_of([7; 32]));
        assert_ne!(*rows, *rows_of([8; 32]));
        let want = table_rows([7; 32]);
        for (j, row) in rows.iter().enumerate() {
            assert_eq!(row.words()[0], MaskRow::PIN_WORD);
            assert_eq!(&row.words()[1..], &want[15 * j..15 * (j + 1)]);
        }
    }
}
