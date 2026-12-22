//! The bit bus: the tuple bus ([`super::bus`]) with selector-gated ports and
//! bit-field terms.
//!
//! A [`BitPort`] is one Boolean gate type's rows. Row `j` contributes its
//! tuple iff the port's selector — one committed bit of the row — is 1 (a
//! port without a selector contributes every live row). A tuple coordinate
//! ([`BitTerm`]) is an `F_2`-linear form of the row's committed bits with
//! public coefficients in `F_{2^128}`, plus a constant, plus a static
//! [`RowTag`]. The argument proves
//!
//! ```text
//! { tuple(p, j) : p Send, j < count(p), sel_p(j) = 1 }
//!   = { tuple(p, j) : p Recv, j < count(p), sel_p(j) = 1 }     (as multisets)
//! ```
//!
//! ## Protocol
//!
//! On the wiring transcript, after the wiring's grand product. `ν` is the row
//! variable count, `2^c` the port groups per side, `κ` the column variables
//! of the Boolean region (`M_bool − 7 − ν`).
//!
//! 1. **Fingerprint.** Absorb the label; sample `β` (ground to the larger
//!    side's live entries, the degree of the products) and `γ_1..γ_w`. Row `j` of port `p` has
//!    `P_p(j) = β + 1 + Σ_k γ_k·t_k` and selector `S_p(j)` (the selector bit,
//!    or 1 on live rows without one); both are zero on dead rows. Its leaf is
//!    `1 + S·P`: the fingerprint `β + Σ_k γ_k·t_k` when selected, 1 otherwise.
//! 2. **Grand product.** [`product_gkr::prove_leaves`] proves `∏ L = ∏ R`
//!    over one group of `2^ν` leaves per port (groups ordered by live count
//!    so that equal heights merge first) and reduces both sides to one point
//!    `ρ` with claims `ℓ_L`, `ℓ_R`.
//! 3. **Leaf layer.** Sample `λ`. One `ν + c`-round sumcheck proves
//!    `(ℓ_L + 1) + λ·(ℓ_R + 1) = Σ_y eq(ρ, y)·(S_L·P_L + λ·S_R·P_R)(y)`;
//!    it ends at `r = (r_row, r_grp)` with the four values `S_L(r)`,
//!    `P_L(r)`, `S_R(r)`, `P_R(r)`, which the prover sends.
//! 4. **Batching.** Each of the four is a verifier-known static part plus an
//!    `F`-linear combination of bit-column evaluations at `r_row`. Sample
//!    `η_1..η_4`; the combination `Σ_i η_i·(value_i − static_i)` must equal
//!    `Σ_{col, v} U[col][v]·T[col][v]`, where `T[col][v]` is the evaluation at
//!    `r_row` of bit `v` of word column `col`, and `U` the public weights.
//! 5. **Columns.** A `κ`-round sumcheck over `col` reduces that sum to
//!    `Σ_v Ũ_v(r_col)·ŝ_v`: the prover sends the 128 values
//!    `ŝ_v = Σ_col eq(r_col, col)·T[col][v]`, the bit-slice evaluations of the
//!    whole committed vector at the word point `(r_row, r_col)`.
//! 6. **Opening claim.** Sample an in-word point `(z, x_0)`. The single claim
//!    `ẑ(z, x_0, r_row, r_col) = Σ_v w_v(z, x_0)·ŝ_v` joins the merged opening
//!    as one more ring-switched claim, whose own check binds `ŝ` to the
//!    commitment.
//!
//! So a bit bus adds ONE opening claim whatever the number of ports, tuples
//! per row and table types. The proof rides in a [`BusProof`]
//! ([`BitBusProof::into_wire`]), so the wiring proof's encoding is unchanged.
//!
//! ## What the caller owes
//!
//! As for the tuple bus: the statement binds the circuit digest (which covers
//! the bit bus) before the call, the returned claim reaches the opening, and
//! dead rows hold zero in every selector bit (`circuit.rs`, "What the caller
//! owes", item 5). A coordinate is a field element: whether it determines the
//! bits it reads is the circuit author's concern ([`BitTerm::is_injective`]).

use flock_field::f128_slice::{fold_pairs, mul_elementwise};
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator, ParallelIterator,
    ParallelSlice, ParallelSliceMut,
};

use crate::{
    challenger::{Challenger, grinding_bits_for_degree},
    circuit::{
        Circuit, CircuitError, WiringError,
        bus::{BusDirection, BusProof, BusProofZk, RowTag},
        wiring_check,
    },
    field::{F128, F256Unreduced},
    lincheck::{QuirkyPoint, SkipPoint},
    pcs::ring_switch::{build_claim_weights, claim_check},
    product_gkr::{
        BatchedGrinding, DUAL_LAYER_PRODUCT_LABELS, DUAL_ROOT_PRODUCT_LABELS, DualLeafProvider,
        LiveMask, Outbox, ProductGkrError, ProductGkrLeavesProof, ProductGkrLeavesProofZk,
        ProductLeaves, dual_layer_product_count, dual_layer_value_pad, dual_leaves_pad_count,
        layer_product_count, leaves_pad_count, prove_leaves_dual_outbox_with, prove_leaves_outbox,
        prove_virtual_leaves_dual_outbox, prove_virtual_leaves_dual_outbox_opts,
        take_gvec_buf_for_lens, verify_leaves_dual_in_mode,
        verify_leaves_in_mode,
    },
    proof::ZClaim,
    scratch::{give_f128, give_f128_prefixes, give_f128_public, take_f128},
    zerocheck::univariate_skip::build_eq,
    zk::{ConstraintSink, MsgInbox, MsgValue, ProductSink},
};

const DOMAIN_BIT_BUS: &[u8] = b"flock-bit-bus-v1";

/// Bits per committed word.
const WORD: usize = 128;

/// Degree of the in-word point's Schwartz–Zippel event: the 64 Lagrange
/// weights have degree 63 in `z` and the pair is affine in `x_0`.
const INNER_POINT_DEGREE: usize = 64;

/// The field element with only coordinate `t` set: `x^t` in the polynomial
/// basis the committed words are packed in.
pub fn monomial(t: u32) -> F128 {
    assert!(t < 128, "a word has 128 coordinates");
    if t < 64 {
        F128::new(1 << t, 0)
    } else {
        F128::new(0, 1 << (t - 64))
    }
}

/// One tuple coordinate: `Σ_i coeff_i·bit_i + constant + row tag`. A bit is
/// a position in the row's block, `128·word_column + bit_in_word`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BitTerm {
    pub bits: Vec<(u32, F128)>,
    pub constant: F128,
    pub row: Option<RowTag>,
}

impl BitTerm {
    /// An explicit linear form.
    pub fn linear(bits: impl IntoIterator<Item = (u32, F128)>) -> Self {
        Self {
            bits: bits.into_iter().collect(),
            ..Self::default()
        }
    }

    /// The listed bits read as an integer, least significant first, placed
    /// at coordinate `shift`: bit `i` of the list has coefficient
    /// `x^(shift + i)`.
    pub fn integer(bits: impl IntoIterator<Item = u32>, shift: u32) -> Self {
        Self::linear(
            bits.into_iter()
                .enumerate()
                .map(|(i, b)| (b, monomial(shift + i as u32))),
        )
    }

    /// A constant coordinate.
    pub fn constant(constant: F128) -> Self {
        Self {
            constant,
            ..Self::default()
        }
    }

    /// The same term plus a constant.
    pub fn plus(mut self, constant: F128) -> Self {
        self.constant += constant;
        self
    }

    /// The same term plus a static per-row value.
    pub fn with_row(mut self, tag: RowTag) -> Self {
        self.row = Some(tag);
        self
    }

    /// The same term plus another linear form.
    pub fn and(mut self, bits: impl IntoIterator<Item = (u32, F128)>) -> Self {
        self.bits.extend(bits);
        self
    }

    /// Whether the term's value determines every bit it reads: its
    /// coefficients are linearly independent over `F_2`.
    pub fn is_injective(&self) -> bool {
        // Gaussian elimination over the 128 coordinates, pivot = top bit.
        let mut basis = [0u128; 128];
        for &(_, a) in &self.bits {
            let mut v = a.lo as u128 | (a.hi as u128) << 64;
            while v != 0 {
                let top = 127 - v.leading_zeros() as usize;
                if basis[top] == 0 {
                    basis[top] = v;
                    break;
                }
                v ^= basis[top];
            }
            if v == 0 {
                return false;
            }
        }
        true
    }
}

/// One Boolean gate type's live rows, each contributing a tuple to one side
/// when its selector bit is 1 (always, without a selector).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitPort {
    /// Registry slot index.
    pub ty: usize,
    pub dir: BusDirection,
    /// The selector's bit position in the row's block.
    pub selector: Option<u32>,
    pub terms: Vec<BitTerm>,
}

/// A circuit's bit bus: every port's tuple has `width` coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitBus {
    pub width: usize,
    pub ports: Vec<BitPort>,
}

impl BitBus {
    /// Port-group bit width `c` (`2^c` groups per side).
    pub fn c_bits(&self) -> usize {
        let send = self
            .ports
            .iter()
            .filter(|p| p.dir == BusDirection::Send)
            .count();
        let recv = self
            .ports
            .iter()
            .filter(|p| p.dir == BusDirection::Recv)
            .count();
        send.max(recv).max(1).next_power_of_two().trailing_zeros() as usize
    }
}

/// What the bit bus hands the opening: the claim, the 128 bit-slice
/// evaluations it was computed from (the ring switch's message for it), and
/// the column bit-bank at the claim's row point (entry `128·col + v`, over
/// the whole union's columns).
#[derive(Clone, Debug)]
pub struct BitClaim {
    pub claim: ZClaim,
    pub slices: Vec<F128>,
    pub bank: Vec<F128>,
}

/// A bit bus proof, by part. On the wire it is a [`BusProof`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitBusProof {
    /// The grand product's transcript.
    pub gkr: ProductGkrLeavesProof,
    /// The leaf-layer sumcheck's `(G(1), G(∞))` messages, `ν + c` of them.
    pub leaf_rounds: Vec<(F128, F128)>,
    /// `S_L(r)`, `P_L(r)`, `S_R(r)`, `P_R(r)`.
    pub leaf_values: [F128; 4],
    /// The column sumcheck's `(G(1), G(∞))` messages, `κ` of them.
    pub column_rounds: Vec<(F128, F128)>,
    /// The 128 bit-slice evaluations `ŝ_v`.
    pub slices: Vec<F128>,
    /// PoW witnesses in transcript order: the fingerprint, then the leaf
    /// layer's `λ` and rounds, the batching vector, the column rounds and
    /// the in-word point.
    pub nonces: Vec<u64>,
}

impl BitBusProof {
    /// The wire form: `gather` holds the leaf rounds, the four leaf values,
    /// the column rounds and the slices, in that order; `fingerprint_nonce`
    /// holds every PoW witness outside the grand product.
    pub fn into_wire(self) -> BusProof {
        let mut gather =
            Vec::with_capacity(2 * (self.leaf_rounds.len() + self.column_rounds.len()) + 4 + WORD);
        gather.extend(self.leaf_rounds.iter().flat_map(|&(a, b)| [a, b]));
        gather.extend(self.leaf_values);
        gather.extend(self.column_rounds.iter().flat_map(|&(a, b)| [a, b]));
        gather.extend(self.slices);
        BusProof {
            gkr: self.gkr,
            gather,
            fingerprint_nonce: self.nonces,
        }
    }

    /// Read the wire form for a leaf layer of `leaf` rounds and `columns`
    /// column rounds; `None` if the lengths do not fit.
    pub fn from_wire(wire: &BusProof, leaf: usize, columns: usize) -> Option<Self> {
        if wire.gather.len() != 2 * (leaf + columns) + 4 + WORD {
            return None;
        }
        let pairs = |s: &[F128]| -> Vec<(F128, F128)> { s.chunks(2).map(|c| (c[0], c[1])).collect() };
        let (leaf_rounds, rest) = wire.gather.split_at(2 * leaf);
        let (leaf_values, rest) = rest.split_at(4);
        let (column_rounds, slices) = rest.split_at(2 * columns);
        Some(Self {
            gkr: wire.gkr.clone(),
            leaf_rounds: pairs(leaf_rounds),
            leaf_values: [leaf_values[0], leaf_values[1], leaf_values[2], leaf_values[3]],
            column_rounds: pairs(column_rounds),
            slices: slices.to_vec(),
            nonces: wire.fingerprint_nonce.clone(),
        })
    }
}

/// Dual-fingerprint bit-bus proof for zero-knowledge circuit proofs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitBusProofZk {
    pub gkr: ProductGkrLeavesProofZk,
    pub leaf_rounds: Vec<(F128, F128)>,
    pub leaf_values: [F128; 4],
    pub column_rounds: Vec<(F128, F128)>,
    pub slices: Vec<F128>,
    pub nonces: Vec<u64>,
}

impl BitBusProofZk {
    pub fn into_wire(self) -> BusProofZk {
        let mut gather =
            Vec::with_capacity(2 * (self.leaf_rounds.len() + self.column_rounds.len()) + 4 + WORD);
        gather.extend(self.leaf_rounds.iter().flat_map(|&(a, b)| [a, b]));
        gather.extend(self.leaf_values);
        gather.extend(self.column_rounds.iter().flat_map(|&(a, b)| [a, b]));
        gather.extend(self.slices);
        BusProofZk {
            gkr: self.gkr,
            gather,
            fingerprint_nonce: self.nonces,
        }
    }

    pub fn from_wire(wire: &BusProofZk, leaf: usize, columns: usize) -> Option<Self> {
        if wire.gather.len() != 2 * (leaf + columns) + 4 + WORD {
            return None;
        }
        let pairs = |s: &[F128]| -> Vec<(F128, F128)> { s.chunks(2).map(|c| (c[0], c[1])).collect() };
        let (leaf_rounds, rest) = wire.gather.split_at(2 * leaf);
        let (leaf_values, rest) = rest.split_at(4);
        let (column_rounds, slices) = rest.split_at(2 * columns);
        Some(Self {
            gkr: wire.gkr.clone(),
            leaf_rounds: pairs(leaf_rounds),
            leaf_values: [leaf_values[0], leaf_values[1], leaf_values[2], leaf_values[3]],
            column_rounds: pairs(column_rounds),
            slices: slices.to_vec(),
            nonces: wire.fingerprint_nonce.clone(),
        })
    }
}

impl BitBus {
    /// Check the bus against the circuit it rides on: every port names a
    /// Boolean registry type, carries `width` terms, and reads only bits of
    /// that type's useful prefix.
    pub(crate) fn validate(&self, circuit: &Circuit) -> Result<(), CircuitError> {
        let bad = |why: &'static str| Err(CircuitError::InvalidBus(why));
        if self.width == 0 {
            return bad("a bus tuple needs a coordinate");
        }
        if self.ports.is_empty() {
            return bad("a bus needs a port");
        }
        let types = circuit.registry().types();
        for port in &self.ports {
            let Some(ty) = types.get(port.ty) else {
                return bad("a port names no registry type");
            };
            if ty.is_element() {
                return bad("a bit port needs a Boolean type");
            }
            if port.terms.len() != self.width {
                return bad("a port's tuple has the wrong width");
            }
            let in_row = |b: u32| (b as usize) < ty.useful_bits;
            if port.selector.is_some_and(|b| !in_row(b)) {
                return bad("a selector lies outside its row");
            }
            for term in &port.terms {
                if term.row.is_some_and(|t| t.div == 0) {
                    return bad("a row tag divides by zero");
                }
                if term.bits.iter().any(|&(b, _)| !in_row(b)) {
                    return bad("a term reads a bit outside its row");
                }
            }
        }
        Ok(())
    }

    /// The digest encoding: fixed-width fields, length-prefixed lists.
    pub(crate) fn absorb_into(&self, buf: &mut Vec<u8>) {
        let field = |buf: &mut Vec<u8>, x: F128| {
            buf.extend_from_slice(&x.lo.to_le_bytes());
            buf.extend_from_slice(&x.hi.to_le_bytes());
        };
        buf.extend_from_slice(DOMAIN_BIT_BUS);
        buf.extend_from_slice(&(self.width as u32).to_le_bytes());
        buf.extend_from_slice(&(self.ports.len() as u32).to_le_bytes());
        for port in &self.ports {
            buf.extend_from_slice(&(port.ty as u32).to_le_bytes());
            buf.push(matches!(port.dir, BusDirection::Recv) as u8);
            match port.selector {
                Some(b) => {
                    buf.push(1);
                    buf.extend_from_slice(&b.to_le_bytes());
                }
                None => buf.push(0),
            }
            for term in &port.terms {
                buf.extend_from_slice(&(term.bits.len() as u32).to_le_bytes());
                for &(b, a) in &term.bits {
                    buf.extend_from_slice(&b.to_le_bytes());
                    field(buf, a);
                }
                field(buf, term.constant);
                match term.row {
                    Some(t) => {
                        buf.push(1);
                        for x in [t.offset, t.div, t.modulo] {
                            buf.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    None => buf.push(0),
                }
            }
        }
    }

    /// The selected tuples of one side on the committed buffer `packed`, in
    /// port order then row order. For witness-side balance checks.
    pub fn tuples(&self, circuit: &Circuit, packed: &[F128], dir: BusDirection) -> Vec<Vec<F128>> {
        let geo = Geometry::new(circuit, self);
        let mut out = Vec::new();
        for (p, port) in self.ports.iter().enumerate().filter(|(_, p)| p.dir == dir) {
            let base = geo.word_base[p];
            let bit = |b: u32, j: usize| -> bool {
                let w = packed[base + ((b as usize / WORD) << geo.nu) + j];
                let v = b as usize % WORD;
                (if v < 64 { w.lo >> v } else { w.hi >> (v - 64) }) & 1 == 1
            };
            for j in 0..geo.live[p] {
                if port.selector.is_some_and(|b| !bit(b, j)) {
                    continue;
                }
                out.push(
                    port.terms
                        .iter()
                        .map(|term| {
                            let mut t = term.constant;
                            if let Some(tag) = term.row {
                                t += tag.value(j);
                            }
                            for &(b, a) in &term.bits {
                                if bit(b, j) {
                                    t += a;
                                }
                            }
                            t
                        })
                        .collect(),
                );
            }
        }
        out
    }
}

/// Where the bus's ports sit: in the grand product's group grid and in the
/// committed buffer.
struct Geometry {
    nu: usize,
    rows: usize,
    /// Port-group bits: both sides share a `2^c` grid.
    c: usize,
    /// Column variables of the Boolean region.
    kappa: usize,
    /// Zero coordinates that lift a Boolean-region word point to the union.
    frozen: usize,
    /// Per port: live rows.
    live: Vec<usize>,
    /// Per port: its group on its own side.
    group: Vec<usize>,
    /// Per port: the word index of (word column 0, row 0).
    word_base: Vec<usize>,
    /// Per port: the union column of word column 0.
    col_base: Vec<usize>,
    /// What the fingerprint grind is sized to: one more than the larger
    /// side's live entries `D`. The two products are homogeneous of degree
    /// at most `D` in `(β, γ)`, so their difference vanishes at a random
    /// point with probability at most `D / |F|`, and
    /// [`BatchedGrinding::fingerprint_target_for`] covers one less than its
    /// argument.
    grind_entries: usize,
}

impl Geometry {
    fn new(circuit: &Circuit, bus: &BitBus) -> Self {
        let registry = circuit.registry();
        let nu = registry.nu();
        let rows = 1usize << nu;
        let live: Vec<usize> = bus
            .ports
            .iter()
            .map(|p| circuit.counts()[p.ty].min(rows))
            .collect();
        let side = |dir: BusDirection| -> Vec<usize> {
            (0..bus.ports.len())
                .filter(|&p| bus.ports[p].dir == dir)
                .collect()
        };
        let (send, recv) = (side(BusDirection::Send), side(BusDirection::Recv));
        let c = send
            .len()
            .max(recv.len())
            .max(1)
            .next_power_of_two()
            .trailing_zeros() as usize;
        // Tallest first, at bit-reversed positions: the product tree pairs
        // group `g` with `g + 2^(c−1)` first, which are then neighbours in
        // height, so a merged layer is no longer than it has to be.
        let mut group = vec![0usize; bus.ports.len()];
        for ports in [&send, &recv] {
            let mut order = ports.clone();
            order.sort_by_key(|&p| (std::cmp::Reverse(live[p]), p));
            for (rank, &p) in order.iter().enumerate() {
                group[p] = if c == 0 {
                    0
                } else {
                    rank.reverse_bits() >> (usize::BITS as usize - c)
                };
            }
        }
        let total = |ports: &[usize]| ports.iter().map(|&p| live[p]).sum::<usize>();
        let slot = |p: usize| registry.slots()[bus.ports[p].ty].offset;
        Self {
            nu,
            rows,
            c,
            kappa: registry.m_bool() - 7 - nu,
            frozen: registry.m_total() - registry.m_bool(),
            group,
            word_base: (0..bus.ports.len()).map(|p| slot(p) >> 7).collect(),
            col_base: (0..bus.ports.len()).map(|p| slot(p) >> (7 + nu)).collect(),
            grind_entries: total(&send).max(total(&recv)) + 1,
            live,
        }
    }

    /// PoW witnesses a proof carries under `grinding`.
    fn nonce_count(&self, grinding: BatchedGrinding) -> usize {
        usize::from(grinding.fingerprint_target_for(self.grind_entries).is_some())
            + usize::from(grinding.lambda_bits != 0) * 2
            + usize::from(grinding.round_bits != 0) * (self.nu + self.c + self.kappa)
            + usize::from(inner_point_bits(grinding) != 0)
    }

    /// PoW witnesses a dual-fingerprint proof carries under `grinding` (no
    /// fingerprint PoW witness).
    fn nonce_count_dual(&self, grinding: BatchedGrinding) -> usize {
        usize::from(grinding.lambda_bits != 0) * 2
            + usize::from(grinding.round_bits != 0) * (self.nu + self.c + self.kappa)
            + usize::from(inner_point_bits(grinding) != 0)
    }
}

/// Labels of the leaf layer's two products (send side, then receive side), as
/// the zero-knowledge verifier passes them to its product sink.
pub const LEAF_PRODUCT_LABELS: [&str; 2] = ["bit bus leaf send product", "bit bus leaf recv product"];

/// Number of pads a bit bus's zero-knowledge transcript takes: the grand
/// product's ([`leaves_pad_count`]`(ν + c)`), the leaf layer's `2(ν + c)`
/// round elements, the four leaf values, the column sum-check's `2κ` round
/// elements and the 128 bit slices, in this order.
pub fn zk_pad_count(circuit: &Circuit, bus: &BitBus) -> usize {
    zk_layout(circuit, bus).0
}

/// [`zk_pad_count`] and the products of two padded messages its verifier
/// forms, as pairs of pad counters from the bus's first pad, in product
/// order: the grand product's two per layer, then the leaf layer's
/// `S_L·P_L` and `S_R·P_R`.
pub fn zk_layout(circuit: &Circuit, bus: &BitBus) -> (usize, Vec<(usize, usize, &'static str)>) {
    let geo = Geometry::new(circuit, bus);
    let mu = geo.nu + geo.c;
    let mut products = Vec::with_capacity(layer_product_count(mu) + 2);
    for k in 0..mu {
        let v = crate::product_gkr::layer_value_pad(k);
        products.push((v, v + 1, crate::product_gkr::LAYER_PRODUCT_LABELS[0]));
        products.push((v + 2, v + 3, crate::product_gkr::LAYER_PRODUCT_LABELS[1]));
    }
    let values = leaves_pad_count(mu) + 2 * mu;
    products.push((values, values + 1, LEAF_PRODUCT_LABELS[0]));
    products.push((values + 2, values + 3, LEAF_PRODUCT_LABELS[1]));
    (values + 4 + 2 * geo.kappa + WORD, products)
}

/// Dual-fingerprint counterpart of [`zk_layout`]: four grand-product boundary
/// products per layer, followed by the shared leaf layer's two products.
pub fn zk_dual_layout(
    circuit: &Circuit,
    bus: &BitBus,
) -> (usize, Vec<(usize, usize, &'static str)>) {
    let geo = Geometry::new(circuit, bus);
    let mu = geo.nu + geo.c;
    let mut products = Vec::with_capacity(dual_layer_product_count(mu) + 2);
    products.push((0, 2, DUAL_ROOT_PRODUCT_LABELS[0]));
    products.push((1, 3, DUAL_ROOT_PRODUCT_LABELS[1]));
    for k in 0..mu {
        let v = dual_layer_value_pad(k);
        products.push((v, v + 1, DUAL_LAYER_PRODUCT_LABELS[0]));
        products.push((v + 2, v + 3, DUAL_LAYER_PRODUCT_LABELS[1]));
        products.push((v + 4, v + 5, DUAL_LAYER_PRODUCT_LABELS[2]));
        products.push((v + 6, v + 7, DUAL_LAYER_PRODUCT_LABELS[3]));
    }
    let values = dual_leaves_pad_count(mu) + 2 * mu;
    products.push((values, values + 1, LEAF_PRODUCT_LABELS[0]));
    products.push((values + 2, values + 3, LEAF_PRODUCT_LABELS[1]));
    (values + 4 + 2 * geo.kappa + WORD, products)
}

/// The in-word point is ground whenever the policy grinds at all; in
/// zero-knowledge mode it meets [`crate::zk::ZK_SITE_TARGET_BITS`] work bits.
fn inner_point_bits(grinding: BatchedGrinding) -> u32 {
    if grinding == BatchedGrinding::secure_zk() {
        crate::zk::zk_grinding_bits_for_degree(INNER_POINT_DEGREE)
    } else if grinding.round_bits != 0 || grinding.fingerprint_bits != 0 {
        grinding_bits_for_degree(INNER_POINT_DEGREE)
    } else {
        0
    }
}

/// The bus's fingerprint challenges.
struct Challenges {
    beta: F128,
    gamma: Vec<F128>,
}

/// One port's row evaluator: `P(j) = stat + Σ tags + Σ_bits coeff`, read
/// word by word.
struct PortPlan {
    live: usize,
    word_base: usize,
    /// `(word offset of the selector's column, bit in word)`.
    selector: Option<(usize, u32)>,
    stat: F128,
    tags: Vec<(F128, RowTag)>,
    /// Per word column read: its offset `col << ν`, the mask of bits read
    /// and each bit's combined coefficient `Σ_k γ_k·a`.
    words: Vec<(usize, u128, Box<[F128; WORD]>)>,
}

impl PortPlan {
    fn new(port: &BitPort, p: usize, geo: &Geometry, ch: &Challenges) -> Self {
        Self::new_weighted(port, p, geo, ch, ch, [F128::ONE, F128::ZERO])
    }

    /// Evaluator for `w0·P(ch0) + w1·P(ch1)`.
    fn new_weighted(
        port: &BitPort,
        p: usize,
        geo: &Geometry,
        ch0: &Challenges,
        ch1: &Challenges,
        [w0, w1]: [F128; 2],
    ) -> Self {
        let mut stat = w0 * (ch0.beta + F128::ONE) + w1 * (ch1.beta + F128::ONE);
        let mut tags = Vec::new();
        let mut words: Vec<(usize, u128, Box<[F128; WORD]>)> = Vec::new();
        for ((term, &g0), &g1) in port.terms.iter().zip(&ch0.gamma).zip(&ch1.gamma) {
            let g = w0 * g0 + w1 * g1;
            stat += g * term.constant;
            if let Some(tag) = term.row {
                tags.push((g, tag));
            }
            for &(b, a) in &term.bits {
                let (col, v) = (b as usize / WORD, b as usize % WORD);
                let at = match words.iter().position(|w| w.0 == col << geo.nu) {
                    Some(i) => i,
                    None => {
                        words.push((col << geo.nu, 0, Box::new([F128::ZERO; WORD])));
                        words.len() - 1
                    }
                };
                words[at].1 |= 1u128 << v;
                words[at].2[v] += g * a;
            }
        }
        Self {
            live: geo.live[p],
            word_base: geo.word_base[p],
            selector: port
                .selector
                .map(|b| ((b as usize / WORD) << geo.nu, b % WORD as u32)),
            stat,
            tags,
            words,
        }
    }

    /// `(S, P)` of live row `j`.
    #[inline]
    fn row(&self, packed: &[F128], j: usize) -> (bool, F128) {
        let at = self.word_base + j;
        let selected = match self.selector {
            Some((off, v)) => {
                let w = packed[at + off];
                (if v < 64 { w.lo >> v } else { w.hi >> (v - 64) }) & 1 == 1
            }
            None => true,
        };
        let mut acc = self.stat;
        for &(g, tag) in &self.tags {
            acc += g * tag.value(j);
        }
        for (off, mask, coeff) in &self.words {
            let w = packed[at + off];
            let mut lo = w.lo & *mask as u64;
            while lo != 0 {
                acc += coeff[lo.trailing_zeros() as usize];
                lo &= lo - 1;
            }
            let mut hi = w.hi & (*mask >> 64) as u64;
            while hi != 0 {
                acc += coeff[64 + hi.trailing_zeros() as usize];
                hi &= hi - 1;
            }
        }
        (selected, acc)
    }
}

/// Extract little-endian byte `bi` (`0..16`) of a 128-bit field word directly
/// in registers without spilling to stack bytes.
#[inline(always)]
fn byte_of_word(w: F128, bi: u8) -> usize {
    if bi < 8 {
        ((w.lo >> (8 * bi)) & 0xFF) as usize
    } else {
        ((w.hi >> (8 * (bi - 8))) & 0xFF) as usize
    }
}

/// Append a 256-entry byte lookup table mapping byte `b` to `Σ_{bit} basis[bit]`.
fn push_byte_lut(dst: &mut Vec<F128>, basis: &[F128; 8]) {
    let base = dst.len();
    dst.resize(base + 256, F128::ZERO);
    let lut = &mut dst[base..base + 256];
    for (bit, &coeff) in basis.iter().enumerate() {
        let step = 1usize << bit;
        for m in 0..step {
            lut[step | m] = lut[m] + coeff;
        }
    }
}

/// Append a 256-entry dual byte lookup table mapping byte `b` to
/// `[Σ_{bit} basis0[bit], Σ_{bit} basis1[bit]]`.
fn push_dual_byte_lut(dst: &mut Vec<[F128; 2]>, basis0: &[F128; 8], basis1: &[F128; 8]) {
    let base = dst.len();
    dst.resize(base + 256, [F128::ZERO; 2]);
    let lut = &mut dst[base..base + 256];
    for bit in 0..8 {
        let step = 1usize << bit;
        let (c0, c1) = (basis0[bit], basis1[bit]);
        for m in 0..step {
            let [p0, p1] = lut[m];
            lut[step | m] = [p0 + c0, p1 + c1];
        }
    }
}

/// Challenge-weighted port evaluator storing all active 256-entry byte lookup
/// tables in one flat allocation per port.
struct FastPortPlan {
    live: usize,
    word_base: usize,
    selector: Option<(usize, u32)>,
    stat: F128,
    tags: Vec<(F128, RowTag)>,
    /// Per touched word column: `(col << nu, start_slot, byte_count)` indexing
    /// `byte_indices` and 256-entry slices of `luts`.
    words: Vec<(usize, u16, u16)>,
    byte_indices: Vec<u8>,
    luts: Vec<F128>,
}

impl FastPortPlan {
    fn new_weighted(
        port: &BitPort,
        p: usize,
        geo: &Geometry,
        ch0: &Challenges,
        ch1: &Challenges,
        [w0, w1]: [F128; 2],
    ) -> Self {
        let mut stat = w0 * (ch0.beta + F128::ONE) + w1 * (ch1.beta + F128::ONE);
        let mut tags = Vec::new();
        let mut raw_words: Vec<(usize, [F128; WORD])> = Vec::new();
        for ((term, &g0), &g1) in port.terms.iter().zip(&ch0.gamma).zip(&ch1.gamma) {
            let g = w0 * g0 + w1 * g1;
            stat += g * term.constant;
            if let Some(tag) = term.row {
                tags.push((g, tag));
            }
            for &(b, a) in &term.bits {
                let (col, v) = (b as usize / WORD, b as usize % WORD);
                let off = col << geo.nu;
                let at = match raw_words.iter().position(|w| w.0 == off) {
                    Some(i) => i,
                    None => {
                        raw_words.push((off, [F128::ZERO; WORD]));
                        raw_words.len() - 1
                    }
                };
                raw_words[at].1[v] += g * a;
            }
        }
        let mut words = Vec::with_capacity(raw_words.len());
        let mut byte_indices = Vec::new();
        let mut luts = Vec::new();
        for (off, coeffs) in raw_words {
            let start = byte_indices.len() as u16;
            for bi in 0..16 {
                let mut basis = [F128::ZERO; 8];
                basis.copy_from_slice(&coeffs[8 * bi..8 * bi + 8]);
                if basis.iter().any(|c| !c.is_zero()) {
                    byte_indices.push(bi as u8);
                    push_byte_lut(&mut luts, &basis);
                }
            }
            let cnt = byte_indices.len() as u16 - start;
            if cnt > 0 {
                words.push((off, start, cnt));
            }
        }
        Self {
            live: geo.live[p],
            word_base: geo.word_base[p],
            selector: port
                .selector
                .map(|b| ((b as usize / WORD) << geo.nu, b % WORD as u32)),
            stat,
            tags,
            words,
            byte_indices,
            luts,
        }
    }

    #[inline]
    fn eval_value(&self, packed: &[F128], j: usize) -> F128 {
        let at = self.word_base + j;
        let mut acc = self.stat;
        for &(g, tag) in &self.tags {
            acc += g * tag.value(j);
        }
        for &(off, start, cnt) in &self.words {
            let w = packed[at + off];
            for s in start as usize..(start + cnt) as usize {
                let bi = self.byte_indices[s];
                acc += self.luts[(s << 8) | byte_of_word(w, bi)];
            }
        }
        acc
    }

    fn fill_combined_chunk(
        &self,
        packed: &[F128],
        row_start: usize,
        sg_chunk: &mut [u64],
        pg_chunk: &mut [F128],
    ) {
        let chunk_rows = pg_chunk.len();
        debug_assert_eq!(sg_chunk.len(), chunk_rows.div_ceil(64));
        fill_selector_bitmap(
            packed,
            self.word_base,
            self.selector,
            row_start,
            chunk_rows,
            sg_chunk,
        );
        for (r, dst) in pg_chunk.iter_mut().enumerate() {
            *dst = self.eval_value(packed, row_start + r);
        }
    }
}

/// Pack `chunk_rows` selector bits starting at `row_start` into `sg_chunk`
/// (`chunk_rows.div_ceil(64)` words), accumulating each 64-row mask in a
/// register before storing.
fn fill_selector_bitmap(
    packed: &[F128],
    word_base: usize,
    selector: Option<(usize, u32)>,
    row_start: usize,
    chunk_rows: usize,
    sg_chunk: &mut [u64],
) {
    match selector {
        None => {
            let full_words = chunk_rows / 64;
            sg_chunk[..full_words].fill(!0u64);
            let rem = chunk_rows % 64;
            if rem > 0 {
                sg_chunk[full_words] = (1u64 << rem) - 1;
            }
        }
        Some((sel_off, sel_v)) => {
            let sel_base = word_base + sel_off + row_start;
            let sel_slice = &packed[sel_base..sel_base + chunk_rows];
            if sel_v < 64 {
                for (wi, w64) in sel_slice.chunks(64).enumerate() {
                    let mut mask = 0u64;
                    for (b, w) in w64.iter().enumerate() {
                        mask |= ((w.lo >> sel_v) & 1) << b;
                    }
                    sg_chunk[wi] = mask;
                }
            } else {
                let sh = sel_v - 64;
                for (wi, w64) in sel_slice.chunks(64).enumerate() {
                    let mut mask = 0u64;
                    for (b, w) in w64.iter().enumerate() {
                        mask |= ((w.hi >> sh) & 1) << b;
                    }
                    sg_chunk[wi] = mask;
                }
            }
        }
    }
}

/// Challenge-independent per-port tuple extractor: groups flat 256-entry `F128`
/// byte lookup tables by touched witness word column and evaluates 256-row L1
/// tiles column by column so only one word column's LUTs (`4..=64` KiB,
/// typically `8..=20` KiB) and one contiguous witness stream are active at a
/// time.
struct PortExtractor {
    live: usize,
    word_base: usize,
    selector: Option<(usize, u32)>,
    width: usize,
    constants: Vec<F128>,
    row_tags: Vec<Option<RowTag>>,
    /// Per touched word column: `(col << nu, start_entry, entry_count)` into
    /// `entries` and 256-entry slices of `luts`.
    words: Vec<(usize, u32, u32)>,
    /// `(term_idx, byte_idx)` per 256-entry slice in `luts`.
    entries: Vec<(u16, u8)>,
    luts: Vec<F128>,
}

impl PortExtractor {
    fn new(port: &BitPort, p: usize, geo: &Geometry) -> Self {
        let width = port.terms.len();
        let mut word_offs: Vec<usize> = Vec::new();
        for term in &port.terms {
            for &(b, _) in &term.bits {
                let off = (b as usize / WORD) << geo.nu;
                if !word_offs.contains(&off) {
                    word_offs.push(off);
                }
            }
        }
        let constants: Vec<F128> = port.terms.iter().map(|t| t.constant).collect();
        let row_tags: Vec<Option<RowTag>> = port.terms.iter().map(|t| t.row).collect();
        let mut words = Vec::with_capacity(word_offs.len());
        let mut entries = Vec::new();
        let mut luts = Vec::new();
        for &off in &word_offs {
            let start = entries.len() as u32;
            for (k, term) in port.terms.iter().enumerate() {
                let mut coeffs = [F128::ZERO; WORD];
                let mut any = false;
                for &(b, a) in &term.bits {
                    if ((b as usize / WORD) << geo.nu) == off {
                        coeffs[b as usize % WORD] += a;
                        any = true;
                    }
                }
                if !any {
                    continue;
                }
                for bi in 0..16 {
                    let mut basis = [F128::ZERO; 8];
                    basis.copy_from_slice(&coeffs[8 * bi..8 * bi + 8]);
                    if basis.iter().any(|c| !c.is_zero()) {
                        entries.push((k as u16, bi as u8));
                        push_byte_lut(&mut luts, &basis);
                    }
                }
            }
            let cnt = entries.len() as u32 - start;
            if cnt > 0 {
                words.push((off, start, cnt));
            }
        }
        Self {
            live: geo.live[p],
            word_base: geo.word_base[p],
            selector: port
                .selector
                .map(|b| ((b as usize / WORD) << geo.nu, b % WORD as u32)),
            width,
            constants,
            row_tags,
            words,
            entries,
            luts,
        }
    }

    fn extract_chunk(
        &self,
        packed: &[F128],
        row_start: usize,
        sg_chunk: &mut [u64],
        ts_chunk: &mut [F128],
    ) {
        let width = self.width;
        let chunk_rows = ts_chunk.len() / width;
        debug_assert_eq!(sg_chunk.len(), chunk_rows.div_ceil(64));
        fill_selector_bitmap(
            packed,
            self.word_base,
            self.selector,
            row_start,
            chunk_rows,
            sg_chunk,
        );

        const L1_TILE: usize = 256;
        if width == 1 {
            let c0 = self.constants[0];
            let tag0 = self.row_tags[0];
            let mut off_r = 0usize;
            while off_r < chunk_rows {
                let n = (chunk_rows - off_r).min(L1_TILE);
                let out = &mut ts_chunk[off_r..off_r + n];
                let base_row = row_start + off_r;
                match tag0 {
                    None => out.fill(c0),
                    Some(tag) => {
                        for (r, dst) in out.iter_mut().enumerate() {
                            *dst = c0 + tag.value(base_row + r);
                        }
                    }
                }
                for &(w_off, start, cnt) in &self.words {
                    let col_base = self.word_base + w_off + base_row;
                    let col = &packed[col_base..col_base + n];
                    let s0 = start as usize;
                    let s1 = (start + cnt) as usize;
                    for (r, &w) in col.iter().enumerate() {
                        let mut acc = out[r];
                        for s in s0..s1 {
                            let bi = self.entries[s].1;
                            acc += self.luts[(s << 8) | byte_of_word(w, bi)];
                        }
                        out[r] = acc;
                    }
                }
                off_r += n;
            }
        } else {
            let mut off_r = 0usize;
            while off_r < chunk_rows {
                let n = (chunk_rows - off_r).min(L1_TILE);
                let out = &mut ts_chunk[off_r * width..(off_r + n) * width];
                let base_row = row_start + off_r;
                for r in 0..n {
                    let j = base_row + r;
                    let dst = &mut out[r * width..(r + 1) * width];
                    for k in 0..width {
                        let mut v = self.constants[k];
                        if let Some(tag) = self.row_tags[k] {
                            v += tag.value(j);
                        }
                        dst[k] = v;
                    }
                }
                for &(w_off, start, cnt) in &self.words {
                    let col_base = self.word_base + w_off + base_row;
                    let col = &packed[col_base..col_base + n];
                    let s0 = start as usize;
                    let s1 = (start + cnt) as usize;
                    for (r, &w) in col.iter().enumerate() {
                        let dst = &mut out[r * width..(r + 1) * width];
                        for s in s0..s1 {
                            let (k, bi) = self.entries[s];
                            dst[k as usize] += self.luts[(s << 8) | byte_of_word(w, bi)];
                        }
                    }
                }
                off_r += n;
            }
        }
    }
}

/// Challenge-independent selector bitmap and compact live tuple coordinates for
/// one side (`Send` or `Recv`) of the bit bus, extracted once from `packed` and
/// shared across the dual grand product and post-GKR combined leaf tables.
struct ExtractedSide {
    sel: Vec<u64>,
    lens: Vec<usize>,
    offsets: Vec<usize>,
    width: usize,
    terms: Vec<F128>,
    /// Empty when every group stores all `lens[g]` rows densely (`FLOCK_BUS_SEL_FIRST=0`
    /// or `FLOCK_BUS_CSE=0`). Otherwise `sparse_steps[g]` holds `Some((word_base, step))`
    /// for stateless ports whose measured selection density fell below `1/3`, and
    /// `terms[offsets[g]..]` stores compact tuples exclusively for selected (`sel == 1`)
    /// rows indexed via `word_ranks[g * sel_words + wi]`.
    sparse_steps: Vec<Option<(usize, CsePortStep)>>,
    word_ranks: Vec<u32>,
}

/// Direct register bit-slice mask and signed shift (`-127..=127`) mapping a subset
/// of bits `v` in one 128-bit witness word to `monomial((v as i16 + shift as i16) as u32)`
/// without any lookup table.
#[derive(Clone, Copy)]
struct ShiftOp {
    mask: u128,
    shift: i8,
}

#[inline(always)]
fn apply_shift_op(w_u128: u128, op: ShiftOp) -> F128 {
    let m = w_u128 & op.mask;
    let shifted = if op.shift >= 0 {
        m << (op.shift as u32)
    } else {
        m >> ((-op.shift) as u32)
    };
    F128 {
        lo: shifted as u64,
        hi: (shifted >> 64) as u64,
    }
}

#[inline]
fn single_monomial_bit(c: F128) -> Option<u8> {
    let u = (c.lo as u128) | ((c.hi as u128) << 64);
    (u != 0 && (u & (u - 1)) == 0).then(|| u.trailing_zeros() as u8)
}

/// Peel off monomial bit-runs sharing the same `(dst_bit - src_bit)` shift from
/// `coeffs`, zeroing the extracted entries in place so only non-monomial or
/// multi-shift residual bits remain for byte lookup tables.
fn extract_word_shifts(coeffs: &mut [F128; WORD]) -> Vec<ShiftOp> {
    let mut byte_has_non_mono = [false; 16];
    for bi in 0..16 {
        for v in 8 * bi..8 * bi + 8 {
            let c = coeffs[v];
            if !c.is_zero() && single_monomial_bit(c).is_none() {
                byte_has_non_mono[bi] = true;
                break;
            }
        }
    }
    let mut shift_groups: std::collections::BTreeMap<i8, (u128, u32, bool)> =
        std::collections::BTreeMap::new();
    for v in 0..WORD {
        if let Some(d) = single_monomial_bit(coeffs[v]) {
            let sh = (d as i16 - v as i16) as i8;
            let entry = shift_groups.entry(sh).or_insert((0u128, 0u32, false));
            entry.0 |= 1u128 << v;
            entry.1 += 1;
            if !byte_has_non_mono[v / 8] {
                entry.2 = true;
            }
        }
    }
    if shift_groups.is_empty() {
        return Vec::new();
    }
    let pure_word = byte_has_non_mono.iter().all(|&b| !b);
    let mut ops = Vec::new();
    if pure_word && shift_groups.len() <= 6 {
        for (sh, (mask, _, _)) in shift_groups {
            ops.push(ShiftOp { mask, shift: sh });
        }
    } else {
        let mut cands: Vec<(i8, u128, u32, bool)> = shift_groups
            .into_iter()
            .filter(|&(_, (_, cnt, pure_byte))| cnt >= 3 || pure_byte)
            .map(|(sh, (mask, cnt, pure_byte))| (sh, mask, cnt, pure_byte))
            .collect();
        cands.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        for (sh, mask, _, _) in cands.into_iter().take(6) {
            ops.push(ShiftOp { mask, shift: sh });
        }
    }
    for op in &ops {
        let mut m = op.mask;
        while m != 0 {
            let v = m.trailing_zeros() as usize;
            m &= m - 1;
            coeffs[v] = F128::ZERO;
        }
    }
    ops
}

fn canonicalize_term_bits(bits: &[(u32, F128)]) -> Vec<(u32, F128)> {
    let mut v: Vec<(u32, F128)> = bits.iter().copied().filter(|(_, a)| !a.is_zero()).collect();
    v.sort_unstable_by_key(|&(b, _)| b);
    let mut out: Vec<(u32, F128)> = Vec::with_capacity(v.len());
    for (b, a) in v {
        if let Some(last) = out.last_mut()
            && last.0 == b
        {
            last.1 += a;
            if last.1.is_zero() {
                out.pop();
            }
            continue;
        }
        out.push((b, a));
    }
    out
}

fn xor_sorted_bits(a: &[(u32, F128)], b: &[(u32, F128)]) -> Vec<(u32, F128)> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (ba, va) = a[i];
        let (bb, vb) = b[j];
        if ba < bb {
            out.push((ba, va));
            i += 1;
        } else if bb < ba {
            out.push((bb, vb));
            j += 1;
        } else {
            let s = va + vb;
            if !s.is_zero() {
                out.push((ba, s));
            }
            i += 1;
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

fn count_matching_sorted(pref: &[(u32, F128)], target: &[(u32, F128)]) -> usize {
    let (mut i, mut j, mut matches) = (0usize, 0usize, 0usize);
    while i < pref.len() && j < target.len() {
        let (bp, vp) = pref[i];
        let (bt, vt) = target[j];
        if bp < bt {
            i += 1;
        } else if bt < bp {
            j += 1;
        } else {
            if vp == vt {
                matches += 1;
            }
            i += 1;
            j += 1;
        }
    }
    matches
}

fn intersect_next_pref_sorted(
    pref: &[(u32, F128)],
    cur: &[(u32, F128)],
    next: &[(u32, F128)],
) -> Vec<(u32, F128)> {
    let mut out = Vec::with_capacity(next.len());
    let (mut ip, mut ic) = (0usize, 0usize);
    for &(bn, vn) in next {
        while ip < pref.len() && pref[ip].0 < bn {
            ip += 1;
        }
        while ic < cur.len() && cur[ic].0 < bn {
            ic += 1;
        }
        let in_pref_eq = ip < pref.len() && pref[ip].0 == bn && pref[ip].1 == vn;
        // Only adopt a new carry-forward coefficient `vn` when `cur` either has
        // the identical coefficient (`vc == vn`) or already requires a multi-bit
        // byte LUT (`single_monomial_bit(vc).is_none()`), so pure-monomial sliding
        // windows (`Stream` ports with distinct shifts) stay 0-LUT stateless ports.
        let in_cur_worthwhile = ic < cur.len()
            && cur[ic].0 == bn
            && (cur[ic].1 == vn || single_monomial_bit(cur[ic].1).is_none());
        if in_pref_eq || in_cur_worthwhile {
            out.push((bn, vn));
        }
    }
    out
}

struct CseWordPlanW1 {
    w_off: usize,
    step_shift_start: u16,
    step_shift_cnt: u8,
    resid_shift_start: u16,
    resid_shift_cnt: u8,
    both_start: u16,
    both_cnt: u8,
    step_lut_start: u16,
    step_lut_cnt: u8,
    resid_lut_start: u16,
    resid_lut_cnt: u8,
}

struct CseWordPlanWide {
    w_off: usize,
    step_start: u32,
    step_cnt: u32,
    resid_start: u32,
    resid_cnt: u32,
}

/// Incremental `(Step_t, Resid_t)` evaluation plan for one port inside a
/// slot-grouped CSE chain: updates the running shared prefix `state` by
/// `eval(Step_t)` and writes `const + tag + state + eval(Resid_t)` to the port's
/// output slice.
struct CsePortStep {
    group: usize,
    selector: Option<(usize, u32)>,
    reset_before: bool,
    has_step: bool,
    constants: Vec<F128>,
    row_tags: Vec<Option<RowTag>>,
    words_w1: Vec<CseWordPlanW1>,
    shifts: Vec<ShiftOp>,
    both_bytes: Vec<u8>,
    pair_luts: Vec<[F128; 2]>,
    single_bytes: Vec<u8>,
    single_luts: Vec<F128>,
    words_wide: Vec<CseWordPlanWide>,
    wide_entries: Vec<(u16, u8)>,
    wide_luts: Vec<F128>,
}

impl CsePortStep {
    fn build(
        group: usize,
        port: &BitPort,
        nu: usize,
        reset_before: bool,
        step_bits: &[Vec<(u32, F128)>],
        resid_bits: &[Vec<(u32, F128)>],
    ) -> Self {
        let width = port.terms.len();
        let selector = port
            .selector
            .map(|b| ((b as usize / WORD) << nu, b % WORD as u32));
        let constants: Vec<F128> = port.terms.iter().map(|t| t.constant).collect();
        let row_tags: Vec<Option<RowTag>> = port.terms.iter().map(|t| t.row).collect();
        let has_step = step_bits.iter().any(|m| !m.is_empty());

        let mut word_offs: Vec<usize> = Vec::new();
        for m in step_bits.iter().chain(resid_bits.iter()) {
            for &(b, _) in m {
                let off = (b as usize / WORD) << nu;
                if word_offs.last().copied() != Some(off) {
                    word_offs.push(off);
                }
            }
        }
        word_offs.sort_unstable();
        word_offs.dedup();

        let mut words_w1 = Vec::new();
        let mut shifts = Vec::new();
        let mut both_bytes = Vec::new();
        let mut pair_luts = Vec::new();
        let mut single_bytes = Vec::new();
        let mut single_luts = Vec::new();
        let mut words_wide = Vec::new();
        let mut wide_entries = Vec::new();
        let mut wide_luts = Vec::new();

        if width == 1 {
            let mut s_slice = step_bits[0].as_slice();
            let mut r_slice = resid_bits[0].as_slice();
            for &w_off in &word_offs {
                let mut s_coeffs = [F128::ZERO; WORD];
                let mut r_coeffs = [F128::ZERO; WORD];
                while let Some(&(b, a)) = s_slice.first() {
                    let off = (b as usize / WORD) << nu;
                    if off > w_off {
                        break;
                    }
                    if off == w_off {
                        s_coeffs[b as usize % WORD] += a;
                    }
                    s_slice = &s_slice[1..];
                }
                while let Some(&(b, a)) = r_slice.first() {
                    let off = (b as usize / WORD) << nu;
                    if off > w_off {
                        break;
                    }
                    if off == w_off {
                        r_coeffs[b as usize % WORD] += a;
                    }
                    r_slice = &r_slice[1..];
                }
                let s_shifts = extract_word_shifts(&mut s_coeffs);
                let r_shifts = extract_word_shifts(&mut r_coeffs);
                let step_shift_start = shifts.len() as u16;
                let step_shift_cnt = s_shifts.len() as u8;
                shifts.extend(s_shifts);
                let resid_shift_start = shifts.len() as u16;
                let resid_shift_cnt = r_shifts.len() as u8;
                shifts.extend(r_shifts);

                let both_start = both_bytes.len() as u16;
                let mut s_only: Vec<(u8, [F128; 8])> = Vec::new();
                let mut r_only: Vec<(u8, [F128; 8])> = Vec::new();
                for bi in 0..16u8 {
                    let mut sb = [F128::ZERO; 8];
                    let mut rb = [F128::ZERO; 8];
                    sb.copy_from_slice(&s_coeffs[8 * bi as usize..8 * bi as usize + 8]);
                    rb.copy_from_slice(&r_coeffs[8 * bi as usize..8 * bi as usize + 8]);
                    let s_any = sb.iter().any(|c| !c.is_zero());
                    let r_any = rb.iter().any(|c| !c.is_zero());
                    match (s_any, r_any) {
                        (true, true) => {
                            both_bytes.push(bi);
                            push_dual_byte_lut(&mut pair_luts, &sb, &rb);
                        }
                        (true, false) => s_only.push((bi, sb)),
                        (false, true) => r_only.push((bi, rb)),
                        (false, false) => {}
                    }
                }
                let both_cnt = (both_bytes.len() as u16 - both_start) as u8;

                let step_lut_start = single_bytes.len() as u16;
                for (bi, sb) in s_only {
                    single_bytes.push(bi);
                    push_byte_lut(&mut single_luts, &sb);
                }
                let step_lut_cnt = (single_bytes.len() as u16 - step_lut_start) as u8;

                let resid_lut_start = single_bytes.len() as u16;
                for (bi, rb) in r_only {
                    single_bytes.push(bi);
                    push_byte_lut(&mut single_luts, &rb);
                }
                let resid_lut_cnt = (single_bytes.len() as u16 - resid_lut_start) as u8;

                if step_shift_cnt > 0
                    || resid_shift_cnt > 0
                    || both_cnt > 0
                    || step_lut_cnt > 0
                    || resid_lut_cnt > 0
                {
                    words_w1.push(CseWordPlanW1 {
                        w_off,
                        step_shift_start,
                        step_shift_cnt,
                        resid_shift_start,
                        resid_shift_cnt,
                        both_start,
                        both_cnt,
                        step_lut_start,
                        step_lut_cnt,
                        resid_lut_start,
                        resid_lut_cnt,
                    });
                }
            }
        } else {
            for &w_off in &word_offs {
                let step_start = wide_entries.len() as u32;
                for (k, m) in step_bits.iter().enumerate() {
                    let mut coeffs = [F128::ZERO; WORD];
                    let mut any = false;
                    for &(b, a) in m {
                        if ((b as usize / WORD) << nu) == w_off {
                            coeffs[b as usize % WORD] += a;
                            any = true;
                        }
                    }
                    if any {
                        for bi in 0..16 {
                            let mut basis = [F128::ZERO; 8];
                            basis.copy_from_slice(&coeffs[8 * bi..8 * bi + 8]);
                            if basis.iter().any(|c| !c.is_zero()) {
                                wide_entries.push((k as u16, bi as u8));
                                push_byte_lut(&mut wide_luts, &basis);
                            }
                        }
                    }
                }
                let step_cnt = wide_entries.len() as u32 - step_start;

                let resid_start = wide_entries.len() as u32;
                for (k, m) in resid_bits.iter().enumerate() {
                    let mut coeffs = [F128::ZERO; WORD];
                    let mut any = false;
                    for &(b, a) in m {
                        if ((b as usize / WORD) << nu) == w_off {
                            coeffs[b as usize % WORD] += a;
                            any = true;
                        }
                    }
                    if any {
                        for bi in 0..16 {
                            let mut basis = [F128::ZERO; 8];
                            basis.copy_from_slice(&coeffs[8 * bi..8 * bi + 8]);
                            if basis.iter().any(|c| !c.is_zero()) {
                                wide_entries.push((k as u16, bi as u8));
                                push_byte_lut(&mut wide_luts, &basis);
                            }
                        }
                    }
                }
                let resid_cnt = wide_entries.len() as u32 - resid_start;

                if step_cnt > 0 || resid_cnt > 0 {
                    words_wide.push(CseWordPlanWide {
                        w_off,
                        step_start,
                        step_cnt,
                        resid_start,
                        resid_cnt,
                    });
                }
            }
        }

        Self {
            group,
            selector,
            reset_before,
            has_step,
            constants,
            row_tags,
            words_w1,
            shifts,
            both_bytes,
            pair_luts,
            single_bytes,
            single_luts,
            words_wide,
            wide_entries,
            wide_luts,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_sparse_chunk(
        &self,
        word_base: usize,
        width: usize,
        packed: &[F128],
        row_start: usize,
        chunk_rows: usize,
        sg_chunk: &[u64],
        wr_chunk: &[u32],
        chunk_rank0: u32,
        ts_sparse_chunk: &mut [F128],
    ) {
        debug_assert!(self.reset_before && !self.has_step);
        if ts_sparse_chunk.is_empty() || chunk_rows == 0 {
            return;
        }
        let n_words = chunk_rows.div_ceil(64);
        if width == 1 {
            let c0 = self.constants[0];
            let tag0 = self.row_tags[0];
            for wi in 0..n_words {
                let w_off_row = wi * 64;
                let w_rows = (chunk_rows - w_off_row).min(64);
                let raw_sw = sg_chunk[wi];
                let sw = if w_rows == 64 {
                    raw_sw
                } else {
                    raw_sw & ((1u64 << w_rows) - 1)
                };
                if sw == 0 {
                    continue;
                }
                let out_off = (wr_chunk[wi] - chunk_rank0) as usize;
                let k_sel = sw.count_ones() as usize;
                let out = &mut ts_sparse_chunk[out_off..out_off + k_sel];
                let row_base64 = row_start + w_off_row;
                match tag0 {
                    None => out.fill(c0),
                    Some(tag) => {
                        let mut bits = sw;
                        let mut idx = 0usize;
                        while bits != 0 {
                            let b = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            out[idx] = c0 + tag.value(row_base64 + b);
                            idx += 1;
                        }
                    }
                }
                for wp in &self.words_w1 {
                    let col64 = &packed[word_base + wp.w_off + row_base64
                        ..word_base + wp.w_off + row_base64 + w_rows];
                    let rs0 = wp.resid_shift_start as usize;
                    let rs1 = rs0 + wp.resid_shift_cnt as usize;
                    let rl0 = wp.resid_lut_start as usize;
                    let rl1 = rl0 + wp.resid_lut_cnt as usize;
                    let r_shifts = &self.shifts[rs0..rs1];
                    let mut bits = sw;
                    let mut idx = 0usize;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let w = col64[b];
                        if (w.lo | w.hi) != 0 {
                            let mut acc = out[idx];
                            if !r_shifts.is_empty() {
                                let wu = (w.lo as u128) | ((w.hi as u128) << 64);
                                for &op in r_shifts {
                                    acc += apply_shift_op(wu, op);
                                }
                            }
                            for s in rl0..rl1 {
                                let bi = self.single_bytes[s];
                                acc += self.single_luts[(s << 8) | byte_of_word(w, bi)];
                            }
                            out[idx] = acc;
                        }
                        idx += 1;
                    }
                }
            }
        } else {
            for wi in 0..n_words {
                let w_off_row = wi * 64;
                let w_rows = (chunk_rows - w_off_row).min(64);
                let raw_sw = sg_chunk[wi];
                let sw = if w_rows == 64 {
                    raw_sw
                } else {
                    raw_sw & ((1u64 << w_rows) - 1)
                };
                if sw == 0 {
                    continue;
                }
                let out_off = (wr_chunk[wi] - chunk_rank0) as usize;
                let k_sel = sw.count_ones() as usize;
                let out = &mut ts_sparse_chunk[out_off * width..(out_off + k_sel) * width];
                let row_base64 = row_start + w_off_row;
                {
                    let mut bits = sw;
                    let mut idx = 0usize;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let j = row_base64 + b;
                        let dst = &mut out[idx * width..(idx + 1) * width];
                        for k in 0..width {
                            let mut v = self.constants[k];
                            if let Some(tag) = self.row_tags[k] {
                                v += tag.value(j);
                            }
                            dst[k] = v;
                        }
                        idx += 1;
                    }
                }
                for wp in &self.words_wide {
                    let col64 = &packed[word_base + wp.w_off + row_base64
                        ..word_base + wp.w_off + row_base64 + w_rows];
                    let r0 = wp.resid_start as usize;
                    let r1 = (wp.resid_start + wp.resid_cnt) as usize;
                    let mut bits = sw;
                    let mut idx = 0usize;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let w = col64[b];
                        if (w.lo | w.hi) != 0 {
                            let dst = &mut out[idx * width..(idx + 1) * width];
                            for s in r0..r1 {
                                let (k, bi) = self.wide_entries[s];
                                dst[k as usize] +=
                                    self.wide_luts[(s << 8) | byte_of_word(w, bi)];
                            }
                        }
                        idx += 1;
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fill_combined_from_sparse_chunk(
        &self,
        word_base: usize,
        width: usize,
        packed: &[F128],
        row_start: usize,
        sg_chunk: &[u64],
        wr_chunk: &[u32],
        ts_group: &[F128],
        stat: F128,
        g_comb: &[F128],
        pg_chunk: &mut [F128],
    ) {
        let chunk_rows = pg_chunk.len();
        if chunk_rows == 0 {
            return;
        }
        let n_words = chunk_rows.div_ceil(64);
        if width == 1 {
            let g0 = g_comb[0];
            let c0 = self.constants[0];
            let tag0 = self.row_tags[0];
            let mut tv64 = [F128::ZERO; 64];
            for wi in 0..n_words {
                let w_off_row = wi * 64;
                let w_rows = (chunk_rows - w_off_row).min(64);
                let w_mask = if w_rows == 64 {
                    !0u64
                } else {
                    (1u64 << w_rows) - 1
                };
                let sw = sg_chunk[wi] & w_mask;
                let unsel = (!sw) & w_mask;
                let pg64 = &mut pg_chunk[w_off_row..w_off_row + w_rows];
                let row_base64 = row_start + w_off_row;

                if sw != 0 {
                    let mut rank = wr_chunk[wi] as usize;
                    let mut bits = sw;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let tv = ts_group[rank];
                        rank += 1;
                        pg64[b] = if tv.is_zero() { stat } else { stat + g0 * tv };
                    }
                }
                if unsel == 0 {
                    continue;
                }

                match tag0 {
                    None => tv64[..w_rows].fill(c0),
                    Some(tag) => {
                        let mut u = unsel;
                        while u != 0 {
                            let b = u.trailing_zeros() as usize;
                            u &= u - 1;
                            tv64[b] = c0 + tag.value(row_base64 + b);
                        }
                    }
                }
                for wp in &self.words_w1 {
                    let col64 = &packed[word_base + wp.w_off + row_base64
                        ..word_base + wp.w_off + row_base64 + w_rows];
                    let rs0 = wp.resid_shift_start as usize;
                    let rs1 = rs0 + wp.resid_shift_cnt as usize;
                    let rl0 = wp.resid_lut_start as usize;
                    let rl1 = rl0 + wp.resid_lut_cnt as usize;
                    let r_shifts = &self.shifts[rs0..rs1];
                    let mut u = unsel;
                    while u != 0 {
                        let b = u.trailing_zeros() as usize;
                        u &= u - 1;
                        let w = col64[b];
                        if (w.lo | w.hi) != 0 {
                            let mut acc = tv64[b];
                            if !r_shifts.is_empty() {
                                let wu = (w.lo as u128) | ((w.hi as u128) << 64);
                                for &op in r_shifts {
                                    acc += apply_shift_op(wu, op);
                                }
                            }
                            for s in rl0..rl1 {
                                let bi = self.single_bytes[s];
                                acc += self.single_luts[(s << 8) | byte_of_word(w, bi)];
                            }
                            tv64[b] = acc;
                        }
                    }
                }
                let mut u = unsel;
                while u != 0 {
                    let b = u.trailing_zeros() as usize;
                    u &= u - 1;
                    let tv = tv64[b];
                    pg64[b] = if tv.is_zero() { stat } else { stat + g0 * tv };
                }
            }
        } else {
            let mut tv_wide = vec![F128::ZERO; 64 * width];
            for wi in 0..n_words {
                let w_off_row = wi * 64;
                let w_rows = (chunk_rows - w_off_row).min(64);
                let w_mask = if w_rows == 64 {
                    !0u64
                } else {
                    (1u64 << w_rows) - 1
                };
                let sw = sg_chunk[wi] & w_mask;
                let unsel = (!sw) & w_mask;
                let pg64 = &mut pg_chunk[w_off_row..w_off_row + w_rows];
                let row_base64 = row_start + w_off_row;

                if sw != 0 {
                    let mut rank = wr_chunk[wi] as usize;
                    let mut bits = sw;
                    while bits != 0 {
                        let b = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let t_row = &ts_group[rank * width..(rank + 1) * width];
                        rank += 1;
                        let mut acc = stat;
                        for k in 0..width {
                            if !t_row[k].is_zero() {
                                acc += g_comb[k] * t_row[k];
                            }
                        }
                        pg64[b] = acc;
                    }
                }
                if unsel == 0 {
                    continue;
                }

                {
                    let mut u = unsel;
                    while u != 0 {
                        let b = u.trailing_zeros() as usize;
                        u &= u - 1;
                        let j = row_base64 + b;
                        let dst = &mut tv_wide[b * width..(b + 1) * width];
                        for k in 0..width {
                            let mut v = self.constants[k];
                            if let Some(tag) = self.row_tags[k] {
                                v += tag.value(j);
                            }
                            dst[k] = v;
                        }
                    }
                }
                for wp in &self.words_wide {
                    let col64 = &packed[word_base + wp.w_off + row_base64
                        ..word_base + wp.w_off + row_base64 + w_rows];
                    let r0 = wp.resid_start as usize;
                    let r1 = (wp.resid_start + wp.resid_cnt) as usize;
                    let mut u = unsel;
                    while u != 0 {
                        let b = u.trailing_zeros() as usize;
                        u &= u - 1;
                        let w = col64[b];
                        if (w.lo | w.hi) != 0 {
                            let dst = &mut tv_wide[b * width..(b + 1) * width];
                            for s in r0..r1 {
                                let (k, bi) = self.wide_entries[s];
                                dst[k as usize] +=
                                    self.wide_luts[(s << 8) | byte_of_word(w, bi)];
                            }
                        }
                    }
                }
                let mut u = unsel;
                while u != 0 {
                    let b = u.trailing_zeros() as usize;
                    u &= u - 1;
                    let t_row = &tv_wide[b * width..(b + 1) * width];
                    let mut acc = stat;
                    for k in 0..width {
                        if !t_row[k].is_zero() {
                            acc += g_comb[k] * t_row[k];
                        }
                    }
                    pg64[b] = acc;
                }
            }
        }
    }

    #[inline]
    fn word_count(&self) -> usize {
        if !self.words_w1.is_empty() || self.constants.len() == 1 {
            self.words_w1.len()
        } else {
            self.words_wide.len()
        }
    }

    #[inline]
    fn lut_count_per_row(&self) -> usize {
        if self.constants.len() == 1 {
            self.both_bytes.len() + self.single_bytes.len()
        } else {
            self.wide_entries.len()
        }
    }

    #[inline]
    fn lut_f128_entries(&self) -> usize {
        2 * self.pair_luts.len() + self.single_luts.len() + self.wide_luts.len()
    }
}

const CSE_BATCH_INDEP_PORTS: usize = 8;
const CSE_CHUNK_ROWS: usize = 512;
const CSE_CHUNK_WORDS: usize = CSE_CHUNK_ROWS / 64;

struct CseChainPlan {
    live: usize,
    word_base: usize,
    width: usize,
    uses_state: bool,
    /// Shared selector word groups: `(sel_off, Vec<(port_idx_in_chain, sel_v)>)`,
    /// plus `unselected_none_ports` (`selector == None`).
    sel_groups: Vec<(usize, Vec<(usize, u32)>)>,
    always_selected_ports: Vec<usize>,
    steps: Vec<CsePortStep>,
}

impl CseChainPlan {
    fn from_steps(live: usize, word_base: usize, width: usize, steps: Vec<CsePortStep>) -> Self {
        let uses_state = steps.iter().any(|s| s.has_step || !s.reset_before);
        let mut sel_groups: Vec<(usize, Vec<(usize, u32)>)> = Vec::new();
        let mut always_selected_ports = Vec::new();
        for (idx, step) in steps.iter().enumerate() {
            match step.selector {
                None => always_selected_ports.push(idx),
                Some((sel_off, sel_v)) => {
                    if let Some((_, list)) = sel_groups.iter_mut().find(|(o, _)| *o == sel_off) {
                        list.push((idx, sel_v));
                    } else {
                        sel_groups.push((sel_off, vec![(idx, sel_v)]));
                    }
                }
            }
        }
        Self {
            live,
            word_base,
            width,
            uses_state,
            sel_groups,
            always_selected_ports,
            steps,
        }
    }

    fn build_for_slot(
        slot_ports: &[(usize, &BitPort)],
        geo: &Geometry,
        width: usize,
    ) -> Vec<Self> {
        let (first_p, _) = slot_ports[0];
        let live = geo.live[first_p];
        let word_base = geo.word_base[first_p];
        let nu = geo.nu;
        let m = slot_ports.len();

        let port_bits: Vec<Vec<Vec<(u32, F128)>>> = slot_ports
            .par_iter()
            .map(|&(_, port)| {
                port.terms
                    .iter()
                    .map(|term| canonicalize_term_bits(&term.bits))
                    .collect()
            })
            .collect();

        let count_slice_bits = |slices: &[Vec<(u32, F128)>]| -> usize {
            slices.iter().map(|s| s.len()).sum()
        };
        let count_matching = |pref: &[Vec<(u32, F128)>], target: &[Vec<(u32, F128)>]| -> usize {
            pref.iter()
                .zip(target.iter())
                .map(|(ps, ts)| count_matching_sorted(ps, ts))
                .sum()
        };

        let mut pref: Vec<Vec<(u32, F128)>> = (0..width).map(|_| Vec::new()).collect();
        let mut step_specs: Vec<(usize, &BitPort, bool, Vec<Vec<(u32, F128)>>, Vec<Vec<(u32, F128)>>)> =
            Vec::with_capacity(m);

        for t in 0..m {
            let total_pref = count_slice_bits(&pref);
            let kept = count_matching(&pref, &port_bits[t]);
            let reset_before = if total_pref == 0 {
                true
            } else if kept * 2 < total_pref {
                for s in &mut pref {
                    s.clear();
                }
                true
            } else {
                false
            };

            let cur_pref_len = count_slice_bits(&pref);
            let next_pref: Vec<Vec<(u32, F128)>> = if t + 1 < m {
                let kept_next = count_matching(&pref, &port_bits[t + 1]);
                if cur_pref_len > 0 && kept_next * 2 < cur_pref_len {
                    pref.clone()
                } else {
                    let cand: Vec<Vec<(u32, F128)>> = (0..width)
                        .map(|k| {
                            intersect_next_pref_sorted(
                                &pref[k],
                                &port_bits[t][k],
                                &port_bits[t + 1][k],
                            )
                        })
                        .collect();
                    if count_slice_bits(&cand) >= 8 {
                        cand
                    } else {
                        pref.clone()
                    }
                }
            } else {
                pref.clone()
            };

            let step_bits: Vec<_> = (0..width)
                .map(|k| xor_sorted_bits(&pref[k], &next_pref[k]))
                .collect();
            let resid_bits: Vec<_> = (0..width)
                .map(|k| xor_sorted_bits(&port_bits[t][k], &next_pref[k]))
                .collect();

            let (p_idx, port) = slot_ports[t];
            step_specs.push((geo.group[p_idx], port, reset_before, step_bits, resid_bits));
            pref = next_pref;
        }

        let built_steps: Vec<CsePortStep> = step_specs
            .into_par_iter()
            .map(|(grp, port, reset_before, step_bits, resid_bits)| {
                CsePortStep::build(grp, port, nu, reset_before, &step_bits, &resid_bits)
            })
            .collect();

        let mut chains = Vec::new();
        let mut cur_steps: Vec<CsePortStep> = Vec::new();
        let mut cur_has_state = false;
        for step in built_steps {
            let starts_fresh = step.reset_before;
            if !cur_steps.is_empty()
                && starts_fresh
                && (cur_has_state || step.has_step || cur_steps.len() >= CSE_BATCH_INDEP_PORTS)
            {
                chains.push(Self::from_steps(
                    live,
                    word_base,
                    width,
                    std::mem::take(&mut cur_steps),
                ));
                cur_has_state = false;
            }
            if step.has_step || !step.reset_before {
                cur_has_state = true;
            }
            cur_steps.push(step);
        }
        if !cur_steps.is_empty() {
            chains.push(Self::from_steps(live, word_base, width, cur_steps));
        }
        chains
    }

    fn extract_selectors_chunk(
        &self,
        packed: &[F128],
        row_start: usize,
        chunk_rows: usize,
        sel_slices: &mut [&mut [u64]],
    ) {
        if chunk_rows == 0 {
            return;
        }
        let n_words = chunk_rows.div_ceil(64);
        let full_words = chunk_rows / 64;
        let rem = chunk_rows % 64;
        for &p_idx in &self.always_selected_ports {
            let sg = &mut sel_slices[p_idx][..n_words];
            sg[..full_words].fill(!0u64);
            if rem > 0 {
                sg[full_words] = (1u64 << rem) - 1;
            }
        }
        for (sel_off, ports) in &self.sel_groups {
            let sel_base = self.word_base + *sel_off + row_start;
            let sel_slice = &packed[sel_base..sel_base + chunk_rows];
            for (wi, w64) in sel_slice.chunks(64).enumerate() {
                for &(p_idx, sel_v) in ports {
                    let mut mask = 0u64;
                    if sel_v < 64 {
                        for (b, w) in w64.iter().enumerate() {
                            mask |= ((w.lo >> sel_v) & 1) << b;
                        }
                    } else {
                        let sh = sel_v - 64;
                        for (b, w) in w64.iter().enumerate() {
                            mask |= ((w.hi >> sh) & 1) << b;
                        }
                    }
                    sel_slices[p_idx][wi] = mask;
                }
            }
        }
    }

    /// Evaluate dense tuple coordinates into `term_opts` (skipping any `None`
    /// entry in `term_opts`, which belongs to a sparse port handled separately).
    fn extract_tuples_dense_chunk(
        &self,
        packed: &[F128],
        row_start: usize,
        chunk_rows: usize,
        term_opts: &mut [Option<&mut [F128]>],
    ) {
        let width = self.width;
        if chunk_rows == 0 || term_opts.iter().all(Option::is_none) {
            return;
        }
        const L1_TILE: usize = 256;
        if width == 1 {
            let mut state = [F128::ZERO; L1_TILE];
            let mut off_r = 0usize;
            while off_r < chunk_rows {
                let n = (chunk_rows - off_r).min(L1_TILE);
                let base_row = row_start + off_r;
                for (p_idx, step) in self.steps.iter().enumerate() {
                    let Some(ts_slice) = term_opts[p_idx].as_deref_mut() else {
                        debug_assert!(!self.uses_state);
                        continue;
                    };
                    let out = &mut ts_slice[off_r..off_r + n];
                    let c0 = step.constants[0];
                    let tag0 = step.row_tags[0];
                    if step.reset_before && self.uses_state {
                        state[..n].fill(F128::ZERO);
                    }
                    if !self.uses_state || (step.reset_before && !step.has_step) {
                        match tag0 {
                            None => out.fill(c0),
                            Some(tag) => {
                                for (r, dst) in out.iter_mut().enumerate() {
                                    *dst = c0 + tag.value(base_row + r);
                                }
                            }
                        }
                        for wp in &step.words_w1 {
                            let col_base = self.word_base + wp.w_off + base_row;
                            let col = &packed[col_base..col_base + n];
                            let rs0 = wp.resid_shift_start as usize;
                            let rs1 = rs0 + wp.resid_shift_cnt as usize;
                            let rl0 = wp.resid_lut_start as usize;
                            let rl1 = rl0 + wp.resid_lut_cnt as usize;
                            let r_shifts = &step.shifts[rs0..rs1];
                            for (r, &w) in col.iter().enumerate() {
                                if (w.lo | w.hi) == 0 {
                                    continue;
                                }
                                let mut acc = out[r];
                                if !r_shifts.is_empty() {
                                    let wu = (w.lo as u128) | ((w.hi as u128) << 64);
                                    for &op in r_shifts {
                                        acc += apply_shift_op(wu, op);
                                    }
                                }
                                for s in rl0..rl1 {
                                    let bi = step.single_bytes[s];
                                    acc += step.single_luts[(s << 8) | byte_of_word(w, bi)];
                                }
                                out[r] = acc;
                            }
                        }
                    } else {
                        match tag0 {
                            None => out.fill(c0),
                            Some(tag) => {
                                for (r, dst) in out.iter_mut().enumerate() {
                                    *dst = c0 + tag.value(base_row + r);
                                }
                            }
                        }
                        for wp in &step.words_w1 {
                            let col_base = self.word_base + wp.w_off + base_row;
                            let col = &packed[col_base..col_base + n];
                            let ss0 = wp.step_shift_start as usize;
                            let ss1 = ss0 + wp.step_shift_cnt as usize;
                            let rs0 = wp.resid_shift_start as usize;
                            let rs1 = rs0 + wp.resid_shift_cnt as usize;
                            let b0 = wp.both_start as usize;
                            let b1 = b0 + wp.both_cnt as usize;
                            let sl0 = wp.step_lut_start as usize;
                            let sl1 = sl0 + wp.step_lut_cnt as usize;
                            let rl0 = wp.resid_lut_start as usize;
                            let rl1 = rl0 + wp.resid_lut_cnt as usize;
                            let s_shifts = &step.shifts[ss0..ss1];
                            let r_shifts = &step.shifts[rs0..rs1];
                            let has_s = !s_shifts.is_empty() || b0 < b1 || sl0 < sl1;
                            let has_r = !r_shifts.is_empty() || b0 < b1 || rl0 < rl1;
                            for (r, &w) in col.iter().enumerate() {
                                if (w.lo | w.hi) == 0 {
                                    continue;
                                }
                                let wu = (w.lo as u128) | ((w.hi as u128) << 64);
                                let mut s_acc = state[r];
                                let mut r_acc = out[r];
                                for &op in s_shifts {
                                    s_acc += apply_shift_op(wu, op);
                                }
                                for &op in r_shifts {
                                    r_acc += apply_shift_op(wu, op);
                                }
                                for b_idx in b0..b1 {
                                    let bi = step.both_bytes[b_idx];
                                    let [sv, rv] =
                                        step.pair_luts[(b_idx << 8) | byte_of_word(w, bi)];
                                    s_acc += sv;
                                    r_acc += rv;
                                }
                                for s in sl0..sl1 {
                                    let bi = step.single_bytes[s];
                                    s_acc += step.single_luts[(s << 8) | byte_of_word(w, bi)];
                                }
                                for s in rl0..rl1 {
                                    let bi = step.single_bytes[s];
                                    r_acc += step.single_luts[(s << 8) | byte_of_word(w, bi)];
                                }
                                if has_s {
                                    state[r] = s_acc;
                                }
                                if has_r {
                                    out[r] = r_acc;
                                }
                            }
                        }
                        for r in 0..n {
                            out[r] += state[r];
                        }
                    }
                }
                off_r += n;
            }
        } else {
            let mut state = vec![F128::ZERO; L1_TILE * width];
            let mut off_r = 0usize;
            while off_r < chunk_rows {
                let n = (chunk_rows - off_r).min(L1_TILE);
                let base_row = row_start + off_r;
                for (p_idx, step) in self.steps.iter().enumerate() {
                    let Some(ts_slice) = term_opts[p_idx].as_deref_mut() else {
                        debug_assert!(!self.uses_state);
                        continue;
                    };
                    let out = &mut ts_slice[off_r * width..(off_r + n) * width];
                    if step.reset_before && self.uses_state {
                        state[..n * width].fill(F128::ZERO);
                    }
                    for r in 0..n {
                        let j = base_row + r;
                        let dst = &mut out[r * width..(r + 1) * width];
                        for k in 0..width {
                            let mut v = step.constants[k];
                            if let Some(tag) = step.row_tags[k] {
                                v += tag.value(j);
                            }
                            dst[k] = v;
                        }
                    }
                    for wp in &step.words_wide {
                        let col_base = self.word_base + wp.w_off + base_row;
                        let col = &packed[col_base..col_base + n];
                        let s0 = wp.step_start as usize;
                        let s1 = (wp.step_start + wp.step_cnt) as usize;
                        let r0 = wp.resid_start as usize;
                        let r1 = (wp.resid_start + wp.resid_cnt) as usize;
                        for (r, &w) in col.iter().enumerate() {
                            if (w.lo | w.hi) == 0 {
                                continue;
                            }
                            if s0 < s1 {
                                let st = &mut state[r * width..(r + 1) * width];
                                for s in s0..s1 {
                                    let (k, bi) = step.wide_entries[s];
                                    st[k as usize] +=
                                        step.wide_luts[(s << 8) | byte_of_word(w, bi)];
                                }
                            }
                            if r0 < r1 {
                                let dst = &mut out[r * width..(r + 1) * width];
                                for s in r0..r1 {
                                    let (k, bi) = step.wide_entries[s];
                                    dst[k as usize] +=
                                        step.wide_luts[(s << 8) | byte_of_word(w, bi)];
                                }
                            }
                        }
                    }
                    if self.uses_state {
                        for i in 0..n * width {
                            out[i] += state[i];
                        }
                    }
                }
                off_r += n;
            }
        }
    }

    fn extract_chunk(
        &self,
        packed: &[F128],
        row_start: usize,
        port_slices: &mut [(&mut [u64], &mut [F128])],
    ) {
        let width = self.width;
        let chunk_rows = port_slices[0].1.len() / width;
        if chunk_rows == 0 {
            return;
        }
        let n_words = chunk_rows.div_ceil(64);
        let full_words = chunk_rows / 64;
        let rem = chunk_rows % 64;
        for &p_idx in &self.always_selected_ports {
            let sg = &mut port_slices[p_idx].0[..n_words];
            sg[..full_words].fill(!0u64);
            if rem > 0 {
                sg[full_words] = (1u64 << rem) - 1;
            }
        }
        for (sel_off, ports) in &self.sel_groups {
            let sel_base = self.word_base + *sel_off + row_start;
            let sel_slice = &packed[sel_base..sel_base + chunk_rows];
            for (wi, w64) in sel_slice.chunks(64).enumerate() {
                for &(p_idx, sel_v) in ports {
                    let mut mask = 0u64;
                    if sel_v < 64 {
                        for (b, w) in w64.iter().enumerate() {
                            mask |= ((w.lo >> sel_v) & 1) << b;
                        }
                    } else {
                        let sh = sel_v - 64;
                        for (b, w) in w64.iter().enumerate() {
                            mask |= ((w.hi >> sh) & 1) << b;
                        }
                    }
                    port_slices[p_idx].0[wi] = mask;
                }
            }
        }

        const L1_TILE: usize = 256;
        if width == 1 {
            let mut state = [F128::ZERO; L1_TILE];
            let mut off_r = 0usize;
            while off_r < chunk_rows {
                let n = (chunk_rows - off_r).min(L1_TILE);
                let base_row = row_start + off_r;
                for (p_idx, step) in self.steps.iter().enumerate() {
                    let out = &mut port_slices[p_idx].1[off_r..off_r + n];
                    let c0 = step.constants[0];
                    let tag0 = step.row_tags[0];
                    if step.reset_before && self.uses_state {
                        state[..n].fill(F128::ZERO);
                    }
                    if !self.uses_state || (step.reset_before && !step.has_step) {
                        match tag0 {
                            None => out.fill(c0),
                            Some(tag) => {
                                for (r, dst) in out.iter_mut().enumerate() {
                                    *dst = c0 + tag.value(base_row + r);
                                }
                            }
                        }
                        for wp in &step.words_w1 {
                            let col_base = self.word_base + wp.w_off + base_row;
                            let col = &packed[col_base..col_base + n];
                            let rs0 = wp.resid_shift_start as usize;
                            let rs1 = rs0 + wp.resid_shift_cnt as usize;
                            let rl0 = wp.resid_lut_start as usize;
                            let rl1 = rl0 + wp.resid_lut_cnt as usize;
                            let r_shifts = &step.shifts[rs0..rs1];
                            for (r, &w) in col.iter().enumerate() {
                                if (w.lo | w.hi) == 0 {
                                    continue;
                                }
                                let mut acc = out[r];
                                if !r_shifts.is_empty() {
                                    let wu = (w.lo as u128) | ((w.hi as u128) << 64);
                                    for &op in r_shifts {
                                        acc += apply_shift_op(wu, op);
                                    }
                                }
                                for s in rl0..rl1 {
                                    let bi = step.single_bytes[s];
                                    acc += step.single_luts[(s << 8) | byte_of_word(w, bi)];
                                }
                                out[r] = acc;
                            }
                        }
                    } else {
                        // Stateful CSE step: update `state[..n]` by `Step_t` and emit
                        // `out[r] = c0 + tag(r) + state[r] + Resid_t(r)`.
                        match tag0 {
                            None => out.fill(c0),
                            Some(tag) => {
                                for (r, dst) in out.iter_mut().enumerate() {
                                    *dst = c0 + tag.value(base_row + r);
                                }
                            }
                        }
                        for wp in &step.words_w1 {
                            let col_base = self.word_base + wp.w_off + base_row;
                            let col = &packed[col_base..col_base + n];
                            let ss0 = wp.step_shift_start as usize;
                            let ss1 = ss0 + wp.step_shift_cnt as usize;
                            let rs0 = wp.resid_shift_start as usize;
                            let rs1 = rs0 + wp.resid_shift_cnt as usize;
                            let b0 = wp.both_start as usize;
                            let b1 = b0 + wp.both_cnt as usize;
                            let sl0 = wp.step_lut_start as usize;
                            let sl1 = sl0 + wp.step_lut_cnt as usize;
                            let rl0 = wp.resid_lut_start as usize;
                            let rl1 = rl0 + wp.resid_lut_cnt as usize;
                            let s_shifts = &step.shifts[ss0..ss1];
                            let r_shifts = &step.shifts[rs0..rs1];
                            let has_s = !s_shifts.is_empty() || b0 < b1 || sl0 < sl1;
                            let has_r = !r_shifts.is_empty() || b0 < b1 || rl0 < rl1;
                            for (r, &w) in col.iter().enumerate() {
                                if (w.lo | w.hi) == 0 {
                                    continue;
                                }
                                let wu = (w.lo as u128) | ((w.hi as u128) << 64);
                                let mut s_acc = state[r];
                                let mut r_acc = out[r];
                                for &op in s_shifts {
                                    s_acc += apply_shift_op(wu, op);
                                }
                                for &op in r_shifts {
                                    r_acc += apply_shift_op(wu, op);
                                }
                                for b_idx in b0..b1 {
                                    let bi = step.both_bytes[b_idx];
                                    let [sv, rv] =
                                        step.pair_luts[(b_idx << 8) | byte_of_word(w, bi)];
                                    s_acc += sv;
                                    r_acc += rv;
                                }
                                for s in sl0..sl1 {
                                    let bi = step.single_bytes[s];
                                    s_acc += step.single_luts[(s << 8) | byte_of_word(w, bi)];
                                }
                                for s in rl0..rl1 {
                                    let bi = step.single_bytes[s];
                                    r_acc += step.single_luts[(s << 8) | byte_of_word(w, bi)];
                                }
                                if has_s {
                                    state[r] = s_acc;
                                }
                                if has_r {
                                    out[r] = r_acc;
                                }
                            }
                        }
                        for r in 0..n {
                            out[r] += state[r];
                        }
                    }
                }
                off_r += n;
            }
        } else {
            let mut state = vec![F128::ZERO; L1_TILE * width];
            let mut off_r = 0usize;
            while off_r < chunk_rows {
                let n = (chunk_rows - off_r).min(L1_TILE);
                let base_row = row_start + off_r;
                for (p_idx, step) in self.steps.iter().enumerate() {
                    let out = &mut port_slices[p_idx].1[off_r * width..(off_r + n) * width];
                    if step.reset_before && self.uses_state {
                        state[..n * width].fill(F128::ZERO);
                    }
                    for r in 0..n {
                        let j = base_row + r;
                        let dst = &mut out[r * width..(r + 1) * width];
                        for k in 0..width {
                            let mut v = step.constants[k];
                            if let Some(tag) = step.row_tags[k] {
                                v += tag.value(j);
                            }
                            dst[k] = v;
                        }
                    }
                    for wp in &step.words_wide {
                        let col_base = self.word_base + wp.w_off + base_row;
                        let col = &packed[col_base..col_base + n];
                        let s0 = wp.step_start as usize;
                        let s1 = (wp.step_start + wp.step_cnt) as usize;
                        let r0 = wp.resid_start as usize;
                        let r1 = (wp.resid_start + wp.resid_cnt) as usize;
                        for (r, &w) in col.iter().enumerate() {
                            if (w.lo | w.hi) == 0 {
                                continue;
                            }
                            if s0 < s1 {
                                let st = &mut state[r * width..(r + 1) * width];
                                for s in s0..s1 {
                                    let (k, bi) = step.wide_entries[s];
                                    st[k as usize] +=
                                        step.wide_luts[(s << 8) | byte_of_word(w, bi)];
                                }
                            }
                            if r0 < r1 {
                                let dst = &mut out[r * width..(r + 1) * width];
                                for s in r0..r1 {
                                    let (k, bi) = step.wide_entries[s];
                                    dst[k as usize] +=
                                        step.wide_luts[(s << 8) | byte_of_word(w, bi)];
                                }
                            }
                        }
                    }
                    if self.uses_state {
                        for i in 0..n * width {
                            out[i] += state[i];
                        }
                    }
                }
                off_r += n;
            }
        }
    }
}

/// Diagnostic (`FLOCK_BUS_ONES_STAT=1`): for product-tree layers `d = 0..=4`
/// above the leaves (layer `d` merges groups `g + j·G/2^d`), the share of
/// live entries that equal the implicit 1 (no selected row below them), and
/// the share of aligned `2^i`-row blocks that are all 1 (the entries that stay
/// 1 through `i` row folds of that layer's sum-check).
fn print_ones_stat(label: &str, ext: &ExtractedSide, rows: usize) {
    let groups = ext.lens.len();
    let sel_words = rows.div_ceil(64);
    let mut lens = ext.lens.clone();
    let mut sel: Vec<u64> = (0..groups * sel_words)
        .map(|i| {
            let (g, w) = (i / sel_words, i % sel_words);
            let live = ext.lens[g];
            let lo = w * 64;
            if lo >= live {
                0
            } else {
                let m = if live - lo >= 64 { !0u64 } else { (1u64 << (live - lo)) - 1 };
                ext.sel[i] & m
            }
        })
        .collect();
    for d in 0..=4 {
        let ng = lens.len();
        let live: usize = lens.iter().sum();
        let mut ones = 0usize;
        let mut blocks = [(0usize, 0usize); 7];
        for g in 0..ng {
            let l = lens[g];
            let sg = &sel[g * sel_words..(g + 1) * sel_words];
            for (w, &s) in sg.iter().enumerate().take(l.div_ceil(64)) {
                let n = (l - w * 64).min(64);
                let m = if n == 64 { !0u64 } else { (1u64 << n) - 1 };
                ones += (!s & m).count_ones() as usize;
                for (i, b) in blocks.iter_mut().enumerate().skip(1) {
                    let bs = 1usize << i;
                    let mut r = 0;
                    while r < n {
                        let span = bs.min(64);
                        let bm = if span == 64 { !0u64 } else { ((1u64 << span) - 1) << r };
                        if bs <= 64 {
                            b.1 += 1;
                            if s & bm == 0 {
                                b.0 += 1;
                            }
                        }
                        r += bs;
                    }
                }
            }
        }
        let pct = |a: usize, b: usize| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };
        let mut line = format!(
            "    [bus-ones {label}] layer d={d}: groups={ng} live={live} ones={:.1}%",
            pct(ones, live)
        );
        for (i, b) in blocks.iter().enumerate().skip(1) {
            line += &format!(" b{}={:.1}%", 1usize << i, pct(b.0, b.1));
        }
        eprintln!("{line}");
        if ng < 2 {
            break;
        }
        let gh = ng / 2;
        let next_lens: Vec<usize> = (0..gh).map(|g| lens[g].max(lens[g + gh])).collect();
        let mut next = vec![0u64; gh * sel_words];
        for g in 0..gh {
            for w in 0..sel_words {
                next[g * sel_words + w] = sel[g * sel_words + w] | sel[(g + gh) * sel_words + w];
            }
        }
        lens = next_lens;
        sel = next;
    }
}

fn extract_side(bus: &BitBus, dir: BusDirection, geo: &Geometry, packed: &[F128]) -> ExtractedSide {
    if crate::bus_cse_enabled() {
        extract_side_cse(bus, dir, geo, packed)
    } else {
        extract_side_per_port(bus, dir, geo, packed)
    }
}

fn extract_side_cse(
    bus: &BitBus,
    dir: BusDirection,
    geo: &Geometry,
    packed: &[F128],
) -> ExtractedSide {
    let prof = crate::bus_prof_enabled();
    let sel_first = crate::bus_sel_first_enabled();
    let t_start = prof.then(std::time::Instant::now);

    let groups = 1usize << geo.c;
    let rows = geo.rows;
    let width = bus.width;
    let mut by_slot: std::collections::BTreeMap<usize, Vec<(usize, &BitPort)>> =
        std::collections::BTreeMap::new();
    let mut total_ports = 0usize;
    for (p, port) in bus.ports.iter().enumerate().filter(|(_, p)| p.dir == dir) {
        total_ports += 1;
        by_slot.entry(port.ty).or_default().push((p, port));
    }
    let slot_vec: Vec<Vec<(usize, &BitPort)>> = by_slot.into_values().collect();
    let mut chains: Vec<CseChainPlan> = slot_vec
        .par_iter()
        .flat_map_iter(|slot_ports| CseChainPlan::build_for_slot(slot_ports, geo, width))
        .collect();
    let plan_ms = t_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
    let t_alloc = prof.then(std::time::Instant::now);

    let mut lens = vec![0usize; groups];
    for chain in &chains {
        for step in &chain.steps {
            lens[step.group] = chain.live;
        }
    }
    let total_live: usize = lens.iter().sum();
    let sel_words = rows.div_ceil(64);
    let mut sel = vec![0u64; groups * sel_words];

    if !sel_first {
        let mut offsets = Vec::with_capacity(groups);
        let mut cur_off = 0usize;
        for &len in &lens {
            offsets.push(cur_off * width);
            cur_off += len;
        }
        let mut terms = take_f128(total_live * width);
        let alloc_ms = t_alloc.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        let t_scan = prof.then(std::time::Instant::now);

        {
            let mut sel_group_opts: Vec<Option<&mut [u64]>> =
                sel.chunks_mut(sel_words).map(Some).collect();
            let mut term_group_opts: Vec<Option<&mut [F128]>> = Vec::with_capacity(groups);
            {
                let mut rest: &mut [F128] = &mut terms[..total_live * width];
                for &len in &lens {
                    let (head, tail) = rest.split_at_mut(len * width);
                    term_group_opts.push(Some(head));
                    rest = tail;
                }
            }

            let mut tasks: Vec<(&CseChainPlan, usize, Vec<(&mut [u64], &mut [F128])>)> = Vec::new();
            for chain in &chains {
                let live = chain.live;
                if live == 0 {
                    continue;
                }
                let n_chunks = live.div_ceil(CSE_CHUNK_ROWS);
                let live_words = live.div_ceil(64);
                let mut chunk_bundles: Vec<Vec<(&mut [u64], &mut [F128])>> = (0..n_chunks)
                    .map(|_| Vec::with_capacity(chain.steps.len()))
                    .collect();
                for step in &chain.steps {
                    let g = step.group;
                    let sg_full = sel_group_opts[g].take().expect("unique group per port");
                    let ts_full = term_group_opts[g].take().expect("unique group per port");
                    let mut sg_rest = &mut sg_full[..live_words];
                    let mut ts_rest = ts_full;
                    for bundle in &mut chunk_bundles {
                        let sw_take = sg_rest.len().min(CSE_CHUNK_WORDS);
                        let ts_take = ts_rest.len().min(CSE_CHUNK_ROWS * width);
                        let (sg_head, sg_tail) = sg_rest.split_at_mut(sw_take);
                        let (ts_head, ts_tail) = ts_rest.split_at_mut(ts_take);
                        bundle.push((sg_head, ts_head));
                        sg_rest = sg_tail;
                        ts_rest = ts_tail;
                    }
                }
                for (ci, bundle) in chunk_bundles.into_iter().enumerate() {
                    tasks.push((chain, ci * CSE_CHUNK_ROWS, bundle));
                }
            }

            tasks
                .into_par_iter()
                .for_each(|(chain, row_start, mut bundle)| {
                    chain.extract_chunk(packed, row_start, &mut bundle);
                });
        }
        let scan_ms = t_scan.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);

        if prof {
            let mut active_ports = 0usize;
            let mut sel_words_read = 0u64;
            let mut tuple_words_read = 0u64;
            let mut lut_lookups = 0u64;
            let mut lut_entries_total = 0u64;
            let mut max_luts_per_row = 0usize;
            let mut bucket_le4 = (0usize, 0u64);
            let mut bucket_5_32 = (0usize, 0u64);
            let mut bucket_gt32 = (0usize, 0u64);
            for chain in &chains {
                let live = chain.live as u64;
                if live == 0 {
                    continue;
                }
                sel_words_read += live * (chain.sel_groups.len() as u64);
                for step in &chain.steps {
                    active_ports += 1;
                    tuple_words_read += live * (step.word_count() as u64);
                    let e_cnt = step.lut_count_per_row();
                    let p_lookups = live * (e_cnt as u64);
                    lut_lookups += p_lookups;
                    lut_entries_total += step.lut_f128_entries() as u64;
                    max_luts_per_row = max_luts_per_row.max(e_cnt);
                    if e_cnt <= 4 {
                        bucket_le4.0 += 1;
                        bucket_le4.1 += p_lookups;
                    } else if e_cnt <= 32 {
                        bucket_5_32.0 += 1;
                        bucket_5_32.1 += p_lookups;
                    } else {
                        bucket_gt32.0 += 1;
                        bucket_gt32.1 += p_lookups;
                    }
                }
            }
            let selected_rows: u64 = sel
                .par_chunks(sel_words)
                .zip(lens.par_iter())
                .map(|(sg, &live)| {
                    sg[..live.div_ceil(64)]
                        .iter()
                        .map(|w| w.count_ones() as u64)
                        .sum::<u64>()
                })
                .sum();
            let words_read = sel_words_read + tuple_words_read;
            let sel_bytes_written = (sel.len() * size_of::<u64>()) as u64;
            let terms_bytes_written = (total_live * width * size_of::<F128>()) as u64;
            let bytes_written = sel_bytes_written + terms_bytes_written;
            let sel_pct = if total_live > 0 {
                100.0 * (selected_rows as f64) / (total_live as f64)
            } else {
                0.0
            };
            eprintln!(
                "    [bus-prof extract {dir:?}] ports={active_ports}/{total_ports} live_rows={total_live} \
                 selected_rows={selected_rows} ({sel_pct:.1}%) words_read={words_read} \
                 (sel={sel_words_read} tuple={tuple_words_read}, {:.1} MiB) lut_lookups={lut_lookups} \
                 (max_luts/row={max_luts_per_row}, lut_mem={:.1} MiB; <=4: {}p/{}lk, 5..32: {}p/{}lk, >32: {}p/{}lk) \
                 f128_muls=0 clmuls=0 bytes_written={bytes_written} \
                 (sel={:.1} MiB + terms={:.1} MiB) time={:.2} ms (plan={plan_ms:.2} alloc={alloc_ms:.2} scan={scan_ms:.2})",
                (words_read * 16) as f64 / (1024.0 * 1024.0),
                (lut_entries_total * 16) as f64 / (1024.0 * 1024.0),
                bucket_le4.0,
                bucket_le4.1,
                bucket_5_32.0,
                bucket_5_32.1,
                bucket_gt32.0,
                bucket_gt32.1,
                sel_bytes_written as f64 / (1024.0 * 1024.0),
                terms_bytes_written as f64 / (1024.0 * 1024.0),
                plan_ms + alloc_ms + scan_ms,
            );
        }

        return ExtractedSide {
            sel,
            lens,
            offsets,
            width,
            terms,
            sparse_steps: Vec::new(),
            word_ranks: Vec::new(),
        };
    }

    // Selector-first path (`FLOCK_BUS_SEL_FIRST=1`):
    // 1. Extract selector bitmaps first (sharing `sel_off` across sibling ports)
    //    and compute per-word prefix popcounts + exact selected-row counts.
    let mut word_ranks = vec![0u32; groups * sel_words];
    let alloc_sel_ms = t_alloc.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
    let t_scan = prof.then(std::time::Instant::now);

    {
        let mut sel_group_opts: Vec<Option<&mut [u64]>> =
            sel.chunks_mut(sel_words).map(Some).collect();
        let mut sel_tasks: Vec<(&CseChainPlan, usize, usize, Vec<&mut [u64]>)> = Vec::new();
        for chain in &chains {
            let live = chain.live;
            if live == 0 {
                continue;
            }
            let n_chunks = live.div_ceil(CSE_CHUNK_ROWS);
            let live_words = live.div_ceil(64);
            let mut chunk_bundles: Vec<Vec<&mut [u64]>> = (0..n_chunks)
                .map(|_| Vec::with_capacity(chain.steps.len()))
                .collect();
            for step in &chain.steps {
                let sg_full = sel_group_opts[step.group]
                    .take()
                    .expect("unique group per port");
                let mut sg_rest = &mut sg_full[..live_words];
                for bundle in &mut chunk_bundles {
                    let sw_take = sg_rest.len().min(CSE_CHUNK_WORDS);
                    let (sg_head, sg_tail) = sg_rest.split_at_mut(sw_take);
                    bundle.push(sg_head);
                    sg_rest = sg_tail;
                }
            }
            for (ci, bundle) in chunk_bundles.into_iter().enumerate() {
                let row_start = ci * CSE_CHUNK_ROWS;
                let chunk_rows = (live - row_start).min(CSE_CHUNK_ROWS);
                sel_tasks.push((chain, row_start, chunk_rows, bundle));
            }
        }
        sel_tasks
            .into_par_iter()
            .for_each(|(chain, row_start, chunk_rows, mut bundle)| {
                chain.extract_selectors_chunk(packed, row_start, chunk_rows, &mut bundle);
            });
    }

    let mut sel_counts = vec![0usize; groups];
    word_ranks
        .par_chunks_mut(sel_words)
        .zip(sel.par_chunks(sel_words))
        .zip(lens.par_iter())
        .zip(sel_counts.par_chunks_mut(1))
        .for_each(|(((wr, sg), &live), cnt_out)| {
            let nw = live.div_ceil(64);
            let mut acc = 0u32;
            for wi in 0..nw {
                wr[wi] = acc;
                let raw = sg[wi];
                let w_rows = (live - wi * 64).min(64);
                let sw = if w_rows == 64 {
                    raw
                } else {
                    raw & ((1u64 << w_rows) - 1)
                };
                acc += sw.count_ones();
            }
            cnt_out[0] = acc as usize;
        });

    // 2. Route stateless ports with measured density `< 1/3` (`sel_counts * 3 < live`,
    //    `live >= 64`) to selector-first compact extraction; keep stateful CSE
    //    chains (`TokenRow`) and denser ports on the L1-tiled dense CSE path.
    let mut is_sparse_group = vec![false; groups];
    for chain in &chains {
        if !chain.uses_state && chain.live >= 64 {
            for step in &chain.steps {
                if step.selector.is_some() && sel_counts[step.group] * 3 < chain.live {
                    is_sparse_group[step.group] = true;
                }
            }
        }
    }

    let t_alloc2 = prof.then(std::time::Instant::now);
    let mut offsets = Vec::with_capacity(groups);
    let mut total_term_rows = 0usize;
    for g in 0..groups {
        offsets.push(total_term_rows * width);
        total_term_rows += if is_sparse_group[g] {
            sel_counts[g]
        } else {
            lens[g]
        };
    }
    let mut terms = take_f128(total_term_rows * width);
    let alloc_ms =
        alloc_sel_ms + t_alloc2.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);

    {
        let mut term_group_opts: Vec<Option<&mut [F128]>> = Vec::with_capacity(groups);
        {
            let mut rest: &mut [F128] = &mut terms[..total_term_rows * width];
            for g in 0..groups {
                let elem_rows = if is_sparse_group[g] {
                    sel_counts[g]
                } else {
                    lens[g]
                };
                let (head, tail) = rest.split_at_mut(elem_rows * width);
                term_group_opts.push(Some(head));
                rest = tail;
            }
        }

        enum TupleTask<'a> {
            Dense {
                chain: &'a CseChainPlan,
                row_start: usize,
                chunk_rows: usize,
                term_opts: Vec<Option<&'a mut [F128]>>,
            },
            Sparse {
                word_base: usize,
                width: usize,
                step: &'a CsePortStep,
                row_start: usize,
                chunk_rows: usize,
                sg_chunk: &'a [u64],
                wr_chunk: &'a [u32],
                chunk_rank0: u32,
                ts_chunk: &'a mut [F128],
            },
        }

        let mut tuple_tasks: Vec<TupleTask<'_>> = Vec::new();
        for chain in &chains {
            let live = chain.live;
            if live == 0 {
                continue;
            }
            let n_chunks = live.div_ceil(CSE_CHUNK_ROWS);
            let has_any_dense = chain.steps.iter().any(|s| !is_sparse_group[s.group]);
            if has_any_dense {
                let mut chunk_bundles: Vec<Vec<Option<&mut [F128]>>> = (0..n_chunks)
                    .map(|_| Vec::with_capacity(chain.steps.len()))
                    .collect();
                for step in &chain.steps {
                    let g = step.group;
                    if is_sparse_group[g] {
                        for bundle in &mut chunk_bundles {
                            bundle.push(None);
                        }
                    } else {
                        let ts_full = term_group_opts[g].take().expect("unique group per port");
                        let mut ts_rest = ts_full;
                        for bundle in &mut chunk_bundles {
                            let ts_take = ts_rest.len().min(CSE_CHUNK_ROWS * width);
                            let (ts_head, ts_tail) = ts_rest.split_at_mut(ts_take);
                            bundle.push(Some(ts_head));
                            ts_rest = ts_tail;
                        }
                    }
                }
                for (ci, bundle) in chunk_bundles.into_iter().enumerate() {
                    let row_start = ci * CSE_CHUNK_ROWS;
                    let chunk_rows = (live - row_start).min(CSE_CHUNK_ROWS);
                    tuple_tasks.push(TupleTask::Dense {
                        chain,
                        row_start,
                        chunk_rows,
                        term_opts: bundle,
                    });
                }
            }

            for step in &chain.steps {
                let g = step.group;
                if !is_sparse_group[g] {
                    continue;
                }
                let total_sel_g = sel_counts[g];
                if total_sel_g == 0 {
                    continue;
                }
                let ts_full = term_group_opts[g].take().expect("unique sparse group");
                let sg_group = &sel[g * sel_words..g * sel_words + live.div_ceil(64)];
                let wr_group = &word_ranks[g * sel_words..g * sel_words + live.div_ceil(64)];
                let mut ts_rest = ts_full;
                for ci in 0..n_chunks {
                    let row_start = ci * CSE_CHUNK_ROWS;
                    let chunk_rows = (live - row_start).min(CSE_CHUNK_ROWS);
                    let w0 = ci * CSE_CHUNK_WORDS;
                    let w1 = (w0 + CSE_CHUNK_WORDS).min(sg_group.len());
                    let rank0 = wr_group[w0];
                    let rank1 = if w1 < wr_group.len() {
                        wr_group[w1]
                    } else {
                        total_sel_g as u32
                    };
                    let k_chunk = (rank1 - rank0) as usize;
                    let (ts_head, ts_tail) = ts_rest.split_at_mut(k_chunk * width);
                    ts_rest = ts_tail;
                    if k_chunk > 0 {
                        tuple_tasks.push(TupleTask::Sparse {
                            word_base: chain.word_base,
                            width,
                            step,
                            row_start,
                            chunk_rows,
                            sg_chunk: &sg_group[w0..w1],
                            wr_chunk: &wr_group[w0..w1],
                            chunk_rank0: rank0,
                            ts_chunk: ts_head,
                        });
                    }
                }
            }
        }

        tuple_tasks.into_par_iter().for_each(|task| match task {
            TupleTask::Dense {
                chain,
                row_start,
                chunk_rows,
                mut term_opts,
            } => {
                chain.extract_tuples_dense_chunk(packed, row_start, chunk_rows, &mut term_opts);
            }
            TupleTask::Sparse {
                word_base,
                width,
                step,
                row_start,
                chunk_rows,
                sg_chunk,
                wr_chunk,
                chunk_rank0,
                ts_chunk,
            } => {
                step.extract_sparse_chunk(
                    word_base,
                    width,
                    packed,
                    row_start,
                    chunk_rows,
                    sg_chunk,
                    wr_chunk,
                    chunk_rank0,
                    ts_chunk,
                );
            }
        });
    }
    let scan_ms = t_scan
        .map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3)
        .max(0.0);

    if prof {
        let mut active_ports = 0usize;
        let mut sparse_ports = 0usize;
        let mut sel_words_read = 0u64;
        let mut tuple_words_read = 0u64;
        let mut lut_lookups = 0u64;
        let mut lut_entries_total = 0u64;
        let mut max_luts_per_row = 0usize;
        let mut bucket_le4 = (0usize, 0u64);
        let mut bucket_5_32 = (0usize, 0u64);
        let mut bucket_gt32 = (0usize, 0u64);
        for chain in &chains {
            let live = chain.live as u64;
            if live == 0 {
                continue;
            }
            sel_words_read += live * (chain.sel_groups.len() as u64);
            for step in &chain.steps {
                active_ports += 1;
                let g = step.group;
                let eval_rows = if is_sparse_group[g] {
                    sparse_ports += 1;
                    sel_counts[g] as u64
                } else {
                    live
                };
                tuple_words_read += eval_rows * (step.word_count() as u64);
                let e_cnt = step.lut_count_per_row();
                let p_lookups = eval_rows * (e_cnt as u64);
                lut_lookups += p_lookups;
                lut_entries_total += step.lut_f128_entries() as u64;
                max_luts_per_row = max_luts_per_row.max(e_cnt);
                if e_cnt <= 4 {
                    bucket_le4.0 += 1;
                    bucket_le4.1 += p_lookups;
                } else if e_cnt <= 32 {
                    bucket_5_32.0 += 1;
                    bucket_5_32.1 += p_lookups;
                } else {
                    bucket_gt32.0 += 1;
                    bucket_gt32.1 += p_lookups;
                }
            }
        }
        let selected_rows: u64 = sel_counts.iter().map(|&c| c as u64).sum();
        let words_read = sel_words_read + tuple_words_read;
        let sel_bytes_written =
            (sel.len() * size_of::<u64>() + word_ranks.len() * size_of::<u32>()) as u64;
        let terms_bytes_written = (total_term_rows * width * size_of::<F128>()) as u64;
        let bytes_written = sel_bytes_written + terms_bytes_written;
        let sel_pct = if total_live > 0 {
            100.0 * (selected_rows as f64) / (total_live as f64)
        } else {
            0.0
        };
        eprintln!(
            "    [bus-prof extract {dir:?}] ports={active_ports}/{total_ports} (sparse={sparse_ports}) live_rows={total_live} \
             selected_rows={selected_rows} ({sel_pct:.1}%) words_read={words_read} \
             (sel={sel_words_read} tuple={tuple_words_read}, {:.1} MiB) lut_lookups={lut_lookups} \
             (max_luts/row={max_luts_per_row}, lut_mem={:.1} MiB; <=4: {}p/{}lk, 5..32: {}p/{}lk, >32: {}p/{}lk) \
             f128_muls=0 clmuls=0 bytes_written={bytes_written} \
             (sel={:.1} MiB + terms={:.1} MiB) time={:.2} ms (plan={plan_ms:.2} alloc={alloc_ms:.2} scan={scan_ms:.2})",
            (words_read * 16) as f64 / (1024.0 * 1024.0),
            (lut_entries_total * 16) as f64 / (1024.0 * 1024.0),
            bucket_le4.0,
            bucket_le4.1,
            bucket_5_32.0,
            bucket_5_32.1,
            bucket_gt32.0,
            bucket_gt32.1,
            sel_bytes_written as f64 / (1024.0 * 1024.0),
            terms_bytes_written as f64 / (1024.0 * 1024.0),
            plan_ms + alloc_ms + scan_ms,
        );
    }

    let mut sparse_steps: Vec<Option<(usize, CsePortStep)>> = (0..groups).map(|_| None).collect();
    for chain in &mut chains {
        let wb = chain.word_base;
        for step in std::mem::take(&mut chain.steps) {
            let g = step.group;
            if is_sparse_group[g] {
                sparse_steps[g] = Some((wb, step));
            }
        }
    }

    ExtractedSide {
        sel,
        lens,
        offsets,
        width,
        terms,
        sparse_steps,
        word_ranks,
    }
}

fn extract_side_per_port(
    bus: &BitBus,
    dir: BusDirection,
    geo: &Geometry,
    packed: &[F128],
) -> ExtractedSide {
    let prof = crate::bus_prof_enabled();
    let t_start = prof.then(std::time::Instant::now);

    let groups = 1usize << geo.c;
    let rows = geo.rows;
    let width = bus.width;
    let side_ports: Vec<(usize, &BitPort)> = bus
        .ports
        .iter()
        .enumerate()
        .filter(|(_, p)| p.dir == dir)
        .collect();
    let total_ports = side_ports.len();
    let built: Vec<(usize, PortExtractor)> = side_ports
        .into_par_iter()
        .map(|(p, port)| (geo.group[p], PortExtractor::new(port, p, geo)))
        .collect();
    let plan_ms = t_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
    let t_alloc = prof.then(std::time::Instant::now);

    let mut plans: Vec<Option<PortExtractor>> = (0..groups).map(|_| None).collect();
    for (g, plan) in built {
        plans[g] = Some(plan);
    }
    let lens: Vec<usize> = plans
        .iter()
        .map(|p| p.as_ref().map_or(0, |p| p.live))
        .collect();
    let mut offsets = Vec::with_capacity(groups);
    let mut total_live = 0usize;
    for &len in &lens {
        offsets.push(total_live * width);
        total_live += len;
    }
    let sel_words = rows.div_ceil(64);
    let mut sel = vec![0u64; groups * sel_words];
    let mut terms = take_f128(total_live * width);
    let alloc_ms = t_alloc.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
    let t_scan = prof.then(std::time::Instant::now);

    let mut term_slices: Vec<&mut [F128]> = Vec::with_capacity(groups);
    {
        let mut rest: &mut [F128] = &mut terms[..total_live * width];
        for &len in &lens {
            let (head, tail) = rest.split_at_mut(len * width);
            term_slices.push(head);
            rest = tail;
        }
    }

    sel.par_chunks_mut(sel_words)
        .zip(term_slices.into_par_iter())
        .zip(plans.par_iter())
        .for_each(|((sg, ts), plan)| {
            let Some(plan) = plan else { return };
            let live = plan.live;
            if live == 0 {
                return;
            }
            let live_words = live.div_ceil(64);
            if live > COMBINED_CH_ROWS {
                sg[..live_words]
                    .par_chunks_mut(COMBINED_CH_WORDS)
                    .zip(ts.par_chunks_mut(COMBINED_CH_ROWS * width))
                    .enumerate()
                    .for_each(|(ci, (sg_c, ts_c))| {
                        plan.extract_chunk(packed, ci * COMBINED_CH_ROWS, sg_c, ts_c);
                    });
            } else {
                plan.extract_chunk(packed, 0, &mut sg[..live_words], ts);
            }
        });
    let scan_ms = t_scan.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);

    if prof {
        let mut active_ports = 0usize;
        let mut sel_words_read = 0u64;
        let mut tuple_words_read = 0u64;
        let mut lut_lookups = 0u64;
        let mut lut_entries_total = 0u64;
        let mut max_luts_per_row = 0usize;
        let mut bucket_le4 = (0usize, 0u64);
        let mut bucket_5_32 = (0usize, 0u64);
        let mut bucket_gt32 = (0usize, 0u64);
        for plan in plans.iter().flatten() {
            let live = plan.live as u64;
            if live == 0 {
                continue;
            }
            active_ports += 1;
            if plan.selector.is_some() {
                sel_words_read += live;
            }
            tuple_words_read += live * (plan.words.len() as u64);
            let e_cnt = plan.entries.len();
            let p_lookups = live * (e_cnt as u64);
            lut_lookups += p_lookups;
            lut_entries_total += plan.luts.len() as u64;
            max_luts_per_row = max_luts_per_row.max(e_cnt);
            if e_cnt <= 4 {
                bucket_le4.0 += 1;
                bucket_le4.1 += p_lookups;
            } else if e_cnt <= 32 {
                bucket_5_32.0 += 1;
                bucket_5_32.1 += p_lookups;
            } else {
                bucket_gt32.0 += 1;
                bucket_gt32.1 += p_lookups;
            }
        }
        let selected_rows: u64 = sel
            .par_chunks(sel_words)
            .zip(lens.par_iter())
            .map(|(sg, &live)| {
                sg[..live.div_ceil(64)]
                    .iter()
                    .map(|w| w.count_ones() as u64)
                    .sum::<u64>()
            })
            .sum();
        let words_read = sel_words_read + tuple_words_read;
        let sel_bytes_written = (sel.len() * size_of::<u64>()) as u64;
        let terms_bytes_written = (total_live * width * size_of::<F128>()) as u64;
        let bytes_written = sel_bytes_written + terms_bytes_written;
        let sel_pct = if total_live > 0 {
            100.0 * (selected_rows as f64) / (total_live as f64)
        } else {
            0.0
        };
        // `extract_side` evaluates challenge-independent bit linear combinations via
        // precomputed 256-entry `F128` XOR lookup tables (`0` field muls / `0` CLMULs).
        let f128_muls = 0u64;
        let clmuls = 0u64;
        eprintln!(
            "    [bus-prof extract {dir:?}] ports={active_ports}/{total_ports} live_rows={total_live} \
             selected_rows={selected_rows} ({sel_pct:.1}%) words_read={words_read} \
             (sel={sel_words_read} tuple={tuple_words_read}, {:.1} MiB) lut_lookups={lut_lookups} \
             (max_luts/row={max_luts_per_row}, lut_mem={:.1} MiB; <=4: {}p/{}lk, 5..32: {}p/{}lk, >32: {}p/{}lk) \
             f128_muls={f128_muls} clmuls={clmuls} bytes_written={bytes_written} \
             (sel={:.1} MiB + terms={:.1} MiB) time={:.2} ms (plan={plan_ms:.2} alloc={alloc_ms:.2} scan={scan_ms:.2})",
            (words_read * 16) as f64 / (1024.0 * 1024.0),
            (lut_entries_total * 16) as f64 / (1024.0 * 1024.0),
            bucket_le4.0,
            bucket_le4.1,
            bucket_5_32.0,
            bucket_5_32.1,
            bucket_gt32.0,
            bucket_gt32.1,
            sel_bytes_written as f64 / (1024.0 * 1024.0),
            terms_bytes_written as f64 / (1024.0 * 1024.0),
            plan_ms + alloc_ms + scan_ms,
        );
    }

    ExtractedSide {
        sel,
        lens,
        offsets,
        width,
        terms,
        sparse_steps: Vec::new(),
        word_ranks: Vec::new(),
    }
}

/// Selected rows of a 64-row word from which the dense width-1 leaf fill
/// multiplies the whole word with the vector multiplier.
const LEAF_VEC_MIN_SELECTED: u32 = 16;

/// Fill `[out0, out1]` for `len` rows starting at `row_start` from pre-extracted
/// `(sel, terms)`, skipping unselected 64-row words in O(1) without touching
/// `terms` or performing field multiplications.
#[inline]
#[allow(clippy::too_many_arguments)]
fn fill_extracted_leaf_tile(
    ext: &ExtractedSide,
    sel_words: usize,
    ch0: &Challenges,
    ch1: &Challenges,
    group: usize,
    row_start: usize,
    out0: &mut [F128],
    out1: &mut [F128],
) {
    let len = out0.len();
    debug_assert_eq!(out1.len(), len);
    debug_assert!(row_start + len <= ext.lens[group]);
    if len == 0 {
        return;
    }
    let sg = &ext.sel[group * sel_words..(group + 1) * sel_words];
    let width = ext.width;
    let is_sparse = ext
        .sparse_steps
        .get(group)
        .is_some_and(Option::is_some);

    if is_sparse {
        let wr = &ext.word_ranks[group * sel_words..(group + 1) * sel_words];
        let ts_group = &ext.terms[ext.offsets[group]..];
        if row_start.is_multiple_of(64) {
            let first_w = row_start / 64;
            let n_words = len.div_ceil(64);
            let mut rank = wr[first_w] as usize;
            if width == 1 {
                let (b0, g0) = (ch0.beta, ch0.gamma[0]);
                let (b1, g1) = (ch1.beta, ch1.gamma[0]);
                for wi in 0..n_words {
                    let off = wi * 64;
                    let w_rows = (len - off).min(64);
                    let raw_sw = sg[first_w + wi];
                    let sw = if w_rows == 64 {
                        raw_sw
                    } else {
                        raw_sw & ((1u64 << w_rows) - 1)
                    };
                    let o0 = &mut out0[off..off + w_rows];
                    let o1 = &mut out1[off..off + w_rows];
                    o0.fill(F128::ONE);
                    o1.fill(F128::ONE);
                    let mut bits = sw;
                    while bits != 0 {
                        let r = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let tv = ts_group[rank];
                        rank += 1;
                        o0[r] = b0 + g0 * tv;
                        o1[r] = b1 + g1 * tv;
                    }
                }
            } else {
                for wi in 0..n_words {
                    let off = wi * 64;
                    let w_rows = (len - off).min(64);
                    let raw_sw = sg[first_w + wi];
                    let sw = if w_rows == 64 {
                        raw_sw
                    } else {
                        raw_sw & ((1u64 << w_rows) - 1)
                    };
                    let o0 = &mut out0[off..off + w_rows];
                    let o1 = &mut out1[off..off + w_rows];
                    o0.fill(F128::ONE);
                    o1.fill(F128::ONE);
                    let mut bits = sw;
                    while bits != 0 {
                        let r = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let t_row = &ts_group[rank * width..(rank + 1) * width];
                        rank += 1;
                        let mut v0 = ch0.beta;
                        let mut v1 = ch1.beta;
                        for k in 0..width {
                            v0 += ch0.gamma[k] * t_row[k];
                            v1 += ch1.gamma[k] * t_row[k];
                        }
                        o0[r] = v0;
                        o1[r] = v1;
                    }
                }
            }
        } else {
            for r in 0..len {
                let j = row_start + r;
                let wi = j / 64;
                let bi = j % 64;
                let sw = sg[wi];
                if ((sw >> bi) & 1) == 0 {
                    out0[r] = F128::ONE;
                    out1[r] = F128::ONE;
                } else {
                    let rank = wr[wi] as usize + (sw & ((1u64 << bi) - 1)).count_ones() as usize;
                    let t_row = &ts_group[rank * width..(rank + 1) * width];
                    let mut v0 = ch0.beta;
                    let mut v1 = ch1.beta;
                    for k in 0..width {
                        v0 += ch0.gamma[k] * t_row[k];
                        v1 += ch1.gamma[k] * t_row[k];
                    }
                    out0[r] = v0;
                    out1[r] = v1;
                }
            }
        }
        return;
    }

    let ts_base = ext.offsets[group] + row_start * width;
    let ts = &ext.terms[ts_base..ts_base + len * width];

    if row_start.is_multiple_of(64) {
        let first_w = row_start / 64;
        let n_words = len.div_ceil(64);
        if width == 1 {
            let (b0, g0) = (ch0.beta, ch0.gamma[0]);
            let (b1, g1) = (ch1.beta, ch1.gamma[0]);
            let vec_min = if crate::bus_leaf_vec_enabled() { LEAF_VEC_MIN_SELECTED } else { u32::MAX };
            let mut gamma_lanes: Option<[[F128; 64]; 2]> = None;
            for wi in 0..n_words {
                let off = wi * 64;
                let w_rows = (len - off).min(64);
                let raw_sw = sg[first_w + wi];
                let sw = if w_rows == 64 {
                    raw_sw
                } else {
                    raw_sw & ((1u64 << w_rows) - 1)
                };
                let o0 = &mut out0[off..off + w_rows];
                let o1 = &mut out1[off..off + w_rows];
                if sw == 0 {
                    o0.fill(F128::ONE);
                    o1.fill(F128::ONE);
                } else if sw.count_ones() >= vec_min {
                    // Many selected rows: every row's `β + γ·t` with the
                    // vector multiplier, then the unselected rows set to 1.
                    // Broadcast the coefficients once per tile, on first use.
                    if gamma_lanes.is_none() {
                        gamma_lanes = Some([[g0; 64], [g1; 64]]);
                    }
                    let lanes = gamma_lanes.as_ref().expect("set above");
                    let t_s = &ts[off..off + w_rows];
                    mul_elementwise(&lanes[0][..w_rows], t_s, o0);
                    mul_elementwise(&lanes[1][..w_rows], t_s, o1);
                    for (v0, v1) in o0.iter_mut().zip(o1.iter_mut()) {
                        *v0 += b0;
                        *v1 += b1;
                    }
                    let mut unsel = !sw & if w_rows == 64 { !0u64 } else { (1u64 << w_rows) - 1 };
                    while unsel != 0 {
                        let r = unsel.trailing_zeros() as usize;
                        unsel &= unsel - 1;
                        o0[r] = F128::ONE;
                        o1[r] = F128::ONE;
                    }
                } else if w_rows == 64 && sw == !0u64 {
                    let t_s = &ts[off..off + 64];
                    for r in 0..64 {
                        let tv = t_s[r];
                        o0[r] = b0 + g0 * tv;
                        o1[r] = b1 + g1 * tv;
                    }
                } else {
                    o0.fill(F128::ONE);
                    o1.fill(F128::ONE);
                    let t_s = &ts[off..off + w_rows];
                    let mut bits = sw;
                    while bits != 0 {
                        let r = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let tv = t_s[r];
                        o0[r] = b0 + g0 * tv;
                        o1[r] = b1 + g1 * tv;
                    }
                }
            }
        } else {
            for wi in 0..n_words {
                let off = wi * 64;
                let w_rows = (len - off).min(64);
                let raw_sw = sg[first_w + wi];
                let sw = if w_rows == 64 {
                    raw_sw
                } else {
                    raw_sw & ((1u64 << w_rows) - 1)
                };
                let o0 = &mut out0[off..off + w_rows];
                let o1 = &mut out1[off..off + w_rows];
                o0.fill(F128::ONE);
                o1.fill(F128::ONE);
                let mut bits = sw;
                while bits != 0 {
                    let r = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let t_row = &ts[(off + r) * width..(off + r + 1) * width];
                    let mut v0 = ch0.beta;
                    let mut v1 = ch1.beta;
                    for k in 0..width {
                        v0 += ch0.gamma[k] * t_row[k];
                        v1 += ch1.gamma[k] * t_row[k];
                    }
                    o0[r] = v0;
                    o1[r] = v1;
                }
            }
        }
    } else {
        for r in 0..len {
            let j = row_start + r;
            let on = (sg[j / 64] >> (j % 64)) & 1;
            if on == 0 {
                out0[r] = F128::ONE;
                out1[r] = F128::ONE;
            } else {
                let t_row = &ts[r * width..(r + 1) * width];
                let mut v0 = ch0.beta;
                let mut v1 = ch1.beta;
                for k in 0..width {
                    v0 += ch0.gamma[k] * t_row[k];
                    v1 += ch1.gamma[k] * t_row[k];
                }
                out0[r] = v0;
                out1[r] = v1;
            }
        }
    }
}

/// [`DualLeafProvider`] backed by single-pass [`ExtractedSide`] tables: builds
/// `layer_1` and streams the final GKR layer's Round-0 message and Round-0 fold
/// in 256-row stack tiles without allocating `4 × 2^mu` `ProductLeaves` buffers
/// and without re-reading witness columns or byte lookup tables.
struct ExtractedDualLeaves<'a> {
    ext_l: &'a ExtractedSide,
    ext_r: &'a ExtractedSide,
    rows: usize,
    sel_words: usize,
    ch0: &'a Challenges,
    ch1: &'a Challenges,
}

impl<'a> ExtractedDualLeaves<'a> {
    fn new(
        ext_l: &'a ExtractedSide,
        ext_r: &'a ExtractedSide,
        geo: &Geometry,
        ch0: &'a Challenges,
        ch1: &'a Challenges,
    ) -> Self {
        Self {
            ext_l,
            ext_r,
            rows: geo.rows,
            sel_words: geo.rows.div_ceil(64),
            ch0,
            ch1,
        }
    }
}

impl DualLeafProvider for ExtractedDualLeaves<'_> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn lens_l(&self) -> &[usize] {
        &self.ext_l.lens
    }

    fn lens_r(&self) -> &[usize] {
        &self.ext_r.lens
    }

    fn fill_lhs_tile(&self, group: usize, row_start: usize, out0: &mut [F128], out1: &mut [F128]) {
        fill_extracted_leaf_tile(
            self.ext_l,
            self.sel_words,
            self.ch0,
            self.ch1,
            group,
            row_start,
            out0,
            out1,
        );
    }

    fn fill_rhs_tile(&self, group: usize, row_start: usize, out0: &mut [F128], out1: &mut [F128]) {
        fill_extracted_leaf_tile(
            self.ext_r,
            self.sel_words,
            self.ch0,
            self.ch1,
            group,
            row_start,
            out0,
            out1,
        );
    }

    fn stream_read_bytes(&self) -> u64 {
        let side_bytes = |ext: &ExtractedSide| -> u64 {
            let mut sel_b = 0u64;
            let mut terms_b = 0u64;
            for (g, &live) in ext.lens.iter().enumerate() {
                if live == 0 {
                    continue;
                }
                let nw = live.div_ceil(64);
                sel_b += (nw * size_of::<u64>()) as u64;
                let sg = &ext.sel[g * self.sel_words..g * self.sel_words + nw];
                let is_sparse = ext.sparse_steps.get(g).is_some_and(Option::is_some);
                for (wi, &sw) in sg.iter().enumerate() {
                    if sw != 0 {
                        let w_rows = (live - wi * 64).min(64);
                        let sw_m = if w_rows == 64 {
                            sw
                        } else {
                            sw & ((1u64 << w_rows) - 1)
                        };
                        let rows_read = if is_sparse {
                            sw_m.count_ones() as usize
                        } else {
                            w_rows
                        };
                        terms_b += (rows_read * ext.width * size_of::<F128>()) as u64;
                    }
                }
            }
            sel_b + terms_b
        };
        side_bytes(self.ext_l) + side_bytes(self.ext_r)
    }
}

fn build_leaves_dual_from_extracted(
    ext: &ExtractedSide,
    geo: &Geometry,
    ch0: &Challenges,
    ch1: &Challenges,
) -> (ProductLeaves, ProductLeaves) {
    let groups = 1usize << geo.c;
    let rows = geo.rows;
    let sel_words = rows.div_ceil(64);
    let mut leaf0 = take_f128(groups * rows);
    let mut leaf1 = take_f128(groups * rows);

    leaf0[..groups * rows]
        .par_chunks_mut(rows)
        .zip(leaf1[..groups * rows].par_chunks_mut(rows))
        .enumerate()
        .for_each(|(g, (lg0, lg1))| {
            let live = ext.lens[g];
            if live == 0 {
                return;
            }
            if live > COMBINED_CH_ROWS {
                lg0[..live]
                    .par_chunks_mut(COMBINED_CH_ROWS)
                    .zip(lg1[..live].par_chunks_mut(COMBINED_CH_ROWS))
                    .enumerate()
                    .for_each(|(ci, (l0_c, l1_c))| {
                        fill_extracted_leaf_tile(
                            ext,
                            sel_words,
                            ch0,
                            ch1,
                            g,
                            ci * COMBINED_CH_ROWS,
                            l0_c,
                            l1_c,
                        );
                    });
            } else {
                fill_extracted_leaf_tile(
                    ext,
                    sel_words,
                    ch0,
                    ch1,
                    g,
                    0,
                    &mut lg0[..live],
                    &mut lg1[..live],
                );
            }
        });

    (
        ProductLeaves {
            buf: leaf0,
            lens: ext.lens.clone(),
            rows,
        },
        ProductLeaves {
            buf: leaf1,
            lens: ext.lens.clone(),
            rows,
        },
    )
}

/// Single-fingerprint counterpart of [`fill_extracted_leaf_tile`]: rows
/// `row_start..row_start + out.len()` of group `group`'s leaves `1 + S·P`,
/// i.e. `β + Σ_k γ_k·t_k` on selected rows and `1` elsewhere.
fn fill_extracted_leaf_tile_single(
    ext: &ExtractedSide,
    sel_words: usize,
    ch: &Challenges,
    group: usize,
    row_start: usize,
    out: &mut [F128],
) {
    let len = out.len();
    debug_assert!(row_start + len <= ext.lens[group]);
    if len == 0 {
        return;
    }
    let width = ext.width;
    let ts = &ext.terms[ext.offsets[group]..];
    if width == 1 {
        let (b, g) = (ch.beta, ch.gamma[0]);
        fill_extracted_leaf_rows(ext, sel_words, group, row_start, out, |i| b + g * ts[i]);
    } else {
        fill_extracted_leaf_rows(ext, sel_words, group, row_start, out, |i| {
            let t_row = &ts[i * width..(i + 1) * width];
            let mut v = ch.beta;
            for k in 0..width {
                v += ch.gamma[k] * t_row[k];
            }
            v
        });
    }
}

/// Row walk of [`fill_extracted_leaf_tile_single`]: `leaf(i)` evaluates the
/// tuple stored at index `i` of the group's extracted terms, which is the row
/// itself for a dense group and the selected row's rank for a sparse one.
#[inline(always)]
fn fill_extracted_leaf_rows(
    ext: &ExtractedSide,
    sel_words: usize,
    group: usize,
    row_start: usize,
    out: &mut [F128],
    leaf: impl Fn(usize) -> F128,
) {
    let len = out.len();
    let sg = &ext.sel[group * sel_words..(group + 1) * sel_words];
    let sparse = ext.sparse_steps.get(group).is_some_and(Option::is_some);
    let wr: &[u32] = if sparse {
        &ext.word_ranks[group * sel_words..(group + 1) * sel_words]
    } else {
        &[]
    };
    if row_start.is_multiple_of(64) {
        let first_w = row_start / 64;
        let mut rank = if sparse { wr[first_w] as usize } else { 0 };
        for wi in 0..len.div_ceil(64) {
            let off = wi * 64;
            let w_rows = (len - off).min(64);
            let raw_sw = sg[first_w + wi];
            let sw = if w_rows == 64 {
                raw_sw
            } else {
                raw_sw & ((1u64 << w_rows) - 1)
            };
            let o = &mut out[off..off + w_rows];
            let base = row_start + off;
            if !sparse && sw == !0u64 {
                for (r, dst) in o.iter_mut().enumerate() {
                    *dst = leaf(base + r);
                }
                continue;
            }
            o.fill(F128::ONE);
            let mut bits = sw;
            while bits != 0 {
                let r = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                o[r] = if sparse {
                    rank += 1;
                    leaf(rank - 1)
                } else {
                    leaf(base + r)
                };
            }
        }
    } else {
        for (r, dst) in out.iter_mut().enumerate() {
            let j = row_start + r;
            let (wi, bi) = (j / 64, j % 64);
            let sw = sg[wi];
            *dst = if (sw >> bi) & 1 == 0 {
                F128::ONE
            } else if sparse {
                leaf(wr[wi] as usize + (sw & ((1u64 << bi) - 1)).count_ones() as usize)
            } else {
                leaf(j)
            };
        }
    }
}

/// One side's single-fingerprint grand-product leaves `1 + S·P` from its
/// extracted tables, without re-reading `packed`.
fn build_leaves_from_extracted(ext: &ExtractedSide, geo: &Geometry, ch: &Challenges) -> ProductLeaves {
    let groups = 1usize << geo.c;
    let rows = geo.rows;
    let sel_words = rows.div_ceil(64);
    let mut leaf = take_f128(groups * rows);
    leaf[..groups * rows]
        .par_chunks_mut(rows)
        .enumerate()
        .for_each(|(g, lg)| {
            let live = ext.lens[g];
            if live == 0 {
                return;
            }
            if live > COMBINED_CH_ROWS {
                lg[..live]
                    .par_chunks_mut(COMBINED_CH_ROWS)
                    .enumerate()
                    .for_each(|(ci, l_c)| {
                        fill_extracted_leaf_tile_single(ext, sel_words, ch, g, ci * COMBINED_CH_ROWS, l_c);
                    });
            } else {
                fill_extracted_leaf_tile_single(ext, sel_words, ch, g, 0, &mut lg[..live]);
            }
        });
    ProductLeaves {
        buf: leaf,
        lens: ext.lens.clone(),
        rows,
    }
}

fn build_combined_tabs_from_extracted(
    ext: ExtractedSide,
    geo: &Geometry,
    ch0: &Challenges,
    ch1: &Challenges,
    [w0, w1]: [F128; 2],
    packed: &[F128],
) -> SideTables {
    let groups = 1usize << geo.c;
    let rows = geo.rows;
    let sel_words = rows.div_ceil(64);
    let width = ext.width;
    let stat = w0 * (ch0.beta + F128::ONE) + w1 * (ch1.beta + F128::ONE);
    let g_comb: Vec<F128> = (0..width)
        .map(|k| w0 * ch0.gamma[k] + w1 * ch1.gamma[k])
        .collect();

    // Width-1 dense tables (every live row's coordinate stored, in group
    // order): map the coordinates to fingerprints in place, giving a compact
    // `p` without a fresh grid-sized buffer and its page faults.
    if crate::bus_p_inplace_enabled()
        && width == 1
        && geo.nu >= 2
        && ext.sparse_steps.iter().all(Option::is_none)
    {
        let total: usize = ext.lens.iter().sum();
        let g0 = g_comb[0];
        let mut p = ext.terms;
        p[..total].par_chunks_mut(COMBINED_CH_ROWS).for_each(|c| {
            for v in c {
                *v = stat + g0 * *v;
            }
        });
        return SideTables {
            sel: ext.sel,
            s: Vec::new(),
            p,
            p_off: Some(ext.offsets),
            lens: ext.lens,
        };
    }

    let mut p = take_gvec_buf_for_lens(rows, &ext.lens);
    p[..groups * rows]
        .par_chunks_mut(rows)
        .enumerate()
        .for_each(|(g, pg)| {
            let live = ext.lens[g];
            if live == 0 {
                return;
            }
            if let Some(Some((word_base, step))) = ext.sparse_steps.get(g) {
                let sg_group = &ext.sel[g * sel_words..g * sel_words + live.div_ceil(64)];
                let wr_group = &ext.word_ranks[g * sel_words..g * sel_words + live.div_ceil(64)];
                let ts_group = &ext.terms[ext.offsets[g]..];
                if live > COMBINED_CH_ROWS {
                    pg[..live]
                        .par_chunks_mut(COMBINED_CH_ROWS)
                        .zip(sg_group.par_chunks(COMBINED_CH_WORDS))
                        .zip(wr_group.par_chunks(COMBINED_CH_WORDS))
                        .enumerate()
                        .for_each(|(ci, ((pg_c, sg_c), wr_c))| {
                            step.fill_combined_from_sparse_chunk(
                                *word_base,
                                width,
                                packed,
                                ci * COMBINED_CH_ROWS,
                                sg_c,
                                wr_c,
                                ts_group,
                                stat,
                                &g_comb,
                                pg_c,
                            );
                        });
                } else {
                    step.fill_combined_from_sparse_chunk(
                        *word_base,
                        width,
                        packed,
                        0,
                        sg_group,
                        wr_group,
                        ts_group,
                        stat,
                        &g_comb,
                        &mut pg[..live],
                    );
                }
                return;
            }
            let base = ext.offsets[g];
            let ts = &ext.terms[base..base + live * width];
            let fill = |pg_c: &mut [F128], ts_c: &[F128]| {
                if width == 1 {
                    let g0 = g_comb[0];
                    for (dst, &tv) in pg_c.iter_mut().zip(ts_c) {
                        *dst = stat + g0 * tv;
                    }
                } else {
                    for (r, dst) in pg_c.iter_mut().enumerate() {
                        let t_row = &ts_c[r * width..(r + 1) * width];
                        let mut acc = stat;
                        for k in 0..width {
                            acc += g_comb[k] * t_row[k];
                        }
                        *dst = acc;
                    }
                }
            };
            if live > COMBINED_CH_ROWS {
                pg[..live]
                    .par_chunks_mut(COMBINED_CH_ROWS)
                    .zip(ts.par_chunks(COMBINED_CH_ROWS * width))
                    .for_each(|(pg_c, ts_c)| fill(pg_c, ts_c));
            } else {
                fill(&mut pg[..live], ts);
            }
        });

    give_f128(ext.terms);
    SideTables {
        sel: ext.sel,
        s: Vec::new(),
        p,
        p_off: None,
        lens: ext.lens,
    }
}

/// Dual-fingerprint leaf evaluator for one port: checks the selector bit first
/// so unselected rows emit `(1, 1)` without touching tuple word columns, and
/// reads each active word column once for both `(ch0, ch1)` via paired
/// `[F128; 2]` byte lookup tables in one flat allocation.
struct DualLeafPortPlan {
    live: usize,
    word_base: usize,
    selector: Option<(usize, u32)>,
    leaf_stat0: F128,
    leaf_stat1: F128,
    tags: Vec<(F128, F128, RowTag)>,
    words: Vec<(usize, u16, u16)>,
    byte_indices: Vec<u8>,
    luts: Vec<[F128; 2]>,
}

impl DualLeafPortPlan {
    fn new(port: &BitPort, p: usize, geo: &Geometry, ch0: &Challenges, ch1: &Challenges) -> Self {
        let mut leaf_stat0 = ch0.beta;
        let mut leaf_stat1 = ch1.beta;
        let mut tags = Vec::new();
        let mut raw_words: Vec<(usize, [F128; WORD], [F128; WORD])> = Vec::new();
        for ((term, &g0), &g1) in port.terms.iter().zip(&ch0.gamma).zip(&ch1.gamma) {
            leaf_stat0 += g0 * term.constant;
            leaf_stat1 += g1 * term.constant;
            if let Some(tag) = term.row {
                tags.push((g0, g1, tag));
            }
            for &(b, a) in &term.bits {
                let (col, v) = (b as usize / WORD, b as usize % WORD);
                let off = col << geo.nu;
                let at = match raw_words.iter().position(|w| w.0 == off) {
                    Some(i) => i,
                    None => {
                        raw_words.push((off, [F128::ZERO; WORD], [F128::ZERO; WORD]));
                        raw_words.len() - 1
                    }
                };
                raw_words[at].1[v] += g0 * a;
                raw_words[at].2[v] += g1 * a;
            }
        }
        let mut words = Vec::with_capacity(raw_words.len());
        let mut byte_indices = Vec::new();
        let mut luts = Vec::new();
        for (off, c0, c1) in raw_words {
            let start = byte_indices.len() as u16;
            for bi in 0..16 {
                let mut b0 = [F128::ZERO; 8];
                let mut b1 = [F128::ZERO; 8];
                b0.copy_from_slice(&c0[8 * bi..8 * bi + 8]);
                b1.copy_from_slice(&c1[8 * bi..8 * bi + 8]);
                if b0.iter().any(|c| !c.is_zero()) || b1.iter().any(|c| !c.is_zero()) {
                    byte_indices.push(bi as u8);
                    push_dual_byte_lut(&mut luts, &b0, &b1);
                }
            }
            let cnt = byte_indices.len() as u16 - start;
            if cnt > 0 {
                words.push((off, start, cnt));
            }
        }
        Self {
            live: geo.live[p],
            word_base: geo.word_base[p],
            selector: port
                .selector
                .map(|b| ((b as usize / WORD) << geo.nu, b % WORD as u32)),
            leaf_stat0,
            leaf_stat1,
            tags,
            words,
            byte_indices,
            luts,
        }
    }

    #[inline]
    fn fill_tile(&self, packed: &[F128], row_start: usize, out0: &mut [F128], out1: &mut [F128]) {
        let len = out0.len();
        debug_assert_eq!(out1.len(), len);
        debug_assert!(row_start + len <= self.live);
        for r in 0..len {
            let j = row_start + r;
            if let Some((sel_off, sel_v)) = self.selector {
                let sw = packed[self.word_base + sel_off + j];
                let on = (if sel_v < 64 { sw.lo >> sel_v } else { sw.hi >> (sel_v - 64) }) & 1;
                if on == 0 {
                    out0[r] = F128::ONE;
                    out1[r] = F128::ONE;
                    continue;
                }
            }
            let at = self.word_base + j;
            let mut acc0 = self.leaf_stat0;
            let mut acc1 = self.leaf_stat1;
            for &(g0, g1, tag) in &self.tags {
                let tv = tag.value(j);
                acc0 += g0 * tv;
                acc1 += g1 * tv;
            }
            for &(off, start, cnt) in &self.words {
                let w = packed[at + off];
                for s in start as usize..(start + cnt) as usize {
                    let bi = self.byte_indices[s];
                    let [v0, v1] = self.luts[(s << 8) | byte_of_word(w, bi)];
                    acc0 += v0;
                    acc1 += v1;
                }
            }
            out0[r] = acc0;
            out1[r] = acc1;
        }
    }
}

/// On-the-fly [`DualLeafProvider`] for both sides (`Send` and `Recv`) of the
/// zero-knowledge bit bus, streaming 256-row tiles directly from `packed`
/// without allocating `ProductLeaves` or intermediate tuple buffers.
struct BusVirtualDualLeaves<'a> {
    packed: &'a [F128],
    rows: usize,
    plans_l: Vec<Option<DualLeafPortPlan>>,
    plans_r: Vec<Option<DualLeafPortPlan>>,
    lens_l: Vec<usize>,
    lens_r: Vec<usize>,
}

impl<'a> BusVirtualDualLeaves<'a> {
    fn new(
        bus: &BitBus,
        geo: &Geometry,
        ch0: &Challenges,
        ch1: &Challenges,
        packed: &'a [F128],
    ) -> Self {
        let groups = 1usize << geo.c;
        let build_side = |dir: BusDirection| -> (Vec<Option<DualLeafPortPlan>>, Vec<usize>) {
            let side_ports: Vec<(usize, &BitPort)> = bus
                .ports
                .iter()
                .enumerate()
                .filter(|(_, p)| p.dir == dir)
                .collect();
            let built: Vec<(usize, DualLeafPortPlan)> = side_ports
                .into_par_iter()
                .map(|(p, port)| (geo.group[p], DualLeafPortPlan::new(port, p, geo, ch0, ch1)))
                .collect();
            let mut plans: Vec<Option<DualLeafPortPlan>> = (0..groups).map(|_| None).collect();
            for (g, plan) in built {
                plans[g] = Some(plan);
            }
            let lens = plans
                .iter()
                .map(|p| p.as_ref().map_or(0, |p| p.live))
                .collect();
            (plans, lens)
        };
        let ((plans_l, lens_l), (plans_r, lens_r)) = rayon::join(
            || build_side(BusDirection::Send),
            || build_side(BusDirection::Recv),
        );
        Self {
            packed,
            rows: geo.rows,
            plans_l,
            plans_r,
            lens_l,
            lens_r,
        }
    }
}

impl DualLeafProvider for BusVirtualDualLeaves<'_> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn lens_l(&self) -> &[usize] {
        &self.lens_l
    }

    fn lens_r(&self) -> &[usize] {
        &self.lens_r
    }

    fn fill_lhs_tile(&self, group: usize, row_start: usize, out0: &mut [F128], out1: &mut [F128]) {
        if out0.is_empty() {
            return;
        }
        self.plans_l[group]
            .as_ref()
            .expect("live LHS group has a port plan")
            .fill_tile(self.packed, row_start, out0, out1);
    }

    fn fill_rhs_tile(&self, group: usize, row_start: usize, out0: &mut [F128], out1: &mut [F128]) {
        if out0.is_empty() {
            return;
        }
        self.plans_r[group]
            .as_ref()
            .expect("live RHS group has a port plan")
            .fill_tile(self.packed, row_start, out0, out1);
    }
}

const COMBINED_CH_ROWS: usize = 4096;
const COMBINED_CH_WORDS: usize = COMBINED_CH_ROWS / 64;

fn build_combined_tabs_fast(
    bus: &BitBus,
    dir: BusDirection,
    geo: &Geometry,
    ch0: &Challenges,
    ch1: &Challenges,
    weights: [F128; 2],
    packed: &[F128],
) -> SideTables {
    let groups = 1usize << geo.c;
    let rows = geo.rows;
    let side_ports: Vec<(usize, &BitPort)> = bus
        .ports
        .iter()
        .enumerate()
        .filter(|(_, p)| p.dir == dir)
        .collect();
    let built: Vec<(usize, FastPortPlan)> = side_ports
        .into_par_iter()
        .map(|(p, port)| {
            (
                geo.group[p],
                FastPortPlan::new_weighted(port, p, geo, ch0, ch1, weights),
            )
        })
        .collect();
    let mut plans: Vec<Option<FastPortPlan>> = (0..groups).map(|_| None).collect();
    for (g, plan) in built {
        plans[g] = Some(plan);
    }
    let lens: Vec<usize> = plans
        .iter()
        .map(|p| p.as_ref().map_or(0, |p| p.live))
        .collect();
    let sel_words = rows.div_ceil(64);
    let mut sel = vec![0u64; groups * sel_words];
    let mut p = take_gvec_buf_for_lens(rows, &lens);
    sel.par_chunks_mut(sel_words)
        .zip(p[..groups * rows].par_chunks_mut(rows))
        .zip(plans.par_iter())
        .for_each(|((sg, pg), plan)| {
            let Some(plan) = plan else { return };
            let live = plan.live;
            if live == 0 {
                return;
            }
            let live_words = live.div_ceil(64);
            if live > COMBINED_CH_ROWS {
                sg[..live_words]
                    .par_chunks_mut(COMBINED_CH_WORDS)
                    .zip(pg[..live].par_chunks_mut(COMBINED_CH_ROWS))
                    .enumerate()
                    .for_each(|(ci, (sg_c, pg_c))| {
                        plan.fill_combined_chunk(packed, ci * COMBINED_CH_ROWS, sg_c, pg_c);
                    });
            } else {
                plan.fill_combined_chunk(packed, 0, &mut sg[..live_words], &mut pg[..live]);
            }
        });
    SideTables {
        sel,
        s: Vec::new(),
        p,
        p_off: None,
        lens,
    }
}

/// One side's selector and fingerprint tables over the group grid: group
/// `g`'s live prefix is `[g·rows, g·rows + lens[g])`, zero past it.
///
/// The selector is 0 or 1 on every live row, so it is kept as a bitmap until
/// the leaf layer's first round has bound the lowest row variable; only the
/// folded selector table, half the height, is stored as field elements.
struct SideTables {
    /// Selector bits of the live rows, `rows.div_ceil(64)` words per group.
    sel: Vec<u64>,
    /// The selector table after the first round, `rows / 2` slots per group
    /// (empty before it).
    s: Vec<F128>,
    p: Vec<F128>,
    lens: Vec<usize>,
    /// `None`: `p` is on the group grid (group `g` at `g·rows`). `Some(off)`:
    /// `p` is compact, group `g`'s live prefix at `off[g]..off[g] + lens[g]`
    /// with no slots past it.
    p_off: Option<Vec<usize>>,
}

impl SideTables {
    /// Each group's region of `p`: its live prefix, followed on the group
    /// grid by the slots past it.
    fn p_groups(&self, rows: usize) -> Vec<&[F128]> {
        match &self.p_off {
            None => self.p[..self.lens.len() * rows].chunks(rows.max(1)).collect(),
            Some(off) => off
                .iter()
                .zip(&self.lens)
                .map(|(&o, &l)| &self.p[o..o + l])
                .collect(),
        }
    }

    /// Mutable [`Self::p_groups`], from the fields (so the caller can keep
    /// borrowing the others).
    fn p_groups_mut<'a>(
        p: &'a mut [F128],
        lens: &[usize],
        p_off: Option<&[usize]>,
        rows: usize,
    ) -> Vec<&'a mut [F128]> {
        match p_off {
            None => p[..lens.len() * rows].chunks_mut(rows.max(1)).collect(),
            Some(off) => {
                let mut out = Vec::with_capacity(lens.len());
                let mut rest: &mut [F128] = p;
                let mut pos = 0;
                for (&o, &l) in off.iter().zip(lens) {
                    let (_, tail) = std::mem::take(&mut rest).split_at_mut(o - pos);
                    let (head, tail) = tail.split_at_mut(l);
                    out.push(head);
                    rest = tail;
                    pos = o + l;
                }
                out
            }
        }
    }

    /// Move a compact `p` onto the group grid (for the leaf-layer paths that
    /// index it by `g·rows`).
    fn into_grid(mut self, rows: usize) -> Self {
        if let Some(off) = self.p_off.take() {
            let mut grid = take_gvec_buf_for_lens(rows, &self.lens);
            for (g, (&o, &l)) in off.iter().zip(&self.lens).enumerate() {
                grid[g * rows..g * rows + l].copy_from_slice(&self.p[o..o + l]);
            }
            give_f128(std::mem::replace(&mut self.p, grid));
        }
        self
    }

    /// Return `p` to the scratch pool; `written` are the group prefixes
    /// written on the group grid.
    fn give_p(p: Vec<F128>, compact: bool, rows: usize, written: &[usize]) {
        if compact {
            give_f128(p);
        } else {
            give_f128_prefixes(p, rows, written);
        }
    }
}

/// An element under a 0/1 mask: `x` if `bit` is set, zero otherwise.
#[inline(always)]
fn masked(x: F128, bit: u64) -> F128 {
    let m = 0u64.wrapping_sub(bit & 1);
    F128 {
        lo: x.lo & m,
        hi: x.hi & m,
    }
}

/// [`prefix_message`] for a selector given as bits: with `s ∈ {0, 1}` the
/// products `s_1·p_1` and `(s_0 + s_1)·(p_0 + p_1)` are selections, so the
/// values are the same and two of the four multiplications per pair go.
#[inline]
fn bit_prefix_message(sel: &[u64], p: &[F128], len: usize, w: &[F128]) -> (F128, F128) {
    bit_prefix_message_opt(sel, p, len, w, crate::bus_msg_skip_enabled())
}

/// [`bit_prefix_message`]; with `skip`, a pair with both selector bits clear
/// (it adds zero to both sums) is passed over without reading `p`, a whole
/// selector word of 32 such pairs at once.
#[inline]
fn bit_prefix_message_opt(
    sel: &[u64],
    p: &[F128],
    len: usize,
    w: &[F128],
    skip: bool,
) -> (F128, F128) {
    let (mut one, mut inf) = (F128::ZERO, F128::ZERO);
    let full = len / 2;
    if skip {
        let mut x = 0;
        while x < full {
            let end = (x + 32).min(full);
            let word = sel[x / 32];
            if word != 0 {
                for xx in x..end {
                    let pair = word >> (2 * (xx % 32));
                    if pair & 3 == 0 {
                        continue;
                    }
                    let (s0, s1) = (pair & 1, (pair >> 1) & 1);
                    let (p0, p1) = (p[2 * xx], p[2 * xx + 1]);
                    one += w[xx] * masked(p1, s1);
                    inf += w[xx] * masked(p0 + p1, s0 ^ s1);
                }
            }
            x = end;
        }
    } else {
        for x in 0..full {
            let pair = sel[x / 32] >> (2 * (x % 32));
            let (s0, s1) = (pair & 1, (pair >> 1) & 1);
            let (p0, p1) = (p[2 * x], p[2 * x + 1]);
            one += w[x] * masked(p1, s1);
            inf += w[x] * masked(p0 + p1, s0 ^ s1);
        }
    }
    if len % 2 == 1 {
        let last = len - 1;
        inf += w[full] * masked(p[last], sel[last / 64] >> (last % 64));
    }
    (one, inf)
}

/// [`prefix_fold`] of a selector given as bits, into `out[..len.div_ceil(2)]`:
/// the pair `(s_0, s_1)` folds to `s_0 + r·(s_0 + s_1)`, one of four values.
#[inline]
fn bit_prefix_fold(sel: &[u64], len: usize, r: F128, out: &mut [F128]) {
    let folded = [F128::ZERO, F128::ONE + r, r, F128::ONE];
    let full = len / 2;
    for (x, slot) in out[..full].iter_mut().enumerate() {
        *slot = folded[((sel[x / 32] >> (2 * (x % 32))) & 3) as usize];
    }
    if len % 2 == 1 {
        let last = len - 1;
        out[full] = masked(F128::ONE + r, sel[last / 64] >> (last % 64));
    }
}

/// One side's tables and its grand-product leaves `1 + S·P`.
fn build_side(
    bus: &BitBus,
    dir: BusDirection,
    geo: &Geometry,
    ch: &Challenges,
    packed: &[F128],
) -> (SideTables, ProductLeaves) {
    let groups = 1usize << geo.c;
    let rows = geo.rows;
    let mut plans: Vec<Option<PortPlan>> = (0..groups).map(|_| None).collect();
    for (p, port) in bus.ports.iter().enumerate().filter(|(_, p)| p.dir == dir) {
        plans[geo.group[p]] = Some(PortPlan::new(port, p, geo, ch));
    }
    let lens: Vec<usize> = plans
        .iter()
        .map(|p| p.as_ref().map_or(0, |p| p.live))
        .collect();
    let sel_words = rows.div_ceil(64);
    let mut sel = vec![0u64; groups * sel_words];
    let mut p = take_f128(groups * rows);
    let mut leaf = take_f128(groups * rows);
    sel.par_chunks_mut(sel_words)
        .zip(p[..groups * rows].par_chunks_mut(rows))
        .zip(leaf[..groups * rows].par_chunks_mut(rows))
        .zip(plans.par_iter())
        .for_each(|(((sg, pg), lg), plan)| {
            let Some(plan) = plan else { return };
            for j in 0..plan.live {
                let (selected, value) = plan.row(packed, j);
                pg[j] = value;
                if selected {
                    sg[j / 64] |= 1u64 << (j % 64);
                    lg[j] = value + F128::ONE;
                } else {
                    lg[j] = F128::ONE;
                }
            }
        });
    (
        SideTables {
            sel,
            s: Vec::new(),
            p,
            p_off: None,
            lens: lens.clone(),
        },
        ProductLeaves {
            buf: leaf,
            lens,
            rows,
        },
    )
}

/// Build only one side's grand-product leaves `1 + S·P`, without allocating
/// `SideTables` (`sel` or `p`) while the grand-product reduction runs.
fn build_leaves_only(
    bus: &BitBus,
    dir: BusDirection,
    geo: &Geometry,
    ch: &Challenges,
    packed: &[F128],
) -> ProductLeaves {
    let groups = 1usize << geo.c;
    let rows = geo.rows;
    let mut plans: Vec<Option<PortPlan>> = (0..groups).map(|_| None).collect();
    for (p, port) in bus.ports.iter().enumerate().filter(|(_, p)| p.dir == dir) {
        plans[geo.group[p]] = Some(PortPlan::new(port, p, geo, ch));
    }
    let lens: Vec<usize> = plans
        .iter()
        .map(|p| p.as_ref().map_or(0, |p| p.live))
        .collect();
    let mut leaf = take_f128(groups * rows);
    leaf[..groups * rows]
        .par_chunks_mut(rows)
        .zip(plans.par_iter())
        .for_each(|(lg, plan)| {
            let Some(plan) = plan else { return };
            for j in 0..plan.live {
                let (selected, value) = plan.row(packed, j);
                lg[j] = if selected { value + F128::ONE } else { F128::ONE };
            }
        });
    ProductLeaves {
        buf: leaf,
        lens,
        rows,
    }
}

/// Build both fingerprints' grand-product leaves `(1 + S·P_0, 1 + S·P_1)` for
/// one side in a single pass over `packed`, without allocating `SideTables`.
fn build_leaves_dual(
    bus: &BitBus,
    dir: BusDirection,
    geo: &Geometry,
    ch0: &Challenges,
    ch1: &Challenges,
    packed: &[F128],
) -> (ProductLeaves, ProductLeaves) {
    let groups = 1usize << geo.c;
    let rows = geo.rows;
    let mut plans: Vec<Option<(PortPlan, PortPlan)>> = (0..groups).map(|_| None).collect();
    for (p, port) in bus.ports.iter().enumerate().filter(|(_, p)| p.dir == dir) {
        plans[geo.group[p]] = Some((
            PortPlan::new(port, p, geo, ch0),
            PortPlan::new(port, p, geo, ch1),
        ));
    }
    let lens: Vec<usize> = plans
        .iter()
        .map(|p| p.as_ref().map_or(0, |(p0, _)| p0.live))
        .collect();
    let mut leaf0 = take_f128(groups * rows);
    let mut leaf1 = take_f128(groups * rows);
    leaf0[..groups * rows]
        .par_chunks_mut(rows)
        .zip(leaf1[..groups * rows].par_chunks_mut(rows))
        .zip(plans.par_iter())
        .for_each(|((lg0, lg1), plan)| {
            let Some((p0, p1)) = plan else { return };
            for j in 0..p0.live {
                let (sel, v0) = p0.row(packed, j);
                if sel {
                    let (_, v1) = p1.row(packed, j);
                    lg0[j] = v0 + F128::ONE;
                    lg1[j] = v1 + F128::ONE;
                } else {
                    lg0[j] = F128::ONE;
                    lg1[j] = F128::ONE;
                }
            }
        });
    (
        ProductLeaves {
            buf: leaf0,
            lens: lens.clone(),
            rows,
        },
        ProductLeaves {
            buf: leaf1,
            lens,
            rows,
        },
    )
}

/// Build one side's combined `(S, w0·P_0 + w1·P_1)` tables after the grand
/// product has released its buffers and `[lam_r0, lam_l1, lam_r1]` is drawn.
fn build_combined_tabs(
    bus: &BitBus,
    dir: BusDirection,
    geo: &Geometry,
    ch0: &Challenges,
    ch1: &Challenges,
    weights: [F128; 2],
    packed: &[F128],
) -> SideTables {
    let groups = 1usize << geo.c;
    let rows = geo.rows;
    let mut plans: Vec<Option<PortPlan>> = (0..groups).map(|_| None).collect();
    for (p, port) in bus.ports.iter().enumerate().filter(|(_, p)| p.dir == dir) {
        plans[geo.group[p]] = Some(PortPlan::new_weighted(port, p, geo, ch0, ch1, weights));
    }
    let lens: Vec<usize> = plans
        .iter()
        .map(|p| p.as_ref().map_or(0, |p| p.live))
        .collect();
    let sel_words = rows.div_ceil(64);
    let mut sel = vec![0u64; groups * sel_words];
    let mut p = take_f128(groups * rows);
    sel.par_chunks_mut(sel_words)
        .zip(p[..groups * rows].par_chunks_mut(rows))
        .zip(plans.par_iter())
        .for_each(|((sg, pg), plan)| {
            let Some(plan) = plan else { return };
            for j in 0..plan.live {
                let (selected, value) = plan.row(packed, j);
                pg[j] = value;
                if selected {
                    sg[j / 64] |= 1u64 << (j % 64);
                }
            }
        });
    SideTables {
        sel,
        s: Vec::new(),
        p,
        p_off: None,
        lens,
    }
}

#[inline]
fn sample<C: Challenger>(ch: &mut C, bits: u32, nonces: &mut Vec<u64>) -> F128 {
    if bits != 0 {
        let (nonce, x) = ch.grind_pow_and_sample_f128(bits);
        nonces.push(nonce);
        x
    } else {
        ch.sample_f128()
    }
}

#[inline]
fn sample_vec<C: Challenger>(ch: &mut C, bits: u32, n: usize, nonces: &mut Vec<u64>) -> Vec<F128> {
    if bits != 0 {
        let (nonce, x) = ch.grind_pow_and_sample_f128_vec(bits, n);
        nonces.push(nonce);
        x
    } else {
        ch.sample_f128_vec(n)
    }
}

/// The verifier's cursor over a proof's PoW witnesses.
struct Nonces<'a> {
    nonces: &'a [u64],
    next: usize,
}

impl Nonces<'_> {
    fn take(&mut self) -> Result<u64, WiringError> {
        let nonce = self.nonces.get(self.next).copied().ok_or(GRINDING)?;
        self.next += 1;
        Ok(nonce)
    }

    fn sample<C: Challenger>(&mut self, ch: &mut C, bits: u32) -> Result<F128, WiringError> {
        if bits == 0 {
            return Ok(ch.sample_f128());
        }
        let nonce = self.take()?;
        ch.verify_pow_and_sample_f128(nonce, bits).ok_or(GRINDING)
    }

    fn sample_vec<C: Challenger>(
        &mut self,
        ch: &mut C,
        bits: u32,
        n: usize,
    ) -> Result<Vec<F128>, WiringError> {
        if bits == 0 {
            return Ok(ch.sample_f128_vec(n));
        }
        let nonce = self.take()?;
        ch.verify_pow_and_sample_f128_vec(nonce, bits, n)
            .ok_or(GRINDING)
    }
}

const GRINDING: WiringError = WiringError::BusGkr(ProductGkrError::InvalidGrinding);

/// A degree-2 round polynomial `G` from `G(0)`, `G(1)` and its leading
/// coefficient `G(∞)`, at `r` (characteristic 2). Affine in the three
/// values, so it runs on padded values too.
#[inline]
fn round_eval<V: MsgValue>(g0: V, g1: V, g_inf: V, r: F128) -> V {
    let one_plus_r = F128::ONE + r;
    g0 * one_plus_r + g1 * r + g_inf * (r * one_plus_r)
}

/// One round of a sumcheck whose summand carries the factor `eq(e, ·)` in
/// this round's variable: `claim = (1 + e)·G(0) + e·G(1)`.
///
/// Every `e` passed here is a coordinate of `claim.rho` produced by
/// `product_gkr`, which deterministically resamples `F128::ONE` (probability
/// `2^-128` per coordinate). Rejects `1 + e == 0` unconditionally so totalized
/// `0.inv() == 0` can never zero out `g0`.
#[inline]
fn eq_round<V: MsgValue>(claim: V, e: F128, g1: V, g_inf: V, r: F128) -> Result<V, WiringError> {
    let one_plus_e = F128::ONE + e;
    if one_plus_e.is_zero() {
        return Err(WiringError::BusGkr(ProductGkrError::LayerCheckFailed));
    }
    let g0 = (claim + g1.clone() * e) * one_plus_e.inv();
    Ok(round_eval(g0, g1, g_inf, r))
}

/// One round of a plain sumcheck: `claim = G(0) + G(1)`.
#[inline]
fn plain_round<V: MsgValue>(claim: V, g1: V, g_inf: V, r: F128) -> V {
    round_eval(claim + g1.clone(), g1, g_inf, r)
}

/// `Σ_x w[x]·(s·p)(X, x)` at `X = 1` and its leading coefficient, over the
/// pairs of one live prefix (zero past `len`).
#[inline]
fn prefix_message(s: &[F128], p: &[F128], len: usize, w: &[F128]) -> (F128, F128) {
    let (mut one, mut inf) = (F128::ZERO, F128::ZERO);
    let full = len / 2;
    for x in 0..full {
        let (s0, s1, p0, p1) = (s[2 * x], s[2 * x + 1], p[2 * x], p[2 * x + 1]);
        one += w[x] * (s1 * p1);
        inf += w[x] * ((s0 + s1) * (p0 + p1));
    }
    if len % 2 == 1 {
        inf += w[full] * (s[len - 1] * p[len - 1]);
    }
    (one, inf)
}

/// Bind the lowest variable of a live prefix to `r`, in place.
#[inline]
fn prefix_fold(t: &mut [F128], len: usize, r: F128) {
    let full = len / 2;
    for x in 0..full {
        let (a0, a1) = (t[2 * x], t[2 * x + 1]);
        t[x] = a0 + r * (a0 + a1);
    }
    if len % 2 == 1 {
        t[full] = t[len - 1] * (F128::ONE + r);
    }
}

/// The leaf layer's sumcheck: `Σ_y eq(ρ, y)·(S_L·P_L + λ·S_R·P_R)(y)` over
/// the `rows × groups` grid, rows first. Returns the round messages, the
/// point `r` and the four tables' values there.
#[allow(clippy::too_many_arguments)]
fn prove_leaf_layer<C: Challenger>(
    lhs: SideTables,
    rhs: SideTables,
    geo: &Geometry,
    rho: &[F128],
    lambda: F128,
    round_bits: u32,
    nonces: &mut Vec<u64>,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> (Vec<(F128, F128)>, Vec<F128>, [F128; 4]) {
    let (nu, rows) = (geo.nu, geo.rows);
    let (mut lhs, mut rhs) = (lhs.into_grid(rows), rhs.into_grid(rows));
    let groups = 1usize << geo.c;
    let eq_grp = build_eq(&rho[nu..]);
    let mut rounds = Vec::with_capacity(rho.len());
    let mut r = Vec::with_capacity(rho.len());
    // The selector is read as bits in the first round and as a table of
    // `s_rows` slots per group after it.
    let sel_words = rows.div_ceil(64);
    let s_rows = (rows / 2).max(1);
    let sum = |a: (F128, F128), b: (F128, F128)| (a.0 + b.0, a.1 + b.1);
    // The live prefixes before any fold: the extent of the tables' writes.
    let written = [lhs.lens.clone(), rhs.lens.clone()];
    const LEAF_PAR_MIN: usize = 4096;
    for i in 0..nu {
        let eq_rest = build_eq(&rho[i + 1..nu]);
        let live_work: usize = lhs.lens.iter().sum::<usize>() + rhs.lens.iter().sum::<usize>();
        let use_par = live_work >= LEAF_PAR_MIN;
        let side = |t: &SideTables| -> (F128, F128) {
            let scale = |(one, inf): (F128, F128), e: F128| (e * one, e * inf);
            if use_par {
                let p = t.p[..groups * rows].par_chunks(rows);
                if i == 0 {
                    t.sel
                        .par_chunks(sel_words)
                        .zip(p)
                        .zip(t.lens.par_iter())
                        .zip(eq_grp.par_iter())
                        .map(|(((sel, p), &len), &e)| {
                            scale(bit_prefix_message(sel, p, len, &eq_rest), e)
                        })
                        .reduce(|| (F128::ZERO, F128::ZERO), sum)
                } else {
                    t.s[..groups * s_rows]
                        .par_chunks(s_rows)
                        .zip(p)
                        .zip(t.lens.par_iter())
                        .zip(eq_grp.par_iter())
                        .map(|(((s, p), &len), &e)| scale(prefix_message(s, p, len, &eq_rest), e))
                        .reduce(|| (F128::ZERO, F128::ZERO), sum)
                }
            } else {
                let mut acc = (F128::ZERO, F128::ZERO);
                if i == 0 {
                    for g in 0..groups {
                        let len = t.lens[g];
                        if len == 0 {
                            continue;
                        }
                        let sel = &t.sel[g * sel_words..(g + 1) * sel_words];
                        let p = &t.p[g * rows..g * rows + len];
                        acc = sum(acc, scale(bit_prefix_message(sel, p, len, &eq_rest), eq_grp[g]));
                    }
                } else {
                    for g in 0..groups {
                        let len = t.lens[g];
                        if len == 0 {
                            continue;
                        }
                        let s = &t.s[g * s_rows..g * s_rows + len];
                        let p = &t.p[g * rows..g * rows + len];
                        acc = sum(acc, scale(prefix_message(s, p, len, &eq_rest), eq_grp[g]));
                    }
                }
                acc
            }
        };
        let (l, rr) = if use_par {
            rayon::join(|| side(&lhs), || side(&rhs))
        } else {
            (side(&lhs), side(&rhs))
        };
        let msg = (l.0 + lambda * rr.0, l.1 + lambda * rr.1);
        let msg = (out.send(msg.0), out.send(msg.1));
        ch.observe_f128(msg.0);
        ch.observe_f128(msg.1);
        let ri = sample(ch, round_bits, nonces);
        rounds.push(msg);
        r.push(ri);
        for t in [&mut lhs, &mut rhs] {
            let lens = &t.lens;
            if i == 0 {
                let mut s = take_f128(groups * s_rows);
                if use_par {
                    s[..groups * s_rows]
                        .par_chunks_mut(s_rows)
                        .zip(t.sel.par_chunks(sel_words))
                        .zip(lens.par_iter())
                        .for_each(|((out, sel), &len)| bit_prefix_fold(sel, len, ri, out));
                } else {
                    for g in 0..groups {
                        let len = lens[g];
                        if len != 0 {
                            bit_prefix_fold(
                                &t.sel[g * sel_words..(g + 1) * sel_words],
                                len,
                                ri,
                                &mut s[g * s_rows..(g + 1) * s_rows],
                            );
                        }
                    }
                }
                t.s = s;
            } else if use_par {
                t.s[..groups * s_rows]
                    .par_chunks_mut(s_rows)
                    .zip(lens.par_iter())
                    .for_each(|(chunk, &len)| prefix_fold(chunk, len, ri));
            } else {
                for g in 0..groups {
                    let len = lens[g];
                    if len != 0 {
                        prefix_fold(&mut t.s[g * s_rows..(g + 1) * s_rows], len, ri);
                    }
                }
            }
            if use_par {
                t.p[..groups * rows]
                    .par_chunks_mut(rows)
                    .zip(lens.par_iter())
                    .for_each(|(chunk, &len)| prefix_fold(chunk, len, ri));
            } else {
                for g in 0..groups {
                    let len = lens[g];
                    if len != 0 {
                        prefix_fold(&mut t.p[g * rows..(g + 1) * rows], len, ri);
                    }
                }
            }
            t.lens.iter_mut().for_each(|len| *len = len.div_ceil(2));
        }
    }
    if nu == 0 {
        // One row per group and no row round: the selector table is the bits.
        for t in [&mut lhs, &mut rhs] {
            t.s = t.sel.iter().map(|&w| masked(F128::ONE, w)).collect();
        }
    }
    // Every group is now one value (zero for an empty group).
    let collapse = |buf: &[F128], stride: usize, lens: &[usize]| -> Vec<F128> {
        (0..groups)
            .map(|g| {
                if lens[g] == 0 {
                    F128::ZERO
                } else {
                    buf[g * stride]
                }
            })
            .collect()
    };
    let mut tabs = [
        collapse(&lhs.s, s_rows, &lhs.lens),
        collapse(&lhs.p, rows, &lhs.lens),
        collapse(&rhs.s, s_rows, &rhs.lens),
        collapse(&rhs.p, rows, &rhs.lens),
    ];
    // What each table held: `p` its live prefix per group, as built; `s`
    // (from the pool only when a row round ran) the fold of that prefix.
    for (t, lens0) in [lhs, rhs].into_iter().zip(&written) {
        if nu == 0 {
            give_f128(t.s);
        } else {
            let half: Vec<usize> = lens0.iter().map(|len| len.div_ceil(2)).collect();
            give_f128_prefixes(t.s, s_rows, &half);
        }
        give_f128_prefixes(t.p, rows, lens0);
    }
    for i in nu..rho.len() {
        let eq_rest = build_eq(&rho[i + 1..]);
        let len = tabs[0].len();
        let l = prefix_message(&tabs[0], &tabs[1], len, &eq_rest);
        let rr = prefix_message(&tabs[2], &tabs[3], len, &eq_rest);
        let msg = (l.0 + lambda * rr.0, l.1 + lambda * rr.1);
        let msg = (out.send(msg.0), out.send(msg.1));
        ch.observe_f128(msg.0);
        ch.observe_f128(msg.1);
        let ri = sample(ch, round_bits, nonces);
        rounds.push(msg);
        r.push(ri);
        for t in &mut tabs {
            prefix_fold(t, len, ri);
            t.truncate(len / 2);
        }
    }
    let values = [tabs[0][0], tabs[1][0], tabs[2][0], tabs[3][0]];
    (rounds, r, values)
}

/// Fused counterpart of [`prove_leaf_layer`] (`nu >= 2`): Round 0 folds `sel`
/// into `s` and folds `p` in place while computing Round 1's message and
/// immediately dropping the selector bitmaps; subsequent row rounds fuse each
/// in-place fold with the next round's message via 256-element stack tiles and
/// [`crate::zerocheck::multilinear::fold_and_message_run`], and the final row
/// round folds directly into the collapsed group tables without ping-pong
/// scratch allocations.
#[allow(clippy::too_many_arguments)]
fn prove_leaf_layer_fused<C: Challenger>(
    mut lhs: SideTables,
    mut rhs: SideTables,
    geo: &Geometry,
    rho: &[F128],
    lambda: F128,
    round_bits: u32,
    nonces: &mut Vec<u64>,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> (Vec<(F128, F128)>, Vec<F128>, [F128; 4]) {
    let (nu, rows) = (geo.nu, geo.rows);
    if nu < 2 {
        return prove_leaf_layer(lhs, rhs, geo, rho, lambda, round_bits, nonces, out, ch);
    }
    let groups = 1usize << geo.c;
    let eq_grp = build_eq(&rho[nu..]);
    let mut rounds = Vec::with_capacity(rho.len());
    let mut r = Vec::with_capacity(rho.len());
    let sel_words = rows.div_ceil(64);
    let s_rows = rows / 2;
    let written = [lhs.lens.clone(), rhs.lens.clone()];
    let sum = |a: (F128, F128), b: (F128, F128)| (a.0 + b.0, a.1 + b.1);
    let scale = |(one, inf): (F128, F128), e: F128| (e * one, e * inf);
    const LEAF_PAR_MIN: usize = 4096;
    let t_leaf = crate::bus_prof_enabled().then(std::time::Instant::now);

    // Round 0 message from `(sel, p)`.
    let eq_rest0 = build_eq(&rho[1..nu]);
    let live_work0: usize = lhs.lens.iter().sum::<usize>() + rhs.lens.iter().sum::<usize>();
    let use_par0 = live_work0 >= LEAF_PAR_MIN;
    let msg0_side = |t: &SideTables| -> (F128, F128) {
        let p_groups = t.p_groups(rows);
        if use_par0 {
            t.sel
                .par_chunks(sel_words)
                .zip(p_groups.into_par_iter())
                .zip(t.lens.par_iter())
                .zip(eq_grp.par_iter())
                .map(|(((sel, p), &len), &e)| {
                    if len == 0 {
                        (F128::ZERO, F128::ZERO)
                    } else {
                        scale(bit_prefix_message(sel, p, len, &eq_rest0), e)
                    }
                })
                .reduce(|| (F128::ZERO, F128::ZERO), sum)
        } else {
            let mut acc = (F128::ZERO, F128::ZERO);
            for g in 0..groups {
                let len = t.lens[g];
                if len != 0 {
                    let sel = &t.sel[g * sel_words..(g + 1) * sel_words];
                    let p = &p_groups[g][..len];
                    acc = sum(acc, scale(bit_prefix_message(sel, p, len, &eq_rest0), eq_grp[g]));
                }
            }
            acc
        }
    };
    let (l0_m, r0_m) = if use_par0 {
        rayon::join(|| msg0_side(&lhs), || msg0_side(&rhs))
    } else {
        (msg0_side(&lhs), msg0_side(&rhs))
    };
    let t_leaf_msg0 = t_leaf.map(|t| t.elapsed());
    let msg0 = (out.send(l0_m.0 + lambda * r0_m.0), out.send(l0_m.1 + lambda * r0_m.1));
    ch.observe_f128(msg0.0);
    ch.observe_f128(msg0.1);
    let r0 = sample(ch, round_bits, nonces);
    rounds.push(msg0);
    r.push(r0);

    // Fused Round-0 fold (`sel -> s`, `p` folded in place) + Round-1 message,
    // immediately freeing `sel` without allocating half-height `p` copies.
    let eq_rest1 = build_eq(&rho[2..nu]);
    let half_lens_l: Vec<usize> = lhs.lens.iter().map(|l| l.div_ceil(2)).collect();
    let half_lens_r: Vec<usize> = rhs.lens.iter().map(|l| l.div_ceil(2)).collect();
    let mut lhs_s = take_gvec_buf_for_lens(s_rows, &half_lens_l);
    let mut rhs_s = take_gvec_buf_for_lens(s_rows, &half_lens_r);

    let fold0_side = |t: &mut SideTables, s_out: &mut [F128], par: bool| -> (F128, F128) {
        let one_plus_r0 = F128::ONE + r0;
        let SideTables { sel: sel_vec, p, lens, p_off, .. } = t;
        let lens: &[usize] = lens;
        let sel_buf: &[u64] = sel_vec;
        let p_groups = SideTables::p_groups_mut(p, lens, p_off.as_deref(), rows);
        let group_step = |g: usize, so: &mut [F128], pg: &mut [F128]| -> (F128, F128) {
            let len = lens[g];
            if len == 0 {
                return (F128::ZERO, F128::ZERO);
            }
            let out_len = len.div_ceil(2);
            let sel = &sel_buf[g * sel_words..(g + 1) * sel_words];
            bit_prefix_fold(sel, len, r0, &mut so[..out_len]);
            let full2 = len / 2;
            let mut tile = [F128::ZERO; 256];
            let mut cur = 0;
            while cur < full2 {
                let np = (full2 - cur).min(128);
                tile[..2 * np].copy_from_slice(&pg[2 * cur..2 * (cur + np)]);
                fold_pairs(&tile[..2 * np], 0, &mut pg[cur..cur + np], r0);
                cur += np;
            }
            if len % 2 == 1 {
                pg[full2] = pg[len - 1] * one_plus_r0;
            }
            let pairs1 = out_len / 2;
            let (p1, mut pi) = if pairs1 > 0 {
                crate::zerocheck::multilinear::pair_message_run(
                    &so[..2 * pairs1],
                    &pg[..2 * pairs1],
                    &eq_rest1[..pairs1],
                )
            } else {
                (F256Unreduced::ZERO, F256Unreduced::ZERO)
            };
            if out_len % 2 == 1 {
                let last = out_len - 1;
                pi ^= eq_rest1[pairs1].mul_unreduced(so[last] * pg[last]);
            }
            scale((p1.reduce(), pi.reduce()), eq_grp[g])
        };

        let m = if par {
            s_out[..groups * s_rows]
                .par_chunks_mut(s_rows)
                .zip(p_groups.into_par_iter())
                .enumerate()
                .map(|(g, (so, pg))| group_step(g, so, pg))
                .reduce(|| (F128::ZERO, F128::ZERO), sum)
        } else {
            let mut acc = (F128::ZERO, F128::ZERO);
            for (g, pg) in p_groups.into_iter().enumerate() {
                acc = sum(acc, group_step(g, &mut s_out[g * s_rows..(g + 1) * s_rows], pg));
            }
            acc
        };
        *sel_vec = Vec::new();
        m
    };

    let (m1_l, m1_r) = if use_par0 {
        rayon::join(
            || fold0_side(&mut lhs, &mut lhs_s, true),
            || fold0_side(&mut rhs, &mut rhs_s, true),
        )
    } else {
        (
            fold0_side(&mut lhs, &mut lhs_s, false),
            fold0_side(&mut rhs, &mut rhs_s, false),
        )
    };
    let t_leaf_fold0 = t_leaf.map(|t| t.elapsed());
    let mut lhs_lens = half_lens_l.clone();
    let mut rhs_lens = half_lens_r.clone();
    let mut pending = (m1_l.0 + lambda * m1_r.0, m1_l.1 + lambda * m1_r.1);

    let mut collapsed_tabs: Option<[Vec<F128>; 4]> = None;
    for i in 1..nu {
        let msg = (out.send(pending.0), out.send(pending.1));
        ch.observe_f128(msg.0);
        ch.observe_f128(msg.1);
        let ri = sample(ch, round_bits, nonces);
        rounds.push(msg);
        r.push(ri);

        if i + 1 == nu {
            let one_plus_ri = F128::ONE + ri;
            let collapse_fold = |buf: &[F128], start: &dyn Fn(usize) -> usize, lens: &[usize]| -> Vec<F128> {
                (0..groups)
                    .map(|g| match lens[g] {
                        0 => F128::ZERO,
                        1 => buf[start(g)] * one_plus_ri,
                        _ => {
                            let (a0, a1) = (buf[start(g)], buf[start(g) + 1]);
                            a0 + ri * (a0 + a1)
                        }
                    })
                    .collect()
            };
            let s_start = |g: usize| g * s_rows;
            let p_start = |t: &SideTables, g: usize| t.p_off.as_ref().map_or(g * rows, |o| o[g]);
            collapsed_tabs = Some([
                collapse_fold(&lhs_s, &s_start, &lhs_lens),
                collapse_fold(&lhs.p, &|g| p_start(&lhs, g), &lhs_lens),
                collapse_fold(&rhs_s, &s_start, &rhs_lens),
                collapse_fold(&rhs.p, &|g| p_start(&rhs, g), &rhs_lens),
            ]);
            break;
        }

        let eq_next = build_eq(&rho[i + 2..nu]);
        let work_i: usize = lhs_lens.iter().sum::<usize>() + rhs_lens.iter().sum::<usize>();
        let par_i = work_i >= LEAF_PAR_MIN;
        let fold_msg_side = |s_buf: &mut [F128], p_groups: Vec<&mut [F128]>, lens: &[usize]| -> (F128, F128) {
            let one_plus_ri = F128::ONE + ri;
            let step_g = |g: usize, so: &mut [F128], po: &mut [F128]| -> (F128, F128) {
                let len = lens[g];
                if len == 0 {
                    return (F128::ZERO, F128::ZERO);
                }
                let q = len / 4;
                let mut si_tile = [F128::ZERO; 256];
                let mut pi_tile = [F128::ZERO; 256];
                let (mut p1, mut pinf) = (F256Unreduced::ZERO, F256Unreduced::ZERO);
                let mut tx = 0;
                while tx < q {
                    let tn = (q - tx).min(64);
                    let elems = 4 * tn;
                    si_tile[..elems].copy_from_slice(&so[4 * tx..4 * tx + elems]);
                    pi_tile[..elems].copy_from_slice(&po[4 * tx..4 * tx + elems]);
                    let (c1, ci) = crate::zerocheck::multilinear::fold_and_message_run(
                        &si_tile[..elems],
                        &pi_tile[..elems],
                        &mut so[2 * tx..2 * (tx + tn)],
                        &mut po[2 * tx..2 * (tx + tn)],
                        ri,
                        &eq_next[tx..tx + tn],
                        false,
                    );
                    p1 ^= c1;
                    pinf ^= ci;
                    tx += tn;
                }
                match len % 4 {
                    0 => {}
                    1 => {
                        let s0 = so[4 * q] * one_plus_ri;
                        let p0 = po[4 * q] * one_plus_ri;
                        so[2 * q] = s0;
                        po[2 * q] = p0;
                        pinf ^= eq_next[q].mul_unreduced(s0 * p0);
                    }
                    2 => {
                        let (sa, sb) = (so[4 * q], so[4 * q + 1]);
                        let (pa, pb) = (po[4 * q], po[4 * q + 1]);
                        let s0 = sa + ri * (sa + sb);
                        let p0 = pa + ri * (pa + pb);
                        so[2 * q] = s0;
                        po[2 * q] = p0;
                        pinf ^= eq_next[q].mul_unreduced(s0 * p0);
                    }
                    _ => {
                        let (sa, sb, sc) = (so[4 * q], so[4 * q + 1], so[4 * q + 2]);
                        let (pa, pb, pc) = (po[4 * q], po[4 * q + 1], po[4 * q + 2]);
                        let s0 = sa + ri * (sa + sb);
                        let p0 = pa + ri * (pa + pb);
                        let s1 = sc * one_plus_ri;
                        let p1_v = pc * one_plus_ri;
                        so[2 * q] = s0;
                        so[2 * q + 1] = s1;
                        po[2 * q] = p0;
                        po[2 * q + 1] = p1_v;
                        p1 ^= eq_next[q].mul_unreduced(s1 * p1_v);
                        pinf ^= eq_next[q].mul_unreduced((s0 + s1) * (p0 + p1_v));
                    }
                }
                scale((p1.reduce(), pinf.reduce()), eq_grp[g])
            };

            if par_i {
                s_buf[..groups * s_rows]
                    .par_chunks_mut(s_rows)
                    .zip(p_groups.into_par_iter())
                    .enumerate()
                    .map(|(g, (so, po))| step_g(g, so, po))
                    .reduce(|| (F128::ZERO, F128::ZERO), sum)
            } else {
                let mut acc = (F128::ZERO, F128::ZERO);
                for (g, po) in p_groups.into_iter().enumerate() {
                    acc = sum(acc, step_g(g, &mut s_buf[g * s_rows..(g + 1) * s_rows], po));
                }
                acc
            }
        };
        let p_groups_l = SideTables::p_groups_mut(&mut lhs.p, &lhs.lens, lhs.p_off.as_deref(), rows);
        let p_groups_r = SideTables::p_groups_mut(&mut rhs.p, &rhs.lens, rhs.p_off.as_deref(), rows);

        let (ml, mr) = if par_i {
            rayon::join(
                || fold_msg_side(&mut lhs_s, p_groups_l, &lhs_lens),
                || fold_msg_side(&mut rhs_s, p_groups_r, &rhs_lens),
            )
        } else {
            (
                fold_msg_side(&mut lhs_s, p_groups_l, &lhs_lens),
                fold_msg_side(&mut rhs_s, p_groups_r, &rhs_lens),
            )
        };
        pending = (ml.0 + lambda * mr.0, ml.1 + lambda * mr.1);
        lhs_lens.iter_mut().for_each(|l| *l = l.div_ceil(2));
        rhs_lens.iter_mut().for_each(|l| *l = l.div_ceil(2));
    }

    if let (Some(t), Some(m0), Some(f0)) = (t_leaf, t_leaf_msg0, t_leaf_fold0) {
        let all = t.elapsed();
        eprintln!(
            "    [bus-prof leaf layer] msg0 {:.3} ms | fold0+msg1 {:.3} ms | row rounds 1.. {:.3} ms",
            m0.as_secs_f64() * 1e3,
            (f0 - m0).as_secs_f64() * 1e3,
            (all - f0).as_secs_f64() * 1e3,
        );
    }
    give_f128_prefixes(lhs_s, s_rows, &half_lens_l);
    SideTables::give_p(lhs.p, lhs.p_off.is_some(), rows, &written[0]);
    give_f128_prefixes(rhs_s, s_rows, &half_lens_r);
    SideTables::give_p(rhs.p, rhs.p_off.is_some(), rows, &written[1]);

    let mut tabs = collapsed_tabs.expect("nu >= 2 ran the final row round");
    for i in nu..rho.len() {
        let eq_rest = build_eq(&rho[i + 1..]);
        let len = tabs[0].len();
        let l = prefix_message(&tabs[0], &tabs[1], len, &eq_rest);
        let rr = prefix_message(&tabs[2], &tabs[3], len, &eq_rest);
        let msg = (l.0 + lambda * rr.0, l.1 + lambda * rr.1);
        let msg = (out.send(msg.0), out.send(msg.1));
        ch.observe_f128(msg.0);
        ch.observe_f128(msg.1);
        let ri = sample(ch, round_bits, nonces);
        rounds.push(msg);
        r.push(ri);
        for t in &mut tabs {
            prefix_fold(t, len, ri);
            t.truncate(len / 2);
        }
    }
    let values = [tabs[0][0], tabs[1][0], tabs[2][0], tabs[3][0]];
    (rounds, r, values)
}

/// Fused parallel column sum-check (`kappa` rounds over `128 * 2^kappa` entries).
fn prove_column_rounds_fused<C: Challenger>(
    mut u: Vec<F128>,
    mut t: Vec<F128>,
    kappa: usize,
    round_bits: u32,
    nonces: &mut Vec<u64>,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> (Vec<(F128, F128)>, Vec<F128>, Vec<F128>) {
    if kappa == 0 {
        return (Vec::new(), Vec::new(), t);
    }
    let mut column_rounds = Vec::with_capacity(kappa);
    let mut r_col = Vec::with_capacity(kappa);
    let mut cur_len = u.len();
    debug_assert_eq!(cur_len, WORD << kappa);
    debug_assert_eq!(t.len(), cur_len);

    let mut pending = u[..cur_len]
        .par_chunks(2 * WORD)
        .zip(t[..cur_len].par_chunks(2 * WORD))
        .map(|(uc, tc)| {
            let (mut p1, mut pi) = (F256Unreduced::ZERO, F256Unreduced::ZERO);
            for v in 0..WORD {
                p1 ^= uc[WORD + v].mul_unreduced(tc[WORD + v]);
                pi ^= (uc[v] + uc[WORD + v]).mul_unreduced(tc[v] + tc[WORD + v]);
            }
            (p1.reduce(), pi.reduce())
        })
        .reduce(|| (F128::ZERO, F128::ZERO), |a, b| (a.0 + b.0, a.1 + b.1));

    let half0 = cur_len / 2;
    let (mut u_nxt, mut t_nxt) = if kappa >= 2 {
        (take_f128(half0), take_f128(half0))
    } else {
        (Vec::new(), Vec::new())
    };

    for step in 0..kappa {
        let msg = (out.send(pending.0), out.send(pending.1));
        ch.observe_f128(msg.0);
        ch.observe_f128(msg.1);
        let ri = sample(ch, round_bits, nonces);
        column_rounds.push(msg);
        r_col.push(ri);

        let half = cur_len / 2;
        if step + 1 == kappa {
            debug_assert_eq!(half, WORD);
            let slices: Vec<F128> = (0..WORD)
                .map(|v| {
                    let (a0, a1) = (t[v], t[WORD + v]);
                    a0 + ri * (a0 + a1)
                })
                .collect();
            give_f128(t);
            give_f128(t_nxt);
            give_f128_public(u_nxt);
            return (column_rounds, r_col, slices);
        }

        let fold_step = |uc: &[F128], tc: &[F128], uo: &mut [F128], to: &mut [F128]| -> (F128, F128) {
            let (mut p1, mut pi) = (F256Unreduced::ZERO, F256Unreduced::ZERO);
            for v in 0..WORD {
                let u0 = uc[v] + ri * (uc[v] + uc[WORD + v]);
                let u1 = uc[2 * WORD + v] + ri * (uc[2 * WORD + v] + uc[3 * WORD + v]);
                let t0 = tc[v] + ri * (tc[v] + tc[WORD + v]);
                let t1 = tc[2 * WORD + v] + ri * (tc[2 * WORD + v] + tc[3 * WORD + v]);
                uo[v] = u0;
                uo[WORD + v] = u1;
                to[v] = t0;
                to[WORD + v] = t1;
                p1 ^= u1.mul_unreduced(t1);
                pi ^= (u0 + u1).mul_unreduced(t0 + t1);
            }
            (p1.reduce(), pi.reduce())
        };

        pending = if half >= (1 << 12) {
            u[..cur_len]
                .par_chunks(4 * WORD)
                .zip(t[..cur_len].par_chunks(4 * WORD))
                .zip(u_nxt[..half].par_chunks_mut(2 * WORD))
                .zip(t_nxt[..half].par_chunks_mut(2 * WORD))
                .map(|(((uc, tc), uo), to)| fold_step(uc, tc, uo, to))
                .reduce(|| (F128::ZERO, F128::ZERO), |a, b| (a.0 + b.0, a.1 + b.1))
        } else {
            let mut acc = (F128::ZERO, F128::ZERO);
            for (((uc, tc), uo), to) in u[..cur_len]
                .chunks(4 * WORD)
                .zip(t[..cur_len].chunks(4 * WORD))
                .zip(u_nxt[..half].chunks_mut(2 * WORD))
                .zip(t_nxt[..half].chunks_mut(2 * WORD))
            {
                let (o, inf) = fold_step(uc, tc, uo, to);
                acc = (acc.0 + o, acc.1 + inf);
            }
            acc
        };
        std::mem::swap(&mut u, &mut u_nxt);
        std::mem::swap(&mut t, &mut t_nxt);
        cur_len = half;
    }
    unreachable!("kappa >= 1 returned on step + 1 == kappa")
}

/// The column bit-bank of the Boolean region at the row point `eq_row`:
/// entry `128·col + v` is `Σ_{j < count} eq_row[j]·bit_v(word(col, j))`.
/// Reads live rows of useful word columns only.
/// Live rows from which [`bank_column_bytes`] beats nibble bucketing: its
/// per-column combine (`8 · 128` additions per byte position) is then a small
/// share of the per-row bucket updates.
const BANK_BYTES_MIN_ROWS: usize = 2048;

/// Column bit-bank of one column by byte bucketing: `acc[v]` is the sum of
/// `eq[j]` over the rows `j` whose word has bit `v` set. Each pass covers
/// `PER` of the word's 16 bytes, adding `eq[j]` into the bucket of every byte
/// value (`PER · 256` buckets, `PER · 4` KiB); a bit's sum is then the sum of
/// the buckets whose byte value has that bit set. Field addition is exact,
/// so the sums equal those of any other order.
fn bank_column_bytes<const PER: usize>(words: &[F128], eq: &[F128], acc: &mut [F128]) {
    let mut buckets = [[F128::ZERO; 256]; PER];
    for pass in 0..16 / PER {
        for b in buckets.iter_mut() {
            b.fill(F128::ZERO);
        }
        let shift = 8 * PER * pass;
        for (w, &e) in words.iter().zip(eq) {
            let x = ((w.lo as u128) | ((w.hi as u128) << 64)) >> shift;
            for (b, bucket) in buckets.iter_mut().enumerate() {
                bucket[((x >> (8 * b)) & 0xFF) as usize] += e;
            }
        }
        for (b, bucket) in buckets.iter().enumerate() {
            let byte = PER * pass + b;
            for i in 0..8 {
                let mut sum = F128::ZERO;
                for (idx, &v) in bucket.iter().enumerate() {
                    if (idx >> i) & 1 == 1 {
                        sum += v;
                    }
                }
                acc[8 * byte + i] = sum;
            }
        }
    }
}

fn column_bank(circuit: &Circuit, geo: &Geometry, packed: &[F128], eq_row: &[F128]) -> Vec<F128> {
    let registry = circuit.registry();
    let n_cols = 1usize << geo.kappa;
    // Per union column: the word index of its row 0 and its live rows.
    let mut source: Vec<Option<(usize, usize)>> = vec![None; n_cols];
    for (t, (ty, slot)) in registry
        .boolean_types()
        .iter()
        .zip(registry.slots())
        .enumerate()
    {
        let live = circuit.counts()[t].min(geo.rows);
        let col_base = slot.offset >> (7 + geo.nu);
        for w in 0..ty.useful_bits.div_ceil(WORD) {
            source[col_base + w] = Some(((slot.offset >> 7) + (w << geo.nu), live));
        }
    }
    let fuse = crate::bus_fuse_enabled();
    let bank_bytes = crate::bus_bank_bytes();
    let mut bank = vec![F128::ZERO; n_cols * WORD];
    bank.par_chunks_mut(WORD)
        .zip(source.par_iter())
        .for_each(|(acc, src)| {
            let Some((base, live)) = *src else { return };
            if fuse && live >= BANK_BYTES_MIN_ROWS && bank_bytes != 0 {
                let (words, eq) = (&packed[base..base + live], &eq_row[..live]);
                match bank_bytes {
                    4 => bank_column_bytes::<4>(words, eq, acc),
                    16 => bank_column_bytes::<16>(words, eq, acc),
                    _ => bank_column_bytes::<8>(words, eq, acc),
                }
            } else if fuse && live >= 64 {
                // Branchless 32x16 nibble bucketing (8 KiB in L1d cache): avoids
                // ~64 data-dependent bit-scan branches per 128-bit witness word.
                let mut buckets = [[F128::ZERO; 16]; 32];
                for (w, &e) in packed[base..base + live].iter().zip(eq_row) {
                    let (lo, hi) = (w.lo, w.hi);
                    for n in 0..16 {
                        buckets[n][((lo >> (4 * n)) & 0xF) as usize] += e;
                    }
                    for n in 0..16 {
                        buckets[16 + n][((hi >> (4 * n)) & 0xF) as usize] += e;
                    }
                }
                for n in 0..32 {
                    let b = &buckets[n];
                    acc[4 * n] = b[1] + b[3] + b[5] + b[7] + b[9] + b[11] + b[13] + b[15];
                    acc[4 * n + 1] = b[2] + b[3] + b[6] + b[7] + b[10] + b[11] + b[14] + b[15];
                    acc[4 * n + 2] = b[4] + b[5] + b[6] + b[7] + b[12] + b[13] + b[14] + b[15];
                    acc[4 * n + 3] = b[8] + b[9] + b[10] + b[11] + b[12] + b[13] + b[14] + b[15];
                }
            } else {
                for (w, &e) in packed[base..base + live].iter().zip(eq_row) {
                    let mut lo = w.lo;
                    while lo != 0 {
                        acc[lo.trailing_zeros() as usize] += e;
                        lo &= lo - 1;
                    }
                    let mut hi = w.hi;
                    while hi != 0 {
                        acc[64 + hi.trailing_zeros() as usize] += e;
                        hi &= hi - 1;
                    }
                }
            }
        });
    bank
}

/// What the four leaf values owe the commitment after `η`-batching: the
/// public weight of every bit column (`128·col + v`, over the Boolean
/// region's columns), the columns that carry one, and the batched static
/// part.
struct Weights {
    u: Vec<F128>,
    touched: Vec<usize>,
    stat: F128,
}

/// Build [`Weights`] at the leaf layer's point `r = (r_row, r_grp)`: side
/// `s`'s selector table has coefficient `eta[2s]`, its fingerprint table
/// `eta[2s + 1]`.
fn weights(
    circuit: &Circuit,
    bus: &BitBus,
    geo: &Geometry,
    ch: &Challenges,
    r: &[F128],
    eq_row: &[F128],
    eta: &[F128],
) -> Weights {
    weights_dual(
        circuit,
        bus,
        geo,
        ch,
        ch,
        [F128::ONE, F128::ZERO],
        [F128::ONE, F128::ZERO],
        r,
        eq_row,
        eta,
    )
}

/// [`weights`] for a linear combination `w0·P_0 + w1·P_1` of two fingerprint
/// tables on each side (`w_send` on Send, `w_recv` on Recv).
#[allow(clippy::too_many_arguments)]
fn weights_dual(
    circuit: &Circuit,
    bus: &BitBus,
    geo: &Geometry,
    ch0: &Challenges,
    ch1: &Challenges,
    w_send: [F128; 2],
    w_recv: [F128; 2],
    r: &[F128],
    eq_row: &[F128],
    eta: &[F128],
) -> Weights {
    let (r_row, r_grp) = r.split_at(geo.nu);
    let eq_grp = build_eq(r_grp);
    let mut u = vec![F128::ZERO; WORD << geo.kappa];
    let mut is_touched = vec![false; 1usize << geo.kappa];
    let mut stat = F128::ZERO;
    // Static column evaluations, each computed once.
    let mut mass: Vec<Option<F128>> = vec![None; circuit.counts().len()];
    let mut tag_evals: Vec<((usize, RowTag), F128)> = Vec::new();
    for (p, port) in bus.ports.iter().enumerate() {
        let side = matches!(port.dir, BusDirection::Recv) as usize;
        let [w0, w1] = if side == 0 { w_send } else { w_recv };
        let e = eq_grp[geo.group[p]];
        let (e_s, e_p) = (eta[2 * side] * e, eta[2 * side + 1] * e);
        let live = geo.live[p];
        let m = *mass[port.ty].get_or_insert_with(|| LiveMask::eq_prefix_sum(r_row, live));
        let mut add = |b: u32, x: F128| {
            let col = geo.col_base[p] + b as usize / WORD;
            is_touched[col] = true;
            u[col * WORD + b as usize % WORD] += x;
        };
        match port.selector {
            Some(b) => add(b, e_s),
            None => stat += e_s * m,
        }
        let mut constant = w0 * (ch0.beta + F128::ONE) + w1 * (ch1.beta + F128::ONE);
        for ((term, &g0), &g1) in port.terms.iter().zip(&ch0.gamma).zip(&ch1.gamma) {
            let g = w0 * g0 + w1 * g1;
            constant += g * term.constant;
            if let Some(tag) = term.row {
                let key = (port.ty, tag);
                let value = match tag_evals.iter().find(|(k, _)| *k == key) {
                    Some(&(_, v)) => v,
                    None => {
                        let v = eq_row[..live]
                            .iter()
                            .enumerate()
                            .fold(F128::ZERO, |a, (j, &e)| a + e * tag.value(j));
                        tag_evals.push((key, v));
                        v
                    }
                };
                stat += e_p * g * value;
            }
            let eg = e_p * g;
            for &(b, a) in &term.bits {
                add(b, eg * a);
            }
        }
        stat += e_p * constant * m;
    }
    let touched = (0..is_touched.len()).filter(|&c| is_touched[c]).collect();
    Weights { u, touched, stat }
}

/// The opening claim at the word point `(r_row, r_col)` and the in-word
/// point `(z, x_0)`.
fn opening_claim(geo: &Geometry, r_row: &[F128], r_col: &[F128], inner: &[F128], slices: &[F128]) -> ZClaim {
    let mut x_outer = Vec::with_capacity(geo.nu + geo.kappa + geo.frozen);
    x_outer.extend_from_slice(r_row);
    x_outer.extend_from_slice(r_col);
    x_outer.extend(std::iter::repeat_n(F128::ZERO, geo.frozen));
    ZClaim {
        value: claim_check(&build_claim_weights(inner[0], inner[1]), slices),
        point: QuirkyPoint {
            z_skip: SkipPoint::Phi8(inner[0]),
            x_inner_rest: vec![inner[1]],
            x_outer,
        },
    }
}

/// Prove the bit bus balances on the committed buffer `packed` (the padded
/// union buffer [`super::prove_wiring`] reads). Returns the proof in wire
/// form and the opening claim with what the opening needs to carry it.
///
/// In zero-knowledge mode (`out` padded) every message of the proof except
/// the roots and the nonces is sent as `m + h` ([`zk_layout`] gives the
/// order); the returned claim keeps the true slices and the true value,
/// since the opening's ring switch for it sends the slices in the clear.
pub(crate) fn prove_bit_bus<C: Challenger>(
    circuit: &Circuit,
    bus: &BitBus,
    packed: &[F128],
    grinding: BatchedGrinding,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> (BusProof, BitClaim) {
    let geo = Geometry::new(circuit, bus);
    let nu = geo.nu;
    // Phase trace, `WIRING_TRACE=1`, as for the wiring argument.
    let trace = std::env::var("WIRING_TRACE").is_ok();
    let mut clock = std::time::Instant::now();
    let mut phase = |label: &str| {
        if trace {
            eprintln!(
                "    [bit bus] {label}: {:7.2} ms",
                clock.elapsed().as_secs_f64() * 1e3
            );
        }
        clock = std::time::Instant::now();
    };
    // Where the dual bus extracts (fused, default memory level), extract each
    // side's selector bitmap and challenge-independent tuple coordinates once
    // and derive both the leaves and the leaf-layer tables from them. The
    // extraction reads no challenge, so it runs before the transcript moves;
    // every table value is the same field element as the per-row evaluator's.
    let n = (1usize << geo.c) * geo.rows;
    let extracted = (crate::bus_clear_extract_enabled()
        && crate::bus_fuse_enabled()
        && !(crate::low_memory() && n > 2))
        .then(|| {
            rayon::join(
                || extract_side(bus, BusDirection::Send, &geo, packed),
                || extract_side(bus, BusDirection::Recv, &geo, packed),
            )
        });
    if extracted.is_some() {
        phase("extract_sides (hoisted)");
    }
    ch.observe_label(DOMAIN_BIT_BUS);
    let mut nonces = Vec::with_capacity(geo.nonce_count(grinding));
    let beta = match grinding.fingerprint_target_for(geo.grind_entries) {
        Some(target) => {
            let (nonce, beta) = ch.grind_pow_below_and_sample_f128(target);
            nonces.push(nonce);
            beta
        }
        None => ch.sample_f128(),
    };
    phase("fingerprint grind");
    let gamma: Vec<F128> = (0..bus.width).map(|_| ch.sample_f128()).collect();
    let challenges = Challenges { beta, gamma };

    let (gkr, claim, tabs_l, tabs_r) = if let Some((ext_l, ext_r)) = extracted {
        let (leaves_l, leaves_r) = rayon::join(
            || build_leaves_from_extracted(&ext_l, &geo, &challenges),
            || build_leaves_from_extracted(&ext_r, &geo, &challenges),
        );
        phase("leaves (from extracted)");
        let (gkr, claim) = prove_leaves_outbox(leaves_l, leaves_r, grinding, out, ch)
            .expect("the wiring prover checked the pad capacity");
        phase("grand product");
        // `P` with weights `(1, 0)` is the single-fingerprint `P`: the same
        // `stat = β + 1` and coefficients `γ_k` as `PortPlan::new`.
        let w = [F128::ONE, F128::ZERO];
        let ch0 = &challenges;
        let (tabs_l, tabs_r) = rayon::join(
            || build_combined_tabs_from_extracted(ext_l, &geo, ch0, ch0, w, packed),
            || build_combined_tabs_from_extracted(ext_r, &geo, ch0, ch0, w, packed),
        );
        phase("selector and fingerprint tables (from extracted)");
        (gkr, claim, tabs_l, tabs_r)
    } else {
        // Each side parallelizes only over its own groups, so the two sides
        // run side by side; both sides' tables are alive together either way.
        let ((tabs_l, leaves_l), (tabs_r, leaves_r)) = rayon::join(
            || build_side(bus, BusDirection::Send, &geo, &challenges, packed),
            || build_side(bus, BusDirection::Recv, &geo, &challenges, packed),
        );
        phase("selector and fingerprint tables");
        let (gkr, claim) = prove_leaves_outbox(leaves_l, leaves_r, grinding, out, ch)
            .expect("the wiring prover checked the pad capacity");
        phase("grand product");
        (gkr, claim, tabs_l, tabs_r)
    };

    let lambda = sample(ch, grinding.lambda_bits, &mut nonces);
    // The fused leaf layer sends the same round messages (same sums, fewer
    // passes over the tables), as on the dual bus.
    let leaf_layer = if crate::bus_fuse_enabled() {
        prove_leaf_layer_fused::<C>
    } else {
        prove_leaf_layer::<C>
    };
    let (leaf_rounds, r, leaf_values) = leaf_layer(
        tabs_l,
        tabs_r,
        &geo,
        &claim.rho,
        lambda,
        grinding.round_bits,
        &mut nonces,
        out,
        ch,
    );
    let leaf_values = leaf_values.map(|v| out.send(v));
    ch.observe_f128_slice(&leaf_values);
    let eta = sample_vec(ch, grinding.lambda_bits, 4, &mut nonces);
    phase("leaf layer");

    let eq_row = build_eq(&r[..nu]);
    let mut t = column_bank(circuit, &geo, packed, &eq_row);
    phase("column bit-bank");
    let bank = {
        let mut bank = t.clone();
        bank.resize(WORD << (geo.kappa + geo.frozen), F128::ZERO);
        bank
    };
    let mut u = weights(circuit, bus, &geo, &challenges, &r, &eq_row, &eta).u;
    // The fused column rounds send the same messages, folding and computing
    // the next message in one pass.
    let (column_rounds, r_col, slices) = if crate::bus_fuse_enabled() {
        prove_column_rounds_fused(u, t, geo.kappa, grinding.round_bits, &mut nonces, out, ch)
    } else {
        let mut column_rounds = Vec::with_capacity(geo.kappa);
        let mut r_col = Vec::with_capacity(geo.kappa);
        for _ in 0..geo.kappa {
            let msg = u
                .par_chunks(2 * WORD)
                .zip(t.par_chunks(2 * WORD))
                .map(|(u, t)| {
                    let (mut one, mut inf) = (F128::ZERO, F128::ZERO);
                    for v in 0..WORD {
                        one += u[WORD + v] * t[WORD + v];
                        inf += (u[v] + u[WORD + v]) * (t[v] + t[WORD + v]);
                    }
                    (one, inf)
                })
                .reduce(
                    || (F128::ZERO, F128::ZERO),
                    |a, b| (a.0 + b.0, a.1 + b.1),
                );
            let msg = (out.send(msg.0), out.send(msg.1));
            ch.observe_f128(msg.0);
            ch.observe_f128(msg.1);
            let ri = sample(ch, grinding.round_bits, &mut nonces);
            column_rounds.push(msg);
            r_col.push(ri);
            for buf in [&mut u, &mut t] {
                let half = buf.len() / 2;
                for x in 0..half / WORD {
                    for v in 0..WORD {
                        let (a0, a1) = (buf[2 * x * WORD + v], buf[(2 * x + 1) * WORD + v]);
                        buf[x * WORD + v] = a0 + ri * (a0 + a1);
                    }
                }
                buf.truncate(half);
            }
        }
        (column_rounds, r_col, t)
    };
    phase("weights and column sumcheck");
    let sent_slices: Vec<F128> = slices.iter().map(|&v| out.send(v)).collect();
    ch.observe_f128_slice(&sent_slices);
    let inner = sample_vec(ch, inner_point_bits(grinding), 2, &mut nonces);
    let claim = opening_claim(&geo, &r[..nu], &r_col, &inner, &slices);
    let proof = BitBusProof {
        gkr,
        leaf_rounds,
        leaf_values,
        column_rounds,
        slices: sent_slices,
        nonces,
    };
    (
        proof.into_wire(),
        BitClaim {
            claim,
            slices,
            bank,
        },
    )
}

/// Replay the bit bus and return its opening claim. The claim is only as
/// good as the opening that checks it.
///
/// Messages are read through `inbox` in the order of [`zk_layout`], tests go
/// to `checks` and the leaf layer's two products to `products`, as in
/// [`super::verify_wiring_claims_in_mode`]. The claim's value is
/// `Σ_v w_v·ŝ_v` over the received slices (an affine form in
/// zero-knowledge mode, which the caller ties to the opening's value).
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_bit_bus<C, I, S, P>(
    circuit: &Circuit,
    bus: &BitBus,
    wire: &BusProof,
    grinding: BatchedGrinding,
    ch: &mut C,
    inbox: &mut I,
    checks: &mut S,
    products: &mut P,
) -> Result<(QuirkyPoint, I::Value), WiringError>
where
    C: Challenger,
    I: MsgInbox,
    S: ConstraintSink<I::Value>,
    P: ProductSink<I::Value>,
{
    let geo = Geometry::new(circuit, bus);
    let nu = geo.nu;
    let mu = nu + geo.c;
    let proof = BitBusProof::from_wire(wire, mu, geo.kappa).ok_or(WiringError::MalformedProof)?;
    if proof.nonces.len() != geo.nonce_count(grinding) {
        return Err(GRINDING);
    }
    let mut nonces = Nonces {
        nonces: &proof.nonces,
        next: 0,
    };
    ch.observe_label(DOMAIN_BIT_BUS);
    let beta = match grinding.fingerprint_target_for(geo.grind_entries) {
        Some(target) => {
            let nonce = nonces.take()?;
            ch.verify_pow_below_and_sample_f128(nonce, target)
                .ok_or(GRINDING)?
        }
        None => ch.sample_f128(),
    };
    let gamma: Vec<F128> = (0..bus.width).map(|_| ch.sample_f128()).collect();
    let challenges = Challenges { beta, gamma };

    let claim = verify_leaves_in_mode(mu, &proof.gkr, grinding, ch, inbox, checks, products)
        .map_err(WiringError::BusGkr)?;
    let pad = WiringError::Pad;

    // The leaf layer: each side's leaf MLE is `1 + Σ_y eq(ρ, y)·(S·P)(y)`.
    let lambda = nonces.sample(ch, grinding.lambda_bits)?;
    let mut running = (claim.lhs + F128::ONE) + (claim.rhs + F128::ONE) * lambda;
    let mut r = Vec::with_capacity(mu);
    for (&(g1_sent, g_inf_sent), &e) in proof.leaf_rounds.iter().zip(&claim.rho) {
        let g1 = inbox.receive(g1_sent).map_err(pad)?;
        let g_inf = inbox.receive(g_inf_sent).map_err(pad)?;
        ch.observe_f128(g1_sent);
        ch.observe_f128(g_inf_sent);
        let ri = nonces.sample(ch, grinding.round_bits)?;
        running = eq_round(running, e, g1, g_inf, ri)?;
        r.push(ri);
    }
    let leaf_values = inbox
        .receive_slice(&proof.leaf_values)
        .map_err(pad)?;
    let [s_l, p_l, s_r, p_r] = [0, 1, 2, 3].map(|i| leaf_values[i].clone());
    ch.observe_f128_slice(&proof.leaf_values);
    let send = products
        .product(&s_l, &p_l, LEAF_PRODUCT_LABELS[0])
        .map_err(pad)?;
    let recv = products
        .product(&s_r, &p_r, LEAF_PRODUCT_LABELS[1])
        .map_err(pad)?;
    wiring_check(
        checks,
        &running,
        &(send + recv * lambda),
        "bit bus leaf layer",
        WiringError::BusGkr(ProductGkrError::LayerCheckFailed),
    )?;

    // The four values against the committed bit columns at `r_row`.
    let eta = nonces.sample_vec(ch, grinding.lambda_bits, 4)?;
    let eq_row = build_eq(&r[..nu]);
    let w = weights(circuit, bus, &geo, &challenges, &r, &eq_row, &eta);
    let mut running = leaf_values
        .into_iter()
        .zip(&eta)
        .fold(I::Value::from_public(w.stat), |acc, (v, &e)| acc + v * e);
    let mut r_col = Vec::with_capacity(geo.kappa);
    for &(g1_sent, g_inf_sent) in &proof.column_rounds {
        let g1 = inbox.receive(g1_sent).map_err(pad)?;
        let g_inf = inbox.receive(g_inf_sent).map_err(pad)?;
        ch.observe_f128(g1_sent);
        ch.observe_f128(g_inf_sent);
        let ri = nonces.sample(ch, grinding.round_bits)?;
        running = plain_round(running, g1, g_inf, ri);
        r_col.push(ri);
    }
    let slices = inbox.receive_slice(&proof.slices).map_err(pad)?;
    ch.observe_f128_slice(&proof.slices);
    let eq_col = build_eq(&r_col);
    // `Σ_col eq(r_col, col)·Σ_v U[col][v]·ŝ_v`, as one public weight per slice.
    let mut slice_weight = [F128::ZERO; WORD];
    for &col in &w.touched {
        for (acc, &u) in slice_weight
            .iter_mut()
            .zip(&w.u[col * WORD..(col + 1) * WORD])
        {
            *acc += eq_col[col] * u;
        }
    }
    let expect = combine(&slice_weight, &slices);
    wiring_check(
        checks,
        &running,
        &expect,
        "bit bus columns",
        WiringError::BusRecombination,
    )?;
    let inner = nonces.sample_vec(ch, inner_point_bits(grinding), 2)?;
    debug_assert_eq!(nonces.next, proof.nonces.len());
    let point = opening_claim(&geo, &r[..nu], &r_col, &inner, &proof.slices).point;
    let value = combine(&build_claim_weights(inner[0], inner[1]), &slices);
    Ok((point, value))
}

/// `Σ_v w_v·s_v` for public weights `w`.
fn combine<V: MsgValue>(w: &[F128], s: &[V]) -> V {
    w.iter()
        .zip(s)
        .fold(V::zero(), |acc, (&w, s)| acc + s.clone() * w)
}

/// Dual-fingerprint zero-knowledge bit-bus prover: samples two independent
/// `(β, γ_1..γ_w)` tuples over `F_{2^128}` without fingerprint PoW, reduces
/// both grand products in lockstep to one shared point `ρ`, and linearly
/// combines the two fingerprint tables before the leaf-layer sumcheck so the
/// leaf sumcheck, column sumcheck, bit slices, and single ring-switched
/// opening claim run once.
pub(crate) fn prove_bit_bus_zk_dual<C: Challenger>(
    circuit: &Circuit,
    bus: &BitBus,
    packed: &[F128],
    grinding: BatchedGrinding,
    out: &mut Outbox<'_, '_>,
    ch: &mut C,
) -> (BusProofZk, BitClaim) {
    assert_eq!(
        grinding.fingerprint_bits, 0,
        "dual-fingerprint bit bus uses algebraic soundness without fingerprint PoW"
    );
    let geo = Geometry::new(circuit, bus);
    let nu = geo.nu;
    let rows = geo.rows;
    let groups = 1usize << geo.c;
    let trace = std::env::var("WIRING_TRACE").is_ok();
    let mut clock = std::time::Instant::now();
    let mut phase = |label: &str| {
        if trace {
            eprintln!(
                "    [bit bus dual] {label}: {:7.2} ms",
                clock.elapsed().as_secs_f64() * 1e3
            );
        }
        clock = std::time::Instant::now();
    };

    let n = groups * rows;
    let low_mem = crate::low_memory() && n > 2;
    let fuse = crate::bus_fuse_enabled();
    let stream_leaves = crate::bus_stream_enabled();

    // At default memory level under `bus_fuse_enabled()`, extract each port's
    // selector bitmap and challenge-independent tuple coordinates in one
    // column-streamed L1-tiled pass over `packed`, reusing them for both the
    // dual grand product and post-GKR combined leaf tables.
    let extracted = if fuse && !low_mem {
        let prof = crate::bus_prof_enabled();
        let t_ext = prof.then(std::time::Instant::now);
        let cpu0 = if prof { crate::process_cpu_ns() } else { None };
        let pair = rayon::join(
            || extract_side(bus, BusDirection::Send, &geo, packed),
            || extract_side(bus, BusDirection::Recv, &geo, packed),
        );
        if let Some(t0) = t_ext {
            let wall_ns = t0.elapsed().as_nanos() as u64;
            let cpu_ns = cpu0
                .and_then(|c0| crate::process_cpu_ns().map(|c1| c1.saturating_sub(c0)))
                .unwrap_or(0);
            let busy = if wall_ns > 0 {
                (cpu_ns as f64) / (wall_ns as f64)
            } else {
                0.0
            };
            eprintln!(
                "    [bus-prof extract TOTAL] wall={:.2} ms cpu={:.2} ms busy_threads={busy:.2}",
                wall_ns as f64 / 1e6,
                cpu_ns as f64 / 1e6,
            );
        }
        phase("extract_sides (hoisted)");
        if std::env::var("FLOCK_BUS_ONES_STAT").is_ok_and(|v| v == "1") {
            print_ones_stat("send", &pair.0, rows);
            print_ones_stat("recv", &pair.1, rows);
        }
        Some(pair)
    } else {
        None
    };

    ch.observe_label(DOMAIN_BIT_BUS);
    let mut nonces = Vec::with_capacity(geo.nonce_count_dual(grinding));
    let w = bus.width;
    let fp = ch.sample_f128_vec(2 * (1 + w));
    let ch0 = Challenges {
        beta: fp[0],
        gamma: fp[1..1 + w].to_vec(),
    };
    let ch1 = Challenges {
        beta: fp[1 + w],
        gamma: fp[2 + w..].to_vec(),
    };

    let (gkr, claim) = if let Some((ref ext_l, ref ext_r)) = extracted {
        if stream_leaves {
            let vleaves = ExtractedDualLeaves::new(ext_l, ext_r, &geo, &ch0, &ch1);
            prove_virtual_leaves_dual_outbox_opts(
                &vleaves,
                crate::bus_vlayer1_enabled(),
                grinding,
                out,
                ch,
            )
            .expect("the wiring prover checked the pad capacity")
        } else {
            let ((leaves_l0, leaves_l1), (leaves_r0, leaves_r1)) = rayon::join(
                || build_leaves_dual_from_extracted(ext_l, &geo, &ch0, &ch1),
                || build_leaves_dual_from_extracted(ext_r, &geo, &ch0, &ch1),
            );
            phase("build_leaves_dual (from extracted)");
            let mut p1 = Some((leaves_l1, leaves_r1));
            prove_leaves_dual_outbox_with(
                n,
                || (leaves_l0, leaves_r0),
                || p1.take().expect("built once"),
                false,
                grinding,
                out,
                ch,
            )
            .expect("the wiring prover checked the pad capacity")
        }
    } else if fuse {
        let vleaves = BusVirtualDualLeaves::new(bus, &geo, &ch0, &ch1, packed);
        phase("build virtual leaf plans");
        prove_virtual_leaves_dual_outbox(&vleaves, grinding, out, ch)
            .expect("the wiring prover checked the pad capacity")
    } else if low_mem {
        prove_leaves_dual_outbox_with(
            n,
            || {
                rayon::join(
                    || build_leaves_only(bus, BusDirection::Send, &geo, &ch0, packed),
                    || build_leaves_only(bus, BusDirection::Recv, &geo, &ch0, packed),
                )
            },
            || {
                rayon::join(
                    || build_leaves_only(bus, BusDirection::Send, &geo, &ch1, packed),
                    || build_leaves_only(bus, BusDirection::Recv, &geo, &ch1, packed),
                )
            },
            true,
            grinding,
            out,
            ch,
        )
        .expect("the wiring prover checked the pad capacity")
    } else {
        let ((leaves_l0, leaves_l1), (leaves_r0, leaves_r1)) = rayon::join(
            || build_leaves_dual(bus, BusDirection::Send, &geo, &ch0, &ch1, packed),
            || build_leaves_dual(bus, BusDirection::Recv, &geo, &ch0, &ch1, packed),
        );
        phase("build_leaves_dual");
        let mut p1 = Some((leaves_l1, leaves_r1));
        prove_leaves_dual_outbox_with(
            n,
            || (leaves_l0, leaves_r0),
            || p1.take().expect("built once"),
            false,
            grinding,
            out,
            ch,
        )
        .expect("the wiring prover checked the pad capacity")
    };
    phase("grand product (dual)");

    let lam = sample_vec(ch, grinding.lambda_bits, 3, &mut nonces);
    let [lam_r0, lam_l1, lam_r1] = [lam[0], lam[1], lam[2]];
    let (tabs_l, tabs_r) = if let Some((ext_l, ext_r)) = extracted {
        rayon::join(
            || build_combined_tabs_from_extracted(ext_l, &geo, &ch0, &ch1, [F128::ONE, lam_l1], packed),
            || build_combined_tabs_from_extracted(ext_r, &geo, &ch0, &ch1, [lam_r0, lam_r1], packed),
        )
    } else if fuse {
        rayon::join(
            || build_combined_tabs_fast(bus, BusDirection::Send, &geo, &ch0, &ch1, [F128::ONE, lam_l1], packed),
            || build_combined_tabs_fast(bus, BusDirection::Recv, &geo, &ch0, &ch1, [lam_r0, lam_r1], packed),
        )
    } else {
        rayon::join(
            || build_combined_tabs(bus, BusDirection::Send, &geo, &ch0, &ch1, [F128::ONE, lam_l1], packed),
            || build_combined_tabs(bus, BusDirection::Recv, &geo, &ch0, &ch1, [lam_r0, lam_r1], packed),
        )
    };
    phase("build_combined_tabs");

    let (leaf_rounds, r, leaf_values) = if fuse {
        prove_leaf_layer_fused(
            tabs_l,
            tabs_r,
            &geo,
            &claim.rho,
            F128::ONE,
            grinding.round_bits,
            &mut nonces,
            out,
            ch,
        )
    } else {
        prove_leaf_layer(
            tabs_l,
            tabs_r,
            &geo,
            &claim.rho,
            F128::ONE,
            grinding.round_bits,
            &mut nonces,
            out,
            ch,
        )
    };
    let leaf_values = leaf_values.map(|v| out.send(v));
    ch.observe_f128_slice(&leaf_values);
    let eta = sample_vec(ch, grinding.lambda_bits, 4, &mut nonces);
    phase("leaf layer");

    let eq_row = build_eq(&r[..nu]);
    let mut t = column_bank(circuit, &geo, packed, &eq_row);
    phase("column bit-bank");
    let bank = {
        let mut bank = t.clone();
        bank.resize(WORD << (geo.kappa + geo.frozen), F128::ZERO);
        bank
    };
    let mut u = weights_dual(
        circuit,
        bus,
        &geo,
        &ch0,
        &ch1,
        [F128::ONE, lam_l1],
        [lam_r0, lam_r1],
        &r,
        &eq_row,
        &eta,
    )
    .u;
    let (column_rounds, r_col, slices) = if fuse {
        prove_column_rounds_fused(u, t, geo.kappa, grinding.round_bits, &mut nonces, out, ch)
    } else {
        let mut column_rounds = Vec::with_capacity(geo.kappa);
        let mut r_col = Vec::with_capacity(geo.kappa);
        for _ in 0..geo.kappa {
            let msg = u
                .par_chunks(2 * WORD)
                .zip(t.par_chunks(2 * WORD))
                .map(|(u, t)| {
                    let (mut one, mut inf) = (F128::ZERO, F128::ZERO);
                    for v in 0..WORD {
                        one += u[WORD + v] * t[WORD + v];
                        inf += (u[v] + u[WORD + v]) * (t[v] + t[WORD + v]);
                    }
                    (one, inf)
                })
                .reduce(
                    || (F128::ZERO, F128::ZERO),
                    |a, b| (a.0 + b.0, a.1 + b.1),
                );
            let msg = (out.send(msg.0), out.send(msg.1));
            ch.observe_f128(msg.0);
            ch.observe_f128(msg.1);
            let ri = sample(ch, grinding.round_bits, &mut nonces);
            column_rounds.push(msg);
            r_col.push(ri);
            for buf in [&mut u, &mut t] {
                let half = buf.len() / 2;
                for x in 0..half / WORD {
                    for v in 0..WORD {
                        let (a0, a1) = (buf[2 * x * WORD + v], buf[(2 * x + 1) * WORD + v]);
                        buf[x * WORD + v] = a0 + ri * (a0 + a1);
                    }
                }
                buf.truncate(half);
            }
        }
        (column_rounds, r_col, t)
    };
    phase("weights and column sumcheck");
    let sent_slices: Vec<F128> = slices.iter().map(|&v| out.send(v)).collect();
    ch.observe_f128_slice(&sent_slices);
    let inner = sample_vec(ch, inner_point_bits(grinding), 2, &mut nonces);
    let claim = opening_claim(&geo, &r[..nu], &r_col, &inner, &slices);
    let proof = BitBusProofZk {
        gkr,
        leaf_rounds,
        leaf_values,
        column_rounds,
        slices: sent_slices,
        nonces,
    };
    (
        proof.into_wire(),
        BitClaim {
            claim,
            slices,
            bank,
        },
    )
}

/// Verifier counterpart of [`prove_bit_bus_zk_dual`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_bit_bus_zk_dual<C, I, S, P>(
    circuit: &Circuit,
    bus: &BitBus,
    wire: &BusProofZk,
    grinding: BatchedGrinding,
    ch: &mut C,
    inbox: &mut I,
    checks: &mut S,
    products: &mut P,
) -> Result<(QuirkyPoint, I::Value), WiringError>
where
    C: Challenger,
    I: MsgInbox,
    S: ConstraintSink<I::Value>,
    P: ProductSink<I::Value>,
{
    let geo = Geometry::new(circuit, bus);
    let nu = geo.nu;
    let mu = nu + geo.c;
    let proof = BitBusProofZk::from_wire(wire, mu, geo.kappa).ok_or(WiringError::MalformedProof)?;
    if grinding.fingerprint_bits != 0 || proof.nonces.len() != geo.nonce_count_dual(grinding) {
        return Err(GRINDING);
    }
    let mut nonces = Nonces {
        nonces: &proof.nonces,
        next: 0,
    };
    ch.observe_label(DOMAIN_BIT_BUS);
    let w_bus = bus.width;
    let fp = ch.sample_f128_vec(2 * (1 + w_bus));
    let ch0 = Challenges {
        beta: fp[0],
        gamma: fp[1..1 + w_bus].to_vec(),
    };
    let ch1 = Challenges {
        beta: fp[1 + w_bus],
        gamma: fp[2 + w_bus..].to_vec(),
    };
    let gamma_sum0 = ch0.gamma.iter().copied().fold(F128::ZERO, |a, b| a + b);
    let gamma_sum1 = ch1.gamma.iter().copied().fold(F128::ZERO, |a, b| a + b);
    if gamma_sum0.is_zero()
        || gamma_sum1.is_zero()
        || ch0.beta * gamma_sum1 == ch1.beta * gamma_sum0
    {
        return Err(WiringError::BusGkr(ProductGkrError::ZeroProduct));
    }

    let claim = verify_leaves_dual_in_mode(mu, &proof.gkr, grinding, ch, inbox, checks, products)
        .map_err(WiringError::BusGkr)?;
    let pad = WiringError::Pad;

    let lam = nonces.sample_vec(ch, grinding.lambda_bits, 3)?;
    let [lam_r0, lam_l1, lam_r1] = [lam[0], lam[1], lam[2]];
    let mut running = (claim.lhs + F128::ONE)
        + (claim.rhs + F128::ONE) * lam_r0
        + (claim.lhs2 + F128::ONE) * lam_l1
        + (claim.rhs2 + F128::ONE) * lam_r1;
    let mut r = Vec::with_capacity(mu);
    for (&(g1_sent, g_inf_sent), &e) in proof.leaf_rounds.iter().zip(&claim.rho) {
        let g1 = inbox.receive(g1_sent).map_err(pad)?;
        let g_inf = inbox.receive(g_inf_sent).map_err(pad)?;
        ch.observe_f128(g1_sent);
        ch.observe_f128(g_inf_sent);
        let ri = nonces.sample(ch, grinding.round_bits)?;
        running = eq_round(running, e, g1, g_inf, ri)?;
        r.push(ri);
    }
    let leaf_values = inbox.receive_slice(&proof.leaf_values).map_err(pad)?;
    let [s_l, p_l, s_r, p_r] = [0, 1, 2, 3].map(|i| leaf_values[i].clone());
    ch.observe_f128_slice(&proof.leaf_values);
    let send = products
        .product(&s_l, &p_l, LEAF_PRODUCT_LABELS[0])
        .map_err(pad)?;
    let recv = products
        .product(&s_r, &p_r, LEAF_PRODUCT_LABELS[1])
        .map_err(pad)?;
    wiring_check(
        checks,
        &running,
        &(send + recv),
        "bit bus leaf layer",
        WiringError::BusGkr(ProductGkrError::LayerCheckFailed),
    )?;

    let eta = nonces.sample_vec(ch, grinding.lambda_bits, 4)?;
    let eq_row = build_eq(&r[..nu]);
    let w = weights_dual(
        circuit,
        bus,
        &geo,
        &ch0,
        &ch1,
        [F128::ONE, lam_l1],
        [lam_r0, lam_r1],
        &r,
        &eq_row,
        &eta,
    );
    let mut running = leaf_values
        .into_iter()
        .zip(&eta)
        .fold(I::Value::from_public(w.stat), |acc, (v, &e)| acc + v * e);
    let mut r_col = Vec::with_capacity(geo.kappa);
    for &(g1_sent, g_inf_sent) in &proof.column_rounds {
        let g1 = inbox.receive(g1_sent).map_err(pad)?;
        let g_inf = inbox.receive(g_inf_sent).map_err(pad)?;
        ch.observe_f128(g1_sent);
        ch.observe_f128(g_inf_sent);
        let ri = nonces.sample(ch, grinding.round_bits)?;
        running = plain_round(running, g1, g_inf, ri);
        r_col.push(ri);
    }
    let slices = inbox.receive_slice(&proof.slices).map_err(pad)?;
    ch.observe_f128_slice(&proof.slices);
    let eq_col = build_eq(&r_col);
    let mut slice_weight = [F128::ZERO; WORD];
    for &col in &w.touched {
        for (acc, &u) in slice_weight
            .iter_mut()
            .zip(&w.u[col * WORD..(col + 1) * WORD])
        {
            *acc += eq_col[col] * u;
        }
    }
    let expect = combine(&slice_weight, &slices);
    wiring_check(
        checks,
        &running,
        &expect,
        "bit bus columns",
        WiringError::BusRecombination,
    )?;
    let inner = nonces.sample_vec(ch, inner_point_bits(grinding), 2)?;
    debug_assert_eq!(nonces.next, proof.nonces.len());
    let point = opening_claim(&geo, &r[..nu], &r_col, &inner, &proof.slices).point;
    let value = combine(&build_claim_weights(inner[0], inner[1]), &slices);
    Ok((point, value))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        challenger::FsChallenger,
        circuit::{prove_wiring_claims_with_grinding, verify_wiring_claims_with_grinding},
        element_r1cs::ElementTableBuilder,
        r1cs::SparseBinaryMatrix,
        schedule::{IoWord, Registry, TableClass, TableType},
        test_rng::Rng,
    };

    const NU: usize = 3;

    fn bool_ty(k_log: usize, useful_bits: usize) -> TableType {
        let stub = || SparseBinaryMatrix::new(0, 0, Vec::new());
        TableType {
            k_log,
            useful_bits,
            a_0: stub(),
            b_0: stub(),
            c_0: stub(),
            const_pin: None,
            class: TableClass::Boolean,
            io_schema: Vec::new(),
            zeroed_word_cols: Vec::new(),
        }
    }

    /// Two Boolean types of different widths; with `element`, an element
    /// type behind them, so a word point of the Boolean region is lifted by
    /// frozen zero coordinates.
    fn registry(element: bool) -> Registry {
        let mut types = vec![bool_ty(9, 400), bool_ty(8, 200)];
        if element {
            let mut b = ElementTableBuilder::new(2);
            b.free_wire(0).free_wire(1).mult(2, 0, 1);
            types.push(
                TableType::element(Arc::new(b.build().expect("a valid block")))
                    .with_io_schema(vec![IoWord::input(0), IoWord::output(2)]),
            );
        }
        Registry::new(types, NU)
    }

    fn range(first: u32, len: u32) -> std::ops::Range<u32> {
        first..first + len
    }

    /// Width 2, `(key, value)`. Type 0 sends through two selected ports and
    /// one port without a selector (keyed by a row tag plus a constant);
    /// type 1 receives through three selected ports. Fields cross the
    /// 64-bit and the 128-bit boundaries of their words.
    fn bus() -> BitBus {
        let port = |ty, dir, selector, key: BitTerm, value: BitTerm| BitPort {
            ty,
            dir,
            selector,
            terms: vec![key, value],
        };
        let int = |first, len| BitTerm::integer(range(first, len), 0);
        let tag = RowTag {
            offset: 0,
            div: 1,
            modulo: 0,
        };
        BitBus {
            width: 2,
            ports: vec![
                port(
                    0,
                    BusDirection::Send,
                    Some(300),
                    int(120, 16),
                    int(56, 16).and(
                        range(200, 10)
                            .enumerate()
                            .map(|(i, b)| (b, monomial(16 + i as u32))),
                    ),
                ),
                port(0, BusDirection::Send, Some(301), int(140, 16), int(160, 26)),
                port(1, BusDirection::Recv, Some(0), int(1, 16), int(20, 26)),
                port(1, BusDirection::Recv, Some(100), int(101, 16), int(120, 26)),
                port(
                    0,
                    BusDirection::Send,
                    None,
                    BitTerm::constant(monomial(20)).with_row(tag),
                    int(310, 10),
                ),
                port(1, BusDirection::Recv, Some(150), int(151, 21), int(180, 10)),
            ],
        }
    }

    fn circuit(reg: &Registry, bus: BitBus) -> Circuit {
        let mut counts = vec![5, 6];
        counts.resize(reg.num_types(), 4);
        Circuit::new(reg, counts, 0, Vec::new())
            .unwrap()
            .with_bit_bus(bus)
            .expect("a valid bit bus")
    }

    /// Write `len` bits of `value` at bit `first` of row `j` of type `ty`.
    fn put(packed: &mut [F128], reg: &Registry, ty: usize, j: usize, first: u32, len: u32, value: u64) {
        for i in 0..len {
            let b = (first + i) as usize;
            let w = &mut packed[(reg.slots()[ty].offset >> 7) + ((b / WORD) << NU) + j];
            let (word, v) = if b % WORD < 64 {
                (&mut w.lo, b % WORD)
            } else {
                (&mut w.hi, b % WORD - 64)
            };
            *word = *word & !(1 << v) | (value >> i & 1) << v;
        }
    }

    /// A balanced witness over random background bits: a random subset of
    /// the selected send slots, received at random receive slots.
    fn witness(circuit: &Circuit, reg: &Registry, rng: &mut Rng) -> Vec<F128> {
        let mut packed = vec![F128::ZERO; 1usize << (reg.m_total() - 7)];
        for ty in 0..2 {
            let words = reg.types()[ty].useful_bits.div_ceil(WORD);
            for w in 0..words {
                for j in 0..circuit.counts()[ty] {
                    packed[(reg.slots()[ty].offset >> 7) + (w << NU) + j] = rng.f128();
                }
            }
        }
        // (selector, key field, value fields) of the selected ports.
        let send = [(300, 120, vec![(56, 16), (200, 10)]), (301, 140, vec![(160, 26)])];
        let recv = [(0, 1, 20), (100, 101, 120)];
        let mut sent = Vec::new();
        for (sel, key, value) in &send {
            for j in 0..5 {
                let on = rng.bit();
                put(&mut packed, reg, 0, j, *sel, 1, on as u64);
                if on {
                    let (k, v) = (rng.next_u64() & 0xFFFF, rng.next_u64() & 0x3FF_FFFF);
                    put(&mut packed, reg, 0, j, *key, 16, k);
                    let mut rest = v;
                    for &(first, len) in value {
                        put(&mut packed, reg, 0, j, first, len, rest);
                        rest >>= len;
                    }
                    sent.push((k, v));
                }
            }
        }
        let order = rng.permutation(12);
        for (slot, &at) in order.iter().enumerate() {
            let (sel, key, value) = recv[at / 6];
            let j = at % 6;
            put(&mut packed, reg, 1, j, sel, 1, (slot < sent.len()) as u64);
            if let Some(&(k, v)) = sent.get(slot) {
                put(&mut packed, reg, 1, j, key, 16, k);
                put(&mut packed, reg, 1, j, value, 26, v);
            }
        }
        // The port without a selector sends `(2^20 + j, value)` from every
        // live row; five of the six receiving rows take them.
        let rows = rng.permutation(6);
        put(&mut packed, reg, 1, rows[5], 150, 1, 0);
        for j in 0..5 {
            let v = rng.next_u64() & 0x3FF;
            put(&mut packed, reg, 0, j, 310, 10, v);
            put(&mut packed, reg, 1, rows[j], 150, 1, 1);
            put(&mut packed, reg, 1, rows[j], 151, 21, 1 << 20 | j as u64);
            put(&mut packed, reg, 1, rows[j], 180, 10, v);
        }
        packed
    }

    fn sorted(mut tuples: Vec<Vec<F128>>) -> Vec<Vec<(u64, u64)>> {
        tuples.sort_by_key(|t| t.iter().map(|x| (x.hi, x.lo)).collect::<Vec<_>>());
        tuples
            .into_iter()
            .map(|t| t.iter().map(|x| (x.hi, x.lo)).collect())
            .collect()
    }

    fn balanced(circuit: &Circuit, packed: &[F128]) -> bool {
        let bus = circuit.bit_bus().unwrap();
        sorted(bus.tuples(circuit, packed, BusDirection::Send))
            == sorted(bus.tuples(circuit, packed, BusDirection::Recv))
    }

    fn roundtrip(
        circuit: &Circuit,
        packed: &[F128],
        grinding: BatchedGrinding,
    ) -> Result<(ZClaim, BitClaim), WiringError> {
        let mut ch = FsChallenger::new(b"bit-bus-unit");
        let (proof, claims, bit) =
            prove_wiring_claims_with_grinding(circuit, packed, &[], grinding, &mut ch);
        let bit = bit.expect("a bit claim");
        let mut ch = FsChallenger::new(b"bit-bus-unit");
        let (out, claim) = verify_wiring_claims_with_grinding(circuit, &[], &proof, grinding, &mut ch)?;
        assert_eq!(out.len(), claims.len());
        Ok((claim.expect("a bit claim"), bit))
    }

    /// The claim's value from the committed buffer itself: the bit-slice
    /// evaluations at the word point, combined at the in-word point.
    fn direct_claim(packed: &[F128], claim: &ZClaim) -> (F128, Vec<F128>) {
        let eq = build_eq(&claim.point.x_outer);
        assert_eq!(eq.len(), packed.len());
        let slices: Vec<F128> = (0..WORD)
            .map(|v| {
                eq.iter().zip(packed).fold(F128::ZERO, |acc, (&e, w)| {
                    let bit = (if v < 64 { w.lo >> v } else { w.hi >> (v - 64) }) & 1;
                    if bit == 1 { acc + e } else { acc }
                })
            })
            .collect();
        let SkipPoint::Phi8(z) = claim.point.z_skip else {
            panic!("a φ8 point")
        };
        let weights = build_claim_weights(z, claim.point.x_inner_rest[0]);
        (claim_check(&weights, &slices), slices)
    }

    /// A balanced witness verifies, with and without grinding and with an
    /// element region behind the Boolean one, and the opening claim is the
    /// committed buffer's evaluation.
    #[test]
    fn roundtrip_and_opening_claim() {
        for (seed, element) in [(1u64, false), (2, true), (3, false), (4, true)] {
            let reg = registry(element);
            let circuit = circuit(&reg, bus());
            let mut rng = Rng::new(0xB17_B05 + seed);
            let packed = witness(&circuit, &reg, &mut rng);
            assert!(balanced(&circuit, &packed));
            for grinding in [BatchedGrinding::disabled(), BatchedGrinding::per_challenge_128()] {
                let (claim, bit) =
                    roundtrip(&circuit, &packed, grinding).expect("a balanced bus verifies");
                assert_eq!(claim, bit.claim, "prover and verifier agree on the claim");
                assert_eq!(claim.point.x_outer.len(), reg.m_total() - 7);
                let (value, slices) = direct_claim(&packed, &claim);
                assert_eq!(slices, bit.slices, "the slices are the committed ones");
                assert_eq!(value, claim.value, "the claim is the committed evaluation");
                // The bank is the per-column split of the slices.
                assert_eq!(bit.bank.len(), WORD << (reg.m_total() - 7 - NU));
            }
        }
    }

    /// Zero-knowledge mode on the bit bus: zero pads are the clear proof,
    /// the padded replay's constraints hold, its claim value is the true one,
    /// every padded message (grand product, leaf layer, leaf values, column
    /// rounds, slices) is bound, with and without grinding; an unbalanced
    /// witness is still rejected at the clear roots.
    #[test]
    fn zero_knowledge_mode() {
        let reg = registry(false);
        let circuit = circuit(&reg, bus());
        let mut rng = Rng::new(0xB17_2C01);
        let packed = witness(&circuit, &reg, &mut rng);
        let coins = || crate::challenger::RandomChallenger::new(0xB17_2C02);
        for grinding in [BatchedGrinding::disabled(), BatchedGrinding::per_challenge_128()] {
            crate::circuit::zk_support::check(&circuit, &packed, grinding, coins)
                .expect("a balanced bit bus replays");
        }
        let (pads, products) = zk_layout(&circuit, circuit.bit_bus().unwrap());
        let geo = Geometry::new(&circuit, circuit.bit_bus().unwrap());
        let mu = geo.nu + geo.c;
        assert_eq!(products.len(), 2 * mu + 2);
        assert_eq!(pads, leaves_pad_count(mu) + 2 * mu + 4 + 2 * geo.kappa + WORD);
        // Unbalanced: the selector of a receiving row (bit 150 of type 1)
        // cleared, so a sent tuple is not received.
        let at = |j: usize| (reg.slots()[1].offset >> 7) + ((150 / WORD) << NU) + j;
        let recv_on = (0..6)
            .find(|&j| (packed[at(j)].lo >> (150 % WORD)) & 1 == 1)
            .expect("a receiving row");
        let mut bad = packed.clone();
        bad[at(recv_on)].lo ^= 1 << (150 % WORD);
        assert!(!balanced(&circuit, &bad));
        let t = crate::circuit::zk_support::tape(&circuit);
        let words = crate::circuit::zk_support::words(&circuit, &t, Some(5));
        let g = BatchedGrinding::per_challenge_128();
        let run = crate::circuit::zk_support::prove(&circuit, &bad, g, &t, &words, &mut coins());
        assert_eq!(
            crate::circuit::zk_support::replay(&circuit, &run.proof, g, &t, &mut coins()).err(),
            Some(WiringError::BusGkr(ProductGkrError::ProductMismatch))
        );
    }

    /// Every way of unbalancing the multisets is rejected by the grand
    /// product.
    #[test]
    fn unbalanced_witnesses_are_rejected() {
        let reg = registry(false);
        let circuit = circuit(&reg, bus());
        let mismatch = Err(WiringError::BusGkr(ProductGkrError::ProductMismatch));
        let grinding = BatchedGrinding::disabled();
        let mut rng = Rng::new(0xB17_0002);
        let packed = witness(&circuit, &reg, &mut rng);
        let bit = |packed: &[F128], ty: usize, j: usize, b: u32| -> bool {
            let w = packed[(reg.slots()[ty].offset >> 7) + ((b as usize / WORD) << NU) + j];
            let v = b as usize % WORD;
            (if v < 64 { w.lo >> v } else { w.hi >> (v - 64) }) & 1 == 1
        };
        let flip = |packed: &[F128], ty: usize, j: usize, b: u32| -> Vec<F128> {
            let mut bad = packed.to_vec();
            let now = bit(packed, ty, j, b);
            put(&mut bad, &reg, ty, j, b, 1, !now as u64);
            bad
        };
        let check = |bad: Vec<F128>, what: &str| {
            assert!(!balanced(&circuit, &bad), "{what}: the mutation unbalances");
            assert_eq!(roundtrip(&circuit, &bad, grinding).map(|_| ()), mismatch, "{what}");
        };
        // A row that sends: the tuple is received somewhere, so clearing its
        // partner's selector leaves it sent with selector 1 and not received.
        let recv_on = (0..6).find(|&j| bit(&packed, 1, j, 150)).unwrap();
        check(flip(&packed, 1, recv_on, 150), "sent and not received");
        // One bit of a received bit-field, in the key and in the value.
        check(flip(&packed, 1, recv_on, 151 + 3), "received key bit");
        check(flip(&packed, 1, recv_on, 180 + 9), "received value bit");
        // A send selector flipped, on and off.
        for j in 0..5 {
            check(flip(&packed, 0, j, 300), "send selector");
        }
        // One more received tuple than was sent.
        let recv_off = (0..6).find(|&j| !bit(&packed, 1, j, 150)).unwrap();
        check(flip(&packed, 1, recv_off, 150), "received and not sent");
        // A tuple of the port without a selector.
        check(flip(&packed, 0, 2, 310), "unselected port's value bit");
        // A bit no port reads changes nothing.
        let same = flip(&packed, 0, 1, 399);
        assert!(roundtrip(&circuit, &same, grinding).is_ok());
    }

    /// A dead row's selector bit is outside what the bus may cover: the
    /// committed buffer must hold zero there, and a proof over a buffer that
    /// does not is rejected (the prover's tables stop at the live rows, the
    /// opening claim does not).
    #[test]
    fn dead_selector_bit_breaks_the_claim() {
        let reg = registry(false);
        let circuit = circuit(&reg, bus());
        let mut rng = Rng::new(0xB17_0005);
        let mut packed = witness(&circuit, &reg, &mut rng);
        put(&mut packed, &reg, 0, 6, 300, 1, 1);
        let (claim, _) = roundtrip(&circuit, &packed, BatchedGrinding::disabled())
            .expect("the bus itself never reads the dead row");
        assert_ne!(direct_claim(&packed, &claim).0, claim.value);
    }

    /// Every prover message is bound: changing any one of them is rejected.
    #[test]
    fn tampered_proofs_are_rejected() {
        let reg = registry(false);
        let circuit = circuit(&reg, bus());
        let mut rng = Rng::new(0xB17_0003);
        let packed = witness(&circuit, &reg, &mut rng);
        for grinding in [BatchedGrinding::disabled(), BatchedGrinding::per_challenge_128()] {
            let mut ch = FsChallenger::new(b"bit-bus-unit");
            let (proof, _, bit) =
                prove_wiring_claims_with_grinding(&circuit, &packed, &[], grinding, &mut ch);
            let honest = bit.unwrap().claim;
            let verify = |proof: &crate::circuit::WiringProof| {
                let mut ch = FsChallenger::new(b"bit-bus-unit");
                verify_wiring_claims_with_grinding(&circuit, &[], proof, grinding, &mut ch)
            };
            let wire = proof.bus.as_ref().unwrap();
            let geo = Geometry::new(&circuit, circuit.bit_bus().unwrap());
            let (leaf, cols) = (geo.nu + geo.c, geo.kappa);
            assert_eq!(wire.gather.len(), 2 * (leaf + cols) + 4 + WORD);
            assert_eq!(wire.fingerprint_nonce.len(), geo.nonce_count(grinding));
            for i in 0..wire.gather.len() {
                let mut bad = proof.clone();
                bad.bus.as_mut().unwrap().gather[i] += F128::ONE;
                match verify(&bad) {
                    // A changed slice passes only if the weights ignore it,
                    // and then it changes the claim the opening checks.
                    Ok((_, claim)) => {
                        assert!(i >= 2 * (leaf + cols) + 4, "message {i} is checked");
                        assert_ne!(claim.unwrap(), honest, "slice {i} moves the claim");
                    }
                    Err(e) => assert!(
                        matches!(
                            e,
                            WiringError::BusGkr(ProductGkrError::LayerCheckFailed)
                                | WiringError::BusRecombination
                        ) || (e == GRINDING && grinding.round_bits != 0),
                        "message {i}: {e:?}"
                    ),
                }
            }
            for i in 0..wire.fingerprint_nonce.len() {
                let mut bad = proof.clone();
                bad.bus.as_mut().unwrap().fingerprint_nonce[i] ^= 1;
                assert!(verify(&bad).is_err(), "nonce {i}");
            }
            let mut bad = proof.clone();
            bad.bus.as_mut().unwrap().gather.pop();
            assert_eq!(verify(&bad).map(|_| ()), Err(WiringError::MalformedProof));
            let mut bad = proof.clone();
            bad.bus = None;
            assert_eq!(verify(&bad).map(|_| ()), Err(WiringError::MalformedProof));
            let mut bad = proof.clone();
            bad.bus.as_mut().unwrap().gkr.top_lhs += F128::ONE;
            assert!(verify(&bad).is_err());
        }
    }

    /// The bus is part of the circuit: the digest covers it, the entries
    /// that cannot carry its claim refuse the circuit, and a malformed bus
    /// is not a circuit.
    #[test]
    fn digest_validation_and_legacy_entries() {
        let reg = registry(false);
        let base = Circuit::new(&reg, vec![5, 6], 0, Vec::new()).unwrap();
        let with = circuit(&reg, bus());
        assert_ne!(base.digest(), with.digest());
        let mut other = bus();
        other.ports[0].terms[0].bits[0].1 += F128::ONE;
        assert_ne!(circuit(&reg, other).digest(), with.digest());
        let mut other = bus();
        other.ports[1].selector = Some(302);
        assert_ne!(circuit(&reg, other).digest(), with.digest());

        let invalid = |f: &dyn Fn(&mut BitBus)| {
            let mut b = bus();
            f(&mut b);
            matches!(base.clone().with_bit_bus(b), Err(CircuitError::InvalidBus(_)))
        };
        assert!(invalid(&|b| b.ports[0].selector = Some(400)));
        assert!(invalid(&|b| b.ports[2].terms[0].bits.push((200, F128::ONE))));
        assert!(invalid(&|b| b.ports[0].terms.truncate(1)));
        assert!(invalid(&|b| b.ports[0].ty = 7));
        assert!(invalid(&|b| b.ports.clear()));
        let mixed = Circuit::new(&registry(true), vec![5, 6, 4], 0, Vec::new()).unwrap();
        let mut on_element = bus();
        on_element.ports[0].ty = 2;
        assert!(matches!(
            mixed.with_bit_bus(on_element),
            Err(CircuitError::InvalidBus(_))
        ));

        let mut rng = Rng::new(0xB17_0004);
        let packed = witness(&with, &reg, &mut rng);
        let mut ch = FsChallenger::new(b"bit-bus-unit");
        let (proof, _, _) = prove_wiring_claims_with_grinding(
            &with,
            &packed,
            &[],
            BatchedGrinding::disabled(),
            &mut ch,
        );
        let mut ch = FsChallenger::new(b"bit-bus-unit");
        assert_eq!(
            crate::circuit::verify_wiring(&with, &[], &proof, &mut ch),
            Err(WiringError::UnroutedBitClaim)
        );
        let mut ch = FsChallenger::new(b"bit-bus-unit");
        assert_eq!(
            crate::circuit::verify_wiring_deferred(&with, &[], &proof, &mut ch).map(|_| ()),
            Err(WiringError::UnroutedBitClaim)
        );
    }

    #[test]
    fn injective_terms() {
        assert!(BitTerm::integer(range(5, 29), 0).is_injective());
        assert!(
            BitTerm::integer(range(5, 28), 0)
                .and(range(40, 27).enumerate().map(|(i, b)| (b, monomial(28 + i as u32))))
                .is_injective()
        );
        // Two bits with one coefficient, or a coefficient that is the sum of
        // two others, lose information.
        assert!(!BitTerm::linear([(1, monomial(3)), (2, monomial(3))]).is_injective());
        assert!(
            !BitTerm::linear([
                (1, monomial(3)),
                (2, monomial(4)),
                (3, monomial(3) + monomial(4))
            ])
            .is_injective()
        );
        assert!(!BitTerm::linear([(1, F128::ZERO)]).is_injective());
    }

    /// Differential and negative test for `prove_bit_bus_zk_dual`: compares
    /// hoisted/fused (`FLOCK_BUS_FUSE=1`) against unfused (`FLOCK_BUS_FUSE=0`)
    /// across `nu` in `{0, 1, 2, 3, 7}` (covering nibble-bucketed `column_bank`
    /// at `live >= 64`, `nu < 2` and `nu >= 2` leaf rounds, empty/single/odd/full
    /// counts, `width = 1` and `width = 2`, all-ones background words, and
    /// low-memory levels 0 and 1), replays every proof through
    /// `verify_bit_bus_zk_dual`, and checks that corrupted witnesses are rejected.
    #[test]
    fn dual_zk_bus_fuse_matches_unfused_and_rejects_corrupted() {
        use crate::zk::{
            ConstraintCollector, DeferredTriples, PadChain, PadIndex, PadTape, PaddedInbox,
            TRIPLE_WORDS, derive_triple_words, plan_triples,
        };

        let write_bits =
            |packed: &mut [F128], reg: &Registry, nu: usize, ty: usize, j: usize, first: u32, len: u32, val: u64| {
                for i in 0..len {
                    let b = (first + i) as usize;
                    let w = &mut packed[(reg.slots()[ty].offset >> 7) + ((b / WORD) << nu) + j];
                    let (word, v) = if b % WORD < 64 {
                        (&mut w.lo, b % WORD)
                    } else {
                        (&mut w.hi, b % WORD - 64)
                    };
                    *word = (*word & !(1 << v)) | (((val >> i) & 1) << v);
                }
            };

        // 1. Existing multi-port width-2 bus (with selector=Some, selector=None,
        //    row tag, cross-word fields) at both low-memory levels and grinding modes.
        {
            let reg = registry(false);
            let circ = circuit(&reg, bus());
            let b = circ.bit_bus().unwrap();
            let mut rng = Rng::new(0xD0A1_B051);
            let packed = witness(&circ, &reg, &mut rng);
            let (pads, prod_specs) = zk_dual_layout(&circ, b);
            let tape = PadTape::new(
                0,
                &[
                    (PadChain::WIRING, pads),
                    (PadChain::WIRING_TRIPLES, TRIPLE_WORDS * prod_specs.len()),
                ],
            )
            .unwrap();
            let pad = |c| tape.index(PadChain::WIRING, c).unwrap();
            let factors: Vec<(PadIndex, PadIndex, &'static str)> = prod_specs
                .iter()
                .map(|&(a, b_idx, lbl)| (pad(a), pad(b_idx), lbl))
                .collect();
            let slots =
                plan_triples(tape.cursor(PadChain::WIRING_TRIPLES).unwrap(), &factors).unwrap();
            let mut words = Rng::new(0xD0A1_B052).f128_vec(tape.end());
            derive_triple_words(&slots, &mut words).unwrap();
            let at = |i: PadIndex| words[i.0];

            for g in [BatchedGrinding::disabled(), BatchedGrinding::secure_zk()] {
                for lm in [0u8, 1] {
                    let run_one = |fused: bool| {
                        crate::scratch::clear();
                        crate::with_low_memory_level(lm, || {
                            crate::with_bus_fuse(fused, || {
                                let mut stream = tape.stream(PadChain::WIRING, &words).unwrap();
                                let mut out = Outbox::padded(&mut stream);
                                let mut ch = FsChallenger::new(b"dual-bus-diff");
                                let (proof, claim) =
                                    prove_bit_bus_zk_dual(&circ, b, &packed, g, &mut out, &mut ch);
                                (proof, claim, out.into_unmasked())
                            })
                        })
                    };
                    let (p_ref, c_ref, u_ref) = run_one(false);
                    let (p_fus, c_fus, u_fus) = run_one(true);
                    assert_eq!(p_fus, p_ref, "width-2 proof mismatch lm={lm}");
                    assert_eq!(c_fus.claim, c_ref.claim, "width-2 claim mismatch lm={lm}");
                    assert_eq!(c_fus.slices, c_ref.slices, "width-2 slices mismatch lm={lm}");
                    assert_eq!(c_fus.bank, c_ref.bank, "width-2 bank mismatch lm={lm}");
                    assert_eq!(u_fus, u_ref, "width-2 unmasked mismatch lm={lm}");

                    let mut inbox = PaddedInbox::new(tape.cursor(PadChain::WIRING).unwrap());
                    let mut checks = ConstraintCollector::new();
                    let mut prods =
                        DeferredTriples::new(tape.cursor(PadChain::WIRING_TRIPLES).unwrap());
                    let (pt, val) = verify_bit_bus_zk_dual(
                        &circ,
                        b,
                        &p_fus,
                        g,
                        &mut FsChallenger::new(b"dual-bus-diff"),
                        &mut inbox,
                        &mut checks,
                        &mut prods,
                    )
                    .expect("fused dual bit-bus proof verifies");
                    assert_eq!(pt, c_fus.claim.point);
                    assert_eq!(val.eval(at), c_fus.claim.value);
                    assert_eq!(checks.first_violation(at), None);
                }
            }

            // Negative checks under fused dual path: unbalancing selector or value bits must fail.
            for (ty, row, bit_pos) in [(0usize, 2usize, 310u32), (1, 0, 150)] {
                let mut bad = packed.clone();
                let cur = {
                    let w = bad[(reg.slots()[ty].offset >> 7) + ((bit_pos as usize / WORD) << NU) + row];
                    let v = bit_pos as usize % WORD;
                    (if v < 64 { w.lo >> v } else { w.hi >> (v - 64) }) & 1
                };
                write_bits(&mut bad, &reg, NU, ty, row, bit_pos, 1, cur ^ 1);
                assert!(!balanced(&circ, &bad));
                let bad_proof = crate::with_bus_fuse(true, || {
                    let mut stream = tape.stream(PadChain::WIRING, &words).unwrap();
                    let mut out = Outbox::padded(&mut stream);
                    let mut ch = FsChallenger::new(b"dual-bus-bad");
                    prove_bit_bus_zk_dual(&circ, b, &bad, BatchedGrinding::disabled(), &mut out, &mut ch).0
                });
                let mut inbox = PaddedInbox::new(tape.cursor(PadChain::WIRING).unwrap());
                let mut checks = ConstraintCollector::new();
                let mut prods =
                    DeferredTriples::new(tape.cursor(PadChain::WIRING_TRIPLES).unwrap());
                let err = verify_bit_bus_zk_dual(
                    &circ,
                    b,
                    &bad_proof,
                    BatchedGrinding::disabled(),
                    &mut FsChallenger::new(b"dual-bus-bad"),
                    &mut inbox,
                    &mut checks,
                    &mut prods,
                )
                .expect_err("unbalanced witness must fail dual bit-bus verification");
                assert_eq!(err, WiringError::BusGkr(ProductGkrError::ProductMismatch));
            }
        }

        // 2. Width-1 bus across nu in {0, 1, 2, 7} (including all-ones words,
        //    empty port count = 0, single-row count = 1, odd count, full count,
        //    and >= 64 live rows for nibble-bucketed `column_bank`).
        for &(nu, counts) in &[
            (0usize, [1usize, 1, 0].as_slice()),
            (1, [2, 1, 0].as_slice()),
            (2, [3, 4, 1].as_slice()),
            (7, [97, 128, 0].as_slice()),
        ] {
            let reg = Registry::new(vec![bool_ty(8, 200), bool_ty(8, 200), bool_ty(8, 200)], nu);
            let w1_bus = BitBus {
                width: 1,
                ports: vec![
                    BitPort {
                        ty: 0,
                        dir: BusDirection::Send,
                        selector: Some(0),
                        terms: vec![BitTerm::integer(1..45, 0).plus(monomial(90))],
                    },
                    BitPort {
                        ty: 1,
                        dir: BusDirection::Recv,
                        selector: Some(4),
                        terms: vec![BitTerm::integer(60..104, 0).plus(monomial(90))],
                    },
                    BitPort {
                        ty: 2,
                        dir: BusDirection::Send,
                        selector: Some(8),
                        terms: vec![BitTerm::integer(16..60, 0).plus(monomial(90))],
                    },
                ],
            };
            let circ = Circuit::new(&reg, counts.to_vec(), 0, Vec::new())
                .unwrap()
                .with_bit_bus(w1_bus)
                .unwrap();
            let b = circ.bit_bus().unwrap();
            let mut rng = Rng::new(0xB171_0000 ^ (nu as u64));
            let mut packed = vec![F128::ZERO; 1usize << (reg.m_total() - 7)];
            // Fill live rows with all-ones and random background words, keeping dead rows zero.
            for (ty, &cnt) in counts.iter().enumerate() {
                for w_col in 0..2 {
                    for j in 0..cnt {
                        packed[(reg.slots()[ty].offset >> 7) + (w_col << nu) + j] = if j % 2 == 0 {
                            F128::new(!0, !0)
                        } else {
                            rng.f128()
                        };
                    }
                }
            }
            for (ty, cnt, sel_bit) in [(0usize, counts[0], 0u32), (1, counts[1], 4), (2, counts[2], 8)] {
                for j in 0..cnt {
                    write_bits(&mut packed, &reg, nu, ty, j, sel_bit, 1, 0);
                }
            }
            let active = counts[0].min(counts[1]);
            for j in 0..active {
                if j % 3 != 1 {
                    let payload = rng.next_u64() & ((1u64 << 44) - 1);
                    write_bits(&mut packed, &reg, nu, 0, j, 0, 1, 1);
                    write_bits(&mut packed, &reg, nu, 0, j, 1, 44, payload);
                    write_bits(&mut packed, &reg, nu, 1, j, 4, 1, 1);
                    write_bits(&mut packed, &reg, nu, 1, j, 60, 44, payload);
                }
            }
            assert!(balanced(&circ, &packed));

            let (pads, prod_specs) = zk_dual_layout(&circ, b);
            let tape = PadTape::new(
                0,
                &[
                    (PadChain::WIRING, pads),
                    (PadChain::WIRING_TRIPLES, TRIPLE_WORDS * prod_specs.len()),
                ],
            )
            .unwrap();
            let pad = |c| tape.index(PadChain::WIRING, c).unwrap();
            let factors: Vec<(PadIndex, PadIndex, &'static str)> = prod_specs
                .iter()
                .map(|&(a, b_idx, lbl)| (pad(a), pad(b_idx), lbl))
                .collect();
            let slots =
                plan_triples(tape.cursor(PadChain::WIRING_TRIPLES).unwrap(), &factors).unwrap();
            let mut words = Rng::new(0xB172_0000 ^ (nu as u64)).f128_vec(tape.end());
            derive_triple_words(&slots, &mut words).unwrap();
            let at = |i: PadIndex| words[i.0];

            for lm in [0u8, 1] {
                let run_one = |fused: bool, stream: bool| {
                    crate::scratch::clear();
                    crate::with_low_memory_level(lm, || {
                        crate::with_bus_fuse(fused, || {
                            crate::with_bus_stream(stream, || {
                                let mut stream_pad =
                                    tape.stream(PadChain::WIRING, &words).unwrap();
                                let mut out = Outbox::padded(&mut stream_pad);
                                let mut ch = FsChallenger::new(b"dual-bus-w1");
                                let (proof, claim) = prove_bit_bus_zk_dual(
                                    &circ,
                                    b,
                                    &packed,
                                    BatchedGrinding::disabled(),
                                    &mut out,
                                    &mut ch,
                                );
                                (proof, claim, out.into_unmasked())
                            })
                        })
                    })
                };
                let (p_ref, c_ref, u_ref) = run_one(false, false);
                let (p_mat, c_mat, u_mat) = run_one(true, false);
                let (p_fus, c_fus, u_fus) = run_one(true, true);
                // The streamed bus with its stored first layer, stored round-0
                // fold and grid fingerprint table.
                let (p_old, c_old, u_old) = crate::with_bus_vlayer1(false, || {
                    crate::with_bus_vround1(false, || {
                        crate::with_bus_p_inplace(false, || run_one(true, true))
                    })
                });
                assert_eq!(p_old, p_ref, "nu={nu} lm={lm} stored-paths proof");
                assert_eq!(c_old.claim, c_ref.claim, "nu={nu} lm={lm} stored-paths claim");
                assert_eq!(u_old, u_ref, "nu={nu} lm={lm} stored-paths unmasked");
                assert_eq!(p_mat, p_ref, "nu={nu} lm={lm} mat proof");
                assert_eq!(c_mat.claim, c_ref.claim, "nu={nu} lm={lm} mat claim");
                assert_eq!(u_mat, u_ref, "nu={nu} lm={lm} mat unmasked");
                assert_eq!(p_fus, p_ref, "nu={nu} lm={lm} proof");
                assert_eq!(c_fus.claim, c_ref.claim, "nu={nu} lm={lm} claim");
                assert_eq!(c_fus.slices, c_ref.slices, "nu={nu} lm={lm} slices");
                assert_eq!(c_fus.bank, c_ref.bank, "nu={nu} lm={lm} bank");
                assert_eq!(u_fus, u_ref, "nu={nu} lm={lm} unmasked");

                let mut inbox = PaddedInbox::new(tape.cursor(PadChain::WIRING).unwrap());
                let mut checks = ConstraintCollector::new();
                let mut prods =
                    DeferredTriples::new(tape.cursor(PadChain::WIRING_TRIPLES).unwrap());
                let (pt, val) = verify_bit_bus_zk_dual(
                    &circ,
                    b,
                    &p_fus,
                    BatchedGrinding::disabled(),
                    &mut FsChallenger::new(b"dual-bus-w1"),
                    &mut inbox,
                    &mut checks,
                    &mut prods,
                )
                .expect("width-1 fused dual proof verifies");
                assert_eq!(pt, c_fus.claim.point);
                assert_eq!(val.eval(at), c_fus.claim.value);
                assert_eq!(checks.first_violation(at), None);
            }
        }
        crate::scratch::clear();
    }

    #[test]
    fn bus_cse_telescoping_and_shifts_match_per_port_and_rejects_corrupted() {
        use crate::zk::{
            ConstraintCollector, DeferredTriples, PadChain, PadIndex, PadTape, PaddedInbox,
            TRIPLE_WORDS, derive_triple_words, plan_triples,
        };

        const NU: usize = 11; // 2048 cap -> multi-chunk (`live = 1090 > 2 * 512`).
        let counts = [1090usize, 1090];
        // 8 words/row (`k_log = 10` -> 1024 bits/row) per slot.
        let reg = Registry::new(vec![bool_ty(10, 1024), bool_ty(10, 1024)], NU);

        // Build 31 sibling ports on slot 0 (Send) and slot 1 (Recv) with a
        // cumulative shared linear prefix across ports `0..30` plus port-local
        // non-monomial and shifted-monomial terms, and a disjoint reset on port 30.
        let build_ports = |ty: usize, dir: BusDirection, base_shift: u32| -> Vec<BitPort> {
            let mut pref_bits: Vec<(u32, F128)> = vec![
                (0, monomial(0) + monomial(7)),
                (3, monomial(1) + monomial(19)),
                (9, monomial(2)),
            ];
            let mut out = Vec::with_capacity(31);
            for t in 0..31usize {
                let word_base_bit = ((t % 7) * 128 + (t / 7) * 24) as u32;
                if t < 30 {
                    // Shared prefix contribution from sub-slot `t`: mix of
                    // multi-monomial (`Both` / `StepOnly`) and pure monomials.
                    pref_bits.push((
                        word_base_bit + 2,
                        monomial((t % 24) as u32) + monomial(((t + 5) % 24) as u32),
                    ));
                    pref_bits.push((word_base_bit + 3, monomial(((t + 1) % 28) as u32)));
                    for u in 0..4u32 {
                        pref_bits.push((word_base_bit + 4 + u, monomial(4 + u)));
                    }
                    let mut bits = pref_bits.clone();
                    // Local part on the same byte (`Both`) and separate bits (`ResidOnly` + negative/positive shifts).
                    bits.push((
                        word_base_bit + 2,
                        monomial(40 + (t % 20) as u32) + monomial(61),
                    ));
                    for u in 0..10u32 {
                        bits.push((word_base_bit + 12 + u, monomial(base_shift + u)));
                    }
                    // High bit shifted down (negative shift).
                    bits.push((896 + (t as u32), monomial((t % 16) as u32)));
                    let term = BitTerm::linear(bits)
                        .plus(F128::new(0x1234_0000 ^ (t as u64), t as u64))
                        .with_row(RowTag {
                            offset: (t * 7) as u64,
                            div: if t % 2 == 0 { 1 } else { 3 },
                            modulo: if t % 2 == 0 { 0 } else { 19 },
                        });
                    out.push(BitPort {
                        ty,
                        dir,
                        selector: Some(768 + (t as u32)),
                        terms: vec![term],
                    });
                } else {
                    // Port 30 resets completely to disjoint `state_out`-style bits.
                    let mut bits = Vec::new();
                    for u in 0..28u32 {
                        bits.push((930 + u, monomial(u)));
                    }
                    bits.push((960, monomial(50) + monomial(99)));
                    out.push(BitPort {
                        ty,
                        dir,
                        selector: None,
                        terms: vec![BitTerm::linear(bits).plus(F128::new(0xDEAD, 0xBEEF))],
                    });
                }
            }
            out
        };

        let mut ports = build_ports(0, BusDirection::Send, 64);
        ports.extend(build_ports(1, BusDirection::Recv, 64));
        let bus = BitBus { width: 1, ports };
        let circ = Circuit::new(&reg, counts.to_vec(), 0, Vec::new())
            .unwrap()
            .with_bit_bus(bus)
            .unwrap();
        let b = circ.bit_bus().unwrap();
        let geo = Geometry::new(&circ, b);

        // Verify CSE dramatically reduces LUT lookups on the 30-port prefix chain.
        let chains = CseChainPlan::build_for_slot(
            &b.ports
                .iter()
                .enumerate()
                .filter(|(_, p)| p.dir == BusDirection::Send)
                .collect::<Vec<_>>(),
            &geo,
            1,
        );
        let cse_luts_per_row: usize = chains
            .iter()
            .flat_map(|c| &c.steps)
            .map(|s| s.lut_count_per_row())
            .sum();
        let raw_luts_per_row: usize = b
            .ports
            .iter()
            .enumerate()
            .filter(|(_, p)| p.dir == BusDirection::Send)
            .map(|(pi, p)| PortExtractor::new(p, pi, &geo).entries.len())
            .sum();
        assert!(
            cse_luts_per_row * 3 < raw_luts_per_row,
            "expected >3x LUT reduction from CSE+shifts, got cse={cse_luts_per_row} vs raw={raw_luts_per_row}"
        );

        let mut rng = Rng::new(0xC5E1_2026);
        let mut packed = vec![F128::ZERO; 1usize << (reg.m_total() - 7)];
        for j in 0..counts[0] {
            for w_col in 0..8 {
                // Leave every 5th row's middle words zero to exercise the zero-word fast skip.
                let val = if j % 5 == 0 && (2..6).contains(&w_col) {
                    F128::ZERO
                } else {
                    rng.f128()
                };
                packed[(reg.slots()[0].offset >> 7) + (w_col << NU) + j] = val;
                packed[(reg.slots()[1].offset >> 7) + (w_col << NU) + j] = val;
            }
        }
        assert!(balanced(&circ, &packed));

        // Exact dense `ExtractedSide` equality on both sides when `FLOCK_BUS_SEL_FIRST=0`.
        for dir in [BusDirection::Send, BusDirection::Recv] {
            let ref_ext = extract_side_per_port(b, dir, &geo, &packed);
            let cse_ext = crate::with_bus_sel_first(false, || {
                extract_side_cse(b, dir, &geo, &packed)
            });
            assert_eq!(cse_ext.sel, ref_ext.sel);
            assert_eq!(cse_ext.lens, ref_ext.lens);
            assert_eq!(cse_ext.offsets, ref_ext.offsets);
            assert_eq!(cse_ext.terms[..ref_ext.terms.len()], ref_ext.terms[..]);
            give_f128(ref_ext.terms);
            give_f128(cse_ext.terms);
        }

        // End-to-end dual ZK bit-bus proof byte-identity + corrupted-witness rejection.
        let (pads, prod_specs) = zk_dual_layout(&circ, b);
        let tape = PadTape::new(
            0,
            &[
                (PadChain::WIRING, pads),
                (PadChain::WIRING_TRIPLES, TRIPLE_WORDS * prod_specs.len()),
            ],
        )
        .unwrap();
        let pad = |c| tape.index(PadChain::WIRING, c).unwrap();
        let factors: Vec<(PadIndex, PadIndex, &'static str)> = prod_specs
            .iter()
            .map(|&(a, b_idx, lbl)| (pad(a), pad(b_idx), lbl))
            .collect();
        let slots = plan_triples(tape.cursor(PadChain::WIRING_TRIPLES).unwrap(), &factors).unwrap();
        let mut words = Rng::new(0xC5E2_2026).f128_vec(tape.end());
        derive_triple_words(&slots, &mut words).unwrap();

        let prove_with = |cse: bool, sel_first: bool, wit: &[F128]| {
            crate::scratch::clear();
            crate::with_bus_cse(cse, || {
                crate::with_bus_sel_first(sel_first, || {
                    let mut stream_pad = tape.stream(PadChain::WIRING, &words).unwrap();
                    let mut out = Outbox::padded(&mut stream_pad);
                    let mut ch = FsChallenger::new(b"dual-bus-cse");
                    let (proof, claim) = prove_bit_bus_zk_dual(
                        &circ,
                        b,
                        wit,
                        BatchedGrinding::disabled(),
                        &mut out,
                        &mut ch,
                    );
                    (proof, claim, out.into_unmasked())
                })
            })
        };
        let (p0, c0, u0) = prove_with(false, false, &packed);
        let (p1, c1, u1) = prove_with(true, false, &packed);
        let (p2, c2, u2) = prove_with(true, true, &packed);
        assert_eq!(p1, p0);
        assert_eq!(c1.claim, c0.claim);
        assert_eq!(c1.slices, c0.slices);
        assert_eq!(u1, u0);
        assert_eq!(p2, p0);
        assert_eq!(c2.claim, c0.claim);
        assert_eq!(c2.slices, c0.slices);
        assert_eq!(u2, u0);

        // Flip one active bit on slot 0 row 17 -> must reject with `ProductMismatch`.
        let mut bad = packed.clone();
        bad[(reg.slots()[0].offset >> 7) + 17] += F128::ONE;
        let (bad_p, _, _) = prove_with(true, true, &bad);
        let mut inbox = PaddedInbox::new(tape.cursor(PadChain::WIRING).unwrap());
        let mut checks = ConstraintCollector::new();
        let mut prods = DeferredTriples::new(tape.cursor(PadChain::WIRING_TRIPLES).unwrap());
        let err = verify_bit_bus_zk_dual(
            &circ,
            b,
            &bad_p,
            BatchedGrinding::disabled(),
            &mut FsChallenger::new(b"dual-bus-cse"),
            &mut inbox,
            &mut checks,
            &mut prods,
        )
        .expect_err("corrupted witness must be rejected");
        assert_eq!(err, WiringError::BusGkr(ProductGkrError::ProductMismatch));
        crate::scratch::clear();
    }

    #[test]
    fn bus_sel_first_threshold_routes_sparse_and_dense_and_rejects_corrupted() {
        use crate::zk::{
            ConstraintCollector, DeferredTriples, PadChain, PadIndex, PadTape, PaddedInbox,
            TRIPLE_WORDS, derive_triple_words, plan_triples,
        };

        const NU: usize = 11; // 2048 cap -> multi-chunk (`live = 1090`).
        let counts = [1090usize, 1090];
        let reg = Registry::new(vec![bool_ty(9, 512), bool_ty(9, 512)], NU);

        let write_bit = |packed: &mut [F128], ty: usize, j: usize, bit: u32, val: u64| {
            let b = bit as usize;
            let w = &mut packed[(reg.slots()[ty].offset >> 7) + ((b / WORD) << NU) + j];
            if b % WORD < 64 {
                let v = b % WORD;
                w.lo = (w.lo & !(1u64 << v)) | ((val & 1) << v);
            } else {
                let v = b % WORD - 64;
                w.hi = (w.hi & !(1u64 << v)) | ((val & 1) << v);
            }
        };

        for width in [1usize, 2] {
            let make_terms = |base_b: u32, salt: u64| -> Vec<BitTerm> {
                let t0 = BitTerm::linear(vec![
                    (base_b, monomial(0) + monomial(15)),
                    (base_b + 8, monomial(3) + monomial(42)),
                    (base_b + 16, monomial(20)),
                    (base_b + 17, monomial(21)),
                    (base_b + 18, monomial(22)),
                    (base_b + 19, monomial(23)),
                ])
                .plus(F128::new(salt, salt ^ 0x55))
                .with_row(RowTag {
                    offset: salt & 0xF,
                    div: 1,
                    modulo: 0,
                });
                if width == 1 {
                    vec![t0]
                } else {
                    let t1 = BitTerm::integer((base_b + 32)..(base_b + 60), 12)
                        .plus(F128::new(0x99, salt));
                    vec![t0, t1]
                }
            };

            // 4 stateless ports per side covering:
            //   port 0: 0% selected (0 / 1090 -> sparse)
            //   port 1: ~8% selected (88 / 1090 < 1/3 -> sparse)
            //   port 2: ~60% selected (654 / 1090 >= 1/3 -> dense fallback)
            //   port 3: 100% selected (`selector: None` -> dense fallback)
            let mut ports = Vec::new();
            for (ty, dir) in [(0usize, BusDirection::Send), (1usize, BusDirection::Recv)] {
                ports.push(BitPort {
                    ty,
                    dir,
                    selector: Some(400),
                    terms: make_terms(0, 0x10),
                });
                ports.push(BitPort {
                    ty,
                    dir,
                    selector: Some(401),
                    terms: make_terms(64, 0x20),
                });
                ports.push(BitPort {
                    ty,
                    dir,
                    selector: Some(402),
                    terms: make_terms(128, 0x30),
                });
                ports.push(BitPort {
                    ty,
                    dir,
                    selector: None,
                    terms: make_terms(192, 0x40),
                });
            }
            let bus = BitBus { width, ports };
            let circ = Circuit::new(&reg, counts.to_vec(), 0, Vec::new())
                .unwrap()
                .with_bit_bus(bus)
                .unwrap();
            let b = circ.bit_bus().unwrap();
            let geo = Geometry::new(&circ, b);

            let mut rng = Rng::new(0x5E1F_2026 ^ (width as u64));
            let mut packed = vec![F128::ZERO; 1usize << (reg.m_total() - 7)];
            for j in 0..counts[0] {
                for w_col in 0..4 {
                    let v = if j % 4 == 0 && w_col < 2 {
                        F128::ZERO
                    } else {
                        rng.f128()
                    };
                    packed[(reg.slots()[0].offset >> 7) + (w_col << NU) + j] = v;
                    packed[(reg.slots()[1].offset >> 7) + (w_col << NU) + j] = v;
                }
                // Port 0: 0% selected.
                write_bit(&mut packed, 0, j, 400, 0);
                write_bit(&mut packed, 1, j, 400, 0);
                // Port 1: ~8% selected (`j % 12 == 3`).
                let s1 = u64::from(j % 12 == 3);
                write_bit(&mut packed, 0, j, 401, s1);
                write_bit(&mut packed, 1, j, 401, s1);
                // Port 2: ~60% selected (`j % 5 < 3`).
                let s2 = u64::from(j % 5 < 3);
                write_bit(&mut packed, 0, j, 402, s2);
                write_bit(&mut packed, 1, j, 402, s2);
            }
            assert!(balanced(&circ, &packed));

            // Check that `FLOCK_BUS_SEL_FIRST=1` marks ports 0 and 1 sparse and
            // ports 2 and 3 dense, shrinking `terms`, and matches unaligned leaf tiles.
            let dense_ext = crate::with_bus_cse(true, || {
                crate::with_bus_sel_first(false, || {
                    extract_side(b, BusDirection::Send, &geo, &packed)
                })
            });
            let sparse_ext = crate::with_bus_cse(true, || {
                crate::with_bus_sel_first(true, || {
                    extract_side(b, BusDirection::Send, &geo, &packed)
                })
            });
            assert!(sparse_ext.sparse_steps[geo.group[0]].is_some());
            assert!(sparse_ext.sparse_steps[geo.group[1]].is_some());
            assert!(sparse_ext.sparse_steps[geo.group[2]].is_none());
            assert!(sparse_ext.sparse_steps[geo.group[3]].is_none());
            assert!(
                sparse_ext.offsets[3] + counts[0] * width < dense_ext.offsets[3] + counts[0] * width
            );

            let ch0 = Challenges {
                beta: F128::new(0x111, 0x222),
                gamma: (0..width).map(|k| F128::new(0x333 + k as u64, 0x444)).collect(),
            };
            let ch1 = Challenges {
                beta: F128::new(0x555, 0x666),
                gamma: (0..width).map(|k| F128::new(0x777 + k as u64, 0x888)).collect(),
            };
            let sel_words = geo.rows.div_ceil(64);
            for p_idx in 0..4 {
                let g = geo.group[p_idx];
                // Check both 64-aligned (`row_start = 64`) and unaligned (`row_start = 13`) tiles.
                for (rs, tl) in [(0usize, 256usize), (64, 192), (13, 145), (900, 190)] {
                    let mut d0 = vec![F128::ZERO; tl];
                    let mut d1 = vec![F128::ZERO; tl];
                    let mut s0 = vec![F128::ZERO; tl];
                    let mut s1 = vec![F128::ZERO; tl];
                    fill_extracted_leaf_tile(&dense_ext, sel_words, &ch0, &ch1, g, rs, &mut d0, &mut d1);
                    fill_extracted_leaf_tile(&sparse_ext, sel_words, &ch0, &ch1, g, rs, &mut s0, &mut s1);
                    assert_eq!(s0, d0, "width={width} p={p_idx} rs={rs} leaf0");
                    assert_eq!(s1, d1, "width={width} p={p_idx} rs={rs} leaf1");
                    // Row by row from the dense tables, with and without the
                    // vector fill of words with many selected rows.
                    let leaf_ref = |c: &Challenges| -> Vec<F128> {
                        (rs..rs + tl)
                            .map(|j| {
                                if (dense_ext.sel[g * sel_words + j / 64] >> (j % 64)) & 1 == 0 {
                                    return F128::ONE;
                                }
                                let t = &dense_ext.terms[dense_ext.offsets[g] + j * width..][..width];
                                (0..width).fold(c.beta, |acc, k| acc + c.gamma[k] * t[k])
                            })
                            .collect()
                    };
                    for vec_fill in [false, true] {
                        let (mut v0, mut v1) = (vec![F128::ZERO; tl], vec![F128::ZERO; tl]);
                        crate::with_bus_leaf_vec(vec_fill, || {
                            fill_extracted_leaf_tile(&dense_ext, sel_words, &ch0, &ch1, g, rs, &mut v0, &mut v1);
                        });
                        assert_eq!(v0, leaf_ref(&ch0), "width={width} p={p_idx} rs={rs} vec={vec_fill} leaf0");
                        assert_eq!(v1, leaf_ref(&ch1), "width={width} p={p_idx} rs={rs} vec={vec_fill} leaf1");
                    }
                }
            }
            give_f128(dense_ext.terms);
            give_f128(sparse_ext.terms);

            let (pads, prod_specs) = zk_dual_layout(&circ, b);
            let tape = PadTape::new(
                0,
                &[
                    (PadChain::WIRING, pads),
                    (PadChain::WIRING_TRIPLES, TRIPLE_WORDS * prod_specs.len()),
                ],
            )
            .unwrap();
            let pad = |c| tape.index(PadChain::WIRING, c).unwrap();
            let factors: Vec<(PadIndex, PadIndex, &'static str)> = prod_specs
                .iter()
                .map(|&(a, b_idx, lbl)| (pad(a), pad(b_idx), lbl))
                .collect();
            let slots =
                plan_triples(tape.cursor(PadChain::WIRING_TRIPLES).unwrap(), &factors).unwrap();
            let mut words = Rng::new(0x5E1F_9999 ^ (width as u64)).f128_vec(tape.end());
            derive_triple_words(&slots, &mut words).unwrap();

            for stream_mode in [true, false] {
                let run_one = |sel_first: bool, wit: &[F128]| {
                    crate::scratch::clear();
                    crate::with_bus_stream(stream_mode, || {
                        crate::with_bus_cse(true, || {
                            crate::with_bus_sel_first(sel_first, || {
                                let mut sp = tape.stream(PadChain::WIRING, &words).unwrap();
                                let mut out = Outbox::padded(&mut sp);
                                let mut ch = FsChallenger::new(b"dual-bus-selfirst");
                                let (proof, claim) = prove_bit_bus_zk_dual(
                                    &circ,
                                    b,
                                    wit,
                                    BatchedGrinding::disabled(),
                                    &mut out,
                                    &mut ch,
                                );
                                (proof, claim, out.into_unmasked())
                            })
                        })
                    })
                };
                let (p_d, c_d, u_d) = run_one(false, &packed);
                let (p_s, c_s, u_s) = run_one(true, &packed);
                assert_eq!(p_s, p_d, "width={width} stream={stream_mode} proof");
                assert_eq!(c_s.claim, c_d.claim, "width={width} stream={stream_mode} claim");
                assert_eq!(c_s.slices, c_d.slices, "width={width} stream={stream_mode} slices");
                assert_eq!(u_s, u_d, "width={width} stream={stream_mode} unmasked");

                // Flip a bit on a selected row of sparse port 1 (`j = 3`) -> must reject.
                let mut bad = packed.clone();
                let flipped = 1 ^ ((bad[(reg.slots()[0].offset >> 7) + 3].hi) & 1);
                write_bit(&mut bad, 0, 3, 64, flipped);
                let (bad_p, _, _) = run_one(true, &bad);
                let mut inbox = PaddedInbox::new(tape.cursor(PadChain::WIRING).unwrap());
                let mut checks = ConstraintCollector::new();
                let mut prods =
                    DeferredTriples::new(tape.cursor(PadChain::WIRING_TRIPLES).unwrap());
                let err = verify_bit_bus_zk_dual(
                    &circ,
                    b,
                    &bad_p,
                    BatchedGrinding::disabled(),
                    &mut FsChallenger::new(b"dual-bus-selfirst"),
                    &mut inbox,
                    &mut checks,
                    &mut prods,
                )
                .expect_err("corrupted sparse port witness must be rejected");
                assert_eq!(err, WiringError::BusGkr(ProductGkrError::ProductMismatch));
            }
        }
        crate::scratch::clear();
    }

    /// The round-0 leaf message that skips clear selector pairs equals the
    /// one visiting every pair, on dense, sparse, empty and full selectors
    /// and on even, odd and word-straddling lengths.
    #[test]
    fn bit_prefix_message_skip_matches_dense() {
        let mut rng = Rng::new(0xBA4C_0002);
        for len in [0usize, 1, 2, 63, 64, 65, 127, 200, 1001] {
            let words = len.div_ceil(64).max(1);
            let p = rng.f128_vec(len.max(1));
            let w = rng.f128_vec(len.div_ceil(2).max(1));
            for mode in 0..4 {
                let sel: Vec<u64> = (0..words)
                    .map(|i| match mode {
                        0 => 0,
                        1 => !0,
                        2 => rng.f128().lo,
                        _ => if i % 2 == 0 { 0 } else { 1u64 << (rng.f128().lo % 64) },
                    })
                    .collect();
                let dense = bit_prefix_message_opt(&sel, &p, len, &w, false);
                let skip = bit_prefix_message_opt(&sel, &p, len, &w, true);
                assert_eq!(skip, dense, "len={len} mode={mode}");
            }
        }
    }

    /// Byte-bucketed column bit-banks equal the per-bit sums for every pass
    /// width, on random words, all-ones and all-zero words, and sparse words.
    #[test]
    fn column_bank_bytes_match_per_bit_sums() {
        let mut rng = Rng::new(0xBA4C_0001);
        for live in [2048usize, 3001] {
            let eq = rng.f128_vec(live);
            let mut words = rng.f128_vec(live);
            words[0] = F128::new(!0, !0);
            words[1] = F128::ZERO;
            for w in words.iter_mut().skip(2).step_by(7) {
                *w = F128::new(1u64 << (w.lo % 64), 0);
            }
            let mut reference = vec![F128::ZERO; WORD];
            for (w, &e) in words.iter().zip(&eq) {
                for v in 0..WORD {
                    let bit = if v < 64 { (w.lo >> v) & 1 } else { (w.hi >> (v - 64)) & 1 };
                    if bit == 1 {
                        reference[v] += e;
                    }
                }
            }
            for per in [4usize, 8, 16] {
                let mut acc = vec![F128::ZERO; WORD];
                match per {
                    4 => bank_column_bytes::<4>(&words, &eq, &mut acc),
                    8 => bank_column_bytes::<8>(&words, &eq, &mut acc),
                    _ => bank_column_bytes::<16>(&words, &eq, &mut acc),
                }
                assert_eq!(acc, reference, "live={live} bytes per pass={per}");
            }
        }
    }

    /// The clear bit bus built from hoisted extraction, and the fused leaf
    /// layer, give the same proof, byte for byte, as the per-row `build_side`
    /// path with the unfused leaf layer: on the width-2 bus
    /// (with and without an element region, with and without grinding) and on
    /// multi-chunk width-1 and width-2 buses with sparse, dense and
    /// selector-free ports under every extraction variant. The single-fingerprint
    /// leaf tile equals the dual tile's first fingerprint on aligned and
    /// unaligned tiles. Extracted proofs verify, and a corrupted witness is
    /// rejected.
    #[test]
    fn clear_bus_extract_matches_build_side_and_rejects_corrupted() {
        let run = |circ: &Circuit, packed: &[F128], g: BatchedGrinding, fuse: bool, extract: bool| {
            crate::scratch::clear();
            crate::with_low_memory_level(0, || {
                crate::with_bus_fuse(fuse, || {
                    crate::with_bus_clear_extract(extract, || {
                        let b = circ.bit_bus().unwrap();
                        let mut ch = FsChallenger::new(b"clear-bus-diff");
                        let mut out = Outbox::clear();
                        prove_bit_bus(circ, b, packed, g, &mut out, &mut ch)
                    })
                })
            })
        };
        let same = |circ: &Circuit, packed: &[F128], g: BatchedGrinding, what: &str| {
            // Reference: per-row tables and the unfused leaf layer.
            let (p_ref, c_ref) = run(circ, packed, g, false, false);
            for extract in [false, true] {
                let (p, c) = run(circ, packed, g, true, extract);
                assert_eq!(p, p_ref, "{what} extract={extract}: proof");
                assert_eq!(c.claim, c_ref.claim, "{what} extract={extract}: claim");
                assert_eq!(c.slices, c_ref.slices, "{what} extract={extract}: slices");
                assert_eq!(c.bank, c_ref.bank, "{what} extract={extract}: bank");
            }
            crate::with_bus_clear_extract(true, || {
                roundtrip(circ, packed, g).expect("an extracted clear proof verifies");
            });
        };

        for element in [false, true] {
            let reg = registry(element);
            let circ = circuit(&reg, bus());
            let mut rng = Rng::new(0xC1EA_B051 ^ element as u64);
            let packed = witness(&circ, &reg, &mut rng);
            for g in [BatchedGrinding::disabled(), BatchedGrinding::per_challenge_128()] {
                same(&circ, &packed, g, &format!("width-2 element={element}"));
            }
        }

        // Multi-chunk buses: `live = 5000 > 4096` rows per port, so leaves
        // and tables are filled in several 4096-row chunks.
        const NU: usize = 13;
        let counts = [5000usize, 5000];
        let reg = Registry::new(vec![bool_ty(9, 512), bool_ty(9, 512)], NU);
        let write_bit = |packed: &mut [F128], ty: usize, j: usize, bit: u32, val: u64| {
            let b = bit as usize;
            let w = &mut packed[(reg.slots()[ty].offset >> 7) + ((b / WORD) << NU) + j];
            let v = b % WORD;
            let word = if v < 64 { &mut w.lo } else { &mut w.hi };
            let v = v % 64;
            *word = (*word & !(1u64 << v)) | ((val & 1) << v);
        };
        for width in [1usize, 2] {
            let make_terms = |base_b: u32, salt: u64| -> Vec<BitTerm> {
                let t0 = BitTerm::linear(vec![
                    (base_b, monomial(0) + monomial(15)),
                    (base_b + 8, monomial(3) + monomial(42)),
                    (base_b + 16, monomial(20)),
                    (base_b + 17, monomial(21)),
                    (base_b + 18, monomial(22)),
                ])
                .plus(F128::new(salt, salt ^ 0x55))
                .with_row(RowTag {
                    offset: salt & 0xF,
                    div: 1,
                    modulo: 0,
                });
                let mut terms = vec![t0];
                if width == 2 {
                    terms.push(
                        BitTerm::integer((base_b + 32)..(base_b + 60), 12).plus(F128::new(0x99, salt)),
                    );
                }
                terms
            };
            // Per side: 0% selected, ~8% (sparse under selector-first),
            // ~60% (dense) and no selector.
            let mut ports = Vec::new();
            for (ty, dir) in [(0usize, BusDirection::Send), (1, BusDirection::Recv)] {
                for (k, selector) in [Some(400), Some(401), Some(402), None].into_iter().enumerate() {
                    ports.push(BitPort {
                        ty,
                        dir,
                        selector,
                        terms: make_terms(64 * k as u32, 0x10 * (k as u64 + 1)),
                    });
                }
            }
            let circ = Circuit::new(&reg, counts.to_vec(), 0, Vec::new())
                .unwrap()
                .with_bit_bus(BitBus { width, ports })
                .unwrap();
            let b = circ.bit_bus().unwrap();
            let geo = Geometry::new(&circ, b);
            let mut rng = Rng::new(0xC1EA_2026 ^ width as u64);
            let mut packed = vec![F128::ZERO; 1usize << (reg.m_total() - 7)];
            for j in 0..counts[0] {
                for w_col in 0..4 {
                    let v = if j % 4 == 0 && w_col < 2 {
                        F128::ZERO
                    } else {
                        rng.f128()
                    };
                    packed[(reg.slots()[0].offset >> 7) + (w_col << NU) + j] = v;
                    packed[(reg.slots()[1].offset >> 7) + (w_col << NU) + j] = v;
                }
                for ty in 0..2 {
                    write_bit(&mut packed, ty, j, 400, 0);
                    write_bit(&mut packed, ty, j, 401, u64::from(j % 12 == 3));
                    write_bit(&mut packed, ty, j, 402, u64::from(j % 5 < 3));
                }
            }
            assert!(balanced(&circ, &packed));

            for cse in [true, false] {
                for sel_first in [false, true] {
                    crate::with_bus_cse(cse, || {
                        crate::with_bus_sel_first(sel_first, || {
                            same(
                                &circ,
                                &packed,
                                BatchedGrinding::disabled(),
                                &format!("width={width} cse={cse} sel_first={sel_first}"),
                            );
                            // Single-fingerprint tiles against the dual
                            // tile's first fingerprint.
                            let ext = extract_side(b, BusDirection::Send, &geo, &packed);
                            let ch0 = Challenges {
                                beta: F128::new(0x111, 0x222),
                                gamma: (0..width).map(|k| F128::new(0x333 + k as u64, 0x444)).collect(),
                            };
                            let ch1 = Challenges {
                                beta: F128::new(0x555, 0x666),
                                gamma: (0..width).map(|k| F128::new(0x777 + k as u64, 0x888)).collect(),
                            };
                            let sel_words = geo.rows.div_ceil(64);
                            for p_idx in 0..4 {
                                let g = geo.group[p_idx];
                                for (rs, tl) in [(0usize, 256usize), (64, 192), (13, 145), (4096, 904), (4033, 900)] {
                                    let mut d0 = vec![F128::ZERO; tl];
                                    let mut d1 = vec![F128::ZERO; tl];
                                    let mut s = vec![F128::ZERO; tl];
                                    fill_extracted_leaf_tile(&ext, sel_words, &ch0, &ch1, g, rs, &mut d0, &mut d1);
                                    fill_extracted_leaf_tile_single(&ext, sel_words, &ch0, g, rs, &mut s);
                                    assert_eq!(s, d0, "width={width} port={p_idx} tile=({rs},{tl})");
                                }
                            }
                        })
                    });
                }
            }

            // A flipped payload bit on a selected sending row is rejected.
            let mut bad = packed.clone();
            let at = (reg.slots()[0].offset >> 7) + (1 << NU) + 15;
            bad[at].lo ^= 1;
            assert!(!balanced(&circ, &bad));
            crate::with_bus_clear_extract(true, || {
                assert_eq!(
                    roundtrip(&circ, &bad, BatchedGrinding::disabled()).err(),
                    Some(WiringError::BusGkr(ProductGkrError::ProductMismatch)),
                    "width={width}: a corrupted witness is rejected"
                );
            });
        }
        crate::scratch::clear();
    }
}
