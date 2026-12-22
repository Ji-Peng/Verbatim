//! The rank condition that makes the ring-switching vectors `s_hat_v` uniform.
//!
//! Ring switching sends, for each of the two Boolean claims `i ∈ {AB, C}`,
//! the 128 values `s_hat_v^i[b] = Σ_e eq(z_i, e)·bit_b(q[e])` in the clear,
//! where `e` runs over the padded word addresses and `z_i` is the claim's
//! word-level point ([`word_coordinates`]). A value of that form cannot be
//! one-time padded, so in zero-knowledge mode it is made uniform by words of
//! independent uniform bits (the bit-mask words of the mask table).
//!
//! # The condition
//!
//! Let `e_1..e_n` be the bit-mask words. Their contribution to the pair
//! `(s_hat_v^AB[b], s_hat_v^C[b])` is the F₂-linear image of the bit vector
//! `(bit_b(q[e_j]))_j` under the `n × 256` matrix whose row `j` is
//! `(eq(z_AB, e_j), eq(z_C, e_j))`, each F₁₂₈ element read as 128 bits
//! ([`bit_mask_rows`]). If that matrix has rank 256, the image of uniform
//! bits is uniform on F₁₂₈², whatever the rest of `q` is. The matrix does
//! not depend on `b` and different `b` use disjoint bits, so one rank test
//! covers all 128 pairs and the 256 values are jointly uniform.
//!
//! The matrix is a function of the two claim points only, which the
//! verifier also knows: the test is public ([`check_bit_mask_rank`]). The
//! prover runs it as soon as both points are known and, if it fails,
//! discards everything and restarts the proof with fresh randomness (new
//! mask rows, so a new commitment and new challenges).
//!
//! # Structure of the coefficients
//!
//! The zerocheck fixes the coordinates `r[6..13]` of its eq point to
//! protocol constants ([`zerocheck_r_rest`]), and the C claim drops the
//! first of them into the in-word part. So the C point's word coordinates
//! 0–5, the six lowest row bits of a word address, are the same in every
//! proof. Within a group of words that differ only in those six bits (a
//! *class*), the C-side coefficients are `κ·v` with `v` in one fixed space
//! `V` of dimension at most 64 and `κ` the random factor of the class. Rank
//! 256 therefore needs at least four classes; the mask table places its
//! bit-mask words in 26 (13 columns × 2 blocks of 64 rows). The AB point has
//! no fixed coordinate.
//!
//! # How often the test fails
//!
//! Write the coefficient of word `(h, col, i)` (row bit 6, column, six low
//! row bits) as `(K_AB·α_{h,col}·e_i, K_C·β_{h,col}·v_i)`, where `e_i`, `v_i`
//! are the eq values of the six low coordinates (`v_i` fixed, spanning a
//! space of dimension exactly 64), `α`, `β` the eq values of the five class
//! coordinates and `K_AB`, `K_C` common non-zero factors. A rank defect is a
//! non-zero `(λ, μ) ∈ F₁₂₈²` with `(α_c·λ, β_c·μ) ∈ Z` for every class `c`,
//! where `Z` (dimension 192) is the annihilator of the base class. `Z` is
//! F₂-linear, so the condition extends to F₂-sums of class pairs taken with
//! the same coefficients on both sides, and summing over the classes above a
//! monomial gives the monomial pairs `(t^S, s^S)` of the class coordinates
//! for every `S` whose column part avoids the three unused columns 0–2. Five
//! of them, `{c2}, {h,c2}, {c0,c2}, {c1,c2}, {c3}`, each bring one fresh
//! uniform coordinate on each side, so given the earlier ones each pair
//! `(α·λ, β·μ)` is uniform on `(F₁₂₈*)²` and lands in `Z` with probability
//! `2^-64`. A union bound over `(λ, μ)` gives at most `2^256·2^-320 = 2^-64`
//! when both are non-zero and `2^-192` otherwise, plus `≤ 6·2^-64` for the
//! event that the six random low AB coordinates give `dim span{e_i} < 64`:
//! `Pr[test fails] ≤ 2^-61` for this placement. Over 1.2·10^7 sampled
//! points at three sizes no failure occurred; with four classes the failure
//! rate (0.71) is that of a uniform 256 × 256 matrix, with five none was seen.
//!
//! # The claim values
//!
//! In zero-knowledge mode the Boolean PIOPs end with padded (affine) claim
//! values, while the opening checks each claim value against the sent
//! `s_hat_v`. The verifier hands the opening the public value
//! [`claim_value_from_s_hat_v`] and records that the PIOP's affine value
//! equals it ([`tie_claim_to_s_hat_v`]).

use std::collections::HashMap;

use crate::{
    field::F128,
    lincheck::QuirkyPoint,
    pcs::{
        LOG_PACKING,
        ring_switch::{build_claim_weights_from_skip, claim_check},
    },
    zerocheck::{
        K_SKIP,
        univariate_skip_optimized::{medium_challenges_ghash, small_challenges_ghash},
    },
    zk::{ConstraintSink, MsgValue, ZkError},
};

/// The rank a bit-mask matrix needs: 128 bits for each of the two claims.
pub const FULL_RANK: usize = 256;

/// Number of zerocheck eq coordinates after the skip block that are protocol
/// constants: three "small" and four "medium" ones.
pub const FIXED_EQ_COORDS: usize = 7;

/// One row of the bit-mask matrix: `[eq(z_AB, e), eq(z_C, e)]`, each as the
/// 128 bits of an F₁₂₈ element (`lo` in the low half, `hi` in the high half).
pub type BitRow = [u128; 2];

/// The F₁₂₈ element `x` as 128 bits, bit `k` being bit `k` of the packed word.
#[inline]
pub fn f128_bits(x: F128) -> u128 {
    (u128::from(x.hi) << 64) | u128::from(x.lo)
}

/// The word-level coordinates of a claim point: coordinate `k` weights bit
/// `k` of the padded word address. The ring-switched point is
/// `x_inner_rest ‖ x_outer`; its first coordinate is bit 6 of the in-word
/// index, so the word-level coordinates are the rest.
pub fn word_coordinates(point: &QuirkyPoint) -> Vec<F128> {
    let mut full: Vec<F128> = point
        .x_inner_rest
        .iter()
        .chain(point.x_outer.iter())
        .copied()
        .collect();
    assert!(
        !full.is_empty(),
        "a claim point has at least the in-word bit 6"
    );
    full.remove(0);
    full
}

/// `eq(coords, index) = Π_k (bit_k(index) ? c_k : 1 + c_k)`. The index must
/// lie in the cube `{0,1}^coords.len()`.
pub fn eq_at(coords: &[F128], index: usize) -> F128 {
    assert!(
        coords.len() >= usize::BITS as usize || index >> coords.len() == 0,
        "word address {index} outside a cube of {} coordinates",
        coords.len()
    );
    coords.iter().enumerate().fold(F128::ONE, |acc, (k, &c)| {
        if (index >> k) & 1 == 1 {
            acc * c
        } else {
            acc * (F128::ONE + c)
        }
    })
}

/// `eq(coords, ·)` on a list of addresses, sharing the work of the low
/// `LOW_BITS` coordinates (one table) and of the high part (one product per
/// distinct high part). Bit-mask words come in classes of consecutive rows,
/// so the high part repeats.
fn eq_on_words(coords: &[F128], words: &[usize]) -> Vec<F128> {
    const LOW_BITS: usize = 7;
    let low = LOW_BITS.min(coords.len());
    let mut table = vec![F128::ONE];
    for &c in &coords[..low] {
        let mut next = Vec::with_capacity(table.len() * 2);
        next.extend(table.iter().map(|&t| t * (F128::ONE + c)));
        next.extend(table.iter().map(|&t| t * c));
        table = next;
    }
    let high_coords = &coords[low..];
    let mut high: HashMap<usize, F128> = HashMap::new();
    words
        .iter()
        .map(|&e| {
            let h = e >> low;
            let hv = *high.entry(h).or_insert_with(|| eq_at(high_coords, h));
            table[e & ((1 << low) - 1)] * hv
        })
        .collect()
}

/// The bit-mask matrix: one [`BitRow`] per word of `words`, from the AB and
/// C word-level coordinates ([`word_coordinates`]).
pub fn bit_mask_rows(ab_coords: &[F128], c_coords: &[F128], words: &[usize]) -> Vec<BitRow> {
    let ab = eq_on_words(ab_coords, words);
    let c = eq_on_words(c_coords, words);
    ab.into_iter()
        .zip(c)
        .map(|(a, c)| [f128_bits(a), f128_bits(c)])
        .collect()
}

/// Index of the highest set bit of a row (`0..256`), `None` for zero.
#[inline]
fn lead(row: &BitRow) -> Option<usize> {
    if row[1] != 0 {
        Some(255 - row[1].leading_zeros() as usize)
    } else if row[0] != 0 {
        Some(127 - row[0].leading_zeros() as usize)
    } else {
        None
    }
}

#[inline]
fn xor_into(dst: &mut BitRow, src: &BitRow) {
    dst[0] ^= src[0];
    dst[1] ^= src[1];
}

/// F₂-rank of a list of 256-bit rows. Stops as soon as the rank is
/// [`FULL_RANK`].
pub fn f2_rank(rows: &[BitRow]) -> usize {
    let mut pivot: Vec<Option<BitRow>> = vec![None; FULL_RANK];
    let mut rank = 0;
    for row in rows {
        let mut r = *row;
        while let Some(p) = lead(&r) {
            match &pivot[p] {
                Some(b) => xor_into(&mut r, b),
                None => {
                    pivot[p] = Some(r);
                    rank += 1;
                    break;
                }
            }
        }
        if rank == FULL_RANK {
            break;
        }
    }
    rank
}

/// The ranks of a bit-mask matrix: the whole matrix and its two halves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitMaskRank {
    /// Rank of the `n × 256` matrix; the condition is `rank == 256`.
    pub rank: usize,
    /// Rank of the AB half (at most 128).
    pub ab_rank: usize,
    /// Rank of the C half (at most 128).
    pub c_rank: usize,
}

impl BitMaskRank {
    /// Whether the condition holds.
    pub const fn is_full(&self) -> bool {
        self.rank == FULL_RANK
    }
}

/// All three ranks of the bit-mask matrix of `words` at the two claim
/// points. For diagnostics; the prover and the verifier use
/// [`check_bit_mask_rank`].
pub fn bit_mask_rank(
    ab_point: &QuirkyPoint,
    c_point: &QuirkyPoint,
    words: &[usize],
) -> BitMaskRank {
    let rows = bit_mask_rows(
        &word_coordinates(ab_point),
        &word_coordinates(c_point),
        words,
    );
    let half = |k: usize| f2_rank(&rows.iter().map(|r| [0, r[k]]).collect::<Vec<_>>());
    BitMaskRank {
        rank: f2_rank(&rows),
        ab_rank: half(0),
        c_rank: half(1),
    }
}

/// The rank test failed: `s_hat_v` would not be uniform for these points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankDeficient {
    /// The rank reached, below [`FULL_RANK`].
    pub rank: usize,
}

impl core::fmt::Display for RankDeficient {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "bit-mask matrix has rank {} < {FULL_RANK}: s_hat_v is not uniform",
            self.rank
        )
    }
}

impl std::error::Error for RankDeficient {}

/// The rank test, as both sides run it: the bit-mask matrix of `words`
/// (padded word addresses) at the AB and C claim points has rank 256.
/// Depends only on public data.
pub fn check_bit_mask_rank(
    ab_point: &QuirkyPoint,
    c_point: &QuirkyPoint,
    words: &[usize],
) -> Result<(), RankDeficient> {
    let rows = bit_mask_rows(
        &word_coordinates(ab_point),
        &word_coordinates(c_point),
        words,
    );
    match f2_rank(&rows) {
        FULL_RANK => Ok(()),
        rank => Err(RankDeficient { rank }),
    }
}

/// The rank a bit-mask matrix needs for `claims` ring-switched claims:
/// 128 bits per claim ([`FULL_RANK`] for the two Boolean claims).
pub const fn full_rank_for(claims: usize) -> usize {
    128 * claims
}

/// The F₂-rank of the bit-mask matrix of `words` at any list of
/// ring-switched claim points: row `j` is `(eq(z_i, e_j))_i`, each element
/// read as 128 bits. With a bit bus the opening carries a third
/// ring-switched claim (the bus's, at the word point `(r_row, r_col, 0…)`),
/// whose `s_hat_v` the opening sends in the clear like the Boolean claims'.
/// The bit-mask words make all of them jointly uniform iff this rank is
/// [`full_rank_for`]`(points.len())`. Stops at that rank.
pub fn bit_mask_rank_of_claims(points: &[&QuirkyPoint], words: &[usize]) -> usize {
    let k = points.len();
    let full = full_rank_for(k);
    let cols: Vec<Vec<F128>> = points
        .iter()
        .map(|p| eq_on_words(&word_coordinates(p), words))
        .collect();
    let lead = |r: &[u128]| {
        (0..k)
            .rev()
            .find(|&l| r[l] != 0)
            .map(|l| 128 * l + 127 - r[l].leading_zeros() as usize)
    };
    let mut pivot: Vec<Option<Vec<u128>>> = vec![None; full];
    let mut rank = 0;
    for j in 0..words.len() {
        let mut r: Vec<u128> = cols.iter().map(|c| f128_bits(c[j])).collect();
        while let Some(p) = lead(&r) {
            match &pivot[p] {
                Some(b) => r.iter_mut().zip(b).for_each(|(x, y)| *x ^= y),
                None => {
                    pivot[p] = Some(r);
                    rank += 1;
                    break;
                }
            }
        }
        if rank == full {
            break;
        }
    }
    rank
}

/// The rank test for any list of ring-switched claim points
/// ([`bit_mask_rank_of_claims`]); with the two Boolean claims it is
/// [`check_bit_mask_rank`]. The error carries the rank reached (the
/// requirement is [`full_rank_for`]`(points.len())`).
pub fn check_bit_mask_rank_of_claims(
    points: &[&QuirkyPoint],
    words: &[usize],
) -> Result<(), RankDeficient> {
    match bit_mask_rank_of_claims(points, words) {
        r if r == full_rank_for(points.len()) => Ok(()),
        rank => Err(RankDeficient { rank }),
    }
}

/// The zerocheck's `r_rest = r[K_SKIP..]` for the random part `r_outer`:
/// the seven fixed coordinates ([`FIXED_EQ_COORDS`]) followed by `r_outer`.
/// This is the layout the zerocheck builds its eq point with; the C claim
/// point is `union.c_claim_point(z, &r_rest)`.
pub fn zerocheck_r_rest(r_outer: &[F128]) -> Vec<F128> {
    let mut r = Vec::with_capacity(FIXED_EQ_COORDS + r_outer.len());
    r.extend_from_slice(&small_challenges_ghash());
    r.extend_from_slice(&medium_challenges_ghash());
    debug_assert_eq!(r.len(), FIXED_EQ_COORDS);
    r.extend_from_slice(r_outer);
    r
}

/// Length of the zerocheck's `r_outer` for a Boolean region of `m_bool`
/// bit variables.
pub const fn zerocheck_r_outer_len(m_bool: usize) -> usize {
    m_bool - K_SKIP - FIXED_EQ_COORDS
}

/// The claim value that the opening's ring-switching check accepts for a
/// claim at `point` with the sent `s_hat_v`: `Σ_i w_i·s_hat_v[i]`, `w` being
/// the weights of the skip point and of the in-word bit 6 (the first
/// coordinate of `x_inner_rest ‖ x_outer`). A public function of public
/// data.
pub fn claim_value_from_s_hat_v(point: &QuirkyPoint, s_hat_v: &[F128]) -> F128 {
    assert_eq!(s_hat_v.len(), 1 << LOG_PACKING);
    let bit6 = *point
        .x_inner_rest
        .first()
        .or(point.x_outer.first())
        .expect("a claim point has the in-word bit 6");
    let weights = build_claim_weights_from_skip(&point.z_skip.weights(LOG_PACKING - 1), bit6);
    claim_check(&weights, s_hat_v)
}

/// Record that a PIOP's claim value (`value`, affine in the pads in
/// zero-knowledge mode) equals the value fixed by the sent `s_hat_v`, and
/// return that public value for the opening. In the clear this is an
/// equality test.
pub fn tie_claim_to_s_hat_v<V: MsgValue, S: ConstraintSink<V>>(
    sink: &mut S,
    value: &V,
    point: &QuirkyPoint,
    s_hat_v: &[F128],
    label: &'static str,
) -> Result<F128, ZkError> {
    let public = claim_value_from_s_hat_v(point, s_hat_v);
    sink.assert_eq(value, &V::from_public(public), label)?;
    Ok(public)
}

/// An echelon basis of a list of rows that remembers, for each basis row,
/// which input rows it is the sum of. Used to solve
/// `Σ_{j ∈ S} row_j = target` for `S`.
pub struct F2Solver {
    n: usize,
    /// Indexed by leading bit: the reduced row and its combination of
    /// input rows (a bit set over `0..n`).
    pivot: Vec<Option<(BitRow, Vec<u64>)>>,
    rank: usize,
}

impl F2Solver {
    /// The echelon basis of `rows`.
    pub fn new(rows: &[BitRow]) -> Self {
        let n = rows.len();
        let words = n.div_ceil(64);
        let mut pivot: Vec<Option<(BitRow, Vec<u64>)>> = vec![None; FULL_RANK];
        let mut rank = 0;
        for (j, row) in rows.iter().enumerate() {
            let mut r = *row;
            let mut comb = vec![0u64; words];
            comb[j / 64] |= 1 << (j % 64);
            while let Some(p) = lead(&r) {
                match &pivot[p] {
                    Some((b, bc)) => {
                        xor_into(&mut r, b);
                        comb.iter_mut().zip(bc).for_each(|(x, y)| *x ^= y);
                    }
                    None => {
                        pivot[p] = Some((r, comb));
                        rank += 1;
                        break;
                    }
                }
            }
        }
        Self { n, pivot, rank }
    }

    /// Rank of the input rows.
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// A set `S` of input-row indices with `Σ_{j ∈ S} row_j = target`, or
    /// `None` if `target` is outside the row space.
    pub fn solve(&self, target: BitRow) -> Option<Vec<usize>> {
        let mut r = target;
        let mut comb = vec![0u64; self.n.div_ceil(64)];
        while let Some(p) = lead(&r) {
            let (b, bc) = self.pivot[p].as_ref()?;
            xor_into(&mut r, b);
            comb.iter_mut().zip(bc).for_each(|(x, y)| *x ^= y);
        }
        Some(
            (0..self.n)
                .filter(|&j| (comb[j / 64] >> (j % 64)) & 1 == 1)
                .collect(),
        )
    }
}

/// For each in-word bit `b`, the bit-mask words whose bit `b` must flip so
/// that the pair `(s_hat_v^AB[b], s_hat_v^C[b])` moves by
/// `(delta_ab[b], delta_c[b])`. Flipping bit `b` of word `e_j` moves the
/// pair by row `j` of the bit-mask matrix, so this is one solve per bit.
/// `None` if some shift is outside the row space (never under full rank).
///
/// This is the map a simulator, or a coupling of two witnesses, uses: under
/// the rank condition every shift is reachable, and bit flips are a
/// bijection on uniform bits.
pub fn mask_bit_flips(
    ab_point: &QuirkyPoint,
    c_point: &QuirkyPoint,
    words: &[usize],
    delta_ab: &[F128],
    delta_c: &[F128],
) -> Option<Vec<Vec<usize>>> {
    assert_eq!(delta_ab.len(), 128);
    assert_eq!(delta_c.len(), 128);
    let rows = bit_mask_rows(
        &word_coordinates(ab_point),
        &word_coordinates(c_point),
        words,
    );
    let solver = F2Solver::new(&rows);
    (0..128)
        .map(|b| {
            solver
                .solve([f128_bits(delta_ab[b]), f128_bits(delta_c[b])])
                .map(|s| s.into_iter().map(|j| words[j]).collect())
        })
        .collect()
}

/// [`mask_bit_flips`] for any number of ring-switched claims: per in-word
/// bit `b`, the mask words whose bit `b` to flip so that every claim's
/// `s_hat_v[b]` moves by `deltas[i][b]` (claim `i` at `points[i]`). `None`
/// if some shift is outside the span (the rank condition fails). This is
/// the simulator's map, and the coupling of two witnesses' proofs uses it.
pub fn mask_bit_flips_of_claims(
    points: &[&QuirkyPoint],
    words: &[usize],
    deltas: &[&[F128]],
) -> Option<Vec<Vec<usize>>> {
    let k = points.len();
    assert_eq!(deltas.len(), k);
    assert!(deltas.iter().all(|d| d.len() == 128));
    let cols: Vec<Vec<F128>> = points
        .iter()
        .map(|p| eq_on_words(&word_coordinates(p), words))
        .collect();
    let lead = |r: &[u128]| {
        (0..k)
            .rev()
            .find(|&l| r[l] != 0)
            .map(|l| 128 * l + 127 - r[l].leading_zeros() as usize)
    };
    let limbs = words.len().div_ceil(64);
    // Echelon rows with the set of mask words that sums to each.
    let mut pivot: Vec<Option<(Vec<u128>, Vec<u64>)>> = vec![None; 128 * k];
    for j in 0..words.len() {
        let mut r: Vec<u128> = cols.iter().map(|c| f128_bits(c[j])).collect();
        let mut comb = vec![0u64; limbs];
        comb[j / 64] |= 1 << (j % 64);
        while let Some(p) = lead(&r) {
            match &pivot[p] {
                Some((b, cb)) => {
                    r.iter_mut().zip(b).for_each(|(x, y)| *x ^= y);
                    comb.iter_mut().zip(cb).for_each(|(x, y)| *x ^= y);
                }
                None => {
                    pivot[p] = Some((r, comb));
                    break;
                }
            }
        }
    }
    (0..128)
        .map(|b| {
            let mut r: Vec<u128> = deltas.iter().map(|d| f128_bits(d[b])).collect();
            let mut comb = vec![0u64; limbs];
            while let Some(p) = lead(&r) {
                let (row, cb) = pivot[p].as_ref()?;
                r.iter_mut().zip(row).for_each(|(x, y)| *x ^= y);
                comb.iter_mut().zip(cb).for_each(|(x, y)| *x ^= y);
            }
            Some(
                (0..words.len())
                    .filter(|&j| comb[j / 64] >> (j % 64) & 1 == 1)
                    .map(|j| words[j])
                    .collect(),
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{lincheck::SkipPoint, test_rng::Rng};

    fn point(rng: &mut Rng, coords: Vec<F128>) -> QuirkyPoint {
        QuirkyPoint {
            z_skip: SkipPoint::Phi8(rng.f128()),
            x_inner_rest: vec![rng.f128()],
            x_outer: coords,
        }
    }

    #[test]
    fn eq_on_words_matches_the_product_formula() {
        let mut rng = Rng::new(7);
        let coords = rng.f128_vec(12);
        let words: Vec<usize> = (0..300).map(|_| rng.below(1 << 12)).collect();
        let fast = eq_on_words(&coords, &words);
        for (&e, v) in words.iter().zip(fast) {
            assert_eq!(v, eq_at(&coords, e));
        }
        // Fewer coordinates than the shared low table.
        let short = rng.f128_vec(3);
        assert_eq!(eq_on_words(&short, &[5])[0], eq_at(&short, 5));
    }

    #[test]
    fn word_coordinates_drop_the_in_word_bit() {
        let mut rng = Rng::new(8);
        let p = QuirkyPoint {
            z_skip: SkipPoint::Phi8(rng.f128()),
            x_inner_rest: rng.f128_vec(2),
            x_outer: rng.f128_vec(3),
        };
        let w = word_coordinates(&p);
        assert_eq!(w.len(), 4);
        assert_eq!(w[0], p.x_inner_rest[1]);
        assert_eq!(&w[1..], &p.x_outer[..]);
    }

    #[test]
    fn rank_of_random_rows_and_of_dependent_rows() {
        let mut rng = Rng::new(9);
        let mut rand_row = || [f128_bits(rng.f128()), f128_bits(rng.f128())];
        let rows: Vec<BitRow> = (0..300).map(|_| rand_row()).collect();
        assert_eq!(f2_rank(&rows), FULL_RANK);
        // 200 independent rows plus their pairwise sums: rank 200.
        let base: Vec<BitRow> = rows[..200].to_vec();
        let mut dep = base.clone();
        for w in base.windows(2) {
            let mut r = w[0];
            xor_into(&mut r, &w[1]);
            dep.push(r);
        }
        assert_eq!(f2_rank(&dep), 200);
        assert_eq!(F2Solver::new(&dep).rank(), 200);
        assert_eq!(f2_rank(&[]), 0);
        assert_eq!(f2_rank(&[[0, 0]]), 0);
    }

    /// The rank over a list of claims agrees with the two-claim rank, and a
    /// third claim needs 128 more independent rows.
    #[test]
    fn rank_of_claims_generalizes_the_two_claim_rank() {
        let mut rng = Rng::new(0x3C1A_0001);
        let m = 12;
        let words: Vec<usize> = (0..600)
            .map(|_| rng.next_u64() as usize % (1 << m))
            .collect();
        let pts: Vec<QuirkyPoint> = (0..3)
            .map(|_| {
                let c = rng.f128_vec(m);
                point(&mut rng, c)
            })
            .collect();
        let two = bit_mask_rows(
            &word_coordinates(&pts[0]),
            &word_coordinates(&pts[1]),
            &words,
        );
        assert_eq!(
            bit_mask_rank_of_claims(&[&pts[0], &pts[1]], &words),
            f2_rank(&two)
        );
        assert_eq!(
            bit_mask_rank_of_claims(&[&pts[0], &pts[1], &pts[2]], &words),
            384
        );
        assert_eq!(
            check_bit_mask_rank_of_claims(&[&pts[0], &pts[1], &pts[2]], &words[..300]),
            Err(RankDeficient {
                rank: bit_mask_rank_of_claims(&[&pts[0], &pts[1], &pts[2]], &words[..300])
            })
        );
        assert!(bit_mask_rank_of_claims(&[&pts[0], &pts[1], &pts[2]], &words[..300]) <= 300);
        // A claim repeated adds nothing.
        assert!(check_bit_mask_rank_of_claims(&[&pts[0], &pts[0]], &words).is_err());
    }

    #[test]
    fn solver_finds_a_combination_or_reports_none() {
        let mut rng = Rng::new(10);
        let rows: Vec<BitRow> = (0..100)
            .map(|_| [f128_bits(rng.f128()), f128_bits(rng.f128())])
            .collect();
        let solver = F2Solver::new(&rows);
        // A target inside the span.
        let pick = [3usize, 17, 18, 64, 99];
        let mut t = [0, 0];
        pick.iter().for_each(|&j| xor_into(&mut t, &rows[j]));
        let s = solver.solve(t).expect("in the span");
        let mut back = [0, 0];
        s.iter().for_each(|&j| xor_into(&mut back, &rows[j]));
        assert_eq!(back, t);
        // 100 rows span 100 of 256 dimensions: a random target is outside.
        assert!(
            solver
                .solve([f128_bits(rng.f128()), f128_bits(rng.f128())])
                .is_none()
        );
        assert_eq!(solver.solve([0, 0]), Some(Vec::new()));
    }

    /// The structure behind the placement: words that differ only in the six
    /// lowest address bits share the C-side factor of every other
    /// coordinate, so one such class has C-side rank at most 64 and the
    /// pair can never reach 256. Spreading the same number of words over
    /// several classes does.
    #[test]
    fn one_class_never_reaches_full_rank() {
        let mut rng = Rng::new(11);
        let n_coords = 16;
        for _ in 0..50 {
            let mut c = rng.f128_vec(n_coords);
            c[..6].copy_from_slice(&zerocheck_r_rest(&[])[1..7]);
            let a = rng.f128_vec(n_coords);
            let ab = point(&mut rng, a);
            let cp = point(&mut rng, c);
            // One class: 64 words with the same high part.
            let class: Vec<usize> = (0..64).map(|i| (5 << 6) | i).collect();
            let r = bit_mask_rank(&ab, &cp, &class);
            assert!(r.c_rank <= 64 && r.rank <= 128 && !r.is_full(), "{r:?}");
            assert!(check_bit_mask_rank(&ab, &cp, &class).is_err());
            // Eight classes of 64 words (512 words) in distinct high parts.
            let spread: Vec<usize> = (0..8)
                .flat_map(|h| (0..64).map(move |i| ((3 + h) << 6) | i))
                .collect();
            assert!(bit_mask_rank(&ab, &cp, &spread).is_full());
        }
    }

    /// The step of the failure bound that turns the classes into fresh
    /// uniform pairs: summing the class factors `eq(t, j)`, `eq(s, j)` over
    /// the classes `j ⊇ S` gives `(t^S, s^S)` for each of the five monomials,
    /// and only classes of the placement (column ≥ 3) take part.
    #[test]
    fn class_sums_give_the_fresh_monomial_pairs() {
        // Class index bits: 0 = row bit 6, 1..5 = column bits c0..c3.
        const H: usize = 1;
        const C0: usize = 2;
        const C1: usize = 4;
        const C2: usize = 8;
        const C3: usize = 16;
        let mut rng = Rng::new(13);
        let (t, s) = (rng.f128_vec(5), rng.f128_vec(5));
        let classes: Vec<usize> = (0..32).filter(|j| j >> 1 >= 3).collect();
        assert_eq!(classes.len(), 26);
        for set in [C2, H | C2, C0 | C2, C1 | C2, C3] {
            let above: Vec<usize> = (0..32).filter(|j| j & set == set).collect();
            assert!(above.iter().all(|j| classes.contains(j)), "S = {set:#b}");
            let sum = |x: &[F128]| above.iter().fold(F128::ZERO, |a, &j| a + eq_at(x, j));
            let mono = |x: &[F128]| {
                (0..5)
                    .filter(|k| (set >> k) & 1 == 1)
                    .fold(F128::ONE, |a, k| a * x[k])
            };
            assert_eq!((sum(&t), sum(&s)), (mono(&t), mono(&s)), "S = {set:#b}");
        }
    }

    /// The placement for three claims (512 rows: row bits 6, 7, 8 and the
    /// four column bits, columns 3–15, 104 classes): the seven monomials
    /// `{c2}, {h0,c2}, {h1,c2}, {h2,c2}, {c0,c2}, {c1,c2}, {c3}` each have
    /// every superset among the classes, so summing the class factors over
    /// those supersets gives the monomial pair, and each brings one fresh
    /// coordinate per point. Seven fresh coordinates give the union bound
    /// `2^(128·3)·2^(-64·7) = 2^-64` for three claim points.
    #[test]
    fn the_three_claim_placement_gives_seven_fresh_monomials() {
        // Class index bits: 0..3 = row bits 6, 7, 8; 3..7 = column bits.
        const H0: usize = 1;
        const H1: usize = 2;
        const H2: usize = 4;
        const C0: usize = 8;
        const C1: usize = 16;
        const C2: usize = 32;
        const C3: usize = 64;
        let classes: Vec<usize> = (0..128).filter(|j| j >> 3 >= 3).collect();
        assert_eq!(classes.len(), 104);
        let mut rng = Rng::new(15);
        let pts: Vec<Vec<F128>> = (0..3).map(|_| rng.f128_vec(7)).collect();
        let sets = [C2, H0 | C2, H1 | C2, H2 | C2, C0 | C2, C1 | C2, C3];
        let mut seen = 0usize;
        for set in sets {
            let fresh = set & !seen;
            assert_eq!(fresh.count_ones(), 1, "one fresh coordinate in {set:#b}");
            seen |= set;
            let above: Vec<usize> = (0..128).filter(|j| j & set == set).collect();
            assert!(above.iter().all(|j| classes.contains(j)), "S = {set:#b}");
            for x in &pts {
                let sum = above.iter().fold(F128::ZERO, |a, &j| a + eq_at(x, j));
                let mono = (0..7)
                    .filter(|k| (set >> k) & 1 == 1)
                    .fold(F128::ONE, |a, k| a * x[k]);
                assert_eq!(sum, mono, "S = {set:#b}");
            }
        }
        assert_eq!(seen, 127, "all seven class coordinates are used");
    }

    #[test]
    fn claim_tie_records_one_constraint_on_a_padded_value() {
        use crate::zk::{Aff, ClearChecks, ConstraintCollector, PadIndex};
        let mut rng = Rng::new(14);
        let p = QuirkyPoint {
            z_skip: SkipPoint::Phi8(rng.f128()),
            x_inner_rest: vec![rng.f128()],
            x_outer: rng.f128_vec(5),
        };
        let s_hat_v = rng.f128_vec(128);
        let v = claim_value_from_s_hat_v(&p, &s_hat_v);
        // In the clear: equal passes, different fails.
        assert_eq!(
            tie_claim_to_s_hat_v(&mut ClearChecks, &v, &p, &s_hat_v, "c"),
            Ok(v)
        );
        assert_eq!(
            tie_claim_to_s_hat_v(&mut ClearChecks, &(v + F128::ONE), &p, &s_hat_v, "c"),
            Err(ZkError::CheckFailed("c"))
        );
        // Padded: the value `sent − h` gives one constraint, which holds
        // exactly when the pad is `sent − v`.
        let sent = rng.f128();
        let value = Aff::received(sent, PadIndex(3));
        let mut col = ConstraintCollector::new();
        assert_eq!(
            tie_claim_to_s_hat_v(&mut col, &value, &p, &s_hat_v, "c"),
            Ok(v)
        );
        assert_eq!(col.len(), 1);
        assert!(col.constraints()[0].holds(|_| sent + v));
        assert!(!col.constraints()[0].holds(|_| sent));
    }

    #[test]
    fn flips_move_the_pair_by_the_requested_shift() {
        let mut rng = Rng::new(12);
        let a = rng.f128_vec(10);
        let ab = point(&mut rng, a);
        let mut c = rng.f128_vec(10);
        c[..6].copy_from_slice(&zerocheck_r_rest(&[])[1..7]);
        let cp = point(&mut rng, c);
        let words: Vec<usize> = (0..8)
            .flat_map(|h| (0..64).map(move |i| ((8 + h) << 6) | i))
            .collect();
        assert!(bit_mask_rank(&ab, &cp, &words).is_full());
        let d_ab = rng.f128_vec(128);
        let d_c = rng.f128_vec(128);
        let flips = mask_bit_flips(&ab, &cp, &words, &d_ab, &d_c).expect("full rank");
        let (zab, zc) = (word_coordinates(&ab), word_coordinates(&cp));
        for b in 0..128 {
            let (mut sa, mut sc) = (F128::ZERO, F128::ZERO);
            for &e in &flips[b] {
                sa += eq_at(&zab, e);
                sc += eq_at(&zc, e);
            }
            assert_eq!((sa, sc), (d_ab[b], d_c[b]), "bit {b}");
        }
    }

    /// The empirical failure rate of the rank test for the mask table's
    /// placements, the rank computation alone: bit-mask words at
    /// `base + (col << ν) + row` (columns 3–15, `rows` live rows), claim
    /// points with the structure of a proof's (the AB and the bit-bus point
    /// uniform in every word coordinate; the C point with its six lowest
    /// word coordinates fixed to the zerocheck's constants, the rest
    /// uniform). Draws: `FLOCK_RANK_DRAWS` (default 10^6) per case.
    /// Run with `cargo test --release -p flock-core --lib rank_failure_rate
    /// -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement: about a minute per million draws on 16 threads"]
    fn rank_failure_rate_measurement() {
        use rayon::prelude::{IntoParallelIterator, ParallelIterator};
        let draws: u64 = std::env::var("FLOCK_RANK_DRAWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1_000_000);
        let c_fixed: Vec<F128> = zerocheck_r_rest(&[])[1..7].to_vec();
        // (claims, rows, nu, word coordinates, base word of the mask slot,
        // bit-mask columns). The last case keeps two columns (four
        // classes): a placement below the bound, as a check that the
        // harness sees failures (a uniform 256-row matrix fails w.p. 0.71).
        let cases = [
            (2usize, 128usize, 10usize, 15usize, 1usize << 14, 3..16),
            (3, 512, 13, 19, 1 << 17, 3..16),
            (3, 128, 13, 19, 1 << 17, 3..16),
            (2, 128, 10, 15, 1 << 14, 3..5),
        ];
        for (claims, rows, nu, coords, base, cols) in cases {
            let words: Vec<usize> = cols
                .flat_map(|col| (0..rows).map(move |row| base + (col << nu) + row))
                .collect();
            let t = std::time::Instant::now();
            let (fails, min_rank) = (0..draws)
                .into_par_iter()
                .map(|d| {
                    let mut rng = Rng::new(
                        0x5A4E_0000_0000 ^ (claims as u64) << 40 ^ (rows as u64) << 28 ^ d,
                    );
                    let mut pts = Vec::with_capacity(claims);
                    for i in 0..claims {
                        let mut c = rng.f128_vec(coords);
                        if i == 1 {
                            c[..6].copy_from_slice(&c_fixed);
                        }
                        pts.push(point(&mut rng, c));
                    }
                    let refs: Vec<&QuirkyPoint> = pts.iter().collect();
                    let r = bit_mask_rank_of_claims(&refs, &words);
                    (u64::from(r < full_rank_for(claims)), r)
                })
                .reduce(|| (0, usize::MAX), |a, b| (a.0 + b.0, a.1.min(b.1)));
            eprintln!(
                "claims {claims}, rows {rows} ({} words, {} classes): {fails} rank failures \
                 in {draws} draws (lowest rank {min_rank} of {}), {:.1} s",
                words.len(),
                words.len() / 64,
                full_rank_for(claims),
                t.elapsed().as_secs_f64()
            );
        }
    }
}
