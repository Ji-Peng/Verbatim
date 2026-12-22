use core::{
    arch::aarch64::{
        uint64x2_t, vdupq_n_u64, veorq_u64, vextq_u64, vgetq_lane_u64, vmull_p64, vshlq_n_u64,
        vshrq_n_u64, vzip1q_u64, vzip2q_u64,
    },
    mem::transmute,
};

use crate::gf2_128::{F128, F256Unreduced, ghash_reduce};

/// 64×64 carry-less product, returned as a 128-bit vector.
///
/// # Safety
/// Caller must ensure the `aes` target feature is enabled (statically
/// satisfied here because every caller is itself `#[target_feature(enable = "aes")]`).
#[inline]
#[target_feature(enable = "aes")]
unsafe fn pmull(a: u64, b: u64) -> uint64x2_t {
    let prod = vmull_p64(a, b);
    // SAFETY: u128 and uint64x2_t are both 128-bit, 16-byte-aligned values;
    // transmute is a bit-level reinterpret with no UB.
    unsafe { transmute::<u128, uint64x2_t>(prod) }
}

/// Schoolbook 4 PMULL — fully independent products, then scalar reduction.
///
/// # Safety
/// Requires the `aes` target feature (compiles to PMULL); only call where
/// `aes` is statically enabled or has been runtime-detected.
#[target_feature(enable = "aes")]
pub unsafe fn ghash_mul_schoolbook(a: F128, b: F128) -> F128 {
    // SAFETY: function carries the aes target feature; helper calls below
    // require that and nothing else.
    unsafe {
        let p_ll = pmull(a.lo, b.lo);
        let p_lh = pmull(a.lo, b.hi);
        let p_hl = pmull(a.hi, b.lo);
        let p_hh = pmull(a.hi, b.hi);

        let ll_lo = vgetq_lane_u64::<0>(p_ll);
        let ll_hi = vgetq_lane_u64::<1>(p_ll);
        let hh_lo = vgetq_lane_u64::<0>(p_hh);
        let hh_hi = vgetq_lane_u64::<1>(p_hh);
        let cross = veorq_u64(p_lh, p_hl);
        let cr_lo = vgetq_lane_u64::<0>(cross);
        let cr_hi = vgetq_lane_u64::<1>(cross);

        ghash_reduce(ll_lo, ll_hi ^ cr_lo, hh_lo ^ cr_hi, hh_hi)
    }
}

/// Karatsuba 3 PMULL — middle term depends on XOR of inputs (one stall on
/// CPUs with 2 PMULL units).
///
/// # Safety
/// Requires the `aes` target feature (compiles to PMULL); only call where
/// `aes` is statically enabled or has been runtime-detected.
#[target_feature(enable = "aes")]
pub unsafe fn ghash_mul_karatsuba(a: F128, b: F128) -> F128 {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let p0 = pmull(a.lo, b.lo);
        let p1 = pmull(a.hi, b.hi);
        let pm = pmull(a.lo ^ a.hi, b.lo ^ b.hi);

        let p0_lo = vgetq_lane_u64::<0>(p0);
        let p0_hi = vgetq_lane_u64::<1>(p0);
        let p1_lo = vgetq_lane_u64::<0>(p1);
        let p1_hi = vgetq_lane_u64::<1>(p1);
        let pm_lo = vgetq_lane_u64::<0>(pm);
        let pm_hi = vgetq_lane_u64::<1>(pm);

        let cross_lo = pm_lo ^ p0_lo ^ p1_lo;
        let cross_hi = pm_hi ^ p0_hi ^ p1_hi;

        ghash_reduce(p0_lo, p0_hi ^ cross_lo, p1_lo ^ cross_hi, p1_hi)
    }
}

/// Karatsuba 3 PMULL + Barrett 2 PMULL = 5 PMULL total.
/// `r_hi = hi_hi · 0x87` depends only on `d2`, not `d1`, so it can issue
/// in parallel with the cross-term computation.
///
/// # Safety
/// Requires the `aes` target feature (compiles to PMULL); only call where
/// `aes` is statically enabled or has been runtime-detected.
#[target_feature(enable = "aes")]
pub unsafe fn ghash_mul_karatsuba_barrett(a: F128, b: F128) -> F128 {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let d0 = pmull(a.lo, b.lo);
        let d2 = pmull(a.hi, b.hi);
        let dm = pmull(a.lo ^ a.hi, b.lo ^ b.hi);
        let d1 = veorq_u64(veorq_u64(dm, d0), d2);

        let d0_lo = vgetq_lane_u64::<0>(d0);
        let d0_hi = vgetq_lane_u64::<1>(d0);
        let d1_lo = vgetq_lane_u64::<0>(d1);
        let d1_hi = vgetq_lane_u64::<1>(d1);
        let d2_lo = vgetq_lane_u64::<0>(d2);
        let d2_hi = vgetq_lane_u64::<1>(d2);

        let lo_lo = d0_lo;
        let lo_hi = d0_hi ^ d1_lo;
        let hi_lo = d2_lo ^ d1_hi;
        let hi_hi = d2_hi;

        let r_hi = pmull(hi_hi, 0x87);
        let r_lo = pmull(hi_lo, 0x87);

        let r_lo_lo = vgetq_lane_u64::<0>(r_lo);
        let r_lo_hi = vgetq_lane_u64::<1>(r_lo);
        let r_hi_lo = vgetq_lane_u64::<0>(r_hi);
        let r_hi_hi = vgetq_lane_u64::<1>(r_hi);

        // hi_hi · 0x87 has degree ≤ 70, so r_hi_hi has at most 7 bits.
        let ov = r_hi_hi;
        let corr = ov ^ (ov << 1) ^ (ov << 2) ^ (ov << 7);

        F128 {
            lo: lo_lo ^ r_lo_lo ^ corr,
            hi: lo_hi ^ r_lo_hi ^ r_hi_lo,
        }
    }
}

/// Binius-style: schoolbook 4 PMULL + recursive 2-stage reduction (2 PMULL).
/// Each stage keeps the intermediate ≤128 bits — no separate 7-bit overflow
/// term required. Total 6 PMULL but fewer scalar shifts in the dep chain.
/// Memory recorded this as the best of the four variants on M-series.
///
/// # Safety
/// Requires the `aes` target feature (compiles to PMULL); only call where
/// `aes` is statically enabled or has been runtime-detected.
#[target_feature(enable = "aes")]
pub unsafe fn ghash_mul_binius(a: F128, b: F128) -> F128 {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let zero = vdupq_n_u64(0);

        let t0 = pmull(a.lo, b.lo);
        let t1a = pmull(a.lo, b.hi);
        let t1b = pmull(a.hi, b.lo);
        let t2 = pmull(a.hi, b.hi);
        let mut t1 = veorq_u64(t1a, t1b);

        // First reduce: t1 = t1 + x^64 · t2 (mod p).
        // vextq_u64::<1>(zero, t2) = {0, t2.lo} — places t2.lo into t1.hi.
        let t2_shifted = vextq_u64::<1>(zero, t2);
        t1 = veorq_u64(t1, t2_shifted);
        let t2_hi_s = vgetq_lane_u64::<1>(t2);
        let t2_red = pmull(t2_hi_s, 0x87);
        t1 = veorq_u64(t1, t2_red);

        // Second reduce: t0 = t0 + x^64 · t1 (mod p).
        let mut t0 = t0;
        let t1_shifted = vextq_u64::<1>(zero, t1);
        t0 = veorq_u64(t0, t1_shifted);
        let t1_hi_s = vgetq_lane_u64::<1>(t1);
        let t1_red = pmull(t1_hi_s, 0x87);
        t0 = veorq_u64(t0, t1_red);

        F128 {
            lo: vgetq_lane_u64::<0>(t0),
            hi: vgetq_lane_u64::<1>(t0),
        }
    }
}

/// Batch multiply 2× F128 in parallel.
///
/// Strategy: 8 schoolbook PMULLs (4 per mul, all independent), repack the
/// four unreduced 64-bit words `(r0, r1, r2, r3)` of each product into
/// lane-paired `uint64x2_t` registers, then run the GHASH shift-XOR
/// reduction once with each NEON op handling both muls' lanes. Trades
/// the binius variant's 4 reduction-stage PMULLs (2 per mul × 2 muls)
/// for a vectorised XOR-based reduction. Worth it because PMULL is the
/// scarce resource on M-class (2 units, 1/cycle each).
///
/// # Safety
/// Requires the `aes` target feature (compiles to PMULL); only call where
/// `aes` is statically enabled or has been runtime-detected.
#[target_feature(enable = "aes")]
pub unsafe fn ghash_mul_vec2_neon(a: [F128; 2], b: [F128; 2]) -> [F128; 2] {
    // SAFETY: function carries the aes target feature; pmull requires it.
    unsafe {
        // 8 independent schoolbook PMULLs.
        let p0_ll = pmull(a[0].lo, b[0].lo);
        let p0_lh = pmull(a[0].lo, b[0].hi);
        let p0_hl = pmull(a[0].hi, b[0].lo);
        let p0_hh = pmull(a[0].hi, b[0].hi);
        let p1_ll = pmull(a[1].lo, b[1].lo);
        let p1_lh = pmull(a[1].lo, b[1].hi);
        let p1_hl = pmull(a[1].hi, b[1].lo);
        let p1_hh = pmull(a[1].hi, b[1].hi);

        // Per-mul cross terms (lh + hl).
        let c0 = veorq_u64(p0_lh, p0_hl);
        let c1 = veorq_u64(p1_lh, p1_hl);

        // Lane-paired (mul0, mul1) layout for each word position.
        //   r0 = ll_lo
        //   r1 = ll_hi ^ cross_lo
        //   r2 = hh_lo ^ cross_hi
        //   r3 = hh_hi
        let r0 = vzip1q_u64(p0_ll, p1_ll);
        let ll_hi = vzip2q_u64(p0_ll, p1_ll);
        let c_lo = vzip1q_u64(c0, c1);
        let r1 = veorq_u64(ll_hi, c_lo);
        let hh_lo = vzip1q_u64(p0_hh, p1_hh);
        let c_hi = vzip2q_u64(c0, c1);
        let r2 = veorq_u64(hh_lo, c_hi);
        let r3 = vzip2q_u64(p0_hh, p1_hh);

        // Vectorised GHASH reduction: fold (r2, r3) into (r0, r1) mod p,
        // where p = x^128 + x^7 + x^2 + x + 1. r(x) = x^7 + x^2 + x + 1.
        // Each shift produces (lo_part, overflow); the overflow goes into
        // the next-higher word.
        let s1_lo = vshlq_n_u64::<1>(r2);
        let s1_hi = veorq_u64(vshlq_n_u64::<1>(r3), vshrq_n_u64::<63>(r2));
        let s2_lo = vshlq_n_u64::<2>(r2);
        let s2_hi = veorq_u64(vshlq_n_u64::<2>(r3), vshrq_n_u64::<62>(r2));
        let s7_lo = vshlq_n_u64::<7>(r2);
        let s7_hi = veorq_u64(vshlq_n_u64::<7>(r3), vshrq_n_u64::<57>(r2));

        let t_lo = veorq_u64(veorq_u64(r2, s1_lo), veorq_u64(s2_lo, s7_lo));
        let t_hi = veorq_u64(veorq_u64(r3, s1_hi), veorq_u64(s2_hi, s7_hi));

        // Bits of r3 that overflowed past position 127 in the three shifts.
        let ov = veorq_u64(
            veorq_u64(vshrq_n_u64::<63>(r3), vshrq_n_u64::<62>(r3)),
            vshrq_n_u64::<57>(r3),
        );
        let corr = veorq_u64(
            veorq_u64(ov, vshlq_n_u64::<1>(ov)),
            veorq_u64(vshlq_n_u64::<2>(ov), vshlq_n_u64::<7>(ov)),
        );

        let final_lo = veorq_u64(veorq_u64(r0, t_lo), corr);
        let final_hi = veorq_u64(r1, t_hi);

        // Unpack: lane 0 → mul0, lane 1 → mul1.
        [
            F128 {
                lo: vgetq_lane_u64::<0>(final_lo),
                hi: vgetq_lane_u64::<0>(final_hi),
            },
            F128 {
                lo: vgetq_lane_u64::<1>(final_lo),
                hi: vgetq_lane_u64::<1>(final_hi),
            },
        ]
    }
}

/// Full 256-bit carry-less product `a · b`, no mod-p reduction. The standard
/// middle-cross fold is baked in: r1 = ll_hi ^ cross_lo, r2 = hh_lo ^ cross_hi.
///
/// # Safety
/// Requires the `aes` target feature (compiles to PMULL); only call where
/// `aes` is statically enabled or has been runtime-detected.
#[target_feature(enable = "aes")]
pub unsafe fn ghash_mul_unreduced_neon(a: F128, b: F128) -> F256Unreduced {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let p_ll = pmull(a.lo, b.lo);
        let p_lh = pmull(a.lo, b.hi);
        let p_hl = pmull(a.hi, b.lo);
        let p_hh = pmull(a.hi, b.hi);

        let ll_lo = vgetq_lane_u64::<0>(p_ll);
        let ll_hi = vgetq_lane_u64::<1>(p_ll);
        let hh_lo = vgetq_lane_u64::<0>(p_hh);
        let hh_hi = vgetq_lane_u64::<1>(p_hh);
        let cross = veorq_u64(p_lh, p_hl);
        let cr_lo = vgetq_lane_u64::<0>(cross);
        let cr_hi = vgetq_lane_u64::<1>(cross);

        F256Unreduced {
            r0: ll_lo,
            r1: ll_hi ^ cr_lo,
            r2: hh_lo ^ cr_hi,
            r3: hh_hi,
        }
    }
}

/// A 256-bit carry-less product kept in NEON registers.
///
/// Layout matches [`F256Unreduced`]: `lo = (r0, r1)`, `hi = (r2, r3)`, with the
/// middle-cross fold already applied. The point is to never leave the vector
/// register file: [`ghash_mul_unreduced_neon`] returns the same value as a
/// `{r0,r1,r2,r3}` struct, which costs 6 `vgetq_lane_u64` extracts per product
/// and turns each accumulate into 4 GPR XORs. Accumulating in this form is 2
/// NEON XORs and no extracts, paying the 4 extracts once at [`Self::reduce`].
#[derive(Clone, Copy)]
pub struct WideNeon {
    pub lo: uint64x2_t,
    pub hi: uint64x2_t,
}

impl WideNeon {
    /// Additive identity.
    ///
    /// # Safety
    /// aarch64 statically guarantees NEON.
    #[inline(always)]
    pub unsafe fn zero() -> Self {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            let z = vdupq_n_u64(0);
            Self { lo: z, hi: z }
        }
    }

    /// `self ^= rhs` — 2 NEON XORs, no register-file round trip.
    ///
    /// # Safety
    /// aarch64 statically guarantees NEON.
    #[inline(always)]
    pub unsafe fn xor_assign(&mut self, rhs: Self) {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            self.lo = veorq_u64(self.lo, rhs.lo);
            self.hi = veorq_u64(self.hi, rhs.hi);
        }
    }

    /// Move to the GPR-resident form, paying the 4 lane extracts once. Lets a
    /// caller keep a NEON accumulator inside a hot loop and fold it into an
    /// existing [`F256Unreduced`] total on the way out.
    ///
    /// # Safety
    /// aarch64 statically guarantees NEON.
    #[inline]
    pub unsafe fn to_unreduced(self) -> F256Unreduced {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            F256Unreduced {
                r0: vgetq_lane_u64::<0>(self.lo),
                r1: vgetq_lane_u64::<1>(self.lo),
                r2: vgetq_lane_u64::<0>(self.hi),
                r3: vgetq_lane_u64::<1>(self.hi),
            }
        }
    }

    /// Reduce mod p. Reuses the shared scalar [`ghash_reduce`]; the 4 lane
    /// extracts are paid once per accumulator, not once per product.
    ///
    /// # Safety
    /// aarch64 statically guarantees NEON.
    #[inline]
    pub unsafe fn reduce(self) -> F128 {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            ghash_reduce(
                vgetq_lane_u64::<0>(self.lo),
                vgetq_lane_u64::<1>(self.lo),
                vgetq_lane_u64::<0>(self.hi),
                vgetq_lane_u64::<1>(self.hi),
            )
        }
    }
}

/// Karatsuba split of `a · b`: returns `(ll, cross, hh)` where
/// `cross = a.lo·b.hi + a.hi·b.lo` is recovered from a single extra PMULL via
/// `(a.lo+a.hi)(b.lo+b.hi) + ll + hh`. 3 PMULLs instead of the schoolbook 4;
/// the XORs of the operand halves are free (they are already in GPRs).
///
/// # Safety
/// Requires the `aes` target feature (compiles to PMULL).
#[target_feature(enable = "aes")]
#[inline]
unsafe fn karatsuba_products_neon(a: F128, b: F128) -> (uint64x2_t, uint64x2_t, uint64x2_t) {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let ll = pmull(a.lo, b.lo);
        let hh = pmull(a.hi, b.hi);
        let mid = pmull(a.lo ^ a.hi, b.lo ^ b.hi);
        let cross = veorq_u64(veorq_u64(mid, ll), hh);
        (ll, cross, hh)
    }
}

/// Register-resident twin of [`ghash_mul_unreduced_neon`]: full 256-bit
/// carry-less product with the middle-cross fold applied, left in q registers.
///
/// # Safety
/// Requires the `aes` target feature (compiles to PMULL); only call where
/// `aes` is statically enabled or has been runtime-detected.
#[target_feature(enable = "aes")]
#[inline]
pub unsafe fn wide_mul_unreduced_neon(a: F128, b: F128) -> WideNeon {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let (ll, cross, hh) = karatsuba_products_neon(a, b);
        let zero = vdupq_n_u64(0);
        WideNeon {
            // lo = (ll_lo, ll_hi ^ cross_lo); hi = (hh_lo ^ cross_hi, hh_hi).
            lo: veorq_u64(ll, vextq_u64::<1>(zero, cross)),
            hi: veorq_u64(hh, vextq_u64::<1>(cross, zero)),
        }
    }
}

/// Karatsuba split with both operands in q registers: `(ll, cross, hh)` with
/// `cross` recovered from one extra PMULL. The `vgetq_lane_u64` feeds compile
/// to NEON-resident PMULL operands, not general-register round trips.
///
/// # Safety
/// Requires the `aes` target feature (compiles to PMULL).
#[target_feature(enable = "aes")]
#[inline]
unsafe fn karatsuba_products_q(
    a: uint64x2_t,
    b: uint64x2_t,
) -> (uint64x2_t, uint64x2_t, uint64x2_t) {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let ll = pmull(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b));
        let hh = pmull(vgetq_lane_u64::<1>(a), vgetq_lane_u64::<1>(b));
        let a_sum = veorq_u64(a, vextq_u64::<1>(a, a));
        let b_sum = veorq_u64(b, vextq_u64::<1>(b, b));
        let mid = pmull(vgetq_lane_u64::<0>(a_sum), vgetq_lane_u64::<0>(b_sum));
        let cross = veorq_u64(veorq_u64(mid, ll), hh);
        (ll, cross, hh)
    }
}

/// Fully reduced GHASH multiply with operands and result kept in q registers.
/// Karatsuba (3 PMULLs) plus the two-step fold through `x^128 ≡ x^7+x^2+x+1`
/// (2 more): 5 PMULLs total against binius's 6, and -- the actual point -- no
/// F128 struct crossing of the vector/general register-file boundary on
/// either side.
///
/// # Safety
/// Requires the `aes` target feature (compiles to PMULL).
#[target_feature(enable = "aes")]
#[inline]
pub unsafe fn mul_q(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let zero = vdupq_n_u64(0);
        let (t0, t1, t2) = karatsuba_products_q(a, b);
        let t1 = veorq_u64(
            t1,
            veorq_u64(
                vextq_u64::<1>(zero, t2),
                pmull(vgetq_lane_u64::<1>(t2), 0x87),
            ),
        );
        veorq_u64(
            t0,
            veorq_u64(
                vextq_u64::<1>(zero, t1),
                pmull(vgetq_lane_u64::<1>(t1), 0x87),
            ),
        )
    }
}

/// [`wide_mul_unreduced_neon`] with q-register operands: the unreduced 256-bit
/// product for a [`WideNeon`] accumulator, no register-file crossing.
///
/// # Safety
/// Requires the `aes` target feature (compiles to PMULL).
#[target_feature(enable = "aes")]
#[inline]
pub unsafe fn wide_mul_unreduced_q(a: uint64x2_t, b: uint64x2_t) -> WideNeon {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let (ll, cross, hh) = karatsuba_products_q(a, b);
        let zero = vdupq_n_u64(0);
        WideNeon {
            lo: veorq_u64(ll, vextq_u64::<1>(zero, cross)),
            hi: veorq_u64(hh, vextq_u64::<1>(cross, zero)),
        }
    }
}

/// Dedicated square: carry-less squaring has no cross term (`(a+b)^2 = a^2 + b^2`
/// over GF(2)), so squaring drops the cross PMULLs — half the PMULL of a
/// general multiply.
///
/// # Safety
/// Requires the `aes` target feature, as declared by the attribute.
#[target_feature(enable = "aes")]
pub unsafe fn ghash_square(a: F128) -> F128 {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let lo2 = pmull(a.lo, a.lo);
        let hi2 = pmull(a.hi, a.hi);
        ghash_reduce(
            vgetq_lane_u64::<0>(lo2),
            vgetq_lane_u64::<1>(lo2),
            vgetq_lane_u64::<0>(hi2),
            vgetq_lane_u64::<1>(hi2),
        )
    }
}

// ---------------------------------------------------------------------------
// q-register schoolbook kernels.
//
// Operation-count model (Neoverse N1, two ASIMD pipes; PMULL issues on one of
// them only): a reduced product costs 6 PMULL plus 7 other vector ops with the
// second factor's swapped halves precomputed, against 5 PMULL plus about 12
// other ops for Karatsuba (the operand-half sums and the cross recovery cost
// more vector ops than the saved PMULL). Every operand and result stays in a
// q register: no general-register round trip, which the u64-argument variants
// above pay on each call (two `fmov` in per operand, two `umov` out, and one
// more crossing inside the binius reduction).
// ---------------------------------------------------------------------------

/// `F128` as a q register (lane 0 = `lo`, lane 1 = `hi`).
#[inline(always)]
pub fn f128_to_q(a: F128) -> uint64x2_t {
    // SAFETY: F128 is `repr(C, align(16))` with fields (lo, hi), the same
    // 16 bytes and lane order as uint64x2_t on little-endian aarch64.
    unsafe { transmute::<F128, uint64x2_t>(a) }
}

/// Inverse of [`f128_to_q`].
#[inline(always)]
pub fn q_to_f128(v: uint64x2_t) -> F128 {
    // SAFETY: see `f128_to_q`.
    unsafe { transmute::<uint64x2_t, F128>(v) }
}

/// Load `F128` at `p` into a q register.
///
/// # Safety
/// `p` must point to a readable `F128`.
#[inline(always)]
pub unsafe fn load_q(p: *const F128) -> uint64x2_t {
    // SAFETY: forwarded; F128 is 16 bytes in (lo, hi) order.
    unsafe { core::arch::aarch64::vld1q_u64(p.cast::<u64>()) }
}

/// Store a q register as `F128` at `p`.
///
/// # Safety
/// `p` must point to a writable `F128`.
#[inline(always)]
pub unsafe fn store_q(p: *mut F128, v: uint64x2_t) {
    // SAFETY: forwarded; F128 is 16 bytes in (lo, hi) order.
    unsafe { core::arch::aarch64::vst1q_u64(p.cast::<u64>(), v) }
}

/// Swap the two 64-bit halves: `(lo, hi) -> (hi, lo)`.
#[inline(always)]
pub fn swap_q(v: uint64x2_t) -> uint64x2_t {
    // SAFETY: NEON is baseline on aarch64.
    unsafe { vextq_u64::<1>(v, v) }
}

/// 64x64 carry-less product of the low lanes.
#[target_feature(enable = "aes")]
#[inline]
unsafe fn pmull_lo(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    // SAFETY: function carries the aes target feature.
    unsafe { pmull(vgetq_lane_u64::<0>(a), vgetq_lane_u64::<0>(b)) }
}

/// 64x64 carry-less product of the high lanes (`PMULL2`).
#[target_feature(enable = "aes")]
#[inline]
unsafe fn pmull_hi(a: uint64x2_t, b: uint64x2_t) -> uint64x2_t {
    use core::arch::aarch64::{vmull_high_p64, vreinterpretq_p64_u64};
    // SAFETY: function carries the aes target feature; u128 and uint64x2_t
    // are both 16 bytes.
    unsafe {
        transmute::<u128, uint64x2_t>(vmull_high_p64(
            vreinterpretq_p64_u64(a),
            vreinterpretq_p64_u64(b),
        ))
    }
}

/// Schoolbook partial products of `a · b` given `b_sw = swap_q(b)`:
/// `(ll, cross, hh)` with `a·b = ll + x^64·cross + x^128·hh`.
#[target_feature(enable = "aes")]
#[inline]
unsafe fn sb_products(
    a: uint64x2_t,
    b: uint64x2_t,
    b_sw: uint64x2_t,
) -> (uint64x2_t, uint64x2_t, uint64x2_t) {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let ll = pmull_lo(a, b);
        let hh = pmull_hi(a, b);
        let lh = pmull_lo(a, b_sw);
        let hl = pmull_hi(a, b_sw);
        (ll, veorq_u64(lh, hl), hh)
    }
}

/// Reduce `ll + x^64·cross + x^128·hh` modulo `x^128 + x^7 + x^2 + x + 1`
/// with two PMULL2 by `0x87`: first fold `hh` into the middle word, then the
/// middle word's top half into `ll`. Each fold keeps the result within 128
/// bits (`0x87 · u64` has degree at most 70).
#[target_feature(enable = "aes")]
#[inline]
pub unsafe fn reduce_q(ll: uint64x2_t, cross: uint64x2_t, hh: uint64x2_t) -> uint64x2_t {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let zero = vdupq_n_u64(0);
        let k = vdupq_n_u64(0x87);
        let t1 = veorq_u64(veorq_u64(cross, vextq_u64::<1>(zero, hh)), pmull_hi(hh, k));
        veorq_u64(veorq_u64(ll, vextq_u64::<1>(zero, t1)), pmull_hi(t1, k))
    }
}

/// Reduced `a · b` in q registers, with `b_sw = swap_q(b)` supplied by the
/// caller so a factor reused across many products is swapped once.
#[target_feature(enable = "aes")]
#[inline]
pub unsafe fn mul_sb_q(a: uint64x2_t, b: uint64x2_t, b_sw: uint64x2_t) -> uint64x2_t {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let (ll, cross, hh) = sb_products(a, b, b_sw);
        reduce_q(ll, cross, hh)
    }
}

/// Reduced `a · b` on `F128` values through q registers (6 PMULL, no
/// general-register crossing when the operands come from memory).
#[target_feature(enable = "aes")]
#[inline]
pub unsafe fn ghash_mul_sb_q(a: F128, b: F128) -> F128 {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let bq = f128_to_q(b);
        q_to_f128(mul_sb_q(f128_to_q(a), bq, swap_q(bq)))
    }
}

/// Unreduced 256-bit accumulator in schoolbook form: `Σ a·b` kept as the
/// three partial-product sums `(ll, cross, hh)`. One product costs 4 PMULL and
/// 4 XOR; the cross fold and the conversion to [`F256Unreduced`] are paid once
/// at the end. Reduction is GF(2)-linear, so the reduced total equals the sum
/// of the reduced products.
#[derive(Clone, Copy)]
pub struct SbAcc {
    pub ll: uint64x2_t,
    pub cross: uint64x2_t,
    pub hh: uint64x2_t,
}

impl SbAcc {
    /// Additive identity.
    #[inline(always)]
    pub fn zero() -> Self {
        // SAFETY: NEON is baseline on aarch64.
        let z = unsafe { vdupq_n_u64(0) };
        Self {
            ll: z,
            cross: z,
            hh: z,
        }
    }

    /// `self += a · b`, with `b_sw = swap_q(b)`.
    ///
    /// # Safety
    /// Requires the `aes` target feature.
    #[target_feature(enable = "aes")]
    #[inline]
    pub unsafe fn mul_acc(&mut self, a: uint64x2_t, b: uint64x2_t, b_sw: uint64x2_t) {
        // SAFETY: function carries the aes target feature.
        unsafe {
            self.ll = veorq_u64(self.ll, pmull_lo(a, b));
            self.hh = veorq_u64(self.hh, pmull_hi(a, b));
            self.cross = veorq_u64(self.cross, pmull_lo(a, b_sw));
            self.cross = veorq_u64(self.cross, pmull_hi(a, b_sw));
        }
    }

    /// `self += rhs`.
    #[inline(always)]
    pub fn add(&mut self, rhs: Self) {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            self.ll = veorq_u64(self.ll, rhs.ll);
            self.cross = veorq_u64(self.cross, rhs.cross);
            self.hh = veorq_u64(self.hh, rhs.hh);
        }
    }

    /// The 256-bit sum as [`F256Unreduced`] words `(r0, r1, r2, r3)`.
    #[inline]
    pub fn to_unreduced(self) -> F256Unreduced {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            let zero = vdupq_n_u64(0);
            let lo = veorq_u64(self.ll, vextq_u64::<1>(zero, self.cross));
            let hi = veorq_u64(self.hh, vextq_u64::<1>(self.cross, zero));
            F256Unreduced {
                r0: vgetq_lane_u64::<0>(lo),
                r1: vgetq_lane_u64::<1>(lo),
                r2: vgetq_lane_u64::<0>(hi),
                r3: vgetq_lane_u64::<1>(hi),
            }
        }
    }

    /// The reduced sum.
    ///
    /// # Safety
    /// Requires the `aes` target feature.
    #[target_feature(enable = "aes")]
    #[inline]
    pub unsafe fn reduce(self) -> F128 {
        // SAFETY: function carries the aes target feature.
        unsafe { q_to_f128(reduce_q(self.ll, self.cross, self.hh)) }
    }
}

/// `v + swap(v)`: lane 0 holds `v.lo ^ v.hi`, the Karatsuba middle operand.
#[inline(always)]
pub fn half_sum_q(v: uint64x2_t) -> uint64x2_t {
    // SAFETY: NEON is baseline on aarch64.
    unsafe { veorq_u64(v, vextq_u64::<1>(v, v)) }
}

/// Reduced `a · b` by Karatsuba (3 PMULL) plus the two-PMULL2 reduction,
/// with `b_sum = half_sum_q(b)` supplied by the caller. One PMULL fewer than
/// [`mul_sb_q`] for about four more non-PMULL vector ops: the better choice
/// where PMULL issue, not total vector issue, is the bound.
///
/// # Safety
/// Requires the `aes` target feature.
#[target_feature(enable = "aes")]
#[inline]
pub unsafe fn mul_ka_q(a: uint64x2_t, b: uint64x2_t, b_sum: uint64x2_t) -> uint64x2_t {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let ll = pmull_lo(a, b);
        let hh = pmull_hi(a, b);
        let mid = pmull_lo(half_sum_q(a), b_sum);
        reduce_q(ll, veorq_u64(veorq_u64(mid, ll), hh), hh)
    }
}

/// Unreduced 256-bit accumulator in Karatsuba form: `(ll, mid, hh)` sums,
/// 3 PMULL and 3 XOR per product; the cross term `mid + ll + hh` is
/// recovered once at the end.
#[derive(Clone, Copy)]
pub struct KaAcc {
    pub ll: uint64x2_t,
    pub mid: uint64x2_t,
    pub hh: uint64x2_t,
}

impl KaAcc {
    /// Additive identity.
    #[inline(always)]
    pub fn zero() -> Self {
        // SAFETY: NEON is baseline on aarch64.
        let z = unsafe { vdupq_n_u64(0) };
        Self {
            ll: z,
            mid: z,
            hh: z,
        }
    }

    /// `self += a · b` given both half sums (`a_sum = half_sum_q(a)`, same for b).
    ///
    /// # Safety
    /// Requires the `aes` target feature.
    #[target_feature(enable = "aes")]
    #[inline]
    pub unsafe fn mul_acc(
        &mut self,
        a: uint64x2_t,
        a_sum: uint64x2_t,
        b: uint64x2_t,
        b_sum: uint64x2_t,
    ) {
        // SAFETY: function carries the aes target feature.
        unsafe {
            self.ll = veorq_u64(self.ll, pmull_lo(a, b));
            self.hh = veorq_u64(self.hh, pmull_hi(a, b));
            self.mid = veorq_u64(self.mid, pmull_lo(a_sum, b_sum));
        }
    }

    /// The same sum in schoolbook form.
    #[inline(always)]
    pub fn to_sb(self) -> SbAcc {
        // SAFETY: NEON is baseline on aarch64.
        unsafe {
            SbAcc {
                ll: self.ll,
                cross: veorq_u64(veorq_u64(self.mid, self.ll), self.hh),
                hh: self.hh,
            }
        }
    }
}

/// `a · k` with `k` a 64-bit polynomial (`F128::new(k, 0)`): two PMULL for
/// the 192-bit product `a.lo·k + x^64·a.hi·k`, then one PMULL2 folding its
/// top word through `x^128 = x^7 + x^2 + x + 1`.
///
/// # Safety
/// Requires the `aes` target feature.
#[target_feature(enable = "aes")]
#[inline]
pub unsafe fn mul_u64_q(a: F128, k: u64) -> F128 {
    // SAFETY: function carries the aes target feature.
    unsafe {
        let aq = f128_to_q(a);
        let kq = vdupq_n_u64(k);
        let zero = vdupq_n_u64(0);
        let d0 = pmull_lo(aq, kq);
        let d1 = pmull_hi(aq, kq);
        // d0 + x^64·d1 = (d0 ^ {0, d1.lo}) + x^128·d1.hi
        let low = veorq_u64(d0, vextq_u64::<1>(zero, d1));
        q_to_f128(veorq_u64(low, pmull_hi(d1, vdupq_n_u64(0x87))))
    }
}
