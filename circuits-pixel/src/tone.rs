//! Exact Boolean realization of a public 8-bit lookup table `T` (a tone curve) on one sample.
//!
//! Every output bit `f_j` (`y = T[x]`, bit `j`) is a polynomial over GF(2) in the input bits
//! (its algebraic normal form, ANF: `f_j(x) = XOR_S c_{j,S} prod_{i in S} x_i`), computed from
//! the table by the Moebius transform. XOR is free in the constraint system, so the cost is the
//! number of products (AND gates). The realization splits the eight input bits into an outer
//! set `X` (at most four bits) and the inner rest `Y`, and writes
//!
//! `f_j(x) = XOR_{S subset X} m_S(x_X) * g_{j,S}(x_Y)`,
//!
//! where `m_S` is the monomial of `S` and `g_{j,S}` is a linear combination of monomials of `Y`
//! (free once those monomials exist). The cost is
//! - the monomials of `Y` (of degree at least two) that occur in some `g_{j,S}`, each one AND
//!   from a monomial with one variable fewer (shared prefixes are reused);
//! - the monomials of `X` (degree at least two) that multiply a nonzero `g`;
//! - one AND per distinct pair `(S, g')` with `S` nonempty and `g'` the non-constant part of
//!   `g_{j,S}` (a constant term contributes `m_S` itself, for free).
//!
//! The split is chosen per table by exhaustive search over the 163 sets `X` of at most four
//! bits (ties to the smallest mask), so the realization is a deterministic function of `T`. An
//! affine table over GF(2) (identity, inversion) costs nothing; a brightness shift costs at most
//! 24 ANDs (7 for `+32`), typical contrast, levels and gamma curves 60 to 75, and a random table
//! about 82.

use std::collections::HashMap;

use crate::{BitExpr, CircuitEnv};

/// The ANF coefficients of every output bit: `anf[j][S]` is the coefficient of monomial `S`.
fn anf(t: &[u8; 256]) -> [[bool; 256]; 8] {
    std::array::from_fn(|j| {
        let mut f: [bool; 256] = std::array::from_fn(|x| (t[x] >> j) & 1 == 1);
        for i in 0..8 {
            for x in 0..256 {
                if x >> i & 1 == 1 {
                    f[x] ^= f[x ^ (1 << i)];
                }
            }
        }
        f
    })
}

/// A set of monomials (8-bit masks).
type MonoSet = [u64; 4];

fn set_has(s: &MonoSet, m: u8) -> bool {
    s[m as usize / 64] >> (m % 64) & 1 == 1
}

fn set_add(s: &mut MonoSet, m: u8) {
    s[m as usize / 64] |= 1 << (m % 64);
}

fn set_iter(s: &MonoSet) -> impl Iterator<Item = u8> + '_ {
    (0..=255u8).filter(move |&m| set_has(s, m))
}

/// The straight-line program of a table under one split.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LutProgram {
    /// The outer input bits `X` (mask).
    pub outer: u8,
    /// Monomials of degree at least two, in evaluation order: `(monomial, base, var)` with
    /// `monomial = base | 1 << var` computed as `m[base] AND x[var]`.
    monomials: Vec<(u8, u8, u8)>,
    /// Products `(S, g')`: `m[S] AND XOR_{T in g'} m[T]`.
    products: Vec<(u8, MonoSet)>,
    /// Per output bit: the inner monomials of `g_{j,0}` (XORed directly), the outer monomials
    /// added for free (constant terms of `g_{j,S}`), and the indices of its products.
    outputs: [(MonoSet, Vec<u8>, Vec<usize>); 8],
}

impl LutProgram {
    /// AND gates of the program.
    pub fn ands(&self) -> usize {
        self.monomials.len() + self.products.len()
    }
}

/// Add `mono` and the prefixes it needs to `avail`, recording each new monomial.
fn ensure_monomial(mono: u8, avail: &mut MonoSet, out: &mut Vec<(u8, u8, u8)>) {
    if set_has(avail, mono) {
        return;
    }
    for v in 0..8u8 {
        if mono >> v & 1 == 1 && set_has(avail, mono ^ (1 << v)) {
            set_add(avail, mono);
            out.push((mono, mono ^ (1 << v), v));
            return;
        }
    }
    let hi = 7 - mono.leading_zeros() as u8;
    ensure_monomial(mono ^ (1 << hi), avail, out);
    set_add(avail, mono);
    out.push((mono, mono ^ (1 << hi), hi));
}

fn program_for_split(c: &[[bool; 256]; 8], outer: u8) -> LutProgram {
    let inner = !outer;
    let mut needed = [0u64; 4];
    let mut products: Vec<(u8, MonoSet)> = Vec::new();
    let mut prod_index: HashMap<(u8, MonoSet), usize> = HashMap::new();
    let outputs: [(MonoSet, Vec<u8>, Vec<usize>); 8] = std::array::from_fn(|j| {
        let mut direct = [0u64; 4];
        let mut free = Vec::new();
        let mut prods = Vec::new();
        // Outer monomials S (subsets of `outer`), ascending.
        for s in (0..=255u8).filter(|s| s & !outer == 0) {
            let mut g = [0u64; 4];
            for t in (0..=255u8).filter(|t| t & !inner == 0) {
                if c[j][(s | t) as usize] {
                    set_add(&mut g, t);
                    if t.count_ones() >= 2 {
                        set_add(&mut needed, t);
                    }
                }
            }
            if s == 0 {
                direct = g;
                continue;
            }
            if g == [0; 4] {
                continue;
            }
            if s.count_ones() >= 2 {
                set_add(&mut needed, s);
            }
            if set_has(&g, 0) {
                free.push(s);
            }
            let mut gp = g;
            gp[0] &= !1;
            if gp != [0; 4] {
                let n = products.len();
                let idx = *prod_index.entry((s, gp)).or_insert(n);
                if idx == n {
                    products.push((s, gp));
                }
                prods.push(idx);
            }
        }
        (direct, free, prods)
    });
    let mut avail = [0u64; 4];
    set_add(&mut avail, 0);
    for v in 0..8 {
        set_add(&mut avail, 1 << v);
    }
    let mut monomials = Vec::new();
    let mut order: Vec<u8> = set_iter(&needed).collect();
    order.sort_by_key(|m| (m.count_ones(), *m));
    for m in order {
        ensure_monomial(m, &mut avail, &mut monomials);
    }
    LutProgram { outer, monomials, products, outputs }
}

/// The cheapest program of `t` over every outer set of at most four bits.
pub fn lut_program(t: &[u8; 256]) -> LutProgram {
    let c = anf(t);
    let mut best: Option<LutProgram> = None;
    for outer in (0..=255u8).filter(|m| m.count_ones() <= 4) {
        let p = program_for_split(&c, outer);
        if best.as_ref().is_none_or(|b| p.ands() < b.ands()) {
            best = Some(p);
        }
    }
    best.expect("at least one split")
}

/// The program's value on `x` (bit `i` of `x` is input bit `i`).
pub fn eval_program(p: &LutProgram, x: u8) -> u8 {
    let mut m = [false; 256];
    m[0] = true;
    for v in 0..8 {
        m[1 << v] = x >> v & 1 == 1;
    }
    for &(mono, base, var) in &p.monomials {
        m[mono as usize] = m[base as usize] && (x >> var & 1 == 1);
    }
    let prod: Vec<bool> =
        p.products.iter().map(|(s, g)| m[*s as usize] && set_iter(g).fold(false, |a, t| a ^ m[t as usize])).collect();
    let mut y = 0u8;
    for (j, (direct, free, prods)) in p.outputs.iter().enumerate() {
        let mut b = set_iter(direct).fold(false, |a, t| a ^ m[t as usize]);
        for &s in free {
            b ^= m[s as usize];
        }
        for &i in prods {
            b ^= prod[i];
        }
        y |= (b as u8) << j;
    }
    y
}

/// The program applied to one sample's bits `x` (bit `i` LSB-first), in `env`.
pub fn lut_bits(env: &mut CircuitEnv<'_>, p: &LutProgram, x: &[BitExpr; 8]) -> [BitExpr; 8] {
    let mut m: HashMap<u8, BitExpr> = HashMap::with_capacity(64);
    m.insert(0, env.one());
    for v in 0..8 {
        m.insert(1 << v, x[v]);
    }
    for &(mono, base, var) in &p.monomials {
        let e = env.and(m[&base], x[var as usize]);
        m.insert(mono, e);
    }
    let prod: Vec<BitExpr> = p
        .products
        .iter()
        .map(|(s, g)| {
            let terms: Vec<BitExpr> = set_iter(g).map(|t| m[&t]).collect();
            let lin = env.xor_many(&terms);
            env.and(m[s], lin)
        })
        .collect();
    std::array::from_fn(|j| {
        let (direct, free, prods) = &p.outputs[j];
        let mut terms: Vec<BitExpr> = set_iter(direct).map(|t| m[&t]).collect();
        terms.extend(free.iter().map(|s| m[s]));
        terms.extend(prods.iter().map(|&i| prod[i]));
        env.xor_many(&terms)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(t: &[u8; 256]) -> usize {
        let p = lut_program(t);
        for x in 0..=255u8 {
            assert_eq!(eval_program(&p, x), t[x as usize], "x = {x}");
        }
        p.ands()
    }

    #[test]
    fn programs_are_exact() {
        let ident: [u8; 256] = std::array::from_fn(|x| x as u8);
        assert_eq!(check(&ident), 0);
        let inv: [u8; 256] = std::array::from_fn(|x| 255 - x as u8);
        assert_eq!(check(&inv), 0);
        let bright: [u8; 256] = std::array::from_fn(|x| (x + 25).min(255) as u8);
        assert!(check(&bright) <= 24);
        let mut s = 12345u32;
        for _ in 0..4 {
            let rnd: [u8; 256] = std::array::from_fn(|_| {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
                (s >> 16) as u8
            });
            assert!(check(&rnd) <= 90);
        }
    }
}
