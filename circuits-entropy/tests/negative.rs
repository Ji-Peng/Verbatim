//! Soundness probes: each mutation models a cheating prover and must be rejected by at least
//! one check (a constraint row, a copy constraint, a public boundary value, or one of the
//! channel multiset equalities). Runs all file-witness probes against BOTH the single-table
//! [`Circuits`] (`McuCircuit`) and the compacted [`CompactedCircuits`] (`McuScanCircuit` +
//! `TokenRowCircuit`), plus direct adversarial witness probes targeting `McuScan` and `TokenRow`
//! internal columns, scan-key ordering, batch wraparound, and custom `ScanTables` (F-1 / F-2).

mod common;

use circuits_entropy::compact::{SCAN_KEY_BITS, TOK_BATCH, TOK_INACTIVE_SYM};
use circuits_entropy::harness::{
    Circuits, CompactedCircuits, CompactedWitness, Domain, Force, Outcome, TokSlotInput, verify,
    verify_compacted, verify_compacted_with, verify_with,
};
use circuits_entropy::tables::{ComponentTables, HuffTable, ScanTables};
use circuits_entropy::token::{AC_MAG_BITS, OFF_BITS};
use circuits_entropy::witness::{FileWitness, SlotToken, encode_block, from_jpeg, window};

fn coefs(w: &FileWitness, m: usize, b: usize) -> [i16; 64] {
    let blk = &w.mcus[m].blocks[b];
    std::array::from_fn(|k| if blk.sign[k] { -(blk.mag[k] as i16) } else { blk.mag[k] as i16 })
}

fn tokens(w: &FileWitness, m: usize, b: usize) -> [Option<SlotToken>; 64] {
    if m >= w.public.mcu_count {
        return [None; 64];
    }
    let comp = w.public.components[b];
    encode_block(&coefs(w, m, b), &w.tables.per_component[comp]).expect("encodable")
}

fn ends(w: &FileWitness) -> Vec<Vec<[usize; 64]>> {
    w.mcus
        .iter()
        .enumerate()
        .map(|(m, mcu)| {
            let mut o = mcu.offset as usize;
            (0..mcu.blocks.len())
                .map(|b| {
                    let t = tokens(w, m, b);
                    std::array::from_fn(|k| {
                        o += t[k].map_or(0, |t| t.len as usize);
                        o
                    })
                })
                .collect()
        })
        .collect()
}

fn adapted_window(stream: &[u8], end: usize, t: SlotToken) -> u32 {
    let mask = (1u32 << t.len) - 1;
    (window(stream, end) & !mask) | (t.value & mask)
}

fn readapt_from(w: &mut FileWitness, m0: usize) {
    for m in m0..w.mcus.len() {
        if m > m0 {
            let prev = m - 1;
            let mut o = w.mcus[prev].offset as usize;
            let mut pred = w.mcus[prev].pred;
            for b in 0..w.mcus[prev].blocks.len() {
                let t = tokens(w, prev, b);
                o += t.iter().flatten().map(|t| t.len as usize).sum::<usize>();
                let c = w.public.components[b];
                pred[c] = pred[c].wrapping_add(coefs(w, prev, b)[0]);
            }
            w.mcus[m].offset = o as u32;
            w.mcus[m].pred = pred;
        }
        let e = ends(w);
        for b in 0..w.mcus[m].blocks.len() {
            let t = tokens(w, m, b);
            for k in 0..64 {
                w.mcus[m].blocks[b].win[k] = match t[k] {
                    Some(t) => adapted_window(&w.destuffed, e[m][b][k], t),
                    None => 0,
                };
            }
        }
    }
    let last = w.mcus.len() - 1;
    let e = ends(w);
    w.tail.fin_offset = e[last][w.mcus[last].blocks.len() - 1][63] as u32;
}

struct Probe {
    name: &'static str,
    outcome: Outcome,
}

fn report(header: &str, probes: &[Probe]) {
    println!("\n### {header}\n| mutation | rejected by |");
    println!("|---|---|");
    for p in probes {
        let by = p.outcome.caught_by();
        println!("| {} | {} |", p.name, if by.is_empty() { "NOT CAUGHT".to_string() } else { by.join(", ") });
    }
}

fn find(w: &FileWitness, f: impl Fn(&[i16; 64], &[Option<SlotToken>; 64], usize) -> bool) -> (usize, usize, usize) {
    for m in 0..w.public.mcu_count {
        for b in 0..w.public.components.len() {
            let c = coefs(w, m, b);
            let t = tokens(w, m, b);
            for k in 0..64 {
                if f(&c, &t, k) {
                    return (m, b, k);
                }
            }
        }
    }
    panic!("no slot found for the probe");
}

#[test]
fn mutations_are_rejected() {
    let mut chosen = None;
    for seed in 0..40 {
        let bytes = common::pillow_jpeg(48, 32, 92, 2, 1000 + seed);
        let w = from_jpeg(&bytes).unwrap();
        let has_zrl = (0..w.public.mcu_count).any(|m| {
            (0..6).any(|b| tokens(&w, m, b).iter().enumerate().any(|(k, t)| {
                k > 0 && t.is_some() && coefs(&w, m, b)[k] == 0 && {
                    let c = coefs(&w, m, b);
                    (k + 1..64).any(|j| c[j] != 0)
                }
            }))
        });
        let stuffed = bytes[w.public.ecs_start..w.public.ecs_end].windows(2).any(|p| p == [0xFF, 0]);
        let last_ff = w.destuffed.last() == Some(&0xFF);
        if !w.o_final.is_multiple_of(8) && has_zrl && stuffed && !last_ff {
            chosen = Some((bytes, w));
            break;
        }
    }
    let (_bytes, mut base) = chosen.expect("a synthetic file with padding, ZRL and stuffing");
    base.pad_mcus(2);

    let tables = ScanTables::annex_k();
    let c = Circuits::new(&base.public.components, tables.clone());
    let cc = CompactedCircuits::new(&base.public.components, tables.clone());
    assert!(verify(&c, &base).accepted(), "honest witness must pass legacy Circuits");
    let cw_base = CompactedWitness::from_file_witness(&base, &tables);
    assert!(verify_compacted(&cc, &cw_base).accepted(), "honest witness must pass CompactedCircuits");

    let probes_legacy = std::cell::RefCell::new(Vec::new());
    let probes_compact = std::cell::RefCell::new(Vec::new());
    let push_leg = |p: Probe| probes_legacy.borrow_mut().push(p);
    let push_cmp = |p: Probe| probes_compact.borrow_mut().push(p);

    // Helper running a `FileWitness` mutation against BOTH `Circuits` and `CompactedCircuits`.
    let probe_both = |name: &'static str, w: &FileWitness| {
        push_leg(Probe { name, outcome: verify_with(&c, w, None) });
        let cw = CompactedWitness::from_file_witness(w, &tables);
        push_cmp(Probe { name, outcome: verify_compacted_with(&cc, &cw, None) });
    };

    // 1. Coefficient / amplitude mutations
    let (m, b, k) = find(&base, |co, _, k| k > 0 && co[k].unsigned_abs() >= 2);
    {
        let mut w = base.clone();
        w.mcus[m].blocks[b].mag[k] ^= 1;
        probe_both("wrong coefficient, window unchanged", &w);
        readapt_from(&mut w, m);
        probe_both("wrong coefficient, window adapted to the new token", &w);
    }

    // 2. Offset shifts & 28-bit wraparounds
    {
        let mut w = base.clone();
        w.mcus[1].offset += 1;
        readapt_from(&mut w, 1);
        probe_both("offset shifted from MCU 1 on (windows adapted)", &w);

        let mut w = base.clone();
        w.mcus[0].offset += 1;
        readapt_from(&mut w, 0);
        probe_both("offset shifted from MCU 0 on (windows adapted)", &w);

        let mut w = base.clone();
        w.mcus[0].offset = (1 << 28) - 3;
        readapt_from(&mut w, 0);
        probe_both("offset near 2^28 so the chain wraps", &w);

        let mut w = base.clone();
        let mcu1_bits: usize = (0..w.mcus[1].blocks.len())
            .flat_map(|b| tokens(&w, 1, b))
            .flatten()
            .map(|t| t.len as usize)
            .sum();
        assert!(mcu1_bits >= 4);
        w.mcus[1].offset = ((1usize << 28) - mcu1_bits / 2) as u32;
        for m in 1..w.mcus.len() {
            let mut o = w.mcus[m].offset as usize;
            for b in 0..w.mcus[m].blocks.len() {
                let t = tokens(&w, m, b);
                for k in 0..64 {
                    if let Some(tok) = t[k] {
                        o = (o + tok.len as usize) & ((1usize << 28) - 1);
                        w.mcus[m].blocks[b].win[k] = adapted_window(&w.destuffed, o, tok);
                    } else {
                        w.mcus[m].blocks[b].win[k] = 0;
                    }
                }
            }
            if m + 1 < w.mcus.len() {
                w.mcus[m + 1].offset = o as u32;
            } else {
                w.tail.fin_offset = o as u32;
            }
        }
        let in_mcu_wrap = verify_with(&c, &w, None);
        assert!(
            in_mcu_wrap.row_failures.iter().any(|r| r.starts_with("mcu 1:")),
            "expected MCU 1 constraint failure on mid-MCU wraparound, got: {:?}",
            in_mcu_wrap.row_failures
        );
        push_leg(Probe {
            name: "mid-MCU offset wraparound inside interior MCU 1 (modular chain)",
            outcome: in_mcu_wrap,
        });
    }

    // 3. Emit forced on zero slot & nonzero inserted
    {
        let (m, b, k) = find(&base, |_, t, k| k > 0 && t[k].is_none());
        push_leg(Probe {
            name: "emit forced on a non-emitting slot",
            outcome: verify_with(
                &c,
                &base,
                Some(Force { domain: Domain::Mcu, instance: m, value: c.mcu.ids.blocks[b].ac[k - 1].emit }),
            ),
        });
        push_cmp(Probe {
            name: "emit forced on a non-emitting slot (McuScan)",
            outcome: verify_compacted_with(
                &cc,
                &cw_base,
                Some(Force { domain: Domain::McuScan, instance: m, value: cc.scan.ids.blocks[b].ac[k - 1].emit }),
            ),
        });

        let mut w = base.clone();
        w.mcus[m].blocks[b].mag[k] = 1;
        readapt_from(&mut w, m);
        probe_both("nonzero coefficient inserted at a zero slot (windows adapted)", &w);
    }

    // 4. Undefined symbol in custom Huffman table (`ac.without(0x01)`) — BOTH legacy and compacted!
    {
        assert_eq!(c.mcu.ids.blocks[0].ac[0].npre.len(), AC_MAG_BITS - 1);
        assert_eq!(cc.scan.ids.blocks[0].ac[0].npre.len(), AC_MAG_BITS - 1);
        let mut t = ScanTables::annex_k();
        t.per_component[0] = ComponentTables {
            dc: t.per_component[0].dc.clone(),
            ac: t.per_component[0].ac.without(0x01),
        };
        let c2 = Circuits::new(&base.public.components, t.clone());
        let cc2 = CompactedCircuits::new(&base.public.components, t);
        push_leg(Probe {
            name: "symbol (0,1) undefined in the table but used",
            outcome: verify_with(&c2, &base, None),
        });
        let out_cc2 = verify_compacted_with(&cc2, &cw_base, None);
        assert!(
            out_cc2.row_failures.iter().any(|r| r.starts_with("token ")),
            "expected TokenRow constraint failure on undefined symbol (0,1), got: {:?}",
            out_cc2.row_failures
        );
        push_cmp(Probe {
            name: "symbol (0,1) undefined in the table but used (TokenRow)",
            outcome: out_cc2,
        });
    }

    // 5. Non-canonical zero (`-0`) on AC and DC
    {
        let (m, b, k) = find(&base, |co, _, k| k > 0 && co[k] == 0);
        let mut w = base.clone();
        w.mcus[m].blocks[b].sign[k] = true;
        probe_both("non-canonical zero (sign 1, magnitude 0) on an AC slot", &w);

        let (m, b, _) = find(&base, |co, _, k| k == 0 && co[0] == 0);
        let mut w = base.clone();
        w.mcus[m].blocks[b].sign[0] = true;
        probe_both("non-canonical zero on a DC difference", &w);
    }

    // 6. Extra EOB / suffix flag / stream start flags
    {
        let (m, b, k) = find(&base, |co, t, k| {
            (1..62).contains(&k) && t[k].is_some() && co[k] == 0 && (k..64).all(|j| co[j] == 0)
        });
        push_leg(Probe {
            name: "extra EOB by forcing a suffix flag",
            outcome: verify_with(
                &c,
                &base,
                Some(Force { domain: Domain::Mcu, instance: m, value: c.mcu.ids.blocks[b].ac[k].nsuf.unwrap() }),
            ),
        });
        push_cmp(Probe {
            name: "extra EOB by forcing a suffix flag (McuScan)",
            outcome: verify_compacted_with(
                &cc,
                &cw_base,
                Some(Force { domain: Domain::McuScan, instance: m, value: cc.scan.ids.blocks[b].ac[k].nsuf.unwrap() }),
            ),
        });

        let mut w = base.clone();
        let e = ends(&w)[m][b][k] + 4;
        w.stream[e / 128].start ^= 1u128 << (e % 128);
        probe_both("extra token (EOB) claimed on the stream side", &w);

        let mut w = base.clone();
        let e = ends(&w)[m][b][k];
        w.stream[e / 128].start ^= 1u128 << (e % 128);
        probe_both("token end dropped on the stream side", &w);
    }

    // 7. DC shift, DC diff change, swapped blocks
    {
        let mut w = base.clone();
        for mcu in w.mcus.iter_mut() {
            mcu.pred[0] += 5;
        }
        probe_both("initial Y predictor 5 instead of 0 (all DC values shifted)", &w);

        let mut w = base.clone();
        w.mcus[0].blocks[0].mag[0] = (w.mcus[0].blocks[0].mag[0] as i16 + 1) as u16;
        readapt_from(&mut w, 0);
        probe_both("DC difference changed, windows adapted", &w);

        let mut w = base.clone();
        w.mcus[0].blocks.swap(0, 1);
        probe_both("two luminance blocks swapped", &w);
    }

    // 8. Window bits flipped under and outside the mask
    {
        let (m, b, k) = find(&base, |_, t, k| t[k].is_some_and(|t| t.len < 20));
        let len = tokens(&base, m, b)[k].unwrap().len as u32;
        let mut w = base.clone();
        w.mcus[m].blocks[b].win[k] ^= 1 << (len - 1);
        push_leg(Probe {
            name: "window bit flipped under the mask",
            outcome: verify_with(&c, &w, None),
        });
        // In `CompactedCircuits`, `win[0..len]` is algebraically pinned to `code ^ amp`, so flip
        // the stream's corresponding bit (and adapt `Stream`/`Stuffing`) to verify `TokenRow`
        // cannot match a corrupted bitstream bit under the mask even if `pad_in` is flipped!
        let bit_pos = ends(&base)[m][b][k] - len as usize;
        let mut cw_under = cw_base.clone();
        cw_under.base.stream[bit_pos / 128].cur ^= 1u128 << (bit_pos % 128);
        if bit_pos / 128 + 1 < cw_under.base.stream.len() {
            cw_under.base.stream[bit_pos / 128 + 1].prev ^= 1u128 << (bit_pos % 128);
        }
        cw_under.tok_slots[0].pad_in ^= 1;
        push_cmp(Probe {
            name: "stream bit flipped under token mask (pad_in adapted)",
            outcome: verify_compacted_with(&cc, &cw_under, None),
        });

        let mut w = base.clone();
        w.mcus[m].blocks[b].win[k] ^= 1 << len;
        probe_both("window bit flipped outside the mask", &w);
    }

    // 9. Inactive padding MCU carrying a nonzero coefficient
    {
        let m = base.public.mcu_count;
        let mut w = base.clone();
        w.mcus[m].blocks[0].mag[5] = 3;
        probe_both("inactive padding MCU with a nonzero coefficient", &w);

        let mut w = base.clone();
        w.mcus[m].blocks[2].mag[0] = 1;
        probe_both("inactive padding MCU with a nonzero DC difference", &w);
    }

    // 10. Byte stuffing
    {
        let s = base.public.ecs_start;
        let first = base.public.stuff_first_block;
        let mut pos = None;
        for (i, inst) in base.stuffing.iter().enumerate() {
            for j in 1..64 {
                let fp = 64 * (first + i) + j;
                if fp > s && fp < base.public.ecs_end && inst.bytes[j - 1] == 0xFF && inst.bytes[j] == 0 {
                    pos = Some((i, j));
                }
            }
        }
        let (i, j) = pos.expect("a stuffed zero inside one instance");
        for (label, val_leg, val_cmp) in [
            ("stuffed zero kept (forced detector bit)", c.stuff.ids.bytes[j].x, cc.stuff.ids.bytes[j].x),
            ("stuffed zero kept (forced keep flag)", c.stuff.ids.bytes[j].keep, cc.stuff.ids.bytes[j].keep),
        ] {
            push_leg(Probe {
                name: label,
                outcome: verify_with(&c, &base, Some(Force { domain: Domain::Stuffing, instance: i, value: val_leg })),
            });
            push_cmp(Probe {
                name: label,
                outcome: verify_compacted_with(&cc, &cw_base, Some(Force { domain: Domain::Stuffing, instance: i, value: val_cmp })),
            });
        }

        let mut w = base.clone();
        w.stuffing[i].bytes[j] = 0xD0;
        probe_both("marker FF D0 inside the region", &w);

        let mut w = base.clone();
        let in_region = |t: usize| {
            let fp = 64 * (first + i) + t;
            fp >= s && fp < base.public.ecs_end
        };
        let jj = (1..63)
            .find(|&t| {
                in_region(t)
                    && w.stuffing[i].bytes[t] != 0xFF
                    && w.stuffing[i].bytes[t - 1] != 0xFF
                    && w.stuffing[i].bytes[t + 1] != 0
            })
            .unwrap();
        w.stuffing[i].bytes[jj] ^= 0x10;
        probe_both("file byte changed in the region (stream unchanged)", &w);

        let mut w = base.clone();
        w.stuffing[1].d += 1;
        probe_both("destuffed index chain shifted", &w);

        let e = base.public.ecs_end;
        let mut w = base.clone();
        let (ii, jj) = ((e + 1) / 64 - first, (e + 1) % 64);
        w.stuffing[ii].bytes[jj] = 0x00;
        probe_both("region followed by FF 00 instead of a marker", &w);

        let mut w = base.clone();
        let (ii, jj) = ((e - 1) / 64 - first, (e - 1) % 64);
        w.stuffing[ii].bytes[jj] = 0xFF;
        let n = w.public.n_bytes;
        w.destuffed[n - 1] = 0xFF;
        let t0 = 8 * (n - 1);
        for t in t0..t0 + 8 {
            w.stream[t / 128].cur |= 1u128 << (t % 128);
        }
        probe_both("region ends on an unstuffed FF", &w);
    }

    // 11. Final-byte padding & tail
    {
        let n = base.public.n_bytes;
        let pad = 8 * n - base.o_final;
        assert!(pad > 0);
        let mut w = base.clone();
        let t = 8 * n - 1;
        w.destuffed[n - 1] ^= 1;
        w.stream[t / 128].cur ^= 1u128 << (t % 128);
        if t / 128 + 1 < w.stream.len() {
            w.stream[t / 128 + 1].prev ^= 1u128 << (t % 128);
        }
        let fp = base.public.ecs_end - 1;
        let first = base.public.stuff_first_block;
        let inst = fp / 64 - first;
        w.stuffing[inst].bytes[fp % 64] ^= 1;
        probe_both("final padding bit 0, tail window all ones", &w);

        w.tail.win = window(&w.destuffed, 8 * n);
        probe_both("final padding bit 0, tail window from the stream", &w);

        let mut w = base.clone();
        w.tail.fin_offset += 8;
        probe_both("final offset claimed one byte later", &w);
    }

    // 12. Stream look-behind & forced run counter bit
    {
        let mut w = base.clone();
        w.stream[3].prev ^= 1 << 100;
        probe_both("stream look-behind word differs from the previous word", &w);

        let (m, b, k) = find(&base, |_, _, k| k > 20 && k < 63);
        push_leg(Probe {
            name: "run counter bit forced",
            outcome: verify_with(
                &c,
                &base,
                Some(Force { domain: Domain::Mcu, instance: m, value: c.mcu.ids.blocks[b].ac[k - 1].run_next[3] }),
            ),
        });
        push_cmp(Probe {
            name: "run counter bit forced (McuScan r_next[3])",
            outcome: verify_compacted_with(
                &cc,
                &cw_base,
                Some(Force { domain: Domain::McuScan, instance: m, value: cc.scan.ids.blocks[b].ac[k - 1].r_next[3] }),
            ),
        });
    }

    // -----------------------------------------------------------------------
    // 13. Direct adversarial probes on `McuScanCircuit` & `TokenRowCircuit` (F-1 & F-2)
    // -----------------------------------------------------------------------
    {
        // (a) Forced `zrl`, `r_carry`, `sym_hi`, and `dc.clean` inside `McuScan`.
        let (m_z, b_z, k_z) = find(&base, |co, t, k| (16..63).contains(&k) && t[k].is_none() && co[k] == 0);
        push_cmp(Probe {
            name: "McuScan: zrl forced on non-ZRL slot",
            outcome: verify_compacted_with(
                &cc,
                &cw_base,
                Some(Force { domain: Domain::McuScan, instance: m_z, value: cc.scan.ids.blocks[b_z].ac[k_z - 1].zrl.unwrap() }),
            ),
        });
        push_cmp(Probe {
            name: "McuScan: r_carry[2] (is_r15) forced",
            outcome: verify_compacted_with(
                &cc,
                &cw_base,
                Some(Force { domain: Domain::McuScan, instance: m_z, value: cc.scan.ids.blocks[b_z].ac[k_z - 1].r_carry[2] }),
            ),
        });
        let (m_e, b_e, k_e) = find(&base, |co, t, k| k >= 4 && t[k].is_some() && co[k] == 0 && (k..64).all(|j| co[j] == 0));
        push_cmp(Probe {
            name: "McuScan: sym_hi[0] forced to 1 on EOB slot",
            outcome: verify_compacted_with(
                &cc,
                &cw_base,
                Some(Force { domain: Domain::McuScan, instance: m_e, value: cc.scan.ids.blocks[b_e].ac[k_e - 1].sym_hi[0] }),
            ),
        });
        // DC predictor 12-bit signed overflow (`pred = 2040, diff = +20 -> 2060 > 2047`).
        let mut cw_dc_ovf = cw_base.clone();
        cw_dc_ovf.scan_pred[0][0] = 2040;
        cw_dc_ovf.base.mcus[0].blocks[0].sign[0] = false;
        cw_dc_ovf.base.mcus[0].blocks[0].mag[0] = 20;
        let out_ovf = verify_compacted_with(&cc, &cw_dc_ovf, None);
        assert!(
            out_ovf.row_failures.iter().any(|r| r.starts_with("mcu_scan 0:")),
            "expected McuScan 0 DC range failure, got: {:?}",
            out_ovf.row_failures
        );
        push_cmp(Probe {
            name: "McuScan: 12-bit signed DC predictor overflow (> 2047)",
            outcome: out_ovf,
        });

        // (b) Swapped active tokens in `TokenRow` (forged deltas to keep keys increasing on swapped payloads).
        let mut cw_swap = cw_base.clone();
        cw_swap.tok_slots.swap(1, 2);
        push_cmp(Probe {
            name: "TokenRow: two active token slots swapped",
            outcome: verify_compacted_with(&cc, &cw_swap, None),
        });

        // (c) Duplicate scan key `key_{31} == key_{30}` attempted across batch boundary (`has_prev = false`).
        assert!(cw_base.batch_state_in.len() >= 2, "test image must span >= 2 TokenRow batches");
        let mut cw_dup_key = cw_base.clone();
        cw_dup_key.batch_state_in[1].has_prev = false;
        cw_dup_key.tok_slots[TOK_BATCH].delta = 0;
        push_cmp(Probe {
            name: "TokenRow: duplicate key_t == key_{t-1} via forged batch_state_in.has_prev=false",
            outcome: verify_compacted_with(&cc, &cw_dup_key, None),
        });

        // (d) Non-monotone `tok_act` (`1, 0, 1`) inside a batch and across a batch boundary.
        let last_act = cw_base.tok_slots.iter().position(|s| !s.act).expect("inactive tail slot");
        let mut cw_nonmono = cw_base.clone();
        cw_nonmono.tok_slots[1] = TokSlotInput {
            act: false,
            is_dc: false,
            comp: 0,
            sym: TOK_INACTIVE_SYM,
            amp: 0,
            delta: 0,
            pad_in: 0,
        };
        let out_nm = verify_compacted_with(&cc, &cw_nonmono, None);
        assert!(out_nm.row_failures.iter().any(|r| r.starts_with("token 0:")));
        push_cmp(Probe {
            name: "TokenRow: non-monotone tok_act (1, 0, 1) inside batch 0",
            outcome: out_nm,
        });

        // (e) Dropped active `TokenRow` and extra active `TokenRow`.
        let mut cw_drop = cw_base.clone();
        cw_drop.tok_slots[last_act - 1] = TokSlotInput {
            act: false,
            is_dc: false,
            comp: 0,
            sym: TOK_INACTIVE_SYM,
            amp: 0,
            delta: 0,
            pad_in: 0,
        };
        push_cmp(Probe {
            name: "TokenRow: last active token dropped",
            outcome: verify_compacted_with(&cc, &cw_drop, None),
        });

        let mut cw_extra = cw_base.clone();
        cw_extra.tok_slots[last_act] = TokSlotInput {
            act: true,
            is_dc: false,
            comp: 0,
            sym: 0x00, // EOB
            amp: 0,
            delta: 1,
            pad_in: 0,
        };
        push_cmp(Probe {
            name: "TokenRow: extra active EOB token injected at T_emit",
            outcome: verify_compacted_with(&cc, &cw_extra, None),
        });

        // (f) Forged `is_dc`, forged `comp` (`Cb` vs `Cr` swap & `comp = 3`), and non-canonical inactive `tok_in`.
        let mut cw_bad_dc = cw_base.clone();
        cw_bad_dc.tok_slots[0].is_dc = false;
        push_cmp(Probe {
            name: "TokenRow: is_dc flipped on DC slot 0",
            outcome: verify_compacted_with(&cc, &cw_bad_dc, None),
        });

        let cb_pos = cw_base.tok_slots.iter().position(|s| s.act && s.comp == 1).unwrap();
        let mut cw_cb_cr = cw_base.clone();
        cw_cb_cr.tok_slots[cb_pos].comp = 2;
        push_cmp(Probe {
            name: "TokenRow: Cb token forged as Cr (comp 1 -> 2) on SCAN_CHANNEL",
            outcome: verify_compacted_with(&cc, &cw_cb_cr, None),
        });

        let mut cw_comp3 = cw_base.clone();
        cw_comp3.tok_slots[0].comp = 3;
        let out_c3 = verify_compacted_with(&cc, &cw_comp3, None);
        assert!(out_c3.row_failures.iter().any(|r| r.starts_with("token 0:")));
        push_cmp(Probe {
            name: "TokenRow: invalid component index comp = 3",
            outcome: out_c3,
        });

        let mut cw_bad_inact = cw_base.clone();
        cw_bad_inact.tok_slots[last_act].sym = 0x00; // non-canonical sym on inactive padding slot!
        let out_bi = verify_compacted_with(&cc, &cw_bad_inact, None);
        assert!(out_bi.row_failures.iter().any(|r| r.starts_with("token ")));
        push_cmp(Probe {
            name: "TokenRow: non-canonical sym=0x00 on inactive padding slot (len_act bypass attempt)",
            outcome: out_bi,
        });

        // (g) Mid-batch 28-bit `offset` wraparound & 29-bit `key` wraparound inside interior batch 1
        //     (with downstream batches & `tail.fin_offset` chained modularly so copy checks pass!).
        let mut cw_off_wrap = cw_base.clone();
        let mask28 = (1u32 << OFF_BITS) - 1;
        cw_off_wrap.batch_state_in[1].offset = (1u32 << OFF_BITS) - 6;
        for b_idx in 1..cw_off_wrap.batch_state_in.len() {
            let mut o = cw_off_wrap.batch_state_in[b_idx].offset;
            for s in &cw_off_wrap.tok_slots[b_idx * TOK_BATCH..(b_idx + 1) * TOK_BATCH] {
                if s.act {
                    let (len, _) = circuits_entropy::compact::token_expected_code_win(
                        &tables,
                        s.comp as usize,
                        s.is_dc,
                        s.sym,
                    )
                    .unwrap();
                    o = (o + len as u32) & mask28;
                }
            }
            if b_idx + 1 < cw_off_wrap.batch_state_in.len() {
                cw_off_wrap.batch_state_in[b_idx + 1].offset = o;
            } else {
                cw_off_wrap.base.tail.fin_offset = o;
            }
        }
        let out_ow = verify_compacted_with(&cc, &cw_off_wrap, None);
        assert!(
            out_ow.row_failures.iter().any(|r| r.starts_with("token 1:")),
            "expected token 1 constraint failure on mid-batch 28-bit offset wrap, got: {:?}",
            out_ow.row_failures
        );
        push_cmp(Probe {
            name: "TokenRow: mid-batch 28-bit offset wraparound inside batch 1 (modular chain)",
            outcome: out_ow,
        });

        let mut cw_key_wrap = cw_base.clone();
        let mask29 = (1u32 << SCAN_KEY_BITS) - 1;
        cw_key_wrap.batch_state_in[1].key_prev = (1u32 << SCAN_KEY_BITS) - 3;
        for b_idx in 1..cw_key_wrap.batch_state_in.len() {
            let mut kcur = cw_key_wrap.batch_state_in[b_idx].key_prev;
            let hp0 = cw_key_wrap.batch_state_in[b_idx].has_prev;
            for (t, s) in cw_key_wrap.tok_slots[b_idx * TOK_BATCH..(b_idx + 1) * TOK_BATCH]
                .iter()
                .enumerate()
            {
                let inc0 = if t == 0 { (s.act && hp0) as u32 } else { s.act as u32 };
                kcur = (kcur + s.delta as u32 + inc0) & mask29;
            }
            if b_idx + 1 < cw_key_wrap.batch_state_in.len() {
                cw_key_wrap.batch_state_in[b_idx + 1].key_prev = kcur;
            }
        }
        let out_kw = verify_compacted_with(&cc, &cw_key_wrap, None);
        assert!(
            out_kw.row_failures.iter().any(|r| r.starts_with("token 1:")),
            "expected token 1 constraint failure on mid-batch 29-bit key wrap, got: {:?}",
            out_kw.row_failures
        );
        push_cmp(Probe {
            name: "TokenRow: mid-batch 29-bit scan-key wraparound inside batch 1",
            outcome: out_kw,
        });

        // (h) F-2 Attack A end-to-end: luminance DC omits category `0` (`dc.without(0)`),
        //     attacker witnesses `diff = 0` on MCU 0 Block 0 at `off = 0` and sets `stream[0].start |= 1`.
        let mut t_no_dc0 = ScanTables::annex_k();
        t_no_dc0.per_component[0].dc = t_no_dc0.per_component[0].dc.without(0);
        let cc_no_dc0 = CompactedCircuits::new(&base.public.components, t_no_dc0.clone());
        let mut w_erase = base.clone();
        w_erase.mcus[0].blocks[0].sign[0] = false;
        w_erase.mcus[0].blocks[0].mag[0] = 0;
        let mut cw_erase = CompactedWitness::from_file_witness(&w_erase, &t_no_dc0);
        cw_erase.base.stream[0].start |= 1; // absorb (end=0, win=0) at port q=0!
        let out_erase = verify_compacted_with(&cc_no_dc0, &cw_erase, None);
        assert!(
            out_erase.row_failures.iter().any(|r| r.starts_with("token 0:")),
            "F-2 Attack A must be rejected by token 0 constraint, got: {:?}",
            out_erase.row_failures
        );
        push_cmp(Probe {
            name: "F-2 Attack A: omitted DC category 0 silent token-erasure attempt at off=0",
            outcome: out_erase,
        });

        // (i) F-2 Cr (`per_component[2] != per_component[1]`): Cr AC omits symbol used by Cr block.
        let cr_sym = cw_base
            .tok_slots
            .iter()
            .find(|s| s.act && !s.is_dc && s.comp == 2)
            .unwrap()
            .sym;
        let mut t_cr_diff = ScanTables::annex_k();
        let mut bits_dc = [0u8; 16];
        for l in 0..11 {
            bits_dc[l] = 1;
        }
        bits_dc[15] = 1;
        let vals_dc: [u8; 12] = std::array::from_fn(|i| i as u8);
        t_cr_diff.per_component[2] = ComponentTables {
            dc: HuffTable::try_from_bits_vals(&bits_dc, &vals_dc).unwrap(),
            ac: t_cr_diff.per_component[2].ac.without(cr_sym),
        };
        let cc_cr = CompactedCircuits::new(&base.public.components, t_cr_diff);
        let out_cr = verify_compacted_with(&cc_cr, &cw_base, None);
        assert!(!out_cr.accepted(), "distinct Cr table mismatch must be rejected");
        push_cmp(Probe {
            name: "F-2 Cr table: per_component[2] distinct from Cb rejects Cb-encoded Cr block",
            outcome: out_cr,
        });
    }

    let probes_legacy = probes_legacy.into_inner();
    let probes_compact = probes_compact.into_inner();
    report("Legacy Circuits (McuCircuit)", &probes_legacy);
    report("Compacted Circuits (McuScanCircuit + TokenRowCircuit)", &probes_compact);

    let missed_leg: Vec<&str> =
        probes_legacy.iter().filter(|p| p.outcome.accepted()).map(|p| p.name).collect();
    assert!(missed_leg.is_empty(), "legacy mutations NOT caught: {missed_leg:?}");

    let missed_cmp: Vec<&str> =
        probes_compact.iter().filter(|p| p.outcome.accepted()).map(|p| p.name).collect();
    assert!(missed_cmp.is_empty(), "compacted mutations NOT caught: {missed_cmp:?}");

    for probes in [&probes_legacy, &probes_compact] {
        let dc = probes.iter().find(|p| p.name.starts_with("initial Y predictor")).unwrap();
        assert_eq!(dc.outcome.caught_by(), vec!["boundary"]);
    }
}
