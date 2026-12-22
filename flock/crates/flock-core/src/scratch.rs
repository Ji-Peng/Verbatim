//! Process-global pool for the prover's large transient `F128` buffers.
//!
//! Each prove allocates, faults in, and frees several 64–128 MB vectors
//! (the RS codeword, the round-2 fold outputs, the multilinear tail's
//! ping-pong scratch). The allocator returns such allocations to the OS on
//! free (`munmap`), so every prove re-pays soft page faults on first touch
//! and a single-threaded unmap on drop — a few ms per prove at m = 29 that
//! no kernel tuning can parallelize away.
//!
//! The pool recycles those buffers across phases and across proves: `take`
//! hands out a previously-used buffer when one with enough capacity exists,
//! `give` returns a buffer for later reuse. Contents are NOT cleared —
//! `take` has the same write-before-read contract as
//! [`crate::alloc_uninit_vec`].
//!
//! Steady-state retention is bounded by [`MAX_POOLED`] buffers (~640 MB for
//! the m = 29 prove set). Call [`clear`] to release everything to the OS,
//! e.g. after the last prove of a batch.
//!
//! **Zero-knowledge mode.** While a [`ZkScratchGuard`] is alive anywhere in
//! the process, every buffer given back to the `F128`/`F256` and byte pools
//! is overwritten with zeros before it is stored, so no masked or secret
//! value of a zero-knowledge proof stays in the pool. [`give_f128`] wipes
//! the whole allocation. A giver that knows which words it wrote since it
//! took the buffer names them instead ([`give_f128_prefixes`]), and only
//! those are wiped; a buffer that held public values only is not wiped at
//! all ([`give_f128_public`]). The pool stays clean all the same, by
//! induction over the give-backs: the words a giver did not write hold what
//! its `take` handed out, which is either a pooled buffer's contents (no
//! value of a zero-knowledge proof, by the induction hypothesis) or memory
//! fresh from the allocator. Without a guard the give-backs are unchanged
//! (one atomic load each). The zero pool needs no guard: its buffers are
//! re-zeroed on every give-back.

use core::{
    cell::Cell,
    mem::size_of,
    ops::Range,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};
use std::{env::var_os, mem::ManuallyDrop, ptr::write_bytes, sync::Mutex};

use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
    IntoParallelRefMutIterator, ParallelIterator, ParallelSliceMut,
};

use crate::{
    alloc_uninit_vec, alloc_zeroed_vec,
    field::{F128, F256},
    zk::wipe::{wipe_and_release_in_place, wipe_and_release_vec, wipe_slice, wipe_vec},
};

/// Number of live [`ZkScratchGuard`]s in the process.
static ZK_GUARDS: AtomicUsize = AtomicUsize::new(0);

/// Whether retained buffers in `POOL` / `U8_POOL` have deferred zero-knowledge
/// wipes pending until the enclosing [`ZkScratchGuard`] exits.
static POOL_DIRTY: AtomicBool = AtomicBool::new(false);

/// Maximum total capacity of small non-pooled buffers held in the deferred
/// wipe registry before spilling to immediate `wipe_and_release_vec`.
const MAX_DEFERRED_SMALL_BYTES: usize = 4 << 20;

/// Largest non-pooled buffer deferred to guard exit; larger non-pooled buffers
/// discard interior OS pages immediately via `MADV_DONTNEED` so peak RSS does
/// not grow.
const DEFER_SMALL_LIMIT_BYTES: usize = 32 << 10;

enum DeferredWipeBuf {
    F128(Vec<F128>),
}

impl DeferredWipeBuf {
    fn wipe_and_drop(self) {
        match self {
            Self::F128(v) => wipe_and_release_vec(v),
        }
    }
}

struct DeferredWipeQueue {
    bufs: Vec<DeferredWipeBuf>,
    bytes: usize,
}

impl DeferredWipeQueue {
    const fn new() -> Self {
        Self {
            bufs: Vec::new(),
            bytes: 0,
        }
    }
}

static DEFERRED_WIPES: Mutex<DeferredWipeQueue> = Mutex::new(DeferredWipeQueue::new());

std::thread_local! {
    static THREAD_ZK_GUARD_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// While alive, buffers given back to the pools are wiped first (see the
/// module documentation), or deferred until guard exit when `FLOCK_WIPE_ONCE=1`
/// is active. Held by the zero-knowledge prove entry points for their whole
/// run; guards nest and may live on any thread.
#[must_use = "the guard wipes give-backs only while it is alive"]
pub struct ZkScratchGuard {
    #[cfg(test)]
    test_scoped: bool,
    thread_outermost: bool,
}

impl ZkScratchGuard {
    /// Start wiping give-backs (until this guard and every other one drop).
    pub fn enter() -> Self {
        let prev_depth = THREAD_ZK_GUARD_DEPTH.with(|d| {
            let p = d.get();
            d.set(p + 1);
            p
        });
        #[cfg(test)]
        if in_scratch_test() {
            TEST_ZK_GUARDS.fetch_add(1, Ordering::SeqCst);
            return Self {
                test_scoped: true,
                thread_outermost: prev_depth == 0,
            };
        }
        ZK_GUARDS.fetch_add(1, Ordering::SeqCst);
        Self {
            #[cfg(test)]
            test_scoped: false,
            thread_outermost: prev_depth == 0,
        }
    }
}

impl Drop for ZkScratchGuard {
    fn drop(&mut self) {
        THREAD_ZK_GUARD_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        #[cfg(test)]
        if self.test_scoped {
            if self.thread_outermost {
                flush_deferred_wipes_for(true);
            }
            if TEST_ZK_GUARDS.fetch_sub(1, Ordering::SeqCst) == 1 {
                flush_deferred_wipes_for(true);
            }
            return;
        }
        if self.thread_outermost {
            flush_deferred_wipes_for(false);
        }
        if ZK_GUARDS.fetch_sub(1, Ordering::SeqCst) == 1 {
            flush_deferred_wipes_for(false);
        }
    }
}

/// Whether give-backs are wiped now.
#[inline]
pub fn wiping_give_backs() -> bool {
    #[cfg(test)]
    if in_scratch_test() {
        return TEST_ZK_GUARDS.load(Ordering::Acquire) != 0;
    }
    ZK_GUARDS.load(Ordering::Acquire) != 0
}

/// Whether zero-knowledge give-backs should defer wipes until guard exit
/// (`FLOCK_WIPE_ONCE=1` under an active [`ZkScratchGuard`]).
#[inline]
pub fn deferring_zk_wipes() -> bool {
    wiping_give_backs() && crate::wipe_once_enabled()
}

/// Register a non-pooled `F128` secret buffer for deferred wipe on guard exit
/// when it is small; large buffers discard interior OS pages immediately via
/// `MADV_DONTNEED` so peak RSS does not grow.
pub(crate) fn defer_wipe_f128(v: Vec<F128>) {
    if v.capacity() == 0 {
        return;
    }
    let bytes = v.capacity() * size_of::<F128>();
    if !deferring_zk_wipes() || bytes > DEFER_SMALL_LIMIT_BYTES {
        wipe_and_release_vec(v);
        return;
    }
    let mut q = active_deferred()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if q.bytes.saturating_add(bytes) <= MAX_DEFERRED_SMALL_BYTES {
        q.bytes += bytes;
        q.bufs.push(DeferredWipeBuf::F128(v));
        return;
    }
    drop(q);
    wipe_and_release_vec(v);
}

fn flush_deferred_wipes_for(test_scoped: bool) {
    #[cfg(not(test))]
    let _ = test_scoped;

    let (dirty_flag, pool_lock, u8_lock, def_lock) = {
        #[cfg(test)]
        if test_scoped {
            (&TEST_POOL_DIRTY, &TEST_POOL, &TEST_U8_POOL, &TEST_DEFERRED_WIPES)
        } else {
            (&POOL_DIRTY, &POOL, &U8_POOL, &DEFERRED_WIPES)
        }
        #[cfg(not(test))]
        (&POOL_DIRTY, &POOL, &U8_POOL, &DEFERRED_WIPES)
    };

    let was_dirty = dirty_flag.swap(false, Ordering::AcqRel);
    let deferred = {
        let mut q = def_lock.lock().unwrap_or_else(|e| e.into_inner());
        q.bytes = 0;
        std::mem::take(&mut q.bufs)
    };
    if !was_dirty && deferred.is_empty() {
        return;
    }

    let mut f128_bufs = if was_dirty {
        let mut guard = pool_lock.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    } else {
        Vec::new()
    };
    let mut u8_bufs = if was_dirty {
        let mut guard = u8_lock.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    } else {
        Vec::new()
    };

    let keep_resident = crate::keep_witness_pool();
    rayon::join(
        || {
            if keep_resident {
                f128_bufs.par_iter_mut().for_each(wipe_vec);
            } else {
                f128_bufs.par_iter_mut().for_each(wipe_and_release_in_place);
            }
        },
        || {
            rayon::join(
                || {
                    if keep_resident {
                        u8_bufs.par_iter_mut().for_each(wipe_vec);
                    } else {
                        u8_bufs.par_iter_mut().for_each(wipe_and_release_in_place);
                    }
                },
                || {
                    deferred
                        .into_par_iter()
                        .for_each(DeferredWipeBuf::wipe_and_drop);
                },
            );
        },
    );

    if !f128_bufs.is_empty() {
        let mut overflow = Vec::new();
        {
            let mut guard = pool_lock.lock().unwrap_or_else(|e| e.into_inner());
            for v in f128_bufs {
                if let Some(evicted) = push_f128_into_pool(&mut guard, v) {
                    overflow.push(evicted);
                }
            }
        }
        drop(overflow);
    }
    if !u8_bufs.is_empty() {
        let mut overflow = Vec::new();
        {
            let mut guard = u8_lock.lock().unwrap_or_else(|e| e.into_inner());
            for v in u8_bufs {
                if let Some(evicted) = push_u8_into_pool(&mut guard, v) {
                    overflow.push(evicted);
                }
            }
        }
        drop(overflow);
    }
}

/// Retained buffers. Contents are stale and never trusted: every take
/// hands out uninitialized scratch (see the module docs).
static POOL: Mutex<Vec<Vec<F128>>> = Mutex::new(Vec::new());

#[cfg(test)]
static TEST_ZK_GUARDS: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static TEST_POOL_DIRTY: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static TEST_DEFERRED_WIPES: Mutex<DeferredWipeQueue> = Mutex::new(DeferredWipeQueue::new());
#[cfg(test)]
static TEST_POOL: Mutex<Vec<Vec<F128>>> = Mutex::new(Vec::new());
#[cfg(test)]
static TEST_ZERO_POOL: Mutex<Vec<Vec<F128>>> = Mutex::new(Vec::new());
#[cfg(test)]
static TEST_U8_POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

#[cfg(test)]
std::thread_local! {
    static IN_SCRATCH_TEST: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(test)]
#[inline]
fn in_scratch_test() -> bool {
    IN_SCRATCH_TEST.with(|f| f.get())
}

#[inline]
fn active_pool_dirty() -> &'static AtomicBool {
    #[cfg(test)]
    if in_scratch_test() {
        return &TEST_POOL_DIRTY;
    }
    &POOL_DIRTY
}

#[inline]
fn active_deferred() -> &'static Mutex<DeferredWipeQueue> {
    #[cfg(test)]
    if in_scratch_test() {
        return &TEST_DEFERRED_WIPES;
    }
    &DEFERRED_WIPES
}

#[inline]
fn active_pool() -> &'static Mutex<Vec<Vec<F128>>> {
    #[cfg(test)]
    if in_scratch_test() {
        return &TEST_POOL;
    }
    &POOL
}

#[inline]
fn active_zero_pool() -> &'static Mutex<Vec<Vec<F128>>> {
    #[cfg(test)]
    if in_scratch_test() {
        return &TEST_ZERO_POOL;
    }
    &ZERO_POOL
}

#[inline]
fn active_u8_pool() -> &'static Mutex<Vec<Vec<u8>>> {
    #[cfg(test)]
    if in_scratch_test() {
        return &TEST_U8_POOL;
    }
    &U8_POOL
}

/// Max buffers retained. The m=29 prove cycle gives ~18 distinct buffers:
/// witness z/a/b, the L0 codeword, zerocheck's 2 fold outputs + 2 ping-pong
/// halves, ring-switch's per-claim rs_eq_ind vectors, b_combined, and
/// the PCS open's working buffers. Pooling ALL of the
/// open stage's transients matters beyond their own reuse: if they were
/// left to malloc while the earlier phases' buffers sat in the pool, the
/// open stage would fault fresh pages every prove (the pool denies malloc
/// the page reuse it would otherwise get from the freed early-phase
/// buffers) — measured as a +24% open_batch regression on M4 before this.
///
/// 48, not 24 (2026-09-06): the m=32 union prove with the AG zerocheck
/// cycles ~25 entries (a dozen small ladder/query buffers plus the big
/// set), so at 24 the pool overflowed EVERY prove and the
/// most-populated-class rule evicted the zerocheck's four
/// capacity-scaled giants (2^25.5 words each) — re-mapped fresh next
/// prove, ~3 GB of page faults per prove. Measured at steady state
/// (`BLAKE3_RUNS=8`, min, same binary): misses 45 → 12 per 9 proves,
/// page reclaims halved, zerocheck+lincheck −45 ms, prove total −47..−71
/// ms; peak RSS unchanged (retention adds idle footprint, not peak).
/// The 2026-07-28 byte-budget experiment below saw nothing because it
/// ranked by bytes rather than lifting the count.
const MAX_POOLED: usize = 48;

/// Whether returned buffers are kept for reuse. `FLOCK_SCRATCH_RETAIN=0`
/// turns the pool off: nothing is prewarmed, and a returned buffer is freed
/// at once, so resident memory follows the live set of the current phase at
/// the price of faulting fresh pages on every take.
fn retain() -> bool {
    #[cfg(test)]
    if in_scratch_test() {
        return true;
    }
    static ENV_RETAIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV_RETAIN.get_or_init(|| !std::env::var("FLOCK_SCRATCH_RETAIN").is_ok_and(|v| v == "0"))
        && !crate::low_memory()
}

/// Take a length-`n` `F128` vector, preferring a pooled buffer (smallest
/// capacity ≥ `n`); falls back to a fresh uninitialized allocation.
///
/// Contents are UNINITIALIZED in both cases — recycled buffers hold stale
/// data from a previous use. Caller MUST write every slot before reading it
/// (same contract as [`crate::alloc_uninit_vec`]).
pub fn take_f128(n: usize) -> Vec<F128> {
    take_f128_with_fresh(n).0
}

/// [`take_f128`] returning `(buf, fresh)`, where `fresh` is `true` iff the
/// vector was newly allocated rather than recycled from the pool.
pub(crate) fn take_f128_with_fresh(n: usize) -> (Vec<F128>, bool) {
    if let Some(v) = try_take_f128(n) {
        return (v, false);
    }
    (alloc_uninit_vec(n), true)
}

/// Pool-only variant of [`take_f128`]: returns `None` instead of falling
/// back to a fresh allocation. Lets callers branch on warm-vs-cold (e.g.
/// the commit prefault skips its page-touch thread when the pool can
/// supply an already-resident buffer).
pub(crate) fn try_take_f128(n: usize) -> Option<Vec<F128>> {
    let mut pool = active_pool().lock().unwrap();
    // Prefer a buffer within a 4x capacity window; fall back to any fitting
    // buffer. Per-take this is never worse than smallest-fitting alone: the
    // fallback IS the old policy. Measured (attribution probe, controlled
    // pairs): far-oversized idle buffers served small dense-domain requests
    // several times slower than right-class cycling ones (the nu14 combine
    // and nu18 Ligerito anomalies), while large requests still want the
    // oversized-but-resident fallback over a fresh allocation.
    let mut best: Option<usize> = None;
    let mut best_windowed: Option<usize> = None;
    for (i, v) in pool.iter().enumerate() {
        if v.capacity() < n {
            continue;
        }
        if best.is_none_or(|b: usize| v.capacity() < pool[b].capacity()) {
            best = Some(i);
        }
        if v.capacity() < 4 * n.max(1)
            && best_windowed.is_none_or(|b: usize| v.capacity() < pool[b].capacity())
        {
            best_windowed = Some(i);
        }
    }
    let best = best_windowed.or(best);
    if let Some(i) = best {
        let mut v = pool.swap_remove(i);
        drop(pool);
        if var_os("FLOCK_POOL_TRACE").is_some() {
            eprintln!(
                "      [pool] take_f128 n=2^{:.1} cap=2^{:.1} ({}x)",
                (n as f64).log2(),
                (v.capacity() as f64).log2(),
                v.capacity() / n.max(1),
            );
        }
        v.clear();
        // SAFETY: capacity ≥ n was checked above; F128: Copy (no Drop), so
        // exposing uninit/stale elements is sound to *hold* — the caller
        // upholds write-before-read per this function's contract.
        unsafe { v.set_len(n) };
        return Some(v);
    }
    if var_os("FLOCK_POOL_TRACE").is_some() {
        eprintln!(
            "      [pool] take_f128 n=2^{:.1} MISS (fresh)",
            (n as f64).log2()
        );
    }
    None
}

/// Return a buffer to the pool for reuse. When the pool is full, the
/// smallest-capacity buffer is evicted (large buffers are the expensive ones
/// to re-fault; a run that ramps problem sizes upward must not get its big
/// buffers crowded out by stale small ones).
///
/// TRIED AND REJECTED (2026-07-28): byte-budgeted eviction, largest-first, to
/// stop zerocheck's capacity-scaled giants (12.9 GB at nu = 18) from crowding
/// out the dense set the open cycles. A single-session A/B over budgets
/// 4 / 12 / 24 / 512 GB moved the nu = 18 steady total by NOTHING
/// (132.5 / 132.6 / 134.6 / 133.7; nu = 14 113.5 / 114.3 / 113.0 / 113.2).
/// Per-phase it is a zero-sum dial — shedding the giants takes the open's
/// oversized takes from 32-256x down to right-sized (`ligerito` -6 ms) and
/// hands the same back to the zerocheck tail, which then re-faults them.
/// Cross-session measurement made it look like a ~3 ms win; it is not one.
/// The residual is the capacity-scaled buffers EXISTING, which no eviction
/// policy can address — see the live-span note on zerocheck's fold output.
pub fn give_f128(mut v: Vec<F128>) {
    if v.capacity() == 0 {
        return;
    }
    if wiping_give_backs() {
        if crate::wipe_once_enabled() {
            if !retain() {
                wipe_and_release_vec(v);
                return;
            }
            active_pool_dirty().store(true, Ordering::Release);
            let evicted = {
                let mut pool = active_pool().lock().unwrap();
                push_f128_into_pool(&mut pool, v)
            };
            if let Some(victim) = evicted {
                wipe_and_release_vec(victim);
            }
            return;
        }
        wipe_vec(&mut v);
    }
    give_f128_unchecked(v);
}

/// [`give_f128`] for a buffer of `lens.len()` groups of `rows` words of
/// which the caller wrote, since it took the buffer, at most the first
/// `lens[g]` words of group `g` (the grouped vectors of the grand-product
/// arguments). Under a [`ZkScratchGuard`] exactly these prefixes are wiped;
/// the words past them hold what `take` handed out (see the module
/// documentation).
pub fn give_f128_prefixes(mut v: Vec<F128>, rows: usize, lens: &[usize]) {
    if v.capacity() == 0 {
        return;
    }
    if wiping_give_backs() {
        if crate::wipe_once_enabled() {
            if !retain() {
                wipe_and_release_vec(v);
                return;
            }
            active_pool_dirty().store(true, Ordering::Release);
            let evicted = {
                let mut pool = active_pool().lock().unwrap();
                push_f128_into_pool(&mut pool, v)
            };
            if let Some(victim) = evicted {
                wipe_and_release_vec(victim);
            }
            return;
        }
        let groups = &mut v[..rows * lens.len()];
        let words: usize = lens.iter().sum();
        if words * size_of::<F128>() >= (1 << 20) {
            groups
                .par_chunks_mut(rows.max(1))
                .zip(lens.par_iter())
                .for_each(|(group, &len)| wipe_slice(&mut group[..len]));
        } else {
            for (group, &len) in groups.chunks_mut(rows.max(1)).zip(lens) {
                wipe_slice(&mut group[..len]);
            }
        }
    }
    give_f128_unchecked(v);
}

/// [`give_f128`] for a buffer that, since it was taken, held public values
/// only: functions of the statement and of the verifier's challenges, which
/// the verifier computes itself (the opening's weight vectors and their
/// folds, the ring switch's equality indicators, the weight assist's
/// working vectors). It is not wiped: nothing in it depends on the witness
/// or on the prover's randomness.
pub fn give_f128_public(v: Vec<F128>) {
    give_f128_unchecked(v);
}

fn push_f128_into_pool(pool: &mut Vec<Vec<F128>>, v: Vec<F128>) -> Option<Vec<F128>> {
    pool.push(v);
    if pool.len() > MAX_POOLED {
        // Evict from the most-populated log2 size class (tie: the smallest
        // buffer in it). Always-evict-smallest let a prewarmed set of large
        // buffers permanently starve the actively-cycling smaller class —
        // every give of the hot size evicted the buffer just given.
        let class_of = |c: usize| usize::BITS - c.leading_zeros();
        let mut counts = [0u32; 65];
        for b in pool.iter() {
            counts[class_of(b.capacity()) as usize] += 1;
        }
        let crowded = (0..counts.len())
            .max_by_key(|&k| counts[k])
            .expect("non-empty");
        let victim = pool
            .iter()
            .enumerate()
            .filter(|(_, b)| class_of(b.capacity()) as usize == crowded)
            .min_by_key(|(_, b)| b.capacity())
            .map(|(i, _)| i)
            .expect("crowded class non-empty");
        return Some(pool.swap_remove(victim));
    }
    None
}

/// [`give_f128`] without the zero-knowledge wipe, for a buffer the caller
/// has just wiped itself.
pub(crate) fn give_f128_unchecked(v: Vec<F128>) {
    if v.capacity() == 0 || !retain() {
        return;
    }
    let evicted = {
        let mut pool = active_pool().lock().unwrap();
        push_f128_into_pool(&mut pool, v)
    };
    if let Some(victim) = evicted {
        if deferring_zk_wipes() {
            wipe_and_release_vec(victim);
        } else {
            drop(victim);
        }
    }
}

/// [`take_f128`] for `F256` buffers, SHARING the F128 pool: an F256 array is
/// layout-identical to twice-as-many F128s (`repr(C)`, two `F128` fields,
/// align 16 — `Layout::array::<F256>(n) == Layout::array::<F128>(2n)`), so
/// the F256 fold chain recycles the same physical buffers the F128 phases
/// cycle (witness, codeword, ping-pong) instead of faulting fresh pages
/// every prove. A split pool was the shape of the measured "+24% open_batch"
/// trap in [`give_f128`]'s doc — do not separate them.
///
/// Same write-before-read contract as [`take_f128`].
pub fn take_f256(n: usize) -> Vec<F256> {
    if let Some(v) = try_take_f128(2 * n) {
        // Reinterpreting requires an even F128 capacity so the F256 vec's
        // drop layout (`Layout::array::<F256>(cap/2)`) matches the
        // allocation. Practically every pooled buffer is a power-of-two
        // size; an odd-capacity stray just goes back untouched.
        if v.capacity().is_multiple_of(2) {
            let mut v = ManuallyDrop::new(v);
            let (ptr, cap) = (v.as_mut_ptr(), v.capacity());
            // SAFETY: identical allocation layout (asserted even capacity);
            // both types are Copy PODs valid for every bit pattern; len n
            // ≤ cap/2 holds because take gave len 2n ≤ cap. Contents stay
            // uninitialized per the take contract.
            return unsafe { Vec::from_raw_parts(ptr as *mut F256, n, cap / 2) };
        }
        give_f128(v);
    }
    alloc_uninit_vec(n)
}

/// Return an `F256` buffer to the shared pool (see [`take_f256`]).
pub fn give_f256(v: Vec<F256>) {
    let mut v = ManuallyDrop::new(v);
    let (ptr, len, cap) = (v.as_mut_ptr(), v.len(), v.capacity());
    // SAFETY: exact inverse of the reinterpretation in [`take_f256`] —
    // identical allocation layout, POD contents, doubled len/cap in F128
    // units.
    give_f128(unsafe { Vec::from_raw_parts(ptr as *mut F128, 2 * len, 2 * cap) });
}

// ---------------------------------------------------------------------------
// Zero pool: buffers KNOWN to be all-zero, for the padding-dominant witness
// shapes (every node-shaped circuit prove).
//
// `take_witness_buffers`' FreshZeroed branch used to `alloc_zeroed` fresh
// multi-GiB buffers per prove and never pool them. Early in a process that is
// lazy zero pages and nearly free; once the process has churned tens of GiB,
// `alloc_zeroed` gets recycled arena memory back from the allocator and
// memsets the whole request for real — measured as level-2 witgen going
// 35 → 590 ms in the SAME buffer mode. This pool keeps such buffers alive
// and ZERO: `give_zeroed_f128` re-zeros only the ranges the caller declares
// dirty (untouched lazy pages are never faulted), so a pooled buffer's
// zeroness is an invariant, not a per-take memset.
//
// Keyed by EXACT length: the prove shapes are stable per level, and exact
// matching sidesteps every question about zeroness beyond `len`.
// ---------------------------------------------------------------------------

static ZERO_POOL: Mutex<Vec<Vec<F128>>> = Mutex::new(Vec::new());

/// Max zero-pool buffers retained. A mixed prove cycles 5 per shape (witness
/// z/a/b + the element region pa/pb); the recursion tower runs three shapes
/// (leaf, level-1, level-2), but only the shape being proven cycles — the cap
/// covers two shapes' sets so a level's children and the level itself coexist.
const MAX_POOLED_ZERO: usize = 10;

/// Take a length-`n` all-zero `F128` vector: a pooled buffer of EXACTLY this
/// length when one exists (already zero — no memset, no faults), else a fresh
/// [`crate::alloc_zeroed_vec`] (lazy OS zero pages).
///
/// Return it with [`give_zeroed_f128`], declaring every range that may have
/// been written; the pool's invariant is that stored buffers are all-zero.
pub fn take_zeroed_f128(n: usize) -> Vec<F128> {
    take_zeroed_f128_with_fresh(n).0
}

/// [`take_zeroed_f128`] returning `(buf, fresh)`, where `fresh` is `true` iff
/// the vector was newly allocated rather than recycled from the zero pool.
pub(crate) fn take_zeroed_f128_with_fresh(n: usize) -> (Vec<F128>, bool) {
    let mut pool = active_zero_pool().lock().unwrap();
    if let Some(i) = pool.iter().position(|v| v.len() == n) {
        let v = pool.swap_remove(i);
        drop(pool);
        if var_os("FLOCK_POOL_TRACE").is_some() {
            eprintln!("      [pool] take_zeroed n=2^{:.1} HIT", (n as f64).log2());
        }
        return (v, false);
    }
    drop(pool);
    if var_os("FLOCK_POOL_TRACE").is_some() {
        eprintln!(
            "      [pool] take_zeroed n=2^{:.1} MISS (fresh lazy-zero)",
            (n as f64).log2()
        );
    }
    (alloc_zeroed_vec(n), true)
}

/// Return an all-zero-except-`dirty` buffer to the zero pool: re-zero exactly
/// the declared `dirty` ranges (parallel memset — resident pages only, since
/// a range that was written is resident and one that was not needs no write),
/// then store the buffer with its zeroness remembered.
///
/// The caller CERTIFIES that every write since [`take_zeroed_f128`] fell
/// inside `dirty`; a stray write outside them would poison the pool. The two
/// callers make this structural rather than promised: the union witness
/// buffers only ever hand out their slot blocks (`slot_dests` carves exactly
/// those, borrow-checked), and `copy_live_region` writes exactly the live
/// spans its give-back re-zeros. Debug builds verify the invariant outright.
pub fn give_zeroed_f128(v: Vec<F128>, dirty: &[Range<usize>]) {
    park_zeroed_f128(v, dirty, retain());
}

/// [`give_zeroed_f128`] with the retention switch as an argument. A buffer
/// that is not retained returns to the allocator, so under a
/// [`ZkScratchGuard`] its written ranges are wiped first, as every other
/// give-back is (the rest of it is zero by the caller's certificate).
/// Returns that buffer instead of dropping it, so a test can inspect it.
fn park_zeroed_f128(mut v: Vec<F128>, dirty: &[Range<usize>], retain: bool) -> Option<Vec<F128>> {
    if v.capacity() == 0 {
        return None;
    }
    if !retain {
        if wiping_give_backs() {
            if crate::wipe_once_enabled() {
                wipe_and_release_in_place(&mut v);
            } else {
                for r in dirty {
                    wipe_slice(&mut v[r.start..r.end]);
                }
            }
        }
        return Some(v);
    }
    for r in dirty {
        v[r.start..r.end]
            .par_chunks_mut(1 << 16)
            .for_each(|c| c.fill(F128::ZERO));
    }
    debug_assert!(
        v.iter().all(|w| w.is_zero()),
        "a zero-pool give-back held nonzero words outside its declared dirty \
         ranges — the caller's dirty accounting is unsound"
    );
    let mut pool = active_zero_pool().lock().unwrap();
    pool.push(v);
    if pool.len() > MAX_POOLED_ZERO {
        // Evict the smallest buffer: large ones are the expensive ones to
        // re-fault and re-zero (same rationale as `give_f128`).
        let victim = pool
            .iter()
            .enumerate()
            .min_by_key(|(_, b)| b.capacity())
            .map(|(i, _)| i)
            .expect("pool non-empty");
        pool.swap_remove(victim);
    }
    None
}

// ---------------------------------------------------------------------------
// Byte pool, for the lincheck stripe.
//
// The stripe is the drivers' fourth output and is as large as the packed
// witness itself (134 MB at m = 30). `vec![0u8; n]` gets zero pages from the
// OS cheaply, but every page still soft-faults on first touch during the
// transpose — measured at ~0.8 ms per 134 MB, paid on every prove. Recycling
// resident buffers removes that; callers zero only the region they do not
// write (the stripe's per-group tail rows), which is a few percent.
// ---------------------------------------------------------------------------

static U8_POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// A freshly zeroed lincheck stripe pre-allocated and parallel-prefaulted off
/// the witness-generation critical path when `FLOCK_PREFAULT_STRIPES=1`.
struct PrefaultedStripe {
    buf: Vec<u8>,
    dense: bool,
    prefaulted_bytes: usize,
}

static PREFAULTED_STRIPES: Mutex<Vec<PrefaultedStripe>> = Mutex::new(Vec::new());
#[cfg(test)]
static TEST_PREFAULTED_STRIPES: Mutex<Vec<PrefaultedStripe>> = Mutex::new(Vec::new());

#[inline]
fn active_prefaulted_stripes() -> &'static Mutex<Vec<PrefaultedStripe>> {
    #[cfg(test)]
    if in_scratch_test() {
        return &TEST_PREFAULTED_STRIPES;
    }
    &PREFAULTED_STRIPES
}

/// Minimum live stripe size (bytes) worth parallel prefaulting under
/// `FLOCK_PREFAULT_STRIPES=1`.
const PREFAULT_STRIPE_MIN_BYTES: usize = 64 << 10;

/// Max byte buffers retained. Sized to hold every Boolean slot's lincheck
/// stripe across warm `--repeat` proves without evicting active slots.
const MAX_POOLED_U8: usize = 32;

/// Allocate a fresh zeroed lincheck stripe of `n` bytes with page advice
/// matching `dense`, and parallel-prefault its live prefix `[0, live_bytes)`.
fn alloc_and_prefault_stripe(n: usize, live_bytes: usize, dense: bool) -> Vec<u8> {
    let live_bytes = live_bytes.min(n);
    let mut v = if dense {
        let mut v = alloc_zeroed_vec::<u8>(n);
        if n >= (2 << 20) {
            crate::advise_huge_pages_dense(v.as_mut_ptr(), n);
        }
        v
    } else {
        let mut v = vec![0u8; n];
        if n >= (2 << 20) && crate::huge_page_policy() != crate::HugePagePolicy::Always {
            crate::advise_small_pages(v.as_mut_ptr(), n);
        }
        v
    };
    if live_bytes >= PREFAULT_STRIPE_MIN_BYTES {
        let huge = dense && n >= (2 << 20);
        // SAFETY: `[0, live_bytes)` lies inside `v`'s exclusive allocation.
        unsafe { crate::prefault_range_zero(v.as_mut_ptr(), live_bytes, huge) };
    }
    v
}

/// Pre-allocate and parallel-prefault a batch of `(stripe_bytes, live_bytes, dense)`
/// lincheck stripes off the witness-generation critical path (called from
/// [`crate::union::UnionInstance::prefault_witness_buffers`] when
/// `FLOCK_PREFAULT_STRIPES=1`).
pub(crate) fn prefault_stripes_batch(specs: &[(usize, usize, bool)]) {
    if specs.is_empty() || !retain() {
        return;
    }
    let entries: Vec<PrefaultedStripe> = specs
        .par_iter()
        .take(MAX_POOLED_U8)
        .map(|&(n, live_bytes, dense)| {
            let live = live_bytes.min(n);
            let buf = alloc_and_prefault_stripe(n, live, dense);
            PrefaultedStripe {
                buf,
                dense,
                prefaulted_bytes: live,
            }
        })
        .collect();
    let mut pool = active_prefaulted_stripes()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    pool.clear();
    pool.extend(entries);
}

fn try_take_prefaulted_stripe(n: usize, dense: bool, live_bytes: usize) -> Option<Vec<u8>> {
    let entry = {
        let mut pool = active_prefaulted_stripes()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if pool.is_empty() {
            return None;
        }
        // Exact `(len, dense)` match; prefer the smallest already-prefaulted
        // prefix >= `live_bytes`, falling back to the largest prefix for this
        // `(len, dense)`.
        let best = pool
            .iter()
            .enumerate()
            .filter(|(_, e)| e.buf.len() == n && e.dense == dense)
            .min_by_key(|(_, e)| {
                if e.prefaulted_bytes >= live_bytes {
                    (0u8, e.prefaulted_bytes - live_bytes)
                } else {
                    (1u8, live_bytes - e.prefaulted_bytes)
                }
            })
            .map(|(i, _)| i)?;
        pool.swap_remove(best)
    };
    let mut buf = entry.buf;
    let live = live_bytes.min(n);
    if live > entry.prefaulted_bytes && live - entry.prefaulted_bytes >= PREFAULT_STRIPE_MIN_BYTES {
        let huge = dense && n >= (2 << 20);
        // SAFETY: `[entry.prefaulted_bytes, live)` lies inside `buf`.
        unsafe {
            crate::prefault_range_zero(
                buf.as_mut_ptr().add(entry.prefaulted_bytes),
                live - entry.prefaulted_bytes,
                huge,
            );
        }
    }
    Some(buf)
}

fn try_take_u8(n: usize) -> Option<Vec<u8>> {
    let mut pool = active_u8_pool().lock().unwrap();
    let mut best: Option<usize> = None;
    let mut best_windowed: Option<usize> = None;
    for (i, v) in pool.iter().enumerate() {
        if v.capacity() < n {
            continue;
        }
        if best.is_none_or(|b| v.capacity() < pool[b].capacity()) {
            best = Some(i);
        }
        if v.capacity() < 4 * n.max(1)
            && best_windowed.is_none_or(|b| v.capacity() < pool[b].capacity())
        {
            best_windowed = Some(i);
        }
    }
    let best = best_windowed.or(best);
    if let Some(i) = best {
        let mut v = pool.swap_remove(i);
        drop(pool);
        v.clear();
        // SAFETY: capacity ≥ n checked above; u8 has no Drop and every bit
        // pattern is valid, so exposing stale bytes is sound to hold — the
        // caller upholds write-or-zero-before-read per this contract.
        unsafe { v.set_len(n) };
        return Some(v);
    }
    None
}

/// Take a length-`n` byte vector, preferring a pooled buffer (smallest
/// capacity ≥ `n` within a 4× window); falls back to a fresh zeroed allocation.
///
/// Contents are UNSPECIFIED when a pooled buffer is returned — stale bytes
/// from a previous use. The caller MUST write or explicitly zero every byte it
/// later reads (same contract as [`take_f128`]).
pub fn take_u8(n: usize) -> Vec<u8> {
    if let Some(v) = try_take_u8(n) {
        return v;
    }
    vec![0u8; n]
}

/// Slot-aware counterpart of [`take_u8`] for lincheck stripes (`live_rows` out
/// of `capacity_rows`): on a fresh allocation under [`crate::witgen_opt_enabled`],
/// dense slots (`live_rows * 2 >= capacity_rows`) allocate via
/// [`crate::alloc_zeroed_vec`] so `>= 8 MiB` stripes receive 2 MiB transparent
/// huge pages instead of hundreds of thousands of 4 KiB minor faults, while
/// sparse slots (`>= 2 MiB`) receive `MADV_NOHUGEPAGE` under
/// [`crate::HugePagePolicy::Dense`] / [`crate::HugePagePolicy::Off`] so dummy
/// groups stay unmapped.
pub fn take_u8_for_slot(n: usize, live_rows: usize, capacity_rows: usize) -> Vec<u8> {
    let dense = live_rows.saturating_mul(2) >= capacity_rows;
    let total_groups = (capacity_rows / 8).max(1);
    let live_bytes = if live_rows >= capacity_rows {
        n
    } else {
        (n / total_groups)
            .saturating_mul(live_rows.div_ceil(8))
            .min(n)
    };
    if crate::prefault_stripes_enabled()
        && let Some(v) = try_take_prefaulted_stripe(n, dense, live_bytes)
    {
        return v;
    }
    if let Some(v) = try_take_u8(n) {
        return v;
    }
    if crate::prefault_stripes_enabled() {
        return alloc_and_prefault_stripe(n, live_bytes, dense);
    }
    if !crate::witgen_opt_enabled() {
        return vec![0u8; n];
    }
    if dense {
        alloc_zeroed_vec::<u8>(n)
    } else {
        let mut v = vec![0u8; n];
        if n >= (2 << 20) && crate::huge_page_policy() != crate::HugePagePolicy::Always {
            crate::advise_small_pages(v.as_mut_ptr(), n);
        }
        v
    }
}

/// Release a single-use `F128` buffer (`a`, `b`, `z_packed`) back to the OS
/// immediately (via `MADV_DONTNEED` + drop under [`ZkScratchGuard`] so zero
/// DRAM write traffic is spent wiping pages about to be unmapped), unless
/// cross-prove witness retention ([`crate::keep_witness_pool`]) is active or
/// [`crate::witgen_opt_enabled`] is disabled.
pub fn release_f128(v: Vec<F128>) {
    if v.capacity() == 0 {
        return;
    }
    if !crate::witgen_opt_enabled() || crate::keep_witness_pool() {
        give_f128(v);
        return;
    }
    if wiping_give_backs() {
        wipe_and_release_vec(v);
    } else {
        drop(v);
    }
}

/// Byte-buffer counterpart of [`release_f128`] for per-slot lincheck stripes.
pub fn release_u8(v: Vec<u8>) {
    if v.capacity() == 0 {
        return;
    }
    if !crate::witgen_opt_enabled() || crate::keep_witness_pool() {
        give_u8(v);
        return;
    }
    if wiping_give_backs() {
        wipe_and_release_vec(v);
    } else {
        drop(v);
    }
}

fn push_u8_into_pool(pool: &mut Vec<Vec<u8>>, v: Vec<u8>) -> Option<Vec<u8>> {
    pool.push(v);
    if pool.len() > MAX_POOLED_U8 {
        let smallest = pool
            .iter()
            .enumerate()
            .min_by_key(|(_, v)| v.capacity())
            .map(|(i, _)| i)
            .expect("pool non-empty");
        return Some(pool.swap_remove(smallest));
    }
    None
}

/// Return a byte buffer for reuse. Smallest-capacity eviction, as
/// [`give_f128`].
pub fn give_u8(mut v: Vec<u8>) {
    if v.capacity() == 0 {
        return;
    }
    // Wipe before the buffer can be dropped: a buffer that is not retained
    // goes back to the allocator, which must not receive masked values.
    if wiping_give_backs() {
        if crate::wipe_once_enabled() {
            if !retain() {
                wipe_and_release_vec(v);
                return;
            }
            active_pool_dirty().store(true, Ordering::Release);
            let evicted = {
                let mut pool = active_u8_pool().lock().unwrap();
                push_u8_into_pool(&mut pool, v)
            };
            if let Some(victim) = evicted {
                wipe_and_release_vec(victim);
            }
            return;
        }
        wipe_vec(&mut v);
    }
    if !retain() {
        return;
    }
    let evicted = {
        let mut pool = active_u8_pool().lock().unwrap();
        push_u8_into_pool(&mut pool, v)
    };
    drop(evicted);
}

/// Pre-warm the pool for proves at witness size `2^m`: allocate and
/// first-touch the full prove-cycle buffer set once, in parallel, then park
/// it in the pool. Called from the per-hash Setup constructors, this moves
/// ALL page-fault cost off the prove path — including the first prove — so
/// proving performs no memory-management syscalls on any machine. (This is
/// the machine-independent alternative to overlapping the faults with other
/// work: a race between fault cost and the hiding window flips sign across
/// machines; eliminated work doesn't.)
///
/// The set (sizes in F128s): 2^(m-6)-class — L0 codeword, zerocheck round-2
/// a/b, open-stage codeword ping-pong ×2 → 5 buffers; 2^(m-7)-class — witness
/// z/a/b, zerocheck tail ping-pong ×2, open-stage transients, rs_eq_ind ×2,
/// b_combined → 11 buffers. ~1.1 GB resident at m = 29; release with
/// [`clear`].
///
/// Sized for a UNIFORM buffer set, i.e. the single-table paths where the
/// padded `m` drives every class. The merged/union path is not uniform in
/// `m` (its commit/open stack is count-derived, not capacity-derived); a
/// union-shaped prewarm would list per-class sets via `prewarm_sets`. The one
/// that existed was deleted with the union probes that called it.
pub fn prewarm_prover(m: usize) {
    prewarm_sets(&[(m, 5, 11)]);
}

/// Byte budget for first-touched prewarm pages. Prewarming is only ever a
/// win while the touched set stays comfortably resident: past that the OS
/// starts compressing and reclaiming, and the prewarm costs more than the
/// faults it was meant to remove. MEASURED on the m30 load (one-shot prove,
/// median of 3): touching the full padded-`m` set reads 10.6 GB / 399 ms at
/// nu = 16, 21 GB / 477 ms at nu = 17 and 45 GB / 604 ms at nu = 18 — against
/// 450-460 ms for no prewarm at all. So the win inverts between 10 and 21 GB
/// on a 36 GB box; 8 GB keeps a margin and preserves every tier that was
/// already winning.
const PREWARM_BUDGET_BYTES: usize = 8 << 30;

/// Allocate and first-touch `(m, n_large, n_small)` buffer sets in order,
/// stopping once the cumulative touched bytes would exceed
/// [`PREWARM_BUDGET_BYTES`]. Earlier sets have priority, so callers list the
/// always-worth-it ones first. Buffers allocated past the budget are skipped
/// entirely rather than allocated-but-untouched: an untouched pooled buffer
/// would still be handed out by `take` and fault during the prove, which is
/// exactly the cost this is trying to place off the prove path.
fn prewarm_sets(sets: &[(usize, usize, usize)]) {
    if !retain() {
        return;
    }
    let mut bufs: Vec<Vec<F128>> = Vec::new();
    let mut budget = PREWARM_BUDGET_BYTES;
    let w = size_of::<F128>();
    for &(m, n_large, n_small) in sets {
        if m < 7 {
            continue;
        }
        for (count, len) in [(n_large, 1usize << (m - 6)), (n_small, 1usize << (m - 7))] {
            for _ in 0..count {
                let bytes = len * w;
                if bytes > budget {
                    break;
                }
                budget -= bytes;
                bufs.push(take_f128(len));
            }
        }
    }
    // First-touch every page of every buffer, all cores. Already-resident
    // (re-warmed) buffers cost a fast memset; fresh ones fault here, once.
    bufs.par_iter_mut().for_each(|b| {
        b.par_chunks_mut(1 << 16).for_each(|chunk| {
            // SAFETY: F128 is plain bytes (no Drop); zero is a valid pattern.
            unsafe { write_bytes(chunk.as_mut_ptr(), 0u8, chunk.len()) }
        });
    });
    for b in bufs {
        give_f128(b);
    }
}

/// Release every pooled buffer back to the OS.
pub fn clear() {
    let must_wipe = active_pool_dirty().swap(false, Ordering::AcqRel) || wiping_give_backs();
    let f128_bufs = {
        let mut guard = active_pool().lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    };
    let u8_bufs = {
        let mut guard = active_u8_pool().lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    };
    let deferred = {
        let mut q = active_deferred().lock().unwrap_or_else(|e| e.into_inner());
        q.bytes = 0;
        std::mem::take(&mut q.bufs)
    };
    active_zero_pool()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    active_prefaulted_stripes()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
    if must_wipe {
        f128_bufs.into_par_iter().for_each(wipe_and_release_vec);
        u8_bufs.into_par_iter().for_each(wipe_and_release_vec);
    } else {
        drop(f128_bufs);
        drop(u8_bufs);
    }
    deferred
        .into_par_iter()
        .for_each(DeferredWipeBuf::wipe_and_drop);
}

#[cfg(test)]
mod tests {
    use crate::scratch::{
        F128, F256, IN_SCRATCH_TEST, MAX_POOLED, ZkScratchGuard, active_pool, clear, give_f128,
        give_f256, give_u8, give_zeroed_f128, park_zeroed_f128, release_f128, release_u8,
        take_f128, take_f256, take_u8, take_zeroed_f128,
    };

    struct ScratchTestGuard {
        _lock: crate::GlobalTestLockGuard,
    }

    impl Drop for ScratchTestGuard {
        fn drop(&mut self) {
            clear();
            IN_SCRATCH_TEST.with(|f| f.set(false));
        }
    }

    /// Serialize `scratch::tests` through the shared process-global test lock
    /// and route pool operations on the test thread to dedicated test pools
    /// with retention enabled so concurrent tests in other modules cannot steal
    /// or evict buffers mid-assertion.
    fn serial() -> ScratchTestGuard {
        let lock = crate::acquire_global_test_lock();
        IN_SCRATCH_TEST.with(|f| f.set(true));
        clear();
        ScratchTestGuard { _lock: lock }
    }

    #[test]
    fn take_reuses_given_buffer() {
        let _serial = serial();
        clear();
        let mut v = take_f128(1024);
        for slot in v.iter_mut() {
            *slot = F128 { lo: 7, hi: 9 };
        }
        let ptr = v.as_ptr();
        give_f128(v);
        // Same capacity request gets the same allocation back.
        let v2 = take_f128(512);
        assert_eq!(v2.as_ptr(), ptr);
        assert_eq!(v2.len(), 512);
        clear();
    }

    /// Under a guard every give-back is wiped over its whole allocation
    /// before it is pooled; the guard nests.
    #[test]
    fn give_backs_are_wiped_under_the_zero_knowledge_guard() {
        let _serial = serial();
        // Per-give-back wiping; the wipe-once path has its own tests.
        crate::with_wipe_once(false, || {
            clear();
            let outer = ZkScratchGuard::enter();
            let inner = ZkScratchGuard::enter();
            drop(inner);
            let mut v = take_f128(4096);
            v.fill(F128 { lo: 7, hi: 9 });
            v.truncate(1000);
            let ptr = v.as_ptr();
            give_f128(v);
            let v = take_f128(4096);
            assert_eq!(v.as_ptr(), ptr);
            assert!(v.iter().all(|w| w.is_zero()), "F128 pool");
            give_f128(v);
            let mut w = take_f256(2048);
            w.fill(F256::ONE);
            give_f256(w);
            assert!(
                take_f256(2048).iter().all(|&x| x == F256::ZERO),
                "F256 pool"
            );
            let mut b = take_u8(1 << 12);
            b.fill(0xA5);
            give_u8(b);
            assert!(take_u8(1 << 12).iter().all(|&x| x == 0), "byte pool");
            drop(outer);
            clear();
        });
    }

    /// A give-back that names the words it wrote wipes exactly those under
    /// the guard, and leaves the buffer as it is without one.
    #[test]
    fn named_give_backs_wipe_the_written_words() {
        let _serial = serial();
        // Per-give-back wiping; the wipe-once path has its own tests.
        crate::with_wipe_once(false, || {
            clear();
            let mark = F128 { lo: 7, hi: 9 };
            let guard = ZkScratchGuard::enter();
            // Four groups of 1,024 words with written prefixes 0, 5, 1,024, 300.
            let (rows, lens) = (1024usize, [0usize, 5, 1024, 300]);
            let mut v = take_f128(4 * rows);
            v.fill(F128::ZERO);
            for (g, &len) in lens.iter().enumerate() {
                v[g * rows..g * rows + len].fill(mark);
            }
            let ptr = v.as_ptr();
            super::give_f128_prefixes(v, rows, &lens);
            let mut v = take_f128(4 * rows);
            assert_eq!(v.as_ptr(), ptr);
            assert!(v.iter().all(|w| w.is_zero()), "prefixes wiped");
            // A buffer of public values is stored as it is.
            v[..8].fill(mark);
            super::give_f128_public(v);
            let mut v = take_f128(4 * rows);
            assert_eq!(
                (v.as_ptr(), v[0]),
                (ptr, mark),
                "public values are not wiped"
            );
            v[..8].fill(F128::ZERO);
            drop(guard);
            if !super::wiping_give_backs() {
                v[..8].fill(mark);
                super::give_f128_prefixes(v, rows, &lens);
                let v = take_f128(4 * rows);
                assert_eq!(v[0], mark, "no guard, no wipe");
                give_f128(v);
            }
            clear();
        });
    }

    #[test]
    fn zero_pool_round_trips_rezeroed_buffers() {
        let _serial = serial();
        clear();
        let mut v = take_zeroed_f128(1024);
        assert!(v.iter().all(|w| w.is_zero()), "fresh take is zero");
        // Dirty two disjoint ranges, declare them, and take the buffer back.
        for i in 100..200 {
            v[i] = F128 { lo: 1, hi: 2 };
        }
        for i in 700..1024 {
            v[i] = F128 { lo: 3, hi: 4 };
        }
        let ptr = v.as_ptr();
        give_zeroed_f128(v, &[100..200, 700..1024]);
        let v2 = take_zeroed_f128(1024);
        assert_eq!(v2.as_ptr(), ptr, "exact-length key returns the buffer");
        assert!(v2.iter().all(|w| w.is_zero()), "give-back re-zeroed it");
        // A different length misses and allocates fresh.
        let v3 = take_zeroed_f128(512);
        assert!(v3.iter().all(|w| w.is_zero()));
        assert_ne!(v3.as_ptr(), ptr);
        clear();
    }

    /// A zero-pool give-back that the pool does not keep goes to the
    /// allocator: under the zero-knowledge guard its written ranges are
    /// wiped first; without a guard it is left as it is.
    #[test]
    fn unretained_zero_pool_give_backs_are_wiped_under_the_guard() {
        let _serial = serial();
        let dirty_buffer = || {
            let mut v = vec![F128::ZERO; 1 << 12];
            v[10..300].fill(F128 { lo: 5, hi: 6 });
            v[4000..4096].fill(F128 { lo: 7, hi: 8 });
            v
        };
        let dirty = [10..300, 4000..4096];
        let guard = ZkScratchGuard::enter();
        let out = park_zeroed_f128(dirty_buffer(), &dirty, false).expect("not retained");
        assert!(out.iter().all(|w| w.is_zero()), "wiped before release");
        drop(guard);
        if !super::wiping_give_backs() {
            let out = park_zeroed_f128(dirty_buffer(), &dirty, false).expect("not retained");
            assert!(!out[10].is_zero(), "no guard, no wipe");
        }
    }

    #[test]
    fn pool_is_bounded() {
        let _serial = serial();
        clear();
        for _ in 0..(MAX_POOLED + 4) {
            give_f128(take_f128(16));
        }
        assert!(active_pool().lock().unwrap().len() <= MAX_POOLED);
        clear();
    }

    #[test]
    fn release_helpers_pool_and_wipe_when_keep_pool_is_enabled() {
        let _serial = serial();
        // Per-give-back wiping; the wipe-once path has its own tests.
        crate::with_wipe_once(false, || {
            crate::with_keep_witness_pool(true, || {
                let guard = ZkScratchGuard::enter();
                let mut v = take_f128(4096);
                v.fill(F128 { lo: 11, hi: 13 });
                let ptr = v.as_ptr();
                release_f128(v);
                let v2 = take_f128(4096);
                assert_eq!(v2.as_ptr(), ptr);
                assert!(v2.iter().all(|w| w.is_zero()), "release_f128 wiped before pooling");
                release_f128(v2);

                let mut b = take_u8(1 << 12);
                b.fill(0x5A);
                let b_ptr = b.as_ptr();
                release_u8(b);
                let b2 = take_u8(1 << 12);
                assert_eq!(b2.as_ptr(), b_ptr);
                assert!(b2.iter().all(|&x| x == 0), "release_u8 wiped before pooling");
                release_u8(b2);
                drop(guard);
            });
            crate::with_keep_witness_pool(false, || {
                clear();
                let guard = ZkScratchGuard::enter();
                let mut v = take_f128(4096);
                v.fill(F128 { lo: 3, hi: 5 });
                release_f128(v);
                assert!(
                    active_pool().lock().unwrap().is_empty(),
                    "single-shot release_f128 returns buffer to OS instead of pooling"
                );
                drop(guard);
            });
        });
    }

    #[test]
    fn wipe_once_defers_give_backs_and_clears_on_guard_drop() {
        let _serial = serial();
        for keep_pool in [false, true] {
            crate::with_keep_witness_pool(keep_pool, || {
                crate::with_wipe_once(true, || {
                    clear();
                    let mark = F128 { lo: 0xAA, hi: 0x55 };
                    let outer = ZkScratchGuard::enter();
                    let inner = ZkScratchGuard::enter();

                    let mut v = take_f128(4096);
                    v.fill(mark);
                    let ptr = v.as_ptr();
                    give_f128(v);
                    // Dropping an inner nested guard must not prematurely wipe.
                    drop(inner);
                    let v = take_f128(4096);
                    assert_eq!(v.as_ptr(), ptr);
                    assert_eq!(
                        v[0], mark,
                        "deferred wipe keeps recycled buffer dirty inside the prove"
                    );
                    super::give_f128_prefixes(v, 1024, &[512, 1024, 0, 256]);

                    let mut w = take_f256(2048);
                    w.fill(F256::ONE);
                    give_f256(w);

                    let mut b = take_u8(1 << 14);
                    b.fill(0xA5);
                    let b_ptr = b.as_ptr();
                    give_u8(b);

                    // Small non-pooled secret buffer registered for deferred wipe.
                    super::defer_wipe_f128(vec![mark; 64]);
                    assert!(
                        !super::active_deferred().lock().unwrap().bufs.is_empty(),
                        "small buffer deferred until guard exit"
                    );

                    // Exiting the outermost guard wipes every pooled and deferred buffer.
                    drop(outer);

                    assert!(
                        super::active_deferred().lock().unwrap().bufs.is_empty(),
                        "deferred queue drained on guard exit"
                    );
                    let v2 = take_f128(4096);
                    assert_eq!(v2.as_ptr(), ptr);
                    assert!(
                        v2.iter().all(|w| w.is_zero()),
                        "F128 pool cleared on guard exit (keep_pool={keep_pool})"
                    );
                    give_f128(v2);

                    let w2 = take_f256(2048);
                    assert!(
                        w2.iter().all(|&x| x == F256::ZERO),
                        "F256 pool cleared on guard exit (keep_pool={keep_pool})"
                    );
                    give_f256(w2);

                    let b2 = take_u8(1 << 14);
                    assert_eq!(b2.as_ptr(), b_ptr);
                    assert!(
                        b2.iter().all(|&x| x == 0),
                        "byte pool cleared on guard exit (keep_pool={keep_pool})"
                    );
                    give_u8(b2);
                    clear();
                });
            });
        }
    }

    #[test]
    fn wipe_once_clears_all_secret_bytes_on_panic_unwind() {
        let _serial = serial();
        crate::with_wipe_once(true, || {
            clear();
            let mark = F128 { lo: 0xDEAD, hi: 0xBEEF };
            let ptr_holder = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let b_ptr_holder = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let p1 = ptr_holder.clone();
            let p2 = b_ptr_holder.clone();

            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                let _guard = ZkScratchGuard::enter();
                let mut v = take_f128(4096);
                v.fill(mark);
                p1.store(v.as_ptr() as usize, std::sync::atomic::Ordering::SeqCst);
                give_f128(v);

                let mut b = take_u8(1 << 13);
                b.fill(0x5A);
                p2.store(b.as_ptr() as usize, std::sync::atomic::Ordering::SeqCst);
                give_u8(b);

                super::defer_wipe_f128(vec![mark; 128]);
                panic!("simulated early prove failure");
            }));
            assert!(res.is_err(), "closure must have panicked");
            assert!(
                !super::wiping_give_backs(),
                "guard count restored after panic"
            );
            assert!(
                super::active_deferred().lock().unwrap().bufs.is_empty(),
                "deferred queue wiped on panic unwind"
            );

            let v = take_f128(4096);
            assert_eq!(
                v.as_ptr() as usize,
                ptr_holder.load(std::sync::atomic::Ordering::SeqCst)
            );
            assert!(v.iter().all(|w| w.is_zero()), "F128 pool wiped on panic");
            give_f128(v);

            let b = take_u8(1 << 13);
            assert_eq!(
                b.as_ptr() as usize,
                b_ptr_holder.load(std::sync::atomic::Ordering::SeqCst)
            );
            assert!(b.iter().all(|&x| x == 0), "byte pool wiped on panic");
            give_u8(b);
            clear();
        });
    }

    #[test]
    fn wipe_once_eviction_and_unretained_zero_pool_clear_immediately() {
        let _serial = serial();
        crate::with_wipe_once(true, || {
            clear();
            let guard = ZkScratchGuard::enter();
            for _ in 0..(MAX_POOLED + 4) {
                let mut v = vec![F128 { lo: 3, hi: 7 }; 512];
                v.shrink_to_fit();
                give_f128(v);
            }
            assert!(active_pool().lock().unwrap().len() <= MAX_POOLED);

            let mut dirty = vec![F128::ZERO; 1 << 12];
            dirty[10..300].fill(F128 { lo: 5, hi: 6 });
            dirty[4000..4096].fill(F128 { lo: 7, hi: 8 });
            let out = park_zeroed_f128(dirty, &[10..300, 4000..4096], false).expect("not retained");
            assert!(
                out.iter().all(|w| w.is_zero()),
                "unretained zero-pool buffer cleared under wipe-once"
            );
            drop(guard);
            clear();
        });
    }

    #[test]
    fn prefault_stripes_matches_dense_and_sparse_and_preserves_zeros() {
        let _serial = serial();
        crate::with_prefault_stripes(true, || {
            clear();
            let cap_rows = 1024usize;
            let k = 4096usize;
            let n = (cap_rows / 8) * k; // 512 KiB
            let sparse_live_rows = 160usize; // 20 groups = 80 KiB
            let sparse_live_bytes = sparse_live_rows.div_ceil(8) * k;

            super::prefault_stripes_batch(&[(n, n, true), (n, sparse_live_bytes, false)]);

            // Dense slot takes the dense prefaulted stripe; sparse slot takes the sparse one.
            let dense_buf = super::take_u8_for_slot(n, cap_rows, cap_rows);
            let sparse_buf = super::take_u8_for_slot(n, sparse_live_rows, cap_rows);
            assert_eq!(dense_buf.len(), n);
            assert_eq!(sparse_buf.len(), n);
            assert_ne!(dense_buf.as_ptr(), sparse_buf.as_ptr());
            assert!(dense_buf.iter().all(|&b| b == 0), "dense stripe stays zero");
            assert!(sparse_buf.iter().all(|&b| b == 0), "sparse stripe stays zero");

            // Fresh allocation path (pool miss) also prefaults cleanly and stays all-zero.
            let fresh_buf = super::take_u8_for_slot(n, cap_rows, cap_rows);
            assert_eq!(fresh_buf.len(), n);
            assert!(fresh_buf.iter().all(|&b| b == 0), "fresh prefaulted stripe stays zero");
            clear();
        });
    }
}
