//! `flock-core`: the protocol library and verifier for Flock's R1CS-over-GF(2)
//! sumcheck/zerocheck PIOP with a multilinear PCS.
//!
//! This crate carries everything the verifier needs. It is portable — the NEON
//! kernels in `field`, `ntt`, `lincheck`, `zerocheck`, and `merkle` have scalar
//! fallbacks — though it is tuned for Apple silicon. The end-to-end prover, the
//! hash R1CS encoders, and the CLI live in the `flock-prover` crate built on
//! top of this one.
//!
//! Protocol flow:
//!   1. Prover commits to the witness z ∈ GF(2)^n via a multilinear PCS.
//!   2. Prover computes the row-witnesses a = A·z, b = B·z, c = C·z.
//!   3. Zerocheck PIOP reduces a·b ⊕ c = 0 to evaluation claims on (â, b̂, ĉ) at ρ.
//!   4. Lincheck PIOP reduces those to a single evaluation claim ẑ(ρ') = v.
//!   5. PCS opens ẑ at ρ'.
//!
//! Workspace-wide Clippy `allow`s for the hand-tuned numeric kernels are
//! declared in `[workspace.lints.clippy]` at the repo root.

use std::{
    alloc::{Layout, alloc_zeroed, handle_alloc_error},
    env::var,
    sync::{
        OnceLock,
        atomic::{AtomicU8, Ordering},
    },
    thread::available_parallelism,
};

pub use flock_parallel::{
    all_core_pool, run_hetero_chunks, run_hetero_chunks_stateful, set_utility_qos,
};
use rayon::{ThreadPoolBuilder, current_num_threads};
#[cfg(target_os = "linux")]
use {std::collections::HashSet, std::fs::read_dir, std::fs::read_to_string};

use crate::field::F128;
pub mod aggregate;
pub mod bits;
pub mod challenger;
pub mod circuit;
pub mod element_r1cs;
pub mod field;
pub mod genus95_curve_code;
pub mod large_cache;
pub mod lincheck;
pub mod matrix_fold;
pub mod memstat;
pub mod merkle;
pub mod once;
pub mod ntt;
pub mod pcs;
pub mod product_gkr;
pub mod proof;
pub mod r1cs;
pub mod schedule;
pub mod scratch;
pub mod setup_prof;
pub mod suboptimal;
pub mod test_rng;
pub mod transcript_record;
pub mod union;
pub mod verifier;
pub mod zerocheck;
pub mod zk;

/// Configure rayon's global thread pool to use only performance cores on
/// Apple silicon (excluding efficiency cores), unless the E-cluster is at
/// least as large as the P-cluster.
///
/// On M-series chips the 2 efficiency cores run at ~30-40% of perf-core
/// speed and become stragglers in compute-bound parallel work — the
/// work-stealing scheduler keeps assigning them tasks that hold up the perf
/// cores at synchronization barriers. Empirically, 8 threads beats 10 by
/// ~10-20% on `pcs::commit` and similar parallel-NTT workloads.
///
/// The exception is a chip whose E-cluster is at least as large as its
/// P-cluster: there the P-only pool leaves most of the machine idle, and
/// the pool takes every core. Measured on M4 (4P+6E) at the m=32 BLAKE3
/// prove (128-bit), all ten cores against the four P-cores plus the
/// all-core hops: 457 → 415 ms. Only the M4 was measured. The rule also
/// gives every core to the other chips with `E ≥ P`: the base M1–M3
/// (4P+4E) and the iPhone A-series (A17 Pro and A18 Pro: 2P+4E). The mobile
/// crate does not depend on this choice: it sizes its pools itself through
/// [`flock_parallel::init_all_core_pool`].
///
/// An all-core global pool leaves [`all_core_pool`] no wider than the
/// caller's pool, which changes two things:
/// - the all-core hops (lincheck, zerocheck, the PCS combine and the NTT's
///   deep pass) check `all_core > current` and stay on the global pool,
///   which already spans every core;
/// - the PCS commit finds no spare cores, so its E-core hashing split
///   (SME2 leaf hashing on the E-cluster while the P-cores transform) turns
///   off. The commit runs its deep NTT pass on all cores with two
///   utility-QoS hashing helpers on top. For the commit phase alone (`ntt +
///   leaves`, BLAKE3 2^18, M4), the split measured 135 ms and this setup
///   141 ms; the whole prove still gains, as above.
///
/// Call this **once** at program startup, before any other parallel flock
/// code runs (rayon's global pool is set on first use; if it's already
/// created, this call is a no-op).
///
/// Respects `RAYON_NUM_THREADS` — if that env var is set, this function
/// does nothing (so explicit user configuration always wins).
///
/// Returns the number of threads the pool was configured with, or `None`
/// if no change was made (either because the env var was set or because
/// rayon was already initialized).
pub fn init_perf_thread_pool() -> Option<usize> {
    if var("RAYON_NUM_THREADS").is_ok() {
        return None;
    }
    let (p, e) = (perf_core_count(), efficiency_core_count());
    let n = if e >= p { p + e } else { p };
    match ThreadPoolBuilder::new()
        .num_threads(n)
        .stack_size(PROVER_STACK_BYTES)
        .build_global()
    {
        Ok(()) => Some(n),
        Err(_) => None, // pool already built
    }
}

/// Stack size of the prover's rayon workers: 8 MiB instead of rayon's
/// default 2 MiB. The prover's kernels carry large SIMD frames (bitslice
/// planes, encode/product scratch, unreduced accumulators), and rayon
/// work-stealing NESTS such frames on one stack — marginal under LTO,
/// sporadic overflow. Virtual reservation only; pages commit on touch.
pub const PROVER_STACK_BYTES: usize = 8 << 20;

/// Build rayon's global pool with [`PROVER_STACK_BYTES`] worker stacks and
/// rayon's own thread count: `RAYON_NUM_THREADS` when it holds a positive
/// integer, otherwise one thread per logical CPU. The thread count is the
/// one rayon's lazily built default pool would have, so only the stack size
/// (and the worker names, `flock-worker-<i>`) change; unlike
/// [`init_perf_thread_pool`], this also acts when `RAYON_NUM_THREADS` is
/// set. The secondary pools ([`flock_parallel::all_core_pool`]) and the
/// `FLOCK_*` switches are untouched.
///
/// Call it first thing in `main`, before any parallel code. Returns the
/// number of worker threads, or `None` if the global pool already existed.
pub fn init_prover_thread_pool() -> Option<usize> {
    ThreadPoolBuilder::new()
        .stack_size(PROVER_STACK_BYTES)
        .thread_name(|i| format!("flock-worker-{i}"))
        .build_global()
        .ok()
        .map(|()| current_num_threads())
}

/// Allocate a `Vec<T>` of length `n` whose contents are NOT zero-initialized.
/// Caller MUST write every slot before reading it.
///
/// Used to skip the eager zero-init of large ping-pong buffers in hot prover
/// paths (PCS open, Round-2 fold, NTT scratch, lincheck packing). At m=29 the
/// zero-fill of a fresh 128 MB `vec![T::default(); n]` runs sequentially on
/// the main thread (~22 ms), which caps the parallel speedup of those phases.
///
/// `T: Copy` ensures `T` has no Drop impl, so the leaked uninitialized
/// elements are a no-op on drop.
///
/// # Safety contract
///
/// Reading uninitialized memory is UB per Rust's memory model regardless of
/// whether all bit patterns are valid for `T`. Caller must ensure every slot
/// is written before any read.
// `uninit_vec` flags exactly this pattern; here it is the deliberate purpose of
// the function (the safety contract above is what makes it sound).
#[allow(clippy::uninit_vec)]
pub(crate) fn alloc_uninit_vec<T: Copy>(n: usize) -> Vec<T> {
    let mut v: Vec<T> = Vec::with_capacity(n);
    advise_huge_pages(v.as_mut_ptr() as *mut u8, n * size_of::<T>());
    // SAFETY:
    // - capacity == n was just allocated, so set_len(n) is in bounds.
    // - T: Copy implies !Drop, so leaking uninit elements is a no-op.
    // - Caller upholds write-before-read.
    unsafe {
        v.set_len(n);
    }
    v
}

const LOW_MEMORY_UNSET: u8 = u8::MAX;
static LOW_MEMORY_OVERRIDE: AtomicU8 = AtomicU8::new(LOW_MEMORY_UNSET);

/// Reentrant process-wide mutex serializing tests that override global policy
/// flags or manipulate process-global scratch pools. Reentrant on the holding
/// thread so nested `with_*` scopes compose without deadlocking.
static GLOBAL_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

std::thread_local! {
    static GLOBAL_TEST_LOCK_DEPTH: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

pub(crate) struct GlobalTestLockGuard {
    _guard: Option<std::sync::MutexGuard<'static, ()>>,
}

impl Drop for GlobalTestLockGuard {
    fn drop(&mut self) {
        GLOBAL_TEST_LOCK_DEPTH.with(|d| d.set(d.get() - 1));
    }
}

pub(crate) fn acquire_global_test_lock() -> GlobalTestLockGuard {
    let depth = GLOBAL_TEST_LOCK_DEPTH.with(|d| {
        let cur = d.get();
        d.set(cur + 1);
        cur
    });
    let guard = if depth == 0 {
        Some(GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner()))
    } else {
        None
    };
    GlobalTestLockGuard { _guard: guard }
}

/// Low-memory level from `FLOCK_LOW_MEMORY` (0 when unset). The prover gives
/// up some speed for a smaller resident set; proofs are the same bytes at
/// every level (given the same randomness seed in zero-knowledge mode).
///
/// - 1: buffers are returned to the system as soon as their last reader is
///   done instead of being kept for reuse, and the union prover runs the
///   wiring argument after the Boolean checks (not beside them), releases
///   `A·z`, `B·z`, stripes and the padded witness at their earliest last-use
///   points, and rebuilds the compacted stack for the opening instead of
///   holding it from the commit on.
/// - 2: also replayable slots defer `A·z`, `B·z` and their stripes until after
///   the commit, and the codeword, Merkle tree and (in zero-knowledge mode)
///   mask-lane leaf tails are dropped after the commit and deterministically
///   recomputed for the opening.
/// - 3: also the padded `A·z` and `B·z` buffers of the union prover are
///   backed by small pages, so that only the pages holding live words become
///   resident.
pub fn low_memory_level() -> u8 {
    let over = LOW_MEMORY_OVERRIDE.load(Ordering::Relaxed);
    if over != LOW_MEMORY_UNSET {
        return over;
    }
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        var("FLOCK_LOW_MEMORY")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(0)
    })
}

/// Temporarily override [`low_memory_level`] for the duration of `f` (used by
/// differential tests checking byte-identical proofs across levels).
#[doc(hidden)]
pub fn with_low_memory_level<R>(level: u8, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            LOW_MEMORY_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = LOW_MEMORY_OVERRIDE.swap(level, Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

/// Whether the prover's sibling fork-joins (the Boolean and wiring branches,
/// the multipoint assist and the inner opening) run one after the other
/// (`FLOCK_SERIAL_JOINS=1`; off by default). A profiling aid: each branch
/// then runs alone on the whole pool, so its phase timers measure it without
/// the other branch's load. The branches write to separate transcripts, so
/// the proof bytes are the same either way.
pub fn serial_joins() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| var("FLOCK_SERIAL_JOINS").is_ok_and(|v| v.trim() == "1"))
}

/// Number of product-tree layers above layer 1 that the grand-product
/// provider build computes in the same cache-resident pass as layer 1
/// (`FLOCK_GKR_BUILD_FUSE`, default 3; `0` builds every upper layer in its
/// own pass over the layer below). The layers are the same values either
/// way; fusing saves re-reading layers `1..=levels` from memory.
pub fn gkr_build_fuse_levels() -> usize {
    static LEVELS: OnceLock<usize> = OnceLock::new();
    *LEVELS.get_or_init(|| {
        var("FLOCK_GKR_BUILD_FUSE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(3)
    })
}

/// A separate rayon pool of `FLOCK_WIRING_GKR_THREADS` workers (unset or `0`:
/// none) for the wiring product-GKR argument, which runs beside the Boolean
/// branch. The argument is bound by memory bandwidth, which a few cores
/// saturate on one memory domain; on its own pool it keeps that bandwidth
/// while the arithmetic-bound Boolean checks keep the main pool. The proof is
/// the same for every thread count.
pub fn wiring_gkr_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| side_pool("FLOCK_WIRING_GKR_THREADS", "flock-gkr", 0))
        .as_ref()
}

/// A separate rayon pool of `FLOCK_BOOLEAN_THREADS` workers (unset or `0`:
/// none, the default) for the Boolean branch (zerocheck and lincheck) of the
/// union prove, which runs beside the wiring branch on the main pool. On one
/// pool, a worker that waits for its part of one branch runs stolen tasks of
/// the other, so each branch stalls behind the other's long tasks; on two
/// pools the operating system interleaves them. A time/memory trade-off,
/// hence opt-in: on one EPYC 9755 CCD at 16 threads, 8 workers save 31 ms on
/// the 12.5 MP crop and 180 ms on the 2x downscale, but the two branches
/// then hold their buffers at the same time and the crop's peak resident set
/// grows from 6.1 to 7.7 GB. The proof is the same for every thread count.
pub fn boolean_branch_pool() -> Option<&'static rayon::ThreadPool> {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| side_pool("FLOCK_BOOLEAN_THREADS", "flock-bool", 0))
        .as_ref()
}

fn side_pool(env: &str, name: &'static str, default: usize) -> Option<rayon::ThreadPool> {
    let n: usize = var(env)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default);
    (n > 0)
        .then(|| {
            ThreadPoolBuilder::new()
                .num_threads(n)
                .thread_name(move |i| format!("{name}-{i}"))
                .build()
                .ok()
        })
        .flatten()
}

/// `dst.copy_from_slice(src)` with non-temporal (cache-bypassing) stores for
/// large ranges. For a destination that is not read again while it could
/// still be in cache (a range far larger than the last-level cache), these
/// stores skip the read-for-ownership of every written line: on one EPYC
/// 9755 CCD a copy runs at 31 GB/s instead of 19.5 GB/s. Ends with a store
/// fence, so the words are ordered before any later synchronization.
pub fn copy_nontemporal(dst: &mut [F128], src: &[F128]) {
    assert_eq!(dst.len(), src.len(), "copy_nontemporal: length mismatch");
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if dst.len() >= NONTEMPORAL_MIN_WORDS {
        // SAFETY: equal lengths checked above; the helper stays inside both.
        unsafe { nt::copy(dst, src) };
        return;
    }
    dst.copy_from_slice(src);
}

/// Fill `dst` with zeros, with non-temporal stores for large ranges (see
/// [`copy_nontemporal`]).
pub fn zero_nontemporal(dst: &mut [F128]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if dst.len() >= NONTEMPORAL_MIN_WORDS {
        // SAFETY: the helper writes inside `dst` only.
        unsafe { nt::zero(dst) };
        return;
    }
    dst.fill(F128::ZERO);
}

/// Below this many words the regular (cached) stores are used.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
const NONTEMPORAL_MIN_WORDS: usize = 1 << 12;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod nt {
    use core::arch::x86_64::{
        __m256i, _mm_sfence, _mm256_loadu_si256, _mm256_setzero_si256, _mm256_stream_si256,
    };

    use crate::field::F128;

    /// Words before the first 32-byte-aligned word of `p` (0 or 1).
    #[inline]
    fn head(p: *const F128, len: usize) -> usize {
        (((p as usize).wrapping_neg() / 16) % 2).min(len)
    }

    /// # Safety
    /// `dst.len() == src.len()`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn copy(dst: &mut [F128], src: &[F128]) {
        let h = head(dst.as_ptr(), dst.len());
        dst[..h].copy_from_slice(&src[..h]);
        let (d, s) = (&mut dst[h..], &src[h..]);
        let pairs = d.len() / 2;
        let dp = d.as_mut_ptr() as *mut __m256i;
        let sp = s.as_ptr() as *const __m256i;
        // SAFETY: `dp` is 32-byte aligned (the head was peeled) and both
        // pointers stay inside the slices for `pairs` 32-byte steps.
        unsafe {
            for i in 0..pairs {
                _mm256_stream_si256(dp.add(i), _mm256_loadu_si256(sp.add(i)));
            }
            _mm_sfence();
        }
        d[2 * pairs..].copy_from_slice(&s[2 * pairs..]);
    }

    /// # Safety
    /// None beyond the slice bounds (kept `unsafe` for the target feature).
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn zero(dst: &mut [F128]) {
        let h = head(dst.as_ptr(), dst.len());
        dst[..h].fill(F128::ZERO);
        let d = &mut dst[h..];
        let pairs = d.len() / 2;
        let dp = d.as_mut_ptr() as *mut __m256i;
        // SAFETY: as in `copy`.
        unsafe {
            let z = _mm256_setzero_si256();
            for i in 0..pairs {
                _mm256_stream_si256(dp.add(i), z);
            }
            _mm_sfence();
        }
        d[2 * pairs..].fill(F128::ZERO);
    }
}

/// Whether any low-memory level is on ([`low_memory_level`]).
pub fn low_memory() -> bool {
    low_memory_level() >= 1
}

/// Transparent-huge-page policy from `FLOCK_HUGEPAGES` (default [`HugePagePolicy::Dense`]).
///
/// - [`HugePagePolicy::Dense`] (unset, empty, `"auto"`, `"dense"`): large prover
///   allocations receive `MADV_HUGEPAGE`, while sparse column-major regions of
///   fresh union witness buffers (`counts[t] * 2 < 2^nu`, plus sparse free
///   subcubes) receive `MADV_NOHUGEPAGE` before first touch so untouched dummy
///   rows do not fault whole 2 MiB huge pages.
/// - [`HugePagePolicy::Always`] (`"1"`, `"always"`, `"all"`, `"true"`): restores
///   uniform `MADV_HUGEPAGE` across all large allocations without per-slot
///   small-page overrides.
/// - [`HugePagePolicy::Off`] (`"0"`, `"off"`, `"never"`, `"false"`): advises
///   `MADV_NOHUGEPAGE` on allocations `>= 2 MiB` so 4 KiB pages are used even
///   when the host kernel's transparent huge pages are in `always` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum HugePagePolicy {
    Off = 0,
    Dense = 1,
    Always = 2,
}

pub(crate) fn parse_huge_page_policy(val: Option<&str>) -> HugePagePolicy {
    match val.map(str::trim) {
        Some(v)
            if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("never")
                || v.eq_ignore_ascii_case("false") =>
        {
            HugePagePolicy::Off
        }
        Some(v)
            if v.eq_ignore_ascii_case("1")
                || v.eq_ignore_ascii_case("always")
                || v.eq_ignore_ascii_case("all")
                || v.eq_ignore_ascii_case("true") =>
        {
            HugePagePolicy::Always
        }
        _ => HugePagePolicy::Dense,
    }
}

const HUGEPAGES_UNSET: u8 = u8::MAX;
static HUGEPAGES_OVERRIDE: AtomicU8 = AtomicU8::new(HUGEPAGES_UNSET);

/// Active transparent-huge-page policy from `FLOCK_HUGEPAGES`.
pub fn huge_page_policy() -> HugePagePolicy {
    match HUGEPAGES_OVERRIDE.load(Ordering::Relaxed) {
        0 => return HugePagePolicy::Off,
        1 => return HugePagePolicy::Dense,
        2 => return HugePagePolicy::Always,
        _ => {}
    }
    static POLICY: OnceLock<HugePagePolicy> = OnceLock::new();
    *POLICY.get_or_init(|| parse_huge_page_policy(var("FLOCK_HUGEPAGES").ok().as_deref()))
}

/// Temporarily override [`huge_page_policy`] for the duration of `f` (used by
/// differential tests checking page-advice policies within one process).
#[doc(hidden)]
pub fn with_huge_page_policy<R>(policy: HugePagePolicy, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            HUGEPAGES_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = HUGEPAGES_OVERRIDE.swap(policy as u8, Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

const FUSE_UNSET: u8 = u8::MAX;
static GKR_FUSE_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether this build multiplies `F128` slices with the 512-bit carry-less
/// multiplier (AVX-512 with VPCLMULQDQ); other builds multiply one element
/// at a time. Techniques that trade memory traffic for recomputed products
/// default on only here.
const WIDE_CLMUL: bool = cfg!(all(
    target_arch = "x86_64",
    target_feature = "avx512f",
    target_feature = "vpclmulqdq"
));

/// [`parse_fuse_flag`] for a switch whose unset default is [`WIDE_CLMUL`]:
/// unset follows the build, `0`/`off`/`false` disable, anything else enables.
fn parse_wide_clmul_flag(val: Option<&str>) -> bool {
    val.map_or(WIDE_CLMUL, |v| parse_fuse_flag(Some(v)))
}

fn parse_fuse_flag(val: Option<&str>) -> bool {
    !matches!(
        val.map(str::trim),
        Some(v)
            if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("off")
                || v.eq_ignore_ascii_case("false")
    )
}

/// Whether dual product-GKR virtual leaves and fused fold-plus-message rounds
/// are enabled (`FLOCK_GKR_FUSE`, enabled by default; `FLOCK_GKR_FUSE=0`
/// restores the unfused materialized-leaves path).
pub fn gkr_fuse_enabled() -> bool {
    match GKR_FUSE_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_GKR_FUSE").ok().as_deref()))
}

/// Temporarily override [`gkr_fuse_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_gkr_fuse<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            GKR_FUSE_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = GKR_FUSE_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static BUS_FUSE_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether dual bit-bus hoisted witness extraction, nibble-bucketed bit-bank
/// accumulation, and fused grand-product / leaf / column rounds are enabled
/// (`FLOCK_BUS_FUSE`, enabled by default; `FLOCK_BUS_FUSE=0` restores the old
/// path).
pub fn bus_fuse_enabled() -> bool {
    match BUS_FUSE_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_BUS_FUSE").ok().as_deref()))
}

/// Temporarily override [`bus_fuse_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_bus_fuse<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            BUS_FUSE_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = BUS_FUSE_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static WITGEN_OPT_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether witness-generation page-fault optimizations (dense-stripe huge-page
/// advice, off-critical-path parallel pre-faulting, and immediate OS unmap
/// release of single-use witness/commit buffers) are enabled
/// (`FLOCK_WITGEN_OPT`, enabled by default; `FLOCK_WITGEN_OPT=0` restores the
/// old behaviour).
pub fn witgen_opt_enabled() -> bool {
    match WITGEN_OPT_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_WITGEN_OPT").ok().as_deref()))
}

/// Temporarily override [`witgen_opt_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_witgen_opt<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            WITGEN_OPT_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = WITGEN_OPT_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static ZK_COMMIT_PIPE_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether pipelined zero-knowledge masked commitment (parallel uninit mask
/// tails, fused extension fill, and inline cache-hot salted leaf + parent
/// hashing during the deep NTT pass) is enabled (`FLOCK_ZK_COMMIT_PIPE`,
/// enabled by default; `FLOCK_ZK_COMMIT_PIPE=0` restores the staged commit).
pub fn zk_commit_pipe_enabled() -> bool {
    match ZK_COMMIT_PIPE_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_ZK_COMMIT_PIPE").ok().as_deref()))
}

/// Temporarily override [`zk_commit_pipe_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_zk_commit_pipe<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            ZK_COMMIT_PIPE_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = ZK_COMMIT_PIPE_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static KEEP_WITNESS_POOL: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether large per-prove witness, stripe, and codeword buffers should be kept
/// in the process scratch pool across repeated proves (`--repeat > 1` or
/// `FLOCK_KEEP_POOL=1`) rather than released back to the OS immediately after
/// their last reader finishes.
pub fn keep_witness_pool() -> bool {
    match KEEP_WITNESS_POOL.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENV_KEEP: OnceLock<bool> = OnceLock::new();
    *ENV_KEEP.get_or_init(|| {
        matches!(
            var("FLOCK_KEEP_POOL").ok().as_deref().map(str::trim),
            Some(v)
                if v.eq_ignore_ascii_case("1")
                    || v.eq_ignore_ascii_case("true")
                    || v.eq_ignore_ascii_case("on")
        )
    })
}

/// Explicitly configure cross-prove witness pool retention (e.g. when a CLI
/// runs `--repeat N` with `N > 1`, unless overridden by `FLOCK_KEEP_POOL`).
pub fn set_keep_witness_pool(keep: bool) {
    if var("FLOCK_KEEP_POOL").is_err() {
        KEEP_WITNESS_POOL.store(u8::from(keep), Ordering::Relaxed);
    }
}

/// Temporarily override [`keep_witness_pool`] for the duration of `f`.
#[doc(hidden)]
pub fn with_keep_witness_pool<R>(keep: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            KEEP_WITNESS_POOL.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = KEEP_WITNESS_POOL.swap(u8::from(keep), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static TRUNCATE_LANES_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether lane-major union commitments size the compacted dense stack `q` and
/// merged weight `W` to the `t` used lanes (`t · 2^log_dim` words) rather than
/// the full `2^(dense_m − 7)` power-of-two capacity (`FLOCK_TRUNCATE_LANES`,
/// enabled by default; `FLOCK_TRUNCATE_LANES=0` restores the padded stack).
pub fn truncate_lanes_enabled() -> bool {
    match TRUNCATE_LANES_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_TRUNCATE_LANES").ok().as_deref()))
}

/// Temporarily override [`truncate_lanes_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_truncate_lanes<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            TRUNCATE_LANES_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = TRUNCATE_LANES_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static STREAM_COMMIT_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

fn parse_optional_bool_flag(val: Option<&str>) -> Option<bool> {
    let s = val?.trim();
    if s.is_empty() {
        return None;
    }
    if s.eq_ignore_ascii_case("1")
        || s.eq_ignore_ascii_case("true")
        || s.eq_ignore_ascii_case("on")
        || s.eq_ignore_ascii_case("yes")
        || s.eq_ignore_ascii_case("always")
    {
        Some(true)
    } else if s.eq_ignore_ascii_case("0")
        || s.eq_ignore_ascii_case("false")
        || s.eq_ignore_ascii_case("off")
        || s.eq_ignore_ascii_case("no")
        || s.eq_ignore_ascii_case("never")
    {
        Some(false)
    } else {
        None
    }
}

/// Whether single-chunk BLAKE3 lane-major commitments avoid retaining the full
/// `n · t` codeword (and `n · 3` zero-knowledge leaf tails) in RAM and
/// recompute queried level-0 rows at opening time:
/// - off by default at `FLOCK_LOW_MEMORY=0`;
/// - on by default at `FLOCK_LOW_MEMORY >= 1`;
/// - `FLOCK_STREAM_COMMIT=1` / `FLOCK_STREAM_COMMIT=0` overrides either way.
pub fn stream_commit_enabled() -> bool {
    match STREAM_COMMIT_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENV_FLAG: OnceLock<Option<bool>> = OnceLock::new();
    let explicit =
        *ENV_FLAG.get_or_init(|| parse_optional_bool_flag(var("FLOCK_STREAM_COMMIT").ok().as_deref()));
    explicit.unwrap_or_else(low_memory)
}

/// Temporarily override [`stream_commit_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_stream_commit<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            STREAM_COMMIT_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = STREAM_COMMIT_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static BUS_STREAM_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether the dual zero-knowledge bit bus streams grand-product leaves on the
/// fly from single-pass extracted `(sel, terms)` tables without allocating
/// `4 × 2^mu` `ProductLeaves` buffers (`FLOCK_BUS_STREAM`, enabled by default;
/// `FLOCK_BUS_STREAM=0` materializes `ProductLeaves` from the extracted tables).
pub fn bus_stream_enabled() -> bool {
    match BUS_STREAM_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_BUS_STREAM").ok().as_deref()))
}

/// Temporarily override [`bus_stream_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_bus_stream<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            BUS_STREAM_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = BUS_STREAM_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static BUS_CLEAR_EXTRACT_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether the clear (single-fingerprint) bit bus extracts each side's
/// selector bitmap and challenge-independent tuple coordinates once, with the
/// same column-streamed extractor as the dual zero-knowledge bus, and builds
/// its grand-product leaves and leaf-layer tables from them
/// (`FLOCK_BUS_CLEAR_EXTRACT`, enabled by default; `FLOCK_BUS_CLEAR_EXTRACT=0`
/// restores the per-row port evaluators). Takes effect only where the dual bus
/// extracts too: under [`bus_fuse_enabled`] and at low-memory level 0. Proofs
/// are the same bytes either way.
pub fn bus_clear_extract_enabled() -> bool {
    match BUS_CLEAR_EXTRACT_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_BUS_CLEAR_EXTRACT").ok().as_deref()))
}

/// Temporarily override [`bus_clear_extract_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_bus_clear_extract<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            BUS_CLEAR_EXTRACT_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = BUS_CLEAR_EXTRACT_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

/// Bytes per pass of the bit bus's column bit-bank byte bucketing
/// (`FLOCK_BUS_BANK_BYTES` = 4, 8 or 16, default 8; `0` restores nibble
/// bucketing). The bank is the same either way.
pub fn bus_bank_bytes() -> usize {
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| match var("FLOCK_BUS_BANK_BYTES").ok().as_deref().map(str::trim) {
        Some("0") => 0,
        Some("4") => 4,
        Some("16") => 16,
        _ => 8,
    })
}

/// Whether the bit bus's dense width-1 leaf fill multiplies 64-row words
/// with many selected rows by the vector multiplier, setting the unselected
/// rows to 1 afterwards (`FLOCK_BUS_LEAF_VEC`; by default enabled only in
/// builds with the 512-bit carry-less multiplier; `FLOCK_BUS_LEAF_VEC=0`
/// multiplies only the selected rows, one by one, `=1` forces the vector
/// fill). The leaves are the same either way.
pub fn bus_leaf_vec_enabled() -> bool {
    match BUS_LEAF_VEC_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_wide_clmul_flag(var("FLOCK_BUS_LEAF_VEC").ok().as_deref()))
}

static BUS_LEAF_VEC_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Temporarily override [`bus_leaf_vec_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_bus_leaf_vec<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            BUS_LEAF_VEC_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = BUS_LEAF_VEC_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

/// Whether the bit bus's leaf-layer round-0 message skips selector words and
/// pairs whose selector bits are all clear (`FLOCK_BUS_MSG_SKIP`, enabled by
/// default; `FLOCK_BUS_MSG_SKIP=0` visits every pair). The message is the
/// same either way.
pub fn bus_msg_skip_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_BUS_MSG_SKIP").ok().as_deref()))
}

static BUS_P_INPLACE_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether the bit bus maps its extracted width-1 tuple coordinates to the
/// leaf layer's combined fingerprint table in place, keeping the table compact
/// (live prefixes back to back) instead of writing it into a fresh group-grid
/// buffer (`FLOCK_BUS_P_INPLACE`, enabled by default; `FLOCK_BUS_P_INPLACE=0`
/// restores the grid buffer). Proofs are the same bytes either way.
pub fn bus_p_inplace_enabled() -> bool {
    match BUS_P_INPLACE_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_BUS_P_INPLACE").ok().as_deref()))
}

/// Temporarily override [`bus_p_inplace_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_bus_p_inplace<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            BUS_P_INPLACE_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = BUS_P_INPLACE_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static BUS_VROUND1_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether a streamed layer of the dual grand product (leaves or a virtual
/// first product layer) skips storing its round-0 fold
/// (`FLOCK_BUS_VROUND1`; by default enabled only in builds with the 512-bit
/// carry-less multiplier, as the extra fold is recomputed; `=0` stores the
/// fold, `=1` forces the streamed form): one streamed pass folds each tile
/// in cache for the round-1 message, a second folds it twice and stores
/// only the quarter-height result with the round-2 message. Proofs are the
/// same bytes either way.
pub fn bus_vround1_enabled() -> bool {
    match BUS_VROUND1_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_wide_clmul_flag(var("FLOCK_BUS_VROUND1").ok().as_deref()))
}

/// Temporarily override [`bus_vround1_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_bus_vround1<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            BUS_VROUND1_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = BUS_VROUND1_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static BUS_VLAYER1_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether the streamed dual grand product keeps its first product layer
/// virtual (`FLOCK_BUS_VLAYER1`; by default enabled only in builds with the
/// 512-bit carry-less multiplier, as the layer's products are recomputed in
/// each pass; `=0` stores the layer, `=1` forces the virtual form): the tree
/// build forms layer 1 in cache only, on the way to the layers above it, and
/// the layer's sum-check streams it from the leaf provider (two leaf tiles
/// and one product per entry) instead of reading a stored copy. Proofs are
/// the same bytes either way.
pub fn bus_vlayer1_enabled() -> bool {
    match BUS_VLAYER1_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_wide_clmul_flag(var("FLOCK_BUS_VLAYER1").ok().as_deref()))
}

/// Temporarily override [`bus_vlayer1_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_bus_vlayer1<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            BUS_VLAYER1_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = BUS_VLAYER1_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

/// Whether Boolean-circuit XOR supports of 3 to 8 operands are combined by
/// successive two-way merges (`FLOCK_SUPPORT_MERGE`, enabled by default;
/// `FLOCK_SUPPORT_MERGE=0` restores sorting the concatenated operands). Both
/// give the same canonical sorted support.
pub fn support_merge_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_SUPPORT_MERGE").ok().as_deref()))
}

/// Whether two-way merges of Boolean-circuit XOR supports run without
/// data-dependent branches (`FLOCK_MERGE_BRANCHLESS`, enabled by default;
/// `FLOCK_MERGE_BRANCHLESS=0` restores the branching merge). Both give the
/// same sorted support.
pub fn merge_branchless_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_MERGE_BRANCHLESS").ok().as_deref()))
}

static CSC_PAR_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether large CSC transposes of gate matrices split their rows across the
/// pool (`FLOCK_CSC_PAR`, enabled by default; `FLOCK_CSC_PAR=0` restores the
/// serial transpose). Both produce the same arrays.
pub fn csc_par_enabled() -> bool {
    match CSC_PAR_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_CSC_PAR").ok().as_deref()))
}

/// Temporarily override [`csc_par_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_csc_par<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            CSC_PAR_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = CSC_PAR_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static BUS_CSE_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether bit-bus tuple extraction reuses shared linear sub-forms across
/// sibling ports of the same registry slot and evaluates contiguous monomial
/// bit-slices via register shifts (`FLOCK_BUS_CSE`, enabled by default;
/// `FLOCK_BUS_CSE=0` restores independent per-port byte-LUT extraction).
pub fn bus_cse_enabled() -> bool {
    match BUS_CSE_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_BUS_CSE").ok().as_deref()))
}

/// Temporarily override [`bus_cse_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_bus_cse<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            BUS_CSE_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = BUS_CSE_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static BUS_SEL_FIRST_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether bit-bus tuple extraction reads selector bitmaps first and evaluates
/// tuple word columns only on selected (`sel == 1`) rows for stateless ports
/// whose measured selection density is below `1/3`, falling back to dense tile
/// evaluation on denser or stateful CSE ports. It saves memory at a small time
/// cost, so it is off at `FLOCK_LOW_MEMORY=0` and on at `FLOCK_LOW_MEMORY>=1`;
/// `FLOCK_BUS_SEL_FIRST=1` or `=0` overrides either way.
pub fn bus_sel_first_enabled() -> bool {
    match BUS_SEL_FIRST_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENV_FLAG: OnceLock<Option<bool>> = OnceLock::new();
    let explicit =
        *ENV_FLAG.get_or_init(|| parse_optional_bool_flag(var("FLOCK_BUS_SEL_FIRST").ok().as_deref()));
    explicit.unwrap_or_else(low_memory)
}

/// Temporarily override [`bus_sel_first_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_bus_sel_first<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            BUS_SEL_FIRST_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = BUS_SEL_FIRST_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static VERIFIER_SPARSE_LC_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether verifier-only circuit setup skips building `CscCircuit` transposes
/// and folds each gate's base matrices directly in row-major order
/// (`FLOCK_VERIFIER_SPARSE_LC`, enabled by default; `FLOCK_VERIFIER_SPARSE_LC=0`
/// restores building CSC transposes during verifier setup).
pub fn verifier_sparse_lc_enabled() -> bool {
    match VERIFIER_SPARSE_LC_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_VERIFIER_SPARSE_LC").ok().as_deref()))
}

/// Temporarily override [`verifier_sparse_lc_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_verifier_sparse_lc<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            VERIFIER_SPARSE_LC_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = VERIFIER_SPARSE_LC_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static FAST_DIGEST_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether `Circuit::digest` uses BLAKE3's rayon-parallel `update_rayon` and
/// single-threaded `absorb_matrix` reuses one 64 KiB buffer instead of
/// allocating a `Vec<u8>` per 512 rows (`FLOCK_FAST_DIGEST`, enabled by
/// default; `FLOCK_FAST_DIGEST=0` restores the old path).
pub fn fast_digest_enabled() -> bool {
    match FAST_DIGEST_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_FAST_DIGEST").ok().as_deref()))
}

/// Temporarily override [`fast_digest_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_fast_digest<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            FAST_DIGEST_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = FAST_DIGEST_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static FLAT_WIRES_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether `ShapeBuilder::finish` stores canonical wire classes in a flat CSR
/// `(offsets, cells)` buffer instead of per-class `Vec<Vec<usize>>` and avoids
/// per-call `Vec<Wire>` allocations in gate emission (`FLOCK_FLAT_WIRES`,
/// enabled by default; `FLOCK_FLAT_WIRES=0` restores the old path).
pub fn flat_wires_enabled() -> bool {
    match FLAT_WIRES_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_FLAT_WIRES").ok().as_deref()))
}

/// Temporarily override [`flat_wires_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_flat_wires<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            FLAT_WIRES_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = FLAT_WIRES_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static RETARGET_SHARE_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether `BooleanGate::retarget_input_word_bits` shares the base gate's
/// `SparseBinaryMatrix` and `CscCircuit` storage via a lightweight `ColRemap`
/// descriptor instead of deep-cloning full matrices and re-transposing CSC
/// (`FLOCK_RETARGET_SHARE`, enabled by default; `FLOCK_RETARGET_SHARE=0`
/// restores deep-cloning full matrices and building fresh CSC transposes).
pub fn retarget_share_enabled() -> bool {
    match RETARGET_SHARE_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_RETARGET_SHARE").ok().as_deref()))
}

/// Temporarily override [`retarget_share_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_retarget_share<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            RETARGET_SHARE_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = RETARGET_SHARE_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static DROP_Q_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether the union prover releases the compacted witness stack `q_owned`
/// between commitment and opening at low-memory level 0 and rebuilds it before
/// the opening (`FLOCK_DROP_Q`, enabled by default; `FLOCK_DROP_Q=0` keeps
/// `q_owned` resident across the fork-join at low-memory level 0).
pub fn drop_q_enabled() -> bool {
    match DROP_Q_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_fuse_flag(var("FLOCK_DROP_Q").ok().as_deref()))
}

/// Temporarily override [`drop_q_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_drop_q<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            DROP_Q_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = DROP_Q_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static DENSE_TAIL_SMALL_PAGES_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether fresh union witness buffers under [`HugePagePolicy::Dense`] also
/// advise `MADV_NOHUGEPAGE` on unused dummy tails and unused trailing columns
/// of densely filled slots (`FLOCK_DENSE_TAIL_SMALL_PAGES`, enabled by default;
/// `FLOCK_DENSE_TAIL_SMALL_PAGES=0` advises small pages only on sparse slots
/// below 50% fill).
pub fn dense_tail_small_pages_enabled() -> bool {
    match DENSE_TAIL_SMALL_PAGES_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_fuse_flag(var("FLOCK_DENSE_TAIL_SMALL_PAGES").ok().as_deref())
    })
}

/// Temporarily override [`dense_tail_small_pages_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_dense_tail_small_pages<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            DENSE_TAIL_SMALL_PAGES_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = DENSE_TAIL_SMALL_PAGES_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static WIPE_ONCE_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether zero-knowledge scratch give-backs defer their wipes until the
/// enclosing [`scratch::ZkScratchGuard`] exits, wiping all retained secret
/// buffers once in parallel on prove exit or panic (on by default;
/// `FLOCK_WIPE_ONCE=0` turns it off). Non-retained or evicted large buffers
/// discard interior pages immediately via `MADV_DONTNEED` so peak RSS does
/// not grow.
pub fn wipe_once_enabled() -> bool {
    match WIPE_ONCE_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            var("FLOCK_WIPE_ONCE").ok().as_deref().map(str::trim),
            Some(v)
                if v.eq_ignore_ascii_case("0")
                    || v.eq_ignore_ascii_case("false")
                    || v.eq_ignore_ascii_case("off")
        )
    })
}

/// Temporarily override [`wipe_once_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_wipe_once<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            WIPE_ONCE_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = WIPE_ONCE_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static SHA_CSC_TEMPLATE_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether SHA-256 block R1CS setup builds its [`lincheck::CscCircuit`]
/// directly in column form from the symbolic bitset walk and shares the
/// photo-independent template once per process (on by default;
/// `FLOCK_SHA_CSC_TEMPLATE=0` turns it off).
pub fn sha_csc_template_enabled() -> bool {
    match SHA_CSC_TEMPLATE_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            var("FLOCK_SHA_CSC_TEMPLATE").ok().as_deref().map(str::trim),
            Some(v)
                if v.eq_ignore_ascii_case("0")
                    || v.eq_ignore_ascii_case("false")
                    || v.eq_ignore_ascii_case("off")
        )
    })
}

/// Temporarily override [`sha_csc_template_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_sha_csc_template<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            SHA_CSC_TEMPLATE_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = SHA_CSC_TEMPLATE_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

static PREFAULT_STRIPES_OVERRIDE: AtomicU8 = AtomicU8::new(FUSE_UNSET);

/// Whether lincheck stripes and large witness buffers are prefaulted in
/// parallel across rayon workers (one volatile zero-byte touch per 4 KiB page,
/// or per 2 MiB huge page on `MADV_HUGEPAGE`-advised dense ranges) in the
/// phase that allocates them, including off the prove critical path in
/// [`union::UnionInstance::prefault_witness_buffers`]
/// (on by default; `FLOCK_PREFAULT_STRIPES=0` turns it off).
pub fn prefault_stripes_enabled() -> bool {
    match PREFAULT_STRIPES_OVERRIDE.load(Ordering::Relaxed) {
        0 => return false,
        1 => return true,
        _ => {}
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !matches!(
            var("FLOCK_PREFAULT_STRIPES").ok().as_deref().map(str::trim),
            Some(v)
                if v.eq_ignore_ascii_case("0")
                    || v.eq_ignore_ascii_case("false")
                    || v.eq_ignore_ascii_case("off")
        )
    })
}

/// Temporarily override [`prefault_stripes_enabled`] for the duration of `f`.
#[doc(hidden)]
pub fn with_prefault_stripes<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _serial = acquire_global_test_lock();
    struct Guard(u8);
    impl Drop for Guard {
        fn drop(&mut self) {
            PREFAULT_STRIPES_OVERRIDE.store(self.0, Ordering::Relaxed);
        }
    }
    let prev = PREFAULT_STRIPES_OVERRIDE.swap(u8::from(enabled), Ordering::Relaxed);
    let _guard = Guard(prev);
    f()
}

/// Whether detailed bit-bus extraction and per-layer grand-product operation/byte
/// counters (`FLOCK_BUS_PROF`, auto-enabled by `EDIT_PROF` / `CROP_PROF`) are active.
/// Cached once at first query so disabled runs incur zero overhead.
#[inline]
pub(crate) fn bus_prof_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        var("FLOCK_BUS_PROF")
            .ok()
            .is_some_and(|v| !v.trim().is_empty() && v.trim() != "0")
    })
}

/// Whether fine-grained setup phase timers are enabled (`EDIT_PROF`,
/// `FLOCK_SETUP_TRACE`, or `VERBATIM_SETUP_TRACE` set to a non-empty value
/// other than `"0"`).
#[inline]
pub fn setup_trace_enabled() -> bool {
    let non_zero = |k: &str| {
        var(k)
            .ok()
            .is_some_and(|v| !v.trim().is_empty() && v.trim() != "0")
    };
    non_zero("EDIT_PROF") || non_zero("FLOCK_SETUP_TRACE") || non_zero("VERBATIM_SETUP_TRACE")
}

/// Process-wide cumulative CPU time in nanoseconds across all threads on Linux
/// (`CLOCK_PROCESS_CPUTIME_ID`), used by opt-in profiler counters to report
/// busy-thread counts per sub-phase without opening `/proc` files.
#[inline]
pub(crate) fn process_cpu_ns() -> Option<u64> {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        #[repr(C)]
        struct Timespec {
            tv_sec: i64,
            tv_nsec: i64,
        }
        const CLOCK_PROCESS_CPUTIME_ID: i32 = 2;
        unsafe extern "C" {
            fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
        }
        let mut ts = Timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a valid writable `timespec` buffer.
        let rc = unsafe { clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &mut ts) };
        if rc == 0 && ts.tv_sec >= 0 && ts.tv_nsec >= 0 {
            Some((ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64))
        } else {
            None
        }
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        None
    }
}

/// Ask the kernel NOT to back an allocation with transparent huge pages
/// (Linux): for a large buffer of which only scattered parts are written,
/// huge pages make whole 2 MB ranges resident for a few live words. Must be
/// called before the buffer is touched; a hint, failure is ignored. A no-op
/// on macOS and other systems without transparent huge pages, where every
/// allocation already uses base pages.
#[allow(unused_variables)]
pub(crate) fn advise_small_pages(ptr: *mut u8, bytes: usize) {
    #[cfg(target_os = "linux")]
    {
        const PAGE: usize = 4096;
        const MADV_NOHUGEPAGE: i32 = 15;
        unsafe extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        let start = (ptr as usize).next_multiple_of(PAGE);
        let end = (ptr as usize + bytes) & !(PAGE - 1);
        if end > start {
            // SAFETY: `[start, end)` lies inside the live allocation and is
            // page-aligned; MADV_NOHUGEPAGE changes no contents or mappings.
            unsafe {
                madvise(start as *mut core::ffi::c_void, end - start, MADV_NOHUGEPAGE);
            }
        }
    }
}

/// Ask the kernel to back a large, not-yet-touched allocation with
/// transparent huge pages (Linux, `madvise` mode). The prover's buffers are
/// hundreds of megabytes and are swept linearly by many threads; with 4 KB
/// pages every sweep also walks the page tables. Only the 2 MB-aligned
/// interior is advised, the call is a hint, and failure is ignored.
/// `FLOCK_HUGEPAGES=0` disables it; `FLOCK_HUGEPAGES=1` keeps it across sparse
/// union slots as well (see [`HugePagePolicy`]). A no-op on macOS and other
/// systems without a transparent-huge-page `madvise` hint; proofs do not
/// depend on page backing.
#[allow(unused_variables)]
pub(crate) fn advise_huge_pages(ptr: *mut u8, bytes: usize) {
    #[cfg(target_os = "linux")]
    {
        const HUGE: usize = 2 << 20;
        const MADV_HUGEPAGE: i32 = 14;
        unsafe extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        if bytes < HUGE {
            return;
        }
        if huge_page_policy() == HugePagePolicy::Off {
            advise_small_pages(ptr, bytes);
            return;
        }
        if bytes < 4 * HUGE {
            return;
        }
        let start = (ptr as usize).next_multiple_of(HUGE);
        let end = (ptr as usize + bytes) & !(HUGE - 1);
        if end > start {
            // SAFETY: `[start, end)` lies inside the live allocation and is
            // page-aligned; MADV_HUGEPAGE changes no contents or mappings.
            unsafe {
                madvise(start as *mut core::ffi::c_void, end - start, MADV_HUGEPAGE);
            }
        }
    }
}

/// Advise `MADV_HUGEPAGE` on the 2 MiB-aligned interior of a dense allocation
/// of at least 2 MiB (when [`huge_page_policy`] is not [`HugePagePolicy::Off`]).
#[allow(unused_variables)]
pub(crate) fn advise_huge_pages_dense(ptr: *mut u8, bytes: usize) {
    #[cfg(target_os = "linux")]
    {
        const HUGE: usize = 2 << 20;
        const MADV_HUGEPAGE: i32 = 14;
        unsafe extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        if bytes < HUGE {
            return;
        }
        if huge_page_policy() == HugePagePolicy::Off {
            advise_small_pages(ptr, bytes);
            return;
        }
        let start = (ptr as usize).next_multiple_of(HUGE);
        let end = (ptr as usize + bytes) & !(HUGE - 1);
        if end > start {
            // SAFETY: `[start, end)` lies inside the live allocation and is
            // 2 MiB-aligned; MADV_HUGEPAGE changes no contents or mappings.
            unsafe {
                madvise(start as *mut core::ffi::c_void, end - start, MADV_HUGEPAGE);
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn thp_active_for_madvise() -> bool {
    if huge_page_policy() == HugePagePolicy::Off {
        return false;
    }
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
            .ok()
            .is_some_and(|s| s.contains("[always]") || s.contains("[madvise]"))
    })
}

#[cfg(not(target_os = "linux"))]
fn thp_active_for_madvise() -> bool {
    false
}

/// Parallel page-touch prefault of `[ptr, ptr + bytes)` writing a single
/// volatile zero byte per page: 2 MiB stride across the aligned interior when
/// `huge_pages_advised` and transparent huge pages are active, and base-page
/// (4 KiB) stride otherwise. Preserves zero contents on freshly zeroed
/// allocations without full-buffer memset traffic.
///
/// # Safety
/// `[ptr, ptr + bytes)` must lie inside one live allocation that no other
/// thread accesses during the call.
pub(crate) unsafe fn prefault_range_zero(ptr: *mut u8, bytes: usize, huge_pages_advised: bool) {
    use rayon::prelude::{IntoParallelIterator, ParallelIterator};

    if bytes == 0 {
        return;
    }
    let base = ptr as usize;
    let end = base + bytes;
    let page = memstat::page_bytes().max(4096);
    const HUGE: usize = 2 << 20;

    let touch_stride = |lo: usize, hi: usize, stride: usize| {
        if lo >= hi {
            return;
        }
        let first_aligned = lo.next_multiple_of(stride);
        if lo < first_aligned {
            // SAFETY: `lo < hi <= end`, inside the caller's live allocation.
            unsafe { core::ptr::write_volatile(lo as *mut u8, 0u8) };
        }
        if first_aligned >= hi {
            return;
        }
        let count = (hi - first_aligned).div_ceil(stride);
        let threads = current_num_threads();
        if count >= 64 && threads > 1 {
            let chunk = (count / (threads * 4)).max(16);
            let n_chunks = count.div_ceil(chunk);
            (0..n_chunks).into_par_iter().for_each(|ci| {
                let i0 = ci * chunk;
                let i1 = (i0 + chunk).min(count);
                for i in i0..i1 {
                    let addr = first_aligned + i * stride;
                    // SAFETY: `first_aligned <= addr < hi <= end`.
                    unsafe { core::ptr::write_volatile(addr as *mut u8, 0u8) };
                }
            });
        } else {
            for i in 0..count {
                let addr = first_aligned + i * stride;
                // SAFETY: `first_aligned <= addr < hi <= end`.
                unsafe { core::ptr::write_volatile(addr as *mut u8, 0u8) };
            }
        }
    };

    if huge_pages_advised && thp_active_for_madvise() && bytes >= HUGE {
        let h_start = base.next_multiple_of(HUGE).min(end);
        let h_end = (end & !(HUGE - 1)).max(h_start);
        touch_stride(base, h_start, page);
        touch_stride(h_start, h_end, HUGE);
        touch_stride(h_end, end, page);
    } else {
        touch_stride(base, end, page);
    }
}

/// Compatibility shim — same as `alloc_uninit_vec::<F128>(n)`.
pub(crate) fn alloc_uninit_f128_vec(n: usize) -> Vec<F128> {
    alloc_uninit_vec::<F128>(n)
}

/// At/above this round width (in summed elements) a sumcheck round uses the full
/// thread pool; below it, [`sumcheck_round_min_len`] caps the fan-out.
pub(crate) const SUMCHECK_PAR_THRESHOLD: usize = 1 << 12;

/// Width-aware parallel fan-out for a sumcheck round: the number of rayon jobs
/// (≈ engaged threads) worth using for a round of `pairs` elements. Per-job
/// dispatch/join overhead is roughly constant (≈ one round's-worth of work, on
/// the order of 128 elements) while useful work is linear in `pairs`, so the
/// round time `pairs/T + c·T` is minimised at `T ≈ √(pairs/128)`. Clamped to the
/// pool size; `1` means "not worth parallelising". Empirically tuned on an
/// 8-P-core M-series; the √-shape is machine-independent, only the constant
/// shifts, so it degrades gracefully.
pub(crate) fn round_fanout(pairs: usize) -> usize {
    (pairs / 128).isqrt().clamp(1, current_num_threads())
}

/// Rayon `with_min_len` value for parallelising a sumcheck round of `pairs`
/// elements over `n_blocks` jobs, or `None` to run serial. Wide rounds keep the
/// full split (`min_len = 1`, the biggest rounds where dispatch is negligible);
/// mid rounds cap the job count to [`round_fanout`] so they don't pay full 8-way
/// overhead on too little work; rounds the fan-out deems too small run serial.
pub(crate) fn sumcheck_round_min_len(pairs: usize, n_blocks: usize) -> Option<usize> {
    if pairs >= SUMCHECK_PAR_THRESHOLD {
        Some(1)
    } else {
        match round_fanout(pairs) {
            0 | 1 => None,
            t => Some(n_blocks.div_ceil(t)),
        }
    }
}

/// At/above this fold width a fold uses the full thread pool; below it,
/// [`fold_min_len`] caps the fan-out.
///
/// Overridable via `FLOCK_FOLD_GATE` for tuning. On an M4 Max with ten
/// performance cores, the full split ran 3.2× faster at 2^17 outputs. The capped
/// fan-out branch below the gate *loses* to serial — 1.3× slower at 2^15
/// outputs, 3× slower at 2^13. Lowering the gate hands those widths the
/// full split instead of the cap.
pub(crate) const FOLD_PAR_THRESHOLD_DEFAULT: usize = 1 << 16;

pub(crate) fn fold_par_threshold() -> usize {
    static GATE: OnceLock<usize> = OnceLock::new();
    *GATE.get_or_init(|| {
        var("FLOCK_FOLD_GATE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(FOLD_PAR_THRESHOLD_DEFAULT)
    })
}

/// Rayon `with_min_len` value for the fold/bind step over `half` outputs, or
/// `None` to run serial. Folds at or above [`fold_par_threshold`] take the full
/// split; narrower ones run serial by default, or cap the job count via the
/// √-rule when [`fold_sqrt_rule`] is on. The fold is a lighter, more
/// bandwidth-bound kernel than a round message (~2 muls + 1 write per output vs
/// ~10 muls/pair), so for a given width it saturates at fewer threads — hence
/// the √-rule constant of ~1024 (`T ≈ √(half/1024)`) against 128 for rounds.
pub(crate) fn fold_min_len(half: usize) -> Option<usize> {
    if half >= fold_par_threshold() {
        Some(1)
    } else if fold_sqrt_rule() {
        match (half / 1024).isqrt().clamp(1, current_num_threads()) {
            0 | 1 => None,
            t => Some(half.div_ceil(t)),
        }
    } else {
        None
    }
}

/// Whether sub-gate folds use the capped √-rule fan-out (`FLOCK_FOLD_RULE=sqrt`)
/// rather than running serial.
///
/// Serial is the default because capped work was slower for `product_gkr`.
/// Serial execution reduced the fold phase from about 5.0 ms to 4.6 ms at
/// μ=20 on an M4 Max. The option remains available for machine-specific tuning.
pub(crate) fn fold_sqrt_rule() -> bool {
    static RULE: OnceLock<bool> = OnceLock::new();
    *RULE.get_or_init(|| var("FLOCK_FOLD_RULE").is_ok_and(|v| v == "sqrt"))
}

/// Types whose all-zero bit pattern is a valid, initialized value.
///
/// # Safety
///
/// Implement only for plain-old-data types with no invalid bit patterns and
/// no padding-sensitive invariants: no references, no `NonZero`, no enums
/// whose discriminant 0 is unassigned. [`alloc_zeroed_vec`] hands out
/// OS-zeroed memory as `Vec<T>` on the strength of this marker.
pub unsafe trait Zeroable: Copy {}
// SAFETY: primitive integers and F128 (a transparent pair of u64 limbs; zero
// is the field's additive identity) are all-zero-valid, and an array of
// all-zero-valid values is all-zero-valid.
unsafe impl Zeroable for u8 {}
unsafe impl Zeroable for u16 {}
unsafe impl Zeroable for u32 {}
unsafe impl Zeroable for u64 {}
unsafe impl Zeroable for usize {}
unsafe impl Zeroable for F128 {}
// SAFETY: a pair of F128 limbs; all-zero is the field's additive identity.
unsafe impl Zeroable for crate::field::F256 {}
unsafe impl<T: Zeroable, const N: usize> Zeroable for [T; N] {}

/// A length-`n` all-zero vector from `alloc_zeroed` — LAZY zero pages from
/// the OS for large allocations, so untouched regions cost nothing.
/// (`vec![T::ZERO; n]` does NOT get this for custom structs: the zero-value
/// specialization only fires for built-in types, so it eagerly memsets.)
/// `pub`: capacity-sized, mostly-dead buffers (a circuit's element slot
/// witnesses at 2^nu rows for a few hundred live) want the lazy pages too.
pub fn alloc_zeroed_vec<T: Zeroable>(n: usize) -> Vec<T> {
    if n == 0 {
        return Vec::new();
    }
    let layout = Layout::array::<T>(n).expect("allocation size overflows");
    // SAFETY:
    // - `alloc_zeroed` returns `n * size_of::<T>()` zeroed bytes with the
    //   layout's alignment (or null, handled below).
    // - T: Copy (no Drop), and `T: Zeroable` certifies the all-zero bit
    //   pattern is a valid T.
    unsafe {
        let ptr = alloc_zeroed(layout) as *mut T;
        if ptr.is_null() {
            handle_alloc_error(layout);
        }
        advise_huge_pages(ptr as *mut u8, layout.size());
        Vec::from_raw_parts(ptr, n, n)
    }
}

/// Cached [`perf_core_count`]. The uncached version may spawn `sysctl`; this
/// memoizes it so hot paths can cheaply ask "is the current rayon pool the
/// homogeneous P-core pool?" (i.e. `current_num_threads() <= this`).
#[cfg(all(test, target_vendor = "apple", target_arch = "aarch64"))]
mod apple_core_detect_tests {
    use super::{efficiency_core_count, perf_core_count};
    use std::thread::available_parallelism;

    /// On Apple silicon the P- and E-clusters partition the logical CPUs,
    /// and the counts are read in-process (no `sysctl` tool spawned).
    #[test]
    fn perf_plus_efficiency_cores_is_the_logical_count() {
        let p = perf_core_count();
        let e = efficiency_core_count();
        assert!(p > 0, "at least one performance core");
        assert_eq!(
            p + e,
            available_parallelism().map(|n| n.get()).unwrap_or(0),
            "P {p} + E {e} partition the logical CPUs"
        );
    }
}

pub(crate) fn perf_core_count_cached() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(perf_core_count)
}

/// Best-effort count of **physical** performance cores used to size the
/// prover's thread pool. The hot phases are CLMUL-heavy and/or
/// memory-bandwidth-bound; SMT siblings share the core's execution ports and
/// add no DRAM bandwidth, so running 2 threads per physical core only adds
/// contention (on a 32C/64T Threadripper the prove is ~16% faster at 32 threads
/// than 64). On Apple platforms, reads `hw.perflevel0.physicalcpu` (= P-core
/// count on Apple silicon, = physical CPU count on Intel). On Linux,
/// `available_parallelism()` counts SMT siblings, so derive physical cores
/// from `/sys` topology and clamp that host-wide count to the process's
/// affinity/cgroup availability. Elsewhere, falls back to
/// `available_parallelism()`.
fn perf_core_count() -> usize {
    #[cfg(target_vendor = "apple")]
    {
        if let Some(n) = apple_sysctl_usize(c"hw.perflevel0.physicalcpu")
            && n > 0
        {
            return n;
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(n) = linux_physical_cores()
            && n > 0
        {
            let available = available_parallelism().map(|n| n.get()).unwrap_or(1);
            return n.min(available);
        }
    }
    available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Count distinct physical cores via `/sys` topology: one entry per unique
/// `(physical_package_id, core_id)` over the online `cpuN` directories. Returns
/// `None` if the topology can't be read (caller falls back to logical count).
#[cfg(target_os = "linux")]
fn linux_physical_cores() -> Option<usize> {
    let mut cores: HashSet<(String, String)> = HashSet::new();
    for entry in read_dir("/sys/devices/system/cpu").ok()? {
        let Ok(entry) = entry else {
            continue;
        };
        let path = entry.path();
        let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let Some(rest) = name.strip_prefix("cpu") else {
            continue;
        };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            continue; // skip "cpufreq", "cpuidle", etc.
        }
        let topo = path.join("topology");
        let core_id = read_to_string(topo.join("core_id")).ok();
        let pkg = read_to_string(topo.join("physical_package_id")).ok();
        if let (Some(c), Some(p)) = (core_id, pkg) {
            cores.insert((p.trim().to_owned(), c.trim().to_owned()));
        }
    }
    (!cores.is_empty()).then_some(cores.len())
}

/// Best-effort count of efficiency cores. On Apple platforms, reads
/// `hw.perflevel1.physicalcpu` (= E-core count on Apple silicon; the key is
/// absent on Intel, yielding 0). Elsewhere, returns 0: heterogeneous-core
/// detection is only wired up for Apple silicon, and on homogeneous machines
/// the only extra threads the all-core pool could add are SMT siblings,
/// which were never validated to help (the global pool is deliberately
/// sized to physical cores — see [`init_perf_thread_pool`]).
pub(crate) fn efficiency_core_count() -> usize {
    #[cfg(target_vendor = "apple")]
    {
        if let Some(n) = apple_sysctl_usize(c"hw.perflevel1.physicalcpu") {
            return n;
        }
    }
    0
}

/// One integer `sysctl` key, read in-process. macOS AND iOS: the `sysctl`
/// command-line tool this used to shell out to does not exist inside an iOS
/// app sandbox (no process spawning), while the library call is available
/// on every Apple platform. Declared inline to avoid a libc dependency.
/// `None` when the key is absent (Intel Macs have no `hw.perflevel*`) or
/// not a plain integer.
#[cfg(target_vendor = "apple")]
fn apple_sysctl_usize(key: &std::ffi::CStr) -> Option<usize> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut value: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `value` is a writable 8-byte buffer and `len` tells the kernel
    // its size; the call writes at most `len` bytes and updates `len`.
    let rc = unsafe {
        sysctlbyname(
            key.as_ptr(),
            (&mut value as *mut u64).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    // The kernel reports these as 32-bit ints; a 4-byte write lands in the
    // low half of `value` on this little-endian target.
    match len {
        4 => Some((value & 0xffff_ffff) as usize),
        8 => Some(value as usize),
        _ => None,
    }
}

/// True when the E-cluster is large enough relative to the P-cluster for the
/// *marginal* all-core pool hops — lincheck's two prover passes and the PCS
/// combine — to pay: E ≥ P/2. Measured (m=30 production shapes): on 4P+4E
/// (M-series Air) those hops save 25–29%; on 10P+4E (M4 Max) the same hops
/// are a wash (combine) to a ~13% loss (lincheck partial fold) — the
/// E-cluster's shared L2 and lower clocks cost more than 4-extra-on-10 buys.
/// Merkle leaf hashing and the NTT deep pass gain on both topologies (E-core
/// SHA units / cache-resident compute scale with any extra core) and are NOT
/// gated on this predicate.
///
/// `FLOCK_ALLCORE=1` forces the gated hops onto the all-core pool regardless
/// of topology (for re-measurement on new machines; pair against the sites'
/// `*_PCORES_ONLY` switches for A/B).
pub(crate) fn ecore_rich_topology() -> bool {
    static B: OnceLock<bool> = OnceLock::new();
    *B.get_or_init(|| {
        var("FLOCK_ALLCORE").is_ok() || 2 * efficiency_core_count() >= perf_core_count_cached()
    })
}
