//! A page-retaining arena for large blocks in front of the system allocator
//! (macOS).
//!
//! The prover allocates and frees many buffers of tens to hundreds of MiB
//! per proof (layer tables, folds, scratch), each of a different size. The
//! macOS allocator returns a large freed block to the kernel, so the next
//! large buffer faults its pages in again: every first write to a 16 KiB
//! page is a zero-fill fault, and on 8 threads these faults cost about a
//! third of the prover's CPU time. [`LargeCache`] maps blocks of at least
//! [`MIN_BYTES`] itself (anonymous `mmap`) and keeps freed ones as resident
//! free ranges: a later request of any size up to a free range takes its
//! head (best fit), and the rest stays free; adjacent free ranges merge.
//! Pages handed out again are written without faults.
//!
//! * Only [`GlobalAlloc::alloc`] takes free ranges; their contents are
//!   unspecified, as for any fresh allocation. [`GlobalAlloc::alloc_zeroed`]
//!   always maps fresh zero pages (a sparse zeroed buffer must not be made
//!   resident by zeroing reused pages).
//! * The resident set stays close to the system allocator's: an allocation
//!   that no free range can serve first unmaps as many free bytes as it
//!   maps (`FLOCK_LARGE_CACHE_EVICT=0` keeps them), and the free bytes are
//!   capped (`FLOCK_LARGE_CACHE_MB`, default 4096; `0` turns the arena off,
//!   and every call then goes to the system allocator unchanged). Read
//!   once, at the first large allocation.
//! * Secret buffers are wiped by their owners before they are freed (see
//!   [`crate::zk::wipe`]), so a free range holds no secret.
//!
//! On other systems the type forwards every call to [`System`] unchanged.
//!
//! The allocator cannot allocate for its own bookkeeping, so the free list
//! is a fixed table behind a spin lock (large allocations are rare: a few
//! hundred per proof).

use std::alloc::{GlobalAlloc, Layout, System};

/// Smallest request the arena handles.
pub const MIN_BYTES: usize = 1 << 20;

/// The system allocator with a page-retaining arena for large blocks
/// (macOS).
pub struct LargeCache;

/// Counters of the arena: allocations served from free ranges (hits),
/// fresh mappings for plain allocations (misses), zeroed allocations
/// (always fresh), bytes unmapped, and the most free bytes ever held.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub hits: usize,
    pub hit_bytes: usize,
    pub misses: usize,
    pub miss_bytes: usize,
    pub zeroed: usize,
    pub zeroed_bytes: usize,
    pub unmapped_bytes: usize,
    pub max_free_bytes: usize,
}

#[cfg(target_os = "macos")]
mod imp {
    use super::Stats;
    use core::cell::UnsafeCell;
    use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

    pub(super) const PAGE: usize = 1 << 14;
    const SLOTS: usize = 1024;

    unsafe extern "C" {
        fn mmap(
            addr: *mut core::ffi::c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut core::ffi::c_void;
        fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
        fn getenv(name: *const core::ffi::c_char) -> *const core::ffi::c_char;
        fn atol(s: *const core::ffi::c_char) -> i64;
    }

    #[derive(Clone, Copy)]
    struct Range {
        addr: usize,
        len: usize,
    }

    struct Table {
        free: [Range; SLOTS],
        len: usize,
        bytes: usize,
        stats: Stats,
    }

    struct Shared {
        lock: AtomicBool,
        table: UnsafeCell<Table>,
    }

    // SAFETY: `table` is only accessed while `lock` is held.
    unsafe impl Sync for Shared {}

    static SHARED: Shared = Shared {
        lock: AtomicBool::new(false),
        table: UnsafeCell::new(Table {
            free: [Range { addr: 0, len: 0 }; SLOTS],
            len: 0,
            bytes: 0,
            stats: Stats {
                hits: 0,
                hit_bytes: 0,
                misses: 0,
                miss_bytes: 0,
                zeroed: 0,
                zeroed_bytes: 0,
                unmapped_bytes: 0,
                max_free_bytes: 0,
            },
        }),
    };

    /// 0: not read yet, 1: on, 2: off.
    static STATE: AtomicU8 = AtomicU8::new(0);
    static CAP: AtomicUsize = AtomicUsize::new(0);
    /// Whether a fresh mapping first unmaps as many free bytes.
    static EVICT_ON_MISS: AtomicBool = AtomicBool::new(true);

    fn with_table<R>(f: impl FnOnce(&mut Table) -> R) -> R {
        while SHARED
            .lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        // SAFETY: the lock is held.
        let r = f(unsafe { &mut *SHARED.table.get() });
        SHARED.lock.store(false, Ordering::Release);
        r
    }

    pub(super) fn enabled() -> bool {
        match STATE.load(Ordering::Relaxed) {
            1 => true,
            2 => false,
            _ => {
                // SAFETY: a NUL-terminated name; `getenv` and `atol` do not
                // allocate.
                let mb = unsafe {
                    let v = getenv(c"FLOCK_LARGE_CACHE_MB".as_ptr());
                    if v.is_null() { 4096 } else { atol(v).max(0) as usize }
                };
                CAP.store(mb << 20, Ordering::Relaxed);
                // SAFETY: as above.
                let keep = unsafe {
                    let v = getenv(c"FLOCK_LARGE_CACHE_EVICT".as_ptr());
                    !v.is_null() && atol(v) == 0
                };
                EVICT_ON_MISS.store(!keep, Ordering::Relaxed);
                // The first caller decides; a racing second caller reads the
                // same environment.
                let s = if mb > 0 { 1 } else { 2 };
                STATE.store(s, Ordering::Relaxed);
                s == 1
            }
        }
    }

    fn map(len: usize) -> *mut u8 {
        const PROT_RW: i32 = 0x1 | 0x2;
        const MAP_PRIVATE_ANON: i32 = 0x2 | 0x1000;
        // SAFETY: a fresh anonymous mapping chosen by the kernel.
        let p = unsafe { mmap(core::ptr::null_mut(), len, PROT_RW, MAP_PRIVATE_ANON, -1, 0) };
        if p as isize == -1 { core::ptr::null_mut() } else { p.cast() }
    }

    fn unmap(r: Range) {
        // SAFETY: the range was mapped by `map` and belongs to nobody.
        unsafe { munmap(r.addr as *mut core::ffi::c_void, r.len) };
    }

    /// Up to this many ranges are unmapped per call, outside the lock.
    const EVICT: usize = 16;

    /// Remove free ranges (largest first) worth at least `want` bytes, or
    /// until the free bytes are within the cap; returns them for unmapping.
    fn evict(t: &mut Table, want: usize, cap: usize, out: &mut [Range; EVICT]) -> usize {
        let mut n = 0;
        let mut got = 0;
        while n < EVICT && t.len > 0 && (got < want || t.bytes > cap) {
            let i = (0..t.len).max_by_key(|&i| t.free[i].len).expect("non-empty");
            let r = t.free[i];
            t.free[i] = t.free[t.len - 1];
            t.len -= 1;
            t.bytes -= r.len;
            t.stats.unmapped_bytes += r.len;
            got += r.len;
            out[n] = r;
            n += 1;
        }
        n
    }

    /// A block of `len` bytes (a multiple of `PAGE`), from a free range or
    /// freshly mapped.
    pub(super) fn alloc(len: usize, zeroed: bool) -> *mut u8 {
        let cap = CAP.load(Ordering::Relaxed);
        let mut out = [Range { addr: 0, len: 0 }; EVICT];
        let (hit, n) = with_table(|t| {
            if !zeroed {
                let best = (0..t.len)
                    .filter(|&i| t.free[i].len >= len)
                    .min_by_key(|&i| t.free[i].len);
                if let Some(i) = best {
                    let r = t.free[i];
                    if r.len == len {
                        t.free[i] = t.free[t.len - 1];
                        t.len -= 1;
                    } else {
                        t.free[i] = Range { addr: r.addr + len, len: r.len - len };
                    }
                    t.bytes -= len;
                    t.stats.hits += 1;
                    t.stats.hit_bytes += len;
                    return (r.addr as *mut u8, 0);
                }
                t.stats.misses += 1;
                t.stats.miss_bytes += len;
            } else {
                t.stats.zeroed += 1;
                t.stats.zeroed_bytes += len;
            }
            // A fresh mapping: give back as many free bytes first.
            let want = if EVICT_ON_MISS.load(Ordering::Relaxed) { len } else { 0 };
            (core::ptr::null_mut(), evict(t, want, cap, &mut out))
        });
        if !hit.is_null() {
            return hit;
        }
        for r in &out[..n] {
            unmap(*r);
        }
        map(len)
    }

    /// Return a block (or the tail of one) to the free ranges.
    pub(super) fn free(addr: usize, len: usize) {
        let cap = CAP.load(Ordering::Relaxed);
        let mut out = [Range { addr: 0, len: 0 }; EVICT];
        let mut rest = None;
        let n = with_table(|t| {
            let mut r = Range { addr, len };
            // Merge with free neighbours (two at most).
            let mut i = 0;
            while i < t.len {
                let e = t.free[i];
                if e.addr + e.len == r.addr || r.addr + r.len == e.addr {
                    r = Range { addr: e.addr.min(r.addr), len: e.len + r.len };
                    t.bytes -= e.len;
                    t.free[i] = t.free[t.len - 1];
                    t.len -= 1;
                } else {
                    i += 1;
                }
            }
            if t.len == SLOTS {
                rest = Some(r);
                t.stats.unmapped_bytes += r.len;
                return 0;
            }
            t.free[t.len] = r;
            t.len += 1;
            t.bytes += r.len;
            t.stats.max_free_bytes = t.stats.max_free_bytes.max(t.bytes);
            evict(t, 0, cap, &mut out)
        });
        if let Some(r) = rest {
            unmap(r);
        }
        for r in &out[..n] {
            unmap(*r);
        }
    }

    pub(super) fn stats() -> Stats {
        with_table(|t| t.stats)
    }
}

impl LargeCache {
    /// The counters (all zero where the arena is off or absent).
    pub fn stats() -> Stats {
        #[cfg(target_os = "macos")]
        {
            imp::stats()
        }
        #[cfg(not(target_os = "macos"))]
        {
            Stats::default()
        }
    }
}

/// The arena's block length for a layout it handles.
#[cfg(target_os = "macos")]
fn large(l: &Layout) -> Option<usize> {
    if l.size() < MIN_BYTES || l.align() > imp::PAGE || !imp::enabled() {
        return None;
    }
    Some(l.size().next_multiple_of(imp::PAGE))
}

// SAFETY (all methods): every block of a handled layout is mapped by the
// arena with the page-rounded length and returned to it with the same
// length; a free range is owned by the arena alone until `alloc` hands it
// out again.
unsafe impl GlobalAlloc for LargeCache {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        #[cfg(target_os = "macos")]
        if let Some(n) = large(&l) {
            return imp::alloc(n, false);
        }
        unsafe { System.alloc(l) }
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        #[cfg(target_os = "macos")]
        if let Some(n) = large(&l) {
            return imp::alloc(n, true);
        }
        unsafe { System.alloc_zeroed(l) }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        #[cfg(target_os = "macos")]
        if let Some(n) = large(&l) {
            imp::free(p as usize, n);
            return;
        }
        unsafe { System.dealloc(p, l) }
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        #[cfg(target_os = "macos")]
        {
            let Ok(nl) = Layout::from_size_align(new, l.align()) else {
                return core::ptr::null_mut();
            };
            match (large(&l), large(&nl)) {
                (None, None) => return unsafe { System.realloc(p, l, new) },
                // Shrinking within the arena: keep the head, free the tail.
                (Some(o), Some(n)) if n <= o => {
                    if n < o {
                        imp::free(p as usize + n, o - n);
                    }
                    return p;
                }
                _ => {
                    let q = unsafe { self.alloc(nl) };
                    if !q.is_null() {
                        // SAFETY: both blocks are live and at least
                        // `min(old, new)` bytes long; they do not overlap.
                        unsafe {
                            core::ptr::copy_nonoverlapping(p, q, l.size().min(new));
                            self.dealloc(p, l);
                        }
                    }
                    return q;
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        unsafe {
            System.realloc(p, l, new)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_reused_split_and_survive_realloc() {
        let a = LargeCache;
        let l = Layout::from_size_align(5 << 20, 64).unwrap();
        let small = Layout::from_size_align(3 << 20, 64).unwrap();
        // SAFETY: matching layouts on every call.
        unsafe {
            let p = a.alloc(l);
            assert!(!p.is_null());
            p.write_bytes(0xA5, l.size());
            a.dealloc(p, l);
            // Two smaller blocks out of the freed one (or fresh ones when
            // another test holds the free ranges); both usable.
            let q = a.alloc(small);
            let r = a.alloc(Layout::from_size_align(2 << 20, 64).unwrap());
            assert!(!q.is_null() && !r.is_null());
            q.write_bytes(1, small.size());
            r.write_bytes(2, 2 << 20);
            assert_eq!(q.read(), 1);
            a.dealloc(r, Layout::from_size_align(2 << 20, 64).unwrap());
            // Grow and shrink with the contents kept.
            let g = a.realloc(q, small, 9 << 20);
            assert_eq!((g.read(), g.add((3 << 20) - 1).read()), (1, 1));
            let l9 = Layout::from_size_align(9 << 20, 64).unwrap();
            let s = a.realloc(g, l9, 2 << 20);
            assert_eq!(s.read(), 1);
            let t = a.realloc(s, Layout::from_size_align(2 << 20, 64).unwrap(), 100);
            assert_eq!(t.read(), 1);
            a.dealloc(t, Layout::from_size_align(100, 64).unwrap());
            let z = a.alloc_zeroed(l);
            assert!(core::slice::from_raw_parts(z, l.size()).iter().all(|&b| b == 0));
            a.dealloc(z, l);
        }
    }
}
