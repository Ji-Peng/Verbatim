//! Overwriting secret buffers when they are released.
//!
//! The zero-knowledge prover holds values that must not outlive the proof:
//! the seed of its randomness, the mask-lane coefficients and leaf salts of
//! the level-0 commitment, the extension coefficients, the free-region
//! words, and the unmasked lane fold. They are overwritten with zeros when
//! released, through volatile stores (or, for long ranges on x86-64, a
//! string store in inline assembly) followed by a compiler fence, so the
//! writes cannot be removed as dead stores. A [`Vec`] is wiped over its
//! whole allocation (spare capacity included), since a shorter length may
//! hide stale words of an earlier, longer use. Within a large allocation
//! the pages that were never written are skipped: they hold no data and read
//! as zeros already, so the buffer reads as wiped everywhere afterwards
//! without the wipe making those pages resident.
//!
//! What this does and does not cover is listed in one place, the module
//! documentation of [`crate::zk::randomness`].

use core::{
    hint::black_box,
    ops::{Deref, DerefMut},
    ptr::write_volatile,
    sync::atomic::{Ordering, compiler_fence},
};

use rayon::prelude::{IntoParallelIterator, ParallelIterator};

use crate::field::{F128, F256};

/// Plain data whose all-zero byte string is a valid value: the element types
/// a buffer can be wiped as.
pub trait WipeWord: Copy + Send + Sync + 'static {
    /// The value every element reads as after a wipe. It must be the value
    /// whose bytes are all zero: the wipe writes zero bytes.
    const WIPED: Self;
}

impl WipeWord for u8 {
    const WIPED: Self = 0;
}

impl WipeWord for u64 {
    const WIPED: Self = 0;
}

impl WipeWord for F128 {
    const WIPED: Self = F128::ZERO;
}

impl WipeWord for F256 {
    const WIPED: Self = F256::ZERO;
}

impl<T: WipeWord, const N: usize> WipeWord for [T; N] {
    const WIPED: Self = [T::WIPED; N];
}

impl<A: WipeWord, B: WipeWord> WipeWord for (A, B) {
    const WIPED: Self = (A::WIPED, B::WIPED);
}

/// Buffers of at least this many bytes are wiped by several threads.
const PARALLEL_WIPE_BYTES: usize = 1 << 20;
/// Bytes per parallel task.
const WIPE_CHUNK_BYTES: usize = 1 << 18;
/// Buffers of at least this many bytes are wiped page by page, skipping the
/// pages the process never wrote (see [`touched`]). Linux only: other systems
/// have no `/proc/self/pagemap` and always store zeros over the whole range.
#[cfg(target_os = "linux")]
const TOUCHED_WIPE_BYTES: usize = 8 << 20;

/// Ranges of at least this many bytes are zeroed with the string-store
/// instruction where it exists.
#[cfg(target_arch = "x86_64")]
const STRING_STORE_BYTES: usize = 1 << 10;

/// Ranges of at least this many bytes are zeroed with non-temporal stores
/// where the vector extension exists (the head and tail below 32-byte
/// alignment take the shorter paths).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
const NONTEMPORAL_WIPE_BYTES: usize = 64 << 10;

/// Overwrite `len` bytes starting at `ptr` with zeros. Short ranges take
/// volatile stores (64 bytes on a 64-byte grid, single bytes at the two
/// ends). Long ranges on x86-64 take `rep stosb` in inline assembly: the
/// compiler cannot see through it, so it can no more drop it than a
/// volatile store, and for a range that exceeds the caches the processor
/// writes whole lines without first reading them.
///
/// # Safety
/// `ptr .. ptr + len` must lie inside one live allocation that no other
/// thread accesses during the call.
unsafe fn wipe_bytes(ptr: *mut u8, len: usize) {
    // Large ranges: non-temporal 32-byte stores in inline assembly over the
    // aligned body (the ends go through the paths below). They skip the
    // read-for-ownership of each line, which `rep stosb` does not on ranges
    // of this size: on one EPYC 9755 CCD 46 GB/s instead of 31 GB/s. The
    // closing store fence orders them before any later synchronization.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if len >= NONTEMPORAL_WIPE_BYTES {
        const STEP: usize = 128;
        let head = ptr.align_offset(32).min(len);
        let body = (len - head) / STEP * STEP;
        // SAFETY: the three ranges partition `ptr .. ptr + len` (caller
        // contract); the body starts 32-byte aligned and is a non-zero
        // multiple of 128 bytes, which the loop writes exactly; the loop
        // changes only its own registers and the flags.
        unsafe {
            wipe_bytes(ptr, head);
            if body > 0 {
                core::arch::asm!(
                    "vpxor {z}, {z}, {z}",
                    "2:",
                    "vmovntdq [{p}], {z}",
                    "vmovntdq [{p} + 32], {z}",
                    "vmovntdq [{p} + 64], {z}",
                    "vmovntdq [{p} + 96], {z}",
                    "add {p}, 128",
                    "sub {n}, 128",
                    "jnz 2b",
                    "sfence",
                    p = inout(reg) ptr.add(head) => _,
                    n = inout(reg) body => _,
                    z = out(ymm_reg) _,
                    options(nostack)
                );
            }
            wipe_bytes(ptr.add(head + body), len - head - body);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if len >= STRING_STORE_BYTES {
        // SAFETY: writes exactly `len` bytes at `ptr` (caller contract); the
        // direction flag is clear on entry by the calling convention, and
        // the instruction changes only `rcx` and `rdi`.
        unsafe {
            core::arch::asm!(
                "rep stosb",
                inout("rcx") len => _,
                inout("rdi") ptr => _,
                in("al") 0u8,
                options(nostack, preserves_flags)
            );
        }
        return;
    }
    const BLOCK: usize = 64;
    let head = ptr.align_offset(BLOCK).min(len);
    let blocks = (len - head) / BLOCK;
    // SAFETY (all three loops): the offsets stay below `len`; the block
    // pointer is 64-byte aligned by the choice of `head`.
    unsafe {
        for i in 0..head {
            write_volatile(ptr.add(i), 0);
        }
        let mid = ptr.add(head).cast::<[u64; BLOCK / 8]>();
        for i in 0..blocks {
            write_volatile(mid.add(i), [0; BLOCK / 8]);
        }
        for i in head + blocks * BLOCK..len {
            write_volatile(ptr.add(i), 0);
        }
    }
}

/// [`wipe_bytes`] on several threads for large ranges.
///
/// # Safety
/// As [`wipe_bytes`].
unsafe fn wipe_bytes_par(ptr: *mut u8, len: usize) {
    if len < PARALLEL_WIPE_BYTES {
        // SAFETY: the caller's contract.
        unsafe { wipe_bytes(ptr, len) };
        return;
    }
    let base = ptr as usize;
    (0..len.div_ceil(WIPE_CHUNK_BYTES))
        .into_par_iter()
        .for_each(|c| {
            let start = c * WIPE_CHUNK_BYTES;
            let n = WIPE_CHUNK_BYTES.min(len - start);
            // SAFETY: disjoint ranges per task, inside the allocation.
            unsafe { wipe_bytes((base + start) as *mut u8, n) };
        });
}

/// Which pages of an address range the process has ever written.
///
/// A large buffer is often allocated for a whole address space and written
/// only in part: the padded witness buffers hold a live prefix of each used
/// column, and a pooled buffer can be far larger than the request it serves.
/// A page of private anonymous memory that was never written has no frame:
/// it holds no data and reads as zeros. Writing zeros to it would only make
/// the kernel allocate and clear a frame. The wipe therefore skips exactly
/// those pages. A page that was written and then moved to swap is not
/// skipped: it is reported as swapped and wiped like a present one.
#[cfg(target_os = "linux")]
mod touched {
    use std::{fs::File, os::unix::fs::FileExt, sync::OnceLock};

    use rayon::prelude::{IntoParallelIterator, ParallelIterator};

    /// Pages per query (and per parallel task).
    const PAGES_PER_TASK: usize = 1 << 13;
    /// `/proc/self/pagemap`, bit 63: the page has a frame; bit 62: the page
    /// is in swap (or its entry is otherwise not empty).
    const HELD: u64 = 3 << 62;

    fn page_size() -> usize {
        static SIZE: OnceLock<usize> = OnceLock::new();
        *SIZE.get_or_init(|| {
            const SC_PAGESIZE: i32 = 30;
            unsafe extern "C" {
                fn sysconf(name: i32) -> i64;
            }
            // SAFETY: `sysconf` reads a system constant.
            let n = unsafe { sysconf(SC_PAGESIZE) };
            if n > 0 && (n as usize).is_power_of_two() {
                n as usize
            } else {
                0
            }
        })
    }

    fn pagemap() -> Option<&'static File> {
        static MAP: OnceLock<Option<File>> = OnceLock::new();
        MAP.get_or_init(|| File::open("/proc/self/pagemap").ok())
            .as_ref()
    }

    /// Call `wipe(start, len)` for byte ranges that together cover every
    /// page of `[addr, addr + len)` that holds data, on several threads.
    /// Returns `false`, having called nothing, when the page table cannot be
    /// read; the caller then wipes the whole range. A task whose query fails
    /// wipes its whole share.
    pub(super) fn for_each_held_range(
        addr: usize,
        len: usize,
        wipe: impl Fn(usize, usize) + Sync,
    ) -> bool {
        let page = page_size();
        let Some(map) = pagemap() else {
            return false;
        };
        if page == 0 || len == 0 {
            return false;
        }
        // A probe: the entry of the first page must be readable.
        let mut probe = [0u8; 8];
        if !matches!(map.read_at(&mut probe, (addr / page * 8) as u64), Ok(8)) {
            return false;
        }
        let end = addr + len;
        let first = addr / page;
        let pages = end.div_ceil(page) - first;
        (0..pages.div_ceil(PAGES_PER_TASK))
            .into_par_iter()
            .for_each(|task| {
                let p0 = first + task * PAGES_PER_TASK;
                let n = PAGES_PER_TASK.min(first + pages - p0);
                // Clamp a page range to the buffer and wipe it.
                let wipe_pages = |a: usize, b: usize| {
                    let (lo, hi) = ((a * page).max(addr), (b * page).min(end));
                    if lo < hi {
                        wipe(lo, hi - lo);
                    }
                };
                let mut raw = vec![0u8; 8 * n];
                let mut got = 0;
                while got < raw.len() {
                    match map.read_at(&mut raw[got..], (p0 * 8 + got) as u64) {
                        Ok(k) if k > 0 => got += k,
                        _ => break,
                    }
                }
                if got < raw.len() {
                    wipe_pages(p0, p0 + n);
                    return;
                }
                let held = |i: usize| {
                    let e = u64::from_ne_bytes(raw[8 * i..8 * i + 8].try_into().expect("8 bytes"));
                    e & HELD != 0
                };
                let mut i = 0;
                while i < n {
                    if !held(i) {
                        i += 1;
                        continue;
                    }
                    let run = i;
                    while i < n && held(i) {
                        i += 1;
                    }
                    wipe_pages(p0 + run, p0 + i);
                }
            });
        true
    }

    /// Count KiB of virtual pages in `[addr, addr + len)` that currently hold a
    /// physical frame or swap entry in `/proc/self/pagemap`, isolating per-buffer
    /// residency from allocations on concurrent threads (and from adjacent merged
    /// VMAs).
    #[cfg(test)]
    pub(super) fn held_kib_in_range(addr: usize, len: usize) -> Option<u64> {
        let page = page_size();
        let map = pagemap()?;
        if page == 0 {
            return None;
        }
        if len == 0 {
            return Some(0);
        }
        let end = addr + len;
        let first = addr / page;
        let pages = end.div_ceil(page) - first;
        let mut raw = vec![0u8; 8 * pages];
        let mut got = 0;
        while got < raw.len() {
            match map.read_at(&mut raw[got..], (first * 8 + got) as u64) {
                Ok(k) if k > 0 => got += k,
                _ => return None,
            }
        }
        let held_pages = raw
            .as_chunks::<8>()
            .0
            .iter()
            .filter(|c| u64::from_ne_bytes(**c) & HELD != 0)
            .count() as u64;
        Some(held_pages * (page as u64 / 1024))
    }
}

/// Overwrite `len` elements starting at `ptr` with [`WipeWord::WIPED`].
///
/// # Safety
/// `ptr .. ptr + len` must lie inside one live allocation of `T`s that no
/// other thread accesses during the call.
unsafe fn wipe_raw<T: WipeWord>(ptr: *mut T, len: usize) {
    // A zero-sized element holds nothing to wipe, and a `Vec` of them
    // reports a capacity of `usize::MAX`: walking it would never finish.
    if size_of::<T>() == 0 || len == 0 {
        return;
    }
    // Every element type's wiped value is the all-zero byte string (the
    // contract of [`WipeWord`]), so the wipe stores zero blocks and may skip
    // pages that hold no data.
    let (bytes, base) = (len * size_of::<T>(), ptr as usize);
    #[cfg(target_os = "linux")]
    let done = bytes >= TOUCHED_WIPE_BYTES
        && touched::for_each_held_range(base, bytes, |start, n| {
            // SAFETY: a sub-range of the allocation, disjoint per call.
            unsafe { wipe_bytes(start as *mut u8, n) }
        });
    // Without a page-residency query (macOS and other non-Linux systems) the
    // wipe stores zeros over every word of the range. The wipe guarantee is
    // the same: afterwards every byte of the range reads as zero; only the
    // shortcut that skips never-written pages is lost.
    #[cfg(not(target_os = "linux"))]
    let done = false;
    if !done {
        // SAFETY: the caller's contract.
        unsafe { wipe_bytes_par(base as *mut u8, bytes) };
    }
    compiler_fence(Ordering::SeqCst);
    black_box(ptr);
}

/// Overwrite every element of `s`.
pub fn wipe_slice<T: WipeWord>(s: &mut [T]) {
    // SAFETY: the exclusive borrow covers exactly `s.len()` elements.
    unsafe { wipe_raw(s.as_mut_ptr(), s.len()) }
}

/// Overwrite the whole allocation of `v`, its spare capacity included. The
/// length is unchanged; the elements read as [`WipeWord::WIPED`].
pub fn wipe_vec<T: WipeWord>(v: &mut Vec<T>) {
    // SAFETY: `as_mut_ptr .. + capacity` is the allocation (or a dangling
    // pointer with capacity 0, where nothing is written); writing a valid
    // `T` into spare capacity is allowed, and the exclusive borrow rules out
    // other accesses.
    unsafe { wipe_raw(v.as_mut_ptr(), v.capacity()) }
}

/// Zeroize and immediately release `v` to the allocator / OS without writing
/// zeros across interior physical pages on Linux and macOS: the page-aligned
/// interior is discarded (`MADV_DONTNEED` on Linux, a fresh `MAP_FIXED`
/// anonymous mapping on macOS), which replaces any future reads with zero
/// pages and frees the frames at once without memory write traffic, while
/// volatile stores wipe any sub-page head/tail fragments before `v` drops.
pub fn wipe_and_release_vec<T: WipeWord>(mut v: Vec<T>) {
    wipe_and_release_in_place(&mut v);
    drop(v);
}

pub(crate) fn wipe_and_release_in_place<T: WipeWord>(v: &mut Vec<T>) {
    let cap = v.capacity();
    if size_of::<T>() == 0 || cap == 0 {
        return;
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        let page = discard::page_size();
        let base = v.as_mut_ptr() as usize;
        let bytes = cap * size_of::<T>();
        let end = base + bytes;
        let p_start = base.next_multiple_of(page);
        let p_end = end & !(page - 1);
        // SAFETY: `[p_start, p_end)` is page-aligned and strictly inside
        // `v`'s exclusive allocation.
        if p_end > p_start && unsafe { discard::discard(p_start, p_end - p_start) } {
            // SAFETY: `[base, p_start)` and `[p_end, end)` are disjoint
            // sub-ranges inside `v`'s exclusive allocation.
            unsafe {
                if p_start > base {
                    wipe_bytes(base as *mut u8, p_start - base);
                }
                if end > p_end {
                    wipe_bytes(p_end as *mut u8, end - p_end);
                }
            }
            compiler_fence(Ordering::SeqCst);
            black_box(v.as_mut_ptr());
            return;
        }
    }
    // Elsewhere, or when the discard fails, every word of the allocation is
    // overwritten with zero stores before `v` is dropped, so the released
    // memory still holds no secret. `MADV_FREE` is not a substitute for the
    // discard: it lets the kernel reclaim pages lazily but does not
    // guarantee that their old contents are discarded.
    wipe_vec(v);
}

/// Dropping the frames of a page-aligned range of private anonymous memory
/// at once, so that the range reads as zeros afterwards without zero stores.
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod discard {
    /// Linux: `MADV_DONTNEED` frees the frames of private anonymous memory
    /// and later reads see fresh zero pages.
    #[cfg(target_os = "linux")]
    pub(super) fn page_size() -> usize {
        4096
    }

    /// # Safety
    /// `[start, start + len)` must be page-aligned and lie inside one live
    /// allocation of private anonymous memory that no other thread accesses.
    #[cfg(target_os = "linux")]
    pub(super) unsafe fn discard(start: usize, len: usize) -> bool {
        const MADV_DONTNEED: i32 = 4;
        unsafe extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        // SAFETY: the caller's contract.
        unsafe { madvise(start as *mut core::ffi::c_void, len, MADV_DONTNEED) == 0 }
    }

    /// macOS: the 16 KiB page of Apple silicon (queried once).
    #[cfg(target_os = "macos")]
    pub(super) fn page_size() -> usize {
        use std::sync::OnceLock;
        unsafe extern "C" {
            fn getpagesize() -> i32;
        }
        static PAGE: OnceLock<usize> = OnceLock::new();
        // SAFETY: `getpagesize` has no preconditions.
        *PAGE.get_or_init(|| unsafe { getpagesize() } as usize)
    }

    /// macOS: `MADV_DONTNEED` keeps the old contents there, so the range is
    /// replaced by a fresh anonymous mapping (`mmap` with `MAP_FIXED`): the
    /// kernel drops the old frames (and any compressed or swapped copies)
    /// and later reads see zero-fill pages. Unlike zero stores, this writes
    /// no memory and faults in no page that was never touched. The new
    /// mapping has the protections of heap memory (read and write), so the
    /// allocator can reuse or free the range as before. Opt-in
    /// (`FLOCK_MAC_DISCARD=1`): with it on, the multi-threaded verbatim-jpeg
    /// `zk::` test binary hung in 2 of 7 runs on Apple M4 Pro (all rayon
    /// workers idle, a join never completed; 0 of 9 with it off), which is
    /// not yet explained. Off, the wipe stores zeros.
    ///
    /// # Safety
    /// As the Linux version.
    #[cfg(target_os = "macos")]
    pub(super) unsafe fn discard(start: usize, len: usize) -> bool {
        use std::sync::OnceLock;
        const PROT_READ: i32 = 0x1;
        const PROT_WRITE: i32 = 0x2;
        const MAP_PRIVATE: i32 = 0x2;
        const MAP_FIXED: i32 = 0x10;
        const MAP_ANON: i32 = 0x1000;
        unsafe extern "C" {
            fn mmap(
                addr: *mut core::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut core::ffi::c_void;
        }
        static ON: OnceLock<bool> = OnceLock::new();
        if !*ON.get_or_init(|| {
            matches!(
                std::env::var("FLOCK_MAC_DISCARD").ok().as_deref().map(str::trim),
                Some("1" | "on" | "true")
            )
        }) {
            return false;
        }
        // SAFETY: the caller's contract: the range belongs to one exclusive
        // allocation, so replacing its pages affects no other data.
        let p = unsafe {
            mmap(
                start as *mut core::ffi::c_void,
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_FIXED | MAP_ANON,
                -1,
                0,
            )
        };
        p as usize == start
    }
}

/// A container that can be wiped in place.
pub trait Wipe {
    /// Overwrite the contents with zeros.
    fn wipe(&mut self);

    /// Wipe contents immediately before the container is dropped. Defaults to
    /// [`Self::wipe`]; heap-backed containers may discard interior OS pages
    /// when `FLOCK_WIPE_ONCE=1` is active.
    fn wipe_for_drop(&mut self) {
        self.wipe();
    }
}

impl<T: WipeWord> Wipe for Vec<T> {
    fn wipe(&mut self) {
        wipe_vec(self);
    }

    fn wipe_for_drop(&mut self) {
        if crate::wipe_once_enabled() {
            wipe_and_release_in_place(self);
        } else {
            wipe_vec(self);
        }
    }
}

impl<T: WipeWord> Wipe for [T] {
    fn wipe(&mut self) {
        wipe_slice(self);
    }
}

impl<T: WipeWord, const N: usize> Wipe for [T; N] {
    fn wipe(&mut self) {
        wipe_slice(self);
    }
}

/// A value that is wiped when it is dropped. Dereferences to the value; it
/// is neither `Clone` nor `Debug`-transparent, so a copy of the secret is
/// always explicit.
pub struct WipeOnDrop<T: Wipe>(T);

impl<T: Wipe> WipeOnDrop<T> {
    /// Take ownership of `value`; it is wiped when the wrapper drops.
    pub fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T: Wipe> Deref for WipeOnDrop<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Wipe> DerefMut for WipeOnDrop<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T: Wipe> Drop for WipeOnDrop<T> {
    fn drop(&mut self) {
        self.0.wipe_for_drop();
    }
}

impl<T: Wipe> core::fmt::Debug for WipeOnDrop<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("WipeOnDrop(<secret>)")
    }
}

#[cfg(test)]
mod tests {
    use super::{WipeOnDrop, wipe_slice, wipe_vec};
    use crate::field::{F128, F256};

    #[test]
    fn slices_and_whole_allocations_are_zeroed() {
        for n in [0usize, 1, 17, 1 << 17] {
            let mut v: Vec<F128> = (0..n as u64).map(|i| F128::new(i | 1, !i)).collect();
            v.reserve_exact(n + 9);
            let cap = v.capacity();
            // Stale words in the spare capacity, as a shorter reuse leaves them.
            v.resize(cap, F128::new(5, 5));
            v.truncate(n);
            wipe_vec(&mut v);
            assert_eq!(v.len(), n);
            // SAFETY: the whole capacity was written by `resize` and `wipe_vec`.
            unsafe { v.set_len(cap) };
            assert!(v.iter().all(|w| w.is_zero()), "n = {n}");
        }
        let mut s = vec![F256::ONE; 1 << 16];
        wipe_slice(&mut s[3..]);
        assert_eq!(s[..3], [F256::ONE; 3]);
        assert!(s[3..].iter().all(|&w| w == F256::ZERO));
        let mut b = [0xA5u8; 32];
        wipe_slice(&mut b);
        assert_eq!(b, [0u8; 32]);
    }

    /// A large allocation written in part: afterwards every word reads as
    /// zero, at every alignment of the range, and the wipe has not made the
    /// never-written pages resident.
    #[test]
    fn a_partly_written_large_buffer_is_wiped_without_touching_the_rest() {
        let n = 1usize << 23; // 128 MiB of address space
        let mut v: Vec<F128> = crate::alloc_zeroed_vec(n);
        let pattern = F128::new(0xA5A5_A5A5_A5A5_A5A5, 0x5A5A_5A5A_5A5A_5A5A);
        let written = [
            0..3usize,
            70_001..70_500,
            (1 << 22) + 5..(1 << 22) + 300_000,
            n - 2..n,
        ];
        for r in written.clone() {
            v[r].fill(pattern);
        }
        let resident_before = buffer_held_kib(&v);
        wipe_vec(&mut v);
        let resident_after = buffer_held_kib(&v);
        if let (Some(a), Some(b)) = (resident_before, resident_after) {
            // Only the ~4.7 MiB of written spans (plus THP rounding) may hold frames,
            // and `wipe_vec` must not fault any of the ~120 MiB never-written pages.
            assert!(a > 0, "written spans must hold frames before wipe");
            assert_eq!(
                b, a,
                "wipe_vec faulted untouched pages of v: {a} KiB -> {b} KiB"
            );
            assert!(
                b < (32 << 10),
                "buffer held {b} KiB out of 128 MiB"
            );
        }
        assert!(v.iter().all(|w| w.is_zero()), "every word reads as zero");
        // A sub-range that starts and ends inside pages.
        for r in written {
            v[r].fill(pattern);
        }
        wipe_slice(&mut v[1..n - 1]);
        assert_eq!((v[0], v[n - 1]), (pattern, pattern), "outside the slice");
        assert!(v[1..n - 1].iter().all(|w| w.is_zero()));
        // Small and oddly aligned ranges take the block stores too.
        for (off, len) in [(0usize, 1usize), (1, 3), (3, 4), (5, 9), (7, 64), (1, 1000)] {
            let mut s = vec![0xC3u8; 1100];
            wipe_slice(&mut s[off..off + len]);
            assert!(s[off..off + len].iter().all(|&b| b == 0));
            assert!(s[..off].iter().chain(&s[off + len..]).all(|&b| b == 0xC3));
        }
    }

    /// Physical/swap residency of `v`'s own virtual range in KiB (Linux),
    /// unaffected by allocations on concurrent test threads.
    fn buffer_held_kib<T>(v: &Vec<T>) -> Option<u64> {
        #[cfg(target_os = "linux")]
        {
            super::touched::held_kib_in_range(
                v.as_ptr() as usize,
                v.capacity() * core::mem::size_of::<T>(),
            )
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = v;
            None
        }
    }

    /// Resident or paged-out KiB of `v`'s range from `mincore` (macOS).
    fn released_held_kib<T>(v: &Vec<T>) -> Option<u64> {
        #[cfg(target_os = "linux")]
        {
            buffer_held_kib(v)
        }
        // macOS: `mincore` reports a page as resident (bit 0) or as paged
        // out to the compressor or swap (`MINCORE_PAGED_OUT`, 0x20).
        #[cfg(target_os = "macos")]
        {
            unsafe extern "C" {
                fn mincore(addr: *const core::ffi::c_void, len: usize, vec: *mut i8) -> i32;
            }
            let page = super::discard::page_size();
            let base = v.as_ptr() as usize;
            let start = base & !(page - 1);
            let end = (base + v.capacity() * core::mem::size_of::<T>()).next_multiple_of(page);
            let mut vec = vec![0i8; (end - start) / page];
            // SAFETY: the range covers mapped pages of `v`'s allocation; `vec`
            // has one byte per page.
            let rc = unsafe {
                mincore(start as *const core::ffi::c_void, end - start, vec.as_mut_ptr())
            };
            (rc == 0).then(|| {
                vec.iter().filter(|&&b| b as u8 & 0x21 != 0).count() as u64 * (page as u64 / 1024)
            })
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            let _ = v;
            None
        }
    }

    /// Zero-sized elements (a `[T; 0]`) have nothing to wipe; a `Vec` of
    /// them has capacity `usize::MAX`, and the wipe must return at once
    /// instead of walking it.
    #[test]
    fn zero_sized_elements_return_at_once() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut v: Vec<[u8; 0]> = vec![[]; 5];
            wipe_vec(&mut v);
            let mut w: Vec<[F128; 0]> = Vec::new();
            wipe_vec(&mut w);
            wipe_slice(&mut [[0u64; 0]; 3]);
            tx.send(v.len()).unwrap();
        });
        let done = rx.recv_timeout(std::time::Duration::from_secs(10));
        assert_eq!(done, Ok(5), "the wipe of a zero-sized buffer returns");
    }

    #[test]
    fn the_wrapper_wipes_its_value_on_drop() {
        let w = WipeOnDrop::new(vec![F128::new(7, 9); 64]);
        assert_eq!(w[5], F128::new(7, 9));
        assert_eq!(format!("{w:?}"), "WipeOnDrop(<secret>)");
        // An inline value stays in place after its drop, so the storage can
        // be inspected once the destructor has run.
        let mut slot = core::mem::ManuallyDrop::new(WipeOnDrop::new([0xC3u8; 32]));
        assert_eq!(**slot, [0xC3u8; 32]);
        let bytes = (&**slot) as *const [u8; 32];
        // SAFETY: `slot` is dropped exactly once and never used afterwards;
        // its storage outlives the read below.
        unsafe { core::mem::ManuallyDrop::drop(&mut slot) };
        // SAFETY: the storage is still live (it belongs to `slot`), and every
        // byte pattern is a valid `[u8; 32]`.
        assert_eq!(unsafe { bytes.read_volatile() }, [0u8; 32]);
    }

    #[test]
    fn wipe_and_release_vec_reclaims_resident_pages_and_handles_edge_sizes() {
        for n in [0usize, 1, 17, 513, 1 << 20] {
            let mut v = vec![F128::new(0xDEAD_BEEF, 0xCAFE_BABE); n];
            v.reserve_exact(7);
            super::wipe_and_release_vec(v);
        }
        let mut big = vec![F128::new(0x1234_5678, 0x9ABC_DEF0); 1 << 22]; // 64 MiB resident
        let before = released_held_kib(&big);
        super::wipe_and_release_in_place(&mut big);
        let after = released_held_kib(&big);
        // macOS discards only with `FLOCK_MAC_DISCARD=1`; otherwise the pages
        // stay resident, holding zeros.
        let discards = cfg!(target_os = "linux")
            || std::env::var("FLOCK_MAC_DISCARD").is_ok_and(|v| v.trim() == "1");
        if let (Some(b), Some(a), true) = (before, after, discards) {
            assert!(
                b >= (60 << 10),
                "expected >= 60 MiB held in big before release, got {b} KiB"
            );
            assert!(
                a <= 32,
                "expected the discard to reclaim interior pages of big ({b} -> {a} KiB)"
            );
        }
        assert!(big.iter().all(|w| w.is_zero()), "released buffer reads as zero");
        drop(big);
    }
}
