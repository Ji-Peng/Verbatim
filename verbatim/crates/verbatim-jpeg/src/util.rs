//! Small helpers shared by the modules.

use std::time::Instant;

use flock_field::F128;

pub fn f128(x: u128) -> F128 {
    F128::new(x as u64, (x >> 64) as u64)
}

pub fn u128_of(x: F128) -> u128 {
    x.lo as u128 | (x.hi as u128) << 64
}

/// Peak resident set size of this process in KiB (`VmHWM` on Linux, `getrusage` on macOS),
/// if available.
pub fn peak_rss_kib() -> Option<u64> {
    flock_core::memstat::peak_rss_kib()
}

/// Return freed heap arena pages to the OS so transient setup/witness allocations do not
/// inflate peak RSS during proving.
pub fn trim_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: standard glibc allocator maintenance call; changes no live allocation.
        unsafe {
            let _ = malloc_trim(0);
        }
    }
    // The macOS counterpart: ask every malloc zone to return its free pages.
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut core::ffi::c_void, goal: usize) -> usize;
        }
        // SAFETY: a null zone means all zones and a zero goal means as much as possible; the
        // call only releases free pages and changes no live allocation.
        unsafe {
            let _ = malloc_zone_pressure_relief(core::ptr::null_mut(), 0);
        }
    }
}

/// Wall-clock helper.
pub fn timed<R>(f: impl FnOnce() -> R) -> (R, f64) {
    let t = Instant::now();
    let r = f();
    (r, t.elapsed().as_secs_f64())
}

/// Bit position of bit `u` (LSB = 0) of byte `b` of a 16-byte SHA-256 message chunk packed
/// into one 128-bit word (four big-endian 32-bit words, each least significant bit first).
pub const fn chunk_bit(b: usize, u: usize) -> usize {
    32 * (b / 4) + 8 * (3 - b % 4) + u
}

/// The 128-bit word of a 16-byte chunk in the SHA-256 message layout.
pub fn pack_chunk(bytes: &[u8; 16]) -> u128 {
    let mut w = 0u128;
    for (b, &x) in bytes.iter().enumerate() {
        w |= (x as u128) << chunk_bit(b, 0);
    }
    w
}

/// Mask with ones on every bit of the selected bytes of a chunk.
pub fn byte_mask(selected: impl IntoIterator<Item = usize>) -> u128 {
    selected.into_iter().fold(0u128, |m, b| m | 0xFFu128 << chunk_bit(b, 0))
}
