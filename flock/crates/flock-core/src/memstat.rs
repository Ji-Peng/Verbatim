//! Process memory and CPU counters for reports and profiling, on Linux and macOS.
//!
//! Linux reads `/proc/self/{status,statm}`; macOS has no `/proc` and uses
//! `getrusage(RUSAGE_SELF)` and the Mach `task_info` call instead. Every value is
//! normalised to the same unit on both systems (KiB for peak resident set, bytes
//! for the current resident set). Other systems report `None`. Nothing here
//! touches prover state; the counters only feed printed reports.

/// Peak resident set size of this process in KiB.
///
/// Linux: `VmHWM` from `/proc/self/status`. macOS: `ru_maxrss` of
/// `getrusage(RUSAGE_SELF)`, which macOS reports in bytes (Linux reports the
/// same field in KiB), converted to KiB.
pub fn peak_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        status
            .lines()
            .find_map(|l| l.strip_prefix("VmHWM:"))
            .and_then(|r| r.split_whitespace().next()?.parse().ok())
    }
    #[cfg(target_os = "macos")]
    {
        self_usage().map(|u| u.max_rss_kib)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// Current resident set size of this process in bytes.
///
/// Linux: the second field of `/proc/self/statm` times the page size. macOS:
/// `resident_size` of `task_info(MACH_TASK_BASIC_INFO)`.
pub fn resident_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let s = std::fs::read_to_string("/proc/self/statm").ok()?;
        let pages: u64 = s.split_whitespace().nth(1)?.parse().ok()?;
        Some(pages * page_bytes() as u64)
    }
    #[cfg(target_os = "macos")]
    {
        mach::resident_bytes()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// The virtual-memory page size in bytes (16 KiB on Apple silicon, usually
/// 4 KiB on Linux).
pub fn page_bytes() -> usize {
    #[cfg(unix)]
    {
        unsafe extern "C" {
            fn getpagesize() -> i32;
        }
        // SAFETY: `getpagesize` reads a system constant.
        let n = unsafe { getpagesize() };
        if n > 0 { n as usize } else { 4096 }
    }
    #[cfg(not(unix))]
    {
        4096
    }
}

/// Resource usage of the whole process (all threads) from
/// `getrusage(RUSAGE_SELF)`, with the peak resident set normalised to KiB.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SelfUsage {
    /// User CPU time of all threads, seconds.
    pub user_s: f64,
    /// System CPU time of all threads, seconds.
    pub sys_s: f64,
    /// Peak resident set, KiB.
    pub max_rss_kib: u64,
    /// Minor (no I/O) page faults.
    pub minflt: u64,
}

/// `getrusage(RUSAGE_SELF)` of this process, or `None` where the call is not
/// declared (non-Unix, or 32-bit targets whose `struct rusage` layout differs).
pub fn self_usage() -> Option<SelfUsage> {
    #[cfg(all(
        any(target_os = "linux", target_os = "macos"),
        target_pointer_width = "64"
    ))]
    {
        rusage::self_usage()
    }
    #[cfg(not(all(
        any(target_os = "linux", target_os = "macos"),
        target_pointer_width = "64"
    )))]
    {
        None
    }
}

#[cfg(all(
    any(target_os = "linux", target_os = "macos"),
    target_pointer_width = "64"
))]
mod rusage {
    use super::SelfUsage;

    /// `struct timeval`: `time_t` seconds, then microseconds as a `long` on
    /// Linux and a 32-bit `suseconds_t` (padded to 16 bytes) on macOS.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Timeval {
        tv_sec: i64,
        #[cfg(target_os = "linux")]
        tv_usec: i64,
        #[cfg(target_os = "macos")]
        tv_usec: i32,
    }

    /// `struct rusage` on 64-bit Linux and macOS: two `timeval`s followed by
    /// fourteen `long` counters, of which `ru_maxrss` is the first.
    #[repr(C)]
    #[derive(Default)]
    struct Rusage {
        ru_utime: Timeval,
        ru_stime: Timeval,
        ru_maxrss: i64,
        ru_ixrss: i64,
        ru_idrss: i64,
        ru_isrss: i64,
        ru_minflt: i64,
        ru_majflt: i64,
        ru_nswap: i64,
        ru_inblock: i64,
        ru_oublock: i64,
        ru_msgsnd: i64,
        ru_msgrcv: i64,
        ru_nsignals: i64,
        ru_nvcsw: i64,
        ru_nivcsw: i64,
    }

    const RUSAGE_SELF: i32 = 0;
    /// Unit of `ru_maxrss`: bytes on macOS, KiB on Linux.
    #[cfg(target_os = "macos")]
    const MAXRSS_UNIT_BYTES: u64 = 1;
    #[cfg(target_os = "linux")]
    const MAXRSS_UNIT_BYTES: u64 = 1024;

    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }

    fn secs(t: Timeval) -> f64 {
        t.tv_sec as f64 + t.tv_usec as f64 / 1e6
    }

    pub(super) fn self_usage() -> Option<SelfUsage> {
        let mut ru = Rusage::default();
        // SAFETY: `ru` is a writable `struct rusage` of the platform layout.
        if unsafe { getrusage(RUSAGE_SELF, &mut ru) } != 0 {
            return None;
        }
        Some(SelfUsage {
            user_s: secs(ru.ru_utime),
            sys_s: secs(ru.ru_stime),
            max_rss_kib: (ru.ru_maxrss.max(0) as u64 * MAXRSS_UNIT_BYTES) / 1024,
            minflt: ru.ru_minflt.max(0) as u64,
        })
    }
}

#[cfg(target_os = "macos")]
mod mach {
    /// `struct mach_task_basic_info` (`MACH_TASK_BASIC_INFO`, 12 words).
    #[repr(C)]
    #[derive(Default)]
    struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: [i32; 2],
        system_time: [i32; 2],
        policy: i32,
        suspend_count: i32,
    }

    const MACH_TASK_BASIC_INFO: u32 = 20;
    const MACH_TASK_BASIC_INFO_COUNT: u32 = (size_of::<MachTaskBasicInfo>() / 4) as u32;

    unsafe extern "C" {
        /// The port of the calling task (what the `mach_task_self()` macro reads).
        static mach_task_self_: u32;
        fn task_info(task: u32, flavor: u32, info: *mut i32, count: *mut u32) -> i32;
    }

    pub(super) fn resident_bytes() -> Option<u64> {
        let mut info = MachTaskBasicInfo::default();
        let mut count = MACH_TASK_BASIC_INFO_COUNT;
        // SAFETY: `info` is a writable buffer of `count` 32-bit words, which
        // `task_info` fills for the `MACH_TASK_BASIC_INFO` flavor.
        let rc = unsafe {
            task_info(
                mach_task_self_,
                MACH_TASK_BASIC_INFO,
                (&mut info as *mut MachTaskBasicInfo).cast(),
                &mut count,
            )
        };
        (rc == 0).then_some(info.resident_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_are_reported_and_consistent() {
        let page = page_bytes();
        assert!(page.is_power_of_two() && page >= 4096, "page size {page}");
        // Touch 64 MiB so the resident set is clearly non-zero.
        let mut v = vec![0u8; 64 << 20];
        for i in (0..v.len()).step_by(page) {
            v[i] = 1;
        }
        std::hint::black_box(&v);
        if cfg!(any(target_os = "linux", target_os = "macos")) {
            let peak = peak_rss_kib().expect("peak RSS");
            let now = resident_bytes().expect("current RSS");
            assert!(peak >= 32 << 10, "peak {peak} KiB after touching 64 MiB");
            assert!(now >= 32 << 20, "resident {now} B after touching 64 MiB");
            // The peak bounds the current resident set (with slack for pages
            // touched between the two calls).
            assert!(
                now / 1024 <= peak + (16 << 10),
                "resident {now} B, peak {peak} KiB"
            );
            let u = self_usage().expect("getrusage");
            assert!(u.max_rss_kib >= 32 << 10, "ru_maxrss {} KiB", u.max_rss_kib);
            assert!(u.user_s + u.sys_s > 0.0);
        }
        drop(v);
    }
}
