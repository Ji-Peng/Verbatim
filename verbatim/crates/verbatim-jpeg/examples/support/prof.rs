//! Profiling support for the `prove-crop` and `prove-edit` examples, switched on with
//! `EDIT_PROF=1` or `CROP_PROF=1` (`=2` adds per-thread CPU deltas; `EDIT_PROF_WARM=1` or
//! `CROP_PROF_WARM=1` profiles the last warm repeat instead of the cold first proof).
//!
//! Three instruments, none of which touches the prover:
//!
//! * a stderr tap: every line the prover's phase traces print is stamped with the wall time,
//!   the CPU time consumed by all threads, the kernel share of it, the resident set and the
//!   minor-fault count at the moment the line appears. CPU time divided by wall time between
//!   two lines is the average number of busy threads of that phase;
//! * a resident-set sampler (2 ms period) with the list of large live allocations at the
//!   moment of the highest resident set, each with its resident size and the call stack that
//!   allocated it;
//! * the allocator wrapper that keeps that list (allocations of [`BIG`] bytes or more).
//!
//! Run the prover with `FLOCK_SCRATCH_RETAIN=0` when reading the allocation list: with the
//! scratch pool on, a recycled buffer is reported under the stack that first allocated it.
//!
//! Linux reads the counters from `/proc/self`. macOS has no `/proc`: the resident set comes from
//! Mach `task_info`, CPU time, kernel time and minor faults from `getrusage(RUSAGE_SELF)`, the
//! per-thread CPU deltas (`=2`) are not available, and the transparent-huge-page figure reads 0.
//! The output format is the same on both systems.

use std::alloc::{GlobalAlloc, Layout};
use std::backtrace::Backtrace;
use std::cell::Cell;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::os::fd::FromRawFd;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Smallest allocation the wrapper records.
const BIG: usize = 16 << 20;
/// A new snapshot of the live list is taken when the resident set exceeds the previous
/// snapshot's by this much.
const SNAP_STEP: u64 = 256 << 20;

unsafe extern "C" {
    fn pipe(fds: *mut i32) -> i32;
    fn dup(fd: i32) -> i32;
    fn dup2(old: i32, new: i32) -> i32;
    fn close(fd: i32) -> i32;
    fn mincore(addr: *mut core::ffi::c_void, len: usize, vec: *mut u8) -> i32;
    fn clock_gettime(clock: i32, ts: *mut [i64; 2]) -> i32;
}

/// The `CLOCK_MONOTONIC` clock id: 1 on Linux, 6 on macOS.
#[cfg(target_os = "macos")]
const CLOCK_MONOTONIC: i32 = 6;
#[cfg(not(target_os = "macos"))]
const CLOCK_MONOTONIC: i32 = 1;

/// `CLOCK_MONOTONIC` in seconds, the clock `perf record -k CLOCK_MONOTONIC` stamps samples
/// with, so that samples can be assigned to the phases of the trace.
fn clock_monotonic_s() -> f64 {
    let mut ts = [0i64; 2];
    // SAFETY: `ts` is a valid `timespec` (two 64-bit fields on 64-bit Linux and macOS).
    unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
    ts[0] as f64 + ts[1] as f64 / 1e9
}

struct Entry {
    ptr: usize,
    size: usize,
    born_ms: f64,
    stack: Arc<Backtrace>,
}

static ON: AtomicBool = AtomicBool::new(false);
static LIVE: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
static EPOCH_NS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static BUSY: Cell<bool> = const { Cell::new(false) };
}

fn monotonic_ns() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

fn now_ms() -> f64 {
    (monotonic_ns().saturating_sub(EPOCH_NS.load(Ordering::Relaxed))) as f64 / 1e6
}

/// Allocator wrapper: the system allocator plus the list of large live allocations.
pub struct Tracking;

impl Tracking {
    fn record(ptr: *mut u8, size: usize) {
        if size < BIG || ptr.is_null() || !ON.load(Ordering::Relaxed) {
            return;
        }
        // Capturing a stack allocates; the flag keeps those allocations out of the list.
        if BUSY.with(|b| b.replace(true)) {
            return;
        }
        let stack = Arc::new(Backtrace::force_capture());
        let e = Entry { ptr: ptr as usize, size, born_ms: now_ms(), stack };
        LIVE.lock().unwrap().push(e);
        BUSY.with(|b| b.set(false));
    }

    fn forget(ptr: *mut u8, size: usize) {
        if size < BIG || !ON.load(Ordering::Relaxed) {
            return;
        }
        if BUSY.with(|b| b.replace(true)) {
            return;
        }
        let gone = {
            let mut live = LIVE.lock().unwrap();
            live.iter().position(|e| e.ptr == ptr as usize).map(|i| live.swap_remove(i))
        };
        drop(gone);
        BUSY.with(|b| b.set(false));
    }
}

unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { flock_core::large_cache::LargeCache.alloc(l) };
        Self::record(p, l.size());
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { flock_core::large_cache::LargeCache.alloc_zeroed(l) };
        Self::record(p, l.size());
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        Self::forget(p, l.size());
        unsafe { flock_core::large_cache::LargeCache.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        Self::forget(p, l.size());
        let q = unsafe { flock_core::large_cache::LargeCache.realloc(p, l, new) };
        Self::record(q, new);
        q
    }
}

/// Counters of the whole process: CPU time of all threads (ms), kernel time (ms), resident
/// set (bytes), minor faults, and the per-thread CPU times (ms, by thread id).
struct Counters {
    cpu_ms: f64,
    sys_ms: f64,
    rss: u64,
    minflt: u64,
    threads: Vec<(u64, f64)>,
}

#[cfg(target_os = "linux")]
fn rss_bytes() -> u64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    s.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) * 4096
}

#[cfg(not(target_os = "linux"))]
fn rss_bytes() -> u64 {
    flock_core::memstat::resident_bytes().unwrap_or(0)
}

/// Anonymous transparent-huge-page bytes from `/proc/self/smaps_rollup`. Walks VMA tables, so
/// call only at coarse stage checkpoints or `SNAP_STEP` snapshots, never in the 2 ms loop.
fn anon_huge_bytes() -> u64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/smaps_rollup") else {
        return 0;
    };
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("AnonHugePages:") {
            let kib = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
            return kib * 1024;
        }
    }
    0
}

/// The resident set of the process in MiB.
#[allow(dead_code)]
pub fn resident_mib() -> u64 {
    rss_bytes() >> 20
}

/// Anonymous transparent huge pages of the process in MiB.
#[allow(dead_code)]
pub fn anon_huge_mib() -> u64 {
    anon_huge_bytes() >> 20
}

fn prof_mode() -> Option<String> {
    for key in ["EDIT_PROF", "CROP_PROF"] {
        if let Ok(v) = std::env::var(key)
            && !v.is_empty()
            && v != "0"
        {
            return Some(v);
        }
    }
    None
}

/// Whether profiling (`EDIT_PROF` or `CROP_PROF`, non-empty and not `"0"`) is requested.
#[allow(dead_code)]
pub fn enabled() -> bool {
    prof_mode().is_some()
}

/// Whether profiling should target the final warm repeat (`EDIT_PROF_WARM` or `CROP_PROF_WARM`).
#[allow(dead_code)]
pub fn warm_only() -> bool {
    ["EDIT_PROF_WARM", "CROP_PROF_WARM"].into_iter().any(|k| {
        std::env::var(k).is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// Enable the prover's per-phase trace timers when `EDIT_PROF` / `CROP_PROF` is set and the
/// caller has not explicitly configured any trace switch (or opted out via `EDIT_PROF_RAW=1` /
/// `CROP_PROF_RAW=1`). Must run at program startup before any worker thread is spawned.
#[allow(dead_code)]
pub fn enable_default_traces() {
    if !enabled() {
        return;
    }
    let raw = ["EDIT_PROF_RAW", "CROP_PROF_RAW"]
        .into_iter()
        .any(|k| std::env::var(k).is_ok_and(|v| !v.is_empty() && v != "0"));
    if raw {
        return;
    }
    const TRACE_VARS: &[&str] = &[
        "PCS_TRACE",
        "WIRING_TRACE",
        "GKR_TRACE",
        "LINCHECK_TRACE",
        "FLOCK_ZC_TIMING",
        "FLOCK_COMMIT_TIMING",
        "FLOCK_LIG_TIMING",
        "LIG_PROVE_TRACE",
        "LIGERITO_TRACE",
        "FLOCK_TRANSCRIPT_TRACE",
        "VERBATIM_TRACE",
        "VERBATIM_SETUP_TRACE",
        "FLOCK_SETUP_TRACE",
        "FLOCK_POOL_TRACE",
    ];
    // `FLOCK_BUS_PROF` is not listed: the defaults below turn it on anyway, so setting it
    // explicitly must not suppress the other phase timers.
    if TRACE_VARS.iter().any(|k| std::env::var_os(k).is_some()) {
        return;
    }
    for k in [
        "PCS_TRACE",
        "WIRING_TRACE",
        "GKR_TRACE",
        "LINCHECK_TRACE",
        "FLOCK_ZC_TIMING",
        "FLOCK_COMMIT_TIMING",
        "FLOCK_LIG_TIMING",
        "LIG_PROVE_TRACE",
        "FLOCK_TRANSCRIPT_TRACE",
        "FLOCK_BUS_PROF",
        "VERBATIM_TRACE",
    ] {
        // SAFETY: called at the top of `main` before rayon or any helper thread starts.
        unsafe {
            std::env::set_var(k, "1");
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn counters(_per_thread: bool) -> Counters {
    let u = flock_core::memstat::self_usage().unwrap_or_default();
    Counters {
        cpu_ms: (u.user_s + u.sys_s) * 1e3,
        sys_ms: u.sys_s * 1e3,
        rss: rss_bytes(),
        minflt: u.minflt,
        threads: Vec::new(),
    }
}

#[cfg(target_os = "linux")]
fn counters(per_thread: bool) -> Counters {
    let mut threads = Vec::new();
    let mut cpu_ms = 0.0;
    if let Ok(dir) = std::fs::read_dir("/proc/self/task") {
        for d in dir.flatten() {
            let Ok(s) = std::fs::read_to_string(d.path().join("schedstat")) else { continue };
            let ns: f64 = s.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
            cpu_ms += ns / 1e6;
            if per_thread {
                let tid = d.file_name().to_string_lossy().parse().unwrap_or(0);
                threads.push((tid, ns / 1e6));
            }
        }
    }
    threads.sort_by_key(|t| t.0);
    // Fields after the command name (which may contain spaces): minflt is the 8th, stime the
    // 13th, in clock ticks of 10 ms.
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let rest: Vec<&str> = stat.rsplit(')').next().unwrap_or("").split_whitespace().collect();
    let field = |i: usize| rest.get(i).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
    Counters { cpu_ms, sys_ms: field(12) * 10.0, rss: rss_bytes(), minflt: field(7) as u64, threads }
}

/// Resident bytes of `[ptr, ptr + size)`, in units of the system page (16 KiB on Apple
/// silicon).
fn resident(ptr: usize, size: usize) -> u64 {
    let page = flock_core::memstat::page_bytes();
    let start = ptr & !(page - 1);
    let len = (ptr + size - start).next_multiple_of(page);
    let mut v = vec![0u8; len / page];
    // SAFETY: `v` has one byte per page of the range; a range that was unmapped meanwhile
    // makes the call fail, which is reported as zero.
    let rc = unsafe { mincore(start as *mut core::ffi::c_void, len, v.as_mut_ptr()) };
    if rc != 0 {
        return 0;
    }
    v.iter().filter(|b| **b & 1 == 1).count() as u64 * page as u64
}

struct Snapshot {
    at_ms: f64,
    rss: u64,
    anon_huge: u64,
    /// (size, resident bytes, age at the snapshot in ms, stack).
    live: Vec<(usize, u64, f64, Arc<Backtrace>)>,
}

/// The running profile; [`Profile::finish`] prints the report.
pub struct Profile {
    stop: Arc<AtomicBool>,
    tap: Option<JoinHandle<()>>,
    sampler: Option<JoinHandle<(Vec<(f64, u64)>, Option<Snapshot>)>>,
    saved_stderr: i32,
}

/// Start profiling if `EDIT_PROF` or `CROP_PROF` is set. Call before the first prover thread prints.
pub fn start() -> Option<Profile> {
    let mode = prof_mode()?;
    EPOCH_NS.store(monotonic_ns(), Ordering::Relaxed);
    let per_thread = mode == "2";
    let mut fds = [0i32; 2];
    // SAFETY: plain descriptor plumbing; the read end is owned by the tap thread's `File`.
    let (saved, read_end) = unsafe {
        assert_eq!(pipe(fds.as_mut_ptr()), 0, "pipe");
        let saved = dup(2);
        assert!(saved >= 0 && dup2(fds[1], 2) >= 0, "dup");
        close(fds[1]);
        (saved, File::from_raw_fd(fds[0]))
    };
    let tap = std::thread::spawn(move || {
        // SAFETY: `saved` stays open until `finish` closes it after this thread has ended.
        let mut out = std::mem::ManuallyDrop::new(unsafe { File::from_raw_fd(saved) });
        let mut prev: Option<Counters> = None;
        let mut prev_t = 0.0;
        for line in BufReader::new(read_end).lines().map_while(Result::ok) {
            let t = now_ms();
            let c = counters(per_thread);
            let (dcpu, dsys, dflt) = match &prev {
                Some(p) => (c.cpu_ms - p.cpu_ms, c.sys_ms - p.sys_ms, c.minflt - p.minflt),
                None => (0.0, 0.0, 0),
            };
            let _ = writeln!(
                out,
                "[prof t={t:9.2} dt={:8.2} dcpu={dcpu:9.2} busy={:5.2} dsys={dsys:7.1} rss={:6.0}MiB dflt={dflt:8}] {line}",
                t - prev_t,
                if t > prev_t { dcpu / (t - prev_t) } else { 0.0 },
                c.rss as f64 / (1u64 << 20) as f64,
            );
            if per_thread && let Some(p) = &prev {
                let d: Vec<String> = c
                    .threads
                    .iter()
                    .map(|(tid, ms)| {
                        let before = p.threads.iter().find(|q| q.0 == *tid).map_or(0.0, |q| q.1);
                        format!("{:.0}", ms - before)
                    })
                    .collect();
                let _ = writeln!(out, "[prof-threads dcpu ms] {}", d.join(" "));
            }
            prev = Some(c);
            prev_t = t;
        }
    });
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    let sampler = std::thread::spawn(move || {
        let mut series = Vec::new();
        let mut best: Option<Snapshot> = None;
        while !stop2.load(Ordering::Relaxed) {
            let rss = rss_bytes();
            let t = now_ms();
            series.push((t, rss));
            if rss > best.as_ref().map_or(0, |b| b.rss) + SNAP_STEP {
                let anon_huge = anon_huge_bytes();
                let list: Vec<(usize, usize, f64, Arc<Backtrace>)> =
                    LIVE.lock().unwrap().iter().map(|e| (e.ptr, e.size, t - e.born_ms, e.stack.clone())).collect();
                let live = list.into_iter().map(|(p, s, age, st)| (s, resident(p, s), age, st)).collect();
                best = Some(Snapshot { at_ms: t, rss, anon_huge, live });
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        (series, best)
    });
    ON.store(true, Ordering::Relaxed);
    eprintln!("== profile epoch: CLOCK_MONOTONIC {:.6} s", clock_monotonic_s() - now_ms() / 1e3);
    Some(Profile { stop, tap: Some(tap), sampler: Some(sampler), saved_stderr: saved })
}

/// The frames of a stack worth printing: this workspace's own functions, shortened.
fn frames(stack: &Backtrace) -> Vec<String> {
    let text = stack.to_string();
    let mut out = Vec::new();
    for l in text.lines() {
        let l = l.trim();
        let Some((_, name)) = l.split_once(": ") else { continue };
        if !(name.contains("flock")
            || name.contains("verbatim")
            || name.contains("circuits_")
            || name.contains("jpeg_ref")
            || name.contains("prove_crop")
            || name.contains("prove_edit")
            || name.contains("verify_edit"))
        {
            continue;
        }
        if name.contains("Tracking") || name.contains("alloc_uninit") || name.contains("alloc_zeroed") {
            continue;
        }
        // Drop the hash suffix and generic arguments.
        let name = name.rsplit_once("::h").map_or(name, |p| p.0);
        let short = name.split('<').next().unwrap_or(name).to_string();
        if out.last() != Some(&short) {
            out.push(short);
        }
        if out.len() == 6 {
            break;
        }
    }
    out
}

impl Profile {
    /// Print a marker line through the tap (stamped like the prover's own trace lines).
    pub fn mark(&self, what: &str) {
        eprintln!("== {what}");
    }

    /// Stop the instruments, restore stderr and print the memory report.
    pub fn finish(mut self) {
        ON.store(false, Ordering::Relaxed);
        self.stop.store(true, Ordering::Relaxed);
        let (series, best) = self.sampler.take().unwrap().join().unwrap();
        // Restoring stderr closes the pipe's last write end, which ends the tap thread.
        // SAFETY: `saved_stderr` is the descriptor `start` duplicated.
        unsafe {
            dup2(self.saved_stderr, 2);
        }
        let _ = self.tap.take().unwrap().join();
        unsafe {
            close(self.saved_stderr);
        }
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        eprintln!("[prof-rss] resident set every 20 ms (ms GiB):");
        let mut next = 0.0;
        let mut line = String::new();
        for (t, r) in &series {
            if *t >= next {
                line.push_str(&format!(" {t:.0}:{:.2}", gib(*r)));
                next = t + 20.0;
            }
        }
        eprintln!("[prof-rss]{line}");
        let c = flock_core::large_cache::LargeCache::stats();
        eprintln!(
            "[prof-cache] large-block arena: {} hits ({:.2} GiB), {} misses ({:.2} GiB), {} zeroed ({:.2} GiB), {:.2} GiB unmapped, max free {:.2} GiB",
            c.hits,
            gib(c.hit_bytes as u64),
            c.misses,
            gib(c.miss_bytes as u64),
            c.zeroed,
            gib(c.zeroed_bytes as u64),
            gib(c.unmapped_bytes as u64),
            gib(c.max_free_bytes as u64)
        );
        let Some(s) = best else { return };
        let total: u64 = s.live.iter().map(|e| e.1).sum();
        let virt: u64 = s.live.iter().map(|e| e.0 as u64).sum();
        eprintln!(
            "[prof-peak] at t={:.0} ms: resident set {:.2} GiB (AnonHugePages {:.2} GiB); {} live allocations of {} MiB or more: {:.2} GiB resident of {:.2} GiB allocated",
            s.at_ms,
            gib(s.rss),
            gib(s.anon_huge),
            s.live.len(),
            BIG >> 20,
            gib(total),
            gib(virt)
        );
        let mut live = s.live;
        live.sort_by_key(|e| std::cmp::Reverse(e.1));
        for (size, res, age, stack) in live {
            eprintln!(
                "[prof-peak] {:7.3} GiB resident of {:7.3} GiB, age {:7.0} ms: {}",
                gib(res),
                gib(size as u64),
                age,
                frames(&stack).join(" < ")
            );
        }
    }
}
