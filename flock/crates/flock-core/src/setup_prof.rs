//! Per-stage timers for gate compilation and lowering.
//!
//! Stages record into a thread-local list when [`crate::setup_trace_enabled`]
//! holds (`EDIT_PROF`, `FLOCK_SETUP_TRACE` or `VERBATIM_SETUP_TRACE`; read once);
//! the caller that compiles a gate on this thread drains the list with [`take`]
//! and prints it next to the gate's name. Otherwise [`stage`] runs its closure
//! and records nothing. `FLOCK_SETUP_TRACE=cpu` records the thread's CPU time
//! instead of wall time (Linux), which is steadier on a shared machine.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::time::Instant;

thread_local! {
    static STAGES: RefCell<Vec<(&'static str, f64)>> = const { RefCell::new(Vec::new()) };
}

/// Whether stage timers are on (see the module documentation).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(crate::setup_trace_enabled)
}

/// Whether [`clock`] reads the thread's CPU time (`FLOCK_SETUP_TRACE=cpu`).
fn cpu_clock() -> bool {
    static CPU: OnceLock<bool> = OnceLock::new();
    *CPU.get_or_init(|| std::env::var("FLOCK_SETUP_TRACE").is_ok_and(|v| v == "cpu"))
}

/// Seconds on the stage clock: the calling thread's CPU time under
/// `FLOCK_SETUP_TRACE=cpu` on Linux, else wall time since the first call.
pub fn clock() -> f64 {
    if cpu_clock()
        && let Some(ns) = thread_cpu_ns()
    {
        return ns as f64 * 1e-9;
    }
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_secs_f64()
}

fn thread_cpu_ns() -> Option<u64> {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        #[repr(C)]
        struct Timespec {
            tv_sec: i64,
            tv_nsec: i64,
        }
        const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
        unsafe extern "C" {
            fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
        }
        let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: `ts` is a valid writable `timespec` buffer.
        let rc = unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        (rc == 0 && ts.tv_sec >= 0 && ts.tv_nsec >= 0)
            .then(|| (ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64))
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        None
    }
}

/// Add `secs` to this thread's list under `name`.
pub fn record(name: &'static str, secs: f64) {
    if enabled() {
        STAGES.with(|s| s.borrow_mut().push((name, secs)));
    }
}

/// Run `f` and record its wall time under `name`.
#[inline]
pub fn stage<R>(name: &'static str, f: impl FnOnce() -> R) -> R {
    if !enabled() {
        return f();
    }
    let t = clock();
    let r = f();
    record(name, clock() - t);
    r
}

/// Drain this thread's recorded stages.
pub fn take() -> Vec<(&'static str, f64)> {
    STAGES.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

/// The stages of [`take`] as `name ms` pairs on one line.
pub fn take_formatted() -> String {
    take()
        .iter()
        .map(|(n, s)| format!("{n} {:.1}", s * 1e3))
        .collect::<Vec<_>>()
        .join(", ")
}
