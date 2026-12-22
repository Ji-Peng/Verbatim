//! Lazily cached values whose initializers run rayon work.
//!
//! `OnceLock::get_or_init` blocks every other caller while the initializer
//! runs. When the initializer forks rayon jobs, a rayon worker that reaches
//! the same cell (for example through a job it stole while waiting) blocks on
//! it, and if the initializer's own jobs sit behind such blocked workers the
//! process deadlocks. [`init_once`] builds the value without holding the cell:
//! racing callers may each build it, and the first value stored wins. Use it
//! only for initializers that are pure functions of their inputs.

use std::sync::OnceLock;

/// `cell.get_or_init(init)` without holding `cell` while `init` runs.
pub fn init_once<T>(cell: &OnceLock<T>, init: impl FnOnce() -> T) -> &T {
    if let Some(v) = cell.get() {
        return v;
    }
    let v = init();
    let _ = cell.set(v);
    cell.get().expect("the cell was set above")
}
