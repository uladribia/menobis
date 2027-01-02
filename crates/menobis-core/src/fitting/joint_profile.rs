//! Scoped instrumentation for synchronous joint fits. No cross-worker state.
use std::cell::Cell;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum Mode {
    FullDiagonal,
    ReducedDiagonal,
    #[default]
    ReducedBlock,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Counters {
    pub variables: usize,
    pub active: usize,
    pub evaluations: usize,
    pub products: usize,
    pub steps: usize,
    pub rejected: usize,
    pub blocks: usize,
    pub fallbacks: usize,
}

thread_local! {
    static PROFILE: Cell<Option<(Mode, Counters)>> = const { Cell::new(None) };
}

/// Only a benchmark overrides the mode, for the duration of a single fit.
/// Restore the previous scope on success, error or unwind.
pub fn measure<T>(mode: Mode, fit: impl FnOnce() -> T) -> (T, Counters) {
    struct Restore(Option<(Mode, Counters)>);
    impl Drop for Restore {
        fn drop(&mut self) {
            PROFILE.set(self.0);
        }
    }
    let _restore = Restore(PROFILE.replace(Some((mode, Counters::default()))));
    let result = fit();
    (result, PROFILE.get().expect("active measurement").1)
}

pub(super) fn mode() -> Mode {
    PROFILE.get().map(|p| p.0).unwrap_or_default()
}

pub(super) fn record(c: Counters) {
    if let Some((mode, mut total)) = PROFILE.get() {
        total.variables += c.variables;
        total.active += c.active;
        total.evaluations += c.evaluations;
        total.products += c.products;
        total.steps += c.steps;
        total.rejected += c.rejected;
        total.blocks += c.blocks;
        total.fallbacks += c.fallbacks;
        PROFILE.set(Some((mode, total)));
    }
}
