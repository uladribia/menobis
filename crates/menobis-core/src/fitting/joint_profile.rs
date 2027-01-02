//! Scoped instrumentation for synchronous joint fits. No cross-worker state.
use std::cell::Cell;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum Mode {
    FullDiagonal,
    ReducedDiagonal,
    #[default]
    ReducedBlock,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum Stop {
    #[default]
    NotRun,
    Converged,
    InvalidStart,
    Budget,
    NonFinite,
    NegativeCurvature,
    Domain,
    LineSearch,
    Stalled,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Counters {
    pub stop: Stop,
    pub regularization: f64,
    pub flat_products: usize,
    pub min_curvature: f64,
    pub model_curvature: f64,
    pub decrement: f64,
    pub error: f64,
    pub objective: f64,
    pub min_domain_margin: Option<f64>,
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
    static TRACE: Cell<Option<Vec<Counters>>> = const { Cell::new(None) };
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

/// Keep independent records when a fit decomposes into binary and scalar stages.
/// Scoping avoids leaking counters across calls, including errors and unwinds.
pub fn capture<T>(fit: impl FnOnce() -> T) -> (T, Vec<Counters>) {
    struct Scope(Option<Vec<Counters>>);
    impl Drop for Scope {
        fn drop(&mut self) {
            TRACE.set(self.0.take());
        }
    }
    let _scope = Scope(TRACE.replace(Some(Vec::new())));
    let result = fit();
    (result, TRACE.take().unwrap_or_default())
}

pub(super) fn record(c: Counters) {
    if let Some(mut log) = TRACE.take() {
        log.push(c);
        TRACE.set(Some(log));
    }
    if let Some((mode, mut total)) = PROFILE.get() {
        total.variables += c.variables;
        total.active += c.active;
        total.evaluations += c.evaluations;
        total.products += c.products;
        total.steps += c.steps;
        total.rejected += c.rejected;
        total.blocks += c.blocks;
        total.fallbacks += c.fallbacks;
        // Counts accumulate, diagnostics describe the last solve.
        PROFILE.set(Some((
            mode,
            Counters {
                variables: total.variables,
                active: total.active,
                evaluations: total.evaluations,
                products: total.products,
                steps: total.steps,
                rejected: total.rejected,
                blocks: total.blocks,
                fallbacks: total.fallbacks,
                ..c
            },
        )));
    }
}
