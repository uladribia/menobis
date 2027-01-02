//! Per-call sampler measurements. No random draws or per-proposal callbacks.
use std::cell::RefCell;

use super::mcmc::McmcCounters;

#[derive(Default, Debug, Clone)]
pub struct Stage {
    pub kernel: &'static str,
    pub proposals: u64,
    pub accepted: u64,
    pub held: Option<u64>,
    pub timeouts: u64,
    pub support_changes: Option<u64>,
    pub initialization_s: f64,
    pub sampling_s: f64,
}

impl Stage {
    pub(crate) fn chain(
        kernel: &'static str,
        c: &McmcCounters,
        initialization_s: f64,
        sampling_s: f64,
    ) -> Self {
        Self {
            kernel,
            proposals: c.proposals,
            accepted: c.accepted,
            held: Some(c.held),
            initialization_s,
            sampling_s,
            ..Self::default()
        }
    }

    pub(crate) fn record(self) {
        TRACE.with_borrow_mut(|log| {
            if let Some(log) = log {
                log.push(self);
            }
        });
    }
}

thread_local! {
    static TRACE: RefCell<Option<Vec<Stage>>> = const { RefCell::new(None) };
}

pub(crate) fn enabled() -> bool {
    TRACE.with_borrow(Option::is_some)
}

/// Collect independent stages, restoring the previous scope even on unwind.
pub fn capture<T>(sample: impl FnOnce() -> T) -> (T, Vec<Stage>) {
    struct Scope(Option<Vec<Stage>>);
    impl Drop for Scope {
        fn drop(&mut self) {
            TRACE.set(self.0.take());
        }
    }
    let _scope = Scope(TRACE.replace(Some(Vec::new())));
    let result = sample();
    (result, TRACE.take().unwrap_or_default())
}
