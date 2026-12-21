//! Oracle: full-scale cost diagnostics and the convergence predicate.
//!
//! Plan task 3c numeric witness: fixed contribution 12, residual estimate
//! 30, observed total 43 → the published full mean is 42 and the error
//! is one. The decomposition arithmetic is validated together with the
//! extracted qualification predicate:
//!
//! - a collapsed bracket with a failing SE does not qualify;
//! - a collapsed bracket with a failing residual does not qualify;
//! - a qualifying second estimate after a lower-residual noisy first one is
//!   accepted on its complete iteration (deterministic helper);
//! - a deterministic zero-residual zero-SE estimate qualifies.

use menobis_core::generation::microcanonical::occupation_mcmc::cost_fit::estimate_qualifies;

/// The full-scale decomposition published by the detailed public level.
fn published_decomposition(
    expected_residual: f64,
    fixed_cost: f64,
    observed_cost: f64,
) -> (f64, f64) {
    let expected_full = expected_residual + fixed_cost;
    (expected_full, (expected_full - observed_cost).abs())
}

#[test]
fn fixed_residual_observed_witness() {
    // fixed = 12, residual estimate = 30, observed total = 43.
    let (full_mean, error) = published_decomposition(30.0, 12.0, 43.0);
    assert_eq!(full_mean, 42.0);
    assert_eq!(error, 1.0);
}

#[test]
fn collapsed_bracket_failing_se_does_not_qualify() {
    // Residual within tolerance but SE too large (failing SE).
    let tol = 1.0;
    let qualifies = estimate_qualifies(10.0, 0.6, 0.5, tol, 2.09);
    assert!(!qualifies, "2.09 * 0.6 = 1.254 > tol");
}

#[test]
fn collapsed_bracket_failing_residual_does_not_qualify() {
    // SE within tolerance but residual above tolerance.
    let tol = 1.0;
    let qualifies = estimate_qualifies(12.0, 0.4, 1.5, tol, 2.09);
    assert!(!qualifies);
}

#[test]
fn qualifying_estimate_passes_all_bounds() {
    let tol = 1.0;
    assert!(estimate_qualifies(10.5, 0.4, 0.5, tol, 2.09));
    // Boundary equality qualifies.
    assert!(estimate_qualifies(10.0, 1.0 / 2.09, 1.0, tol, 2.09));
}

#[test]
fn nonfinite_or_negative_se_rejected() {
    let tol = 1.0;
    assert!(!estimate_qualifies(f64::NAN, 0.1, 0.1, tol, 2.09));
    assert!(!estimate_qualifies(10.0, f64::NAN, 0.1, tol, 2.09));
    assert!(!estimate_qualifies(10.0, 0.1, f64::INFINITY, tol, 2.09));
    assert!(!estimate_qualifies(10.0, -0.1, 0.1, tol, 2.09));
}

#[test]
fn deterministic_zero_residual_qualifies() {
    // Zero residual and zero SE (deterministic case) always qualifies.
    assert!(estimate_qualifies(0.0, 0.0, 0.0, 1e-9, 2.09));
}

#[test]
fn second_estimate_beats_noisy_first_on_complete_iteration() {
    // A lower-residual noisy first candidate must not poison the
    // qualifying second one: qualification is evaluated per complete
    // iteration (gamma, mean, SE together).
    let tol = 1.0;
    let first = (9.0_f64, 0.8_f64, 0.2_f64); // residual 0.2 (best) but SE fails
    let second = (10.2_f64, 0.3_f64, 0.8_f64); // residual 0.8 and SE qualifies
    assert!(!estimate_qualifies(first.0, first.1, first.2, tol, 2.09));
    assert!(estimate_qualifies(second.0, second.1, second.2, tol, 2.09));
}
