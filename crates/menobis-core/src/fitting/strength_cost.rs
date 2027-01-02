//! Binomial margins with a joint cost coordinate.
#[cfg(test)]
use super::support::coord_distance;
use super::{CostFitOptions, StrengthCostFitResult};
use crate::constraints::mask::PairMask;
#[cfg(test)]
/// B expected occupation: E[t_ij] = M * x_i * y_j * f_ij / (1 + x_i * y_j * f_ij)
#[inline]
fn b_expected(x_i: f64, y_j: f64, f_ij: f64, layers: u32) -> f64 {
    let z = x_i * y_j * f_ij;
    f64::from(layers) * z / (1.0 + z)
}

#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn fit_strength_cost_binomial_coordinates(
    strength_out: &[f64],
    strength_in: &[f64],
    coord_x: &[f64],
    coord_y: &[f64],
    target_cost: f64,
    layers: u32,
    opts: &CostFitOptions,
) -> StrengthCostFitResult {
    let n = strength_out.len();
    let mask = PairMask::from_self_loops(n, opts.self_loops);
    fit_strength_cost_binomial_coordinates_masked(
        strength_out,
        strength_in,
        coord_x,
        coord_y,
        target_cost,
        layers,
        &mask,
        opts,
    )
}

/// Mask-aware B strength-cost fitting (used by partial fitting).
#[allow(clippy::too_many_arguments)]
pub fn fit_strength_cost_binomial_coordinates_masked(
    strength_out: &[f64],
    strength_in: &[f64],
    coord_x: &[f64],
    coord_y: &[f64],
    target_cost: f64,
    layers: u32,
    mask: &PairMask,
    opts: &CostFitOptions,
) -> StrengthCostFitResult {
    super::margins::fit(
        super::joint::Family::B(layers),
        strength_out,
        strength_in,
        mask,
        Some((coord_x, coord_y, target_cost)),
        opts.tolerance,
        opts.max_iterations,
    )
}

// ===========================================================================
// W (Geometric / Negative Binomial M) strength-cost coordinate fitting
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::super::w::w_mean;
    use super::*;

    /// Verify B strength-cost produces different results from ME on same input.
    /// Uses strengths feasible for B(M=3): max row sum < M*n = 9.
    #[test]
    fn b_strength_cost_differs_from_me() {
        use super::super::me::fit_strength_cost_poisson_coordinates;
        let s_out = vec![2.0, 3.0, 4.0];
        let s_in = vec![2.5, 3.5, 3.0];
        let cx = vec![0.0, 3.0, 0.0];
        let cy = vec![0.0, 0.0, 4.0];
        let target_cost = 15.0;
        let opts = CostFitOptions {
            self_loops: true,
            tolerance: 1e-4,
            max_iterations: 50000,
        };
        let me = fit_strength_cost_poisson_coordinates(&s_out, &s_in, &cx, &cy, target_cost, &opts);
        let b =
            fit_strength_cost_binomial_coordinates(&s_out, &s_in, &cx, &cy, target_cost, 3, &opts);
        assert!(me.converged, "ME did not converge");
        assert!(b.converged, "B did not converge, gamma={}", b.gamma);
        // B has saturation that ME does not; gamma must differ
        let diff_gamma = (me.gamma - b.gamma).abs();
        assert!(
            diff_gamma > 1e-6,
            "ME and B should produce different gamma: me={}, b={}",
            me.gamma,
            b.gamma
        );
    }

    /// Verify B strength-cost recovers strengths within tolerance.
    #[test]
    fn b_strength_cost_recovers_strengths() {
        let s_out = vec![2.0, 3.0, 4.0];
        let s_in = vec![2.5, 3.5, 3.0];
        let cx = vec![0.0, 3.0, 0.0];
        let cy = vec![0.0, 0.0, 4.0];
        let target_cost = 12.0;
        let layers = 3_u32;
        let opts = CostFitOptions {
            self_loops: true,
            tolerance: 1e-4,
            max_iterations: 50000,
        };
        let fit = fit_strength_cost_binomial_coordinates(
            &s_out,
            &s_in,
            &cx,
            &cy,
            target_cost,
            layers,
            &opts,
        );
        assert!(fit.converged, "B(3) strength-cost did not converge");
        let n = s_out.len();
        for (i, &expected) in s_out.iter().enumerate() {
            let mut pred = 0.0;
            for j in 0..n {
                let d = coord_distance(&cx, &cy, i, j);
                let f_ij = (-fit.gamma * d).exp();
                pred += b_expected(fit.x[i], fit.y[j], f_ij, layers);
            }
            assert!(
                (pred - expected).abs() < 0.1,
                "s_out[{i}]: expected {expected}, got {pred}"
            );
        }
    }

    /// Verify W strength-cost produces different results from ME on same input.
    #[test]
    fn w_strength_cost_differs_from_me() {
        use super::super::me::fit_strength_cost_poisson_coordinates;
        let s_out = vec![10.0, 20.0, 30.0];
        let s_in = vec![15.0, 25.0, 20.0];
        let cx = vec![0.0, 3.0, 0.0];
        let cy = vec![0.0, 0.0, 4.0];
        let target_cost = 100.0;
        let opts = CostFitOptions {
            self_loops: true,
            tolerance: 1e-4,
            max_iterations: 50000,
        };
        let me = fit_strength_cost_poisson_coordinates(&s_out, &s_in, &cx, &cy, target_cost, &opts);
        let w = super::super::w_newton::fit_strength_cost_w_newton(
            &s_out,
            &s_in,
            &cx,
            &cy,
            target_cost,
            1,
            &opts,
        );
        assert!(me.converged, "ME did not converge");
        assert!(w.converged, "W did not converge, gamma={}", w.gamma);
        let diff_gamma = (me.gamma - w.gamma).abs();
        assert!(
            diff_gamma > 1e-6,
            "ME and W should produce different gamma: me={}, w={}",
            me.gamma,
            w.gamma
        );
    }

    /// Verify W strength-cost recovers strengths within tolerance.
    #[test]
    fn w_strength_cost_recovers_strengths() {
        let s_out = vec![10.0, 20.0, 30.0];
        let s_in = vec![15.0, 25.0, 20.0];
        let cx = vec![0.0, 3.0, 0.0];
        let cy = vec![0.0, 0.0, 4.0];
        let target_cost = 80.0;
        let layers = 3_u32;
        let opts = CostFitOptions {
            self_loops: true,
            tolerance: 1e-4,
            max_iterations: 50000,
        };
        let fit = super::super::w_newton::fit_strength_cost_w_newton(
            &s_out,
            &s_in,
            &cx,
            &cy,
            target_cost,
            layers,
            &opts,
        );
        assert!(fit.converged, "W(3) strength-cost did not converge");
        let n = s_out.len();
        for (i, &expected) in s_out.iter().enumerate() {
            let mut pred = 0.0;
            for j in 0..n {
                let d = coord_distance(&cx, &cy, i, j);
                let a_i = -(fit.x[i].ln());
                let b_j = -(fit.y[j].ln());
                let r = (a_i + b_j + fit.gamma * d).max(1e-10);
                pred += w_mean(r, layers);
            }
            assert!(
                (pred - expected).abs() < 1.0,
                "s_out[{i}]: expected {expected}, got {pred}"
            );
        }
    }
}
