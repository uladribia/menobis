//! W-family conversions for the shared Newton engine.

use super::joint::{Family, Joint};

use super::types::{WFitStatus, WProblemMetrics};
#[cfg(test)]
use super::w::w_mean;
use super::{CostFitOptions, StrengthCostFitResult, WStrengthEdgesFitResult};
use crate::constraints::mask::PairMask;

/// Fit W(M) fixed-strength (no cost constraint) using Newton-CG.
#[must_use]
pub fn fit_strength_w_newton(
    strength_out: &[f64],
    strength_in: &[f64],
    layers: u32,
    opts: &CostFitOptions,
) -> StrengthCostFitResult {
    let n = strength_out.len();
    super::margins::fit(
        Family::W(layers),
        strength_out,
        strength_in,
        &PairMask::from_self_loops(n, opts.self_loops),
        None,
        opts.tolerance,
        opts.max_iterations,
    )
}

#[must_use]
pub fn fit_strength_cost_w_newton(
    strength_out: &[f64],
    strength_in: &[f64],
    coord_x: &[f64],
    coord_y: &[f64],
    target_cost: f64,
    layers: u32,
    opts: &CostFitOptions,
) -> StrengthCostFitResult {
    let mask = PairMask::from_self_loops(strength_out.len(), opts.self_loops);
    fit_strength_cost_w_newton_masked(
        strength_out,
        strength_in,
        coord_x,
        coord_y,
        target_cost,
        layers,
        &mask,
        opts.tolerance,
        opts.max_iterations,
    )
}

/// Use the same free domain for the dual and residual checks.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn fit_strength_cost_w_newton_masked(
    strength_out: &[f64],
    strength_in: &[f64],
    coord_x: &[f64],
    coord_y: &[f64],
    target_cost: f64,
    layers: u32,
    mask: &PairMask,
    tolerance: f64,
    max_iterations: usize,
) -> StrengthCostFitResult {
    super::margins::fit(
        Family::W(layers),
        strength_out,
        strength_in,
        mask,
        Some((coord_x, coord_y, target_cost)),
        tolerance,
        max_iterations,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn fit_strength_edges_w_newton(
    strength_out: &[f64],
    strength_in: &[f64],
    target_edges: f64,
    layers: u32,
    mask: &PairMask,
    tolerance: f64,
    max_iterations: usize,
) -> WStrengthEdgesFitResult {
    let n = strength_out.len();
    let n_free = mask.n_free() as f64;
    let total = strength_out.iter().sum::<f64>();

    if n == 0
        || target_edges <= 0.0
        || target_edges >= n_free
        || target_edges > total
        || layers == 0
    {
        return w_se_not_solved(n, layers, WFitStatus::Infeasible);
    }

    let problem = Joint {
        n,
        target: [strength_out, strength_in, &[target_edges]].concat(),
        mask,
        family: Family::W(layers),
    };
    let Some(state) = problem.solve(tolerance, max_iterations) else {
        return w_se_not_solved(n, layers, WFitStatus::Inaccurate);
    };
    let errors = &state.grad[..2 * n];
    WStrengthEdgesFitResult {
        x: state.params[..n].to_vec(),
        y: state.params[n..2 * n].to_vec(),
        lam: state.params[2 * n],
        layers,
        status: if state.error <= tolerance {
            WFitStatus::Solved
        } else {
            WFitStatus::Inaccurate
        },
        objective: state.objective,
        iterations: state.iterations,
        min_margin: -state.max_q.ln(),
        max_q: state.max_q,
        max_strength_residual: errors.iter().fold(0_f64, |m, v| m.max(v.abs())),
        total_strength_residual: errors.iter().map(|v| v.abs()).sum(),
        edge_residual: state.grad[2 * n],
        metrics: WProblemMetrics::default(),
    }
}

fn w_se_not_solved(n: usize, layers: u32, status: WFitStatus) -> WStrengthEdgesFitResult {
    WStrengthEdgesFitResult {
        x: vec![0.0; n],
        y: vec![0.0; n],
        lam: 0.0,
        layers,
        status,
        objective: f64::NAN,
        iterations: 0,
        min_margin: 0.0,
        max_q: 0.0,
        max_strength_residual: f64::INFINITY,
        total_strength_residual: f64::INFINITY,
        edge_residual: f64::INFINITY,
        metrics: WProblemMetrics::default(),
    }
}

// ---------------------------------------------------------------------------
// W Strength-Degree Newton solver
// ---------------------------------------------------------------------------
/// Fit W strength and degree simultaneously with damped Newton-CG.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn fit_strength_degree_w_newton(
    strength_out: &[f64],
    strength_in: &[f64],
    degree_out: &[f64],
    degree_in: &[f64],
    layers: u32,
    self_loops: bool,
    tolerance: f64,
    max_iterations: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, bool, usize) {
    let n = strength_out.len();
    let mask = PairMask::from_self_loops(n, self_loops);
    fit_strength_degree_w_newton_masked(
        strength_out,
        strength_in,
        degree_out,
        degree_in,
        layers,
        &mask,
        tolerance,
        max_iterations,
    )
}

/// Masked variant of W strength-degree Newton solver.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn fit_strength_degree_w_newton_masked(
    strength_out: &[f64],
    strength_in: &[f64],
    degree_out: &[f64],
    degree_in: &[f64],
    layers: u32,
    mask: &PairMask,
    tolerance: f64,
    max_iterations: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, bool, usize) {
    let n = strength_out.len();
    let target = [strength_out, strength_in, degree_out, degree_in].concat();
    let problem = Joint {
        n,
        target,
        mask,
        family: Family::W(layers),
    };
    if n == 0 || layers == 0 || problem.target.len() != 4 * n {
        return (vec![0.; n], vec![0.; n], vec![0.; n], vec![0.; n], false, 0);
    }
    let Some(state) = problem.solve(tolerance, max_iterations) else {
        return (vec![0.; n], vec![0.; n], vec![0.; n], vec![0.; n], false, 0);
    };
    let x = state.params;
    (
        x[..n].to_vec(),
        x[n..2 * n].to_vec(),
        x[2 * n..3 * n].to_vec(),
        x[3 * n..].to_vec(),
        state.error <= tolerance,
        state.iterations,
    )
}

#[cfg(test)]
mod tests {
    use super::super::me::fit_strength_cost_poisson_coordinates;
    use super::*;

    #[test]
    fn w_newton_recovers_strengths_small() {
        let s_out = vec![10.0, 20.0, 30.0];
        let s_in = vec![15.0, 25.0, 20.0];
        let cx = vec![0.0, 3.0, 0.0];
        let cy = vec![0.0, 0.0, 4.0];
        let target_cost = 80.0;
        let opts = CostFitOptions {
            self_loops: true,
            tolerance: 1e-2,
            max_iterations: 5000,
        };
        let fit = fit_strength_cost_w_newton(&s_out, &s_in, &cx, &cy, target_cost, 1, &opts);
        eprintln!(
            "W Newton: converged={} iters={} gamma={}",
            fit.converged, fit.iterations, fit.gamma
        );
        eprintln!("  max_err after {} iters", fit.iterations);
        assert!(
            fit.converged,
            "W Newton did not converge, gamma={}",
            fit.gamma
        );
    }

    #[test]
    fn w_newton_differs_from_me() {
        let s_out = vec![10.0, 20.0, 30.0];
        let s_in = vec![15.0, 25.0, 20.0];
        let cx = vec![0.0, 3.0, 0.0];
        let cy = vec![0.0, 0.0, 4.0];
        let target_cost = 100.0;
        let opts = CostFitOptions {
            self_loops: true,
            tolerance: 1e-2,
            max_iterations: 5000,
        };
        let me = fit_strength_cost_poisson_coordinates(&s_out, &s_in, &cx, &cy, target_cost, &opts);
        let w = fit_strength_cost_w_newton(&s_out, &s_in, &cx, &cy, target_cost, 1, &opts);
        assert!(me.converged, "ME did not converge");
        assert!(w.converged, "W Newton did not converge");
        let diff = (me.gamma - w.gamma).abs();
        assert!(
            diff > 1e-4,
            "ME and W should differ: me={} w={}",
            me.gamma,
            w.gamma
        );
    }
    #[test]
    fn w_newton_fixed_strength_no_cost() {
        let s_out = vec![10.0, 20.0, 30.0];
        let s_in = vec![15.0, 25.0, 20.0];
        let opts = CostFitOptions {
            self_loops: true,
            tolerance: 1e-2,
            max_iterations: 5000,
        };
        let fit = fit_strength_w_newton(&s_out, &s_in, 1, &opts);
        assert!(fit.converged, "W fixed-strength Newton did not converge");
        assert!((fit.gamma).abs() < 1e-10, "gamma should be 0 for no-cost");
        // Verify strengths
        let n = 3;
        for (i, &expected) in s_out.iter().enumerate() {
            let mut pred = 0.0;
            for j in 0..n {
                let r = (-fit.x[i].ln()) + (-fit.y[j].ln());
                pred += w_mean(r.max(1e-10), 1);
            }
            assert!(
                (pred - expected).abs() < 0.5,
                "s_out[{i}]: expected {expected}, got {pred}"
            );
        }
    }

    #[test]
    fn w_strength_edges_recovers_moments_n10() {
        use crate::constraints::mask::PairMask;
        use crate::fitting::{
            types::WFitStatus, w::fit_strength_edges_geometric, w::w_occupation, w::w_zip_mean,
            WConicFitOptions,
        };
        let n = 10;
        let layers = 1u32;
        let x: Vec<f64> = (0..n).map(|i| 0.1 + 0.8 * (i as f64 / n as f64)).collect();
        let y: Vec<f64> = (0..n)
            .map(|j| 0.15 + 0.7 * ((n - 1 - j) as f64 / n as f64))
            .collect();
        let lam = 1.0_f64;
        let mask = PairMask::from_self_loops(n, false);
        let mut s_out = vec![0.0; n];
        let mut s_in = vec![0.0; n];
        let mut te = 0.0;
        for i in 0..n {
            for j in 0..n {
                if mask.is_masked(i, j) {
                    continue;
                }
                let q = x[i] * y[j];
                let r = -(q.clamp(1e-15, 1.0 - 1e-15)).ln();
                let wt = w_zip_mean(lam, r, layers);
                let occ = w_occupation(lam, r, layers);
                if wt.is_finite() {
                    s_out[i] += wt;
                    s_in[j] += wt;
                }
                if occ.is_finite() {
                    te += occ;
                }
            }
        }

        let unmasked = fit_strength_edges_geometric(
            &s_out,
            &s_in,
            te,
            WConicFitOptions {
                self_loops: false,
                tolerance: 1e-6,
                max_iterations: 1000,
            },
        );

        let new = fit_strength_edges_w_newton(&s_out, &s_in, te, layers, &mask, 1e-6, 1000);

        assert_eq!(unmasked.status, new.status);
        assert!(
            new.status == WFitStatus::Solved,
            "W Newton-CG SE must solve: status={:?}, edge_resid={}, max_s_resid={}",
            new.status,
            new.edge_residual,
            new.max_strength_residual
        );
    }
}
