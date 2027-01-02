//! Multi-edge (ME/Poisson-family) fitting routines.

use super::joint::Family;
use super::{FitResult, StrengthCostFitResult, StrengthDegreeFitResult, StrengthEdgesFitResult};
use crate::constraints::mask::PairMask;

/// Fit exact grand-canonical ME fixed-strength-and-edge-count zero-inflated constraints.
///
/// Uses damped Newton-CG on the dual with 2N+1 parameters.
#[must_use]
pub fn balance_strength_edges_poisson(
    strength_out: &[f64],
    strength_in: &[f64],
    target_edges: f64,
    self_loops: bool,
    tolerance: f64,
    max_iterations: usize,
) -> StrengthEdgesFitResult {
    let n = strength_out.len();
    let mask = PairMask::from_self_loops(n, self_loops);
    Family::Me.fit_edges(
        strength_out,
        strength_in,
        target_edges,
        &mask,
        tolerance,
        max_iterations,
    )
}

/// Fit exact grand-canonical ME fixed-strength-degree zero-inflated constraints.
///
/// Uses damped Newton-CG on the zero-inflated Poisson dual.
///
/// Pair statistics:
/// E[t_ij] = v_ij * q_ij * exp(q_ij) / (1 + v_ij*(exp(q_ij)-1))
/// pi_ij = v_ij * (exp(q_ij)-1) / (1 + v_ij*(exp(q_ij)-1))
/// where q_ij = x_i*y_j and v_ij = z_i*w_j.
#[must_use]
pub fn balance_strength_degree_poisson(
    strength_out: &[f64],
    strength_in: &[f64],
    degree_out: &[f64],
    degree_in: &[f64],
    self_loops: bool,
    tolerance: f64,
    max_iterations: usize,
) -> StrengthDegreeFitResult {
    let n = strength_out.len();
    let mask = PairMask::from_self_loops(n, self_loops);
    Family::Me.fit_degree(
        strength_out,
        strength_in,
        degree_out,
        degree_in,
        &mask,
        tolerance,
        max_iterations,
    )
}

/// ME strength-degree occupation: v*(exp(q)-1) / (1 + v*(exp(q)-1)).
#[cfg(test)]
fn me_sd_occupation(q: f64, v: f64) -> f64 {
    me_sd_pair_statistics_from_values(q, v).0
}

/// Sparse-mask Newton-CG solver for ME strength-degree with frozen pairs.
#[must_use]
pub fn balance_sparse_masked_strength_degree_poisson(
    strength_out: &[f64],
    strength_in: &[f64],
    degree_out: &[f64],
    degree_in: &[f64],
    mask: &PairMask,
    tolerance: f64,
    max_iterations: usize,
) -> StrengthDegreeFitResult {
    Family::Me.fit_degree(
        strength_out,
        strength_in,
        degree_out,
        degree_in,
        mask,
        tolerance,
        max_iterations,
    )
}

#[cfg(test)]
fn me_sd_pair_statistics_from_values(q: f64, v: f64) -> (f64, f64) {
    if q <= 0.0 || v <= 0.0 {
        return (0.0, 0.0);
    }
    let exp_q = q.exp();
    let exp_q_m1 = q.exp_m1();
    if exp_q_m1 <= 0.0 {
        return (0.0, 0.0);
    }
    let v_g = v * exp_q_m1;
    let z = 1.0 + v_g;
    let occupation = v_g / z;
    let expected_weight = v * q * exp_q / z;
    (occupation, expected_weight)
}

/// ME strength-degree expected occ_num:
/// E[t_ij] = v * q * exp(q) / (1 + v * (exp(q) - 1))
/// where q = x_i * y_j, v = z_i * w_j
#[cfg(test)]
#[inline]
fn me_sd_expected_weight(q: f64, v: f64) -> f64 {
    me_sd_pair_statistics_from_values(q, v).1
}

/// Adjust free margins with the shared Newton solver.
#[must_use]
pub fn balance_sparse_masked_strength_poisson(
    strength_out: &[f64],
    strength_in: &[f64],
    mask: &PairMask,
    tolerance: f64,
    max_iterations: usize,
) -> FitResult {
    let r = super::margins::fit(
        super::joint::Family::Me,
        strength_out,
        strength_in,
        mask,
        None,
        tolerance,
        max_iterations,
    );
    super::FitResult {
        x: r.x,
        y: r.y,
        converged: r.converged,
        iterations: r.iterations,
    }
}

/// Iterative proportional fitting for ME fixed-strength without self-loops.
///
/// Delegates to [`balance_sparse_masked_strength_poisson`] with a self-loop-only mask.
#[must_use]
pub fn balance_strength_poisson(
    s_out: &[f64],
    s_in: &[f64],
    tolerance: f64,
    max_iterations: usize,
) -> FitResult {
    let mask = PairMask::from_self_loops(s_out.len(), false);
    balance_sparse_masked_strength_poisson(s_out, s_in, &mask, tolerance, max_iterations)
}

/// Fit fixed-strength Poisson ME model (both self-loops and no-self-loops).
///
/// With self-loops the solution is analytic: `x = s_out / sqrt(T)`,
/// `y = s_in / sqrt(T)`. Without self-loops uses iterative balancing.
#[must_use]
pub fn fit_strength_poisson(
    s_out: &[f64],
    s_in: &[f64],
    self_loops: bool,
    tolerance: f64,
    max_iterations: usize,
) -> FitResult {
    let total: f64 = s_out.iter().sum();
    if total <= 0.0 {
        return FitResult {
            x: vec![0.0; s_out.len()],
            y: vec![0.0; s_in.len()],
            converged: true,
            iterations: 0,
        };
    }
    if self_loops {
        let sqrt_t = total.sqrt();
        let x: Vec<f64> = s_out.iter().map(|&s| s / sqrt_t).collect();
        let y: Vec<f64> = s_in.iter().map(|&s| s / sqrt_t).collect();
        FitResult {
            x,
            y,
            converged: true,
            iterations: 0,
        }
    } else {
        balance_strength_poisson(s_out, s_in, tolerance, max_iterations)
    }
}

// ---------------------------------------------------------------------------
// ME strength-cost fitting
// ---------------------------------------------------------------------------

/// Strength-cost solver options.
pub struct CostFitOptions {
    pub self_loops: bool,
    pub tolerance: f64,
    pub max_iterations: usize,
}

/// Fit strength-cost using on-the-fly Euclidean distances from projected XY coordinates.
#[must_use]
pub fn fit_strength_cost_poisson_coordinates(
    strength_out: &[f64],
    strength_in: &[f64],
    coord_x: &[f64],
    coord_y: &[f64],
    target_cost: f64,
    opts: &CostFitOptions,
) -> StrengthCostFitResult {
    super::margins::fit(
        super::joint::Family::Me,
        strength_out,
        strength_in,
        &PairMask::from_self_loops(strength_out.len(), opts.self_loops),
        Some((coord_x, coord_y, target_cost)),
        opts.tolerance,
        opts.max_iterations,
    )
}

#[cfg(test)]
mod tests {
    use super::{
        balance_sparse_masked_strength_degree_poisson, balance_sparse_masked_strength_poisson,
        me_sd_expected_weight, me_sd_occupation, me_sd_pair_statistics_from_values,
    };
    use crate::constraints::mask::PairMask;

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn me_strength_degree_pair_statistics_match_hand_computed_values() {
        // Thesis ME zero-inflated formula:
        // G(q)=exp(q)-1, p=vG(q)/(1+vG(q)), E[t]=v q exp(q)/(1+vG(q)).
        let q = 0.4_f64;
        let v = 0.7_f64;
        let exp_q = q.exp();
        let expected_occupation = v * (exp_q - 1.0) / (1.0 + v * (exp_q - 1.0));
        let expected_weight = v * q * exp_q / (1.0 + v * (exp_q - 1.0));

        let (occupation, occ_num) = me_sd_pair_statistics_from_values(q, v);

        assert!((occupation - expected_occupation).abs() < 1e-14);
        assert!((occ_num - expected_weight).abs() < 1e-14);
        assert!((me_sd_occupation(q, v) - expected_occupation).abs() < 1e-14);
        assert!((me_sd_expected_weight(q, v) - expected_weight).abs() < 1e-14);
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn sparse_masked_strength_degree_recovers_regression_constraints() {
        let x = [0.25_f64, 0.125, 0.125];
        let y = [0.125_f64, 0.125, 0.125];
        let z = [0.125_f64, 0.125, 0.125];
        let w = [0.125_f64, 0.25, 0.25];
        let n = 3;
        let mask = PairMask::from_self_loops(n, true);
        let mut s_out = vec![0.0; n];
        let mut s_in = vec![0.0; n];
        let mut k_out = vec![0.0; n];
        let mut k_in = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                let q = x[i] * y[j];
                let v = z[i] * w[j];
                let occupation = me_sd_occupation(q, v);
                let occ_num = me_sd_expected_weight(q, v);
                k_out[i] += occupation;
                k_in[j] += occupation;
                s_out[i] += occ_num;
                s_in[j] += occ_num;
            }
        }

        let fit = balance_sparse_masked_strength_degree_poisson(
            &s_out, &s_in, &k_out, &k_in, &mask, 1e-8, 50000,
        );

        assert!(fit.converged);
        for i in 0..n {
            let mut row_s = 0.0;
            let mut row_k = 0.0;
            for j in 0..n {
                row_s += me_sd_expected_weight(fit.x[i] * fit.y[j], fit.z[i] * fit.w[j]);
                row_k += me_sd_occupation(fit.x[i] * fit.y[j], fit.z[i] * fit.w[j]);
            }
            assert!((row_s - s_out[i]).abs() < 1e-6);
            assert!((row_k - k_out[i]).abs() < 1e-6);
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn sparse_pair_mask_is_respected_by_strength_degree_solver() {
        let x = [0.3_f64, 0.2, 0.4];
        let y = [0.25_f64, 0.35, 0.2];
        let z = [0.4_f64, 0.3, 0.5];
        let w = [0.45_f64, 0.25, 0.35];
        let n = 3;
        let known_src = [0_u64];
        let known_tgt = [1_u64];
        let mask = PairMask::new(n, true, &known_src, &known_tgt);
        let mut s_out = vec![0.0; n];
        let mut s_in = vec![0.0; n];
        let mut k_out = vec![0.0; n];
        let mut k_in = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                if mask.is_masked(i, j) {
                    continue;
                }
                let q = x[i] * y[j];
                let v = z[i] * w[j];
                let occupation = me_sd_occupation(q, v);
                let occ_num = me_sd_expected_weight(q, v);
                k_out[i] += occupation;
                k_in[j] += occupation;
                s_out[i] += occ_num;
                s_in[j] += occ_num;
            }
        }

        let fit = balance_sparse_masked_strength_degree_poisson(
            &s_out, &s_in, &k_out, &k_in, &mask, 1e-8, 50000,
        );

        assert!(fit.converged);
        let masked_expected = me_sd_expected_weight(fit.x[0] * fit.y[1], fit.z[0] * fit.w[1]);
        assert!(masked_expected.is_finite());
        for i in 0..n {
            let row_s: f64 = (0..n)
                .filter(|&j| !mask.is_masked(i, j))
                .map(|j| me_sd_expected_weight(fit.x[i] * fit.y[j], fit.z[i] * fit.w[j]))
                .sum();
            let row_k: f64 = (0..n)
                .filter(|&j| !mask.is_masked(i, j))
                .map(|j| me_sd_occupation(fit.x[i] * fit.y[j], fit.z[i] * fit.w[j]))
                .sum();
            assert!((row_s - s_out[i]).abs() < 1e-6);
            assert!((row_k - k_out[i]).abs() < 1e-6);
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn sparse_masked_strength_recovers_constraints() {
        let s_out = vec![10.0, 20.0, 30.0, 15.0, 25.0];
        let s_in = vec![18.0, 12.0, 22.0, 28.0, 20.0];
        let known_src = vec![0u64, 2, 3];
        let known_tgt = vec![1u64, 4, 0];
        let n = 5;

        let mask = PairMask::new(n, false, &known_src, &known_tgt);
        let result = balance_sparse_masked_strength_poisson(&s_out, &s_in, &mask, 1e-12, 50000);

        assert!(result.converged);
        // Verify the solver converges and produces positive multipliers
        for i in 0..n {
            assert!(result.x[i] >= 0.0);
            assert!(result.y[i] >= 0.0);
        }
        // Verify constraint recovery (row sums over free pairs)
        for i in 0..n {
            let row_sum: f64 = (0..n)
                .filter(|&j| !mask.is_masked(i, j))
                .map(|j| result.x[i] * result.y[j])
                .sum();
            assert!(
                (row_sum - s_out[i]).abs() < 1e-6,
                "s_out[{i}]: expected {}, got {row_sum}",
                s_out[i]
            );
        }
        for j in 0..n {
            let col_sum: f64 = (0..n)
                .filter(|&i| !mask.is_masked(i, j))
                .map(|i| result.x[i] * result.y[j])
                .sum();
            assert!(
                (col_sum - s_in[j]).abs() < 1e-6,
                "s_in[{j}]: expected {}, got {col_sum}",
                s_in[j]
            );
        }
    }
}

#[cfg(test)]
mod unification_tests {
    use super::*;

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn balance_strength_poisson_recovers_constraints() {
        // Verify that balance_strength_poisson (now delegating to sparse)
        // correctly recovers the input strength sequences.
        let s_out = vec![10.0, 20.0, 30.0, 15.0, 25.0];
        let s_in = vec![18.0, 12.0, 22.0, 28.0, 20.0];
        let n = 5;

        let result = balance_strength_poisson(&s_out, &s_in, 1e-12, 50000);
        assert!(result.converged);

        // Row sums (no self-loops): sum_{j!=i} x[i]*y[j] == s_out[i]
        for i in 0..n {
            let row_sum: f64 = (0..n)
                .filter(|&j| j != i)
                .map(|j| result.x[i] * result.y[j])
                .sum();
            assert!(
                (row_sum - s_out[i]).abs() < 1e-6,
                "s_out[{i}]: expected {}, got {row_sum}",
                s_out[i]
            );
        }
        for j in 0..n {
            let col_sum: f64 = (0..n)
                .filter(|&i| i != j)
                .map(|i| result.x[i] * result.y[j])
                .sum();
            assert!(
                (col_sum - s_in[j]).abs() < 1e-6,
                "s_in[{j}]: expected {}, got {col_sum}",
                s_in[j]
            );
        }
    }
}
