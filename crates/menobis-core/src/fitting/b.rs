//! Binary and binomial fitting routines.

use super::joint::Family;
use super::{StrengthDegreeFitResult, StrengthEdgesFitResult};
use crate::constraints::mask::PairMask;
use std::collections::VecDeque;

/// Residual multipliers with (removal step, layer probability) for rows
/// followed by columns. Step zero is free. The earlier endpoint fixes a pair.
#[derive(Debug, Clone)]
pub struct BinomialFit {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub boundary: Vec<(usize, f64)>,
    pub converged: bool,
    pub iterations: usize,
    pub feasible: bool,
}

impl BinomialFit {
    /// Occupation probability of one layer on an allowed pair.
    pub fn probability(&self, i: usize, j: usize) -> f64 {
        fixed_probability(&self.boundary, self.x.len(), i, j)
            .unwrap_or_else(|| binary_probability(self.x[i], self.y[j]))
    }
}

pub(crate) fn fixed_probability(
    order: &[(usize, f64)],
    n: usize,
    i: usize,
    j: usize,
) -> Option<f64> {
    if order.is_empty() {
        return None;
    }
    let (a, b) = (order[i], order[n + j]);
    let first = if b.0 == 0 || (a.0 != 0 && a.0 < b.0) {
        a
    } else {
        b
    };
    (first.0 != 0).then_some(first.1)
}

pub(crate) fn binary_probability(x: f64, y: f64) -> f64 {
    let z = x * y;
    if z > 1. {
        1. / (1. + 1. / z)
    } else {
        z / (1. + z)
    }
}

#[must_use]
pub fn balance_degree_bernoulli(
    degree_out: &[f64],
    degree_in: &[f64],
    self_loops: bool,
    tolerance: f64,
    max_iterations: usize,
) -> BinomialFit {
    balance_strength_binomial(
        degree_out,
        degree_in,
        1,
        self_loops,
        tolerance,
        max_iterations,
    )
}

#[must_use]
pub fn balance_sparse_masked_degree_bernoulli(
    degree_out: &[f64],
    degree_in: &[f64],
    mask: &PairMask,
    tolerance: f64,
    max_iterations: usize,
) -> BinomialFit {
    balance_sparse_masked_strength_binomial(
        degree_out,
        degree_in,
        mask,
        1,
        tolerance,
        max_iterations,
    )
}

#[must_use]
pub fn balance_strength_binomial(
    strength_out: &[f64],
    strength_in: &[f64],
    layers: u32,
    self_loops: bool,
    tolerance: f64,
    max_iterations: usize,
) -> BinomialFit {
    let mask = PairMask::from_self_loops(strength_out.len(), self_loops);
    balance_sparse_masked_strength_binomial(
        strength_out,
        strength_in,
        &mask,
        layers,
        tolerance,
        max_iterations,
    )
}

// Remove a row/column once. Full margins consume M from each remaining
// incident margin, empty ones consume only capacity. Queue both changes.
fn peel(target: &mut [f64], mask: &PairMask, m: f64, order: &mut [(usize, f64)]) -> bool {
    let n = mask.n();
    let mut slots: Vec<_> = (0..n)
        .map(|i| n - mask.masked_cols_in_row(i).len())
        .chain((0..n).map(|j| n - mask.masked_rows_in_col(j).len()))
        .collect();
    let mut pending: VecDeque<_> = (0..2 * n).collect();
    let mut queued = vec![true; 2 * n];
    let mut step = 0;
    while let Some(k) = pending.pop_front() {
        queued[k] = false;
        let cap = m * slots[k] as f64;
        let roundoff = 16. * f64::EPSILON * m * n as f64;
        if !target[k].is_finite() || target[k] < -roundoff || target[k] > cap + roundoff {
            return false;
        }
        target[k] = target[k].clamp(0., cap);
        if slots[k] > 1 && target[k] > 0. && target[k] < cap {
            continue;
        }
        // A single remaining cell has known mean, not necessarily a fixed count.
        let mean = target[k].min(m);
        step += 1;
        order[k] = (step, mean / m);
        target[k] = 0.;
        for other in 0..n {
            let (i, j, l) = if k < n {
                (k, other, n + other)
            } else {
                (other, k - n, other)
            };
            if order[l].0 != 0 || mask.is_masked(i, j) {
                continue;
            }
            slots[l] -= 1;
            target[l] -= mean;
            if !queued[l] {
                pending.push_back(l);
                queued[l] = true;
            }
        }
    }
    true
}

#[must_use]
pub fn balance_sparse_masked_strength_binomial(
    strength_out: &[f64],
    strength_in: &[f64],
    mask: &PairMask,
    layers: u32,
    tolerance: f64,
    max_iterations: usize,
) -> BinomialFit {
    let n = mask.n();
    let m = f64::from(layers);
    let mut fit = BinomialFit {
        x: vec![0.; n],
        y: vec![0.; n],
        boundary: vec![(0, 0.); 2 * n],
        converged: false,
        iterations: 0,
        feasible: false,
    };
    let mut target = [strength_out, strength_in].concat();
    if layers == 0
        || strength_out.len() != n
        || strength_in.len() != n
        || !peel(&mut target, mask, m, &mut fit.boundary)
    {
        return fit;
    }
    fit.feasible = true;
    let (rows, cols) = target.split_at(n);
    if fit.boundary.iter().all(|k| k.0 == 0) {
        fit.boundary.clear();
    }
    let solved = super::margins::fit(
        Family::B(layers),
        rows,
        cols,
        mask,
        None,
        tolerance,
        max_iterations,
    );
    fit.x = solved.x;
    fit.y = solved.y;
    fit.converged = solved.converged;
    fit.iterations = solved.iterations;
    fit
}

/// Fit B (Binomial) strength-edges using damped Newton-CG.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn fit_strength_edges_binomial(
    strength_out: &[f64],
    strength_in: &[f64],
    target_edges: f64,
    layers: u32,
    self_loops: bool,
    tolerance: f64,
    max_iterations: usize,
) -> StrengthEdgesFitResult {
    let n = strength_out.len();
    let mask = PairMask::from_self_loops(n, self_loops);
    Family::B(layers).fit_edges(
        strength_out,
        strength_in,
        target_edges,
        &mask,
        tolerance,
        max_iterations,
    )
}

#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn fit_strength_degree_binomial(
    strength_out: &[f64],
    strength_in: &[f64],
    degree_out: &[f64],
    degree_in: &[f64],
    layers: u32,
    self_loops: bool,
    tolerance: f64,
    max_iterations: usize,
) -> StrengthDegreeFitResult {
    let n = strength_out.len();
    let mask = PairMask::from_self_loops(n, self_loops);
    Family::B(layers).fit_degree(
        strength_out,
        strength_in,
        degree_out,
        degree_in,
        &mask,
        tolerance,
        max_iterations,
    )
}
