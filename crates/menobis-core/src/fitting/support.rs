//! Shared fitting support helpers.

/// Each likelihood gradient component is a moment residual. A hub or the
/// global edge count must not set the error allowance of a small node.
pub(super) fn moments_match(grad: &[f64], targets: &[f64], tol: f64) -> bool {
    grad.len() == targets.len()
        && grad
            .iter()
            .zip(targets)
            .all(|(g, t)| g.is_finite() && g.abs() <= tol * t.max(1.))
}

/// Check if total edges saturate the candidate pair space.
#[must_use]
#[allow(dead_code)]
pub(crate) fn is_edge_saturated(n: usize, target_edges: f64, self_loops: bool) -> bool {
    let capacity = if self_loops {
        (n * n) as f64
    } else {
        (n * n.saturating_sub(1)) as f64
    };
    target_edges >= capacity - 1e-9
}

/// Maximum absolute coordinate change between two same-length vectors.
#[must_use]
pub(crate) fn max_abs_delta(current: &[f64], previous: &[f64]) -> f64 {
    current
        .iter()
        .zip(previous.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max)
}

/// Maximum absolute coordinate change across two fitted multiplier pairs.
#[must_use]
pub(crate) fn max_pair_delta(x: &[f64], old_x: &[f64], y: &[f64], old_y: &[f64]) -> f64 {
    max_abs_delta(x, old_x).max(max_abs_delta(y, old_y))
}

/// Euclidean distance between projected XY coordinates of nodes i and j.
#[inline]
#[must_use]
pub(crate) fn coord_distance(coord_x: &[f64], coord_y: &[f64], i: usize, j: usize) -> f64 {
    (coord_x[i] - coord_x[j]).hypot(coord_y[i] - coord_y[j])
}
