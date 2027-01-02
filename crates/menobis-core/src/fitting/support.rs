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

/// Euclidean distance between projected XY coordinates of nodes i and j.
#[inline]
#[must_use]
pub(crate) fn coord_distance(coord_x: &[f64], coord_y: &[f64], i: usize, j: usize) -> f64 {
    (coord_x[i] - coord_x[j]).hypot(coord_y[i] - coord_y[j])
}
