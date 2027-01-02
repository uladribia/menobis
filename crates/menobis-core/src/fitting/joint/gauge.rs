//! Orthogonally remove endpoint shifts from the Newton direction.
//! On a reduced face log z absorbs r times the shift of log x.
use crate::constraints::mask::PairMask;

#[derive(Default)]
pub(super) struct Gauge(Vec<Vec<(usize, f64)>>);

impl Gauge {
    pub(super) fn build(mask: &PairMask, targets: &[f64], limits: &[u32], degree: bool) -> Self {
        let n = mask.n();
        let limit = |i: usize| limits.get(i).copied().unwrap_or(0);
        let mut rows: Vec<_> = (0..n).filter(|&i| targets[i] > 0.).collect();
        let mut cols: Vec<_> = (n..2 * n).filter(|&i| targets[i] > 0.).collect();
        let mut basis = Vec::new();
        // Search the complement of the sparse mask. A retained vertex
        // corresponds to a blocked pair, a removed one is visited once.
        while let Some(root) = rows.pop() {
            let mut queue = vec![root];
            let mut strength = Vec::new();
            let mut support = Vec::new();
            while let Some(a) = queue.pop() {
                let sign = if a < n { 1. } else { -1. };
                if degree {
                    support.push((2 * n + a, sign));
                }
                if limit(a) == 0 {
                    strength.push((a, sign));
                } else {
                    strength.push((2 * n + a, sign * f64::from(limit(a))));
                }
                let other = if a < n { &mut cols } else { &mut rows };
                other.retain(|&b| {
                    let blocked = mask.is_masked(a.min(b), a.max(b) - n)
                        || (limit(a) != 0 && limit(b) != 0 && limit(a) != limit(b));
                    if !blocked {
                        queue.push(b)
                    }
                    blocked
                });
            }
            if strength.len() < 2 {
                continue;
            }
            if degree {
                // Orthogonalize the strength gauge against the support gauge.
                let avg = strength
                    .iter()
                    .map(|&(i, v)| if i >= 2 * n { v.abs() } else { 0. })
                    .sum::<f64>()
                    / support.len() as f64;
                if avg != 0. {
                    for ((i, v), &(j, sign)) in strength.iter_mut().zip(&support) {
                        if *i == j {
                            *v -= avg * sign;
                        }
                    }
                    strength.extend(
                        support
                            .iter()
                            .filter(|(i, _)| limit(i - 2 * n) == 0)
                            .map(|&(i, v)| (i, -avg * v)),
                    );
                }
                basis.push(support);
            }
            basis.push(strength);
        }
        Self(basis)
    }

    pub(super) fn project(&self, step: &mut [f64]) {
        for axis in &self.0 {
            let norm = axis.iter().map(|(_, a)| a * a).sum::<f64>();
            if norm == 0. {
                continue;
            }
            let shift = axis.iter().map(|&(i, a)| a * step[i]).sum::<f64>() / norm;
            for &(i, a) in axis {
                step[i] -= shift * a;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn disconnected_components_have_independent_shifts() {
        let mask = PairMask::new(2, true, &[0, 1], &[1, 0]);
        let mut v = [1., 4., 3., -2., 5.];
        Gauge::build(&mask, &[1.; 4], &[], false).project(&mut v);
        assert_eq!(v, [2., 1., 2., 1., 5.]);
    }
}
