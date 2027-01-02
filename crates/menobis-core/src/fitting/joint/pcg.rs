//! Packed PCG for H + D. H is always applied by streaming pairs.
use super::{dot, Counters, Joint, Mode, State};

pub(super) struct Coordinates {
    free: Vec<usize>,
    blocks: Vec<(usize, usize, usize)>,
}

impl Coordinates {
    pub(super) fn new(model: &Joint<'_>, limits: &[u32], mode: Mode) -> Self {
        // On a fixed-positive-weight face t = r I, only r log x + log z
        // is identifiable at this endpoint. Hold log x at its current value
        // and vary log z. The full gradient still certifies BOTH constraints.
        let reduce = model.degree() && mode != Mode::FullDiagonal;
        let mut free = Vec::with_capacity(model.target.len());
        let mut index = vec![None; model.target.len()];
        for (i, &target) in model.target.iter().enumerate() {
            if reduce && (target == 0. || limits.get(i).copied().unwrap_or(0) != 0) {
                continue;
            }
            index[i] = Some(free.len());
            free.push(i);
        }
        let mut blocks = Vec::new();
        if model.degree() && mode == Mode::ReducedBlock {
            for i in 0..2 * model.n {
                if let (Some(a), Some(b)) = (index[i], index[i + 2 * model.n]) {
                    blocks.push((i, a, b));
                }
            }
        }
        Self { free, blocks }
    }

    pub(super) fn len(&self) -> usize {
        self.free.len()
    }
}

// Factor a regularized 2x2 covariance by eliminating the strength coordinate.
// If the relative Schur complement is too small, retain diagonal scaling.
struct Block {
    a: usize,
    b: usize,
    ratio: f64,
    schur: f64,
}

impl Block {
    fn new(a: usize, b: usize, diag: &[f64], cov: f64) -> Option<Self> {
        let ratio = cov / diag[a];
        let schur = (-ratio).mul_add(cov, diag[b]);
        (schur.is_finite() && schur > 1e-10 * diag[b]).then_some(Self { a, b, ratio, schur })
    }
}

fn apply(diag: &[f64], blocks: &[Block], r: &[f64], out: &mut [f64]) {
    for ((z, &v), &d) in out.iter_mut().zip(r).zip(diag) {
        *z = v / d;
    }
    for &Block { a, b, ratio, schur } in blocks {
        out[b] = (-ratio).mul_add(r[a], r[b]) / schur;
        out[a] -= ratio * out[b];
    }
}

impl Joint<'_> {
    pub(super) fn direction(
        &self,
        state: &State,
        limits: &[u32],
        coords: &Coordinates,
        stats: &mut Counters,
    ) -> Vec<f64> {
        let size = coords.len();
        let mut step = vec![0.; size];
        let mut r: Vec<_> = coords.free.iter().map(|&i| -state.grad[i]).collect();
        let ridge: Vec<_> = coords
            .free
            .iter()
            .map(|&i| 1e-11 * state.diag[i].max(1.))
            .collect();
        let diag: Vec<_> = coords
            .free
            .iter()
            .zip(&ridge)
            .map(|(&i, s)| state.diag[i] + s)
            .collect();
        let blocks: Vec<_> = coords
            .blocks
            .iter()
            .filter_map(|&(i, a, b)| Block::new(a, b, &diag, state.cross[i]))
            .collect();
        stats.blocks += blocks.len();
        stats.fallbacks += coords.blocks.len() - blocks.len();
        let mut z = vec![0.; size];
        apply(&diag, &blocks, &r, &mut z);
        let mut p = z.clone();
        let mut rz = dot(&r, &z);
        let threshold = rz * state.error.clamp(1e-8, 1e-3);
        // H_reduced = E^T H E, where E inserts zeros in eliminated coordinates.
        // Reuse two O(N) scratch buffers and never materialize H.
        let mut full = vec![0.; self.target.len()];
        let mut hp = vec![0.; self.target.len()];
        for _ in 0..(2 * size).min(80) {
            if !rz.is_finite() || rz <= 0. {
                break;
            }
            hp.fill(0.);
            for (j, &i) in coords.free.iter().enumerate() {
                full[i] = p[j];
                hp[i] = ridge[j] * p[j];
            }
            self.product(state, &full, &mut hp, limits);
            stats.products += 1;
            let curvature: f64 = coords.free.iter().zip(&p).map(|(&i, v)| hp[i] * v).sum();
            if curvature <= 0. || !curvature.is_finite() {
                break;
            }
            let alpha = rz / curvature;
            for (j, &i) in coords.free.iter().enumerate() {
                step[j] += alpha * p[j];
                r[j] -= alpha * hp[i];
            }
            apply(&diag, &blocks, &r, &mut z);
            let next = dot(&r, &z);
            if next <= threshold || !next.is_finite() {
                break;
            }
            for i in 0..size {
                p[i] = z[i] + next / rz * p[i];
            }
            rz = next;
        }
        for (&i, v) in coords.free.iter().zip(step) {
            full[i] = v;
        }
        full
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_one_block_and_fall_back_on_rank_one() {
        let diag = [4., 1., 9., 1.];
        let r = [8., 4., -2., 7.];
        let mut z = [0.; 4];
        let block = Block::new(0, 2, &diag, 3.).unwrap();
        assert!(Block::new(1, 3, &diag, 1. - 1e-14).is_none());
        apply(&diag, &[block], &r, &mut z);
        assert!((4. * z[0] + 3. * z[2] - r[0]).abs() < 1e-13);
        assert!((3. * z[0] + 9. * z[2] - r[2]).abs() < 1e-13);
        assert_eq!((z[1], z[3]), (4., 7.));
    }
}
