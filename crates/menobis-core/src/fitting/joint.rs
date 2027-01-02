//! Matrix-free Newton solver for joint strength and support constraints.
//! Natural parameters are log x, log y, then log lambda or log z and log w.
//! With Z = 1 + v (A(q) - 1), derivatives of log Z in log q and log v
//! give E[T] and P(T > 0). The mixed derivative is E[T] (1 - P(T > 0)).
//! Scatter the resulting covariance blocks to apply the dual Hessian.
mod pcg;
use super::joint_profile::{self, Counters, Mode};
use super::{StrengthDegreeFitResult, StrengthEdgesFitResult};
use crate::constraints::mask::PairMask;

/// Warm-start budget for explicitly requested L-BFGS fits only.
pub(super) fn lbfgs_budget(total: usize, n: usize) -> usize {
    let steps = total - (total / 2).min(30);
    if n <= 128 {
        steps.min(32)
    } else {
        steps
    }
}

#[derive(Clone, Copy)]
pub(super) enum Family {
    W(u32),
    B(u32),
    Me,
}

struct Cell {
    log_z: f64,
    mean: f64,
    var: f64,
    p: f64,
}

impl Family {
    /// Fit E = sum p_ij with the same free-pair initialization as a residual fit.
    pub(super) fn fit_edges(
        self,
        so: &[f64],
        si: &[f64],
        edges: f64,
        mask: &PairMask,
        tol: f64,
        budget: usize,
    ) -> StrengthEdgesFitResult {
        let n = mask.n();
        if so.len() == n
            && si.len() == n
            && edges > 0.
            && edges < mask.n_free() as f64
            && edges <= so.iter().sum::<f64>()
        {
            let target = [so, si, &[edges]].concat();
            let problem = Joint {
                n,
                family: self,
                mask,
                target,
            };
            if let Some(state) = problem.solve_on_face(tol, budget, &[]) {
                return state.edges_fit(n, tol);
            }
        }
        StrengthEdgesFitResult {
            x: vec![0.; n],
            y: vec![0.; n],
            lam: 0.,
            converged: false,
            iterations: 0,
        }
    }

    /// Fit row and column sums of p_ij alongside those of E[t_ij].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fit_degree(
        self,
        so: &[f64],
        si: &[f64],
        ko: &[f64],
        ki: &[f64],
        mask: &PairMask,
        tol: f64,
        budget: usize,
    ) -> StrengthDegreeFitResult {
        let n = mask.n();
        let margins = [so, si, ko, ki];
        if margins.iter().all(|v| v.len() == n) {
            let problem = Joint {
                n,
                family: self,
                mask,
                target: margins.concat(),
            };
            if let Some(state) = problem.solve_on_face(tol, budget, &[]) {
                return state.degree_fit(n, tol);
            }
        }
        StrengthDegreeFitResult {
            x: vec![0.; n],
            y: vec![0.; n],
            z: vec![0.; n],
            w: vec![0.; n],
            converged: false,
            iterations: 0,
        }
    }

    pub fn statistics(self, log_q: f64, log_v: f64) -> (f64, f64, f64) {
        match self.cell(log_q.exp(), log_v) {
            Some(cell) => (cell.log_z, cell.p, cell.mean),
            None => (f64::INFINITY, f64::NAN, f64::NAN),
        }
    }

    // On a face s=k or s=Mk, the only possible positive count is r.
    // The odds reduce to v*d(r)*q^r (u=v*q for the unit face).
    // If the endpoints force different positive counts only zero remains.
    fn restricted(self, q: f64, log_v: f64, left: u32, right: u32) -> Option<Cell> {
        if left == 0 && right == 0 {
            return self.cell(q, log_v);
        }
        if (left != 0 && right != 0 && left != right) || q == 0. {
            return Some(Cell {
                log_z: 0.,
                mean: 0.,
                var: 0.,
                p: 0.,
            });
        }
        let count = f64::from(left.max(right));
        let coefficient = match self {
            Self::B(m) | Self::W(m) if count == 1. => f64::from(m),
            _ => 1.,
        };
        let odds = log_v + coefficient.ln() + count * q.ln();
        let tail = (-odds.abs()).exp();
        let p = if odds > 0. {
            1. / (1. + tail)
        } else {
            tail / (1. + tail)
        };
        Some(Cell {
            log_z: odds.max(0.) + tail.ln_1p(),
            mean: count * p,
            var: count * count * p * (1. - p),
            p,
        })
    }

    pub(super) fn probability(self, q: f64, v: f64, left: u32, right: u32) -> Option<f64> {
        self.restricted(q, v.ln(), left, right).map(|cell| cell.p)
    }

    // For the unmodified law compute log partition, mean and E[T²]/E[T].
    // Reweighting the positive counts leaves the last ratio unchanged.
    fn cell(self, q: f64, log_v: f64) -> Option<Cell> {
        if !q.is_finite() || log_v.is_nan() || log_v == f64::INFINITY {
            return None;
        }
        let (log_a, base, ratio) = match self {
            Self::W(m) => {
                if q >= 1. {
                    return None;
                }
                let m = f64::from(m);
                let t = q / (1. - q);
                (-m * (-q).ln_1p(), m * t, 1. + (m + 1.) * t)
            }
            Self::B(m) => {
                let m = f64::from(m);
                let t = q / (1. + q);
                (m * q.ln_1p(), m * t, 1. + (m - 1.) * t)
            }
            Self::Me => (q, q, 1. + q),
        };
        let h = -(-log_a).exp_m1();
        if h == 0. || log_v == f64::NEG_INFINITY {
            return Some(Cell {
                log_z: 0.,
                mean: 0.,
                var: 0.,
                p: 0.,
            });
        }
        let odds = log_v + log_a + h.ln();
        let tail = (-odds.abs()).exp();
        let p = if odds > 0. {
            1. / (1. + tail)
        } else {
            tail / (1. + tail)
        };
        let mean = p * (base / h);
        Some(Cell {
            log_z: odds.max(0.) + tail.ln_1p(),
            mean,
            var: mean * (ratio - mean).max(0.),
            p,
        })
    }
}

pub(super) struct Joint<'a> {
    pub n: usize,
    pub target: Vec<f64>,
    pub mask: &'a PairMask,
    pub family: Family,
}

pub(super) struct State {
    pub params: Vec<f64>,
    pub grad: Vec<f64>,
    diag: Vec<f64>,
    cross: Vec<f64>,
    pub objective: f64,
    pub error: f64,
    pub max_q: f64,
    pub iterations: usize,
}

impl State {
    pub fn degree_fit(self, n: usize, tol: f64) -> StrengthDegreeFitResult {
        let v = self.params;
        StrengthDegreeFitResult {
            x: v[..n].to_vec(),
            y: v[n..2 * n].to_vec(),
            z: v[2 * n..3 * n].to_vec(),
            w: v[3 * n..].to_vec(),
            converged: self.error <= tol,
            iterations: self.iterations,
        }
    }

    pub fn edges_fit(self, n: usize, tol: f64) -> StrengthEdgesFitResult {
        let v = self.params;
        StrengthEdgesFitResult {
            x: v[..n].to_vec(),
            y: v[n..2 * n].to_vec(),
            lam: v[2 * n],
            converged: self.error <= tol,
            iterations: self.iterations,
        }
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

impl Joint<'_> {
    fn degree(&self) -> bool {
        self.target.len() == 4 * self.n
    }

    fn pairs(&self, mut visit: impl FnMut(usize, usize, usize, Option<usize>)) {
        let n = self.n;
        for i in 0..n {
            if self.target[i] == 0. {
                continue;
            }
            for j in 0..n {
                if self.target[n + j] == 0. || self.mask.is_masked(i, j) {
                    continue;
                }
                if self.degree() {
                    visit(i, n + j, 2 * n + i, Some(3 * n + j));
                } else {
                    visit(i, n + j, 2 * n, None);
                }
            }
        }
    }

    fn initial(&self, layers: u32) -> Vec<f64> {
        let n = self.n;
        let mut count = 0usize;
        self.pairs(|_, _, _, _| count += 1);
        let edges = self.target[2 * n..].iter().sum::<f64>() / if self.degree() { 2. } else { 1. };
        let excess = (self.target[..n].iter().sum::<f64>() / edges.max(1e-20) - 1.).max(0.);
        let m = f64::from(layers);
        let q = (excess / (excess + m)).clamp(1e-4, 0.98);
        let density = (edges / count.max(1) as f64).clamp(1e-6, 1. - 1e-6);
        let log_a = -m * (-q).ln_1p();
        let log_v = (density / (1. - density)).ln() - log_a - (-(-log_a).exp_m1()).ln();
        let mut theta = vec![if self.degree() { log_v / 2. } else { log_v }; self.target.len()];
        theta[..2 * n].fill(q.ln() / 2.);
        theta
    }

    // Stream the same pair covariances for the diagonal and Hessian products.
    // Evaluate at actual rounded multipliers, including the final certificate.
    fn evaluate(&self, theta: &[f64], iterations: usize, limits: &[u32]) -> Option<State> {
        let params: Vec<_> = theta
            .iter()
            .zip(&self.target)
            .map(|(t, s)| if *s == 0. { 0. } else { t.exp() })
            .collect();
        if params.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut state = State {
            params,
            grad: self.target.iter().map(|s| -s).collect(),
            diag: vec![0.; theta.len()],
            cross: if self.degree() && joint_profile::mode() == Mode::ReducedBlock {
                vec![0.; 2 * self.n]
            } else {
                Vec::new()
            },
            objective: 0.,
            error: 0.,
            max_q: 0.,
            iterations,
        };

        // Near convergence the Armijo decrement can be smaller than the
        // rounding error of a million successive additions. Compensate the
        // sum instead of relaxing the certificate or increasing the budget.
        let mut correction = 0.;
        let mut add = |value: f64, sum: &mut f64| {
            let term = value - correction;
            let next = *sum + term;
            correction = (next - *sum) - term;
            *sum = next;
        };
        for (&log_multiplier, &target) in theta.iter().zip(&self.target) {
            add(-log_multiplier * target, &mut state.objective);
        }
        self.pairs(|a, b, c, d| {
            let q = state.params[a] * state.params[b];
            let v = state.params[c] * d.map_or(1., |k| state.params[k]);
            let Some(Cell {
                p,
                mean,
                var,
                log_z,
            }) = self.family.restricted(
                q,
                v.ln(),
                limits.get(a).copied().unwrap_or(0),
                limits.get(b).copied().unwrap_or(0),
            )
            else {
                state.objective = f64::INFINITY;
                return;
            };
            state.max_q = state.max_q.max(q);
            add(log_z, &mut state.objective);
            if !state.cross.is_empty() {
                let covariance = mean * (1. - p);
                state.cross[a] += covariance;
                state.cross[b] += covariance;
            }
            for k in [a, b] {
                state.grad[k] += mean;
                state.diag[k] += var;
            }
            for k in std::iter::once(c).chain(d) {
                state.grad[k] += p;
                state.diag[k] += p * (1. - p);
            }
        });
        if !state.objective.is_finite() {
            return None;
        }
        for (g, t) in state.grad.iter().zip(&self.target) {
            if !g.is_finite() {
                return None;
            }
            state.error = state.error.max(g.abs() / t.max(1.));
        }
        Some(state)
    }

    fn product(&self, state: &State, dir: &[f64], out: &mut [f64], limits: &[u32]) {
        let x = &state.params;

        self.pairs(|a, b, c, d| {
            let q = x[a] * x[b];
            let v = x[c] * d.map_or(1., |k| x[k]);
            let Cell { mean, var, p, .. } = self
                .family
                .restricted(
                    q,
                    v.ln(),
                    limits.get(a).copied().unwrap_or(0),
                    limits.get(b).copied().unwrap_or(0),
                )
                .expect("validated pair");
            let cov = mean * (1. - p);
            let u = dir[a] + dir[b];
            let w = dir[c] + d.map_or(0., |k| dir[k]);
            let ds = var * u + cov * w;
            let dk = cov * u + p * (1. - p) * w;
            out[a] += ds;
            out[b] += ds;
            out[c] += dk;
            if let Some(k) = d {
                out[k] += dk;
            }
        });
    }

    /// Start directly in log coordinates for ME/B and all compact masked fits.
    /// q = x_i y_j and v = z_i w_j (or lambda) give p = v G(q)/(1 + v G(q)).
    /// Seed the support multiplier with empirical odds and let Newton adjust both.
    pub(super) fn solve_on_face(&self, tol: f64, budget: usize, limits: &[u32]) -> Option<State> {
        let n = self.n;
        let edges = if self.degree() {
            self.target[2 * n..3 * n].iter().sum::<f64>()
        } else {
            self.target[2 * n]
        };
        let density = (edges / self.mask.n_free().max(1) as f64).clamp(1e-8, 1. - 1e-8);
        let q = match self.family {
            Family::Me => 1.,
            Family::B(0) | Family::W(0) => return None,
            Family::B(m) => 1. / f64::from(m),
            Family::W(m) => {
                let excess = self.target[..n].iter().sum::<f64>() / edges - 1.;
                (excess / (excess + f64::from(m))).clamp(0.01, 0.9)
            }
        };
        let v = (density / (1. - density)).ln();
        let mut theta = vec![if self.degree() { v / 2. } else { v }; self.target.len()];
        theta[..2 * n].fill(q.ln() / 2.);
        self.refine_on_face(theta, tol, 0, budget, limits)
    }

    pub fn solve(&self, tol: f64, budget: usize) -> Option<State> {
        let Family::W(m) = self.family else {
            return None;
        };
        self.refine(self.initial(m), tol, 0, budget)
    }

    pub fn refine(&self, theta: Vec<f64>, tol: f64, used: usize, budget: usize) -> Option<State> {
        self.refine_on_face(theta, tol, used, budget, &[])
    }

    pub(super) fn refine_on_face(
        &self,
        mut theta: Vec<f64>,
        tol: f64,
        used: usize,
        budget: usize,
        limits: &[u32],
    ) -> Option<State> {
        let coords = pcg::Coordinates::new(self, limits, joint_profile::mode());
        let mut stats = Counters {
            variables: theta.len(),
            active: coords.len(),
            evaluations: 1,
            ..Counters::default()
        };
        let Some(mut state) = self.evaluate(&theta, used, limits) else {
            joint_profile::record(stats);
            return None;
        };
        while state.error > tol && state.iterations < budget {
            let step = self.direction(&state, limits, &coords, &mut stats);
            let slope = dot(&state.grad, &step);
            if slope >= 0. || !slope.is_finite() {
                break;
            }
            let mut scale = 10. / step.iter().fold(10_f64, |m, v| m.max(v.abs()));
            let mut trial = theta.clone();
            let slack = 64. * f64::EPSILON * (1. + state.objective.abs());
            let mut accepted = false;
            for _ in 0..48 {
                for i in 0..theta.len() {
                    trial[i] = theta[i] + scale * step[i];
                }
                stats.evaluations += 1;
                if let Some(candidate) = self.evaluate(&trial, state.iterations + 1, limits) {
                    let delta = candidate.objective - state.objective;
                    if delta <= 1e-4 * scale * slope
                        || (delta <= slack && candidate.error < state.error)
                    {
                        stats.steps += 1;
                        state = candidate;
                        theta = trial;
                        accepted = true;
                        break;
                    }
                }
                stats.rejected += 1;
                scale *= 0.5;
            }
            if !accepted {
                break;
            }
        }
        joint_profile::record(stats);
        Some(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_covariance_matches_directional_derivative() {
        let mask = PairMask::new(3, false, &[0], &[1]);
        for family in [Family::W(1), Family::W(3), Family::Me, Family::B(4)] {
            for dim in [7, 12] {
                let model = Joint {
                    n: 3,
                    mask: &mask,
                    family,
                    target: vec![1.; dim],
                };
                let dir: Vec<_> = (0..dim).map(|k| (k as f64).cos()).collect();
                let eval = |t: f64| {
                    let theta: Vec<_> = dir.iter().map(|d| -0.5 + t * d).collect();
                    model.evaluate(&theta, 0, &[]).unwrap()
                };
                let eps = 1e-5;
                let (left, right) = (eval(-eps), eval(eps));
                let mut hv = vec![0.; dim];
                let state = eval(0.);
                model.product(&state, &dir, &mut hv, &[]);
                let slope = (right.objective - left.objective) / (2. * eps);
                assert!((slope - dot(&state.grad, &dir)).abs() < 1e-7);
                for (i, &value) in hv.iter().enumerate() {
                    let diff = (right.grad[i] - left.grad[i]) / (2. * eps);
                    assert!((diff - value).abs() < 1e-7);
                }
            }
        }
    }

    #[test]
    fn mixed_faces_remove_only_redundant_coordinates() {
        // B(2), q=v=1. The first margin allows 0 or 1, the second
        // allows 0 or 2, the last is unrestricted. Opposite faces give 0.
        let mask = PairMask::from_self_loops(3, true);
        let s = [4. / 3., 2., 8. / 3.];
        let k = [4. / 3., 1., 23. / 12.];
        let model = Joint {
            n: 3,
            family: Family::B(2),
            mask: &mask,
            target: [s, s, k, k].concat(),
        };
        let limits = [1, 2, 0, 1, 2, 0];
        let init = vec![-0.2; 12];
        for mode in [
            Mode::FullDiagonal,
            Mode::ReducedDiagonal,
            Mode::ReducedBlock,
        ] {
            let (result, stats) = joint_profile::measure(mode, || {
                model
                    .refine_on_face(init.clone(), 1e-9, 0, 60, &limits)
                    .unwrap()
            });
            assert!(result.error < 1e-9);
            assert_eq!(
                stats.active,
                if mode == Mode::FullDiagonal { 12 } else { 8 }
            );
            assert_eq!(stats.evaluations, 1 + stats.steps + stats.rejected);
            assert_eq!(stats.steps, result.iterations);
            assert!(stats.products >= stats.steps);
            assert_eq!(stats.blocks > 0, mode == Mode::ReducedBlock);
            if mode != Mode::FullDiagonal {
                for i in [0, 1, 3, 4] {
                    assert_eq!(result.params[i], init[i].exp());
                }
            }
        }
        assert_eq!(joint_profile::mode(), Mode::ReducedBlock);
    }

    #[test]
    fn extreme_odds_are_not_automatically_saturated() {
        let (_, p, mean) = Family::Me.statistics(100_f64.ln(), -100.);
        assert!((p - 0.5).abs() < 1e-12);
        assert!((mean - 50.).abs() < 1e-10);
        let (log_z, p, mean) = Family::B(2048).statistics(0., 0.);
        assert!(log_z.is_finite());
        assert_eq!(p, 1.);
        assert_eq!(mean, 1024.);
        let r = std::f64::consts::LN_2;
        assert_eq!(super::super::w::w_occupation(1., r, 2048), 1.);
        assert!((super::super::w::w_zip_mean(1., r, 2048) - 2048.).abs() < 1e-9);
    }
}
