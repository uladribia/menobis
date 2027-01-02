//! Strength margins and optional cost as a single exponential-family dual.
//! Natural coordinates are log x, log y and -gamma. The Hessian is a
//! weighted incidence product with Var(t_ij) as the weight.
use super::{
    joint::{
        newton::{self, Dual},
        pcg::Coordinates,
        Family, State,
    },
    StrengthCostFitResult,
};
use crate::constraints::mask::PairMask;

struct Margins<'a> {
    family: Family,
    target: Vec<f64>,
    mask: &'a PairMask,
    xy: Option<(&'a [f64], &'a [f64])>,
}

impl Margins<'_> {
    fn pairs(&self, mut visit: impl FnMut(usize, usize, f64)) {
        let n = self.mask.n();
        let mut skip = vec![false; n];
        for i in 0..n {
            if self.target[i] == 0. {
                continue;
            }
            let excluded = self.mask.masked_cols_in_row(i);
            for &j in excluded {
                skip[j] = true;
            }
            for (j, &blocked) in skip.iter().enumerate() {
                if blocked || self.target[n + j] == 0. {
                    continue;
                }
                let d = self.xy.map_or(0., |(x, y)| {
                    let dx = x[i] - x[j];
                    let dy = y[i] - y[j];
                    let sq = dx * dx + dy * dy;
                    if sq.is_finite() {
                        sq.sqrt()
                    } else {
                        dx.hypot(dy)
                    }
                });
                visit(i, n + j, d);
            }
            for &j in excluded {
                skip[j] = false;
            }
        }
    }

    // ME without cost factorizes. Subtract the masked entries on each axis.
    fn poisson(&self, x: &[f64], v: Option<&[f64]>, out: &mut [f64]) {
        let n = self.mask.n();
        let factors: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, a)| a * v.map_or(1., |p| p[i]))
            .collect();
        let (a, b) = factors.split_at(n);
        let sa = a.iter().sum();
        let sb = b.iter().sum();
        for i in 0..n {
            out[i] += x[i] * self.mask.free_row_sum(i, b, sb);
            out[n + i] += x[n + i] * self.mask.free_col_sum(i, a, sa);
        }
    }

    fn cells(&self, x: &[f64], mut visit: impl FnMut(usize, usize, f64, f64, f64, f64, f64)) {
        let cost = x.get(2 * self.mask.n()).copied();
        self.pairs(|i, j, d| {
            // q = x_i y_j exp(-gamma d_ij). The first two log derivatives
            // of log A are ME: q,q, B: Mq/(1+q), Mq/(1+q)^2 and W with minus.
            let q = x[i] * x[j] * cost.map_or(1., |c| (c * d).exp());
            let (mean, var, log_z) = match self.family {
                Family::Me => (q, q, q),
                Family::B(m) => {
                    let mu = f64::from(m) * (q / (1. + q));
                    (mu, mu / (1. + q), f64::from(m) * q.ln_1p())
                }
                Family::W(m) => {
                    let mu = f64::from(m) * q / (1. - q);
                    (mu, mu / (1. - q), -f64::from(m) * (-q).ln_1p())
                }
            };
            visit(i, j, d, mean, var, log_z, q);
        });
    }
}
impl Dual for Margins<'_> {
    fn evaluate(&self, t: &[f64], iterations: usize) -> Option<State> {
        let k = 2 * self.mask.n();
        let mut s = State {
            params: t
                .iter()
                .enumerate()
                .map(|(i, &a)| {
                    if i == k {
                        a
                    } else if self.target[i] == 0. {
                        0.
                    } else {
                        a.exp()
                    }
                })
                .collect(),
            grad: self.target.iter().map(|v| -v).collect(),
            diag: vec![0.; t.len()],
            rounding_scale: t.iter().zip(&self.target).map(|(a, b)| (a * b).abs()).sum(),
            iterations,
            ..State::default()
        };
        if !s.params.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut compensation = 0.;
        for (a, b) in t.iter().zip(&self.target) {
            let term = -a * b - compensation;
            let next = s.objective + term;
            compensation = (next - s.objective) - term;
            s.objective = next;
        }
        if self.xy.is_none() && matches!(self.family, Family::Me) {
            self.poisson(&s.params, None, &mut s.diag);
            s.objective += s.diag[..k / 2].iter().sum::<f64>();
            for (g, m) in s.grad.iter_mut().zip(&s.diag) {
                *g += m;
            }
        } else {
            self.cells(&s.params, |i, j, d, mu, var, z, q| {
                if matches!(self.family, Family::W(_)) {
                    s.max_q = s.max_q.max(q);
                }
                let y = z - compensation;
                let next = s.objective + y;
                compensation = (next - s.objective) - y;
                s.objective = next;
                for u in [i, j] {
                    s.grad[u] += mu;
                    s.diag[u] += var;
                }
                if self.xy.is_some() {
                    s.grad[k] += mu * d;
                    s.diag[k] += var * d * d;
                }
            });
        }
        if matches!(self.family, Family::W(_)) {
            s.domain_margin = Some(1. - s.max_q);
        }
        if !s.objective.is_finite() {
            return None;
        }
        for ((g, a), h) in s.grad.iter().zip(&self.target).zip(&s.diag) {
            if !g.is_finite() || !h.is_finite() || *h < 0. {
                return None;
            }
            // Binary and binomial margins promise absolute accuracy after peeling.
            let scale = if self.xy.is_none() && matches!(self.family, Family::B(_)) {
                1.
            } else {
                a.max(1.)
            };
            s.error = s.error.max(g.abs() / scale);
        }
        Some(s)
    }
    fn product(&self, s: &State, p: &[f64], out: &mut [f64]) {
        if self.xy.is_none() && matches!(self.family, Family::Me) {
            self.poisson(&s.params, Some(p), out);
            for ((y, v), h) in out.iter_mut().zip(p).zip(&s.diag) {
                *y += v * h;
            }
            return;
        }
        let k = 2 * self.mask.n();
        let c = p.get(k).copied().unwrap_or(0.);
        self.cells(&s.params, |i, j, d, _, var, _, _| {
            let v = var * (p[i] + p[j] + d * c);
            out[i] += v;
            out[j] += v;
            if self.xy.is_some() {
                out[k] += d * v;
            }
        });
    }
    fn step_limit(&self, t: &[f64], p: &[f64]) -> f64 {
        let mut limit = f64::INFINITY;
        if matches!(self.family, Family::W(_)) {
            let k = 2 * self.mask.n();
            let c = t.get(k).copied().unwrap_or(0.);
            let dc = p.get(k).copied().unwrap_or(0.);
            self.pairs(|i, j, d| {
                let slope = p[i] + p[j] + dc * d;
                if slope > 0. {
                    limit = limit.min(-(t[i] + t[j] + c * d) / slope)
                }
            });
        }
        limit
    }
}

pub(super) fn fit(
    family: Family,
    rows: &[f64],
    cols: &[f64],
    mask: &PairMask,
    cost: Option<(&[f64], &[f64], f64)>,
    tol: f64,
    budget: usize,
) -> StrengthCostFitResult {
    let n = mask.n();
    let failed = || StrengthCostFitResult {
        x: vec![0.; n],
        y: vec![0.; n],
        gamma: 0.,
        iterations: 0,
        converged: false,
    };
    if rows.len() != n
        || cols.len() != n
        || rows.iter().chain(cols).any(|s| !s.is_finite() || *s < 0.)
        || matches!(family, Family::B(0) | Family::W(0))
    {
        return failed();
    }
    let mut target = [rows, cols].concat();
    let sum = rows.iter().sum::<f64>().max(1.);
    let mut theta: Vec<_> = target
        .iter()
        .map(|&s| {
            if s == 0. {
                return 0.;
            }
            match family {
                Family::Me => (s / sum.sqrt()).ln(),
                Family::B(m) => (s / (sum * f64::from(m)).sqrt()).ln(),
                Family::W(m) => -0.5 * (f64::from(m) * n as f64 / s).ln_1p(),
            }
        })
        .collect();
    if let Some((x, y, c)) = cost {
        if x.len() != n || y.len() != n || !c.is_finite() || c < 0. {
            return failed();
        }
        target.push(c);
        theta.push(0.);
    }
    let coords = Coordinates::margins(mask, &target);
    let model = Margins {
        family,
        target,
        mask,
        xy: cost.map(|(x, y, _)| (x, y)),
    };
    let Some(s) = newton::solve(&model, theta, coords, tol, 0, budget) else {
        return failed();
    };
    StrengthCostFitResult {
        x: s.params[..n].to_vec(),
        y: s.params[n..2 * n].to_vec(),
        gamma: -s.params.get(2 * n).copied().unwrap_or(0.),
        converged: s.error <= tol,
        iterations: s.iterations,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    #[test]
    fn masked_log_partition_derivatives_are_symmetric_and_psd() {
        let mask = PairMask::new(4, false, &[0, 2], &[1, 0]);
        let x = [0., 0.5, 1., 2.];
        let y = [2., 0., 1., 1.5];
        for family in [
            Family::Me,
            Family::W(1),
            Family::W(4),
            Family::B(1),
            Family::B(7),
        ] {
            for cost in [false, true] {
                let n = 8 + usize::from(cost);
                let m = Margins {
                    family,
                    mask: &mask,
                    xy: cost.then_some((&x, &y)),
                    target: vec![1.; n],
                };
                for phase in 0..8 {
                    let u: Vec<_> = (0..n).map(|i| ((i + phase) as f64).cos()).collect();
                    let v: Vec<_> = (0..n).map(|i| ((2 * i + phase) as f64).sin()).collect();
                    let eval = |a: f64| {
                        let t: Vec<_> = u
                            .iter()
                            .zip(&v)
                            .map(|(i, j)| -0.8 + 0.25 * i + a * j)
                            .collect();
                        m.evaluate(&t, 0).unwrap()
                    };
                    let s = eval(0.);
                    let mut hu = vec![0.; n];
                    let mut hv = vec![0.; n];
                    m.product(&s, &u, &mut hu);
                    m.product(&s, &v, &mut hv);
                    assert!(dot(&v, &hv) >= -1e-12);
                    assert!((dot(&v, &hu) - dot(&u, &hv)).abs() < 1e-10);
                    let h = 1e-5;
                    let (l, r) = (eval(-h), eval(h));
                    assert!(
                        ((r.objective - l.objective) / (2. * h) - dot(&s.grad, &v)).abs() < 1e-7
                    );
                    for (i, &d) in hv.iter().enumerate() {
                        assert!(((r.grad[i] - l.grad[i]) / (2. * h) - d).abs() < 1e-7);
                    }
                }
            }
        }
    }

    #[test]
    fn w_step_limit_excludes_frozen_poles() {
        let mask = PairMask::new(2, true, &[0], &[0]);
        let m = Margins {
            family: Family::W(4),
            mask: &mask,
            xy: None,
            target: vec![1.; 4],
        };
        let t = [-0.01, -1., -0.01, -1.];
        let p = [1., 0., 1., 0.];
        let bound = m.step_limit(&t, &p);
        assert!((bound - 1.01).abs() < 1e-12);
        let eval = |a: f64| m.evaluate(&[t[0] + a, -1., t[2] + a, -1.], 1);
        assert!(eval(0.995 * bound).is_some());
        assert!(eval(1.001 * bound).is_none());
    }
}
