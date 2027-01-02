//! Damped Newton on a convex dual. Only the linear system is regularized.
use super::{
    dot,
    joint_profile::{self, Counters, Stop},
    pcg::Coordinates,
    State,
};

pub(in crate::fitting) trait Dual {
    fn evaluate(&self, theta: &[f64], iteration: usize) -> Option<State>;
    fn product(&self, state: &State, p: &[f64], out: &mut [f64]);
    fn step_limit(&self, _theta: &[f64], _p: &[f64]) -> f64 {
        f64::INFINITY
    }
}

pub(in crate::fitting) fn solve(
    model: &impl Dual,
    mut theta: Vec<f64>,
    coords: Coordinates,
    tol: f64,
    used: usize,
    budget: usize,
) -> Option<State> {
    let mut stats = Counters {
        variables: theta.len(),
        active: coords.len(),
        evaluations: 1,
        regularization: 1e-11,
        min_curvature: f64::INFINITY,
        ..Counters::default()
    };
    let Some(mut state) = model.evaluate(&theta, used) else {
        stats.stop = Stop::InvalidStart;
        joint_profile::record(stats);
        return None;
    };
    let mut stale = 0;
    stats.stop = loop {
        if state.error <= tol {
            break Stop::Converged;
        }
        if state.iterations >= budget {
            break Stop::Budget;
        }
        let step = match coords.direction(model, &state, &mut stats) {
            Ok(v) => v,
            Err(reason) => break reason,
        };
        let slope = dot(&state.grad, &step);
        if !slope.is_finite() {
            break Stop::NonFinite;
        }
        if slope >= 0. {
            break Stop::Stalled;
        }
        stats.decrement = -slope;
        let norm = step.iter().fold(0_f64, |m, v| m.max(v.abs()));
        let bound = model.step_limit(&theta, &step);
        if bound.is_nan() || bound <= 0. {
            break Stop::Domain;
        }
        let mut scale = (10. / norm.max(10.)).min(0.995 * bound);
        let mut trial = theta.clone();
        // The linear and partition terms may almost cancel in saturated fits.
        let slack = 64. * f64::EPSILON * (1. + state.objective.abs() + state.rounding_scale);
        let mut accepted = None;
        for _ in 0..48 {
            for i in 0..theta.len() {
                trial[i] = theta[i] + scale * step[i];
            }
            stats.evaluations += 1;
            if let Some(next) = model.evaluate(&trial, state.iterations + 1) {
                let delta = next.objective - state.objective;
                if delta <= 1e-4 * scale * slope || (delta <= slack && next.error < state.error) {
                    accepted = Some((next, delta));
                    break;
                }
            }
            stats.rejected += 1;
            scale *= 0.5;
        }
        let Some((next, delta)) = accepted else {
            break Stop::LineSearch;
        };
        // PCG's Galerkin identity gives d'Hd = -g'd - d'Dd.
        let prediction = -scale * slope - 0.5 * scale * scale * stats.model_curvature;
        if prediction > slack {
            let ratio = -delta / prediction;
            if ratio < 0.25 {
                stats.regularization = (stats.regularization * 10.).min(1e-2)
            } else if ratio > 0.75 {
                stats.regularization = (stats.regularization * 0.25).max(1e-11)
            }
        }
        stale = if delta.abs() <= slack
            && next.error >= state.error
            && scale * norm <= f64::EPSILON.sqrt()
        {
            stale + 1
        } else {
            0
        };
        stats.steps += 1;
        state = next;
        theta = trial;
        if stale >= 3 && state.error > tol {
            break Stop::Stalled;
        }
    };
    stats.min_domain_margin = state.domain_margin;
    stats.error = state.error;
    stats.objective = state.objective;
    joint_profile::record(stats);
    Some(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use joint_profile::Mode;
    struct Quadratic(f64);
    impl Dual for Quadratic {
        fn evaluate(&self, x: &[f64], iterations: usize) -> Option<State> {
            let g = self.0 * x[0] - 1.;
            Some(State {
                grad: vec![g],
                diag: vec![self.0],
                params: x.to_vec(),
                objective: x[0] * (0.5 * self.0 * x[0] - 1.),
                error: g.abs(),
                iterations,
                ..State::default()
            })
        }
        fn product(&self, _: &State, p: &[f64], out: &mut [f64]) {
            out[0] += self.0 * p[0];
        }
    }
    #[test]
    fn curvature_and_budget_do_not_imply_success() {
        for (h, b, reason) in [
            (-1., 10, Stop::NegativeCurvature),
            (1., 0, Stop::Budget),
            (2., 10, Stop::Converged),
        ] {
            let (_, c) = joint_profile::measure(Mode::ReducedBlock, || {
                solve(&Quadratic(h), vec![0.], Coordinates::all(1), 1e-9, 0, b)
            });
            assert_eq!(c.stop, reason);
        }
    }
}
