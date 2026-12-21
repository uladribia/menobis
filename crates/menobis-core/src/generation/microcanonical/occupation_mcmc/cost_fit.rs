//! Gamma fitting for fixed-strength cost-constrained sampling.
//!
//! Fits the scalar cost multiplier \(\gamma\) so that the expected cost
//! under the constrained chain matches the observed cost:
//!
//! \[
//! \mu_C(\gamma) = C_{\mathrm{obs}}.
//! \]
//!
//! # Strategy
//!
//! 1. **Bracket expansion**: start at \(\gamma = 0\), estimate
//!    \(\mu_C(0)\), then geometrically expand until
//!    \(\mu_C(\gamma_{\mathrm{low}}) \ge C_{\mathrm{obs}} \ge
//!    \mu_C(\gamma_{\mathrm{high}})\).
//! 2. **Stochastic bisection**: at each midpoint, run the chain, estimate
//!    \(\mu_C\) via batch means, update the bracket, check convergence.
//! 3. **Mobility check**: after each estimation, verify that the MCMC chain
//!    produced enough accepted transitions (spec §27).

use rand::Rng;

use super::chain::FixedStrengthChain;
use super::cost::{residual_cost_target, state_cost};
use super::errors::FixedStrengthCostError;
use super::target::StrengthTarget;
use crate::model::family::OccupationFamily;
use crate::pairs::PairCostProvider;

// ---------------------------------------------------------------------------
// Configuration & result
// ---------------------------------------------------------------------------

/// Configuration for gamma fitting via stochastic bisection.
#[derive(Clone, Debug)]
pub struct FixedStrengthCostFitConfig {
    /// Minimum number of accepted MCMC transitions required per evaluation.
    /// If the chain accepts fewer than this, the fit fails with
    /// `InsufficientMobility` (§27).
    pub min_accepted_transitions: u64,
    /// Number of adaptation sweeps after each gamma change, before
    /// collecting estimation samples.
    pub adaptation_sweeps: usize,
    /// Number of sweeps to collect in each estimation batch.
    pub estimation_sweeps: usize,
    /// Number of cost measurements (one per sweep) to collect per iteration
    /// after adaptation.
    pub samples_per_iteration: usize,
    /// Maximum number of bisection iterations.
    pub max_iterations: usize,
    /// Absolute cost tolerance for convergence.
    pub absolute_cost_tolerance: f64,
    /// Relative cost tolerance for convergence.
    pub relative_cost_tolerance: f64,
    /// Multiplier for the standard error in the convergence check
    /// (e.g., 2.09 ≈ t_{0.975, 19} for 20 batches).
    pub confidence_multiplier: f64,
    /// Factor by which to expand the bracket geometrically.
    pub bracket_expansion_factor: f64,
    /// Maximum number of bracket expansions.
    pub max_bracket_expansions: usize,
    /// Number of batches for batch-means standard error estimation.
    pub batch_count: usize,
    /// Random seed.
    pub seed: u64,
}

impl Default for FixedStrengthCostFitConfig {
    fn default() -> Self {
        Self {
            min_accepted_transitions: 100,
            adaptation_sweeps: 100,
            estimation_sweeps: 80,
            samples_per_iteration: 20,
            max_iterations: 40,
            absolute_cost_tolerance: 1e-1,
            relative_cost_tolerance: 1e-1,
            confidence_multiplier: 2.09, // t_{0.975, 19}
            bracket_expansion_factor: 2.0,
            max_bracket_expansions: 20,
            batch_count: 10,
            seed: 42,
        }
    }
}

/// Whether a gamma-fit estimate qualifies for convergence (plan task 3c).
///
/// An estimate qualifies iff its mean, residual and SE are finite, the
/// SE is nonnegative, the residual is within tolerance and the
/// confidence-multiplier-scaled SE is within tolerance.
#[must_use]
pub fn estimate_qualifies(
    mean: f64,
    standard_error: f64,
    residual: f64,
    tolerance: f64,
    confidence_multiplier: f64,
) -> bool {
    mean.is_finite()
        && standard_error.is_finite()
        && residual.is_finite()
        && standard_error >= 0.0
        && residual <= tolerance
        && confidence_multiplier * standard_error <= tolerance
}

/// Result of the gamma fitting procedure.
#[derive(Clone, Debug)]
pub struct FixedStrengthCostFitResult {
    /// Fitted gamma.
    pub gamma: f64,
    /// Estimated expected cost at the fitted gamma.
    pub expected_cost_estimate: f64,
    /// Monte Carlo standard error of the expected-cost estimate.
    pub expected_cost_standard_error: f64,
    /// Observed (target) cost used for fitting.
    pub observed_cost: f64,
    /// Fixed-pair cost that was subtracted.
    pub fixed_cost: f64,
    /// Residual cost target for the MCMC.
    pub residual_cost_target: f64,
    /// Residual after convergence: |µ_C − C_obs|.
    pub residual: f64,
    /// Number of bisection iterations used.
    pub iterations: usize,
    /// Whether the fit converged.
    pub converged: bool,
    /// Lower bracket bound at termination.
    pub bracket_lower: f64,
    /// Upper bracket bound at termination.
    pub bracket_upper: f64,
    /// Total MCMC proposals made.
    pub mcmc_proposals: u64,
    /// Total MCMC acceptances.
    pub mcmc_accepted: u64,
    /// Total structurally-valid proposals (accepted + Metropolis-rejected)
    /// during the fit. Equivalently, `mcmc_proposals - mcmc_held`.
    pub structurally_valid: u64,
    /// Total MCMC held (structurally invalid) during the fit.
    pub mcmc_held: u64,
    /// Family used.
    pub family: OccupationFamily,
    /// Number of cost samples collected in the final measurement.
    pub sample_count: usize,
    /// Seed used.
    pub seed: u64,
    /// Cost samples from the final estimation batch at the fitted gamma.
    pub best_samples: Vec<f64>,
}

// ---------------------------------------------------------------------------
// Batch-means standard error
// ---------------------------------------------------------------------------

/// Estimate the standard error of a sequence of correlated MCMC samples
/// using the batch-means method.
///
/// Splits `samples` into `n_batches` contiguous batches, computes the mean
/// of each batch, and returns `std(batch_means) / sqrt(n_batches)`.
///
/// Falls back to IID standard error if `samples.len() < 2 * n_batches`.
pub fn batch_means_se(samples: &[f64], n_batches: usize) -> f64 {
    let n = samples.len();
    if n < 2 {
        return 0.0;
    }

    let effective_batches = n_batches.min(n / 2);
    if effective_batches < 2 {
        // Fall back to IID standard error.
        let mean = samples.iter().sum::<f64>() / n as f64;
        let var = samples.iter().map(|&s| (s - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
        return (var / n as f64).sqrt();
    }

    let batch_size = n / effective_batches;
    let mut batch_means = Vec::with_capacity(effective_batches);
    for b in 0..effective_batches {
        let start = b * batch_size;
        let end = if b == effective_batches - 1 {
            n
        } else {
            start + batch_size
        };
        let sum: f64 = samples[start..end].iter().sum();
        batch_means.push(sum / (end - start) as f64);
    }

    let grand_mean = batch_means.iter().sum::<f64>() / effective_batches as f64;
    let variance = batch_means
        .iter()
        .map(|&m| (m - grand_mean).powi(2))
        .sum::<f64>()
        / (effective_batches - 1) as f64;

    (variance / effective_batches as f64).sqrt()
}

/// Effective sample size via Geyer's initial positive sequence estimator.
///
/// Computes:
/// \[
/// \text{ESS} = \frac{n}{1 + 2 \sum_{k=1}^{K} \rho_k}
/// \]
/// where \(\rho_k\) is the autocorrelation at lag \(k\) and \(K\) is the
/// largest lag such that \(\rho_k > 0\) for all \(k \le K\) (initial
/// positive sequence truncation).
///
/// # Guard
///
/// - If sample variance ≤ 0, returns 1.0.
/// - If `n < 3`, returns `n as f64`.
pub fn effective_sample_size(samples: &[f64]) -> f64 {
    let n = samples.len();
    if n < 3 {
        return n as f64;
    }

    let mean = samples.iter().sum::<f64>() / n as f64;
    let var = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    if var <= 0.0 {
        return 1.0;
    }

    // Autocorrelation at lag k: ρ_k = γ_k / γ_0
    // where γ_k = 1/(n-k) Σ (x_t - μ)(x_{t+k} - μ) and γ_0 = var.
    // Truncate at first non-positive ρ_k (initial positive sequence).
    let mut sum_rho = 0.0;
    for k in 1..n {
        let mut cov = 0.0;
        for t in 0..(n - k) {
            cov += (samples[t] - mean) * (samples[t + k] - mean);
        }
        cov /= (n - k) as f64;
        let rho_k = cov / var;
        if rho_k <= 0.0 {
            break;
        }
        sum_rho += rho_k;
    }

    n as f64 / (1.0 + 2.0 * sum_rho)
}

// ---------------------------------------------------------------------------
// Bracket expansion
// ---------------------------------------------------------------------------

/// Expand a bracket geometrically from \(\gamma = 0\) until the expected
/// cost at the bracket endpoints brackets `observed_cost`.
///
/// 1. Estimate \(\mu_C(0)\) at \(\gamma = 0\).
/// 2. If already within tolerance, return \((0, 0)\).
/// 3. If \(\mu_C(0) > C_{\mathrm{obs}}\), expected cost needs to decrease
///    → need positive \(\gamma\): start bracket \((0, \mathrm{factor})\).
/// 4. Otherwise \(\mu_C(0) < C_{\mathrm{obs}}\), expected cost needs to
///    increase → need negative \(\gamma\): start bracket \((-\mathrm{factor}, 0)\).
/// 5. Geometrically expand in the direction where the bracket is too narrow.
///
/// Returns `(gamma_low, gamma_high)`.
pub fn expand_bracket<'a>(
    chain: &mut FixedStrengthChain<'a>,
    rng: &mut impl Rng,
    costs: &'a dyn PairCostProvider,
    observed_cost: f64,
    config: &FixedStrengthCostFitConfig,
) -> Result<(f64, f64), FixedStrengthCostError> {
    let factor = config.bracket_expansion_factor;
    let max_expansions = config.max_bracket_expansions;

    // Estimate expected cost at γ = 0.
    let mu_0 = estimate_mu_at_gamma(chain, rng, costs, 0.0, config)?;

    // If already within tolerance, no expansion needed.
    let tol =
        (config.absolute_cost_tolerance).max(config.relative_cost_tolerance * observed_cost.abs());
    if (mu_0 - observed_cost).abs() <= tol {
        return Ok((0.0, 0.0));
    }

    // Determine search direction.
    let (mut low, mut high) = if mu_0 > observed_cost {
        // Need positive gamma: expected cost decreases with gamma.
        (0.0, factor)
    } else {
        // Need negative gamma.
        (-factor, 0.0)
    };

    for _ in 0..max_expansions {
        let mu_low = estimate_mu_at_gamma(chain, rng, costs, low, config)?;
        let mu_high = estimate_mu_at_gamma(chain, rng, costs, high, config)?;
        if mu_low >= observed_cost - config.absolute_cost_tolerance
            && mu_high <= observed_cost + config.absolute_cost_tolerance
        {
            return Ok((low, high));
        }
        // Expand in the direction where the bracket is too narrow.
        if mu_low > observed_cost {
            // Low side still above target → need higher gamma.
            low = high;
            high = if high >= 0.0 {
                high * (1.0 + factor)
            } else {
                high * (1.0 - factor)
            };
        } else {
            // High side still below target → need lower gamma.
            high = low;
            low = if low >= 0.0 {
                low * (1.0 - factor)
            } else {
                low * (1.0 + factor)
            };
        }
    }

    Err(FixedStrengthCostError::BracketNotFound)
}

/// Estimate expected cost at a specific gamma value.
///
/// Sets gamma on the chain, runs adaptation, collects samples, returns
/// batch-means estimate of expected cost.
fn estimate_mu_at_gamma<'a>(
    chain: &mut FixedStrengthChain<'a>,
    rng: &mut impl Rng,
    costs: &'a dyn PairCostProvider,
    gamma: f64,
    config: &FixedStrengthCostFitConfig,
) -> Result<f64, FixedStrengthCostError> {
    // Set gamma.
    let mut target = StrengthTarget::with_costs(chain.target.family, costs);
    target.set_gamma(gamma);
    chain.set_target(target);

    // Adaptation.
    for _ in 0..config.adaptation_sweeps.max(1) {
        chain.sweep(rng);
    }

    // Collect samples (use estimation_sweeps for more stable estimates
    // during bracket expansion and bisection).
    let n_samples = config.estimation_sweeps.max(config.samples_per_iteration);
    let mut samples = Vec::with_capacity(n_samples);
    for _ in 0..n_samples {
        chain.sweep(rng);
        let total = state_cost(&chain.state, costs)?;
        samples.push(total);
    }

    // Batch-means estimate.
    let mu = samples.iter().sum::<f64>() / samples.len() as f64;
    Ok(mu)
}

// ---------------------------------------------------------------------------
// Mobility check
// ---------------------------------------------------------------------------

/// Check that the MCMC chain produced enough accepted transitions since
/// the last checkpoint.
///
/// Returns `InsufficientMobility` if `accepted_since_last_check < min_accepted`
/// (spec §27).
fn check_mobility(
    accepted_since_last_check: u64,
    proposals_since_last_check: u64,
    min_accepted: u64,
) -> Result<(), FixedStrengthCostError> {
    if accepted_since_last_check < min_accepted {
        return Err(FixedStrengthCostError::InsufficientMobility {
            proposals: proposals_since_last_check,
            accepted: accepted_since_last_check,
            min_accepted,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Main fitting routine
// ---------------------------------------------------------------------------

/// Fit \(\gamma\) for a fixed-strength cost-constrained problem.
///
/// # Arguments
///
/// * `chain` — A pre-built and initialized [`FixedStrengthChain`] with a
///   cost-aware target (gamma=0).  The chain's state is modified in place.
/// * `costs` — The [`PairCostProvider`] used by the target.
/// * `observed_total_cost` — The total observed cost \(C_{\mathrm{obs}}\).
/// * `fixed_cost` — Cost contributed by fixed pairs (0 if none).
/// * `config` — Fitting configuration.
///
/// # Returns
///
/// A [`FixedStrengthCostFitResult`] with the fitted gamma and diagnostics.
///
/// # Errors
///
/// Returns [`FixedStrengthCostError`] if cost is not identifiable, a
/// bracket cannot be found, or the fit does not converge.
pub fn fit_gamma<'a>(
    chain: &mut FixedStrengthChain<'a>,
    rng: &mut impl Rng,
    costs: &'a dyn PairCostProvider,
    observed_total_cost: f64,
    fixed_cost: f64,
    config: &FixedStrengthCostFitConfig,
) -> Result<FixedStrengthCostFitResult, FixedStrengthCostError> {
    // Compute residual cost target.
    let residual_obs = residual_cost_target(observed_total_cost, fixed_cost)?;

    // Snapshot initial counters for per-iteration mobility tracking (§27).
    let initial_proposals = chain.counters.proposals;
    let initial_accepted = chain.counters.accepted;

    // --- Bracket expansion (starts from γ = 0, spec §26) ---
    let (gamma_low, gamma_high) = expand_bracket(chain, rng, costs, residual_obs, config)?;

    // Mobility check after bracket expansion (per-iteration diff).
    let proposals_in_phase = chain.counters.proposals - initial_proposals;
    let accepted_in_phase = chain.counters.accepted - initial_accepted;
    check_mobility(
        accepted_in_phase,
        proposals_in_phase,
        config.min_accepted_transitions,
    )?;

    // --- Stochastic bisection ---
    let mut low = gamma_low;
    let mut high = gamma_high;
    // If gamma_low == gamma_high (e.g., both 0.0 from early return), expand
    // a tiny amount to avoid immediate collapse.
    if (high - low).abs() < 1e-15 {
        high = 1e-6;
        low = -1e-6;
    }

    // Residual tolerance (existing semantics).
    let tol =
        (config.absolute_cost_tolerance).max(config.relative_cost_tolerance * residual_obs.abs());

    let qualifies = |mu: f64, se: f64, residual: f64| -> bool {
        estimate_qualifies(mu, se, residual, tol, config.confidence_multiplier)
    };
    let finite = |mu: f64, se: f64, residual: f64| -> bool {
        mu.is_finite() && se.is_finite() && residual.is_finite()
    };

    // Best finite candidate by residual, kept as one complete iteration
    // (gamma, mean, SE and samples never combined across iterations).
    let mut best: Option<(f64, f64, f64, f64, Vec<f64>)> = None;
    let mut iteration_count = 0;

    for _iteration in 0..config.max_iterations {
        iteration_count += 1;
        let gamma_mid = (low + high) / 2.0;

        // Snapshot counters for per-iteration mobility tracking.
        let iter_proposals_before = chain.counters.proposals;
        let iter_accepted_before = chain.counters.accepted;

        // Set gamma and adapt.
        let mut target = StrengthTarget::with_costs(chain.target.family, costs);
        target.set_gamma(gamma_mid);
        chain.set_target(target);

        for _ in 0..config.adaptation_sweeps.max(1) {
            chain.sweep(rng);
        }

        // Collect samples (use estimation_sweeps for stability).
        let n_samples = config.estimation_sweeps.max(config.samples_per_iteration);
        let mut samples = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            chain.sweep(rng);
            let total = state_cost(&chain.state, costs)?;
            samples.push(total);
        }

        // Mobility check after each estimation (per-iteration diff, §27).
        let iter_proposals = chain.counters.proposals - iter_proposals_before;
        let iter_accepted = chain.counters.accepted - iter_accepted_before;
        check_mobility(
            iter_accepted,
            iter_proposals,
            config.min_accepted_transitions,
        )?;

        let n = samples.len() as f64;
        let mu = samples.iter().sum::<f64>() / n;
        let se = batch_means_se(&samples, config.batch_count);
        let residual = (mu - residual_obs).abs();

        // A qualifying current estimate is retained as that complete
        // iteration and stops the search immediately.
        if qualifies(mu, se, residual) {
            best = Some((gamma_mid, mu, se, residual, samples));
            break;
        }

        // Otherwise keep the best finite candidate by residual.
        if finite(mu, se, residual)
            && best
                .as_ref()
                .map_or(true, |&(_, _, _, best_res, _)| residual < best_res)
        {
            best = Some((gamma_mid, mu, se, residual, samples));
        }

        // Update bracket: expected cost decreases with gamma.
        // If mu > residual_obs, gamma_mid is too low → move low up.
        // If mu < residual_obs, gamma_mid is too high → move high down.
        if mu > residual_obs {
            low = gamma_mid;
        } else {
            high = gamma_mid;
        }

        // Bracket collapse alone must not set converged; fall through to
        // the best candidate for reporting.
        if (high - low).abs() < 1e-15 {
            break;
        }
    }

    let Some((best_gamma, best_mu, best_se, best_residual, best_samples)) = best else {
        return Err(FixedStrengthCostError::NoUsableEstimate {
            iterations: iteration_count,
        });
    };
    // Convergence reflects estimate quality, never bracket collapse alone:
    // a qualifying retained iteration (or a qualifying best candidate,
    // e.g. a deterministic zero-residual case) marks the fit converged.
    let converged = qualifies(best_mu, best_se, best_residual);

    // Compute differential counters.
    let mcmc_proposals = chain.counters.proposals;
    let mcmc_accepted = chain.counters.accepted;
    let mcmc_held = chain.counters.held;
    let structurally_valid = mcmc_proposals - mcmc_held;

    let result = FixedStrengthCostFitResult {
        gamma: best_gamma,
        expected_cost_estimate: best_mu,
        expected_cost_standard_error: best_se,
        observed_cost: observed_total_cost,
        fixed_cost,
        residual_cost_target: residual_obs,
        residual: best_residual,
        iterations: iteration_count,
        converged,
        bracket_lower: gamma_low,
        bracket_upper: gamma_high,
        mcmc_proposals,
        mcmc_accepted,
        structurally_valid,
        mcmc_held,
        family: chain.target.family,
        sample_count: best_samples.len(),
        seed: config.seed,
        best_samples,
    };

    // Return the best result even when not converged (converged=false).
    // The caller can decide whether to accept it.
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::Rng;
    use rand::SeedableRng;

    /// IID standard normal samples: ESS ≈ n within a generous tolerance.
    ///
    /// Generates 2000 independent standard normal samples.  The effective
    /// sample size for IID data equals n, but due to Monte Carlo noise in
    /// the autocorrelation estimate we assert ESS > 0.3 * n.
    #[test]
    fn ess_iid_samples() {
        let mut rng = StdRng::seed_from_u64(42);
        let n = 2000;
        let samples: Vec<f64> = (0..n).map(|_| rng.random::<f64>()).collect();
        let ess = effective_sample_size(&samples);
        assert!(
            ess > 0.3 * n as f64,
            "ESS {ess} too low for IID data (n={n})"
        );
    }

    /// Perfectly correlated (all identical values): ESS ≈ 1.0.
    ///
    /// When all samples are equal, variance is zero → guard returns 1.0.
    #[test]
    fn ess_perfectly_correlated() {
        let samples = vec![42.0; 500];
        let ess = effective_sample_size(&samples);
        assert!(ess < 2.0, "ESS {ess} should be ~1.0 for identical samples");
    }

    /// AR(1) chain with φ = 0.9: ESS strictly less than n.
    ///
    /// Generates an AR(1) process x_{t+1} = 0.9 * x_t + ε_t with
    /// standard normal innovations.  For n=2000 and φ=0.9 the
    /// theoretical ESS ≈ n * (1 − φ) / (1 + φ) ≈ 105.
    /// We assert ESS < 0.5 * n as a loose bound.
    #[test]
    fn ess_ar1_chain() {
        let mut rng = StdRng::seed_from_u64(42);
        let n = 2000;
        let mut samples = Vec::with_capacity(n);
        let mut x = 0.0;
        for _ in 0..n {
            x = 0.9 * x + rng.random::<f64>() - 0.5;
            samples.push(x);
        }
        let ess = effective_sample_size(&samples);
        assert!(
            ess < 0.5 * n as f64,
            "ESS {ess} too high for AR(1) with φ=0.9 (n={n})"
        );
    }
}
