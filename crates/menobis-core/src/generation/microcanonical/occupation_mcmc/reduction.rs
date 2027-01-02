//! Constant positive occupations leave a uniform fixed-degree support.
//! Apply only after removing frozen coordinates and validating all margins.
use super::{domain::PairDomain, errors::FixedStrengthError, problem::ResidualStrengthProblem};
use crate::generation::microcanonical::{
    binary::{
        core::{sample_fixed_kt_core, FixedKTConfig},
        sampler::FixedDegreeMcmcConfig,
    },
    mcmc::McmcConfig,
    trace::{capture, Stage},
};
use crate::generation::output::SampledNetwork;
use crate::OccNum;

/// With T=E every occupied pair carries one event. With T=M E in B,
/// every occupied pair carries M events. B(1) also fixes E without an
/// explicit support constraint. Neither implication holds for cost tilts.
pub(super) fn constant_count(
    residual: &ResidualStrengthProblem,
    edges: Option<usize>,
    config: &McmcConfig,
) -> Result<Option<(SampledNetwork, Stage)>, FixedStrengthError> {
    let cap = residual.family.max_occupation();
    let count = match edges {
        Some(e) if residual.total == e as OccNum => 1,
        Some(e) => match cap {
            Some(m) if m > 0 && m.checked_mul(e as OccNum) == Some(residual.total) => m,
            _ => return Ok(None),
        },
        None if cap == Some(1) => 1,
        None => return Ok(None),
    };
    residual.validate()?;
    config
        .validate()
        .map_err(FixedStrengthError::InvalidConfig)?;
    let degrees = |strengths: &[OccNum]| -> Result<Vec<u32>, FixedStrengthError> {
        strengths
            .iter()
            .map(|&s| {
                if s % count != 0 {
                    return Err(FixedStrengthError::InvalidResidual(format!(
                        "strength {s} is not divisible by the forced count {count}"
                    )));
                }
                u32::try_from(s / count).map_err(|_| {
                    FixedStrengthError::InvalidResidual("residual degree exceeds u32".into())
                })
            })
            .collect()
    };
    let loops = residual.domain.self_loops_allowed();
    let mut kt = FixedKTConfig::new(
        FixedDegreeMcmcConfig {
            burn_in_sweeps: config.burn_in_sweeps,
            sweeps_per_sample: config.sweeps_per_sample,
            proposals_per_sweep: config.proposals_per_sweep,
            seed: config.seed,
            self_loops: loops,
            ..Default::default()
        },
        loops,
    );
    match &residual.domain {
        PairDomain::Complete { .. } => (),
        PairDomain::CompleteMinus { excluded, .. } => {
            kt.excluded_pairs = Some(excluded.iter().copied().collect())
        }
        PairDomain::Sparse { allowed, .. } => {
            kt.admissible_pairs = Some(allowed.iter().copied().collect())
        }
    }
    let out = degrees(&residual.strength_out)?;
    let input = degrees(&residual.strength_in)?;
    let (result, mut stages) =
        capture(|| sample_fixed_kt_core(residual.family, &out, &input, residual.total, &kt));
    let net = result.map_err(|e| FixedStrengthError::InitializationFailed(e.to_string()))?;
    let stage = stages.pop().unwrap_or(Stage {
        kernel: "empty",
        ..Default::default()
    });
    stage.clone().record();
    Ok(Some((net, stage)))
}
