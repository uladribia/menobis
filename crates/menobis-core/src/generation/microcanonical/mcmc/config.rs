//! Shared MCMC configuration.

/// Shared MCMC configuration for microcanonical chains.
///
/// Controls burn-in length, thinning interval, proposals per sweep, and RNG
/// seeding.
///
/// The number of proposals per sweep is resolved once per chain when
/// `proposals_per_sweep` is `None`: every sweep then attempts the same
/// fixed count, so each sweep applies the same power of the elementary
/// kernel regardless of the starting table (unbiased observation
/// schedule). An explicit override must be positive; `Some(0)` is
/// rejected at the configuration boundary.
#[derive(Clone, Debug)]
pub struct McmcConfig {
    /// Number of sweeps during burn-in.
    pub burn_in_sweeps: usize,
    /// Number of sweeps between successive samples (thinning).
    pub sweeps_per_sample: usize,
    /// Optional override for proposals per sweep.  `None` means auto.
    pub proposals_per_sweep: Option<usize>,
    /// Seed for deterministic RNG initialization.
    pub seed: u64,
}

impl McmcConfig {
    /// Reject unsupported overrides before any randomness is consumed.
    ///
    /// The only unsupported value is an explicit zero
    /// `proposals_per_sweep`: a zero-proposal sweep would silently make
    /// the chain a no-op, so it is an error rather than a synonym for
    /// `None`.
    pub fn validate(&self) -> Result<(), String> {
        if self.proposals_per_sweep == Some(0) {
            return Err(
                "proposals_per_sweep override must be positive; use None for \
                 the fixed adaptive default"
                    .to_string(),
            );
        }
        Ok(())
    }

    pub fn new(burn_in_sweeps: usize, sweeps_per_sample: usize, seed: u64) -> Self {
        Self {
            burn_in_sweeps,
            sweeps_per_sample,
            proposals_per_sweep: None,
            seed,
        }
    }
}

impl Default for McmcConfig {
    fn default() -> Self {
        Self {
            burn_in_sweeps: 50,
            sweeps_per_sample: 10,
            proposals_per_sweep: None,
            seed: 0,
        }
    }
}
