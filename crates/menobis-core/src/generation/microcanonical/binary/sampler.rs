//! Support MCMC sampler for directed fixed-degree sequences.
//!
//! Provides:
//! - `FixedDegreeMcmcConfig` — burn-in and thinning parameters.
//! - `FixedDegreeChain` — persistent MCMC chain with step/sweep/sample.
//! - `sample_fixed_degree_support` — one-shot convenience function.

use rand::Rng;
use rand::SeedableRng;

use super::diagnostics::{self, DegreeHeterogeneity, FixedDegreeDiagnostics, RepresentationMode};
use super::domain::SupportDomain;
use super::errors::FixedKTError;
use super::initializer::greedy_directed_initialize;
use super::state::DegreeSupportState;
use super::switch::{alternating_cycle_step, directed_switch_step, SwitchOutcome};

/// MCMC configuration for the fixed-degree support sampler.
#[derive(Clone, Debug)]
pub struct FixedDegreeMcmcConfig {
    /// Number of sweeps for burn-in.
    pub burn_in_sweeps: usize,
    /// Number of sweeps between output samples.
    pub sweeps_per_sample: usize,
    /// Optional override for proposals per sweep.  `None` means auto
    /// (`max(E_work, 1)`, resolved once per chain).
    pub proposals_per_sweep: Option<usize>,
    /// Seed for the RNG (deterministic reproducibility).
    pub seed: u64,
    /// Whether self-loops are admissible in the support.
    pub self_loops: bool,
    /// Hold-branch weight per step, in units of the 20-part mixture
    /// (plan task 4: default 1 = 1/20).
    pub hold_branch_weight: u32,
    /// Alternating-cycle-branch weight per step (default 1 = 1/20).
    pub cycle_branch_weight: u32,
    /// Two-edge-switch-branch weight per step (default 18 = 18/20).
    pub switch_branch_weight: u32,
}

/// Default mixture weights (plan task 4): 1/20 hold, 1/20 cycle,
/// 18/20 switch.
pub const DEFAULT_HOLD_BRANCH_WEIGHT: u32 = 1;
/// Default alternating-cycle-branch weight.
pub const DEFAULT_CYCLE_BRANCH_WEIGHT: u32 = 1;
/// Default two-edge-switch-branch weight.
pub const DEFAULT_SWITCH_BRANCH_WEIGHT: u32 = 18;

impl FixedDegreeMcmcConfig {
    /// Default configuration based on heterogeneity classification.
    pub fn default_for_heterogeneity(het: &DegreeHeterogeneity) -> Self {
        match het {
            DegreeHeterogeneity::Light => Self {
                burn_in_sweeps: 20,
                sweeps_per_sample: 5,
                seed: 0,
                proposals_per_sweep: None,
                self_loops: false,
                ..Self::default()
            },
            DegreeHeterogeneity::Heterogeneous => Self {
                burn_in_sweeps: 50,
                sweeps_per_sample: 10,
                seed: 0,
                proposals_per_sweep: None,
                self_loops: false,
                ..Self::default()
            },
            DegreeHeterogeneity::HubDominated => Self {
                burn_in_sweeps: 100,
                sweeps_per_sample: 20,
                seed: 0,
                proposals_per_sweep: None,
                self_loops: false,
                ..Self::default()
            },
        }
    }

    /// Total mixture weight (hold + cycle + switch).
    #[must_use]
    pub fn mixture_total(&self) -> u32 {
        self.hold_branch_weight + self.cycle_branch_weight + self.switch_branch_weight
    }
}

impl Default for FixedDegreeMcmcConfig {
    fn default() -> Self {
        Self {
            burn_in_sweeps: 50,
            sweeps_per_sample: 10,
            seed: 0,
            proposals_per_sweep: None,
            self_loops: false,
            hold_branch_weight: DEFAULT_HOLD_BRANCH_WEIGHT,
            cycle_branch_weight: DEFAULT_CYCLE_BRANCH_WEIGHT,
            switch_branch_weight: DEFAULT_SWITCH_BRANCH_WEIGHT,
        }
    }
}

/// Persistent MCMC chain for fixed-degree support sampling.
pub struct FixedDegreeChain {
    pub state: DegreeSupportState,
    pub diagnostics: FixedDegreeDiagnostics,
    pub config: FixedDegreeMcmcConfig,
    /// Proposals attempted by every sweep, resolved once at construction
    /// (override, or `max(E_work, 1)`; the support edge count is invariant
    /// under switches and cycles, so both agree).
    resolved_proposals_per_sweep: usize,
}

impl FixedDegreeChain {
    /// Create a new chain from pre-built support state.
    pub fn new(state: DegreeSupportState, config: FixedDegreeMcmcConfig) -> Self {
        let resolved_proposals_per_sweep = config
            .proposals_per_sweep
            .unwrap_or_else(|| state.edge_count().max(1));
        Self {
            state,
            diagnostics: FixedDegreeDiagnostics::new(),
            config,
            resolved_proposals_per_sweep,
        }
    }

    /// Perform one MCMC step from the configurable mixture:
    /// hold / alternating cycle / directed two-edge switch. Each call
    /// counts as exactly one proposal; invalid attempts are holds in the
    /// Markov chain.
    pub fn step(&mut self, rng: &mut impl Rng, domain: SupportDomain<'_>) -> SwitchOutcome {
        self.diagnostics.mcmc.proposals += 1;
        let hold = self.config.hold_branch_weight;
        let cycle = self.config.cycle_branch_weight;
        let outcome = if self.config.mixture_total() == 0 {
            SwitchOutcome::Hold
        } else {
            match rng.random_range(0..self.config.mixture_total()) {
                r if r < hold => SwitchOutcome::Hold,
                r if r < hold + cycle => {
                    alternating_cycle_step(&mut self.state, self.config.self_loops, rng, domain)
                }
                _ => directed_switch_step(&mut self.state, self.config.self_loops, rng, domain),
            }
        };
        match outcome {
            SwitchOutcome::Switched => {
                self.diagnostics.mcmc.accepted += 1;
            }
            SwitchOutcome::Hold => {
                self.diagnostics.mcmc.held += 1;
            }
        }
        outcome
    }

    /// Perform one sweep: exactly `resolved_proposals_per_sweep`
    /// proposals, holds and rejections counted alike.
    pub fn sweep(&mut self, rng: &mut impl Rng, domain: SupportDomain<'_>) {
        for _ in 0..self.resolved_proposals_per_sweep {
            self.step(rng, domain);
        }
    }

    /// Run burn-in.
    pub fn burn_in(&mut self, rng: &mut impl Rng, domain: SupportDomain<'_>) {
        let sweeps = self.config.burn_in_sweeps.max(1);
        for _ in 0..sweeps {
            self.sweep(rng, domain);
        }
    }

    /// After burn-in, perform thinning sweeps and return a reference to the
    /// current support.
    pub fn sample_support(
        &mut self,
        rng: &mut impl Rng,
        domain: SupportDomain<'_>,
    ) -> &[(u64, u64)] {
        let sweeps = self.config.sweeps_per_sample.max(1);
        for _ in 0..sweeps {
            self.sweep(rng, domain);
        }
        &self.state.edges
    }
}

/// One-shot convenience: build a support chain, burn in, and return one sample.
///
/// This is the primary entry point for the fixed-degree support kernel.
///
/// # Arguments
///
/// * `out_degrees` — target out-degree sequence.
/// * `in_degrees` — target in-degree sequence.
/// * `self_loops` — whether self-loops are allowed.
/// * `config` — MCMC configuration (burn-in, thinning, seed).
///
/// # Returns
///
/// A `(DegreeSupportState, FixedDegreeDiagnostics)` tuple containing the
/// final support state and diagnostics.
pub fn sample_fixed_degree_support_with_rng(
    out_degrees: &[u32],
    in_degrees: &[u32],
    self_loops: bool,
    config: &FixedDegreeMcmcConfig,
    domain: SupportDomain<'_>,
    rng: &mut rand::rngs::StdRng,
) -> Result<(DegreeSupportState, FixedDegreeDiagnostics), FixedKTError> {
    let n = out_degrees.len();
    if n == 0 {
        return Err(FixedKTError::InvalidResidual(
            "empty degree sequence".into(),
        ));
    }

    let start = std::time::Instant::now();
    // Heterogeneity classification
    let het = diagnostics::classify_heterogeneity(out_degrees, in_degrees);

    // Complement mode decision: disabled for restricted domains, whose
    // dense complement is not the original problem's complement.
    let (work_out, work_in, repr, _work_e) = if domain.is_restricted() {
        (
            out_degrees.to_vec(),
            in_degrees.to_vec(),
            RepresentationMode::Direct,
            out_degrees.iter().map(|&d| d as usize).sum(),
        )
    } else {
        diagnostics::maybe_complement(out_degrees, in_degrees, self_loops)
    };

    // Initialize
    let state = greedy_directed_initialize(&work_out, &work_in, self_loops, domain, rng)?;

    // Build chain: honor the caller's proposals-per-sweep override and
    // branch weights (the old code discarded the override).
    let effective_config = FixedDegreeMcmcConfig {
        burn_in_sweeps: config.burn_in_sweeps,
        sweeps_per_sample: config.sweeps_per_sample,
        seed: config.seed,
        proposals_per_sweep: config.proposals_per_sweep,
        self_loops,
        ..config.clone()
    };
    let mut chain = FixedDegreeChain::new(state, effective_config);
    chain.diagnostics.representation = repr;
    chain.diagnostics.heterogeneity = het;

    let init = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    // Burn in (caller-owned generator)
    chain.burn_in(rng, domain);

    // Sample (one after burn-in)
    chain.sample_support(rng, domain);

    let mut stage = super::super::trace::Stage::chain(
        "binary_support",
        &chain.diagnostics.mcmc,
        init,
        start.elapsed().as_secs_f64(),
    );
    stage.support_changes = Some(stage.accepted);
    stage.record();

    // If complement mode, invert back to original representation
    if repr == RepresentationMode::Complement {
        invert_complement(&mut chain.state, self_loops);
    }

    Ok((chain.state, chain.diagnostics))
}

/// Seeded wrapper over [`sample_fixed_degree_support_with_rng`].
pub fn sample_fixed_degree_support(
    out_degrees: &[u32],
    in_degrees: &[u32],
    self_loops: bool,
    config: &FixedDegreeMcmcConfig,
    domain: SupportDomain<'_>,
) -> Result<(DegreeSupportState, FixedDegreeDiagnostics), FixedKTError> {
    let mut rng = rand::rngs::StdRng::seed_from_u64(config.seed);
    sample_fixed_degree_support_with_rng(
        out_degrees,
        in_degrees,
        self_loops,
        config,
        domain,
        &mut rng,
    )
}

/// Invert a complement representation back to the original support.
///
/// Builds the complement edge list directly and replaces the state's
/// edges, dropping the stale adjacency structures (O(N²) memory).  The
/// resulting state is only valid for edge extraction, not for further
/// MCMC steps or `contains()` queries.
fn invert_complement(state: &mut DegreeSupportState, self_loops: bool) {
    let n = state.node_count;

    // Build the complement: all ordered pairs not in the current state.
    let mut new_edges = Vec::new();
    for i in 0..(n as u64) {
        for j in 0..(n as u64) {
            if !self_loops && i == j {
                continue;
            }
            if !state.contains(&(i, j)) {
                new_edges.push((i, j));
            }
        }
    }
    state.replace_edges(new_edges);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directed_cycle_chain() {
        let out = vec![1u32, 1, 1, 1];
        let inp = vec![1u32, 1, 1, 1];
        let config = FixedDegreeMcmcConfig {
            burn_in_sweeps: 10,
            sweeps_per_sample: 5,
            seed: 42,
            proposals_per_sweep: None,
            self_loops: false,
            hold_branch_weight: 1,
            cycle_branch_weight: 1,
            switch_branch_weight: 18,
        };
        let (state, diag) =
            sample_fixed_degree_support(&out, &inp, false, &config, SupportDomain::unrestricted())
                .unwrap();
        assert_eq!(state.edge_count(), 4);
        assert_eq!(state.out_degree_sequence(), out);
        assert!(diag.acceptance_rate() >= 0.0);
    }

    #[test]
    fn star_chain() {
        let n = 6;
        let mut out = vec![0u32; n];
        out[0] = (n - 1) as u32;
        let mut inp = vec![0u32; n];
        for item in inp.iter_mut().skip(1) {
            *item = 1;
        }
        let config = FixedDegreeMcmcConfig {
            burn_in_sweeps: 10,
            sweeps_per_sample: 5,
            seed: 99,
            proposals_per_sweep: None,
            self_loops: false,
            hold_branch_weight: 1,
            cycle_branch_weight: 1,
            switch_branch_weight: 18,
        };
        let (state, _diag) =
            sample_fixed_degree_support(&out, &inp, false, &config, SupportDomain::unrestricted())
                .unwrap();
        assert_eq!(state.edge_count(), n - 1);
        assert_eq!(state.out_degree_sequence(), out);
    }

    #[test]
    fn complement_mode() {
        // Near-complete directed graph: complement should be used.
        let n = 5;
        let max_allowed = n - 1;
        // Each node has out-degree = max_allowed - 1 (only 1 missing)
        let out = vec![(max_allowed - 1) as u32; n];
        let inp = vec![(max_allowed - 1) as u32; n];
        let config = FixedDegreeMcmcConfig {
            burn_in_sweeps: 5,
            sweeps_per_sample: 2,
            seed: 7,
            proposals_per_sweep: None,
            self_loops: false,
            hold_branch_weight: 1,
            cycle_branch_weight: 1,
            switch_branch_weight: 18,
        };
        let (state, diag) =
            sample_fixed_degree_support(&out, &inp, false, &config, SupportDomain::unrestricted())
                .unwrap();
        assert_eq!(state.edge_count(), n * (n - 1) - n);
        assert_eq!(diag.representation, RepresentationMode::Complement);
    }

    #[test]
    fn deterministic_reproducibility() {
        let out = vec![2u32, 1, 1];
        let inp = vec![1u32, 2, 1];
        let config = FixedDegreeMcmcConfig {
            burn_in_sweeps: 5,
            sweeps_per_sample: 2,
            seed: 42,
            proposals_per_sweep: None,
            self_loops: false,
            hold_branch_weight: 1,
            cycle_branch_weight: 1,
            switch_branch_weight: 18,
        };
        let (state_a, _) =
            sample_fixed_degree_support(&out, &inp, false, &config, SupportDomain::unrestricted())
                .unwrap();
        let (state_b, _) =
            sample_fixed_degree_support(&out, &inp, false, &config, SupportDomain::unrestricted())
                .unwrap();
        assert_eq!(state_a.edges, state_b.edges);
    }

    #[test]
    fn self_loops_allowed_preserves_degrees() {
        // N=2 with out=[1,1], in=[1,1] gives E=2.
        // With self_loops=true, both {(0,0),(1,1)} and {(0,1),(1,0)} are
        // valid. The chain should accept switches that create self-loops.
        let out = vec![1u32, 1];
        let inp = vec![1u32, 1];
        let config = FixedDegreeMcmcConfig {
            burn_in_sweeps: 20,
            sweeps_per_sample: 10,
            seed: 42,
            proposals_per_sweep: None,
            self_loops: true,
            hold_branch_weight: 1,
            cycle_branch_weight: 1,
            switch_branch_weight: 18,
        };
        let (state, _diag) =
            sample_fixed_degree_support(&out, &inp, true, &config, SupportDomain::unrestricted())
                .unwrap();
        assert_eq!(state.edge_count(), 2);
        assert_eq!(state.out_degree_sequence(), out);
        // Verify in-degrees (computed via scan)
        assert_eq!(state.in_degree(0), 1);
        assert_eq!(state.in_degree(1), 1);
        // No duplicates
        let mut pairs = state.edges.clone();
        pairs.sort_unstable();
        pairs.dedup();
        assert_eq!(pairs.len(), 2);
    }

    #[test]
    fn self_loops_chain_accepts_self_loop_switches() {
        // Start from a state with self-loops and verify the chain
        // does not reject all self-loop proposals (non-zero acceptance).
        let edges = vec![(0u64, 0u64), (1u64, 1u64)];
        let state = DegreeSupportState::new(2, edges, true);
        let config = FixedDegreeMcmcConfig {
            burn_in_sweeps: 0,
            sweeps_per_sample: 1,
            seed: 42,
            proposals_per_sweep: None,
            self_loops: true,
            hold_branch_weight: 1,
            cycle_branch_weight: 1,
            switch_branch_weight: 18,
        };
        let mut chain = FixedDegreeChain::new(state, config);
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        // Run many steps — with self_loops=true, the chain can switch
        // between {(0,0),(1,1)} and {(0,1),(1,0)} freely.
        let mut self_loop_encountered = false;
        for _ in 0..200 {
            chain.step(&mut rng, SupportDomain::unrestricted());
            assert_eq!(chain.state.edge_count(), 2);
            assert_eq!(chain.state.out_degree_sequence(), vec![1u32, 1]);
            if chain.state.edges.iter().any(|(s, t)| s == t) {
                self_loop_encountered = true;
            }
        }
        // At some point self-loops should appear (the chain visits both
        // states because the switch is reversible).
        assert!(
            self_loop_encountered,
            "self-loops were never created despite self_loops=true"
        );
    }

    #[test]
    fn self_loops_disabled_never_creates_self_loops() {
        // Start from a valid loopless state with self_loops=false.
        // Verify the chain never creates self-loops.
        let edges = vec![(0u64, 1u64), (1u64, 0u64)];
        let state = DegreeSupportState::new(2, edges, false);
        let config = FixedDegreeMcmcConfig {
            burn_in_sweeps: 0,
            sweeps_per_sample: 1,
            seed: 42,
            proposals_per_sweep: None,
            self_loops: false,
            hold_branch_weight: 1,
            cycle_branch_weight: 1,
            switch_branch_weight: 18,
        };
        let mut chain = FixedDegreeChain::new(state, config);
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        for _ in 0..500 {
            chain.step(&mut rng, SupportDomain::unrestricted());
            assert_eq!(chain.state.edge_count(), 2);
            assert_eq!(chain.state.out_degree_sequence(), vec![1u32, 1]);
            // The chain with self_loops=false should never have self-loops
            for &(s, t) in &chain.state.edges {
                assert_ne!(s, t, "self-loop appeared despite self_loops=false");
            }
        }
    }

    #[test]
    fn self_loops_with_complement_mode() {
        // Near-complete directed graph with self_loops=true.
        // N=3, out=[2,2,2], in=[2,2,2] with self_loops → max_allowed=3.
        // Direct E=6, complement E=3 (sum(max_allowed - d) = 3*1 = 3).
        // After inversion, edge_count = 3*3 - 3 = 6 = original E.
        let n = 3;
        let out = vec![2u32; n];
        let inp = vec![2u32; n];
        let config = FixedDegreeMcmcConfig {
            burn_in_sweeps: 5,
            sweeps_per_sample: 2,
            seed: 42,
            proposals_per_sweep: None,
            self_loops: true,
            hold_branch_weight: 1,
            cycle_branch_weight: 1,
            switch_branch_weight: 18,
        };
        let (state, diag) =
            sample_fixed_degree_support(&out, &inp, true, &config, SupportDomain::unrestricted())
                .unwrap();
        assert_eq!(diag.representation, RepresentationMode::Complement);
        assert_eq!(state.edge_count(), 6); // 9 - 3 = 6
                                           // After complement inversion out_adjacency is cleared, so compute
                                           // out-degrees from the edge list directly.
        let mut computed_out = vec![0u32; n];
        for &(s, _) in &state.edges {
            computed_out[s as usize] += 1;
        }
        assert_eq!(computed_out, out);
    }
}
