//! Characterization tests for two known (documented) kernel limitations.
//!
//! These are **not** assertions that disconnectedness is desirable: they
//! pin down the current reachability of the actual production kernels so
//! any future change is a conscious, reviewed decision (plan "Required
//! characterization tests and deferred changes").
//!
//! 1. **Triangle non-reversal (fixed-strength kernel).** With N = 3, no
//!    loops and unit strengths, the two orientations of the directed
//!    triangle are each closed under 4-cycle moves: every proposal is a
//!    hold. The kernel therefore cannot reverse the triangle; only the
//!    initialization can pick an orientation.
//! 2. **17-step (s,E) witness.** With N = 2, loops allowed, ME margins
//!    (17, 17), E = 2 and unit degrees, moving between the diagonal
//!    {(0,0)=17, (1,1)=17} and the antidiagonal {(0,1)=17, (1,0)=17}
//!    requires at least 17 unit occupation changes before the first
//!    degree-fiber return. The default 16-step bridge cap cannot cover
//!    the excursion, so the fixed-(s,E) kernel cannot cross — regardless
//!    of how long it runs.

use menobis_core::generation::microcanonical::occupation_mcmc::domain::PairDomain;
use menobis_core::generation::microcanonical::occupation_mcmc::fixed_edges::{
    fixed_edge_sweep, BridgeConfig, FixedEdgeCounters,
};
use menobis_core::generation::microcanonical::occupation_mcmc::move_cycle::occupied_cycle4_step;
use menobis_core::generation::microcanonical::occupation_mcmc::state::StrengthState;
use menobis_core::generation::microcanonical::occupation_mcmc::target::StrengthTarget;
use menobis_core::model::family::OccupationFamily;
use menobis_core::OccNum;
use rand::rngs::StdRng;
use rand::SeedableRng;

const FORWARD: [(u64, u64, OccNum); 3] = [(0, 1, 1), (1, 2, 1), (2, 0, 1)];
const BACKWARD: [(u64, u64, OccNum); 3] = [(0, 2, 1), (1, 0, 1), (2, 1, 1)];

fn sorted_pairs(state: &StrengthState) -> Vec<(u64, u64, OccNum)> {
    let mut triples: Vec<(u64, u64, OccNum)> = state
        .occupied_pairs()
        .iter()
        .map(|&(s, t)| (s, t, state.get(s, t)))
        .collect();
    triples.sort_unstable();
    triples
}

fn table_of(table: &[(u64, u64, OccNum)]) -> Vec<((u64, u64), OccNum)> {
    table.iter().map(|&(s, t, o)| ((s, t), o)).collect()
}

#[test]
fn triangle_kernel_cannot_reverse_orientation() {
    // Reachability of the actual kernel (not the initialization): from
    // the forward orientation, no number of production steps reaches the
    // backward orientation because every 4-cycle proposal is invalid on
    // the triangle (holds preserve the state).
    let domain = PairDomain::Complete {
        node_count: 3,
        self_loops: false,
    };
    let target = StrengthTarget::new(OccupationFamily::ME);
    for seed in 0..200u64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut state = StrengthState::new(3, table_of(&FORWARD));
        for _ in 0..500 {
            occupied_cycle4_step(&mut state, &target, &domain, &mut rng);
        }
        assert_eq!(
            sorted_pairs(&state),
            FORWARD.to_vec(),
            "seed {seed}: the kernel left the forward orientation"
        );
    }
    // The backward orientation is a valid state of the same margins —
    // only the initializer can select it.
    let backward_state = StrengthState::new(3, table_of(&BACKWARD));
    assert_eq!(backward_state.out_strengths, vec![1, 1, 1]);
    assert_eq!(backward_state.in_strengths, vec![1, 1, 1]);
}

#[test]
fn fixed_se_kernel_cannot_cross_17_step_witness() {
    // N = 2, loops allowed, ME margins (17, 17), E = 2, unit degrees.
    // The diagonal and the antidiagonal are the only E = 2 states on the
    // fiber; crossing requires >= 17 unit changes, beyond the default
    // 16-step bridge cap.
    let domain = PairDomain::Complete {
        node_count: 2,
        self_loops: true,
    };
    let target = StrengthTarget::new(OccupationFamily::ME);
    let diagonal: [(u64, u64, OccNum); 2] = [(0, 0, 17), (1, 1, 17)];
    let antidiagonal: [(u64, u64, OccNum); 2] = [(0, 1, 17), (1, 0, 17)];

    for seed in 0..50u64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut state = StrengthState::new(2, table_of(&diagonal));
        let mut counters = FixedEdgeCounters::default();
        // Long run: 2000 sweeps x 4 proposals with the default 16-step cap.
        for _ in 0..2000 {
            fixed_edge_sweep(
                &mut state,
                &target,
                &domain,
                &mut rng,
                2,
                &BridgeConfig::default(),
                &mut counters,
                None,
            );
        }
        let observed = sorted_pairs(&state);
        assert!(
            observed == diagonal.to_vec() || observed == antidiagonal.to_vec(),
            "seed {seed}: state left the E=2 fiber: {observed:?}"
        );
        assert_eq!(
            observed,
            diagonal.to_vec(),
            "seed {seed}: the capped kernel crossed to the antidiagonal"
        );
        // The bridge cap is the limiting mechanism, not the proposal law:
        // raising it is a design change that needs a separate review
        // (see plan "Required characterization tests and deferred changes").
        assert_eq!(
            BridgeConfig::default().bridge_max_steps,
            16,
            "the documented limitation depends on the 16-step cap"
        );
    }
}
