//! Oracle: unbiased fixed-sweep observation schedule for the fixed-strength
//! occupied-cell MCMC kernel.
//!
//! Mathematical witness (plan task 1): the 4-node loopless tables with
//! in/out strengths (3, 3, 3, 3).  The reference fiber has 138 states
//! (ME/W) or 69 states (B with M=2); the full table (all 12 off-diagonal
//! cells = 1) is the unique state with E = 12.  A second state with the
//! same margins but E = 10 is built by replacing the unit entries at
//! (0,2), (1,3) with zeros and incrementing (0,3), (1,2).
//!
//! The elementary kernel is reconstructed twice:
//!
//! 1. **Production side** — [`enumerate_cycle4_law`] plus
//!    [`log_alpha_with_extra`] from `menobis-core`, i.e. the exact
//!    proposal law and Metropolis acceptance the sampler runs.
//! 2. **Independent reference** — combinatorial degeneracies (`1/t!` for
//!    ME, `C(M, t)` for B, `C(M+t-1, t)` for W) and the reversible-flow
//!    MH kernel `p_ij = min(pi_i q_ij, pi_j q_ji)/pi_i`, with invalid
//!    draws assigned to the diagonal.
//!
//! Both must agree componentwise within `1e-12`, satisfy the pi-weighted
//! elementary detailed balance, and the fixed-length sweep kernel
//! `K = P^L` with `L = max(1, 2N, min(T, A))` must satisfy `pi K = pi`
//! (to `1e-12` for these small f64 sums).  The negative control
//! reconstructs the old variable-length schedule
//! `K_old = P^max(E(x), 2N, 1)` and must *fail* invariance.
//!
//! A nonconstant finite cost matrix derived from XY coordinates with a
//! fixed nonzero gamma is checked against its tilted law the same way.
//!
//! Production counters (proposals per sweep) are asserted on the
//! production [`FixedStrengthChain`], including after a target (gamma)
//! change, an explicit override, a complete-minus domain, an empty
//! residual and a domain with `T > A`.

use std::collections::HashMap;

use menobis_core::generation::microcanonical::mcmc::McmcConfig;
use menobis_core::generation::microcanonical::occupation_mcmc::chain::sample_fixed_strength_bench;
use menobis_core::generation::microcanonical::occupation_mcmc::chain::FixedStrengthChain;
use menobis_core::generation::microcanonical::occupation_mcmc::domain::PairDomain;
use menobis_core::generation::microcanonical::occupation_mcmc::move_cycle::{
    enumerate_cycle4_law, log_alpha_with_extra,
};
use menobis_core::generation::microcanonical::occupation_mcmc::problem::FixedStrengthProblem;
use menobis_core::generation::microcanonical::occupation_mcmc::state::StrengthState;
use menobis_core::generation::microcanonical::occupation_mcmc::target::StrengthTarget;
use menobis_core::model::family::OccupationFamily;
use menobis_core::pairs::PairCostProvider;
use menobis_core::OccNum;
use rand::rngs::StdRng;
use rand::SeedableRng;

type OccState = Vec<((u64, u64), OccNum)>;
const NODES: usize = 4;

// ---------------------------------------------------------------------------
// Independent degeneracies and fiber enumeration
// ---------------------------------------------------------------------------

fn factorial(t: OccNum) -> f64 {
    (1..=t).fold(1.0, |acc, k| acc * k as f64)
}

fn comb(n: u32, t: OccNum) -> f64 {
    if t > n as OccNum {
        return 0.0;
    }
    let mut result = 1.0;
    for k in 0..t {
        result *= (n - k as u32) as f64 / (k + 1) as f64;
    }
    result
}

/// Independent family degeneracy `d_F(t)` (not reused from production).
fn degeneracy(family: OccupationFamily, t: OccNum) -> f64 {
    match family {
        OccupationFamily::ME => 1.0 / factorial(t),
        OccupationFamily::B { layers } => comb(layers, t),
        // C(M + t - 1, t) with M = 1 is C(t, t) = 1.
        OccupationFamily::W { layers: 1 } => 1.0,
        other => panic!("unsupported test family {other:?}"),
    }
}

fn cell_cap(family: OccupationFamily) -> OccNum {
    match family {
        OccupationFamily::B { layers } => layers as OccNum,
        _ => OccNum::MAX,
    }
}

/// Enumerate all loopless `4 x 4` tables with row/column sums (3, 3, 3, 3),
/// weighted by the independent family degeneracy.
fn enumerate_fiber(family: OccupationFamily) -> Vec<(OccState, f64)> {
    let cells: Vec<(u64, u64)> = (0..NODES as u64)
        .flat_map(|i| (0..NODES as u64).map(move |j| (i, j)))
        .filter(|&(i, j)| i != j)
        .collect();
    let cap = cell_cap(family);

    #[allow(clippy::too_many_arguments)]
    fn recurse(
        idx: usize,
        cells: &[(u64, u64)],
        remaining_out: &mut [OccNum],
        remaining_in: &mut [OccNum],
        current: &mut OccState,
        weight: f64,
        family: OccupationFamily,
        cap: OccNum,
        results: &mut Vec<(OccState, f64)>,
    ) {
        if idx == cells.len() {
            if remaining_out.iter().all(|&s| s == 0) && remaining_in.iter().all(|&s| s == 0) {
                results.push((current.clone(), weight));
            }
            return;
        }
        let (src, tgt) = cells[idx];
        let max_occ = remaining_out[src as usize]
            .min(remaining_in[tgt as usize])
            .min(cap);
        for occ in 0..=max_occ {
            remaining_out[src as usize] -= occ;
            remaining_in[tgt as usize] -= occ;
            if occ > 0 {
                current.push(((src, tgt), occ));
            }
            recurse(
                idx + 1,
                cells,
                remaining_out,
                remaining_in,
                current,
                weight * degeneracy(family, occ),
                family,
                cap,
                results,
            );
            if occ > 0 {
                current.pop();
            }
            remaining_out[src as usize] += occ;
            remaining_in[tgt as usize] += occ;
        }
    }

    let mut results = Vec::new();
    recurse(
        0,
        &cells,
        &mut [3; NODES],
        &mut [3; NODES],
        &mut Vec::new(),
        1.0,
        family,
        cap,
        &mut results,
    );
    results
}

/// Canonical key of a state: positive pairs in deterministic order.
fn state_key(state: &StrengthState) -> OccState {
    let mut pairs: OccState = state
        .occupied_pairs()
        .iter()
        .map(|&(s, t)| ((s, t), state.get(s, t)))
        .collect();
    pairs.sort_unstable();
    pairs
}

fn build_state(table: &[(u64, u64, OccNum)]) -> StrengthState {
    let pairs: Vec<((u64, u64), OccNum)> = table
        .iter()
        .filter(|&&(_, _, o)| o > 0)
        .map(|&(s, t, o)| ((s, t), o))
        .collect();
    StrengthState::new(NODES, pairs)
}

/// The full loopless witness: all 12 off-diagonal cells equal to 1
/// (E = 12, margins (3, 3, 3, 3)).
fn full_witness() -> Vec<(u64, u64, OccNum)> {
    (0..NODES as u64)
        .flat_map(|i| (0..NODES as u64).map(move |j| (i, j)))
        .filter(|&(i, j)| i != j)
        .map(|(i, j)| (i, j, 1))
        .collect()
}

/// Same margins, E = 10: (0,2) and (1,3) emptied, (0,3) and (1,2) doubled.
fn sparse_witness() -> Vec<(u64, u64, OccNum)> {
    full_witness()
        .into_iter()
        .map(|(i, j, o)| match (i, j) {
            (0, 2) | (1, 3) => (i, j, 0),
            (0, 3) | (1, 2) => (i, j, 2),
            _ => (i, j, o),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Elementary kernels
// ---------------------------------------------------------------------------

/// Production elementary kernel row: exact proposal law + Metropolis
/// acceptance from `menobis-core`.
fn production_kernel_row(
    state: &StrengthState,
    target: &StrengthTarget,
    index: &HashMap<OccState, usize>,
) -> Vec<f64> {
    let law = enumerate_cycle4_law(state, target, &domain_for(state));
    let x = index[&state_key(state)];
    let mut row = vec![0.0; index.len()];

    for (proposal, q) in &law.proposals {
        // The grouped probability must equal exp(log_q_forward) (both
        // orderings combined).
        assert!(
            (q - proposal.log_q_forward.exp()).abs() < 1e-12,
            "proposal probability inconsistent with production log_q_forward"
        );
        let log_alpha = log_alpha_with_extra(proposal, target, 0.0)
            .expect("validated production proposal must have a finite log-alpha");
        let alpha = log_alpha.min(0.0).exp();
        let mut proposed = state.clone();
        proposal.apply(&mut proposed);
        let y = index[&state_key(&proposed)];
        row[y] += q * alpha;
        row[x] += q * (1.0 - alpha);
    }
    row[x] += law.invalid_first_choice_mass + law.invalid_rectangle_mass;
    assert!(
        (row.iter().sum::<f64>() - 1.0).abs() < 1e-12,
        "production elementary kernel row is not stochastic"
    );
    row
}

/// Domain matching the witness geometry (loopless complete).
fn domain_for(_state: &StrengthState) -> PairDomain {
    PairDomain::Complete {
        node_count: NODES,
        self_loops: false,
    }
}

/// Independent reference elementary kernel from the reversible-flow MH
/// construction over independently enumerated fibers.
fn reference_kernel(
    states: &[OccState],
    weights: &[f64],
    index: &HashMap<OccState, usize>,
) -> Vec<Vec<f64>> {
    let n = states.len();
    let pi: Vec<f64> = {
        let total: f64 = weights.iter().sum();
        weights.iter().map(|w| w / total).collect()
    };

    // Lump the proposal mass per unordered target state.
    let mut q: Vec<Vec<f64>> = states.iter().map(|_| vec![0.0; n]).collect();
    for (i, state) in states.iter().enumerate() {
        let m = state.len();
        assert!(
            m >= 2,
            "witness fiber states must have at least 2 occupied cells"
        );
        for (a, b) in state.iter().map(|&((s, t), _)| (s, t)) {
            let partners: Vec<(u64, u64)> = state
                .iter()
                .map(|&((s, t), _)| (s, t))
                .filter(|&(c, d)| (c, d) != (a, b) && c != a && d != b)
                .collect();
            let v = partners.len();
            assert!(v >= 1);
            for (c, d) in partners {
                let mut occ: HashMap<(u64, u64), OccNum> = state.iter().copied().collect();
                for (cell, delta) in [((a, b), -1i64), ((c, d), -1), ((a, d), 1), ((c, b), 1)] {
                    let value = (occ.get(&cell).copied().unwrap_or(0) as i64) + delta;
                    assert!(value >= 0);
                    if value == 0 {
                        occ.remove(&cell);
                    } else {
                        occ.insert(cell, value as OccNum);
                    }
                }
                let mut proposed: OccState = occ.into_iter().collect();
                proposed.sort_unstable();
                // Invalid draws (inadmissible rectangle) stay on the
                // diagonal and are filled by the row normalization below.
                if let Some(&j) = index.get(&proposed) {
                    q[i][j] += 1.0 / (m as f64 * v as f64);
                }
            }
        }
    }

    // Reversible-flow MH kernel: p_ij = min(pi_i q_ij, pi_j q_ji)/pi_i.
    let mut p = vec![vec![0.0; n]; n];
    for i in 0..n {
        let mut off_diagonal = 0.0;
        for j in 0..n {
            if i == j {
                continue;
            }
            let flow_ij = pi[i] * q[i][j];
            let flow_ji = pi[j] * q[j][i];
            let p_ij = flow_ij.min(flow_ji) / pi[i];
            p[i][j] = p_ij;
            off_diagonal += p_ij;
        }
        p[i][i] = 1.0 - off_diagonal;
        assert!((p[i].iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
    p
}

fn matrix_power(p: &[Vec<f64>], power: usize) -> Vec<Vec<f64>> {
    let n = p.len();
    let mut result = vec![vec![0.0; n]; n];
    for (i, row) in result.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..power {
        let mut next = vec![vec![0.0; n]; n];
        for i in 0..n {
            for k in 0..n {
                let pik = p[i][k];
                if pik == 0.0 {
                    continue;
                }
                for j in 0..n {
                    next[i][j] += pik * result[k][j];
                }
            }
        }
        result = next;
    }
    result
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Build the production chain on a witness table and return the resolved
/// per-sweep proposal count.
fn resolved_sweep_count(
    family: OccupationFamily,
    table: &[(u64, u64, OccNum)],
    override_count: Option<usize>,
) -> (FixedStrengthChain<'static>, usize) {
    let state = build_state(table);
    let domain = PairDomain::Complete {
        node_count: NODES,
        self_loops: false,
    };
    let config = McmcConfig {
        burn_in_sweeps: 0,
        sweeps_per_sample: 1,
        proposals_per_sweep: override_count,
        seed: 42,
    };
    let target = StrengthTarget::new(family);
    let chain = FixedStrengthChain::new(state, target, domain, config).unwrap();
    let resolved = chain.proposals_per_sweep();
    (chain, resolved)
}

// ---------------------------------------------------------------------------
// Counters on the production chain
// ---------------------------------------------------------------------------

fn assert_sweep_counters(
    family: OccupationFamily,
    table: &[(u64, u64, OccNum)],
    override_count: Option<usize>,
) {
    let (mut chain, resolved) = resolved_sweep_count(family, table, override_count);
    let mut rng = StdRng::seed_from_u64(7);

    let before = chain.counters.proposals;
    chain.sweep(&mut rng);
    assert_eq!(chain.counters.proposals - before, resolved as u64);

    // A gamma change must leave the resolved schedule untouched.
    chain.set_target({
        let mut t = StrengthTarget::new(family);
        t.set_gamma(1.25);
        t
    });
    chain.sweep(&mut rng);
    assert_eq!(chain.counters.proposals - before, 2 * resolved as u64);
}

#[test]
fn sweep_counters_fixed_witness() {
    for family in [
        OccupationFamily::ME,
        OccupationFamily::B { layers: 2 },
        OccupationFamily::W { layers: 1 },
    ] {
        // L = max(1, 2N, min(T, A)) = max(1, 8, min(12, 12)) = 12.
        for table in [full_witness(), sparse_witness()] {
            assert_sweep_counters(family, &table, None);
            assert_sweep_counters(family, &table, Some(7));
        }
    }
}

#[test]
fn sweep_counters_complete_minus_domain() {
    // Loopless margins (3, 3, 3, 3) with (0, 1) excluded from the domain.
    // T = 12, A = 12 - 1 = 11, so L = max(1, 8, min(12, 11)) = 11.
    let table: Vec<(u64, u64, OccNum)> = vec![
        (0, 2, 1),
        (0, 3, 2),
        (1, 0, 2),
        (1, 2, 1),
        (2, 0, 1),
        (2, 1, 1),
        (2, 3, 1),
        (3, 1, 2),
        (3, 2, 1),
    ];
    let state = build_state(&table);
    let domain = PairDomain::CompleteMinus {
        node_count: NODES,
        self_loops: false,
        excluded: std::iter::once((0u64, 1u64)).collect(),
    };
    let config = McmcConfig {
        burn_in_sweeps: 0,
        sweeps_per_sample: 1,
        proposals_per_sweep: None,
        seed: 42,
    };
    let target = StrengthTarget::new(OccupationFamily::ME);
    let mut chain = FixedStrengthChain::new(state, target, domain, config).unwrap();
    assert_eq!(chain.proposals_per_sweep(), 11);
    let before = chain.counters.proposals;
    let mut rng = StdRng::seed_from_u64(7);
    chain.sweep(&mut rng);
    assert_eq!(chain.counters.proposals - before, 11);
}

#[test]
fn sweep_counters_empty_residual() {
    // Empty state, loopless N = 4: T = 0, A = 12, L = max(1, 8, 0) = 8.
    let state = build_state(&[]);
    let domain = PairDomain::Complete {
        node_count: NODES,
        self_loops: false,
    };
    let config = McmcConfig {
        burn_in_sweeps: 0,
        sweeps_per_sample: 1,
        proposals_per_sweep: None,
        seed: 42,
    };
    let target = StrengthTarget::new(OccupationFamily::ME);
    let mut chain = FixedStrengthChain::new(state, target, domain, config).unwrap();
    assert_eq!(chain.proposals_per_sweep(), 8);
    let before = chain.counters.proposals;
    let mut rng = StdRng::seed_from_u64(7);
    chain.sweep(&mut rng);
    assert_eq!(chain.counters.proposals - before, 8);
    // Every proposal is a hold (no occupied pairs to move).
    assert_eq!(chain.counters.held, 8);
}

#[test]
fn sweep_counters_total_exceeds_admissible() {
    // N = 3 with loops allowed: A = 9, T = 12 > 9, L = max(1, 6, 9) = 9.
    let table: Vec<(u64, u64, OccNum)> = vec![
        (0, 0, 2),
        (0, 1, 1),
        (0, 2, 1),
        (1, 0, 1),
        (1, 1, 2),
        (1, 2, 1),
        (2, 0, 1),
        (2, 1, 1),
        (2, 2, 2),
    ];
    let state = build_state(&table);
    let domain = PairDomain::Complete {
        node_count: 3,
        self_loops: true,
    };
    let config = McmcConfig {
        burn_in_sweeps: 0,
        sweeps_per_sample: 1,
        proposals_per_sweep: None,
        seed: 42,
    };
    let target = StrengthTarget::new(OccupationFamily::ME);
    let mut chain = FixedStrengthChain::new(state, target, domain, config).unwrap();
    assert_eq!(chain.proposals_per_sweep(), 9);
    let before = chain.counters.proposals;
    let mut rng = StdRng::seed_from_u64(7);
    chain.sweep(&mut rng);
    assert_eq!(chain.counters.proposals - before, 9);
}

#[test]
fn sweep_counters_production_entry_point() {
    // Through the public sampling pipeline: burn-in collapses to one
    // sweep (0 + max(1)) and one thinning sweep, so the production
    // counters must record 2 sweeps x 12 proposals = 24.
    let prob = FixedStrengthProblem::new(
        OccupationFamily::ME,
        vec![3, 3, 3, 3],
        vec![3, 3, 3, 3],
        PairDomain::Complete {
            node_count: NODES,
            self_loops: false,
        },
        vec![],
    )
    .unwrap()
    .into_residual()
    .unwrap();
    let config = McmcConfig {
        burn_in_sweeps: 0,
        sweeps_per_sample: 1,
        proposals_per_sweep: None,
        seed: 42,
    };
    let (network, metrics) = sample_fixed_strength_bench(prob, config).unwrap();
    assert_eq!(metrics.mcmc_proposals, 24);
    // The sampled network conserves the witness margins exactly.
    for node in 0..NODES {
        let out: OccNum = (0..network.sources.len())
            .filter(|&k| network.sources[k] as usize == node)
            .map(|k| network.occ_nums[k])
            .sum();
        let inp: OccNum = (0..network.targets.len())
            .filter(|&k| network.targets[k] as usize == node)
            .map(|k| network.occ_nums[k])
            .sum();
        assert_eq!(out, 3);
        assert_eq!(inp, 3);
    }
}

// ---------------------------------------------------------------------------
// Elementary kernel: detailed balance, sweep invariance, negative control
// ---------------------------------------------------------------------------

fn family_case(family: OccupationFamily) -> (Vec<OccState>, Vec<f64>, HashMap<OccState, usize>) {
    let fiber = enumerate_fiber(family);
    let states: Vec<OccState> = fiber.iter().map(|(s, _)| s.clone()).collect();
    let weights: Vec<f64> = fiber.iter().map(|(_, w)| *w).collect();
    let index: HashMap<OccState, usize> = states
        .iter()
        .enumerate()
        .map(|(i, s)| (s.clone(), i))
        .collect();
    (states, weights, index)
}

fn build_target(family: OccupationFamily, gamma: f64) -> StrengthTarget<'static> {
    let mut target = StrengthTarget::new(family);
    target.set_gamma(gamma);
    target
}

#[test]
fn fixed_sweep_is_invariant_from_target() {
    for family in [
        OccupationFamily::ME,
        OccupationFamily::B { layers: 2 },
        OccupationFamily::W { layers: 1 },
    ] {
        let (states, weights, index) = family_case(family);
        let n = states.len();
        let pi: Vec<f64> = {
            let total: f64 = weights.iter().sum();
            weights.iter().map(|w| w / total).collect()
        };

        // Production elementary kernel over the whole fiber.
        let mut production = vec![vec![0.0; n]; n];
        for (i, state_pairs) in states.iter().enumerate() {
            let state = StrengthState::new(NODES, state_pairs.to_vec());
            let target = build_target(family, 0.0);
            production[i] = production_kernel_row(&state, &target, &index);
        }

        // Independent reference kernel.
        let reference = reference_kernel(&states, &weights, &index);
        for i in 0..n {
            assert!(
                max_abs_diff(&production[i], &reference[i]) < 1e-12,
                "{family:?}: production and reference elementary kernels disagree in row {i}"
            );
        }

        // Elementary pi-weighted detailed balance.
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (pi[i] * production[i][j] - pi[j] * production[j][i]).abs() < 1e-12,
                    "{family:?}: detailed balance violated at ({i}, {j})"
                );
            }
        }

        // The fixed sweep length comes from the production chain.
        let (chain, resolved) = resolved_sweep_count(family, &full_witness(), None);
        assert_eq!(resolved, 12);
        drop(chain);

        // pi @ P^L == pi for the production kernel.
        let kernel = matrix_power(&production, resolved);
        let mut after = pi.clone();
        for k in 0..n {
            after[k] = (0..n).map(|i| pi[i] * kernel[i][k]).sum();
        }
        assert!(
            max_abs_diff(&after, &pi) < 1e-12,
            "{family:?}: fixed sweep kernel is not pi-invariant"
        );

        // Negative control: the old variable-length schedule
        // K_old = P^max(E(x), 2N, 1) must fail invariance.
        let mut old_schedule = vec![0.0; n];
        for (i, state_pairs) in states.iter().enumerate() {
            let ell = state_pairs.len().max(2 * NODES).max(1);
            let power = matrix_power(&production, ell);
            for j in 0..n {
                old_schedule[j] += pi[i] * power[i][j];
            }
        }
        let bias = max_abs_diff(&old_schedule, &pi);
        assert!(
            bias > 1e-6,
            "{family:?}: negative control unexpectedly invariant (bias {bias:.3e})"
        );
    }
}

#[test]
fn cost_tilted_law_is_invariant_from_target() {
    // Nonconstant finite costs from projected XY coordinates.
    let x: Vec<f64> = vec![0.0, 1.0, 3.0, 2.0];
    let y: Vec<f64> = vec![0.0, 2.0, 1.0, 3.0];
    let xy = menobis_core::pairs::EuclideanCostProvider { x: &x, y: &y };
    let gamma = 0.7;

    for family in [
        OccupationFamily::ME,
        OccupationFamily::B { layers: 2 },
        OccupationFamily::W { layers: 1 },
    ] {
        let (states, weights, index) = family_case(family);
        let n = states.len();
        let tilted: Vec<f64> = weights
            .iter()
            .zip(states.iter())
            .map(|(w, state)| {
                let cost: f64 = state
                    .iter()
                    .map(|&((s, t), o)| o as f64 * xy.cost(s as usize, t as usize).unwrap())
                    .sum();
                w * (-gamma * cost).exp()
            })
            .collect();
        let pi: Vec<f64> = {
            let total: f64 = tilted.iter().sum();
            tilted.iter().map(|w| w / total).collect()
        };

        // Production kernel with the cost-tilted target (fixed gamma).
        let mut production = vec![vec![0.0; n]; n];
        for (i, state_pairs) in states.iter().enumerate() {
            let state = StrengthState::new(NODES, state_pairs.to_vec());
            let target = StrengthTarget::with_costs(family, &xy);
            let mut target = target;
            target.set_gamma(gamma);
            production[i] = production_kernel_row(&state, &target, &index);
        }

        // Independent tilted reference kernel.
        let reference = reference_kernel(&states, &tilted, &index);
        for i in 0..n {
            assert!(
                max_abs_diff(&production[i], &reference[i]) < 1e-12,
                "{family:?} (gamma={gamma}): tilted kernels disagree in row {i}"
            );
        }

        // Elementary pi-weighted detailed balance under the tilt.
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (pi[i] * production[i][j] - pi[j] * production[j][i]).abs() < 1e-12,
                    "{family:?} (gamma={gamma}): tilted detailed balance violated at ({i}, {j})"
                );
            }
        }

        // pi @ P^L == pi_tilted for the fixed sweep.
        let kernel = matrix_power(&production, 12);
        let mut after = pi.clone();
        for k in 0..n {
            after[k] = (0..n).map(|i| pi[i] * kernel[i][k]).sum();
        }
        assert!(
            max_abs_diff(&after, &pi) < 1e-12,
            "{family:?} (gamma={gamma}): fixed sweep kernel is not tilted-invariant"
        );
    }
}
