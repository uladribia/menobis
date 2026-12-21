//! Focused release benchmarks for Milestone C (plan tasks 6 and 7).
//!
//! Run individually in release mode:
//!
//! ```text
//! cargo test -p menobis-test-oracles --release --test milestone_c_benchmarks \
//!     -- --ignored --nocapture
//! ```
//!
//! Compares the fixed-(s,k) production path (return-change tracking off)
//! against the bench path (tracking on) on the same problems — isolating
//! the task-6 tracking overhead — and reports canonical row throughput
//! and direct-allocation throughput for the task-7 cases. Timing is
//! wall-clock; medians over repeated runs with matched seeds are printed
//! for the handoff record. These benchmarks do not assert timings; they
//! only require constraint preservation.

use std::time::Instant;

use menobis_core::generation::canonical::sample_strength_multinomial;
use menobis_core::generation::microcanonical::conditional::fixed_total::allocate_fixed_total_with_rng;
use menobis_core::generation::microcanonical::mcmc::McmcConfig;
use menobis_core::generation::microcanonical::occupation_mcmc::chain::{
    sample_fixed_strength_degree, sample_fixed_strength_degree_bench,
};
use menobis_core::generation::microcanonical::occupation_mcmc::domain::PairDomain;
use menobis_core::generation::microcanonical::occupation_mcmc::fixed_degrees::DegreeTraceConfig;
use menobis_core::generation::microcanonical::occupation_mcmc::problem::FixedStrengthProblem;
use menobis_core::model::family::OccupationFamily;
use menobis_core::OccNum;
use rand::rngs::StdRng;
use rand::SeedableRng;

fn sk_problem(n: usize) -> (FixedStrengthProblem, Vec<u32>, Vec<u32>) {
    // Dense witness: unit-ish strengths with a mild skew, degrees = s/2.
    let s_out: Vec<OccNum> = (0..n).map(|i| 6 + (i % 5) as OccNum).collect();
    let s_in: Vec<OccNum> = (0..n).map(|i| 6 + ((i + 2) % 5) as OccNum).collect();
    let degree_out: Vec<u32> = s_out.iter().map(|&s| (s / 2) as u32).collect();
    let degree_in: Vec<u32> = s_in.iter().map(|&s| (s / 2) as u32).collect();
    let domain = PairDomain::Complete {
        node_count: n,
        self_loops: false,
    };
    let problem =
        FixedStrengthProblem::new(OccupationFamily::ME, s_out, s_in, domain, vec![]).unwrap();
    (problem, degree_out, degree_in)
}

#[test]
#[ignore = "release benchmark; run with --ignored --nocapture"]
fn sk_tracking_on_off() {
    for n in [100usize, 500] {
        let (problem, degree_out, degree_in) = sk_problem(n);
        let config = McmcConfig {
            burn_in_sweeps: 5,
            sweeps_per_sample: 2,
            proposals_per_sweep: None,
            seed: 7,
        };
        let degree_config = DegreeTraceConfig::default();
        let expected_total: OccNum = problem.strength_out.iter().sum();

        // Matched-seed medians over five alternating repetitions
        // (plan benchmark protocol: one warm-up, five timed repetitions,
        // median and min/max, speedup = parent median / new median).
        let mut production_times = Vec::new();
        let mut tracking_times = Vec::new();
        let mut attempts = 0u64;
        let mut returns = 0u64;
        for rep in 0..5u64 {
            let cfg = McmcConfig {
                seed: 7 + rep,
                ..config.clone()
            };
            let t0 = Instant::now();
            let network = sample_fixed_strength_degree(
                problem.clone(),
                degree_out.clone(),
                degree_in.clone(),
                cfg.clone(),
                degree_config,
            )
            .unwrap();
            production_times.push(t0.elapsed().as_secs_f64());
            assert_eq!(network.occ_nums.iter().sum::<OccNum>(), expected_total);

            let t0 = Instant::now();
            let (network_bench, bench) = sample_fixed_strength_degree_bench(
                problem.clone(),
                degree_out.clone(),
                degree_in.clone(),
                cfg,
                degree_config,
            )
            .unwrap();
            tracking_times.push(t0.elapsed().as_secs_f64());
            assert_eq!(
                network_bench.occ_nums.iter().sum::<OccNum>(),
                expected_total
            );
            attempts = bench.degree_trace.trace_attempts;
            returns = bench.degree_trace.successful_returns;
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let production_s = median(&mut production_times);
        let tracking_s = median(&mut tracking_times);

        println!(
            "(s,k) N={n}: production(track=off) median {production_s:.3}s \
             [min {:.3}, max {:.3}], bench(track=on) median {tracking_s:.3}s \
             [min {:.3}, max {:.3}], overhead x{:.2} \
             (attempts {attempts}, departed-returns {returns})",
            production_times[0],
            production_times[production_times.len() - 1],
            tracking_times[0],
            tracking_times[tracking_times.len() - 1],
            tracking_s / production_s,
        );
    }
}

#[test]
#[ignore = "release benchmark; run with --ignored --nocapture"]
fn canonical_throughput() {
    // N = 1000, T = N and T = 20N (plan benchmark table).
    let n = 1000usize;
    let x: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64 * 0.25).collect();
    let y: Vec<f64> = (0..n).map(|i| 1.0 + ((i + 3) % 5) as f64 * 0.5).collect();
    for &total in [n as u64, 20 * n as u64].iter() {
        // Warm-up.
        let _ = sample_strength_multinomial(&x, &y, total, false, 0).unwrap();
        let trials = 5;
        let mut durations = Vec::with_capacity(trials);
        for seed in 7..7 + trials {
            let t0 = Instant::now();
            let net =
                sample_strength_multinomial(&x, &y, total, false, u64::from(seed as u32)).unwrap();
            durations.push(t0.elapsed().as_secs_f64());
            assert_eq!(net.occ_nums.iter().sum::<u64>(), total);
        }
        durations.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = durations[durations.len() / 2];
        println!(
            "canonical N={n} T={total}: median {median:.4}s per draw \
             (min {:.4}, max {:.4})",
            durations[0],
            durations[durations.len() - 1]
        );
    }
}

#[test]
#[ignore = "release benchmark; run with --ignored --nocapture"]
fn direct_allocation_throughput() {
    // W(1) and B(2) at E=1000, T between E and 2E (plan benchmark table).
    let e = 1000usize;
    for (family, label) in [
        (OccupationFamily::W { layers: 1 }, "W(1)"),
        (OccupationFamily::B { layers: 2 }, "B(2)"),
    ] {
        let t = (e as OccNum) + 700;
        let config = McmcConfig::new(0, 0, 7);
        // Warm-up.
        let _ = allocate_fixed_total_with_rng(family, e, t, &config, &mut StdRng::seed_from_u64(0))
            .unwrap();
        let trials = 2000;
        let t0 = Instant::now();
        for seed in 0..trials as u64 {
            let (occ, _tag) = allocate_fixed_total_with_rng(
                family,
                e,
                t,
                &config,
                &mut StdRng::seed_from_u64(seed),
            )
            .unwrap();
            assert_eq!(occ.iter().sum::<OccNum>(), t);
        }
        let total = t0.elapsed().as_secs_f64();
        println!(
            "direct allocation {label} E={e} T={t}: {:.2} us per allocation",
            total * 1e6 / trials as f64
        );
    }
}
