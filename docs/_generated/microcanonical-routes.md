<!-- GENERATED FILE. DO NOT EDIT BY HAND. -->

## Microcanonical sampling routes

_Registry source SHA: `e12cccf` · generated: 2026-12-21T22:36:48+00:00_

| Constraint | Family | Controlled quantities | Backend | Arguments | Sampling algorithm |
|---|---|---|---|---|---|
| strength | ME | strengths exact | `microcanonical_fixed_strength` | strength_in, strength_out | 4-cycle MCMC, fixed sweep length |
| strength_cost | ME | strengths exact, cost in expectation | `microcanonical_fixed_strength_cost` | coord_x, coord_y, strength_in, strength_out, target_cost | cost-biased MCMC, fixed sweep length |
| strength_edges | ME | strengths, E exact | `microcanonical_fixed_strength_edges` | strength_in, strength_out, target_edges | local moves and capped bridges |
| strength_degree | ME | strengths, degree sequences exact | `microcanonical_fixed_strength_degree` | degree_in, degree_out, strength_in, strength_out | capped first-return trace |
| degree_events | ME | degree sequences, T exact | `microcanonical_fixed_kt` | degree_in, degree_out, total_events | directed switches and pair Gibbs |
| edges_events | ME | E, T exact | `microcanonical_fixed_et` | node_count, target_edges, total_events | uniform support and allocation dispatcher |
| strength | B | strengths exact | `microcanonical_fixed_strength` | strength_in, strength_out | 4-cycle MCMC, fixed sweep length |
| strength_cost | B | strengths exact, cost in expectation | `microcanonical_fixed_strength_cost` | coord_x, coord_y, strength_in, strength_out, target_cost | cost-biased MCMC, fixed sweep length |
| strength_edges | B | strengths, E exact | `microcanonical_fixed_strength_edges` | strength_in, strength_out, target_edges | local moves and capped bridges |
| strength_degree | B | strengths, degree sequences exact | `microcanonical_fixed_strength_degree` | degree_in, degree_out, strength_in, strength_out | capped first-return trace |
| degree_events | B | degree sequences, T exact | `microcanonical_fixed_kt` | degree_in, degree_out, layers, total_events | directed switches and pair Gibbs |
| edges_events | B | E, T exact | `microcanonical_fixed_et` | layers, node_count, target_edges, total_events | uniform support and allocation dispatcher |
| strength | W | strengths exact | `microcanonical_fixed_strength` | strength_in, strength_out | 4-cycle MCMC, fixed sweep length |
| strength_cost | W | strengths exact, cost in expectation | `microcanonical_fixed_strength_cost` | coord_x, coord_y, strength_in, strength_out, target_cost | cost-biased MCMC, fixed sweep length |
| strength_edges | W | strengths, E exact | `microcanonical_fixed_strength_edges` | strength_in, strength_out, target_edges | local moves and capped bridges |
| strength_degree | W | strengths, degree sequences exact | `microcanonical_fixed_strength_degree` | degree_in, degree_out, strength_in, strength_out | capped first-return trace |
| degree_events | W | degree sequences, T exact | `microcanonical_fixed_kt` | degree_in, degree_out, layers, total_events | directed switches and pair Gibbs |
| edges_events | W | E, T exact | `microcanonical_fixed_et` | layers, node_count, target_edges, total_events | uniform support and allocation dispatcher |
