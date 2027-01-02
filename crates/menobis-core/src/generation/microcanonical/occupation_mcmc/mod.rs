//! Fixed-strength microcanonical samplers for ME, B, and W.
//!
//! This module provides exact and MCMC-based sampling from the
//! microcanonical ensemble with fixed out- and in-strength sequences.
//!
//! # Backend
//!
//! - **Cycle MCMC**: generic 4-cycle Metropolis chain for all families
//!   and restricted domains.

pub mod chain;
pub mod compressed;
pub mod cost;
pub mod cost_fit;
pub mod domain;
pub mod errors;
pub mod fixed_degree_init;
pub mod fixed_degrees;
pub mod fixed_edges;
pub mod initializer;
pub mod move_cycle;
pub mod problem;
pub mod rectangle;
mod reduction;
pub mod repair;
pub mod state;
pub mod target;

pub use chain::sample_fixed_strength;
pub use chain::sample_fixed_strength_degree;
pub use chain::sample_fixed_strength_edges;
pub use compressed::FlowTable;
