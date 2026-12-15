//! Stochastic reserving: Mack, bootstrap ODP, GLMs, Clark MLE, Bayesian/Meyers,
//! multivariate models, 1-year reserve run-off, and micro-level models.

// Shared tridiagonal ODP factor used by `bootstrap_odp` and `glm_reserving`.
pub(crate) mod odp_tridiagonal;

pub mod bayesian_reserving;
pub mod bootstrap_odp;
pub mod clark_mle;
pub mod glm_reserving;
pub mod hertig;
pub mod kalman_reserving;
pub mod mack;
pub mod mack_bf;
pub mod merz_wuthrich;
pub mod micro_reserving;
pub mod multivariate_cl;
pub mod multivariate_mack;
pub mod paid_incurred_chain;
pub mod ptf_regression;
pub mod reserve_runoff;

/// Log of the ratio of two validated positive observations. Keep the direct
/// ratio near one and switch to logs if the ratio itself loses range.
fn log_ratio(next: f64, current: f64) -> f64 {
    let ratio = next / current;
    if ratio.is_normal() {
        ratio.ln()
    } else {
        next.ln() - current.ln()
    }
}
