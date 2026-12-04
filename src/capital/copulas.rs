//! Tail-dependent copulas delegated to [`actuarial_core::copulas`].

use crate::capital::correlation::{CorrelationRepair, CorrelationType};
use crate::error::ReservingError;

pub use crate::capital::correlation::repair_correlation_matrix;
pub use crate::special::student_t_cdf;
#[allow(unused_imports)]
pub(crate) use actuarial_core::copulas::sample_ln_gamma;
pub use actuarial_core::copulas::{CopulaSampleResult, GumbelHacCluster, MAX_COPULA_SAMPLES};

/// Exact analytical symmetric upper/lower tail-dependence coefficient for a bivariate Student-$t$ copula.
#[inline]
pub fn student_t_tail_dependence(nu: f64, rho: f64) -> Result<f64, ReservingError> {
    actuarial_core::copulas::student_t_tail_dependence(nu, rho).map_err(Into::into)
}

/// Apply copula uniform draws to empirical marginal scenario vectors by rank matching.
#[inline]
pub fn apply_copula_reordering(
    marginals: &[&[f64]],
    copula_uniforms: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, ReservingError> {
    actuarial_core::copulas::apply_copula_reordering(marginals, copula_uniforms).map_err(Into::into)
}

/// Sample `n_samples` vectors from a `dim`-dimensional Student-$t$ copula.
#[inline]
pub fn student_t_copula_sample(
    target_corr: &[f64],
    dim: usize,
    nu: f64,
    corr_type: CorrelationType,
    n_samples: usize,
    seed: u64,
) -> Result<CopulaSampleResult, ReservingError> {
    actuarial_core::copulas::student_t_copula_sample(
        target_corr,
        dim,
        nu,
        corr_type,
        n_samples,
        seed,
    )
    .map_err(Into::into)
}

/// Sample `n_samples` vectors from a `dim`-dimensional Student-$t$ copula with explicit correlation repair.
#[inline]
pub fn student_t_copula_sample_with_repair(
    target_corr: &[f64],
    dim: usize,
    nu: f64,
    corr_type: CorrelationType,
    n_samples: usize,
    seed: u64,
    repair: CorrelationRepair,
) -> Result<CopulaSampleResult, ReservingError> {
    actuarial_core::copulas::student_t_copula_sample_with_repair(
        target_corr,
        dim,
        nu,
        corr_type,
        n_samples,
        seed,
        repair,
    )
    .map_err(Into::into)
}

/// Convert Kendall's `τ ∈ [0, 1)` to Clayton parameter `θ = 2τ / (1 - τ)`.
#[inline]
pub fn clayton_theta_from_tau(tau: f64) -> Result<f64, ReservingError> {
    actuarial_core::copulas::clayton_theta_from_tau(tau).map_err(Into::into)
}

/// Analytical lower tail-dependence coefficient `λ_L = 2^{-1/θ}` for Clayton.
#[inline]
pub fn clayton_lower_tail_dependence(theta: f64) -> Result<f64, ReservingError> {
    actuarial_core::copulas::clayton_lower_tail_dependence(theta).map_err(Into::into)
}

/// Convert Kendall's `τ ∈ [0, 1)` to Gumbel parameter `θ = 1 / (1 - τ)`.
#[inline]
pub fn gumbel_theta_from_tau(tau: f64) -> Result<f64, ReservingError> {
    actuarial_core::copulas::gumbel_theta_from_tau(tau).map_err(Into::into)
}

/// Analytical upper tail-dependence coefficient `λ_U = 2 - 2^{1/θ}` for Gumbel.
#[inline]
pub fn gumbel_upper_tail_dependence(theta: f64) -> Result<f64, ReservingError> {
    actuarial_core::copulas::gumbel_upper_tail_dependence(theta).map_err(Into::into)
}

/// Sample `n_samples` vectors from a `dim`-dimensional Clayton copula.
#[inline]
pub fn clayton_copula_sample(
    dim: usize,
    theta: f64,
    n_samples: usize,
    seed: u64,
) -> Result<CopulaSampleResult, ReservingError> {
    actuarial_core::copulas::clayton_copula_sample(dim, theta, n_samples, seed).map_err(Into::into)
}

/// Sample `n_samples` vectors from a `dim`-dimensional Gumbel copula.
#[inline]
pub fn gumbel_copula_sample(
    dim: usize,
    theta: f64,
    n_samples: usize,
    seed: u64,
) -> Result<CopulaSampleResult, ReservingError> {
    actuarial_core::copulas::gumbel_copula_sample(dim, theta, n_samples, seed).map_err(Into::into)
}

/// Two-level Gumbel Hierarchical Archimedean Copula (McNeil 2008), backed by
/// [`actuarial_core::copulas::GumbelHac`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct GumbelHac(actuarial_core::copulas::GumbelHac);

impl GumbelHac {
    /// Construct and validate a Gumbel HAC tree, enforcing `1 <= θ_root <= θ_c`.
    #[inline]
    pub fn try_new(
        root_theta: f64,
        clusters: Vec<GumbelHacCluster>,
    ) -> Result<Self, ReservingError> {
        actuarial_core::copulas::GumbelHac::try_new(root_theta, clusters)
            .map(Self)
            .map_err(Into::into)
    }

    /// Root Gumbel parameter `θ_0`.
    #[inline]
    pub const fn root_theta(&self) -> f64 {
        self.0.root_theta()
    }

    /// Total number of leaf variables across all clusters.
    #[inline]
    pub const fn total_dim(&self) -> usize {
        self.0.total_dim()
    }

    /// Cluster definitions.
    #[inline]
    pub fn clusters(&self) -> &[GumbelHacCluster] {
        self.0.clusters()
    }

    /// Draw `n_samples` vectors from the Gumbel HAC in log-domain.
    #[inline]
    pub fn sample(
        &self,
        n_samples: usize,
        seed: u64,
    ) -> Result<CopulaSampleResult, ReservingError> {
        self.0.sample(n_samples, seed).map_err(Into::into)
    }
}
