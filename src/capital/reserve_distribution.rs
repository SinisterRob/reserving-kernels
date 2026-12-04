//! Empirical reserve distribution summary, coherent risk measures, and proper
//! scoring rules delegated to [`actuarial_core::distribution`].

use crate::error::ReservingError;

pub use actuarial_core::distribution::EmpiricalDistributionSummary as ReserveDistributionSummary;

/// Lightweight view over a slice of simulated reserve samples providing
/// direct coherent risk-measure and proper-scoring methods (CAS Monograph No. 15).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReserveDistribution<'a> {
    samples: &'a [f64],
}

impl<'a> ReserveDistribution<'a> {
    /// Wrap a slice of simulated reserve samples.
    #[inline]
    pub const fn new(samples: &'a [f64]) -> Self {
        Self { samples }
    }

    /// Underlying sample slice.
    #[inline]
    pub const fn samples(&self) -> &'a [f64] {
        self.samples
    }

    /// Sample arithmetic mean.
    #[inline]
    pub fn mean(&self) -> Result<f64, ReservingError> {
        mean(self.samples)
    }

    /// Unbiased sample variance.
    #[inline]
    pub fn variance(&self) -> Result<f64, ReservingError> {
        variance(self.samples)
    }

    /// Unbiased sample standard deviation.
    #[inline]
    pub fn std_dev(&self) -> Result<f64, ReservingError> {
        std_dev(self.samples)
    }

    /// Empirical quantile at probability `p in [0, 1]`.
    #[inline]
    pub fn quantile(&self, p: f64) -> Result<f64, ReservingError> {
        quantile(self.samples, p)
    }

    /// Least-quantile Value at Risk at level `p in [0, 1]` (CAS Monograph 15, Alg. 3.4.2).
    #[inline]
    pub fn var(&self, p: f64) -> Result<f64, ReservingError> {
        var_least(self.samples, p)
    }

    /// Exact subadditive coherent Tail Value at Risk at level `p in [0, 1]` (CAS Monograph 15, Alg. 3.4.3).
    #[inline]
    pub fn tvar(&self, p: f64) -> Result<f64, ReservingError> {
        tvar_coherent(self.samples, p)
    }

    /// Range Value at Risk over `[p_low, p_high]` (CAS Monograph 15).
    #[inline]
    pub fn rvar(&self, p_low: f64, p_high: f64) -> Result<f64, ReservingError> {
        rvar(self.samples, p_low, p_high)
    }

    /// Empirical exceedance probability `P(X > threshold)`.
    #[inline]
    pub fn prob_exceeding(&self, threshold: f64) -> Result<f64, ReservingError> {
        probability_exceeding(self.samples, threshold)
    }

    /// Exact empirical Continuous Ranked Probability Score against realized `actual`.
    #[inline]
    pub fn crps(&self, actual: f64) -> Result<f64, ReservingError> {
        crps_empirical(self.samples, actual)
    }

    /// Empirical Probability Integral Transform `F_n(actual)`.
    #[inline]
    pub fn pit(&self, actual: f64) -> Result<f64, ReservingError> {
        pit_empirical(self.samples, actual)
    }

    /// Full summary of moments, quantiles, and coherent risk measures.
    #[inline]
    pub fn summary(&self) -> Result<ReserveDistributionSummary, ReservingError> {
        summarize(self.samples)
    }
}

#[allow(dead_code)]
#[inline]
pub(crate) fn validate_prob(p: f64) -> Result<(), ReservingError> {
    actuarial_core::distribution::validate_prob(p).map_err(Into::into)
}

/// Sample arithmetic mean.
#[inline]
pub fn mean(values: &[f64]) -> Result<f64, ReservingError> {
    actuarial_core::distribution::mean(values).map_err(Into::into)
}

/// Unbiased sample variance.
#[inline]
pub fn variance(values: &[f64]) -> Result<f64, ReservingError> {
    actuarial_core::distribution::variance(values).map_err(Into::into)
}

/// Unbiased sample standard deviation.
#[inline]
pub fn std_dev(values: &[f64]) -> Result<f64, ReservingError> {
    actuarial_core::distribution::std_dev(values).map_err(Into::into)
}

/// Empirical quantile at probability `p in [0, 1]`.
#[inline]
pub fn quantile(values: &[f64], p: f64) -> Result<f64, ReservingError> {
    actuarial_core::distribution::quantile(values, p).map_err(Into::into)
}

/// Least-quantile Value at Risk at level `p in [0, 1]`.
#[inline]
pub fn var_least(values: &[f64], p: f64) -> Result<f64, ReservingError> {
    actuarial_core::distribution::var_least(values, p).map_err(Into::into)
}

/// Zero-based index of the least-quantile VaR rank in a sorted sample.
#[inline]
pub fn var_least_index(sample_count: usize, p: f64) -> Result<usize, ReservingError> {
    actuarial_core::distribution::var_least_index(sample_count, p).map_err(Into::into)
}

/// Empirical Tail Value at Risk at level `p in [0, 1]`.
#[inline]
pub fn tvar(values: &[f64], p: f64) -> Result<f64, ReservingError> {
    actuarial_core::distribution::tvar(values, p).map_err(Into::into)
}

/// Exact subadditive coherent Tail Value at Risk at level `p in [0, 1]`.
#[inline]
pub fn tvar_coherent(values: &[f64], p: f64) -> Result<f64, ReservingError> {
    actuarial_core::distribution::tvar_coherent(values, p).map_err(Into::into)
}

/// Range Value at Risk over `[p_low, p_high]`.
#[inline]
pub fn rvar(values: &[f64], p_low: f64, p_high: f64) -> Result<f64, ReservingError> {
    actuarial_core::distribution::rvar(values, p_low, p_high).map_err(Into::into)
}

/// Empirical exceedance probability `P(X > threshold)`.
#[inline]
pub fn probability_exceeding(values: &[f64], threshold: f64) -> Result<f64, ReservingError> {
    actuarial_core::distribution::probability_exceeding(values, threshold).map_err(Into::into)
}

/// Full summary of moments, quantiles, and coherent risk measures.
#[inline]
pub fn summarize(values: &[f64]) -> Result<ReserveDistributionSummary, ReservingError> {
    actuarial_core::distribution::summarize(values).map_err(Into::into)
}

#[inline]
pub(crate) fn summarize_with_scratch(
    values: &[f64],
    scratch: &mut Vec<f64>,
    already_validated: bool,
) -> Result<ReserveDistributionSummary, ReservingError> {
    actuarial_core::distribution::summarize_with_scratch(values, scratch, already_validated)
        .map_err(Into::into)
}

/// Exact empirical Continuous Ranked Probability Score against realized `observed`.
#[inline]
pub fn crps_empirical(draws: &[f64], observed: f64) -> Result<f64, ReservingError> {
    actuarial_core::distribution::crps_empirical(draws, observed).map_err(Into::into)
}

/// Empirical Probability Integral Transform `F_n(observed)`.
#[inline]
pub fn pit_empirical(draws: &[f64], observed: f64) -> Result<f64, ReservingError> {
    actuarial_core::distribution::pit_empirical(draws, observed).map_err(Into::into)
}

/// Winkler interval score at nominal coverage `1 - alpha`.
#[inline]
pub fn interval_score(draws: &[f64], observed: f64, alpha: f64) -> Result<f64, ReservingError> {
    actuarial_core::distribution::interval_score(draws, observed, alpha).map_err(Into::into)
}
