//! Severity kernels: empirical claim-count ratios (reserving-specific) and
//! parametric severity distributions delegated to [`actuarial_core::severity`].

use crate::error::ReservingError;
use crate::excess::excess_layers::LayerSpec;
use crate::validate::validate_nonnegative_finite_vector;

#[allow(unused_imports)]
pub(crate) use actuarial_core::severity::{lognormal_excess, lognormal_layer, lognormal_lev};

fn divide_vectors(numerator: &[f64], denominator: &[f64]) -> Result<Vec<f64>, ReservingError> {
    let n = numerator.len();
    validate_nonnegative_finite_vector(numerator, n)?;
    validate_nonnegative_finite_vector(denominator, denominator.len())?;
    if denominator.len() != n {
        return Err(ReservingError::ShapeMismatch);
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if denominator[i] <= 0.0 {
            return Err(ReservingError::DivideByZero("count"));
        }
        let ratio = numerator[i] / denominator[i];
        if !ratio.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        out.push(ratio);
    }
    Ok(out)
}

/// Paid severity by origin, `paid / counts`.
pub fn paid_severity(paid: &[f64], counts: &[f64]) -> Result<Vec<f64>, ReservingError> {
    divide_vectors(paid, counts)
}

/// Incurred severity by origin, `incurred / counts`.
pub fn incurred_severity(incurred: &[f64], counts: &[f64]) -> Result<Vec<f64>, ReservingError> {
    divide_vectors(incurred, counts)
}

/// Ultimate severity by origin, `ultimate_loss / ultimate_count`.
pub fn ultimate_severity(
    ultimate_loss: &[f64],
    ultimate_count: &[f64],
) -> Result<Vec<f64>, ReservingError> {
    divide_vectors(ultimate_loss, ultimate_count)
}

/// Open-claim severity by origin, `case_reserve / open_claims`.
pub fn open_claim_severity(
    case_reserve: &[f64],
    open_claims: &[f64],
) -> Result<Vec<f64>, ReservingError> {
    divide_vectors(case_reserve, open_claims)
}

/// Closed-claim severity by origin, `paid / closed_claims`.
pub fn closed_claim_severity(
    paid: &[f64],
    closed_claims: &[f64],
) -> Result<Vec<f64>, ReservingError> {
    divide_vectors(paid, closed_claims)
}

/// Frequency-severity ultimate by origin, `ultimate_count * severity`.
pub fn frequency_severity_ultimate(
    ultimate_count: &[f64],
    severity: &[f64],
) -> Result<Vec<f64>, ReservingError> {
    let n = ultimate_count.len();
    validate_nonnegative_finite_vector(ultimate_count, n)?;
    validate_nonnegative_finite_vector(severity, severity.len())?;
    if severity.len() != n {
        return Err(ReservingError::ShapeMismatch);
    }
    let mut out = Vec::with_capacity(n);
    for (&count, &sev) in ultimate_count.iter().zip(severity.iter()) {
        let prod = count * sev;
        if !prod.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        out.push(prod);
    }
    Ok(out)
}

/// Parametric P&C claim severity distributions delegated to
/// [`actuarial_core::severity::SeverityDistribution`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum SeverityDistribution {
    /// Lognormal `ln(X) ~ N(mu, sigma^2)` (`sigma > 0`).
    Lognormal {
        /// Log-scale location parameter `μ`.
        mu: f64,
        /// Log-scale standard deviation `σ > 0`.
        sigma: f64,
    },
    /// Two-parameter Pareto (Type II / Lomax): `S(x) = (θ / (x + θ))^α`.
    Pareto {
        /// Tail shape parameter `α > 0`.
        alpha: f64,
        /// Scale parameter `θ > 0`.
        theta: f64,
    },
    /// Single-parameter Pareto: `S(x) = (θ / x)^α` for `x >= θ`.
    SingleParameterPareto {
        /// Tail shape parameter `α > 0`.
        alpha: f64,
        /// Threshold scale parameter `θ > 0`.
        theta: f64,
    },
    /// Exponential with mean `θ > 0`: `S(x) = exp(-x / θ)`.
    Exponential {
        /// Mean severity `θ > 0`.
        mean: f64,
    },
    /// Mixed Exponential (Keatinge 1999; ISO ILF standard).
    MixedExponential {
        /// Positive mixture weights summing to `1.0`.
        weights: Vec<f64>,
        /// Positive component exponential means `θ_k`.
        means: Vec<f64>,
    },
    /// Generalized Pareto Distribution (GPD, Peaks-Over-Threshold).
    GeneralizedPareto {
        /// Shape parameter `ξ >= 0`.
        xi: f64,
        /// Scale parameter `β > 0`.
        beta: f64,
    },
}

impl SeverityDistribution {
    pub(crate) fn to_core(&self) -> actuarial_core::severity::SeverityDistribution {
        match self {
            Self::Lognormal { mu, sigma } => {
                actuarial_core::severity::SeverityDistribution::Lognormal {
                    mu: *mu,
                    sigma: *sigma,
                }
            }
            Self::Pareto { alpha, theta } => {
                actuarial_core::severity::SeverityDistribution::Pareto {
                    alpha: *alpha,
                    theta: *theta,
                }
            }
            Self::SingleParameterPareto { alpha, theta } => {
                actuarial_core::severity::SeverityDistribution::SingleParameterPareto {
                    alpha: *alpha,
                    theta: *theta,
                }
            }
            Self::Exponential { mean } => {
                actuarial_core::severity::SeverityDistribution::Exponential { mean: *mean }
            }
            Self::MixedExponential { weights, means } => {
                actuarial_core::severity::SeverityDistribution::MixedExponential {
                    weights: weights.clone(),
                    means: means.clone(),
                }
            }
            Self::GeneralizedPareto { xi, beta } => {
                actuarial_core::severity::SeverityDistribution::GeneralizedPareto {
                    xi: *xi,
                    beta: *beta,
                }
            }
        }
    }

    /// Construct a Lognormal severity `ln(X) ~ N(mu, sigma^2)`.
    pub const fn lognormal(mu: f64, sigma: f64) -> Self {
        Self::Lognormal { mu, sigma }
    }

    /// Construct a two-parameter Pareto Type II (Lomax) severity.
    pub const fn pareto(alpha: f64, theta: f64) -> Self {
        Self::Pareto { alpha, theta }
    }

    /// Construct a single-parameter Pareto severity (`x >= theta`).
    pub const fn single_parameter_pareto(alpha: f64, theta: f64) -> Self {
        Self::SingleParameterPareto { alpha, theta }
    }

    /// Construct an Exponential severity with given `mean`.
    pub const fn exponential(mean: f64) -> Self {
        Self::Exponential { mean }
    }

    /// Construct a Mixed Exponential severity from weights and component means.
    pub fn mixed_exponential(weights: impl Into<Vec<f64>>, means: impl Into<Vec<f64>>) -> Self {
        Self::MixedExponential {
            weights: weights.into(),
            means: means.into(),
        }
    }

    /// Construct a Generalized Pareto (GPD) severity with shape `xi` and scale `beta`.
    pub const fn gpd(xi: f64, beta: f64) -> Self {
        Self::GeneralizedPareto { xi, beta }
    }

    /// Discretize onto `0, step, ..., max_index * step` via the Method of Rounding.
    #[inline]
    pub fn discretize_rounding(
        &self,
        step: f64,
        max_index: usize,
        capture_upper_tail: bool,
    ) -> Result<Vec<f64>, ReservingError> {
        self.to_core()
            .discretize_rounding(step, max_index, capture_upper_tail)
            .map_err(Into::into)
    }

    /// Discretize onto `0, step, ..., max_index * step` via mean-preserving LEV local moment matching.
    #[inline]
    pub fn discretize_mean_preserving(
        &self,
        step: f64,
        max_index: usize,
    ) -> Result<Vec<f64>, ReservingError> {
        self.to_core()
            .discretize_mean_preserving(step, max_index)
            .map_err(Into::into)
    }

    /// Construct a Lognormal distribution from ground-up mean and coefficient of variation.
    #[inline]
    pub fn lognormal_from_mean_cv(mean: f64, cv: f64) -> Result<Self, ReservingError> {
        match actuarial_core::severity::SeverityDistribution::lognormal_from_mean_cv(mean, cv) {
            Ok(actuarial_core::severity::SeverityDistribution::Lognormal { mu, sigma }) => {
                Ok(Self::Lognormal { mu, sigma })
            }
            Err(e) => Err(e.into()),
            Ok(_) => Err(ReservingError::InvalidParameter(
                "unexpected severity variant",
            )),
        }
    }

    /// Validate distribution parameters.
    #[inline]
    pub fn validate(&self) -> Result<(), ReservingError> {
        self.to_core().validate().map_err(Into::into)
    }

    /// Survival probability `S(x) = P(X > x)`.
    #[inline]
    pub fn survival(&self, x: f64) -> f64 {
        self.to_core().survival(x)
    }

    /// Cumulative distribution function `F(x) = P(X <= x)`.
    #[inline]
    pub fn cdf(&self, x: f64) -> f64 {
        self.to_core().cdf(x)
    }

    /// Probability density function `f(x)`.
    #[inline]
    pub fn pdf(&self, x: f64) -> f64 {
        self.to_core().pdf(x)
    }

    /// Ground-up mean `E[X]` if finite (`None` when the tail integral diverges).
    #[inline]
    pub fn unbounded_mean(&self) -> Option<f64> {
        self.to_core().unbounded_mean()
    }

    /// Limited Expected Value `E[X ∧ L]`.
    #[inline]
    pub fn limited_expected_value(&self, limit: f64) -> Result<f64, ReservingError> {
        self.to_core()
            .limited_expected_value(limit)
            .map_err(Into::into)
    }

    /// Expected loss in layer `(attachment, attachment + limit]`.
    #[inline]
    pub fn layer_expected_loss(&self, attachment: f64, limit: f64) -> Result<f64, ReservingError> {
        self.to_core()
            .layer_expected_loss(attachment, limit)
            .map_err(Into::into)
    }

    /// Expected loss in the typed [`LayerSpec`] layer.
    #[inline]
    pub fn layer_expected_loss_spec(&self, layer: LayerSpec) -> Result<f64, ReservingError> {
        self.to_core()
            .layer_expected_loss_spec(layer.to_core())
            .map_err(Into::into)
    }

    /// Expected excess loss `E[(X - retention)_+]`.
    #[inline]
    pub fn excess_expected_value(&self, retention: f64) -> Result<f64, ReservingError> {
        self.to_core()
            .excess_expected_value(retention)
            .map_err(Into::into)
    }

    /// Excess ratio `R(L) = E[(X - L)_+] / E[X]`.
    #[inline]
    pub fn excess_ratio(&self, retention: f64) -> Result<f64, ReservingError> {
        self.to_core().excess_ratio(retention).map_err(Into::into)
    }

    /// Layer loss share `(E[X ∧ (A + L)] - E[X ∧ A]) / E[X]`.
    #[inline]
    pub fn layer_ratio(&self, attachment: f64, limit: f64) -> Result<f64, ReservingError> {
        self.to_core()
            .layer_ratio(attachment, limit)
            .map_err(Into::into)
    }

    /// Shorthand alias for [`Self::limited_expected_value`].
    #[inline]
    pub fn lev(&self, limit: f64) -> Result<f64, ReservingError> {
        self.to_core().lev(limit).map_err(Into::into)
    }

    /// Shorthand alias for [`Self::layer_expected_loss_spec`].
    #[inline]
    pub fn layer(&self, layer: LayerSpec) -> Result<f64, ReservingError> {
        self.to_core().layer(layer.to_core()).map_err(Into::into)
    }

    /// Increased Limits Factor `ILF(limit, basic_limit) = LEV(limit) / LEV(basic_limit)`.
    #[inline]
    pub fn ilf(&self, limit: f64, basic_limit: f64) -> Result<f64, ReservingError> {
        self.to_core().ilf(limit, basic_limit).map_err(Into::into)
    }
}
