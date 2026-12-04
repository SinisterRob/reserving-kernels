//! Compound aggregate loss distributions (Panjer 1981 & Robertson 1992 tilted FFT)
//! delegated to [`actuarial_core::aggregate_loss`].

use crate::error::ReservingError;
use crate::excess::severity::SeverityDistribution;

pub use actuarial_core::aggregate_loss::{
    DEFAULT_MAX_MISSING_TAIL_FRACTION, FftOptions, MASS_ROUNDOFF_FLOOR, MAX_AGGREGATE_GRID_SIZE,
    PanjerOptions,
};

/// Claim-count frequency distribution in the Panjer `(a, b, 0)` class.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum FrequencyDistribution {
    /// Poisson(`lambda`): `E[N] = Var(N) = lambda`, `a = 0`, `b = lambda`.
    Poisson {
        /// Poisson mean intensity `lambda > 0`.
        lambda: f64,
    },
    /// Binomial(`m`, `q`): `E[N] = m q`, `Var(N) = m q (1 - q)`.
    Binomial {
        /// Number of trials `m >= 1`.
        m: u64,
        /// Per-trial claim probability `q in (0, 1)`.
        q: f64,
    },
    /// Negative Binomial(`r`, `beta`) in Klugman–Panjer–Willmot parameterization.
    NegativeBinomial {
        /// Shape / dispersion parameter `r > 0`.
        r: f64,
        /// Scale parameter `beta > 0`.
        beta: f64,
    },
}

impl FrequencyDistribution {
    #[inline]
    fn to_core(self) -> actuarial_core::aggregate_loss::FrequencyDistribution {
        match self {
            Self::Poisson { lambda } => {
                actuarial_core::aggregate_loss::FrequencyDistribution::Poisson { lambda }
            }
            Self::Binomial { m, q } => {
                actuarial_core::aggregate_loss::FrequencyDistribution::Binomial { m, q }
            }
            Self::NegativeBinomial { r, beta } => {
                actuarial_core::aggregate_loss::FrequencyDistribution::NegativeBinomial { r, beta }
            }
        }
    }

    /// Construct a `Poisson(lambda)` frequency distribution.
    pub const fn poisson(lambda: f64) -> Self {
        Self::Poisson { lambda }
    }

    /// Construct a `Binomial(m, q)` frequency distribution.
    pub const fn binomial(m: u64, q: f64) -> Self {
        Self::Binomial { m, q }
    }

    /// Construct a `NegativeBinomial(r, beta)` frequency distribution.
    pub const fn negative_binomial(r: f64, beta: f64) -> Self {
        Self::NegativeBinomial { r, beta }
    }

    /// Evaluate the compound aggregate distribution via exact Panjer `(a, b, 0)` recursion.
    #[inline]
    pub fn compound_panjer(
        self,
        severity_pmf: &[f64],
        step: f64,
        n_steps: usize,
    ) -> Result<AggregateLossDistribution, ReservingError> {
        panjer_recursion(self, severity_pmf, step, n_steps)
    }

    /// Evaluate the compound aggregate distribution via exponentially tilted radix-2 FFT.
    #[inline]
    pub fn compound_fft(
        self,
        severity_pmf: &[f64],
        step: f64,
        fft_size: usize,
        tilt: Option<f64>,
    ) -> Result<AggregateLossDistribution, ReservingError> {
        fft_aggregate_loss(self, severity_pmf, step, fft_size, tilt)
    }

    /// Construct a Negative Binomial distribution matching a target `mean > 0` and `variance > mean`.
    #[inline]
    pub fn negative_binomial_from_mean_variance(
        mean: f64,
        variance: f64,
    ) -> Result<Self, ReservingError> {
        match actuarial_core::aggregate_loss::FrequencyDistribution::negative_binomial_from_mean_variance(
            mean, variance,
        ) {
            Ok(actuarial_core::aggregate_loss::FrequencyDistribution::NegativeBinomial {
                r,
                beta,
            }) => Ok(Self::NegativeBinomial { r, beta }),
            Err(e) => Err(e.into()),
            Ok(_) => Err(ReservingError::InvalidParameter("unexpected frequency variant")),
        }
    }

    /// Validate distribution parameters.
    #[inline]
    pub fn validate(&self) -> Result<(), ReservingError> {
        self.to_core().validate().map_err(Into::into)
    }

    /// Panjer `(a, b)` recursion parameters.
    #[inline]
    pub fn panjer_ab(&self) -> (f64, f64) {
        self.to_core().panjer_ab()
    }

    /// Theoretical frequency mean `E[N]`.
    #[inline]
    pub fn mean(&self) -> f64 {
        self.to_core().mean()
    }

    /// Theoretical frequency variance `Var(N)`.
    #[inline]
    pub fn variance(&self) -> f64 {
        self.to_core().variance()
    }

    /// Real probability generating function `P_N(z)` for real `z in [0, 1]`.
    #[inline]
    pub fn pgf_real(&self, z: f64) -> f64 {
        self.to_core().pgf_real(z)
    }

    /// Natural log of the real PGF, `ln P_N(z)` for `z in [0, 1]`.
    #[inline]
    pub fn ln_pgf_real(&self, z: f64) -> f64 {
        self.to_core().ln_pgf_real(z)
    }
}

/// Discretized aggregate loss distribution on the uniform lattice `0, step, 2*step, ...`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct AggregateLossDistribution {
    /// Grid step size `h > 0`.
    pub step: f64,
    /// Discrete aggregate PMF `g_k = P(S = k * step)` (length `n_steps`).
    pub pmf: Vec<f64>,
    /// Cumulative distribution function `G_k = P(S <= k * step)` (length `n_steps`).
    pub cdf: Vec<f64>,
    /// Total captured probability mass `sum_k g_k`.
    pub total_mass: f64,
    /// Numerical mean `sum_k (k * step) * g_k`.
    pub mean: f64,
    /// Numerical variance `sum_k (k * step - mean)^2 * g_k`.
    pub variance: f64,
    /// Numerical standard deviation `sqrt(variance)`.
    pub std_dev: f64,
    /// Exact compound theoretical mean `E[N] * E[X]`.
    pub exact_theoretical_mean: f64,
    /// Exact compound theoretical variance `E[N] * Var(X) + Var(N) * E[X]^2`.
    pub exact_theoretical_variance: f64,
    /// Relative mean coverage gap.
    #[serde(default)]
    pub relative_mean_error: f64,
    /// Upper bound on probability mass misplaced by circular FFT wrap-around.
    #[serde(default)]
    pub aliasing_error_estimate: f64,
    /// Total negative probability mass clipped to zero during Panjer recursion.
    #[serde(default)]
    pub clipped_negative_mass: f64,
    /// Number of Panjer scaling-and-squaring halvings applied.
    #[serde(default)]
    pub scaling_squaring_steps: u32,
}

impl AggregateLossDistribution {
    fn from_core(d: actuarial_core::aggregate_loss::AggregateLossDistribution) -> Self {
        Self {
            step: d.step,
            pmf: d.pmf,
            cdf: d.cdf,
            total_mass: d.total_mass,
            mean: d.mean,
            variance: d.variance,
            std_dev: d.std_dev,
            exact_theoretical_mean: d.exact_theoretical_mean,
            exact_theoretical_variance: d.exact_theoretical_variance,
            relative_mean_error: d.relative_mean_error,
            aliasing_error_estimate: d.aliasing_error_estimate,
            clipped_negative_mass: d.clipped_negative_mass,
            scaling_squaring_steps: d.scaling_squaring_steps,
        }
    }

    /// Probability mass not captured on the grid, `max(0, 1 - total_mass)`.
    #[inline]
    #[must_use]
    pub fn missing_mass(&self) -> f64 {
        (1.0 - self.total_mass).max(0.0)
    }

    /// Discrete Value at Risk `VaR_alpha(S)` on the lattice.
    #[inline]
    pub fn var(&self, alpha: f64) -> Result<f64, ReservingError> {
        self.var_with_tolerance(alpha, DEFAULT_MAX_MISSING_TAIL_FRACTION)
    }

    /// Discrete Value at Risk with an explicit upper bound on tolerable missing/aliased mass.
    pub fn var_with_tolerance(
        &self,
        alpha: f64,
        max_missing_tail_fraction: f64,
    ) -> Result<f64, ReservingError> {
        actuarial_core::aggregate_loss::lattice_var_with_tolerance(
            self.step,
            &self.pmf,
            &self.cdf,
            self.total_mass,
            self.aliasing_error_estimate,
            alpha,
            max_missing_tail_fraction,
        )
        .map_err(Into::into)
    }

    /// Coherent Tail Value at Risk `TVaR_alpha(S)` on the discrete lattice.
    #[inline]
    pub fn tvar(&self, alpha: f64) -> Result<f64, ReservingError> {
        self.tvar_with_tolerance(alpha, DEFAULT_MAX_MISSING_TAIL_FRACTION)
    }

    /// Coherent Tail Value at Risk with an explicit missing-mass tolerance.
    pub fn tvar_with_tolerance(
        &self,
        alpha: f64,
        max_missing_tail_fraction: f64,
    ) -> Result<f64, ReservingError> {
        actuarial_core::aggregate_loss::lattice_tvar_with_tolerance(
            self.step,
            &self.pmf,
            &self.cdf,
            self.total_mass,
            self.aliasing_error_estimate,
            alpha,
            max_missing_tail_fraction,
        )
        .map_err(Into::into)
    }

    /// Exact stop-loss premium `E[(S - retention)_+]` on the discrete lattice.
    #[inline]
    pub fn stop_loss_premium(&self, retention: f64) -> Result<f64, ReservingError> {
        self.stop_loss_premium_with_tolerance(retention, DEFAULT_MAX_MISSING_TAIL_FRACTION)
    }

    /// Stop-loss premium with an explicit tolerance on truncated/aliased tail mass.
    pub fn stop_loss_premium_with_tolerance(
        &self,
        retention: f64,
        max_missing_tail_fraction: f64,
    ) -> Result<f64, ReservingError> {
        actuarial_core::aggregate_loss::lattice_stop_loss_with_tolerance(
            self.step,
            &self.pmf,
            self.total_mass,
            self.aliasing_error_estimate,
            retention,
            max_missing_tail_fraction,
        )
        .map_err(Into::into)
    }
}

/// Evaluate a compound aggregate loss distribution via Panjer `(a, b, 0)` recursion.
#[inline]
pub fn panjer_recursion(
    frequency: FrequencyDistribution,
    severity_pmf: &[f64],
    step: f64,
    n_steps: usize,
) -> Result<AggregateLossDistribution, ReservingError> {
    actuarial_core::aggregate_loss::panjer_recursion(
        frequency.to_core(),
        severity_pmf,
        step,
        n_steps,
    )
    .map(AggregateLossDistribution::from_core)
    .map_err(Into::into)
}

/// Panjer `(a, b, 0)` recursion with explicit numerical-stability options.
#[inline]
pub fn panjer_recursion_with_options(
    frequency: FrequencyDistribution,
    severity_pmf: &[f64],
    step: f64,
    n_steps: usize,
    options: &PanjerOptions,
) -> Result<AggregateLossDistribution, ReservingError> {
    actuarial_core::aggregate_loss::panjer_recursion_with_options(
        frequency.to_core(),
        severity_pmf,
        step,
        n_steps,
        options,
    )
    .map(AggregateLossDistribution::from_core)
    .map_err(Into::into)
}

/// Evaluate a compound aggregate loss distribution using tilted radix-2 FFT.
#[inline]
pub fn fft_aggregate_loss(
    frequency: FrequencyDistribution,
    severity_pmf: &[f64],
    step: f64,
    fft_size: usize,
    tilt: Option<f64>,
) -> Result<AggregateLossDistribution, ReservingError> {
    actuarial_core::aggregate_loss::fft_aggregate_loss(
        frequency.to_core(),
        severity_pmf,
        step,
        fft_size,
        tilt,
    )
    .map(AggregateLossDistribution::from_core)
    .map_err(Into::into)
}

/// Tilted radix-2 FFT aggregation that rejects aliased grids exceeding `options.max_aliasing_error`.
#[inline]
pub fn fft_aggregate_loss_with_options(
    frequency: FrequencyDistribution,
    severity_pmf: &[f64],
    step: f64,
    fft_size: usize,
    options: &FftOptions,
) -> Result<AggregateLossDistribution, ReservingError> {
    actuarial_core::aggregate_loss::fft_aggregate_loss_with_options(
        frequency.to_core(),
        severity_pmf,
        step,
        fft_size,
        options,
    )
    .map(AggregateLossDistribution::from_core)
    .map_err(Into::into)
}

/// Discretize a continuous [`SeverityDistribution`] via the Method of Rounding.
#[inline]
pub fn discretize_rounding(
    dist: &SeverityDistribution,
    step: f64,
    max_index: usize,
    capture_upper_tail: bool,
) -> Result<Vec<f64>, ReservingError> {
    actuarial_core::aggregate_loss::discretize_rounding(
        &dist.to_core(),
        step,
        max_index,
        capture_upper_tail,
    )
    .map_err(Into::into)
}

/// Discretize a continuous [`SeverityDistribution`] via mean-preserving LEV local moment matching.
#[inline]
pub fn discretize_mean_preserving(
    dist: &SeverityDistribution,
    step: f64,
    max_index: usize,
) -> Result<Vec<f64>, ReservingError> {
    actuarial_core::aggregate_loss::discretize_mean_preserving(&dist.to_core(), step, max_index)
        .map_err(Into::into)
}
