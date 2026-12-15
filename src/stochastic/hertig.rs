//! Hertig (1985) closed-form log-normal link-ratio reserving model.
//!
//! Implements:
//!
//! * J. Hertig (1985), *A Statistical Approach to IBNR-Reserves in Marine
//!   Reinsurance*, ASTIN Bulletin, Vol. 15, No. 2, pp. 171–183.
//!
//! Models individual log link ratios as independent Gaussian variables:
//!
//! $$\ln\left(\frac{C_{i,k+1}}{C_{i,k}}\right) \sim \mathcal{N}(\mu_k, \sigma_k^2)$$
//!
//! Because the future cumulative development factor for origin $i$ is a product
//! of independent log-normal link ratios, $\ln(U_i / C_{i, n-1-i})$ is Gaussian
//! with predictive mean $M_i = \sum_{k=n-1-i}^{n-2} \hat{\mu}_k$ and
//! predictive variance:
//!
//! $$V_i = \sum_{k=n-1-i}^{n-2} \hat{\sigma}_k^2 \left(1 + \frac{\mathbb{I}_{\text{param}}}{n_k}\right)$$
//!
//! yielding closed-form mean, variance, skewness, cross-origin covariance and
//! quantiles without Monte Carlo simulation.
//!
//! These moments are exact only for **known** $\sigma_k^2$: the estimates
//! $\hat{\sigma}_k^2$ are plugged in (their own sampling error is ignored, so
//! with few link ratios the predictive distribution is too thin-tailed — a
//! Student-$t$ rather than Gaussian predictive would be exact), the last link's
//! $\hat{\sigma}^2$ is extrapolated by Mack's min-rule, and the aggregate
//! quantile is a Fenton–Wilkinson approximation. At least a 3x3 triangle is
//! required so that some link has two observed ratios.

use crate::capital::dependence::inv_normal_cdf;
use crate::error::ReservingError;
use crate::preprocessing::triangle::latest_diagonal;
use crate::types::TriangleView;
use crate::validate::{MonotonicityPolicy, validate_monotone_cumulative, validate_triangle};

/// Options for Hertig (1985) log-normal link-ratio reserving.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HertigOptions {
    /// Whether to include parameter estimation variance $\hat{\sigma}_k^2 / n_k$
    /// in predictive variance and cross-origin covariance (default `true`).
    pub include_parameter_error: bool,
    /// Monotonicity policy (`AllowNegativeIncrements` permits link ratios `< 1.0`,
    /// provided cumulative cells remain strictly positive).
    pub policy: MonotonicityPolicy,
}

impl Default for HertigOptions {
    fn default() -> Self {
        Self {
            include_parameter_error: true,
            policy: MonotonicityPolicy::AllowNegativeIncrements,
        }
    }
}

/// Full Hertig (1985) closed-form log-normal reserving result.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HertigResult {
    /// Estimated log-link means $\hat{\mu}_k$ per link $k = 0..n-2$, length $n - 1$.
    pub mu: Vec<f64>,
    /// Estimated log-link variances $\hat{\sigma}_k^2$ per link $k = 0..n-2$, length $n - 1$.
    pub sigma_sq: Vec<f64>,
    /// Number of observed link ratios $n_k$ per link, length $n - 1$.
    pub n_obs: Vec<usize>,
    /// Latest observed cumulative loss per origin, length $n$.
    pub latest: Vec<f64>,
    /// Predictive log-development mean $M_i$ per origin, length $n$.
    pub log_mean: Vec<f64>,
    /// Predictive log-development variance $V_i$ per origin, length $n$.
    pub log_variance: Vec<f64>,
    /// Closed-form expected ultimate $E\[U_i\]$ per origin, length $n$.
    pub ultimate: Vec<f64>,
    /// Closed-form expected reserve $E\[R_i\] = E\[U_i\] - C_{i, n-1-i}$ per origin, length $n$.
    pub reserve: Vec<f64>,
    /// Closed-form reserve variance $\mathrm{Var}(R_i)$ per origin, length $n$.
    pub variance: Vec<f64>,
    /// Closed-form reserve standard error per origin, length $n$.
    pub standard_error: Vec<f64>,
    /// Closed-form reserve skewness per origin, length $n$.
    pub skewness: Vec<f64>,
    /// Total expected reserve across all origins.
    pub total_reserve: f64,
    /// Closed-form total reserve variance (including cross-origin parameter covariance).
    pub total_variance: f64,
    /// Closed-form total reserve standard error.
    pub total_standard_error: f64,
    /// Total coefficient of variation.
    pub total_cv: f64,
}

// A finite ultimate can have a development factor outside the f64 range.
fn project(latest: f64, log_factor: f64) -> f64 {
    let factor = log_factor.exp();
    if factor.is_normal() {
        latest * factor
    } else {
        (latest.ln() + log_factor).exp()
    }
}

impl HertigResult {
    /// Closed-form (plug-in) reserve quantile at probability `p` in `(0, 1)` for origin `origin`.
    pub fn origin_reserve_quantile(&self, origin: usize, p: f64) -> Result<f64, ReservingError> {
        if origin >= self.latest.len()
            || origin >= self.log_mean.len()
            || origin >= self.log_variance.len()
        {
            return Err(ReservingError::ShapeMismatch);
        }
        if !p.is_finite() || p <= 0.0 || p >= 1.0 {
            return Err(ReservingError::InvalidParameter(
                "quantile probability must be strictly in (0, 1)",
            ));
        }
        let log_var = self.log_variance[origin];
        if !log_var.is_finite() || log_var < 0.0 {
            return Err(ReservingError::InvalidParameter(
                "Hertig log_variance must be finite and non-negative",
            ));
        }
        let z = inv_normal_cdf(p);
        let ult_q = project(
            self.latest[origin],
            self.log_mean[origin] + z * log_var.sqrt(),
        );
        let res_q = ult_q - self.latest[origin];
        if !res_q.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        Ok(res_q)
    }

    /// Fenton–Wilkinson moment-matched log-normal approximation to the aggregate
    /// total reserve quantile at probability `p` in `(0, 1)`.
    pub fn aggregate_reserve_quantile(&self, p: f64) -> Result<f64, ReservingError> {
        if !p.is_finite() || p <= 0.0 || p >= 1.0 {
            return Err(ReservingError::InvalidParameter(
                "quantile probability must be strictly in (0, 1)",
            ));
        }
        let mean_u: f64 = self.ultimate.iter().sum();
        let sum_lat: f64 = self.latest.iter().sum();
        if !mean_u.is_finite() || !sum_lat.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        if mean_u <= 0.0 {
            return Ok(0.0);
        }
        // Evaluate CV² via (total_se / mean_u)² rather than total_var / mean_u²
        // so large monetary scales (~1e160) do not overflow mean_u².
        let cv = self.total_standard_error / mean_u;
        let cv2 = cv * cv;
        let sigma2 = cv2.ln_1p();
        let mu = mean_u.ln() - 0.5 * sigma2;
        let z = inv_normal_cdf(p);
        let res_q = (mu + z * sigma2.sqrt()).exp() - sum_lat;
        if !res_q.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        Ok(res_q)
    }
}

impl std::fmt::Display for HertigResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Hertig(reserve={:.2}, se={:.2}, cv={:.2}%)",
            self.total_reserve,
            self.total_standard_error,
            self.total_cv * 100.0
        )
    }
}

/// Fit Hertig (1985) closed-form log-normal link-ratio model to a square cumulative triangle.
pub fn analyze(
    t: &TriangleView<'_>,
    options: HertigOptions,
) -> Result<HertigResult, ReservingError> {
    validate_triangle(t)?;
    if matches!(options.policy, MonotonicityPolicy::Strict) {
        validate_monotone_cumulative(t)?;
    }

    let n = t.n_origins;
    if n < 3 {
        // A 2x2 triangle has a single link ratio: sigma^2 cannot be estimated
        // or extrapolated, and a zero standard error would be silently wrong.
        return Err(ReservingError::InvalidParameter(
            "Hertig variance estimation requires at least a 3x3 triangle",
        ));
    }
    let n_links = n - 1;

    let mut mu = vec![0.0; n_links];
    let mut raw_sigma_sq: Vec<Option<f64>> = vec![None; n_links];
    let mut n_obs = vec![0usize; n_links];

    for k in 0..n_links {
        let nk = n - k - 1;
        let mut logs = Vec::with_capacity(nk);
        for i in 0..nk {
            let c0 = t.get(i, k);
            let c1 = t.get(i, k + 1);
            if c0 <= 0.0 || c1 <= 0.0 {
                return Err(ReservingError::InvalidParameter(
                    "Hertig log-normal model requires strictly positive cumulative cells",
                ));
            }
            logs.push(super::log_ratio(c1, c0));
        }
        let m = logs.len();
        n_obs[k] = m;
        let mean = logs.iter().sum::<f64>() / m as f64;
        mu[k] = mean;
        if m >= 2 {
            let ss: f64 = logs.iter().map(|&v| (v - mean).powi(2)).sum();
            raw_sigma_sq[k] = Some(ss / (m as f64 - 1.0));
        }
    }

    // Extrapolate last-link variance via Mack's min-rule.
    let mut sigma_sq = vec![0.0; n_links];
    for k in 0..n_links {
        if let Some(v) = raw_sigma_sq[k] {
            sigma_sq[k] = v.max(0.0);
        } else if k >= 2 {
            let a = sigma_sq[k - 1];
            let b = sigma_sq[k - 2];
            sigma_sq[k] = if a > 0.0 && b > 0.0 {
                (a * (a / b)).min(a).min(b).max(0.0)
            } else {
                0.0
            };
        } else if k == 1 {
            sigma_sq[k] = sigma_sq[0].max(0.0);
        } else {
            sigma_sq[k] = 0.0;
        }
    }

    let latest = latest_diagonal(t);
    let mut log_mean = vec![0.0; n];
    let mut log_variance = vec![0.0; n];
    let mut ultimate = vec![0.0; n];
    let mut reserve = vec![0.0; n];
    let mut variance = vec![0.0; n];
    let mut standard_error = vec![0.0; n];
    let mut skewness = vec![0.0; n];

    let param_mult = if options.include_parameter_error {
        1.0
    } else {
        0.0
    };

    for i in 0..n {
        let start_k = n - 1 - i;
        let mut m_i = 0.0;
        let mut v_i = 0.0;
        for k in start_k..n_links {
            m_i += mu[k];
            v_i += sigma_sq[k] * (1.0 + param_mult / n_obs[k] as f64);
        }
        log_mean[i] = m_i;
        log_variance[i] = v_i;
        let u_i = project(latest[i], m_i + 0.5 * v_i);
        let var_i = u_i * u_i * v_i.exp_m1();
        let skew_i = if v_i > 0.0 {
            (v_i.exp() + 2.0) * v_i.exp_m1().sqrt()
        } else {
            0.0
        };
        if !u_i.is_finite() || !var_i.is_finite() || !skew_i.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        ultimate[i] = u_i;
        reserve[i] = u_i - latest[i];
        variance[i] = var_i.max(0.0);
        standard_error[i] = variance[i].sqrt();
        skewness[i] = skew_i;
    }

    // Aggregate variance including bivariate log-normal cross-origin covariance.
    let mut total_variance: f64 = variance.iter().sum();
    if options.include_parameter_error {
        for i in 1..n {
            let start_k = n - 1 - i;
            let mut shared_cov = 0.0;
            for k in start_k..n_links {
                shared_cov += sigma_sq[k] / n_obs[k] as f64;
            }
            for j in (i + 1)..n {
                total_variance += 2.0 * ultimate[i] * ultimate[j] * shared_cov.exp_m1();
            }
        }
    }
    if !total_variance.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    total_variance = total_variance.max(0.0);
    let total_standard_error = total_variance.sqrt();
    let total_reserve: f64 = reserve.iter().sum();
    if !total_reserve.is_finite() || !total_standard_error.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    let total_cv = if total_reserve.abs() > 0.0 {
        total_standard_error / total_reserve.abs()
    } else {
        0.0
    };
    if !total_cv.is_finite() {
        return Err(ReservingError::NotFinite);
    }

    Ok(HertigResult {
        mu,
        sigma_sq,
        n_obs,
        latest,
        log_mean,
        log_variance,
        ultimate,
        reserve,
        variance,
        standard_error,
        skewness,
        total_reserve,
        total_variance,
        total_standard_error,
        total_cv,
    })
}
