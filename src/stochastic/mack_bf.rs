//! Mack (2008) distribution-free analytical MSEP for Bornhuetter–Ferguson.
//!
//! Implements:
//!
//! * T. Mack, *"The Prediction Error of Bornhuetter/Ferguson"*, *ASTIN
//!   Bulletin*, Vol. 38, No. 1 (2008), pp. 87–109.
//!
//! ## Model Assumptions (BF1)–(BF3)
//!
//! For incremental losses `S_{i,k}` (`i = 0..n-1`, `k = 0..n-1`):
//!
//! * **(BF1)** All increments `S_{i,k}` are mutually independent.
//! * **(BF2)** `E[S_{i,k}] = nu_i · y_k` where `y_k = z_k - z_{k-1}` is the
//!   incremental payout pattern (`z_k` cumulative payout proportion,
//!   `z_{n-1} = 1`).
//! * **(BF3)** `Var(S_{i,k}) = nu_i · s_k^2` where `s_k^2 >= 0` is the
//!   development-period process variance parameter.
//!
//! ## Analytical MSEP Decomposition
//!
//! Given *a priori* ultimates `E_i` (`nu_hat_i`) with standard errors
//! `s(E_i)`, optional inter-origin prior correlation `rho`, estimated
//! cumulative payout proportions `z_k` with standard errors `s(z_k)`, and
//! process variance parameters `s_k^2`:
//!
//! For each origin `i` (latest observed age `d_i = n - 1 - i`, reserve
//! `R_hat_i = E_i · (1 - z_{d_i})`):
//!
//! * **Process variance**: `Var(R_i) = E_i · sum_{k = d_i + 1}^{n - 1} s_k^2`.
//! * **Estimation variance** (exact Goodman variance of independent product):
//!   `Var(R_hat_i) = E_i^2 · s(z_{d_i})^2 + (1 - z_{d_i})^2 · s(E_i)^2 + s(E_i)^2 · s(z_{d_i})^2`.
//! * **Total MSEP**: `msep(R_hat_i) = Var(R_i) + Var(R_hat_i)`.
//!
//! Across origins `0 <= i < j < n` (origin `i` older, `d_i > d_j`), shared
//! payout-pattern covariance `Cov(z_{d_i}, z_{d_j})` and optional prior
//! covariance `Cov(E_i, E_j) = rho_{ij} · s(E_i) · s(E_j)` enter the aggregate
//! MSEP:
//!
//! `Cov(R_hat_i, R_hat_j) = (E_i E_j + Cov(E_i, E_j)) · Cov(z_{d_i}, z_{d_j})
//!                          + (1 - z_{d_i})(1 - z_{d_j}) · Cov(E_i, E_j)`.
//!
//! The pattern covariance depends on how `z` was estimated:
//!
//! * Direct incremental shares (Mack 2008 §4; [`analyze_from_components`] and
//!   [`BfPayoutEstimator::DirectIncremental`]): `z_k = 1 − Σ_{l>k} ŷ_l` with
//!   independent `ŷ_l`, so the older origin's shorter tail sum is shared and
//!   `Cov(z_{d_i}, z_{d_j}) = s(z_{d_i})²`.
//! * Chain-ladder implied (`z_k = Π_{l≥k} f_l⁻¹`,
//!   [`BfPayoutEstimator::ChainLadderImplied`]): `ln z_{d_j} = ln z_{d_i} −
//!   Σ_{d_j ≤ l < d_i} ln f_l` with uncorrelated `f̂_l` (Mack 1993), so
//!   `Cov(ln z_{d_i}, ln z_{d_j}) = Var(ln z_{d_i})` and, by the delta method,
//!   `Cov(z_{d_i}, z_{d_j}) = (z_{d_j} / z_{d_i}) · s(z_{d_i})²`.

use crate::deterministic::ldf::{DevelopmentFactorEngine, pct_reported};
use crate::error::ReservingError;
use crate::preprocessing::triangle::{cumulative_to_incremental, latest_diagonal};
use crate::stochastic::mack;
use crate::types::TriangleView;
use crate::validate::{
    MonotonicityPolicy, validate_monotone_cumulative, validate_nonnegative_finite_vector,
    validate_positive_finite_slice, validate_triangle,
};

/// How the cumulative payout pattern `z_k` is estimated from the triangle in
/// [`analyze_from_triangle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum BfPayoutEstimator {
    /// Mack (2008) §2 direct incremental BF payout shares:
    /// `y_k = sum_{i=0}^{n-1-k} S_{i,k} / sum_{i=0}^{n-1-k} E_i`,
    /// `z_k = 1 - sum_{j=k+1}^{n-1} y_j` (normalized if needed so `z_{n-1} = 1`).
    #[default]
    DirectIncremental,
    /// Chain-ladder implied payout pattern `z_k = 1 / CDF_k` from volume-weighted LDFs.
    ChainLadderImplied,
}

/// Configuration options for [`analyze_from_triangle`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MackBfOptions {
    /// Payout pattern estimation method.
    pub payout_estimator: BfPayoutEstimator,
    /// Uniform pairwise correlation `rho in [0, 1]` between *a priori* ultimate
    /// estimators `E_i` and `E_j` (`0.0` = independent priors; `1.0` = fully
    /// comonotonic pricing-cycle uncertainty, as compared in Mack 2008 Table 3).
    pub prior_correlation: f64,
    /// Cumulative monotonicity validation policy.
    pub monotonicity_policy: MonotonicityPolicy,
}

impl Default for MackBfOptions {
    fn default() -> Self {
        Self {
            payout_estimator: BfPayoutEstimator::DirectIncremental,
            prior_correlation: 0.0,
            monotonicity_policy: MonotonicityPolicy::Strict,
        }
    }
}

impl MackBfOptions {
    /// Set the payout pattern estimation method.
    pub const fn with_payout_estimator(mut self, estimator: BfPayoutEstimator) -> Self {
        self.payout_estimator = estimator;
        self
    }

    /// Set the uniform pairwise correlation `rho in [0, 1]` between *a priori* ultimates.
    pub const fn with_prior_correlation(mut self, rho: f64) -> Self {
        self.prior_correlation = rho;
        self
    }

    /// Set the triangle monotonicity policy.
    pub const fn with_policy(mut self, policy: MonotonicityPolicy) -> Self {
        self.monotonicity_policy = policy;
        self
    }
}

/// Complete Mack (2008) analytical BF MSEP decomposition.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MackBfResult {
    /// Latest observed cumulative losses by origin (length `n`).
    pub latest: Vec<f64>,
    /// *A priori* ultimate estimates `E_i` (length `n`).
    pub prior_ultimate: Vec<f64>,
    /// *A priori* ultimate standard errors `s(E_i)` (length `n`).
    pub prior_se: Vec<f64>,
    /// Cumulative payout pattern `z_k` for development ages `k = 0..n-1` (length `n`).
    pub payout_z: Vec<f64>,
    /// Payout pattern standard errors `s(z_k)` for `k = 0..n-1` (length `n`).
    pub payout_se: Vec<f64>,
    /// Development-period process variance parameters `s_k^2` (length `n`).
    pub process_sigma_sq: Vec<f64>,
    /// BF reserves `R_hat_i = E_i * (1 - z_{n - 1 - i})` by origin (length `n`).
    pub reserves: Vec<f64>,
    /// BF ultimates `latest[i] + reserves[i]` by origin (length `n`).
    pub ultimates: Vec<f64>,
    /// Process variance `Var(R_i)` by origin.
    pub process_variance: Vec<f64>,
    /// Prior-uncertainty component `(1 - z_{d_i})^2 * s(E_i)^2` by origin.
    pub prior_variance: Vec<f64>,
    /// Payout-pattern uncertainty component `E_i^2 * s(z_{d_i})^2` by origin.
    pub pattern_variance: Vec<f64>,
    /// Exact product interaction term `s(E_i)^2 * s(z_{d_i})^2` by origin.
    pub interaction_variance: Vec<f64>,
    /// Total estimation variance `Var(R_hat_i)` by origin.
    pub estimation_variance: Vec<f64>,
    /// Total MSEP `Var(R_i) + Var(R_hat_i)` by origin.
    pub msep: Vec<f64>,
    /// Prediction standard error `sqrt(msep[i])` by origin.
    pub standard_error: Vec<f64>,
    /// Coefficient of variation `standard_error[i] / reserves[i]` by origin.
    pub cv: Vec<f64>,
    /// Total BF reserve across origins.
    pub total_reserve: f64,
    /// Aggregate process variance `sum_i Var(R_i)`.
    pub total_process_variance: f64,
    /// Aggregate estimation variance (including cross-origin covariances).
    pub total_estimation_variance: f64,
    /// Aggregate cross-origin covariance contribution `2 * sum_{i<j} Cov(R_hat_i, R_hat_j)`.
    pub total_covariance: f64,
    /// Aggregate MSEP (`total_process_variance + total_estimation_variance`).
    pub total_msep: f64,
    /// Aggregate prediction standard error `sqrt(total_msep)`.
    pub total_standard_error: f64,
    /// Aggregate coefficient of variation (`total_standard_error / total_reserve`).
    pub total_cv: f64,
}

/// Run Mack (2008) analytical BF MSEP directly from explicit model components:
/// `latest`, `prior_ultimate` (`E_i`), `prior_se` (`s(E_i)`), `payout_z` (`z_k`),
/// `payout_se` (`s(z_k)`), `process_sigma_sq` (`s_k^2`), and pairwise prior
/// correlation `prior_correlation in [0, 1]`.
///
/// This entry point matches Mack (2008) Tables 1–3 directly when the actuary
/// supplies judgmental or externally calibrated `s(E_i)`, `s(z_k)`, and `s_k^2`.
///
/// Cross-origin pattern covariance follows Mack (2008) for directly estimated
/// shares: `Cov(z_{d_i}, z_{d_j}) = s(z_{d_i})²` for the older origin `i`.
pub fn analyze_from_components(
    latest: &[f64],
    prior_ultimate: &[f64],
    prior_se: &[f64],
    payout_z: &[f64],
    payout_se: &[f64],
    process_sigma_sq: &[f64],
    prior_correlation: f64,
) -> Result<MackBfResult, ReservingError> {
    analyze_components_impl(
        latest,
        prior_ultimate,
        prior_se,
        payout_z,
        payout_se,
        process_sigma_sq,
        prior_correlation,
        PatternCovariance::SharedTail,
    )
}

/// Cross-origin covariance structure of the estimated payout pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PatternCovariance {
    /// `z_k = 1 − Σ_{l>k} ŷ_l`, independent `ŷ`: `Cov(z_a, z_b) = s(z_a)²` (`a > b`).
    SharedTail,
    /// `z_k = Π_{l≥k} f_l⁻¹`, uncorrelated `f̂`: `Cov(z_a, z_b) = (z_b / z_a) s(z_a)²` (`a > b`).
    ChainLadderProduct,
}

#[allow(clippy::too_many_arguments)]
fn analyze_components_impl(
    latest: &[f64],
    prior_ultimate: &[f64],
    prior_se: &[f64],
    payout_z: &[f64],
    payout_se: &[f64],
    process_sigma_sq: &[f64],
    prior_correlation: f64,
    pattern_covariance: PatternCovariance,
) -> Result<MackBfResult, ReservingError> {
    let n = latest.len();
    if n < 2
        || prior_ultimate.len() != n
        || prior_se.len() != n
        || payout_z.len() != n
        || payout_se.len() != n
        || process_sigma_sq.len() != n
    {
        return Err(ReservingError::ShapeMismatch);
    }
    validate_nonnegative_finite_vector(latest, n)?;
    validate_positive_finite_slice(prior_ultimate, "prior_ultimate")?;
    validate_nonnegative_finite_vector(prior_se, n)?;
    validate_nonnegative_finite_vector(payout_se, n)?;
    validate_nonnegative_finite_vector(process_sigma_sq, n)?;
    for (idx, &z) in payout_z.iter().enumerate() {
        if !z.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        if !(0.0..=1.0).contains(&z) {
            return Err(ReservingError::InvalidMaturity {
                index: idx,
                value: z,
            });
        }
    }
    if !prior_correlation.is_finite() || !(0.0..=1.0).contains(&prior_correlation) {
        return Err(ReservingError::InvalidParameter(
            "prior_correlation must lie in [0, 1]",
        ));
    }

    let mut reserves = vec![0.0; n];
    let mut ultimates = vec![0.0; n];
    let mut process_variance = vec![0.0; n];
    let mut prior_variance = vec![0.0; n];
    let mut pattern_variance = vec![0.0; n];
    let mut interaction_variance = vec![0.0; n];
    let mut estimation_variance = vec![0.0; n];
    let mut msep = vec![0.0; n];
    let mut standard_error = vec![0.0; n];
    let mut cv = vec![0.0; n];

    for i in 0..n {
        let d_i = n - 1 - i;
        let q_i = 1.0 - payout_z[d_i];
        let e_i = prior_ultimate[i];
        let se_e = prior_se[i];
        let se_z = payout_se[d_i];

        reserves[i] = e_i * q_i;
        ultimates[i] = latest[i] + reserves[i];

        let fut_s_sq: f64 = process_sigma_sq[(d_i + 1)..n].iter().sum();
        let proc_v = (e_i * fut_s_sq).max(0.0);
        let prior_v = (q_i * se_e).powi(2);
        let pat_v = (e_i * se_z).powi(2);
        let inter_v = (se_e * se_z).powi(2);
        let est_v = prior_v + pat_v + inter_v;
        let tot_v = proc_v + est_v;

        process_variance[i] = proc_v;
        prior_variance[i] = prior_v;
        pattern_variance[i] = pat_v;
        interaction_variance[i] = inter_v;
        estimation_variance[i] = est_v;
        msep[i] = tot_v;
        standard_error[i] = tot_v.sqrt();
        cv[i] = if reserves[i] > 0.0 {
            standard_error[i] / reserves[i]
        } else {
            0.0
        };
    }

    let total_reserve: f64 = reserves.iter().sum();
    let total_process_variance: f64 = process_variance.iter().sum();

    // Cross-origin covariances for 0 <= i < j < n: origin i is older
    // (d_i > d_j), so the pattern uncertainty shared by both reserves is that
    // of z_{d_i} (see the module docs for the two covariance structures).
    let mut total_covariance = 0.0;
    for i in 0..n {
        let d_i = n - 1 - i;
        let q_i = 1.0 - payout_z[d_i];
        let e_i = prior_ultimate[i];
        let se_z = payout_se[d_i];

        for j in (i + 1)..n {
            let d_j = n - 1 - j;
            let q_j = 1.0 - payout_z[d_j];
            let e_j = prior_ultimate[j];
            // Multiply each amount by its payout uncertainty before
            // taking products. The unscaled amounts can overflow even
            // when all three covariance components are representable.
            let shared = match pattern_covariance {
                PatternCovariance::SharedTail => 1.0,
                PatternCovariance::ChainLadderProduct if payout_z[d_i] > 0.0 => {
                    payout_z[d_j] / payout_z[d_i]
                }
                PatternCovariance::ChainLadderProduct => 0.0,
            };
            let pattern = (e_i * se_z) * (e_j * se_z);
            let interaction = (prior_correlation * prior_se[i] * se_z) * (prior_se[j] * se_z);
            let prior = (prior_correlation * q_i * prior_se[i]) * (q_j * prior_se[j]);
            let cov_r_ij = (pattern + interaction) * shared + prior;
            total_covariance += 2.0 * cov_r_ij;
        }
    }

    let sum_est_var: f64 = estimation_variance.iter().sum();
    let total_estimation_variance = sum_est_var + total_covariance;
    let total_msep = total_process_variance + total_estimation_variance;
    let total_standard_error = total_msep.sqrt();
    let total_cv = if total_reserve > 0.0 {
        total_standard_error / total_reserve
    } else {
        0.0
    };

    if !total_reserve.is_finite()
        || !total_msep.is_finite()
        || !total_cv.is_finite()
        || ultimates.iter().chain(&cv).any(|v| !v.is_finite())
    {
        return Err(ReservingError::NotFinite);
    }

    Ok(MackBfResult {
        latest: latest.to_vec(),
        prior_ultimate: prior_ultimate.to_vec(),
        prior_se: prior_se.to_vec(),
        payout_z: payout_z.to_vec(),
        payout_se: payout_se.to_vec(),
        process_sigma_sq: process_sigma_sq.to_vec(),
        reserves,
        ultimates,
        process_variance,
        prior_variance,
        pattern_variance,
        interaction_variance,
        estimation_variance,
        msep,
        standard_error,
        cv,
        total_reserve,
        total_process_variance,
        total_estimation_variance,
        total_covariance,
        total_msep,
        total_standard_error,
        total_cv,
    })
}

/// Mack (2008, §4, p. 97) payout-pattern standard errors for the direct
/// incremental estimator.
///
/// With `ŷ_j` estimated by `Σ_i S_{i,j} / V_j` and `s²(ŷ_j) = s_j² / V_j`,
/// `ẑ_k = ŷ_0 + … + ŷ_k = 1 − (ŷ_{k+1} + … + ŷ_{n−1})`, so either partial sum
/// is a valid variance proxy; Mack takes the smaller one:
///
/// `s²(ẑ_k) = min( Σ_{j ≤ k} s²(ŷ_j), Σ_{j > k} s²(ŷ_j) )`.
fn direct_payout_se(s_sq: &[f64], vol_k: &[f64]) -> Vec<f64> {
    let n = s_sq.len();
    let var_y: Vec<f64> = (0..n)
        .map(|j| {
            if vol_k[j] > 0.0 {
                (s_sq[j] / vol_k[j]).max(0.0)
            } else {
                0.0
            }
        })
        .collect();
    // Sum each tail directly. Subtracting a large prefix from the total
    // can round every late-period variance down to zero.
    let mut out = vec![0.0; n];
    let mut upper = 0.0;
    for k in (0..n).rev() {
        out[k] = upper;
        upper += var_y[k];
    }
    let mut lower = 0.0;
    for k in 0..n {
        lower += var_y[k];
        out[k] = lower.min(out[k]).sqrt();
    }
    out
}

/// Delta-method standard errors of the chain-ladder implied pattern
/// `z_k = Π_{j ≥ k} f_j^{-1}`, consistent with Mack (1993):
/// `Var(ln ẑ_k) ≈ Σ_{j=k}^{n−2} σ_j² / (f_j² S_j)`, so
/// `s(ẑ_k) = ẑ_k · sqrt(Σ_{j=k}^{n−2} σ_j² / (f_j² S_j))` and `s(ẑ_{n−1}) = 0`.
fn chain_ladder_payout_se(
    triangle: &TriangleView<'_>,
    payout_z: &[f64],
    policy: MonotonicityPolicy,
) -> Result<Vec<f64>, ReservingError> {
    let n = triangle.n_origins;
    let mack_fit = mack::analyze_with_policy(triangle, 1.0, policy)?;
    let mut out = vec![0.0; n];
    let mut acc = 0.0;
    for k in (0..(n - 1)).rev() {
        let s_k: f64 = (0..(n - 1 - k)).map(|i| triangle.get(i, k)).sum();
        let f_k = mack_fit.ldf[k];
        if s_k > 0.0 && f_k > 0.0 {
            acc += mack_fit.sigma_sq[k].max(0.0) / (f_k * f_k * s_k);
        }
        out[k] = payout_z[k] * acc.sqrt();
    }
    Ok(out)
}

/// Estimate Mack (2008) parameters (`z_k`, `s(z_k)`, `s_k^2`) directly from a
/// cumulative loss triangle and compute the analytical BF MSEP decomposition.
pub fn analyze_from_triangle(
    triangle: &TriangleView<'_>,
    prior_ultimate: &[f64],
    prior_se: &[f64],
    options: MackBfOptions,
) -> Result<MackBfResult, ReservingError> {
    validate_triangle(triangle)?;
    if options.monotonicity_policy == MonotonicityPolicy::Strict {
        validate_monotone_cumulative(triangle)?;
    }
    let n = triangle.n_origins;
    if n < 3 {
        return Err(ReservingError::InvalidParameter(
            "Mack BF triangle estimation requires at least a 3x3 triangle",
        ));
    }
    if prior_ultimate.len() != n || prior_se.len() != n {
        return Err(ReservingError::ShapeMismatch);
    }
    validate_positive_finite_slice(prior_ultimate, "prior_ultimate")?;
    validate_nonnegative_finite_vector(prior_se, n)?;

    let inc = cumulative_to_incremental(triangle);
    let latest = latest_diagonal(triangle);

    // Column-wise prior volume V_k = sum_{i=0}^{n-1-k} E_i and incremental shares y_k.
    let mut vol_k = vec![0.0; n];
    let mut y_raw = vec![0.0; n];
    for k in 0..n {
        let m_k = n - k;
        let mut s_sum = 0.0;
        let mut e_sum = 0.0;
        for i in 0..m_k {
            s_sum += inc[i * n + k];
            e_sum += prior_ultimate[i];
        }
        if !s_sum.is_finite() || !e_sum.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        vol_k[k] = e_sum;
        y_raw[k] = s_sum / e_sum;
    }

    // Normalisation of the direct shares so that z_{n-1} = 1. Sum only
    // non-negative shares when clamping negative increments so normalization
    // remains consistent under AllowNegativeIncrements.
    let pos_sum: f64 = y_raw.iter().map(|&v| v.max(0.0)).sum();
    if !pos_sum.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    let direct_scale = if pos_sum > 0.0 { 1.0 / pos_sum } else { 1.0 };

    // Build cumulative payout pattern z_k (z_{n-1} = 1.0).
    let payout_z: Vec<f64> = match options.payout_estimator {
        BfPayoutEstimator::DirectIncremental => {
            let scale = direct_scale;
            let mut z = vec![0.0; n];
            let mut cum = 0.0;
            for k in 0..n {
                cum += y_raw[k].max(0.0) * scale;
                z[k] = cum.clamp(0.0, 1.0);
            }
            z[n - 1] = 1.0;
            z
        }
        BfPayoutEstimator::ChainLadderImplied => {
            let factors = DevelopmentFactorEngine::volume_weighted_with_policy(
                triangle,
                1.0,
                options.monotonicity_policy,
            )?;
            let mut z = pct_reported(&factors.cdfs);
            for v in &mut z {
                *v = v.clamp(0.0, 1.0);
            }
            z[n - 1] = 1.0;
            z
        }
    };

    // Mack (2008) §3 unbiased process variance parameters s_k^2:
    // s_k^2 = 1 / (m_k - 1) * sum_{i=0}^{m_k - 1} E_i * (S_{i,k} / E_i - y_hat_k)^2,
    // centered at the column-weighted mean y_hat_k = sum(S_{i,k}) / sum(E_i) = y_raw[k].
    let mut s_sq = vec![0.0; n];
    for k in 0..(n - 1) {
        let m_k = n - k;
        let mut acc = 0.0;
        for i in 0..m_k {
            let diff = inc[i * n + k] / prior_ultimate[i] - y_raw[k];
            acc += prior_ultimate[i] * diff * diff;
        }
        s_sq[k] = acc / (m_k as f64 - 1.0);
    }
    // Extrapolate final column k = n - 1 (single observation) via Mack's min-rule.
    s_sq[n - 1] = if n >= 3 {
        let a = s_sq[n - 2];
        let b = s_sq[n - 3];
        if a > 0.0 && b > 0.0 {
            (a * (a / b)).min(a).min(b).max(0.0)
        } else {
            0.0
        }
    } else {
        s_sq[0].max(0.0)
    };

    let (payout_se, pattern_covariance) = match options.payout_estimator {
        // z is built from the normalised shares ŷ_k · scale, so its standard
        // error is the share SE times the same scale. This keeps s(z) — like
        // z itself — invariant to a uniform rescaling of the priors E_i.
        BfPayoutEstimator::DirectIncremental => (
            direct_payout_se(&s_sq, &vol_k)
                .into_iter()
                .map(|se| se * direct_scale)
                .collect(),
            PatternCovariance::SharedTail,
        ),
        BfPayoutEstimator::ChainLadderImplied => (
            chain_ladder_payout_se(triangle, &payout_z, options.monotonicity_policy)?,
            PatternCovariance::ChainLadderProduct,
        ),
    };
    analyze_components_impl(
        &latest,
        prior_ultimate,
        prior_se,
        &payout_z,
        &payout_se,
        &s_sq,
        options.prior_correlation,
        pattern_covariance,
    )
}
