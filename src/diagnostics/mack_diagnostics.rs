//! Mack variance decomposition diagnostics.

use crate::error::ReservingError;
use crate::preprocessing::triangle::latest_diagonal;
use crate::stochastic::mack::{self, Mack};
use crate::types::TriangleView;

/// Per-origin Mack reserve variance decomposition.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MackOriginVariance {
    /// Origin row index.
    pub origin: usize,
    /// Mack process variance contribution.
    pub process_variance: f64,
    /// Mack parameter variance contribution.
    pub parameter_variance: f64,
    /// Total origin variance.
    pub total_variance: f64,
    /// Standard error, `sqrt(total_variance)`.
    pub standard_error: f64,
    /// Coefficient of variation against reserve.
    pub coefficient_of_variation: f64,
}

/// Full Mack diagnostic bundle.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MackDiagnostics {
    /// Mack sigma-squared by development age.
    pub sigma_by_age: Vec<f64>,
    /// Per-origin reserve variance decomposition.
    pub origin_variance: Vec<MackOriginVariance>,
    /// Sum of per-origin process variance.
    pub total_process_variance: f64,
    /// Sum of per-origin parameter variance.
    pub total_parameter_variance: f64,
    /// Total aggregate variance from Mack, including covariance terms.
    pub total_variance: f64,
    /// Aggregate standard error.
    pub total_standard_error: f64,
    /// Aggregate coefficient of variation.
    pub total_coefficient_of_variation: f64,
}

fn project_cumulative(latest: &[f64], ldf: &[f64]) -> Vec<f64> {
    let n = latest.len();
    let mut projected = vec![0.0; n * n];
    for origin in 0..n {
        let start = n - 1 - origin;
        projected[origin * n + start] = latest[origin];
        for dev in (start + 1)..n {
            projected[origin * n + dev] = projected[origin * n + dev - 1] * ldf[dev - 1];
        }
    }
    projected
}

fn column_sums(t: &TriangleView<'_>) -> Vec<f64> {
    let n = t.n_origins.min(t.n_devs);
    let mut sums = vec![0.0; n.saturating_sub(1)];
    for dev in 0..n.saturating_sub(1) {
        let observed = n - dev - 1;
        let mut acc = 0.0;
        for origin in 0..observed {
            acc += t.get(origin, dev);
        }
        sums[dev] = acc;
    }
    sums
}

fn decompose_origin_variance(t: &TriangleView<'_>, mack: &Mack) -> Vec<MackOriginVariance> {
    let n = t.n_origins.min(t.n_devs);
    let latest = latest_diagonal(t);
    let projected = project_cumulative(&latest, &mack.ldf);
    let col_sums = column_sums(t);

    let mut rows = Vec::with_capacity(n);
    for origin in 0..n {
        let start = n - 1 - origin;
        let ultimate = mack.ultimate[origin];
        let reserve = mack.reserve[origin];
        let mut process_term = 0.0;
        let mut parameter_term = 0.0;

        for dev in start..n.saturating_sub(1) {
            let fk = mack.ldf[dev];
            let sigma_sq = mack.sigma_sq[dev];
            let c_hat = projected[origin * n + dev];
            let sum = col_sums[dev];
            if fk > 0.0 && c_hat > 0.0 && sum > 0.0 {
                let scale = ultimate * ultimate * sigma_sq / (fk * fk);
                process_term += scale * (1.0 / c_hat);
                parameter_term += scale * (1.0 / sum);
            }
        }

        let total_variance = process_term + parameter_term;
        let standard_error = if total_variance.is_finite() {
            total_variance.max(0.0).sqrt()
        } else {
            f64::NAN
        };
        let coefficient_of_variation = if reserve > 0.0 {
            standard_error / reserve
        } else {
            0.0
        };

        rows.push(MackOriginVariance {
            origin,
            process_variance: process_term,
            parameter_variance: parameter_term,
            total_variance,
            standard_error,
            coefficient_of_variation,
        });
    }
    rows
}

/// Mack sigma-squared by development age.
pub fn mack_sigma_by_age(t: &TriangleView<'_>, tail: f64) -> Result<Vec<f64>, ReservingError> {
    Ok(mack::analyze(t, tail)?.sigma_sq)
}

/// Per-origin Mack process variance.
pub fn mack_process_variance(t: &TriangleView<'_>, tail: f64) -> Result<Vec<f64>, ReservingError> {
    let diagnostics = diagnose(t, tail)?;
    Ok(diagnostics
        .origin_variance
        .into_iter()
        .map(|row| row.process_variance)
        .collect())
}

/// Per-origin Mack parameter variance.
pub fn mack_parameter_variance(
    t: &TriangleView<'_>,
    tail: f64,
) -> Result<Vec<f64>, ReservingError> {
    let diagnostics = diagnose(t, tail)?;
    Ok(diagnostics
        .origin_variance
        .into_iter()
        .map(|row| row.parameter_variance)
        .collect())
}

/// Per-origin Mack total variance.
pub fn mack_total_variance(t: &TriangleView<'_>, tail: f64) -> Result<Vec<f64>, ReservingError> {
    let diagnostics = diagnose(t, tail)?;
    Ok(diagnostics
        .origin_variance
        .into_iter()
        .map(|row| row.total_variance)
        .collect())
}

/// Per-origin Mack reserve coefficient of variation.
pub fn mack_reserve_cv(t: &TriangleView<'_>, tail: f64) -> Result<Vec<f64>, ReservingError> {
    Ok(mack::analyze(t, tail)?.cv)
}

/// Full Mack variance decomposition diagnostics (strict monotonicity).
pub fn diagnose(t: &TriangleView<'_>, tail: f64) -> Result<MackDiagnostics, ReservingError> {
    diagnose_with_policy(t, tail, crate::validate::MonotonicityPolicy::Strict)
}

/// Full Mack variance decomposition diagnostics under an explicit [`crate::validate::MonotonicityPolicy`].
pub fn diagnose_with_policy(
    t: &TriangleView<'_>,
    tail: f64,
    policy: crate::validate::MonotonicityPolicy,
) -> Result<MackDiagnostics, ReservingError> {
    let result = mack::analyze_with_policy(t, tail, policy)?;
    let origin_variance = decompose_origin_variance(t, &result);
    let total_process_variance = origin_variance.iter().map(|row| row.process_variance).sum();
    let total_parameter_variance = origin_variance
        .iter()
        .map(|row| row.parameter_variance)
        .sum();

    Ok(MackDiagnostics {
        sigma_by_age: result.sigma_sq.clone(),
        origin_variance,
        total_process_variance,
        total_parameter_variance,
        total_variance: result.total_mse,
        total_standard_error: result.total_standard_error,
        total_coefficient_of_variation: result.total_cv,
    })
}
