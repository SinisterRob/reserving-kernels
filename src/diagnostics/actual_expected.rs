//! Expected-cell and residual diagnostics for cumulative chain-ladder style fits.

use crate::deterministic::ldf::mack_sigma_sq_raw_by_link;
use crate::types::TriangleView;

/// Cell-level actual-versus-expected diagnostic row.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CellResidual {
    /// Origin row index.
    pub origin: usize,
    /// Development column index of the actual cell being diagnosed.
    pub dev: usize,
    /// Actual cumulative value at `(origin, dev)`.
    pub actual: f64,
    /// Expected cumulative value implied by the prior development column and selected LDF.
    pub expected: f64,
    /// Raw residual `actual - expected`.
    pub residual: f64,
    /// Actual-to-expected ratio `actual / expected`.
    pub actual_to_expected: f64,
    /// Standardized residual when a scale vector is available.
    pub standardized_residual: f64,
}

fn scheduled_pair_observed(t: &TriangleView<'_>, origin: usize, dev: usize) -> bool {
    dev > 0
        && origin < t.n_origins
        && dev < t.n_devs
        && t.is_scheduled_observed(origin, dev)
        && t.is_scheduled_observed(origin, dev - 1)
        && t.get(origin, dev).is_finite()
        && t.get(origin, dev - 1).is_finite()
}

/// Expected cumulative next cell `C[i, j] * ldf[j]`, stored at target cell `(i, j + 1)`.
pub fn expected_next_cumulative(t: &TriangleView<'_>, ldfs: &[f64]) -> Vec<f64> {
    let mut out = vec![f64::NAN; t.n_origins * t.n_devs];
    for origin in 0..t.n_origins {
        for dev in 1..t.n_devs {
            let link = dev - 1;
            if link >= ldfs.len() || !scheduled_pair_observed(t, origin, dev) {
                continue;
            }
            out[origin * t.n_devs + dev] = t.get(origin, dev - 1) * ldfs[link];
        }
    }
    out
}

/// Raw residuals `actual - expected`, stored at target cell `(i, j + 1)`.
pub fn raw_residuals(t: &TriangleView<'_>, ldfs: &[f64]) -> Vec<f64> {
    let expected = expected_next_cumulative(t, ldfs);
    let mut out = vec![f64::NAN; t.n_origins * t.n_devs];
    for origin in 0..t.n_origins {
        for dev in 1..t.n_devs {
            let expected_value = expected[origin * t.n_devs + dev];
            if expected_value.is_finite() {
                out[origin * t.n_devs + dev] = t.get(origin, dev) - expected_value;
            }
        }
    }
    out
}

/// Actual-to-expected ratios `actual / expected`, stored at target cell `(i, j + 1)`.
pub fn actual_to_expected_ratios(t: &TriangleView<'_>, ldfs: &[f64]) -> Vec<f64> {
    let expected = expected_next_cumulative(t, ldfs);
    let mut out = vec![f64::NAN; t.n_origins * t.n_devs];
    for origin in 0..t.n_origins {
        for dev in 1..t.n_devs {
            let expected_value = expected[origin * t.n_devs + dev];
            if expected_value.is_finite() && expected_value != 0.0 {
                out[origin * t.n_devs + dev] = t.get(origin, dev) / expected_value;
            }
        }
    }
    out
}

/// Empirical residual scale by development link (Mack 1993 `σ_j`).
///
/// Returns one `sigma_j` per link `j -> j + 1`:
///
/// ```text
/// σ_j² = 1 / (n_j − 1) · Σ_i e_{i,j}² / C_{i,j},   e_{i,j} = C_{i,j+1} − C_{i,j} f_j
/// ```
///
/// over the `n_j` observed pairs with `C_{i,j} > 0` — the unbiased Mack
/// estimator shared with Munich Chain Ladder. Links with `n_j < 2` (the last
/// link of a square triangle) are `NaN`; no min-rule extrapolation is applied
/// so standardized residuals are only reported where `σ_j` is estimable.
pub fn residual_scale_by_dev(t: &TriangleView<'_>, ldfs: &[f64]) -> Vec<f64> {
    mack_sigma_sq_raw_by_link(t, ldfs)
        .into_iter()
        .map(|s| {
            if s.is_finite() {
                s.max(0.0).sqrt()
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// Standardized residuals `e / (sigma_j * sqrt(current))`, stored at target cell `(i, j + 1)`.
pub fn standardized_residuals(
    t: &TriangleView<'_>,
    ldfs: &[f64],
    sigma_by_dev: &[f64],
) -> Vec<f64> {
    let residuals = raw_residuals(t, ldfs);
    let mut out = vec![f64::NAN; t.n_origins * t.n_devs];
    for origin in 0..t.n_origins {
        for dev in 1..t.n_devs {
            let link = dev - 1;
            if link >= sigma_by_dev.len() || !scheduled_pair_observed(t, origin, dev) {
                continue;
            }
            let sigma = sigma_by_dev[link];
            let current = t.get(origin, dev - 1);
            let residual = residuals[origin * t.n_devs + dev];
            if sigma.is_finite() && sigma > 0.0 && current > 0.0 && residual.is_finite() {
                out[origin * t.n_devs + dev] = residual / (sigma * current.sqrt());
            }
        }
    }
    out
}

/// Dense residual heatmap rows for all observable target cells (single-pass,
/// zero intermediate matrices).
pub fn cell_residual_heatmap(
    t: &TriangleView<'_>,
    ldfs: &[f64],
    sigma_by_dev: Option<&[f64]>,
) -> Vec<CellResidual> {
    heatmap_with_lengths(t, ldfs, sigma_by_dev, |i| t.observed_len(i))
}

pub(crate) fn heatmap_with_lengths(
    t: &TriangleView<'_>,
    ldfs: &[f64],
    sigma_by_dev: Option<&[f64]>,
    length: impl Fn(usize) -> usize,
) -> Vec<CellResidual> {
    let mut out = Vec::new();
    for origin in 0..t.n_origins {
        for dev in 1..length(origin) {
            let prev = t.get(origin, dev - 1);
            let actual = t.get(origin, dev);
            if !prev.is_finite() || !actual.is_finite() {
                continue;
            }
            let ldf = ldfs.get(dev - 1).copied().unwrap_or(f64::NAN);
            let expected = if prev.is_finite() && ldf.is_finite() {
                prev * ldf
            } else {
                f64::NAN
            };
            let residual = if actual.is_finite() && expected.is_finite() {
                actual - expected
            } else {
                f64::NAN
            };
            let actual_to_expected = if actual.is_finite() && expected.is_finite() && expected > 0.0
            {
                actual / expected
            } else {
                f64::NAN
            };
            let standardized_residual = if let Some(sigmas) = sigma_by_dev {
                let sigma = sigmas.get(dev - 1).copied().unwrap_or(f64::NAN);
                if sigma.is_finite() && sigma > 0.0 && prev > 0.0 && residual.is_finite() {
                    residual / (sigma * prev.sqrt())
                } else {
                    f64::NAN
                }
            } else {
                f64::NAN
            };
            out.push(CellResidual {
                origin,
                dev,
                actual,
                expected,
                residual,
                actual_to_expected,
                standardized_residual,
            });
        }
    }
    out
}
