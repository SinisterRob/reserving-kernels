//! Formal non-parametric statistical tests for Mack (1993) chain-ladder
//! model assumptions.
//!
//! Implements both diagnostic tests from Mack (1994), *Measuring the
//! Variability of Chain Ladder Reserve Estimates*, Casualty Actuarial Society
//! Spring Forum 1994, pp. 101–182:
//!
//! * **Appendix G — Adjacent Development Factor Correlation Test**:
//!   Tests whether subsequent individual age-to-age factors `F_{i,k}` and
//!   `F_{i,k+1}` are uncorrelated via weighted Spearman rank correlations `T_k`.
//! * **Appendix H — Calendar-Year (Diagonal) Effect Test**:
//!   Classifies individual age-to-age factors within each column as Small (`S`)
//!   or Large (`L`) relative to the column median and tests whether diagonals
//!   exhibit systematic high/low clustering using exact binomial moments of
//!   `Z_d = min(S_d, L_d)`. The aggregate variance uses Mack's approximation
//!   that omits covariance between diagonals.

use std::collections::{BTreeMap, HashSet};

use crate::error::ReservingError;
use crate::special::{ln_gamma, normal_cdf, spearman_correlation, two_sided_normal_p_value};
use crate::types::TriangleView;

/// Spearman rank-correlation record for one adjacent development-link pair `(k, k + 1)`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct AdjacentLinkCorrelation {
    /// Leading development link index `k` (correlating link `k -> k+1` with `k+1 -> k+2`).
    pub link: usize,
    /// Number of common origin years observed across both links (`m_k`).
    pub n_pairs: usize,
    /// Spearman rank correlation `T_k`.
    pub spearman_t: f64,
    /// Mack weight `w_k = m_k - 1` (inverse null variance of `T_k`).
    pub weight: f64,
}

/// Result of Mack (1994, Appendix G) adjacent development-factor correlation test.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MackCorrelationTest {
    /// Per-pair Spearman rank correlation records.
    pub by_link: Vec<AdjacentLinkCorrelation>,
    /// Weighted aggregate test statistic `T = Σ w_k T_k / Σ w_k`.
    pub statistic_t: f64,
    /// Null variance `Var(T) = 1 / Σ w_k`.
    pub null_variance: f64,
    /// Standardized normal test score `z = T / sqrt(Var(T))`.
    pub z_score: f64,
    /// Two-sided normal p-value `2 · (1 - Φ(|z|))`.
    pub two_sided_p_value: f64,
    /// Mack's 50% confidence half-width `0.6745 · sqrt(Var(T))`.
    pub bound_50_pct: f64,
    /// 95% confidence half-width `1.96 · sqrt(Var(T))`.
    pub bound_95_pct: f64,
}

/// Per-calendar-diagonal counts and binomial moments for Mack (1994, Appendix H).
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CalendarDiagonalTestRow {
    /// Calendar period of the target cell, supplied by the caller or inferred for a standard square triangle.
    pub calendar_diagonal: usize,
    /// Count of individual link ratios strictly below their column median (`S_d`).
    pub small_count: usize,
    /// Count of individual link ratios strictly above their column median (`L_d`).
    pub large_count: usize,
    /// Test contribution `Z_d = min(S_d, L_d)`.
    pub z_d: f64,
    /// Exact null expectation `E[Z_d]` under `Binomial(S_d + L_d, 1/2)`.
    pub expected_z_d: f64,
    /// Exact null variance `Var(Z_d)` under `Binomial(S_d + L_d, 1/2)`.
    pub variance_z_d: f64,
}

/// Result of Mack (1994, Appendix H) calendar-year effect test.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct MackCalendarYearTest {
    /// Per-diagonal Small/Large counts and exact binomial moments.
    pub diagonals: Vec<CalendarDiagonalTestRow>,
    /// Aggregate statistic `Z = Σ Z_d`.
    pub statistic_z: f64,
    /// Null expectation `E[Z] = Σ E[Z_d]`.
    pub expected_z: f64,
    /// Approximate null variance `Σ Var(Z_d)`, omitting covariance between diagonals.
    pub variance_z: f64,
    /// Standardized score `(Z - E[Z]) / sqrt(Var(Z))`. Negative values indicate
    /// diagonal clustering (calendar-year effects).
    pub z_score: f64,
    /// Approximate lower-tail normal p-value `Φ(z)` for calendar clustering.
    pub lower_tail_p_value: f64,
    /// Approximate two-sided normal p-value `2 · (1 - Φ(|z|))`.
    pub two_sided_p_value: f64,
}

/// Run Mack (1994, Appendix G) Spearman rank correlation test for independence
/// of adjacent development factors. Uses every adjacent pair of observable links,
/// including in a rectangular triangle. Missing cells and undefined links are skipped.
pub fn adjacent_factor_correlation_test(t: &TriangleView<'_>) -> MackCorrelationTest {
    let mut by_link = Vec::new();
    let mut weighted_sum = 0.0;
    let mut total_weight = 0.0;

    if has_valid_shape(t) {
        for k in 0..t.n_devs.saturating_sub(2) {
            let mut left = Vec::new();
            let mut right = Vec::new();
            for i in 0..t.n_origins {
                if let (Some(r1), Some(r2)) = (observed_link(t, i, k), observed_link(t, i, k + 1)) {
                    left.push(r1);
                    right.push(r2);
                }
            }
            let m = left.len();
            if m >= 2 {
                let tk = spearman_correlation(&left, &right);
                if tk.is_finite() {
                    let w = (m - 1) as f64;
                    weighted_sum += w * tk;
                    total_weight += w;
                    by_link.push(AdjacentLinkCorrelation {
                        link: k,
                        n_pairs: m,
                        spearman_t: tk,
                        weight: w,
                    });
                }
            }
        }
    }

    if total_weight <= 0.0 {
        return MackCorrelationTest {
            by_link,
            statistic_t: f64::NAN,
            null_variance: f64::NAN,
            z_score: f64::NAN,
            two_sided_p_value: f64::NAN,
            bound_50_pct: f64::NAN,
            bound_95_pct: f64::NAN,
        };
    }

    let statistic_t = weighted_sum / total_weight;
    let null_variance = 1.0 / total_weight;
    let sd = null_variance.sqrt();
    let z_score = statistic_t / sd;
    let two_sided_p_value = two_sided_normal_p_value(z_score);

    MackCorrelationTest {
        by_link,
        statistic_t,
        null_variance,
        z_score,
        two_sided_p_value,
        bound_50_pct: 0.674_489_750_196_081_7 * sd,
        bound_95_pct: 1.959_963_984_540_054 * sd,
    }
}

fn has_valid_shape(t: &TriangleView<'_>) -> bool {
    t.n_origins.checked_mul(t.n_devs) == Some(t.data.len())
}

fn observed_link(t: &TriangleView<'_>, origin: usize, dev: usize) -> Option<f64> {
    let start = t.get(origin, dev);
    if !start.is_finite() || start <= 0.0 {
        return None;
    }
    let ratio = t.get(origin, dev + 1) / start;
    ratio.is_finite().then_some(ratio)
}

/// Exact expectation and variance of `Z = min(S, n - S)` for `S ~ Binomial(n, 1/2)`
/// (Mack 1994, Appendix H).
fn exact_min_binomial_moments(n: usize) -> (f64, f64) {
    if n <= 1 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let m = (n - 1) / 2;
    // Compute C(n - 1, m) / 2^n safely in log space to avoid overflow for large triangles.
    let log_comb = ln_gamma(nf) - ln_gamma((m + 1) as f64) - ln_gamma((n - m) as f64);
    let comb_over_2n = (log_comb - nf * std::f64::consts::LN_2).exp();
    let d = comb_over_2n * nf;
    let expected = 0.5 * nf - d;
    let variance = (0.25 * nf - d * d).max(0.0);
    (expected, variance)
}

/// Run Mack (1994, Appendix H) on a standard square triangle with equally
/// spaced origin and development periods. If that geometry cannot be inferred,
/// returns empty diagonals and undefined statistics. For other grids, use
/// [`calendar_year_effect_test_with_periods`].
///
/// Median ties are omitted. A development column with an unequal number of
/// Small and Large labels after dropping ties is skipped entirely.
pub fn calendar_year_effect_test(t: &TriangleView<'_>) -> MackCalendarYearTest {
    try_calendar_year_effect_test(t).unwrap_or_else(|_| undefined_calendar_test())
}

/// Checked square-triangle entry point for [`calendar_year_effect_test`],
/// with the same median-tie policy.
pub fn try_calendar_year_effect_test(
    t: &TriangleView<'_>,
) -> Result<MackCalendarYearTest, ReservingError> {
    if !has_valid_shape(t) {
        return Err(ReservingError::ShapeMismatch);
    }
    if t.n_origins != t.n_devs
        || (0..t.n_origins)
            .any(|origin| (t.n_devs - origin..t.n_devs).any(|dev| t.get(origin, dev).is_finite()))
    {
        return Err(ReservingError::InvalidParameter(
            "Mack calendar-year test requires explicit periods for nonstandard triangle geometry",
        ));
    }
    if t.n_origins < 3 {
        return Ok(undefined_calendar_test());
    }
    Ok(calendar_test(t, |origin, dev| origin + dev))
}

/// Run Mack (1994, Appendix H) with explicit calendar periods. Supply one period
/// ID per cell, in the same row-major layout as the triangle. IDs for finite
/// cells must increase along each origin row. IDs for missing cells are ignored.
/// Equal IDs across origins identify the same valuation period. Each link is
/// grouped by the period of its ending observation. Within a development
/// column, usable links must end in distinct periods so that a period contains
/// at most one label from that column's median split. Uses the same median-tie
/// policy as [`calendar_year_effect_test`].
pub fn calendar_year_effect_test_with_periods(
    t: &TriangleView<'_>,
    periods: &[usize],
) -> Result<MackCalendarYearTest, ReservingError> {
    if !has_valid_shape(t) || periods.len() != t.data.len() {
        return Err(ReservingError::ShapeMismatch);
    }
    if t.n_devs < 2 {
        return Ok(undefined_calendar_test());
    }
    let mut link_periods = HashSet::new();
    for origin in 0..t.n_origins {
        let offset = origin * t.n_devs;
        let mut previous = None;
        for dev in 0..t.n_devs {
            if t.get(origin, dev).is_finite() {
                let period = periods[offset + dev];
                if previous.is_some_and(|value| value >= period) {
                    return Err(ReservingError::InvalidParameter(
                        "observed calendar periods must increase within each origin",
                    ));
                }
                if dev > 0
                    && observed_link(t, origin, dev - 1).is_some()
                    && !link_periods.insert((dev, period))
                {
                    return Err(ReservingError::InvalidParameter(
                        "Mack calendar-year test requires distinct ending periods within each development column",
                    ));
                }
                previous = Some(period);
            }
        }
    }
    Ok(calendar_test(t, |origin, dev| {
        periods[origin * t.n_devs + dev]
    }))
}

pub(crate) fn undefined_calendar_test() -> MackCalendarYearTest {
    MackCalendarYearTest {
        diagonals: Vec::new(),
        statistic_z: f64::NAN,
        expected_z: f64::NAN,
        variance_z: f64::NAN,
        z_score: f64::NAN,
        lower_tail_p_value: f64::NAN,
        two_sided_p_value: f64::NAN,
    }
}

fn calendar_test(
    t: &TriangleView<'_>,
    period: impl Fn(usize, usize) -> usize,
) -> MackCalendarYearTest {
    let mut counts_by_period = BTreeMap::<usize, (usize, usize)>::new();
    for k in 0..t.n_devs.saturating_sub(1) {
        let pairs: Vec<_> = (0..t.n_origins)
            .filter_map(|origin| observed_link(t, origin, k).map(|ratio| (origin, ratio)))
            .collect();
        if pairs.len() < 2 {
            continue;
        }
        let mut sorted_vals: Vec<f64> = pairs.iter().map(|&(_, r)| r).collect();
        sorted_vals.sort_by(f64::total_cmp);
        let len = sorted_vals.len();
        let lower_middle = sorted_vals[(len - 1) / 2];
        let upper_middle = sorted_vals[len / 2];
        if lower_middle == upper_middle {
            let small_count = sorted_vals.partition_point(|&r| r < lower_middle);
            let large_count = len - sorted_vals.partition_point(|&r| r <= upper_middle);
            if small_count != large_count {
                // A surviving label must be equally likely to be Small or Large under the null.
                continue;
            }
        }

        // Comparing to the middle ranks also splits distinct adjacent floats,
        // whose midpoint can round to one of the observations.
        for (i, r) in pairs {
            if r < upper_middle {
                counts_by_period.entry(period(i, k + 1)).or_default().0 += 1;
            } else if r > lower_middle {
                counts_by_period.entry(period(i, k + 1)).or_default().1 += 1;
            }
        }
    }

    let mut diagonals = Vec::new();
    let mut statistic_z = 0.0;
    let mut expected_z = 0.0;
    let mut variance_z = 0.0;

    for (diag, (s, l)) in counts_by_period {
        let nd = s + l;
        let z_d = s.min(l) as f64;
        let (e_d, v_d) = exact_min_binomial_moments(nd);
        statistic_z += z_d;
        expected_z += e_d;
        variance_z += v_d;
        diagonals.push(CalendarDiagonalTestRow {
            calendar_diagonal: diag,
            small_count: s,
            large_count: l,
            z_d,
            expected_z_d: e_d,
            variance_z_d: v_d,
        });
    }

    if !(variance_z > 0.0) {
        return MackCalendarYearTest {
            diagonals,
            statistic_z,
            expected_z,
            variance_z,
            z_score: f64::NAN,
            lower_tail_p_value: f64::NAN,
            two_sided_p_value: f64::NAN,
        };
    }

    let z_score = (statistic_z - expected_z) / variance_z.sqrt();
    let lower_tail_p_value = normal_cdf(z_score).clamp(0.0, 1.0);
    let two_sided_p_value = two_sided_normal_p_value(z_score);

    MackCalendarYearTest {
        diagonals,
        statistic_z,
        expected_z,
        variance_z,
        z_score,
        lower_tail_p_value,
        two_sided_p_value,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_min_binomial_moments_match_hand_calculations() {
        assert_eq!(exact_min_binomial_moments(1), (0.0, 0.0));
        let (e2, v2) = exact_min_binomial_moments(2);
        assert!((e2 - 0.5).abs() < 1e-12 && (v2 - 0.25).abs() < 1e-12);
        let (e3, v3) = exact_min_binomial_moments(3);
        assert!((e3 - 0.75).abs() < 1e-12 && (v3 - 0.1875).abs() < 1e-12);
        let (e4, v4) = exact_min_binomial_moments(4);
        assert!((e4 - 1.25).abs() < 1e-12 && (v4 - 0.4375).abs() < 1e-12);
    }
}
