//! Portfolio-level slice reducers.

use crate::types::{ReserveResult, TriangleView};

/// Portfolio-level roll-up across heterogeneous lines of business implementing [`ReserveResult`].
#[derive(Debug, Clone, PartialEq)]
pub struct PortfolioSummary {
    /// Number of lines included in the portfolio.
    pub n_lines: usize,
    /// Projected total ultimate for each line.
    pub line_ultimates: Vec<f64>,
    /// Total unpaid reserve for each line.
    pub line_reserves: Vec<f64>,
    /// Aggregate portfolio ultimate across all lines.
    pub total_ultimate: f64,
    /// Aggregate portfolio reserve across all lines.
    pub total_reserve: f64,
}

impl PortfolioSummary {
    /// Roll up a slice of heterogeneous [`ReserveResult`] values (e.g., Chain Ladder, BF, Mack).
    pub fn from_results(results: &[&dyn ReserveResult]) -> Self {
        let line_ultimates: Vec<f64> = results.iter().map(|r| r.total_ultimate()).collect();
        let line_reserves: Vec<f64> = results.iter().map(|r| r.total_reserve()).collect();
        let total_ultimate = line_ultimates.iter().sum();
        let total_reserve = line_reserves.iter().sum();
        Self {
            n_lines: results.len(),
            line_ultimates,
            line_reserves,
            total_ultimate,
            total_reserve,
        }
    }

    /// Portfolio ultimate loss ratio given aggregate earned premium (`NaN` if `total_premium <= 0`).
    #[inline]
    pub fn loss_ratio(&self, total_premium: f64) -> f64 {
        if total_premium > 0.0 {
            self.total_ultimate / total_premium
        } else {
            f64::NAN
        }
    }
}

/// Sum of latest observed cumulative losses (total "paid to date" across
/// origin years).
///
/// Sums each origin's latest observed value ([`TriangleView::latest_observed`]):
/// the anti-diagonal for square views and each row's last observed-prefix cell
/// for rectangular views. Rows with no observed cell are skipped.
#[inline]
pub fn total_paid(t: &TriangleView<'_>) -> f64 {
    t.latest_observed()
        .into_iter()
        .filter(|v| v.is_finite())
        .sum()
}

/// Sum of a per-origin ultimate vector.
#[inline]
pub fn total_ultimate(ultimate: &[f64]) -> f64 {
    ultimate.iter().sum()
}

/// Sum of a per-origin reserve vector.
#[inline]
pub fn total_reserve(reserve: &[f64]) -> f64 {
    reserve.iter().sum()
}

/// Portfolio paid ratio: total paid / total ultimate.
#[inline]
pub fn paid_ratio(t: &TriangleView<'_>, ultimate: &[f64]) -> f64 {
    let u = total_ultimate(ultimate);
    if u > 0.0 { total_paid(t) / u } else { f64::NAN }
}

/// Portfolio loss ratio: total ultimate / total premium.
/// Returns `NaN` if slice lengths differ or total premium is non-positive.
#[inline]
pub fn portfolio_loss_ratio(ultimate: &[f64], premium: &[f64]) -> f64 {
    if ultimate.len() != premium.len() {
        return f64::NAN;
    }
    let mut num = 0.0;
    let mut den = 0.0;
    for (u, p) in ultimate.iter().zip(premium.iter()) {
        num += *u;
        den += *p;
    }
    if den > 0.0 { num / den } else { f64::NAN }
}
