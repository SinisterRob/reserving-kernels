//! Diagnostics facade and holdout backtesting builder on [`Triangle`].

use crate::deterministic::averaging::{LinkPair, link_pairs_observed_counts};
use crate::deterministic::ldf::{DevelopmentFactors, LdfSelectionMethod};
use crate::deterministic::tail::Tail;
use crate::diagnostics::{
    actual_expected::{self, CellResidual},
    calendar_effect::{self, CalendarEffectDiagnostics},
    cape_cod_diagnostics::{self, CapeCodDiagnostics},
    case_reserve_diagnostics::{self, CaseReserveDiagnostics},
    link_ratio_diagnostics::{self, LinkRatioDiagnostics},
    mack_diagnostics::{self, MackDiagnostics},
    mack_tests::{self, MackCalendarYearTest, MackCorrelationTest},
    paid_incurred_reconciliation::{self, PaidIncurredReconciliation},
    triangle_diagnostics::{self, TriangleDiagnostics},
};
use crate::error::ReservingError;
use crate::preprocessing::selection::{
    CandidateSelector,
    backtest::{BacktestScore, fit_predict_score, holdout_last_k_calendar_periods},
    scoring::{SelectorScore, score_selector_family_with_holdout},
};
use crate::types::Triangle;
use crate::validate::validate_tail_with_policy;

/// One-shot diagnostic summary bundle returned by [`TriangleDiagnosticsFacade::summary`].
#[derive(Debug, Clone, PartialEq)]
pub struct DiagnosticsSummary {
    /// Structural triangle health (missing cells, negative increments, monotonicity).
    pub health: TriangleDiagnostics,
    /// Mack (1994) Appendix G Spearman adjacent-link correlation test.
    pub mack_correlation: MackCorrelationTest,
    /// Mack (1994) Appendix H calendar-year binomial test.
    pub mack_calendar_year: MackCalendarYearTest,
    /// Leave-one-out link-ratio fragility under volume-weighted selection.
    pub link_ratios: Vec<LinkRatioDiagnostics>,
    /// Mack process vs. parameter variance decomposition (`None` if Mack is undefined on this triangle).
    pub mack_variance: Option<MackDiagnostics>,
}

/// Ergonomic diagnostics facade returned by [`Triangle::diagnostics`].
#[derive(Debug, Clone, Copy)]
pub struct TriangleDiagnosticsFacade<'a> {
    triangle: &'a Triangle,
}

impl<'a> TriangleDiagnosticsFacade<'a> {
    #[inline]
    pub(super) fn new(triangle: &'a Triangle) -> Self {
        Self { triangle }
    }

    fn pairs(self, j: usize) -> Vec<LinkPair> {
        let t = self.triangle;
        link_pairs_observed_counts(t.data(), t.n_origins(), t.n_devs(), t.observed_counts(), j)
    }

    /// Structural triangle health: observed counts, missing cells, negative increments, and monotonicity flags.
    pub fn health(&self) -> TriangleDiagnostics {
        triangle_diagnostics::analyze_with_lengths(&self.triangle.view(), |i| {
            self.triangle.observed_counts()[i]
        })
    }

    /// Leave-one-out link-ratio fragility diagnostics across all links for `method`.
    pub fn link_ratios(
        &self,
        method: LdfSelectionMethod,
    ) -> Result<Vec<LinkRatioDiagnostics>, ReservingError> {
        link_ratio_diagnostics::diagnose_all_with_pairs(&self.triangle.view(), method, |j| {
            self.pairs(j)
        })
    }

    /// Mack (1994) Appendix G Spearman rank-correlation test for adjacent development factors.
    pub fn mack_correlation_test(&self) -> MackCorrelationTest {
        mack_tests::adjacent_factor_correlation_test(&self.triangle.view())
    }

    /// Mack (1994) Appendix H calendar-year diagonal binomial test.
    pub fn mack_calendar_year_test(&self) -> MackCalendarYearTest {
        self.try_mack_calendar_year_test()
            .unwrap_or_else(|_| mack_tests::undefined_calendar_test())
    }

    /// Check the standard square geometry before running the Mack calendar-year test.
    pub fn try_mack_calendar_year_test(&self) -> Result<MackCalendarYearTest, ReservingError> {
        mack_tests::try_calendar_year_effect_test(&self.triangle.staircase_view()?)
    }

    /// Run the Mack calendar-year test using caller-supplied, row-major calendar period IDs.
    pub fn mack_calendar_year_test_with_periods(
        &self,
        periods: &[usize],
    ) -> Result<MackCalendarYearTest, ReservingError> {
        mack_tests::calendar_year_effect_test_with_periods(&self.triangle.view(), periods)
    }

    /// Mack process vs. parameter variance decomposition with `tail = 1.0`,
    /// respecting `self.triangle.monotonicity()`.
    pub fn mack_variance(&self) -> Result<MackDiagnostics, ReservingError> {
        self.mack_variance_with_tail(1.0)
    }

    /// Mack process vs. parameter variance decomposition with an explicit `tail >= 1.0`,
    /// respecting `self.triangle.monotonicity()`.
    pub fn mack_variance_with_tail(&self, tail: f64) -> Result<MackDiagnostics, ReservingError> {
        mack_diagnostics::diagnose_with_policy(
            &self.triangle.staircase_view()?,
            tail,
            self.triangle.monotonicity(),
        )
    }

    /// Actual-vs-expected residuals for observed pairs, without standardization.
    pub fn actual_expected(&self, factors: &DevelopmentFactors) -> Vec<CellResidual> {
        actual_expected::heatmap_with_lengths(&self.triangle.view(), &factors.ldfs, None, |i| {
            self.triangle.observed_counts()[i]
        })
    }

    /// Calendar-diagonal residual trend diagnostics for `factors`.
    pub fn calendar_effect(&self, factors: &DevelopmentFactors) -> CalendarEffectDiagnostics {
        calendar_effect::diagnose_with_pairs(&self.triangle.view(), &factors.ldfs, |j| {
            self.pairs(j)
        })
    }

    /// Cape Cod leave-one-out ELR stability and credibility diagnostics.
    pub fn cape_cod(
        &self,
        factors: &DevelopmentFactors,
        premium: &[f64],
    ) -> Result<CapeCodDiagnostics, ReservingError> {
        cape_cod_diagnostics::from_projection(self.triangle.cape_cod(factors, premium)?)
    }

    /// Reconcile this (paid) triangle against a paired `incurred` triangle under `tail`.
    pub fn reconcile_incurred(
        &self,
        incurred: &Triangle,
        tail: impl Into<Tail>,
    ) -> Result<PaidIncurredReconciliation, ReservingError> {
        let paid = self.triangle.staircase_view()?;
        let incurred = incurred.staircase_view()?;
        let paid_ldfs = self.triangle.ldfs(LdfSelectionMethod::VolumeWeighted)?;
        let resolved_tail = tail.into().resolve(&paid_ldfs.ldfs)?;
        paid_incurred_reconciliation::reconcile_volume_weighted(&paid, &incurred, resolved_tail)
    }

    /// Case-reserve adequacy and decay diagnostics comparing this (paid) triangle
    /// against a paired `incurred` triangle.
    pub fn case_reserves(
        &self,
        incurred: &Triangle,
    ) -> Result<CaseReserveDiagnostics, ReservingError> {
        case_reserve_diagnostics::diagnose(
            &self.triangle.staircase_view()?,
            &incurred.staircase_view()?,
        )
    }

    /// One-shot diagnostic summary combining structural health, Mack (1994)
    /// Appendix G & H tests, volume-weighted link fragility, and Mack variance decomposition.
    pub fn summary(&self) -> DiagnosticsSummary {
        DiagnosticsSummary {
            health: self.health(),
            mack_correlation: self.mack_correlation_test(),
            mack_calendar_year: self.mack_calendar_year_test(),
            link_ratios: self
                .link_ratios(LdfSelectionMethod::VolumeWeighted)
                .unwrap_or_default(),
            mack_variance: self.mack_variance().ok(),
        }
    }
}

/// Builder for holdout backtesting and composite LDF selector ranking.
#[derive(Debug, Clone)]
pub struct BacktestBuilder<'a> {
    triangle: &'a Triangle,
    holdout_diagonals: usize,
    tail: f64,
    candidates: Option<Vec<CandidateSelector>>,
}

impl<'a> BacktestBuilder<'a> {
    #[inline]
    pub(super) fn new(triangle: &'a Triangle) -> Self {
        Self {
            triangle,
            holdout_diagonals: 1,
            tail: 1.0,
            candidates: None,
        }
    }

    /// Number of latest calendar diagonals to hold out (`>= 1`, default `1`).
    #[inline]
    pub fn holdout_diagonals(mut self, k: usize) -> Self {
        self.holdout_diagonals = k;
        self
    }

    /// Tail factor (default `1.0`), validated against the triangle's
    /// monotonicity policy. Held-out cells lie inside the observed development
    /// range, so the tail does not change any holdout prediction or score.
    #[inline]
    pub fn tail(mut self, tail: f64) -> Self {
        self.tail = tail;
        self
    }

    /// Replace the candidate selector list (defaults to [`CandidateSelector::standard_family()`]).
    #[inline]
    pub fn candidates(mut self, selectors: Vec<CandidateSelector>) -> Self {
        self.candidates = Some(selectors);
        self
    }

    /// Append a single candidate selector to the evaluation set.
    #[inline]
    pub fn candidate(mut self, selector: CandidateSelector) -> Self {
        self.candidates.get_or_insert_with(Vec::new).push(selector);
        self
    }

    /// Execute holdout backtesting and composite selector scoring.
    pub fn run(self) -> Result<BacktestReport, ReservingError> {
        if self.holdout_diagonals == 0 {
            return Err(ReservingError::InvalidParameter(
                "holdout_diagonals must be >= 1",
            ));
        }
        validate_tail_with_policy(self.tail, self.triangle.monotonicity())?;
        let candidates = self
            .candidates
            .unwrap_or_else(CandidateSelector::standard_family);
        if candidates.is_empty() {
            return Err(ReservingError::InvalidParameter(
                "backtest requires at least one candidate selector",
            ));
        }

        if candidates.iter().any(|c| {
            matches!(
                c,
                CandidateSelector::VolumeWeightedLastN(0)
                    | CandidateSelector::SimpleAverageLastN(0)
            )
        }) {
            return Err(ReservingError::InvalidParameter("last_n must be >= 1"));
        }

        // Calendar-period holdout over the triangle's observed counts: every
        // cell in the held-out periods (including first-development cells) is
        // masked, so neither factor selection nor prediction starting values
        // see the evaluation window. Ragged and rectangular triangles are
        // supported.
        let holdout = holdout_last_k_calendar_periods(self.triangle, self.holdout_diagonals);
        let scores = candidates
            .iter()
            .cloned()
            .map(|selector| fit_predict_score(&holdout, selector, self.tail))
            .collect();
        let composite_scores =
            score_selector_family_with_holdout(self.triangle, &candidates, self.tail, &holdout);

        Ok(BacktestReport {
            holdout_diagonals: self.holdout_diagonals,
            scores,
            composite_scores,
        })
    }
}

/// Result of [`BacktestBuilder::run`] with holdout metrics and composite selector rankings.
#[derive(Debug, Clone, PartialEq)]
pub struct BacktestReport {
    /// Number of latest calendar diagonals held out.
    pub holdout_diagonals: usize,
    /// Holdout backtest accuracy scores for every candidate selector.
    pub scores: Vec<BacktestScore>,
    /// Composite stability/smoothness/accuracy scores sorted best-first.
    pub composite_scores: Vec<SelectorScore>,
}

impl BacktestReport {
    /// Candidate selector achieving the lowest finite holdout MAPE.
    pub fn best_by_mape(&self) -> Option<&BacktestScore> {
        self.scores
            .iter()
            .filter(|s| s.mape.is_finite())
            .min_by(|a, b| a.mape.total_cmp(&b.mape))
    }

    /// Candidate selector achieving the lowest finite holdout RMSE.
    pub fn best_by_rmse(&self) -> Option<&BacktestScore> {
        self.scores
            .iter()
            .filter(|s| s.rmse.is_finite())
            .min_by(|a, b| a.rmse.total_cmp(&b.rmse))
    }

    /// Composite selector scores ranked best-first (stability + smoothness + accuracy).
    #[inline]
    pub fn ranked_by_composite(&self) -> &[SelectorScore] {
        &self.composite_scores
    }
}
