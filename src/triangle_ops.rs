//! Ergonomic reserving method facades, builders, and diagnostics on [`Triangle`].
//!
//! Kept separate from [`crate::types`] so `types` remains a pure data/geometry
//! layer with zero upward dependencies on reserving methods.

use crate::deterministic::benktander::{BenktanderEngine, BenktanderProjection};
use crate::deterministic::bf::{
    BornhuetterFergusonEngine, BornhuetterFergusonProjection, bf_reserves, bf_ultimates,
};
use crate::deterministic::brosius::{self, Brosius};
use crate::deterministic::cape_cod::{CapeCodEngine, CapeCodProjection};
use crate::deterministic::case_outstanding::CaseOutstandingProjection;
use crate::deterministic::chain_ladder::{
    ChainLadderEngine, ChainLadderProjection, latest_observed_by_origin_observed_counts,
    project_ultimates, reserves,
};
use crate::deterministic::credibility_cl::CredibilityClResult;
use crate::deterministic::generalized_cape_cod::{
    GeneralizedCapeCodEngine, GeneralizedCapeCodProjection,
};
use crate::deterministic::incremental_additive::IncrementalAdditiveProjection;
use crate::deterministic::ldf::{
    DevelopmentFactorEngine, DevelopmentFactors, LdfSelectionMethod, cdf_from_ldf,
    volume_weighted_ldfs_observed_counts,
};
use crate::deterministic::munich_chain_ladder::{self, MunichChainLadder};
use crate::deterministic::murphy::{self, MurphyOptions, MurphyResult};
use crate::deterministic::separation::SeparationResult;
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
use crate::excess::excess_layers::LayerSpec;
use crate::preprocessing::apriori::APriori;
use crate::preprocessing::exhibit::{ExhibitBundle, build_exhibit_bundle};
use crate::preprocessing::large_loss;
use crate::preprocessing::ragged::{
    ex_hi_lo_observed_counts, geometric_average_observed_counts, median_observed_counts,
    simple_average_observed_counts, volume_weighted_last_n_observed_counts,
};
use crate::preprocessing::selection::{
    CandidateSelector,
    backtest::{BacktestScore, fit_predict_score, holdout_last_k_diagonals},
    scoring::{SelectorScore, score_selector_family},
};
use crate::preprocessing::trend;
use crate::preprocessing::triangle::latest_diagonal;
use crate::stochastic::bootstrap_odp::{
    OdpBootstrapOptions, OdpBootstrapResult, OdpCdrBootstrapResult, OdpFit, ProcessDistribution,
    ResidualAdjustment, bootstrap_odp, bootstrap_odp_cdr, fit_odp,
};
use crate::stochastic::clark_mle::{self, ClarkMleResult, ClarkOptions};
use crate::stochastic::glm_reserving::{self, GlmOptions, GlmReservingResult};
use crate::stochastic::hertig::{self, HertigOptions, HertigResult};
use crate::stochastic::kalman_reserving::{self, KalmanReservingOptions, KalmanReservingResult};
use crate::stochastic::mack::{self, Mack, MackTailSpec};
use crate::stochastic::mack_bf::MackBfResult;
use crate::stochastic::merz_wuthrich::{self, MerzWuthrichResult};
use crate::stochastic::paid_incurred_chain::PaidIncurredChainResult;
use crate::stochastic::ptf_regression::{self, PtfOptions, PtfResult};
use crate::stochastic::reserve_runoff::{self, OneYearRunoffResult};
use crate::subannual::{
    AsymmetricChainLadderProjection, InterimBfProjection, InterimCapeCodProjection,
};
use crate::types::{ReserveResult, Triangle, TriangleView};
use crate::validate::{
    MonotonicityPolicy, validate_development_factor_slices_with_policy, validate_finite_slice,
    validate_nonnegative_finite_slice, validate_observed_count_inputs_with_policy,
    validate_positive_finite_slice, validate_premium, validate_tail_with_policy,
};

// ===========================================================================
// ReserveResult implementations across core projection structs
// ===========================================================================

impl ReserveResult for ChainLadderProjection {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimates
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserves
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.total_ultimate
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for BornhuetterFergusonProjection {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimates
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserves
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.total_ultimate
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for BenktanderProjection {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimates
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserves
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.total_ultimate
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for CapeCodProjection {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.bf_projection.ultimates
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.bf_projection.reserves
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.bf_projection.total_ultimate
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.bf_projection.total_reserve
    }
}

impl ReserveResult for Brosius {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimate
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserve
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimate.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.reserve.iter().sum()
    }
}

impl ReserveResult for Mack {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimate
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserve
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimate.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for GeneralizedCapeCodProjection {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.bf_projection.ultimates
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.bf_projection.reserves
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.bf_projection.total_ultimate
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.bf_projection.total_reserve
    }
}

impl ReserveResult for IncrementalAdditiveProjection {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimate
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserve
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimate.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for CaseOutstandingProjection {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimate
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserve
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimate.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for CredibilityClResult {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimate
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserve
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimate.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for MurphyResult {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimate
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserve
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimate.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for SeparationResult {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimate
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserve
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimate.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for MerzWuthrichResult {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimate
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserve
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimate.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for ClarkMleResult {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimates
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserves
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimates.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for GlmReservingResult {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimates
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserves
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimates.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for PtfResult {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimates
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserves
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimates.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for HertigResult {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimate
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserve
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimate.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for KalmanReservingResult {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimate
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserve
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimate.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for MackBfResult {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimates
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserves
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.ultimates.iter().sum()
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for PaidIncurredChainResult {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimates
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.reserves
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.total_ultimate
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_reserve
    }
}

impl ReserveResult for AsymmetricChainLadderProjection {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimates
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.ibnr
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.total_ultimate
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_ibnr
    }
}

impl ReserveResult for InterimBfProjection {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimates
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.ibnr
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.total_ultimate
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_ibnr
    }
}

impl ReserveResult for InterimCapeCodProjection {
    #[inline]
    fn ultimates(&self) -> &[f64] {
        &self.ultimates
    }
    #[inline]
    fn reserves(&self) -> &[f64] {
        &self.ibnr
    }
    #[inline]
    fn total_ultimate(&self) -> f64 {
        self.total_ultimate
    }
    #[inline]
    fn total_reserve(&self) -> f64 {
        self.total_ibnr
    }
}

// ===========================================================================
// Triangle ergonomic methods
// ===========================================================================

impl Triangle {
    /// Extract the latest-observed cumulative anti-diagonal.
    pub fn latest_diagonal(&self) -> Vec<f64> {
        let mut latest = vec![0.0; self.n_origins()];
        let mut latest_dev = vec![0usize; self.n_origins()];
        let _ = latest_observed_by_origin_observed_counts(
            self.data(),
            self.n_origins(),
            self.n_devs(),
            self.observed_counts(),
            &mut latest,
            &mut latest_dev,
        );
        latest
    }

    /// Convert this cumulative triangle to an incremental [`Triangle`], preserving
    /// shape (`n_origins × n_devs`), ragged observed counts, and monotonicity policy.
    pub fn to_incremental(&self) -> Self {
        let n_origins = self.n_origins();
        let n_devs = self.n_devs();
        let mut data = vec![f64::NAN; n_origins * n_devs];
        let counts = self.observed_counts();
        for i in 0..n_origins {
            let row_start = i * n_devs;
            let count = counts[i];
            for j in 0..count {
                let curr = self.data()[row_start + j];
                data[row_start + j] = if j == 0 {
                    curr
                } else {
                    curr - self.data()[row_start + j - 1]
                };
            }
        }
        Self::from_parts(
            n_origins,
            n_devs,
            data,
            counts.to_vec(),
            self.monotonicity(),
        )
    }

    /// Cap each observed cell at `cap` (cellwise per-claim semantics; see [`large_loss`]).
    pub fn cap(&self, cap: f64) -> Result<Self, ReservingError> {
        Ok(large_loss::cap_triangle(&self.view(), cap)?.with_monotonicity(self.monotonicity()))
    }

    /// Keep only the portion of each observed cell above `attachment` (cellwise per-claim semantics).
    pub fn excess(&self, attachment: f64) -> Result<Self, ReservingError> {
        Ok(large_loss::excess_triangle(&self.view(), attachment)?
            .with_monotonicity(self.monotonicity()))
    }

    /// Keep only the layer portion defined by `spec` (`min(max(x - attachment, 0), limit)`).
    pub fn layer(&self, spec: LayerSpec) -> Result<Self, ReservingError> {
        Ok(
            large_loss::layer_triangle(&self.view(), spec.attachment, spec.limit)?
                .with_monotonicity(self.monotonicity()),
        )
    }

    /// Detrend each origin row by dividing through `origin_factors`.
    pub fn detrend(&self, origin_factors: &[f64]) -> Result<Self, ReservingError> {
        Ok(trend::detrend_triangle(&self.view(), origin_factors)?
            .with_monotonicity(self.monotonicity()))
    }

    /// Retrend each origin row by multiplying through `origin_factors`.
    pub fn retrend(&self, origin_factors: &[f64]) -> Result<Self, ReservingError> {
        Ok(trend::retrend_triangle(&self.view(), origin_factors)?
            .with_monotonicity(self.monotonicity()))
    }

    /// Select age-to-age development factors (LDFs) and CDFs with `tail = 1.0`.
    ///
    /// Natively supports both square and ragged triangles and respects
    /// `self.monotonicity()`. Chain [`.with_tail(...)`](DevelopmentFactors::with_tail)
    /// to attach a fixed or fitted tail factor:
    ///
    /// ```rust
    /// use reserving_kernels::prelude::*;
    ///
    /// let tri = triangle![
    ///     [100, 160, 195, 205],
    ///     [120, 190, 232],
    ///     [135, 218],
    ///     [150],
    /// ]?;
    /// let factors = tri
    ///     .ldfs(LdfSelectionMethod::LastNVolumeWeighted { last_n: 3 })? // VolumeWeighted | SimpleAverage | Median | ExHiLo | LastN*
    ///     .with_tail(Tail::Fixed(1.02))?; // None | Fixed(f64) | Bondy | GeneralizedBondy | Exponential | InversePower | Weibull
    /// assert_eq!(factors.ldfs.len(), 3);
    /// # Ok::<(), ReservingError>(())
    /// ```
    pub fn ldfs(&self, method: LdfSelectionMethod) -> Result<DevelopmentFactors, ReservingError> {
        let view = self.view();
        let counts = self.observed_counts();
        validate_observed_count_inputs_with_policy(&view, counts, 1.0, self.monotonicity())?;

        let n_links = self.n_devs() - 1;
        let ldfs = match method {
            LdfSelectionMethod::VolumeWeighted => {
                let mut out = vec![0.0; n_links];
                volume_weighted_ldfs_observed_counts(
                    self.data(),
                    self.n_origins(),
                    self.n_devs(),
                    counts,
                    &mut out,
                );
                out
            }
            LdfSelectionMethod::SimpleAverage => {
                let mut out = vec![0.0; n_links];
                simple_average_observed_counts(
                    self.data(),
                    self.n_origins(),
                    self.n_devs(),
                    counts,
                    None,
                    &mut out,
                );
                out
            }
            LdfSelectionMethod::Median => {
                let mut out = vec![0.0; n_links];
                median_observed_counts(
                    self.data(),
                    self.n_origins(),
                    self.n_devs(),
                    counts,
                    &mut out,
                );
                out
            }
            LdfSelectionMethod::ExHiLo => {
                let mut out = vec![0.0; n_links];
                ex_hi_lo_observed_counts(
                    self.data(),
                    self.n_origins(),
                    self.n_devs(),
                    counts,
                    &mut out,
                );
                out
            }
            LdfSelectionMethod::LastNVolumeWeighted { last_n } => {
                if last_n == 0 {
                    return Err(ReservingError::InvalidParameter("last_n must be >= 1"));
                }
                let mut out = vec![0.0; n_links];
                volume_weighted_last_n_observed_counts(
                    self.data(),
                    self.n_origins(),
                    self.n_devs(),
                    counts,
                    last_n,
                    &mut out,
                );
                out
            }
            LdfSelectionMethod::LastNSimpleAverage { last_n } => {
                if last_n == 0 {
                    return Err(ReservingError::InvalidParameter("last_n must be >= 1"));
                }
                let mut out = vec![0.0; n_links];
                simple_average_observed_counts(
                    self.data(),
                    self.n_origins(),
                    self.n_devs(),
                    counts,
                    Some(last_n),
                    &mut out,
                );
                out
            }
            LdfSelectionMethod::Geometric => {
                let mut out = vec![0.0; n_links];
                geometric_average_observed_counts(
                    self.data(),
                    self.n_origins(),
                    self.n_devs(),
                    counts,
                    &mut out,
                );
                out
            }
            LdfSelectionMethod::Selected => {
                return Err(ReservingError::InvalidParameter(
                    "use DevelopmentFactors::from_ldfs for Selected factors",
                ));
            }
        };

        validate_positive_finite_slice(&ldfs, "LDF")?;
        let cdfs = cdf_from_ldf(&ldfs, 1.0);
        Ok(DevelopmentFactors {
            ldfs,
            cdfs,
            tail: 1.0,
        })
    }

    /// Run classical volume-weighted Chain Ladder with `tail = 1.0`.
    ///
    /// For custom LDF selectors or tail factors, call [`Self::ldfs`] followed by
    /// [`Self::chain_ladder_with`].
    pub fn chain_ladder(&self) -> Result<ChainLadderProjection, ReservingError> {
        let factors = self.ldfs(LdfSelectionMethod::VolumeWeighted)?;
        self.chain_ladder_with(&factors)
    }

    /// Run Chain Ladder using pre-selected [`DevelopmentFactors`].
    pub fn chain_ladder_with(
        &self,
        factors: &DevelopmentFactors,
    ) -> Result<ChainLadderProjection, ReservingError> {
        let view = self.view();
        let counts = self.observed_counts();
        validate_observed_count_inputs_with_policy(
            &view,
            counts,
            factors.tail,
            self.monotonicity(),
        )?;
        validate_development_factor_slices_with_policy(
            &factors.ldfs,
            &factors.cdfs,
            factors.tail,
            self.n_devs(),
            "development factor",
            self.monotonicity(),
        )?;

        let mut latest = vec![0.0; self.n_origins()];
        let mut latest_dev = vec![0usize; self.n_origins()];
        latest_observed_by_origin_observed_counts(
            self.data(),
            self.n_origins(),
            self.n_devs(),
            counts,
            &mut latest,
            &mut latest_dev,
        )?;

        let mut ultimates = vec![0.0; self.n_origins()];
        project_ultimates(&latest, &latest_dev, &factors.cdfs, &mut ultimates)?;

        let mut reserve_values = vec![0.0; self.n_origins()];
        reserves(&latest, &ultimates, &mut reserve_values)?;

        let total_latest = latest.iter().sum();
        let total_ultimate = ultimates.iter().sum();
        let total_reserve = reserve_values.iter().sum();

        Ok(ChainLadderProjection {
            latest,
            latest_dev,
            ultimates,
            reserves: reserve_values,
            total_latest,
            total_ultimate,
            total_reserve,
        })
    }

    /// Run Bornhuetter–Ferguson (1972) using `factors` and a unified [`APriori`] specification.
    pub fn bornhuetter_ferguson(
        &self,
        factors: &DevelopmentFactors,
        apriori: APriori<'_>,
    ) -> Result<BornhuetterFergusonProjection, ReservingError> {
        let view = self.view();
        let counts = self.observed_counts();
        validate_observed_count_inputs_with_policy(
            &view,
            counts,
            factors.tail,
            self.monotonicity(),
        )?;
        validate_development_factor_slices_with_policy(
            &factors.ldfs,
            &factors.cdfs,
            factors.tail,
            self.n_devs(),
            "development factor",
            self.monotonicity(),
        )?;

        let expected_ultimate = apriori.resolve(self.n_origins())?;

        let mut latest = vec![0.0; self.n_origins()];
        let mut latest_dev = vec![0usize; self.n_origins()];
        latest_observed_by_origin_observed_counts(
            self.data(),
            self.n_origins(),
            self.n_devs(),
            counts,
            &mut latest,
            &mut latest_dev,
        )?;

        let maturity: Vec<f64> = latest_dev
            .iter()
            .map(|&dev| 1.0 / factors.cdfs[dev])
            .collect();

        let mut reserve_values = vec![0.0; self.n_origins()];
        bf_reserves(&expected_ultimate, &maturity, &mut reserve_values)?;

        let mut ultimates = vec![0.0; self.n_origins()];
        bf_ultimates(&latest, &reserve_values, &mut ultimates)?;

        let total_latest = latest.iter().sum();
        let total_expected_ultimate = expected_ultimate.iter().sum();
        let total_reserve = reserve_values.iter().sum();
        let total_ultimate = ultimates.iter().sum();

        Ok(BornhuetterFergusonProjection {
            latest,
            latest_dev,
            maturity,
            expected_ultimate,
            reserves: reserve_values,
            ultimates,
            total_latest,
            total_expected_ultimate,
            total_reserve,
            total_ultimate,
        })
    }

    /// Run iterated Benktander–Hovinen credibility reserving (`iterations = 1` is BF,
    /// `iterations = 2` is classical Benktander, `iterations -> ∞` approaches Chain Ladder).
    pub fn benktander(
        &self,
        factors: &DevelopmentFactors,
        apriori: APriori<'_>,
        iterations: usize,
    ) -> Result<BenktanderProjection, ReservingError> {
        let view = self.view();
        let counts = self.observed_counts();
        validate_observed_count_inputs_with_policy(
            &view,
            counts,
            factors.tail,
            self.monotonicity(),
        )?;
        validate_development_factor_slices_with_policy(
            &factors.ldfs,
            &factors.cdfs,
            factors.tail,
            self.n_devs(),
            "development factor",
            self.monotonicity(),
        )?;

        let expected_ultimate = apriori.resolve(self.n_origins())?;

        let mut latest = vec![0.0; self.n_origins()];
        let mut latest_dev = vec![0usize; self.n_origins()];
        latest_observed_by_origin_observed_counts(
            self.data(),
            self.n_origins(),
            self.n_devs(),
            counts,
            &mut latest,
            &mut latest_dev,
        )?;

        let policy = self.monotonicity();
        let mut maturity = Vec::with_capacity(self.n_origins());
        let mut credibility_weights = Vec::with_capacity(self.n_origins());
        let mut ultimates = Vec::with_capacity(self.n_origins());
        let mut reserve_values = Vec::with_capacity(self.n_origins());

        for i in 0..self.n_origins() {
            let cdf = factors.cdfs[latest_dev[i]];
            let p = 1.0 / cdf;
            if !p.is_finite() {
                return Err(ReservingError::NotFinite);
            }
            let valid_p = match policy {
                MonotonicityPolicy::Strict => (0.0..=1.0).contains(&p),
                MonotonicityPolicy::AllowNegativeIncrements => (0.0..2.0).contains(&p),
            };
            if !valid_p {
                return Err(ReservingError::InvalidMaturity { index: i, value: p });
            }
            let q = 1.0 - p;
            let q_pow = q.powi(iterations.min(i32::MAX as usize) as i32);
            let z = 1.0 - q_pow;
            let cl_ult = latest[i] * cdf;
            let u = z * cl_ult + q_pow * expected_ultimate[i];
            maturity.push(p);
            credibility_weights.push(z);
            ultimates.push(u);
            reserve_values.push(u - latest[i]);
        }

        match policy {
            MonotonicityPolicy::Strict => validate_nonnegative_finite_slice(&ultimates)?,
            MonotonicityPolicy::AllowNegativeIncrements => validate_finite_slice(&ultimates)?,
        }

        let total_latest: f64 = latest.iter().sum();
        let total_expected_ultimate: f64 = expected_ultimate.iter().sum();
        let total_reserve: f64 = reserve_values.iter().sum();
        let total_ultimate: f64 = ultimates.iter().sum();

        if !total_latest.is_finite()
            || !total_expected_ultimate.is_finite()
            || !total_reserve.is_finite()
            || !total_ultimate.is_finite()
        {
            return Err(ReservingError::NotFinite);
        }

        Ok(BenktanderProjection {
            iterations,
            latest,
            latest_dev,
            maturity,
            credibility_weights,
            expected_ultimate,
            reserves: reserve_values,
            ultimates,
            total_latest,
            total_expected_ultimate,
            total_reserve,
            total_ultimate,
        })
    }

    /// Run Stanard–Bühlmann Cape Cod reserving using `factors` and earned `premium` by origin.
    pub fn cape_cod(
        &self,
        factors: &DevelopmentFactors,
        premium: &[f64],
    ) -> Result<CapeCodProjection, ReservingError> {
        let view = self.view();
        let counts = self.observed_counts();
        validate_observed_count_inputs_with_policy(
            &view,
            counts,
            factors.tail,
            self.monotonicity(),
        )?;
        validate_development_factor_slices_with_policy(
            &factors.ldfs,
            &factors.cdfs,
            factors.tail,
            self.n_devs(),
            "development factor",
            self.monotonicity(),
        )?;
        validate_premium(premium, self.n_origins())?;

        let mut latest = vec![0.0; self.n_origins()];
        let mut latest_dev = vec![0usize; self.n_origins()];
        latest_observed_by_origin_observed_counts(
            self.data(),
            self.n_origins(),
            self.n_devs(),
            counts,
            &mut latest,
            &mut latest_dev,
        )?;

        let reported_percentage: Vec<f64> = latest_dev
            .iter()
            .map(|&dev| 1.0 / factors.cdfs[dev])
            .collect();
        let used_premium: Vec<f64> = premium
            .iter()
            .zip(reported_percentage.iter())
            .map(|(&p, &pct)| p * pct)
            .collect();

        let total_latest: f64 = latest.iter().sum();
        let total_used_premium: f64 = used_premium.iter().sum();
        if !total_used_premium.is_finite() || total_used_premium <= 0.0 {
            return Err(ReservingError::DivideByZero("used premium"));
        }
        let elr = total_latest / total_used_premium;
        let expected_ultimate: Vec<f64> = premium.iter().map(|&p| p * elr).collect();

        let mut reserve_values = vec![0.0; self.n_origins()];
        bf_reserves(
            &expected_ultimate,
            &reported_percentage,
            &mut reserve_values,
        )?;

        let mut ultimates = vec![0.0; self.n_origins()];
        bf_ultimates(&latest, &reserve_values, &mut ultimates)?;

        let total_expected_ultimate = expected_ultimate.iter().sum();
        let total_reserve = reserve_values.iter().sum();
        let total_ultimate = ultimates.iter().sum();

        let bf_projection = BornhuetterFergusonProjection {
            latest: latest.clone(),
            latest_dev: latest_dev.clone(),
            maturity: reported_percentage.clone(),
            expected_ultimate: expected_ultimate.clone(),
            reserves: reserve_values,
            ultimates,
            total_latest,
            total_expected_ultimate,
            total_reserve,
            total_ultimate,
        };

        Ok(CapeCodProjection {
            elr,
            latest,
            latest_dev,
            reported_percentage,
            used_premium,
            expected_ultimate,
            total_latest,
            total_used_premium,
            bf_projection,
        })
    }

    /// Generalized Cape Cod (Gluck 1997) decay-weighted projection.
    pub fn generalized_cape_cod(
        &self,
        factors: &DevelopmentFactors,
        premium: &[f64],
        decay: f64,
    ) -> Result<GeneralizedCapeCodProjection, ReservingError> {
        GeneralizedCapeCodEngine::project(&self.view(), factors, premium, decay)
    }

    /// Run Mack (1993) distribution-free Chain Ladder with `tail = 1.0`.
    ///
    /// For a non-unit tail factor, Mack (1999) stochastic tail variance, or a
    /// policy override, use [`Self::mack_with`].
    pub fn mack(&self) -> Result<Mack, ReservingError> {
        self.mack_with().run()
    }

    /// Configure and run Mack (1993 / 1999) Chain Ladder via [`MackBuilder`].
    #[inline]
    pub fn mack_with(&self) -> MackBuilder<'_> {
        MackBuilder {
            triangle: self,
            tail_spec: MackTailSpec::fixed(1.0),
            policy: self.monotonicity(),
        }
    }

    /// Run Merz & Wüthrich (2008) 1-year Solvency II Claims Development Result (CDR) MSEP.
    ///
    /// For an explicit monotonicity policy override, use [`Self::merz_wuthrich_with`].
    pub fn merz_wuthrich(&self) -> Result<MerzWuthrichResult, ReservingError> {
        self.merz_wuthrich_with().run()
    }

    /// Configure and run Merz–Wüthrich (2008) 1-year CDR via [`MerzWuthrichBuilder`].
    #[inline]
    pub fn merz_wuthrich_with(&self) -> MerzWuthrichBuilder<'_> {
        MerzWuthrichBuilder {
            triangle: self,
            policy: self.monotonicity(),
        }
    }

    /// Run Brosius (1993) OLS credibility development with `tail = 1.0`.
    ///
    /// For a custom tail factor or policy override, use [`Self::brosius_with`].
    pub fn brosius(&self) -> Result<Brosius, ReservingError> {
        self.brosius_with().run()
    }

    /// Configure and run Brosius (1993) via [`BrosiusBuilder`].
    #[inline]
    pub fn brosius_with(&self) -> BrosiusBuilder<'_> {
        BrosiusBuilder {
            triangle: self,
            tail: 1.0,
            policy: self.monotonicity(),
        }
    }

    /// Fit the Over-Dispersed Poisson GLM (`fit_odp`) with `tail = 1.0` and `self.monotonicity()`.
    pub fn fit_odp(&self) -> Result<OdpFit, ReservingError> {
        fit_odp(&self.view(), 1.0, self.monotonicity())
    }

    /// Configure and run an ODP residual bootstrap simulation via [`OdpBootstrapBuilder`].
    #[inline]
    pub fn bootstrap_odp(&self) -> OdpBootstrapBuilder<'_> {
        let options = OdpBootstrapOptions {
            monotonicity_policy: self.monotonicity(),
            ..OdpBootstrapOptions::default()
        };
        OdpBootstrapBuilder {
            triangle: self,
            tail: 1.0,
            options,
        }
    }

    /// Build a complete JSON-serializable reserving exhibit bundle.
    pub fn exhibit(
        &self,
        premium: Option<&[f64]>,
        expected_ultimate: Option<&[f64]>,
        tail: f64,
    ) -> Result<ExhibitBundle, ReservingError> {
        build_exhibit_bundle(&self.view(), premium, expected_ultimate, tail)
    }

    /// Fit a reserving GLM (`Odp`, `Gamma`, `Tweedie`, or `LogNormal`) via Householder QR IRLS.
    pub fn glm(&self, options: &GlmOptions) -> Result<GlmReservingResult, ReservingError> {
        glm_reserving::fit_glm(&self.view(), options)
    }

    /// Fit Clark (2003) LDF parametric growth-curve MLE.
    pub fn clark_ldf(&self, options: &ClarkOptions) -> Result<ClarkMleResult, ReservingError> {
        clark_mle::fit_clark_ldf(&self.view(), options)
    }

    /// Fit Clark (2003) Cape Cod parametric growth-curve MLE.
    pub fn clark_cape_cod(
        &self,
        premium: &[f64],
        options: &ClarkOptions,
    ) -> Result<ClarkMleResult, ReservingError> {
        clark_mle::fit_clark_cape_cod(&self.view(), premium, options)
    }

    /// Fit Barnett & Zehnwirth (2000) Probabilistic Trend Family log-linear regression.
    pub fn ptf(&self, options: &PtfOptions) -> Result<PtfResult, ReservingError> {
        ptf_regression::fit_ptf(&self.view(), options)
    }

    /// Run Murphy (1994) least-squares regression reserving with default options.
    pub fn murphy(&self) -> Result<MurphyResult, ReservingError> {
        murphy::analyze(&self.view(), MurphyOptions::default())
    }

    /// Run Murphy (1994) least-squares regression reserving with explicit [`MurphyOptions`].
    pub fn murphy_with(&self, options: MurphyOptions) -> Result<MurphyResult, ReservingError> {
        murphy::analyze(&self.view(), options)
    }

    /// Run Hertig (1985) lognormal chain-ladder reserving with default options.
    pub fn hertig(&self) -> Result<HertigResult, ReservingError> {
        hertig::analyze(&self.view(), HertigOptions::default())
    }

    /// Run Hertig (1985) lognormal chain-ladder reserving with explicit [`HertigOptions`].
    pub fn hertig_with(&self, options: HertigOptions) -> Result<HertigResult, ReservingError> {
        hertig::analyze(&self.view(), options)
    }

    /// Run De Jong & Zehnwirth (1983) Kalman state-space reserving with default options.
    pub fn kalman(&self) -> Result<KalmanReservingResult, ReservingError> {
        kalman_reserving::analyze(&self.view(), KalmanReservingOptions::default())
    }

    /// Run De Jong & Zehnwirth (1983) Kalman state-space reserving with explicit [`KalmanReservingOptions`].
    pub fn kalman_with(
        &self,
        options: KalmanReservingOptions,
    ) -> Result<KalmanReservingResult, ReservingError> {
        kalman_reserving::analyze(&self.view(), options)
    }

    /// Access triangle-level diagnostics (health, Mack Appendix G/H tests,
    /// link-ratio LOO fragility, actual-vs-expected residuals, calendar effects,
    /// Cape Cod stability, and paid/incurred reconciliation).
    #[inline]
    pub fn diagnostics(&self) -> TriangleDiagnosticsFacade<'_> {
        TriangleDiagnosticsFacade { triangle: self }
    }

    /// Configure and run holdout backtesting and composite selector ranking via [`BacktestBuilder`].
    #[inline]
    pub fn backtest(&self) -> BacktestBuilder<'_> {
        BacktestBuilder {
            triangle: self,
            holdout_diagonals: 1,
            tail: 1.0,
            candidates: None,
        }
    }
}

// ===========================================================================
// Builders: Mack, Merz-Wuthrich, Brosius, ODP Bootstrap, Munich CL
// ===========================================================================

/// Builder for configuring Mack (1993 / 1999) Chain Ladder analysis.
#[derive(Debug, Clone, Copy)]
pub struct MackBuilder<'a> {
    triangle: &'a Triangle,
    tail_spec: MackTailSpec,
    policy: MonotonicityPolicy,
}

impl MackBuilder<'_> {
    /// Set a fixed multiplicative tail factor (`>= 1.0`, zero modeled tail variance).
    #[inline]
    pub fn tail(mut self, tail_factor: f64) -> Self {
        self.tail_spec = MackTailSpec::fixed(tail_factor);
        self
    }

    /// Set a Mack (1999) stochastic tail specification (`tail_factor`, `tail_sigma_sq`, `tail_se`).
    #[inline]
    pub fn tail_spec(mut self, spec: MackTailSpec) -> Self {
        self.tail_spec = spec;
        self
    }

    /// Override the [`MonotonicityPolicy`] for this run.
    #[inline]
    pub fn monotonicity(mut self, policy: MonotonicityPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Allow downward cumulative movements (case-reserve releases, recoveries).
    #[inline]
    pub fn allow_negative_increments(mut self) -> Self {
        self.policy = MonotonicityPolicy::AllowNegativeIncrements;
        self
    }

    /// Enforce strict non-decreasing cumulative rows.
    #[inline]
    pub fn strict(mut self) -> Self {
        self.policy = MonotonicityPolicy::Strict;
        self
    }

    /// Execute the Mack analysis.
    pub fn run(self) -> Result<Mack, ReservingError> {
        let view = self.triangle.view();
        if self.triangle.is_ragged() {
            if self.tail_spec.tail_sigma_sq != 0.0 || self.tail_spec.tail_se != 0.0 {
                return Err(ReservingError::InvalidParameter(
                    "stochastic tail uncertainty (Mack 1999) currently requires a square triangle",
                ));
            }
            mack::analyze_observed_counts_with_policy(
                &view,
                self.triangle.observed_counts(),
                self.tail_spec.tail_factor,
                self.policy,
            )
        } else {
            mack::analyze_with_tail_uncertainty_and_policy(&view, self.tail_spec, self.policy)
        }
    }
}

/// Builder for configuring Merz–Wüthrich (2008) 1-year Claims Development Result.
#[derive(Debug, Clone, Copy)]
pub struct MerzWuthrichBuilder<'a> {
    triangle: &'a Triangle,
    policy: MonotonicityPolicy,
}

impl MerzWuthrichBuilder<'_> {
    /// Override the [`MonotonicityPolicy`] for this run.
    #[inline]
    pub fn monotonicity(mut self, policy: MonotonicityPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Allow downward cumulative movements.
    #[inline]
    pub fn allow_negative_increments(mut self) -> Self {
        self.policy = MonotonicityPolicy::AllowNegativeIncrements;
        self
    }

    /// Enforce strict non-decreasing cumulative rows.
    #[inline]
    pub fn strict(mut self) -> Self {
        self.policy = MonotonicityPolicy::Strict;
        self
    }

    /// Execute the Merz–Wüthrich 1-year CDR analysis.
    pub fn run(self) -> Result<MerzWuthrichResult, ReservingError> {
        merz_wuthrich::analyze_with_policy(&self.triangle.view(), self.policy)
    }
}

/// Builder for configuring Brosius (1993) credibility development.
#[derive(Debug, Clone, Copy)]
pub struct BrosiusBuilder<'a> {
    triangle: &'a Triangle,
    tail: f64,
    policy: MonotonicityPolicy,
}

impl BrosiusBuilder<'_> {
    /// Set a fixed multiplicative tail factor (`>= 1.0`).
    #[inline]
    pub fn tail(mut self, tail: f64) -> Self {
        self.tail = tail;
        self
    }

    /// Override the [`MonotonicityPolicy`] for this run.
    #[inline]
    pub fn monotonicity(mut self, policy: MonotonicityPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Allow downward cumulative movements.
    #[inline]
    pub fn allow_negative_increments(mut self) -> Self {
        self.policy = MonotonicityPolicy::AllowNegativeIncrements;
        self
    }

    /// Enforce strict non-decreasing cumulative rows.
    #[inline]
    pub fn strict(mut self) -> Self {
        self.policy = MonotonicityPolicy::Strict;
        self
    }

    /// Execute the Brosius projection.
    pub fn run(self) -> Result<Brosius, ReservingError> {
        let view = self.triangle.view();
        if self.triangle.is_ragged() {
            brosius::project_observed_counts_with_policy(
                &view,
                self.triangle.observed_counts(),
                self.tail,
                self.policy,
            )
        } else {
            brosius::project_with_policy(&view, self.tail, self.policy)
        }
    }
}

/// Builder for configuring England–Verrall / Shapland ODP residual bootstrapping.
#[derive(Debug, Clone, Copy)]
pub struct OdpBootstrapBuilder<'a> {
    triangle: &'a Triangle,
    tail: f64,
    options: OdpBootstrapOptions,
}

impl OdpBootstrapBuilder<'_> {
    /// Use the England & Verrall (1999, 2002) preset (`DegreesOfFreedom`, `Gamma`, uncentered).
    #[inline]
    pub fn england_verrall(mut self) -> Self {
        let policy = self.options.monotonicity_policy;
        self.options =
            OdpBootstrapOptions::england_verrall(self.options.iterations, self.options.seed);
        self.options.monotonicity_policy = policy;
        self
    }

    /// Use the Shapland (2016, CAS Monograph 4) preset (`HatMatrixLeverage`, `Gamma`, centered).
    #[inline]
    pub fn shapland(mut self) -> Self {
        let policy = self.options.monotonicity_policy;
        self.options = OdpBootstrapOptions::shapland(self.options.iterations, self.options.seed);
        self.options.monotonicity_policy = policy;
        self
    }

    /// Number of bootstrap simulation iterations.
    #[inline]
    pub fn iterations(mut self, iterations: usize) -> Self {
        self.options.iterations = iterations;
        self
    }

    /// Deterministic PRNG seed.
    #[inline]
    pub fn seed(mut self, seed: u64) -> Self {
        self.options.seed = seed;
        self
    }

    /// Fixed multiplicative tail factor (`>= 1.0`).
    #[inline]
    pub fn tail(mut self, tail: f64) -> Self {
        self.tail = tail;
        self
    }

    /// Residual scaling convention (`DegreesOfFreedom` | `HatMatrixLeverage`).
    #[inline]
    pub fn residual_adjustment(mut self, adjustment: ResidualAdjustment) -> Self {
        self.options.residual_adjustment = adjustment;
        self
    }

    /// Process-variance distribution (`Gamma` | `ScaledOdp` | `None`).
    #[inline]
    pub fn process(mut self, distribution: ProcessDistribution) -> Self {
        self.options.process_distribution = distribution;
        self
    }

    /// Whether to center the eligible adjusted residual pool to zero mean before resampling.
    #[inline]
    pub fn center_residuals(mut self, center: bool) -> Self {
        self.options.center_residuals = center;
        self
    }

    /// Override the [`MonotonicityPolicy`] for this run.
    #[inline]
    pub fn monotonicity(mut self, policy: MonotonicityPolicy) -> Self {
        self.options.monotonicity_policy = policy;
        self
    }

    /// Allow downward cumulative movements.
    #[inline]
    pub fn allow_negative_increments(mut self) -> Self {
        self.options.monotonicity_policy = MonotonicityPolicy::AllowNegativeIncrements;
        self
    }

    /// Enforce strict non-decreasing cumulative rows.
    #[inline]
    pub fn strict(mut self) -> Self {
        self.options.monotonicity_policy = MonotonicityPolicy::Strict;
        self
    }

    /// Execute the ODP residual bootstrap simulation (full ultimate run-off).
    pub fn run(self) -> Result<OdpBootstrapResult, ReservingError> {
        bootstrap_odp(&self.triangle.view(), self.tail, self.options)
    }

    /// Execute the 1-year Solvency II Claims Development Result (CDR) re-reserving ODP bootstrap.
    pub fn run_cdr(self) -> Result<OdpCdrBootstrapResult, ReservingError> {
        bootstrap_odp_cdr(&self.triangle.view(), self.tail, self.options)
    }

    /// Execute the 1-year ODP re-reserving runoff simulation (`payments + closing reserve - opening reserve`).
    pub fn run_one_year_runoff(self) -> Result<OneYearRunoffResult, ReservingError> {
        reserve_runoff::odp_one_year_runoff(&self.triangle.view(), self.tail, self.options)
    }
}

/// Builder for configuring Quarg & Mack (2004 / 2008) bivariate Munich Chain Ladder.
#[derive(Debug, Clone, Copy)]
pub struct MunichChainLadderBuilder<'a> {
    paid: &'a Triangle,
    incurred: &'a Triangle,
    paid_tail: f64,
    incurred_tail: f64,
}

impl MunichChainLadder {
    /// Start configuring a bivariate Munich Chain Ladder run on paired `paid` and `incurred` triangles.
    #[inline]
    #[allow(clippy::new_ret_no_self)]
    pub fn new<'a>(paid: &'a Triangle, incurred: &'a Triangle) -> MunichChainLadderBuilder<'a> {
        MunichChainLadderBuilder {
            paid,
            incurred,
            paid_tail: 1.0,
            incurred_tail: 1.0,
        }
    }
}

impl MunichChainLadderBuilder<'_> {
    /// Set the paid tail factor (`>= 1.0`).
    #[inline]
    pub fn paid_tail(mut self, tail: f64) -> Self {
        self.paid_tail = tail;
        self
    }

    /// Set the incurred tail factor (`>= 1.0`).
    #[inline]
    pub fn incurred_tail(mut self, tail: f64) -> Self {
        self.incurred_tail = tail;
        self
    }

    /// Set both paid and incurred tail factors (`>= 1.0`).
    #[inline]
    pub fn tails(mut self, paid_tail: f64, incurred_tail: f64) -> Self {
        self.paid_tail = paid_tail;
        self.incurred_tail = incurred_tail;
        self
    }

    /// Execute the Munich Chain Ladder projection.
    pub fn run(self) -> Result<MunichChainLadder, ReservingError> {
        munich_chain_ladder::project(
            &self.paid.view(),
            &self.incurred.view(),
            self.paid_tail,
            self.incurred_tail,
        )
    }
}

// ===========================================================================
// Diagnostics facade & Backtesting builder
// ===========================================================================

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

impl TriangleDiagnosticsFacade<'_> {
    /// Structural triangle health: observed counts, missing cells, negative increments, and monotonicity flags.
    pub fn health(&self) -> TriangleDiagnostics {
        triangle_diagnostics::analyze(&self.triangle.view())
    }

    /// Leave-one-out link-ratio fragility diagnostics across all links for `method`.
    pub fn link_ratios(
        &self,
        method: LdfSelectionMethod,
    ) -> Result<Vec<LinkRatioDiagnostics>, ReservingError> {
        link_ratio_diagnostics::diagnose_all(&self.triangle.view(), method)
    }

    /// Mack (1994) Appendix G Spearman rank-correlation test for adjacent development factors.
    pub fn mack_correlation_test(&self) -> MackCorrelationTest {
        mack_tests::adjacent_factor_correlation_test(&self.triangle.view())
    }

    /// Mack (1994) Appendix H calendar-year diagonal binomial test.
    pub fn mack_calendar_year_test(&self) -> MackCalendarYearTest {
        mack_tests::calendar_year_effect_test(&self.triangle.view())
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
            &self.triangle.view(),
            tail,
            self.triangle.monotonicity(),
        )
    }

    /// Actual-vs-expected standardized cell residual heatmap for `factors`.
    pub fn actual_expected(&self, factors: &DevelopmentFactors) -> Vec<CellResidual> {
        actual_expected::cell_residual_heatmap(&self.triangle.view(), &factors.ldfs, None)
    }

    /// Calendar-diagonal residual trend diagnostics for `factors`.
    pub fn calendar_effect(&self, factors: &DevelopmentFactors) -> CalendarEffectDiagnostics {
        calendar_effect::diagnose(&self.triangle.view(), &factors.ldfs)
    }

    /// Cape Cod leave-one-out ELR stability and credibility diagnostics.
    pub fn cape_cod(
        &self,
        factors: &DevelopmentFactors,
        premium: &[f64],
    ) -> Result<CapeCodDiagnostics, ReservingError> {
        cape_cod_diagnostics::diagnose(&self.triangle.view(), factors, premium)
    }

    /// Reconcile this (paid) triangle against a paired `incurred` triangle under `tail`.
    pub fn reconcile_incurred(
        &self,
        incurred: &Triangle,
        tail: impl Into<Tail>,
    ) -> Result<PaidIncurredReconciliation, ReservingError> {
        let paid_ldfs = self.triangle.ldfs(LdfSelectionMethod::VolumeWeighted)?;
        let resolved_tail = tail.into().resolve(&paid_ldfs.ldfs)?;
        paid_incurred_reconciliation::reconcile_volume_weighted(
            &self.triangle.view(),
            &incurred.view(),
            resolved_tail,
        )
    }

    /// Case-reserve adequacy and decay diagnostics comparing this (paid) triangle
    /// against a paired `incurred` triangle.
    pub fn case_reserves(
        &self,
        incurred: &Triangle,
    ) -> Result<CaseReserveDiagnostics, ReservingError> {
        case_reserve_diagnostics::diagnose(&self.triangle.view(), &incurred.view())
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

impl BacktestBuilder<'_> {
    /// Number of latest calendar diagonals to hold out (`>= 1`, default `1`).
    #[inline]
    pub fn holdout_diagonals(mut self, k: usize) -> Self {
        self.holdout_diagonals = k;
        self
    }

    /// Tail factor applied during holdout scoring (`>= 1.0`, default `1.0`).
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

        let view = self.triangle.view();
        let holdout = holdout_last_k_diagonals(&view, self.holdout_diagonals);
        let scores = candidates
            .iter()
            .cloned()
            .map(|selector| fit_predict_score(&holdout, selector, self.tail))
            .collect();
        let composite_scores = score_selector_family(&view, &candidates, self.tail);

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

// ===========================================================================
// TriangleView convenience methods (preserved for view-based callers)
// ===========================================================================

impl TriangleView<'_> {
    /// Volume-weighted development factors and CDFs (`tail = 1.0` for fully developed).
    pub fn ldfs(&self, tail: f64) -> Result<DevelopmentFactors, ReservingError> {
        DevelopmentFactorEngine::volume_weighted(self, tail)
    }

    /// Volume-weighted Chain-Ladder projection (`tail = 1.0` for fully developed).
    pub fn chain_ladder(&self, tail: f64) -> Result<ChainLadderProjection, ReservingError> {
        let factors = DevelopmentFactorEngine::volume_weighted(self, tail)?;
        ChainLadderEngine::project(self, &factors)
    }

    /// Mack (1993) distribution-free chain-ladder reserve & standard error analysis.
    pub fn mack(&self, tail: f64) -> Result<Mack, ReservingError> {
        mack::analyze(self, tail)
    }

    /// Mack (1993) analysis under an explicit [`MonotonicityPolicy`].
    pub fn mack_with_policy(
        &self,
        tail: f64,
        policy: MonotonicityPolicy,
    ) -> Result<Mack, ReservingError> {
        mack::analyze_with_policy(self, tail, policy)
    }

    /// Merz & Wüthrich (2008) 1-year Solvency II Claims Development Result (CDR) MSEP.
    pub fn merz_wuthrich(&self) -> Result<MerzWuthrichResult, ReservingError> {
        merz_wuthrich::analyze(self)
    }

    /// Merz & Wüthrich (2008) 1-year CDR MSEP under an explicit [`MonotonicityPolicy`].
    pub fn merz_wuthrich_with_policy(
        &self,
        policy: MonotonicityPolicy,
    ) -> Result<MerzWuthrichResult, ReservingError> {
        merz_wuthrich::analyze_with_policy(self, policy)
    }

    /// Bornhuetter–Ferguson projection using volume-weighted LDFs.
    pub fn bf(
        &self,
        expected_ultimate: &[f64],
        tail: f64,
    ) -> Result<BornhuetterFergusonProjection, ReservingError> {
        let factors = DevelopmentFactorEngine::volume_weighted(self, tail)?;
        BornhuetterFergusonEngine::project_from_expected_ultimate(self, &factors, expected_ultimate)
    }

    /// Cape Cod projection using volume-weighted LDFs.
    pub fn cape_cod(
        &self,
        premium: &[f64],
        tail: f64,
    ) -> Result<CapeCodProjection, ReservingError> {
        let factors = DevelopmentFactorEngine::volume_weighted(self, tail)?;
        CapeCodEngine::project(self, &factors, premium)
    }

    /// Run England & Verrall / Shapland ODP bootstrap reserve simulation.
    pub fn bootstrap_odp(
        &self,
        tail: f64,
        options: OdpBootstrapOptions,
    ) -> Result<OdpBootstrapResult, ReservingError> {
        bootstrap_odp(self, tail, options)
    }

    /// Build a complete JSON-serializable reserving exhibit bundle.
    pub fn exhibit(
        &self,
        premium: Option<&[f64]>,
        expected_ultimate: Option<&[f64]>,
        tail: f64,
    ) -> Result<ExhibitBundle, ReservingError> {
        build_exhibit_bundle(self, premium, expected_ultimate, tail)
    }

    /// Benktander (1976) / Hovinen credibility projection using volume-weighted LDFs.
    pub fn benktander(
        &self,
        expected_ultimate: &[f64],
        iterations: usize,
        tail: f64,
    ) -> Result<BenktanderProjection, ReservingError> {
        let factors = DevelopmentFactorEngine::volume_weighted(self, tail)?;
        BenktanderEngine::project_from_expected_ultimate(
            self,
            &factors,
            expected_ultimate,
            iterations,
        )
    }

    /// Generalized Cape Cod (Gluck 1997) decay-weighted projection.
    pub fn generalized_cape_cod(
        &self,
        premium: &[f64],
        decay: f64,
        tail: f64,
    ) -> Result<GeneralizedCapeCodProjection, ReservingError> {
        let factors = DevelopmentFactorEngine::volume_weighted(self, tail)?;
        GeneralizedCapeCodEngine::project(self, &factors, premium, decay)
    }

    /// Brosius (1993) OLS credibility development projection.
    pub fn brosius(&self, tail: f64) -> Result<Brosius, ReservingError> {
        brosius::project(self, tail)
    }

    /// Fit the Over-Dispersed Poisson GLM (`fit_odp`) with strict monotonicity.
    pub fn fit_odp(&self, tail: f64) -> Result<OdpFit, ReservingError> {
        fit_odp(self, tail, MonotonicityPolicy::Strict)
    }

    /// Fit a reserving GLM (`Odp`, `Gamma`, `Tweedie`, or `LogNormal`) via Householder QR IRLS.
    pub fn glm(&self, options: &GlmOptions) -> Result<GlmReservingResult, ReservingError> {
        glm_reserving::fit_glm(self, options)
    }

    /// Fit Clark (2003) LDF parametric growth-curve MLE.
    pub fn clark_ldf(&self, options: &ClarkOptions) -> Result<ClarkMleResult, ReservingError> {
        clark_mle::fit_clark_ldf(self, options)
    }

    /// Fit Clark (2003) Cape Cod parametric growth-curve MLE.
    pub fn clark_cape_cod(
        &self,
        premium: &[f64],
        options: &ClarkOptions,
    ) -> Result<ClarkMleResult, ReservingError> {
        clark_mle::fit_clark_cape_cod(self, premium, options)
    }

    /// Fit Barnett & Zehnwirth (2000) Probabilistic Trend Family log-linear regression.
    pub fn ptf(&self, options: &PtfOptions) -> Result<PtfResult, ReservingError> {
        ptf_regression::fit_ptf(self, options)
    }

    /// Structural triangle diagnostics (observed/missing counts, monotonicity, zero latest).
    pub fn diagnostics(&self) -> TriangleDiagnostics {
        triangle_diagnostics::analyze(self)
    }

    /// Extract the latest-observed cumulative anti-diagonal for a standard square view.
    pub fn latest_diagonal(&self) -> Vec<f64> {
        latest_diagonal(self)
    }
}
