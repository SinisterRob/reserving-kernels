//! Ergonomic reserving and preprocessing methods on [`Triangle`].

use crate::deterministic::benktander::BenktanderProjection;
use crate::deterministic::bf::{BornhuetterFergusonProjection, bf_reserves, bf_ultimates};
use crate::deterministic::brosius::Brosius;
use crate::deterministic::cape_cod::CapeCodProjection;
use crate::deterministic::chain_ladder::{
    ChainLadderProjection, latest_observed_by_origin_observed_counts, project_ultimates, reserves,
};
use crate::deterministic::generalized_cape_cod::{
    GeneralizedCapeCodEngine, GeneralizedCapeCodProjection,
};
use crate::deterministic::incremental_additive::{
    self, IncrementalAdditiveOptions, IncrementalAdditiveProjection,
};
use crate::deterministic::ldf::{
    DevelopmentFactors, LdfSelectionMethod, cdf_from_ldf, volume_weighted_ldfs_observed_counts,
};
use crate::deterministic::murphy::{self, MurphyOptions, MurphyResult};
use crate::error::ReservingError;
use crate::excess::excess_layers::LayerSpec;
use crate::preprocessing::apriori::APriori;
use crate::preprocessing::exhibit::{ExhibitBundle, build_exhibit_bundle_with_policy};
use crate::preprocessing::large_loss;
use crate::preprocessing::ragged::{
    ex_hi_lo_observed_counts, geometric_average_observed_counts, median_observed_counts,
    simple_average_observed_counts, volume_weighted_last_n_observed_counts,
};
use crate::preprocessing::trend;
use crate::stochastic::bayesian_reserving::{
    BayesianOdpOptions, BayesianOdpResult, bayesian_odp_laplace,
};
use crate::stochastic::bootstrap_odp::{OdpBootstrapOptions, OdpFit, fit_odp};
use crate::stochastic::clark_mle::{self, ClarkMleResult, ClarkOptions};
use crate::stochastic::glm_reserving::{self, GlmOptions, GlmReservingResult};
use crate::stochastic::hertig::{self, HertigOptions, HertigResult};
use crate::stochastic::kalman_reserving::{self, KalmanReservingOptions, KalmanReservingResult};
use crate::stochastic::mack::{Mack, MackTailSpec};
use crate::stochastic::mack_bf::{self, MackBfOptions, MackBfResult};
use crate::stochastic::merz_wuthrich::MerzWuthrichResult;
use crate::stochastic::paid_incurred_chain::{self, PaidIncurredChainResult, PicOptions};
use crate::stochastic::ptf_regression::{self, PtfOptions, PtfResult};
use crate::types::Triangle;
use crate::validate::{
    MonotonicityPolicy, validate_development_factor_slices_with_policy, validate_finite_slice,
    validate_nonnegative_finite_slice, validate_observed_count_inputs_with_policy,
    validate_positive_finite_slice, validate_premium,
};

use super::builders::{BrosiusBuilder, MackBuilder, MerzWuthrichBuilder, OdpBootstrapBuilder};
use super::diagnostics::{BacktestBuilder, TriangleDiagnosticsFacade};

impl Triangle {
    /// Latest observed cumulative value of each origin row (the last cell of
    /// each row's observed prefix, per [`Self::observed_counts`]).
    ///
    /// For a standard square triangle this is the anti-diagonal; for ragged or
    /// rectangular triangles it is each row's own latest cell. Rows that
    /// cannot be read are `NaN` (never a silent zero).
    pub fn latest_diagonal(&self) -> Vec<f64> {
        let mut latest = vec![f64::NAN; self.n_origins()];
        let mut latest_dev = vec![0usize; self.n_origins()];
        if latest_observed_by_origin_observed_counts(
            self.data(),
            self.n_origins(),
            self.n_devs(),
            self.observed_counts(),
            &mut latest,
            &mut latest_dev,
        )
        .is_err()
        {
            latest.fill(f64::NAN);
        }
        latest
    }

    /// Convert this cumulative triangle to an incremental [`Triangle`], preserving
    /// shape (`n_origins × n_devs`), ragged observed counts, and monotonicity policy.
    ///
    /// The result is an **incremental container**, not a cumulative triangle:
    /// cells may be negative (salvage, case releases), so it does not satisfy
    /// the cumulative non-negativity contract. Do not pass it to the
    /// cumulative reserving methods (they reject negative cells), and do not
    /// round-trip it through serde (deserialization validates cumulative
    /// data). Rebuild a cumulative triangle with
    /// [`Triangle::from_incremental_rows`].
    pub fn to_incremental(&self) -> Self {
        let n_origins = self.n_origins();
        let n_devs = self.n_devs();
        let total = n_origins.checked_mul(n_devs).unwrap_or(0);
        let mut data = vec![f64::NAN; total];
        let counts = self.observed_counts();
        let src = self.data();
        for (i, &raw_count) in counts.iter().enumerate().take(n_origins) {
            let row_start = i * n_devs;
            let count = raw_count.min(n_devs);
            for j in 0..count {
                let curr = src.get(row_start + j).copied().unwrap_or(f64::NAN);
                let val = if j == 0 {
                    curr
                } else {
                    let prev = src.get(row_start + j - 1).copied().unwrap_or(f64::NAN);
                    curr - prev
                };
                if let Some(slot) = data.get_mut(row_start + j) {
                    *slot = val;
                }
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
    ///
    /// Every observed cell (per [`Self::observed_counts`]) is transformed, so
    /// ragged, rectangular, and fully observed square triangles keep their
    /// shape and observed counts.
    pub fn cap(&self, cap: f64) -> Result<Self, ReservingError> {
        let op = large_loss::cap_op(cap)?;
        large_loss::map_observed_cells(self, |_, value| Ok(op(value)))
    }

    /// Keep only the portion of each observed cell above `attachment` (cellwise per-claim semantics).
    pub fn excess(&self, attachment: f64) -> Result<Self, ReservingError> {
        let op = large_loss::excess_op(attachment)?;
        large_loss::map_observed_cells(self, |_, value| Ok(op(value)))
    }

    /// Keep only the layer portion defined by `spec` (`min(max(x - attachment, 0), limit)`).
    pub fn layer(&self, spec: LayerSpec) -> Result<Self, ReservingError> {
        let op = large_loss::layer_op(spec.attachment, spec.limit)?;
        large_loss::map_observed_cells(self, |_, value| Ok(op(value)))
    }

    /// Detrend each origin row by dividing through `origin_factors`.
    pub fn detrend(&self, origin_factors: &[f64]) -> Result<Self, ReservingError> {
        trend::validate_origin_factors(self.n_origins(), origin_factors)?;
        large_loss::map_observed_cells(self, |origin, value| {
            Ok(value / origin_factors.get(origin).copied().unwrap_or(f64::NAN))
        })
    }

    /// Retrend each origin row by multiplying through `origin_factors`.
    pub fn retrend(&self, origin_factors: &[f64]) -> Result<Self, ReservingError> {
        trend::validate_origin_factors(self.n_origins(), origin_factors)?;
        large_loss::map_observed_cells(self, |origin, value| {
            Ok(value * origin_factors.get(origin).copied().unwrap_or(f64::NAN))
        })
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
        crate::validate::validate_cdfs(&cdfs, "CDF")?;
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

        let total_latest: f64 = latest.iter().sum();
        let total_ultimate: f64 = ultimates.iter().sum();
        let total_reserve: f64 = reserve_values.iter().sum();
        if !total_latest.is_finite() || !total_ultimate.is_finite() || !total_reserve.is_finite() {
            return Err(ReservingError::NotFinite);
        }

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

    /// Shorthand alias for [`Self::bornhuetter_ferguson`].
    #[inline]
    pub fn bf(
        &self,
        factors: &DevelopmentFactors,
        apriori: APriori<'_>,
    ) -> Result<BornhuetterFergusonProjection, ReservingError> {
        self.bornhuetter_ferguson(factors, apriori)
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
        if !elr.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        let expected_ultimate: Vec<f64> = premium.iter().map(|&p| p * elr).collect();

        let mut reserve_values = vec![0.0; self.n_origins()];
        bf_reserves(
            &expected_ultimate,
            &reported_percentage,
            &mut reserve_values,
        )?;

        let mut ultimates = vec![0.0; self.n_origins()];
        bf_ultimates(&latest, &reserve_values, &mut ultimates)?;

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
        GeneralizedCapeCodEngine::project(&self.staircase_view()?, factors, premium, decay)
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
        MackBuilder::new(self, MackTailSpec::fixed(1.0), self.monotonicity())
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
        MerzWuthrichBuilder::new(self, self.monotonicity())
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
        BrosiusBuilder::new(self, 1.0, self.monotonicity())
    }

    /// Fit the Over-Dispersed Poisson GLM (`fit_odp`) with `tail = 1.0` and `self.monotonicity()`.
    pub fn fit_odp(&self) -> Result<OdpFit, ReservingError> {
        fit_odp(&self.staircase_view()?, 1.0, self.monotonicity())
    }

    /// Configure and run an ODP residual bootstrap simulation via [`OdpBootstrapBuilder`].
    #[inline]
    pub fn bootstrap_odp(&self) -> OdpBootstrapBuilder<'_> {
        let options = OdpBootstrapOptions {
            monotonicity_policy: self.monotonicity(),
            ..OdpBootstrapOptions::default()
        };
        OdpBootstrapBuilder::new(self, 1.0, options)
    }

    /// Build a complete JSON-serializable reserving exhibit bundle under this
    /// triangle's [`MonotonicityPolicy`].
    pub fn exhibit(
        &self,
        premium: Option<&[f64]>,
        expected_ultimate: Option<&[f64]>,
        tail: f64,
    ) -> Result<ExhibitBundle, ReservingError> {
        build_exhibit_bundle_with_policy(
            &self.staircase_view()?,
            premium,
            expected_ultimate,
            tail,
            self.monotonicity(),
        )
    }

    /// Fit a GLM to a square triangle with observed row lengths `n, n-1, …, 1`.
    pub fn glm(&self, options: &GlmOptions) -> Result<GlmReservingResult, ReservingError> {
        glm_reserving::fit_glm(&self.staircase_view()?, options)
    }

    /// Fit Clark (2003) LDF parametric growth-curve MLE.
    pub fn clark_ldf(&self, options: &ClarkOptions) -> Result<ClarkMleResult, ReservingError> {
        clark_mle::fit_clark_ldf(&self.staircase_view()?, options)
    }

    /// Fit Clark (2003) Cape Cod parametric growth-curve MLE.
    pub fn clark_cape_cod(
        &self,
        premium: &[f64],
        options: &ClarkOptions,
    ) -> Result<ClarkMleResult, ReservingError> {
        clark_mle::fit_clark_cape_cod(&self.staircase_view()?, premium, options)
    }

    /// Fit Barnett & Zehnwirth (2000) Probabilistic Trend Family log-linear regression.
    pub fn ptf(&self, options: &PtfOptions) -> Result<PtfResult, ReservingError> {
        ptf_regression::fit_ptf(&self.staircase_view()?, options)
    }

    /// Run Murphy (1994) least-squares regression reserving with default options.
    pub fn murphy(&self) -> Result<MurphyResult, ReservingError> {
        self.murphy_with(MurphyOptions::default())
    }

    /// Run Murphy (1994) least-squares regression reserving with explicit [`MurphyOptions`].
    pub fn murphy_with(&self, options: MurphyOptions) -> Result<MurphyResult, ReservingError> {
        murphy::analyze(&self.staircase_view()?, options)
    }

    /// Run Hertig (1985) lognormal chain-ladder reserving with default options.
    pub fn hertig(&self) -> Result<HertigResult, ReservingError> {
        self.hertig_with(HertigOptions::default())
    }

    /// Run Hertig (1985) lognormal chain-ladder reserving with explicit [`HertigOptions`].
    pub fn hertig_with(&self, options: HertigOptions) -> Result<HertigResult, ReservingError> {
        hertig::analyze(&self.staircase_view()?, options)
    }

    /// Run De Jong & Zehnwirth (1983) Kalman state-space reserving with default options.
    pub fn kalman(&self) -> Result<KalmanReservingResult, ReservingError> {
        self.kalman_with(KalmanReservingOptions::default())
    }

    /// Run De Jong & Zehnwirth (1983) Kalman state-space reserving with explicit [`KalmanReservingOptions`].
    pub fn kalman_with(
        &self,
        options: KalmanReservingOptions,
    ) -> Result<KalmanReservingResult, ReservingError> {
        kalman_reserving::analyze(&self.staircase_view()?, options)
    }

    /// Run Incremental Additive reserving using `exposures` and default options.
    pub fn incremental_additive(
        &self,
        exposures: &[f64],
    ) -> Result<IncrementalAdditiveProjection, ReservingError> {
        let options = IncrementalAdditiveOptions {
            policy: self.monotonicity(),
            ..IncrementalAdditiveOptions::default()
        };
        self.incremental_additive_with(exposures, &options)
    }

    /// Run Incremental Additive reserving with explicit [`IncrementalAdditiveOptions`].
    pub fn incremental_additive_with(
        &self,
        exposures: &[f64],
        options: &IncrementalAdditiveOptions,
    ) -> Result<IncrementalAdditiveProjection, ReservingError> {
        incremental_additive::project_incremental_additive(
            &self.staircase_view()?,
            exposures,
            options,
        )
    }

    /// Run Mack (2008) stochastic Bornhuetter–Ferguson using the triangle's
    /// monotonicity policy and otherwise default [`MackBfOptions`].
    pub fn mack_bf(
        &self,
        apriori: APriori<'_>,
        prior_se: &[f64],
    ) -> Result<MackBfResult, ReservingError> {
        self.mack_bf_with(
            apriori,
            prior_se,
            MackBfOptions::default().with_policy(self.monotonicity()),
        )
    }

    /// Run Mack (2008) stochastic Bornhuetter–Ferguson with explicit [`MackBfOptions`].
    pub fn mack_bf_with(
        &self,
        apriori: APriori<'_>,
        prior_se: &[f64],
        options: MackBfOptions,
    ) -> Result<MackBfResult, ReservingError> {
        let prior_ultimate = apriori.resolve(self.n_origins())?;
        mack_bf::analyze_from_triangle(&self.staircase_view()?, &prior_ultimate, prior_se, options)
    }

    /// Fit Bayesian ODP to a square staircase using default [`BayesianOdpOptions`].
    pub fn bayesian_odp(&self) -> Result<BayesianOdpResult, ReservingError> {
        self.bayesian_odp_with(&BayesianOdpOptions::default())
    }

    /// Fit Bayesian ODP to a square staircase using explicit [`BayesianOdpOptions`].
    pub fn bayesian_odp_with(
        &self,
        options: &BayesianOdpOptions,
    ) -> Result<BayesianOdpResult, ReservingError> {
        bayesian_odp_laplace(&self.staircase_view()?, options)
    }

    /// Run Merz & Wüthrich (2010) Paid–Incurred Chain (PIC) model with default [`PicOptions`].
    pub fn paid_incurred_chain(
        &self,
        incurred: &Triangle,
    ) -> Result<PaidIncurredChainResult, ReservingError> {
        self.paid_incurred_chain_with(incurred, &PicOptions::default())
    }

    /// Run Merz & Wüthrich (2010) Paid–Incurred Chain (PIC) model with explicit [`PicOptions`].
    pub fn paid_incurred_chain_with(
        &self,
        incurred: &Triangle,
        options: &PicOptions,
    ) -> Result<PaidIncurredChainResult, ReservingError> {
        paid_incurred_chain::analyze(
            &self.staircase_view()?,
            &incurred.staircase_view()?,
            options,
        )
    }

    /// Access triangle-level diagnostics (health, Mack Appendix G/H tests,
    /// link-ratio LOO fragility, actual-vs-expected residuals, calendar effects,
    /// Cape Cod stability, and paid/incurred reconciliation).
    #[inline]
    pub fn diagnostics(&self) -> TriangleDiagnosticsFacade<'_> {
        TriangleDiagnosticsFacade::new(self)
    }

    /// Configure and run holdout backtesting and composite selector ranking via [`BacktestBuilder`].
    #[inline]
    pub fn backtest(&self) -> BacktestBuilder<'_> {
        BacktestBuilder::new(self)
    }
}
