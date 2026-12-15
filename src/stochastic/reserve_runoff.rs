//! One-year re-reserving simulation and lifetime reserve-risk comparison.
//!
//! Implements the one-year re-reserving and lifetime reserve-risk simulation
//! framework of:
//!
//! * P. D. England, R. J. Verrall & M. V. Wüthrich (2019), *"On the Lifetime
//!   and One-Year Views of Reserve Risk, with Application to IFRS 17 and
//!   Solvency II Risk Margins"*, *Insurance: Mathematics and Economics*,
//!   Vol. 85, pp. 74–88, §§3–4.
//!
//! ## Accounting Identity
//!
//! For an observed `n × n` cumulative claims triangle at valuation time `t`,
//! let `R_t` be the opening reserve across the observed origin-period cohort
//! `i = 0, ..., n - 1`. Over the next accounting year `t -> t + 1`:
//!
//! 1. Simulate the next calendar diagonal `C_{i, n - i}^*` (`i = 1, ..., n - 1`),
//!    giving next-year payments `P_{i, t+1} = C_{i, n - i}^* - C_{i, n - 1 - i}`
//!    (with `P_{0, t+1} = 0`).
//! 2. Keep the observed triangle cells fixed, append the simulated diagonal,
//!    and re-estimate the closing reserve `R_{i, t+1}` on the **same
//!    origin-period cohort**.
//! 3. Record one-year adverse development (positive = adverse, i.e., `-CDR`):
//!
//!    `L_{i, t+1} = P_{i, t+1} + R_{i, t+1} - R_{i, t}`,
//!    `L_{t+1}    = P_{t+1}    + R_{t+1}    - R_t`.
//!
//! Note the sign convention: positive `L_{t+1}` represents adverse development
//! (a reserve strengthening / loss to surplus), so right-tail risk measures
//! (`VaR_p(L_{t+1})`, `TVaR_p(L_{t+1})`) directly measure one-year adverse
//! reserve-risk capital.
//!
//! Payment fields measure incremental development on the input basis. A
//! cumulative paid triangle is required to interpret those increments as cash.
//!
//! ## Reusable Roll-Forward Architecture
//!
//! [`ChainLadderRollForward`] encapsulates the fixed-history closing-valuation
//! step (`O(n)` per scenario) and is shared across:
//!
//! * [`mack_one_year_runoff`] / [`mack_one_year_runoff_with_options`] — Mack
//!   bootstrap re-reserving (England, Verrall & Wüthrich 2019, §3.2).
//! * [`odp_one_year_runoff`] — Over-Dispersed Poisson (ODP) bootstrap
//!   re-reserving reusing the existing [`crate::stochastic::bootstrap_odp`] engine.
//!
//! The same closing-valuation interface accepts a scenario-level closing tail
//! factor, preparing it for stochastic tail re-estimation (Boumezoued et al.
//! 2011) and multi-line correlated run-off.

use crate::capital::reserve_distribution::{
    ReserveDistributionSummary, summarize_with_scratch, tvar_coherent, var_least,
};
use crate::error::ReservingError;
use crate::preprocessing::triangle::latest_diagonal;
use crate::stochastic::bootstrap_odp::{
    BootstrapFailureTracker, DeterministicRng, FastIndexSampler, OdpBootstrapOptions,
    OdpBootstrapScratch, OdpNumerics, ProcessDistribution, build_adjusted_residual_pool_with,
    fit_odp_with_numerics, prepend_signed_link, refit_pseudo_ldfs_from_pool,
    sample_positive_process, sample_process_increment_fast, try_sample_buffer, try_sample_buffers,
    validate_bootstrap_iterations,
};
use crate::stochastic::mack;
use crate::types::TriangleView;
use crate::validate::{MonotonicityPolicy, validate_tail, validate_triangle};

// ===========================================================================
// Reusable Closing-Valuation Roll-Forward Engine
// ===========================================================================

/// Per-scenario closing-valuation output on the observed origin-period cohort.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RollForwardStep {
    /// Next-year payments `P_{i, t+1}` by origin (length `n_origins`).
    pub origin_payments: Vec<f64>,
    /// Closing reserves `R_{i, t+1}` by origin (length `n_origins`).
    pub origin_closing_reserves: Vec<f64>,
    /// One-year adverse development `L_{i, t+1} = P_{i, t+1} + R_{i, t+1} - R_{i, t}` by origin.
    pub origin_adverse_development: Vec<f64>,
    /// Aggregate next-year payments `P_{t+1}`.
    pub total_payments: f64,
    /// Aggregate closing reserve `R_{t+1}`.
    pub total_closing_reserve: f64,
    /// Aggregate one-year adverse development `L_{t+1} = P_{t+1} + R_{t+1} - R_t`.
    pub total_adverse_development: f64,
}

/// Precomputed fixed-history state for `O(n)` chain-ladder closing valuations.
///
/// The observed cells of the opening triangle remain immutable; each call to
/// [`Self::evaluate`] appends a simulated next calendar diagonal `C_{i, n - i}^*` (`i = 1..n`) to the fixed observed
/// column sums, refits volume-weighted chain-ladder LDFs, and computes
/// `P_{t+1}`, `R_{t+1}`, and `L_{t+1}` on the same origin-period cohort.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainLadderRollForward {
    n_origins: usize,
    opening_tail: f64,
    obs_diag: Vec<f64>,
    obs_den: Vec<f64>,
    obs_num: Vec<f64>,
    opening_origin_reserves: Vec<f64>,
    opening_total_reserve: f64,
}

impl ChainLadderRollForward {
    /// Precompute observed column sums and opening reserves from `triangle`.
    ///
    /// Requires a complete square upper triangle of finite, non-negative cumulative
    /// observations. Cumulative amounts may decrease within a row.
    pub fn from_triangle(
        triangle: &TriangleView<'_>,
        opening_tail: f64,
        opening_origin_reserves: Vec<f64>,
    ) -> Result<Self, ReservingError> {
        validate_tail(opening_tail)?;
        let n = triangle.n_origins;
        if n < 2
            || n != triangle.n_devs
            || n.checked_mul(triangle.n_devs) != Some(triangle.data.len())
            || opening_origin_reserves.len() != n
        {
            return Err(ReservingError::ShapeMismatch);
        }
        validate_triangle(triangle)?;
        let opening_total_reserve: f64 = opening_origin_reserves.iter().sum();
        if !opening_total_reserve.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        let m = n - 1;
        let mut obs_den = vec![0.0; m];
        let mut obs_num = vec![0.0; m];
        for i in 0..m {
            let row = &triangle.data[i * n..i * n + (n - i)];
            for k in 0..(m - i) {
                obs_den[k] += row[k];
                obs_num[k] += row[k + 1];
            }
        }
        if obs_den.iter().chain(&obs_num).any(|v| !v.is_finite()) {
            return Err(ReservingError::NotFinite);
        }
        let obs_diag = latest_diagonal(triangle);

        Ok(Self {
            n_origins: n,
            opening_tail,
            obs_diag,
            obs_den,
            obs_num,
            opening_origin_reserves,
            opening_total_reserve,
        })
    }

    /// Number of origin periods in the cohort.
    #[inline]
    pub const fn n_origins(&self) -> usize {
        self.n_origins
    }

    /// Opening tail factor `f_tail >= 1.0`.
    #[inline]
    pub const fn opening_tail(&self) -> f64 {
        self.opening_tail
    }

    /// Observed latest diagonal `C_{i, n - 1 - i}` by origin.
    #[inline]
    pub fn obs_diag(&self) -> &[f64] {
        &self.obs_diag
    }

    /// Opening reserves `R_{i, t}` by origin.
    #[inline]
    pub fn opening_origin_reserves(&self) -> &[f64] {
        &self.opening_origin_reserves
    }

    /// Aggregate opening reserve `R_t`.
    #[inline]
    pub const fn opening_total_reserve(&self) -> f64 {
        self.opening_total_reserve
    }

    /// Evaluate a single simulated next calendar diagonal, returning
    /// [`RollForwardStep`] if all refitted LDFs and reserves are finite and valid.
    pub fn evaluate(
        &self,
        next_cum_diag: &[f64],
        closing_tail: f64,
    ) -> Result<RollForwardStep, ReservingError> {
        validate_tail(closing_tail)?;
        if next_cum_diag.len() != self.n_origins {
            return Err(ReservingError::ShapeMismatch);
        }
        let n = self.n_origins;
        let m = n - 1;
        let mut ext_ldfs = vec![1.0; m];
        let mut ext_cdfs = vec![closing_tail; n];
        let mut origin_payments = vec![0.0; n];
        let mut origin_closing_reserves = vec![0.0; n];
        let mut origin_adverse_development = vec![0.0; n];

        let Some((total_payments, total_closing_reserve, total_adverse_development)) = self
            .evaluate_into(
                next_cum_diag,
                closing_tail,
                &mut ext_ldfs,
                &mut ext_cdfs,
                &mut origin_payments,
                &mut origin_closing_reserves,
                &mut origin_adverse_development,
            )
        else {
            return Err(ReservingError::NotFinite);
        };

        Ok(RollForwardStep {
            origin_payments,
            origin_closing_reserves,
            origin_adverse_development,
            total_payments,
            total_closing_reserve,
            total_adverse_development,
        })
    }

    /// Zero-allocation hot-path closing valuation.
    ///
    /// `next_cum_diag[i]` holds the simulated cumulative value `C_{i, n - i}^*`
    /// for `i = 1..n` (entry `0` is unused because origin `0` is already at
    /// development age `n - 1`). Returns `Some((P_{t+1}, R_{t+1}, L_{t+1}))`
    /// when all closing LDFs and reserves are finite and well-defined.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate_into(
        &self,
        next_cum_diag: &[f64],
        closing_tail: f64,
        ext_ldfs: &mut [f64],
        ext_cdfs: &mut [f64],
        origin_payments: &mut [f64],
        origin_closing_reserves: &mut [f64],
        origin_adverse_development: &mut [f64],
    ) -> Option<(f64, f64, f64)> {
        let n = self.n_origins;
        let m = n - 1;

        // 1. Update volume-weighted LDFs by appending the single new pair
        //    (i = n - 1 - k, j = k -> k + 1) to each link k = 0..m.
        for k in 0..m {
            let i = m - k;
            let c_prev = self.obs_diag[i];
            let c_next = next_cum_diag[i];
            let den = self.obs_den[k] + c_prev;
            let num = self.obs_num[k] + c_next;
            if !den.is_finite() || den <= 0.0 || !num.is_finite() || num <= 0.0 {
                return None;
            }
            let factor = num / den;
            if !factor.is_finite() || factor <= 0.0 {
                return None;
            }
            ext_ldfs[k] = factor;
        }

        // 2. Compound closing CDFs right-to-left with the scenario closing tail.
        ext_cdfs[m] = closing_tail;
        for k in (0..m).rev() {
            ext_cdfs[k] = ext_ldfs[k] * ext_cdfs[k + 1];
        }

        // 3. Evaluate payments, closing reserves, and adverse development on
        //    the exact same origin-period cohort i = 0..n.
        let r1_origin0 = self.obs_diag[0] * (closing_tail - 1.0);
        let l_origin0 = r1_origin0 - self.opening_origin_reserves[0];
        if !r1_origin0.is_finite() || !l_origin0.is_finite() {
            return None;
        }
        origin_payments[0] = 0.0;
        origin_closing_reserves[0] = r1_origin0;
        origin_adverse_development[0] = l_origin0;

        let mut total_payments = 0.0;
        let mut total_closing_reserve = r1_origin0;

        for i in 1..n {
            let c_prev = self.obs_diag[i];
            let c_next = next_cum_diag[i];
            let j_next = n - i;
            let p_i = c_next - c_prev;
            let r1_i = c_next * (ext_cdfs[j_next] - 1.0);
            let l_i = p_i + r1_i - self.opening_origin_reserves[i];
            if !p_i.is_finite() || !r1_i.is_finite() || !l_i.is_finite() {
                return None;
            }
            origin_payments[i] = p_i;
            origin_closing_reserves[i] = r1_i;
            origin_adverse_development[i] = l_i;
            total_payments += p_i;
            total_closing_reserve += r1_i;
        }

        let total_adverse_development =
            total_payments + total_closing_reserve - self.opening_total_reserve;
        if !total_payments.is_finite()
            || !total_closing_reserve.is_finite()
            || !total_adverse_development.is_finite()
        {
            return None;
        }

        Some((
            total_payments,
            total_closing_reserve,
            total_adverse_development,
        ))
    }
}

// ===========================================================================
// Configuration & Result Types
// ===========================================================================

/// Innovation distribution for the Mack one-year re-reserving simulation
/// (England, Verrall & Wüthrich 2019, §3.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum MackInnovation {
    /// Non-parametric Mack bootstrap: resample leverage-adjusted standardized
    /// Mack link-ratio residuals `r_{i,j} / sqrt(1 - h_{i,j})`.
    #[default]
    BootstrapResiduals,
    /// Parametric Mack simulation: draw standard normal `N(0, 1)` innovations
    /// matching Mack's (1993) and Merz & Wüthrich's (2008) exact first two moments.
    Normal,
}

/// Configuration for [`mack_one_year_runoff_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MackRunoffOptions {
    /// Number of Monte Carlo scenarios, from 1 through
    /// [`crate::stochastic::bootstrap_odp::MAX_BOOTSTRAP_ITERATIONS`].
    pub scenarios: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Innovation source for parameter and process uncertainty.
    pub innovation: MackInnovation,
    /// Whether to center the adjusted Mack residual pool to zero mean before
    /// resampling (ignored when `innovation == MackInnovation::Normal`).
    pub center_residuals: bool,
    /// Monotonicity policy for triangle validation.
    pub monotonicity_policy: MonotonicityPolicy,
    /// Maximum tolerated fraction of failed scenarios (default `0.01`).
    /// Failed scenarios are dropped (truncating the simulated tails); above
    /// this fraction the run errors instead. See [`OdpNumerics::max_failed_fraction`].
    pub max_failed_fraction: f64,
}

impl Default for MackRunoffOptions {
    fn default() -> Self {
        Self::new(10_000, 42_069)
    }
}

impl MackRunoffOptions {
    /// Create Mack one-year re-reserving options with non-parametric leverage-adjusted
    /// bootstrap residuals, centered residual pool, and Mack's default
    /// [`MonotonicityPolicy::AllowNegativeIncrements`].
    pub const fn new(scenarios: usize, seed: u64) -> Self {
        Self {
            scenarios,
            seed,
            innovation: MackInnovation::BootstrapResiduals,
            center_residuals: true,
            monotonicity_policy: MonotonicityPolicy::AllowNegativeIncrements,
            max_failed_fraction: 0.01,
        }
    }

    /// Set the maximum tolerated fraction of failed scenarios.
    pub const fn with_max_failed_fraction(mut self, fraction: f64) -> Self {
        self.max_failed_fraction = fraction;
        self
    }

    /// Set the number of Monte Carlo scenarios.
    pub const fn with_scenarios(mut self, scenarios: usize) -> Self {
        self.scenarios = scenarios;
        self
    }

    /// Set the deterministic PRNG seed.
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the Mack innovation distribution (`BootstrapResiduals` or `Normal`).
    pub const fn with_innovation(mut self, innovation: MackInnovation) -> Self {
        self.innovation = innovation;
        self
    }

    /// Enable or disable zero-mean centering of the adjusted Mack residual pool.
    pub const fn with_centered_residuals(mut self, center: bool) -> Self {
        self.center_residuals = center;
        self
    }

    /// Set the triangle monotonicity policy.
    pub const fn with_policy(mut self, policy: MonotonicityPolicy) -> Self {
        self.monotonicity_policy = policy;
        self
    }
}

/// Output of a one-year re-reserving and lifetime reserve-risk simulation.
///
/// Every scenario `s` satisfies the exact accounting identity on the observed
/// origin-period cohort `i = 0..n`:
///
/// * Per origin: `origin_adverse_development[i][s] == next_year_origin_payments[i][s] + closing_origin_reserves[i][s] - opening_origin_reserves[i]`
/// * Aggregate:  `total_adverse_development[s]     == next_year_total_payments[s]     + closing_total_reserves[s]     - opening_total_reserve`
///
/// Positive values of `adverse_development` denote adverse development (`-CDR`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct OneYearRunoffResult {
    /// Opening total reserve `R_t` across all origins.
    pub opening_total_reserve: f64,
    /// Opening reserve `R_{i, t}` per origin (length `n_origins`).
    pub opening_origin_reserves: Vec<f64>,
    /// Simulated aggregate next-year payments `P_{t+1}` by scenario.
    pub next_year_total_payments: Vec<f64>,
    /// Simulated next-year payments `P_{i, t+1}` by `[origin][scenario]`.
    pub next_year_origin_payments: Vec<Vec<f64>>,
    /// Simulated aggregate closing reserves `R_{t+1}` by scenario.
    pub closing_total_reserves: Vec<f64>,
    /// Simulated closing reserves `R_{i, t+1}` by `[origin][scenario]`.
    pub closing_origin_reserves: Vec<Vec<f64>>,
    /// Simulated aggregate one-year adverse development `L_{t+1} = P_{t+1} + R_{t+1} - R_t`
    /// by scenario (positive = adverse).
    pub total_adverse_development: Vec<f64>,
    /// Simulated one-year adverse development `L_{i, t+1}` by `[origin][scenario]`.
    pub origin_adverse_development: Vec<Vec<f64>>,
    /// Simulated aggregate lifetime reserves `R_life` on the same scenario paths.
    pub lifetime_total_reserves: Vec<f64>,
    /// Empirical summary of aggregate one-year adverse development `L_{t+1}`.
    pub adverse_development_summary: ReserveDistributionSummary,
    /// Empirical summary of one-year adverse development `L_{i, t+1}` per origin.
    pub origin_adverse_development_summaries: Vec<ReserveDistributionSummary>,
    /// Empirical summary of aggregate lifetime reserves `R_life`.
    pub lifetime_reserve_summary: ReserveDistributionSummary,
    /// Empirical summary of aggregate next-year payments `P_{t+1}`.
    pub payments_summary: ReserveDistributionSummary,
    /// Empirical summary of aggregate closing reserves `R_{t+1}`.
    pub closing_reserve_summary: ReserveDistributionSummary,
    /// Count of skipped scenarios due to degenerate / non-positive pseudo-fits.
    pub failed_iterations: usize,
}

impl OneYearRunoffResult {
    /// Borrow simulated aggregate one-year adverse development `L_{t+1}` as a [`crate::capital::reserve_distribution::ReserveDistribution`].
    #[inline]
    pub fn adverse_development_distribution(
        &self,
    ) -> crate::capital::reserve_distribution::ReserveDistribution<'_> {
        crate::capital::reserve_distribution::ReserveDistribution::new(
            &self.total_adverse_development,
        )
    }

    /// Borrow simulated aggregate lifetime reserves `R_life`.
    #[inline]
    pub fn lifetime_reserve_distribution(
        &self,
    ) -> crate::capital::reserve_distribution::ReserveDistribution<'_> {
        crate::capital::reserve_distribution::ReserveDistribution::new(
            &self.lifetime_total_reserves,
        )
    }

    /// Borrow simulated aggregate next-year payments `P_{t+1}`.
    #[inline]
    pub fn next_year_payments_distribution(
        &self,
    ) -> crate::capital::reserve_distribution::ReserveDistribution<'_> {
        crate::capital::reserve_distribution::ReserveDistribution::new(
            &self.next_year_total_payments,
        )
    }

    /// Borrow simulated aggregate closing reserves `R_{t+1}`.
    #[inline]
    pub fn closing_reserve_distribution(
        &self,
    ) -> crate::capital::reserve_distribution::ReserveDistribution<'_> {
        crate::capital::reserve_distribution::ReserveDistribution::new(&self.closing_total_reserves)
    }

    /// Empirical Value at Risk `VaR_p(L_{t+1})` (least quantile, CAS Monograph 15
    /// Algorithm 3.4.2) of aggregate one-year adverse development.
    pub fn var_adverse_development(&self, p: f64) -> Result<f64, ReservingError> {
        var_least(&self.total_adverse_development, p)
    }

    /// Coherent Tail Value at Risk `TVaR_p(L_{t+1})` (exact integral, CAS
    /// Monograph 15 Algorithm 3.4.3) of aggregate one-year adverse development.
    pub fn tvar_adverse_development(&self, p: f64) -> Result<f64, ReservingError> {
        tvar_coherent(&self.total_adverse_development, p)
    }

    /// Simulated one-year emergence ratio: `SD(L_{t+1}) / SD(R_life)`.
    pub fn emergence_ratio(&self) -> f64 {
        let life_sd = self.lifetime_reserve_summary.std_dev;
        if life_sd > 0.0 {
            self.adverse_development_summary.std_dev / life_sd
        } else {
            0.0
        }
    }
}

impl std::fmt::Display for OneYearRunoffResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let cv_1yr = if self.opening_total_reserve > 0.0 {
            self.adverse_development_summary.std_dev / self.opening_total_reserve * 100.0
        } else {
            0.0
        };
        let cv_life = if self.opening_total_reserve > 0.0 {
            self.lifetime_reserve_summary.std_dev / self.opening_total_reserve * 100.0
        } else {
            0.0
        };
        write!(
            f,
            "OneYearRunoff(opening_R={:.2}, 1yr_sd={:.2} [{:.2}%], life_sd={:.2} [{:.2}%], emergence={:.1}%)",
            self.opening_total_reserve,
            self.adverse_development_summary.std_dev,
            cv_1yr,
            self.lifetime_reserve_summary.std_dev,
            cv_life,
            self.emergence_ratio() * 100.0,
        )
    }
}

// ===========================================================================
// Mack One-Year Re-Reserving Simulation (England, Verrall & Wüthrich 2019)
// ===========================================================================

/// Build the leverage-adjusted Mack link-ratio residual pool for non-saturated
/// observed links (`j = 0..n - 2`, where `n_j >= 2` and `1 - h_{i,j} > 1e-10`).
fn build_mack_residual_pool(
    triangle: &TriangleView<'_>,
    ldf: &[f64],
    sigma_sq: &[f64],
    obs_den: &[f64],
    center: bool,
) -> Vec<f64> {
    let n = triangle.n_origins;
    let m = n.saturating_sub(1);
    let mut pool = Vec::with_capacity(m * m / 2);

    for k in 0..m {
        let nk = m - k;
        if nk < 2 {
            continue;
        }
        let s_k = obs_den[k];
        let sk2 = sigma_sq[k];
        if !(s_k > 0.0) || !(sk2 > 0.0) || !sk2.is_finite() {
            continue;
        }
        let inv_sigma = 1.0 / sk2.sqrt();
        let fk = ldf[k];
        for i in 0..nk {
            let c0 = triangle.get(i, k);
            let c1 = triangle.get(i, k + 1);
            if !(c0 > 0.0) || !c1.is_finite() {
                continue;
            }
            let leverage = c0 / s_k;
            let one_minus_h = 1.0 - leverage;
            if one_minus_h <= 1e-10 {
                continue;
            }
            let r_raw = c0.sqrt() * (c1 / c0 - fk) * inv_sigma;
            let r_adj = r_raw / one_minus_h.sqrt();
            if r_adj.is_finite() {
                pool.push(r_adj);
            }
        }
    }

    if center && !pool.is_empty() {
        let mean = pool.iter().sum::<f64>() / pool.len() as f64;
        for r in &mut pool {
            *r -= mean;
        }
    }

    pool
}

#[inline]
fn draw_mack_innovation(
    innovation: MackInnovation,
    pool: &[f64],
    sampler: Option<&mut FastIndexSampler>,
    rng: &mut DeterministicRng,
) -> f64 {
    match innovation {
        MackInnovation::Normal => rng.next_standard_normal(),
        MackInnovation::BootstrapResiduals => {
            if pool.is_empty() {
                0.0
            } else if let Some(s) = sampler {
                pool[s.next(rng)]
            } else {
                pool[rng.next_index(pool.len())]
            }
        }
    }
}

/// Run the England, Verrall & Wüthrich (2019, §§3–4) Mack bootstrap one-year
/// re-reserving simulation with default options (tail `1.0`, leverage-adjusted
/// centered Mack bootstrap residuals).
///
/// Emits opening reserve `R_t`, next-year payments `P_{t+1}`, closing reserve
/// `R_{t+1}`, one-year adverse development `L_{t+1} = P_{t+1} + R_{t+1} - R_t`,
/// and lifetime reserves `R_life` on the same observed origin-period cohort.
pub fn mack_one_year_runoff(
    triangle: &TriangleView<'_>,
    scenarios: usize,
    seed: u64,
) -> Result<OneYearRunoffResult, ReservingError> {
    mack_one_year_runoff_with_options(triangle, 1.0, MackRunoffOptions::new(scenarios, seed))
}

/// Run the Mack one-year re-reserving simulation with explicit tail factor and
/// [`MackRunoffOptions`].
///
/// Failed scenarios are dropped and counted in
/// [`OneYearRunoffResult::failed_iterations`]; a failed fraction above
/// [`MackRunoffOptions::max_failed_fraction`] returns an error rather than a
/// tail-truncated distribution.
pub fn mack_one_year_runoff_with_options(
    triangle: &TriangleView<'_>,
    tail: f64,
    options: MackRunoffOptions,
) -> Result<OneYearRunoffResult, ReservingError> {
    validate_bootstrap_iterations(options.scenarios)?;
    OdpNumerics {
        max_failed_fraction: options.max_failed_fraction,
        ..OdpNumerics::default()
    }
    .validate()?;
    validate_tail(tail)?;

    let opening_mack = mack::analyze_with_policy(triangle, tail, options.monotonicity_policy)?;
    let n = triangle.n_origins;
    if n < 3 {
        return Err(ReservingError::InvalidParameter(
            "one-year re-reserving requires at least a 3x3 triangle",
        ));
    }
    let m = n - 1;

    let roll_forward =
        ChainLadderRollForward::from_triangle(triangle, tail, opening_mack.reserve.clone())?;

    let pool = match options.innovation {
        MackInnovation::BootstrapResiduals => build_mack_residual_pool(
            triangle,
            &opening_mack.ldf,
            &opening_mack.sigma_sq,
            &roll_forward.obs_den,
            options.center_residuals,
        ),
        MackInnovation::Normal => Vec::new(),
    };
    let mut sampler = if pool.is_empty() {
        None
    } else {
        Some(FastIndexSampler::new(pool.len()))
    };

    // Precompute per-link sqrt(C_{i,k}) weights for fast O(n^2) bootstrap LDF draws
    // and sqrt(sigma_k^2) scales.
    let mut sqrt_c_by_link: Vec<Vec<f64>> = Vec::with_capacity(m);
    for k in 0..m {
        let nk = m - k;
        let mut weights = Vec::with_capacity(nk);
        for i in 0..nk {
            let c0 = triangle.get(i, k);
            weights.push(if c0 > 0.0 && c0.is_finite() {
                c0.sqrt()
            } else {
                0.0
            });
        }
        sqrt_c_by_link.push(weights);
    }
    let sigma: Vec<f64> = opening_mack
        .sigma_sq
        .iter()
        .map(|&s2| if s2 > 0.0 { s2.sqrt() } else { 0.0 })
        .collect();
    let sqrt_obs_diag: Vec<f64> = roll_forward
        .obs_diag
        .iter()
        .map(|&c| if c > 0.0 { c.sqrt() } else { 0.0 })
        .collect();

    let mut rng = DeterministicRng::from_seed(options.seed);
    let mut next_year_total_payments = try_sample_buffer(options.scenarios)?;
    let mut closing_total_reserves = try_sample_buffer(options.scenarios)?;
    let mut total_adverse_development = try_sample_buffer(options.scenarios)?;
    let mut lifetime_total_reserves = try_sample_buffer(options.scenarios)?;
    let mut next_year_origin_payments = try_sample_buffers(n, options.scenarios)?;
    let mut closing_origin_reserves = try_sample_buffers(n, options.scenarios)?;
    let mut origin_adverse_development = try_sample_buffers(n, options.scenarios)?;

    let mut pseudo_ldfs = vec![1.0; m];
    let mut next_cum_diag = vec![0.0; n];
    let mut ext_ldfs = vec![1.0; m];
    let mut ext_cdfs = vec![tail; n];
    let mut step_payments = vec![0.0; n];
    let mut step_closing = vec![0.0; n];
    let mut step_adverse = vec![0.0; n];
    let mut failures = BootstrapFailureTracker::default();

    let r_life_origin0 = roll_forward.obs_diag[0] * (tail - 1.0);

    for trial_idx in 0..options.scenarios {
        // 1. Parameter uncertainty: draw bootstrap pseudo-LDFs f_k^* under Mack's
        //    conditional residual bootstrap (England, Verrall & Wüthrich 2019, §3.2).
        let mut valid_params = true;
        for k in 0..m {
            let s_k = roll_forward.obs_den[k];
            let sk = sigma[k];
            if !(sk > 0.0) || !(s_k > 0.0) {
                pseudo_ldfs[k] = opening_mack.ldf[k];
                continue;
            }
            let mut weighted_z = 0.0;
            for &sqrt_c in &sqrt_c_by_link[k] {
                if sqrt_c > 0.0 {
                    let z =
                        draw_mack_innovation(options.innovation, &pool, sampler.as_mut(), &mut rng);
                    weighted_z += sqrt_c * z;
                }
            }
            let f_star = opening_mack.ldf[k] + (sk / s_k) * weighted_z;
            if !f_star.is_finite() || f_star <= 0.0 {
                valid_params = false;
                break;
            }
            pseudo_ldfs[k] = f_star;
        }
        if !valid_params {
            failures.record(
                trial_idx,
                "Mack bootstrap pseudo-LDF became non-positive or non-finite",
            );
            continue;
        }

        // 2. Process uncertainty on the next calendar diagonal (i + j == n),
        //    conditioning on the actual observed latest diagonal C_{i, n - 1 - i}.
        let mut valid_diag = true;
        for i in 1..n {
            let k = m - i;
            let c_prev = roll_forward.obs_diag[i];
            let eps = if sigma[k] > 0.0 {
                draw_mack_innovation(options.innovation, &pool, sampler.as_mut(), &mut rng)
            } else {
                0.0
            };
            let c_next = c_prev * pseudo_ldfs[k] + sqrt_obs_diag[i] * sigma[k] * eps;
            if !c_next.is_finite() {
                valid_diag = false;
                break;
            }
            next_cum_diag[i] = c_next;
        }
        if !valid_diag {
            failures.record(
                trial_idx,
                "simulated next-year diagonal value became non-finite",
            );
            continue;
        }

        // 3. Re-reserve on the fixed observed triangle + simulated diagonal.
        let Some((tot_p, tot_r1, tot_l)) = roll_forward.evaluate_into(
            &next_cum_diag,
            tail,
            &mut ext_ldfs,
            &mut ext_cdfs,
            &mut step_payments,
            &mut step_closing,
            &mut step_adverse,
        ) else {
            failures.record(
                trial_idx,
                "extended one-year re-reserving LDF or closing reserve became non-positive or non-finite",
            );
            continue;
        };

        // 4. Continue the same scenario path to ultimate for lifetime reserve risk.
        let mut tot_life_reserve = r_life_origin0;
        let mut valid_life = true;
        for i in 1..n {
            let mut c_cur = next_cum_diag[i];
            for k in (n - i)..m {
                let eps = if sigma[k] > 0.0 {
                    draw_mack_innovation(options.innovation, &pool, sampler.as_mut(), &mut rng)
                } else {
                    0.0
                };
                c_cur = c_cur * pseudo_ldfs[k] + c_cur.max(0.0).sqrt() * sigma[k] * eps;
                if !c_cur.is_finite() {
                    valid_life = false;
                    break;
                }
            }
            if !valid_life {
                break;
            }
            let r_life_i = c_cur * tail - roll_forward.obs_diag[i];
            if !r_life_i.is_finite() {
                valid_life = false;
                break;
            }
            tot_life_reserve += r_life_i;
        }
        if !valid_life || !tot_life_reserve.is_finite() {
            failures.record(trial_idx, "simulated lifetime reserve became non-finite");
            continue;
        }

        next_year_total_payments.push(tot_p);
        closing_total_reserves.push(tot_r1);
        total_adverse_development.push(tot_l);
        lifetime_total_reserves.push(tot_life_reserve);
        for i in 0..n {
            next_year_origin_payments[i].push(step_payments[i]);
            closing_origin_reserves[i].push(step_closing[i]);
            origin_adverse_development[i].push(step_adverse[i]);
        }
    }

    finalize_runoff_result(
        roll_forward,
        next_year_total_payments,
        next_year_origin_payments,
        closing_total_reserves,
        closing_origin_reserves,
        total_adverse_development,
        origin_adverse_development,
        lifetime_total_reserves,
        failures,
        OdpNumerics {
            max_failed_fraction: options.max_failed_fraction,
            ..OdpNumerics::default()
        },
    )
}

// ===========================================================================
// ODP One-Year Re-Reserving Simulation (Reusing ChainLadderRollForward)
// ===========================================================================

/// Run an Over-Dispersed Poisson (ODP) bootstrap one-year re-reserving
/// simulation reusing [`ChainLadderRollForward`] and the existing
/// [`crate::stochastic::bootstrap_odp`] engine.
///
/// Emits opening reserve `R_t`, next-year payments `P_{t+1}`, closing reserve
/// `R_{t+1}`, one-year adverse development `L_{t+1} = P_{t+1} + R_{t+1} - R_t`
/// (positive = adverse, i.e., `-CDR`), and lifetime reserves `R_life` on the
/// same observed origin-period cohort.
///
/// For lifetime draws, future increases and releases both contribute process
/// variance, even when the net remaining payment is zero. A separate seeded
/// stream supplies the offsetting amounts to preserve year-one draw order.
///
/// Failed scenarios are dropped and counted in
/// [`OneYearRunoffResult::failed_iterations`]; more than
/// [`OdpNumerics::default`]'s `max_failed_fraction` (1%) is an error. Use
/// [`odp_one_year_runoff_with_numerics`] to change the threshold.
pub fn odp_one_year_runoff(
    triangle: &TriangleView<'_>,
    tail: f64,
    options: OdpBootstrapOptions,
) -> Result<OneYearRunoffResult, ReservingError> {
    odp_one_year_runoff_with_numerics(triangle, tail, options, OdpNumerics::default())
}

/// [`odp_one_year_runoff`] with explicit [`OdpNumerics`].
pub fn odp_one_year_runoff_with_numerics(
    triangle: &TriangleView<'_>,
    tail: f64,
    options: OdpBootstrapOptions,
    numerics: OdpNumerics,
) -> Result<OneYearRunoffResult, ReservingError> {
    numerics.validate()?;
    validate_bootstrap_iterations(options.iterations)?;
    validate_tail(tail)?;

    let fit = fit_odp_with_numerics(triangle, tail, options.monotonicity_policy, numerics)?;
    let (pool, _) = build_adjusted_residual_pool_with(
        &fit,
        options.residual_adjustment,
        options.center_residuals,
        numerics.exclude_zero_residuals,
    )?;

    let n = fit.n_origins;
    if n < 3 {
        return Err(ReservingError::InvalidParameter(
            "one-year re-reserving requires at least a 3x3 triangle",
        ));
    }
    let m = n - 1;

    let roll_forward =
        ChainLadderRollForward::from_triangle(triangle, tail, fit.origin_reserves.clone())?;

    let mut rng = DeterministicRng::from_seed(options.seed);
    let mut offset_rng = lifetime_offset_rng(options.seed);
    let mut sampler = FastIndexSampler::new(pool.len());
    let mut scratch = OdpBootstrapScratch::for_fit(&fit);
    let inv_phi = scratch.inv_phi;

    let mut next_year_total_payments = try_sample_buffer(options.iterations)?;
    let mut closing_total_reserves = try_sample_buffer(options.iterations)?;
    let mut total_adverse_development = try_sample_buffer(options.iterations)?;
    let mut lifetime_total_reserves = try_sample_buffer(options.iterations)?;
    let mut next_year_origin_payments = try_sample_buffers(n, options.iterations)?;
    let mut closing_origin_reserves = try_sample_buffers(n, options.iterations)?;
    let mut origin_adverse_development = try_sample_buffers(n, options.iterations)?;

    let mut next_cum_diag = vec![0.0; n];
    let mut ext_ldfs = vec![1.0; m];
    let mut ext_cdfs = vec![tail; n];
    let mut step_payments = vec![0.0; n];
    let mut step_closing = vec![0.0; n];
    let mut step_adverse = vec![0.0; n];
    let mut failures = BootstrapFailureTracker::default();

    for trial_idx in 0..options.iterations {
        // 1. Resample ODP residuals and refit pseudo-LDFs.
        let outcome = refit_pseudo_ldfs_from_pool(&pool, &mut sampler, &mut rng, &mut scratch);
        if !outcome.valid {
            failures.record(
                trial_idx,
                outcome
                    .failure_reason
                    .unwrap_or("pseudo-triangle LDF became non-positive or non-finite"),
            );
            continue;
        }

        // 2. Simulate next calendar diagonal incremental payments with ODP process variance.
        let mut valid_diag = true;
        for i in 1..n {
            let k = m - i;
            let c_prev = roll_forward.obs_diag[i];
            let expected_inc = c_prev * (scratch.pseudo_ldfs[k] - 1.0);
            let sim_inc = sample_process_increment_fast(
                expected_inc,
                fit.dispersion,
                inv_phi,
                options.process_distribution,
                &mut rng,
            );
            let c_next = c_prev + sim_inc;
            if !c_next.is_finite() {
                valid_diag = false;
                break;
            }
            next_cum_diag[i] = c_next;
        }
        if !valid_diag {
            failures.record(
                trial_idx,
                "simulated next-year diagonal value became non-finite",
            );
            continue;
        }

        // 3. Re-reserve on the fixed observed triangle + simulated diagonal.
        let Some((tot_p, tot_r1, tot_l)) = roll_forward.evaluate_into(
            &next_cum_diag,
            tail,
            &mut ext_ldfs,
            &mut ext_cdfs,
            &mut step_payments,
            &mut step_closing,
            &mut step_adverse,
        ) else {
            failures.record(
                trial_idx,
                "extended one-year re-reserving LDF or closing reserve became non-positive or non-finite",
            );
            continue;
        };

        // 4. Continue the same scenario beyond the simulated diagonal.
        let tot_life_reserve = sample_lifetime_reserve(
            &roll_forward,
            &step_payments,
            &scratch.pseudo_ldfs,
            fit.dispersion,
            options.process_distribution,
            &mut rng,
            &mut offset_rng,
        );
        if !tot_life_reserve.is_finite() {
            failures.record(trial_idx, "simulated lifetime reserve became non-finite");
            continue;
        }

        next_year_total_payments.push(tot_p);
        closing_total_reserves.push(tot_r1);
        total_adverse_development.push(tot_l);
        lifetime_total_reserves.push(tot_life_reserve);
        for i in 0..n {
            next_year_origin_payments[i].push(step_payments[i]);
            closing_origin_reserves[i].push(step_closing[i]);
            origin_adverse_development[i].push(step_adverse[i]);
        }
    }

    finalize_runoff_result(
        roll_forward,
        next_year_total_payments,
        next_year_origin_payments,
        closing_total_reserves,
        closing_origin_reserves,
        total_adverse_development,
        origin_adverse_development,
        lifetime_total_reserves,
        failures,
        numerics,
    )
}

fn lifetime_offset_rng(seed: u64) -> DeterministicRng {
    DeterministicRng::from_seed(seed ^ u64::from_le_bytes(*b"odp-life"))
}

fn sample_lifetime_reserve(
    opening: &ChainLadderRollForward,
    payments: &[f64],
    ldfs: &[f64],
    phi: f64,
    distribution: ProcessDistribution,
    rng: &mut DeterministicRng,
    offset_rng: &mut DeterministicRng,
) -> f64 {
    let inv_phi = if phi > 0.0 { 1.0 / phi } else { 0.0 };
    let mut cdf = opening.opening_tail;
    let (mut positive, mut negative) = (cdf - 1.0, 0.0_f64);
    let mut total = sample_process_increment_fast(
        opening.obs_diag[0] * (cdf - 1.0),
        phi,
        inv_phi,
        distribution,
        rng,
    );
    for i in 1..opening.n_origins {
        let f = ldfs[opening.n_origins - 1 - i];
        let expected_next = opening.obs_diag[i] * f;
        let net = sample_process_increment_fast(
            expected_next * (cdf - 1.0),
            phi,
            inv_phi,
            distribution,
            rng,
        );
        // For gross means P and N, the net draw covers |P-N|. Add independent
        // opposite draws of min(P,N) each. Additivity within each sign gives
        // variance phi*(P+N) while preserving the existing net draw stream.
        let paired = positive.min(negative);
        let remaining = if paired > 0.0 && phi > 0.0 && distribution != ProcessDistribution::None {
            let magnitude = expected_next * paired;
            let up = sample_positive_process(magnitude, phi, inv_phi, distribution, offset_rng);
            let down = sample_positive_process(magnitude, phi, inv_phi, distribution, offset_rng);
            net + (up - down)
        } else {
            net
        };
        total += payments[i] + remaining;
        (positive, negative) = prepend_signed_link(positive, negative, f);
        cdf *= f;
    }
    total
}

#[allow(clippy::too_many_arguments)]
fn finalize_runoff_result(
    roll_forward: ChainLadderRollForward,
    next_year_total_payments: Vec<f64>,
    next_year_origin_payments: Vec<Vec<f64>>,
    closing_total_reserves: Vec<f64>,
    closing_origin_reserves: Vec<Vec<f64>>,
    total_adverse_development: Vec<f64>,
    origin_adverse_development: Vec<Vec<f64>>,
    lifetime_total_reserves: Vec<f64>,
    failures: BootstrapFailureTracker,
    numerics: OdpNumerics,
) -> Result<OneYearRunoffResult, ReservingError> {
    numerics.check_failures(failures, failures.failed + total_adverse_development.len())?;
    let failed_iterations = failures.failed;
    if total_adverse_development.is_empty() {
        return Err(ReservingError::NotFinite);
    }

    let n = roll_forward.n_origins;
    let mut scratch_buf = try_sample_buffer(total_adverse_development.len())?;
    let adverse_development_summary =
        summarize_with_scratch(&total_adverse_development, &mut scratch_buf, true)?;
    let mut origin_adverse_development_summaries = Vec::with_capacity(n);
    for series in &origin_adverse_development {
        origin_adverse_development_summaries.push(summarize_with_scratch(
            series,
            &mut scratch_buf,
            true,
        )?);
    }
    let lifetime_reserve_summary =
        summarize_with_scratch(&lifetime_total_reserves, &mut scratch_buf, true)?;
    let payments_summary =
        summarize_with_scratch(&next_year_total_payments, &mut scratch_buf, true)?;
    let closing_reserve_summary =
        summarize_with_scratch(&closing_total_reserves, &mut scratch_buf, true)?;

    Ok(OneYearRunoffResult {
        opening_total_reserve: roll_forward.opening_total_reserve,
        opening_origin_reserves: roll_forward.opening_origin_reserves,
        next_year_total_payments,
        next_year_origin_payments,
        closing_total_reserves,
        closing_origin_reserves,
        total_adverse_development,
        origin_adverse_development,
        lifetime_total_reserves,
        adverse_development_summary,
        origin_adverse_development_summaries,
        lifetime_reserve_summary,
        payments_summary,
        closing_reserve_summary,
        failed_iterations,
    })
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Triangle;

    #[test]
    fn offsetting_future_payments_retain_process_variance() {
        let tri = Triangle::from_rows(&[
            &[0.0, 0.0, 0.0, 0.0][..],
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0],
            &[40.0],
        ])
        .unwrap();
        // Last origin stays at 40 in year one, then moves to 80 and back to 40.
        // With a 25% tail, a final +10 also enters the positive component.
        let phi = 2.0_f64;
        let count = 8192;
        for (tail, mean, mass) in [(1.0, 0.0, 80.0), (1.25, 10.0, 90.0)] {
            let opening =
                ChainLadderRollForward::from_triangle(&tri.view(), tail, vec![0.0; 4]).unwrap();
            let variance = phi * mass;
            for seed in [17, 5041, 42069] {
                for (dist, multiplier) in [
                    (ProcessDistribution::Gamma, 6.0),
                    (ProcessDistribution::OverDispersedPoisson, 1.0),
                ] {
                    let mut rng = DeterministicRng::from_seed(seed);
                    let mut offset_rng = lifetime_offset_rng(seed);
                    let mut sum = 0.0;
                    let mut squares = 0.0;
                    for _ in 0..count {
                        let draw = sample_lifetime_reserve(
                            &opening,
                            &[0.0; 4],
                            &[1.0, 2.0, 0.5],
                            phi,
                            dist,
                            &mut rng,
                            &mut offset_rng,
                        );
                        sum += draw;
                        squares += (draw - mean).powi(2);
                    }
                    // When the net mean is zero the primary generator must
                    // still be at the first word for the next scenario.
                    if mean == 0.0 {
                        assert_eq!(rng.next_u64(), DeterministicRng::from_seed(seed).next_u64());
                    }
                    // Six standard errors, using the fourth cumulant of the
                    // signed Gamma or scaled Poisson sum for the squared error.
                    let n = f64::from(count);
                    let fourth = multiplier * mass * phi.powi(3);
                    let se = ((fourth + 2.0 * variance.powi(2)) / n).sqrt();
                    assert!((sum / n - mean).abs() < 6.0 * (variance / n).sqrt());
                    assert!(
                        (squares / n - variance).abs() < 6.0 * se,
                        "{dist:?} seed {seed}, mean squared error {}",
                        squares / n
                    );
                }
            }
        }
    }
}
