//! Over-Dispersed Poisson (ODP) GLM and residual bootstrap reserving kernel.
//!
//! Implements the classical ODP reserving and bootstrap framework from:
//!
//! * England & Verrall (1999), *Analytic and Bootstrap Estimates of Prediction
//!   Errors in Claims Reserving*, Insurance: Mathematics and Economics,
//!   Vol. 25, No. 3, pp. 281–293.
//! * England & Verrall (2002), *Stochastic Claims Reserving in General
//!   Insurance*, British Actuarial Journal, Vol. 8, No. 3, pp. 443–518.
//! * Shapland (2016), *Using the ODP Bootstrap Model: A Practitioner's Guide*,
//!   CAS Monograph No. 4.
//!
//! ## Model Specification
//!
//! For incremental payments `q_{i,j}` with `E[q_{i,j}] = μ_{i,j}` and
//! `Var(q_{i,j}) = φ · μ_{i,j}`, the log-linear ODP GLM
//! `log(μ_{i,j}) = c + α_i + β_j` produces fitted expectations identical to
//! volume-weighted chain ladder via backwards recursion from the observed
//! latest diagonal.
//!
//! Two mutually exclusive residual adjustments are supported:
//!
//! * [`ResidualAdjustment::DegreesOfFreedom`] — England & Verrall (1999, 2002)
//!   global degrees-of-freedom scaling `r_adj = sqrt(N / (N - p)) * r`.
//! * [`ResidualAdjustment::HatMatrixLeverage`] — Shapland (2016, CAS Monograph
//!   4, §3.4) leverage scaling `r_H = r / sqrt(1 - h_{ii})` computed from the
//!   exact GLM hat matrix `H = W^{1/2} X (X^T W X)^{-1} X^T W^{1/2}`, excluding
//!   structurally saturated corner cells
//!   (`1 - h_{ii} <= OdpNumerics::leverage_saturation_tol`).
//!
//! Process variance in future cells is sampled using either a moment-matched
//! Gamma distribution (`shape = μ* / φ`, `scale = φ`) or a scaled
//! Over-Dispersed Poisson (`φ · Poisson(μ* / φ)`), driven by a deterministic
//! SplitMix64-seeded Xoshiro256** PRNG with a 256-strip Ziggurat normal sampler.
//! The 4-lane Gamma fast path of [`bootstrap_odp`] (all observed cells active,
//! residual pool of at most 1024 entries, Gamma process distribution, at
//! least 4 iterations) instead draws from four Xoshiro256++ streams seeded from
//! the scalar Xoshiro256** generator, so its draw stream differs from the
//! scalar path for the same seed (both are deterministic per seed).
//!
//! ## Observed cells and fitted zeros
//!
//! The ODP likelihood is only defined on cells with a positive fitted mean.
//! Observed cells whose fitted mean is exactly zero *and* whose observed
//! increment is exactly zero (e.g. an all-zero origin row, or a column after a
//! development link of exactly `1.0`) are structurally fitted without error and
//! carry no information: they are excluded from the residuals, `N`, `p` and
//! `φ`, and counted in [`OdpFit::structural_zero_cells`]. An observed non-zero
//! increment in a cell whose fitted mean is zero (for example an origin whose
//! latest cumulative is `0` after earlier non-zero payments) cannot be
//! represented by the model and is rejected with
//! [`ReservingError::InvalidParameter`] instead of being silently dropped.
//!
//! ## Iteration limit
//!
//! Every bootstrap entry point in this module rejects `iterations == 0` and
//! `iterations > MAX_BOOTSTRAP_ITERATIONS` with
//! [`ReservingError::InvalidIterations`] before allocating any per-iteration
//! storage, and the per-iteration output buffers are reserved fallibly.
//! Because both Gamma and scaled Poisson are exact additive families under
//! common dispersion `φ`, per-origin future reserves are sampled directly in
//! `O(n)` per iteration while preserving exact distributional equivalence
//! (including Shapland reflection for negative pseudo-increments).
//!
//! Reproducibility is per platform: a fixed seed reproduces the draw stream
//! bit-for-bit on the same target / toolchain, but transcendental functions
//! (`ln`, `exp`, `powf`) are not guaranteed correctly rounded across platforms.

use crate::capital::reserve_distribution::{ReserveDistributionSummary, summarize_with_scratch};
use crate::deterministic::ldf::{cdfs_from_ldfs, volume_weighted_ldfs};
use crate::error::ReservingError;
use crate::linalg::{invert_spd, solve_lower_into};
use crate::preprocessing::triangle::{cumulative_to_incremental, latest_diagonal};
use crate::stochastic::odp_tridiagonal::TridiagonalRank1Factor;
use crate::types::TriangleView;
use crate::validate::{
    MonotonicityPolicy, validate_monotone_cumulative, validate_tail, validate_triangle,
};

// Re-export the crate's Cholesky helper for `crate::capital::dependence`.
pub(crate) use crate::linalg::cholesky_lower;

// ===========================================================================
// Public Configuration & Result Types
// ===========================================================================

/// Residual degrees-of-freedom / leverage adjustment convention.
///
/// The two conventions are mutually exclusive (Shapland 2016, §3.4): do not
/// apply both simultaneously.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ResidualAdjustment {
    /// England & Verrall (1999, 2002): multiply Pearson residuals by
    /// `sqrt(N / (N - p))` over all `N` active observed cells.
    #[default]
    DegreesOfFreedom,
    /// Shapland (2016, CAS Monograph 4, §3.4): divide non-saturated Pearson
    /// residuals by `sqrt(1 - h_{ii})` and exclude structurally saturated
    /// corner cells (`1 - h_{ii} <= OdpNumerics::leverage_saturation_tol`,
    /// default `1e-10`) from the resampling pool.
    HatMatrixLeverage,
}

/// Future incremental process-variance distribution for ODP bootstrap draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum ProcessDistribution {
    /// Moment-matched Gamma: `Gamma(shape = μ* / φ, scale = φ)` with mean `μ*`
    /// and variance `φ · μ*` (England & Verrall 2002; Shapland 2016 §3.5).
    #[default]
    Gamma,
    /// Scaled Poisson: `φ · Poisson(μ* / φ)` with mean `μ*` and variance `φ · μ*`.
    OverDispersedPoisson,
    /// Omit process variance (parameter estimation uncertainty only).
    None,
}

/// Full configuration for [`bootstrap_odp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct OdpBootstrapOptions {
    /// Number of bootstrap iterations.
    pub iterations: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Residual scaling convention (degrees of freedom vs. hat-matrix leverage).
    pub residual_adjustment: ResidualAdjustment,
    /// Process-variance distribution for future cells.
    pub process_distribution: ProcessDistribution,
    /// Whether to center the eligible adjusted residual pool to zero mean
    /// before resampling (Shapland 2016, §3.4.3).
    pub center_residuals: bool,
    /// Monotonicity policy for triangle validation.
    pub monotonicity_policy: MonotonicityPolicy,
}

/// Numerical safeguards and failure policy for the ODP bootstrap family
/// ([`bootstrap_odp_with_numerics`],
/// [`bootstrap_odp_cdr_with_numerics`],
/// [`crate::capital::dependence::synchronized_odp_bootstrap_with_numerics`],
/// [`crate::stochastic::reserve_runoff::odp_one_year_runoff_with_numerics`]).
///
/// Kept separate from [`OdpBootstrapOptions`] so the modelling specification
/// stays `Eq`/`Copy`-comparable while every numerical tunable is still
/// externalised (config-first).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OdpNumerics {
    /// Maximum tolerated fraction of failed (non-finite / degenerate pseudo-
    /// triangle) iterations, in `[0, 1]` (default `0.01`). Failed iterations
    /// are dropped from the empirical distribution, which can truncate its
    /// tails; above this fraction the run returns
    /// [`ReservingError::InvalidParameter`] instead of a silently biased result.
    pub max_failed_fraction: f64,
    /// A cell is structurally saturated when `1 − h_ii <= leverage_saturation_tol`
    /// (default `1e-10`); saturated cells are excluded from the
    /// [`ResidualAdjustment::HatMatrixLeverage`] pool and flagged in
    /// [`OdpCellResidual::saturated`].
    pub leverage_saturation_tol: f64,
    /// Exclude structurally zero (saturated corner) residuals from the
    /// [`ResidualAdjustment::DegreesOfFreedom`] pool as recommended by Shapland
    /// (2016, §3.4). Default `false` keeps England & Verrall (2002) parity
    /// (their pool keeps the zero corner residuals and the published GenIns
    /// golden values depend on it).
    pub exclude_zero_residuals: bool,
}

impl Default for OdpNumerics {
    fn default() -> Self {
        Self {
            max_failed_fraction: 0.01,
            leverage_saturation_tol: 1e-10,
            exclude_zero_residuals: false,
        }
    }
}

/// Tracks failed bootstrap iterations and records the first failing trial and reason.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BootstrapFailureTracker {
    pub(crate) failed: usize,
    pub(crate) first_failing_trial: Option<usize>,
    pub(crate) first_failure_reason: Option<&'static str>,
}

impl BootstrapFailureTracker {
    #[inline]
    pub(crate) fn record(&mut self, trial: usize, reason: &'static str) {
        if self.first_failing_trial.is_none() {
            self.first_failing_trial = Some(trial);
            self.first_failure_reason = Some(reason);
        }
        self.failed += 1;
    }
}

impl OdpNumerics {
    pub(crate) fn validate(self) -> Result<(), ReservingError> {
        if !self.max_failed_fraction.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        if !(0.0..=1.0).contains(&self.max_failed_fraction) {
            return Err(ReservingError::InvalidProbability {
                value: self.max_failed_fraction,
            });
        }
        if !self.leverage_saturation_tol.is_finite()
            || !(0.0..1.0).contains(&self.leverage_saturation_tol)
        {
            return Err(ReservingError::InvalidParameter(
                "leverage_saturation_tol must lie in [0, 1)",
            ));
        }
        Ok(())
    }

    /// Error when `failed / attempted` exceeds [`Self::max_failed_fraction`].
    pub(crate) fn check_failures(
        self,
        tracker: BootstrapFailureTracker,
        attempted: usize,
    ) -> Result<(), ReservingError> {
        // Compare rates directly. For example, 0.29 * 100 rounds below 29.
        if attempted > 0 && tracker.failed as f64 / attempted as f64 > self.max_failed_fraction {
            return Err(ReservingError::BootstrapFailureRateExceeded {
                failed: tracker.failed,
                attempted,
                max_failed_fraction: self.max_failed_fraction,
                first_failing_trial: tracker.first_failing_trial.unwrap_or(0),
                first_failure_reason: tracker
                    .first_failure_reason
                    .unwrap_or("unspecified numerical failure"),
            });
        }
        Ok(())
    }
}

impl Default for OdpBootstrapOptions {
    fn default() -> Self {
        Self::england_verrall(1000, 42069)
    }
}

impl OdpBootstrapOptions {
    /// Classic England & Verrall (1999, 2002) specification: global
    /// `sqrt(N / (N - p))` residual scaling, Gamma process variance, uncentered.
    pub const fn england_verrall(iterations: usize, seed: u64) -> Self {
        Self {
            iterations,
            seed,
            residual_adjustment: ResidualAdjustment::DegreesOfFreedom,
            process_distribution: ProcessDistribution::Gamma,
            center_residuals: false,
            monotonicity_policy: MonotonicityPolicy::Strict,
        }
    }

    /// Shapland (2016, CAS Monograph 4) practitioner specification: exact
    /// hat-matrix leverage `1 / sqrt(1 - h_{ii})`, centered eligible pool,
    /// Gamma process variance.
    pub const fn shapland(iterations: usize, seed: u64) -> Self {
        Self {
            iterations,
            seed,
            residual_adjustment: ResidualAdjustment::HatMatrixLeverage,
            process_distribution: ProcessDistribution::Gamma,
            center_residuals: true,
            monotonicity_policy: MonotonicityPolicy::Strict,
        }
    }

    /// Set the number of bootstrap iterations.
    pub const fn with_iterations(mut self, iterations: usize) -> Self {
        self.iterations = iterations;
        self
    }

    /// Set the deterministic PRNG seed.
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the residual adjustment convention (`DegreesOfFreedom` vs. `HatMatrixLeverage`).
    pub const fn with_residual_adjustment(mut self, adjustment: ResidualAdjustment) -> Self {
        self.residual_adjustment = adjustment;
        self
    }

    /// Set the future process-variance distribution (`Gamma`, `OverDispersedPoisson`, or `None`).
    pub const fn with_process_distribution(mut self, dist: ProcessDistribution) -> Self {
        self.process_distribution = dist;
        self
    }

    /// Enable or disable centering the eligible adjusted residual pool before resampling.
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

/// Upper bound on the number of bootstrap iterations accepted by the ODP
/// bootstrap entry points ([`bootstrap_odp`], [`bootstrap_odp_with_numerics`],
/// [`bootstrap`], [`bootstrap_summary`], [`bootstrap_odp_cdr`],
/// [`bootstrap_odp_cdr_with_numerics`]).
///
/// Full results store `n_origins + 1` (`n_origins + 3` for CDR) doubles per
/// trial. [`bootstrap`] and [`bootstrap_summary`] store one total per trial.
/// Exact quantiles require an additional temporary buffer of successful draws.
/// One-year runoff uses the same limit and stores `3 * n_origins + 4` doubles
/// per trial. Size requests to the available memory even below the limit.
pub const MAX_BOOTSTRAP_ITERATIONS: usize = 100_000_000;

/// Validate a bootstrap iteration count against `1..=MAX_BOOTSTRAP_ITERATIONS`.
#[inline]
pub(crate) fn validate_bootstrap_iterations(iterations: usize) -> Result<(), ReservingError> {
    if iterations == 0 || iterations > MAX_BOOTSTRAP_ITERATIONS {
        return Err(ReservingError::InvalidIterations);
    }
    Ok(())
}

/// Fallibly reserve an empty per-iteration sample buffer; allocation failure
/// maps to [`ReservingError::InvalidIterations`] instead of aborting.
#[inline]
pub(crate) fn try_sample_buffer(iterations: usize) -> Result<Vec<f64>, ReservingError> {
    let mut v = Vec::new();
    v.try_reserve_exact(iterations)
        .map_err(|_| ReservingError::InvalidIterations)?;
    Ok(v)
}

/// Fallibly reserve `count` per-iteration sample buffers (see [`try_sample_buffer`]).
#[inline]
pub(crate) fn try_sample_buffers(
    count: usize,
    iterations: usize,
) -> Result<Vec<Vec<f64>>, ReservingError> {
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| ReservingError::InvalidIterations)?;
    for _ in 0..count {
        out.push(try_sample_buffer(iterations)?);
    }
    Ok(out)
}

/// Bootstrap reserve summary shared with the generic reserve-distribution layer.
pub type BootstrapSummary = ReserveDistributionSummary;

/// Compact bootstrap output returned by [`bootstrap`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BootstrapResult {
    /// Original chain-ladder / ODP total reserve.
    pub base_total_reserve: f64,
    /// Simulated reserve totals by iteration.
    pub simulated_totals: Vec<f64>,
    /// Summary percentiles and moments.
    pub summary: BootstrapSummary,
    /// Number of bootstrap draws rejected due to degenerate pseudo-triangles.
    pub failed_iterations: usize,
}

/// Cell-level residual and hat-matrix leverage record from [`fit_odp`].
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OdpCellResidual {
    /// Origin row index.
    pub origin: usize,
    /// Development column index.
    pub dev: usize,
    /// Observed incremental payment `q_{i,j}`.
    pub observed_incremental: f64,
    /// ODP GLM / chain-ladder fitted incremental expectation `μ_{i,j}`.
    pub fitted_incremental: f64,
    /// Unscaled Pearson residual `(q_{i,j} - μ_{i,j}) / sqrt(μ_{i,j})`.
    pub raw_pearson_residual: f64,
    /// Diagonal entry `h_{ii}` of the GLM hat matrix `H`.
    pub leverage: f64,
    /// `true` when `1 - h_{ii} <= OdpNumerics::leverage_saturation_tol`
    /// (default `1e-10`; structurally saturated corner cell).
    pub saturated: bool,
}

/// Immutable ODP GLM fit, dispersion, leverages, and analytic prediction errors.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct OdpFit {
    /// Number of origin rows.
    pub n_origins: usize,
    /// Number of development columns.
    pub n_devs: usize,
    /// Volume-weighted chain-ladder LDFs (length `n - 1`).
    pub ldfs: Vec<f64>,
    /// Multiplicative tail factor (`>= 1.0`).
    pub tail: f64,
    /// Full `n × n` fitted cumulative grid (row-major; observed region by
    /// backward recursion, future region by chain-ladder projection).
    pub fitted_cumulative: Vec<f64>,
    /// Full `n × n` fitted incremental grid (row-major).
    pub fitted_incremental: Vec<f64>,
    /// Observed `n × n` incremental grid (`NaN` in unobserved lower-right, `null` in JSON).
    #[serde(deserialize_with = "crate::types::deserialize_vec_f64_null_as_nan")]
    pub observed_incremental: Vec<f64>,
    /// Residual and leverage diagnostics for every active observed cell.
    pub residuals: Vec<OdpCellResidual>,
    /// Count of active observed cells entering the ODP fit (`N`): observed
    /// cells with a positive fitted mean. Excludes
    /// [`Self::structural_zero_cells`].
    pub n_observed: usize,
    /// Observed cells with fitted mean `0` and observed increment exactly `0`
    /// (structurally fitted, no information). They are excluded from the
    /// residuals, `N`, `p` and `φ`; `n_observed + structural_zero_cells`
    /// equals the number of observed upper-triangle cells. An observed
    /// non-zero increment with fitted mean `0` is an error, never counted here.
    #[serde(default)]
    pub structural_zero_cells: usize,
    /// Effective parameter rank of the ODP design matrix (`p = 2n - 1` for full triangles).
    pub rank: usize,
    /// Residual degrees of freedom (`N - p`).
    pub degrees_of_freedom: usize,
    /// Pearson dispersion parameter `φ = sum(r^2) / (N - p)`.
    pub dispersion: f64,
    /// Point-estimate reserves by origin (including tail when `tail > 1`).
    pub origin_reserves: Vec<f64>,
    /// Aggregate point-estimate reserve.
    pub total_reserve: f64,
    /// Analytic ODP process standard error by origin `sqrt(φ · R_i)` (including tail;
    /// a tail > 1 is treated as a fixed, known factor).
    pub analytic_origin_process_se: Vec<f64>,
    /// Analytic ODP parameter estimation standard error by origin: delta-method
    /// GLM variance of the pre-tail reserve scaled by `tail²` (since
    /// `R_i = C_i (tail · CDF_i − 1)` with `C_i` observed).
    pub analytic_origin_param_se: Vec<f64>,
    /// Analytic ODP total prediction error by origin (England & Verrall 1999, Table 2).
    pub analytic_origin_prediction_error: Vec<f64>,
    /// Analytic ODP aggregate process standard error `sqrt(φ · R)`.
    pub analytic_total_process_se: f64,
    /// Analytic ODP aggregate parameter estimation standard error.
    pub analytic_total_param_se: f64,
    /// Analytic ODP aggregate prediction error (England & Verrall 1999, 2002).
    pub analytic_total_prediction_error: f64,
}

/// Full ODP bootstrap output with fit diagnostics, per-origin distributions,
/// and explicit failure accounting.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct OdpBootstrapResult {
    /// Underlying ODP GLM fit and analytic prediction errors.
    pub fit: OdpFit,
    /// Options used to generate this simulation.
    pub options: OdpBootstrapOptions,
    /// Base chain-ladder / ODP total reserve.
    pub base_total_reserve: f64,
    /// Simulated aggregate reserves for successful iterations.
    pub simulated_totals: Vec<f64>,
    /// Simulated reserves per origin: `simulated_by_origin[origin][iter]`.
    pub simulated_by_origin: Vec<Vec<f64>>,
    /// Distribution summary for each origin year.
    pub origin_summaries: Vec<ReserveDistributionSummary>,
    /// Distribution summary for the aggregate portfolio reserve.
    pub summary: ReserveDistributionSummary,
    /// Number of bootstrap draws rejected due to degenerate pseudo-triangles
    /// (non-positive column sums or non-finite refits). Never silently clipped.
    pub failed_iterations: usize,
    /// Arithmetic mean of the adjusted residual pool prior to optional centering.
    pub residual_pool_mean_before_centering: f64,
}

impl OdpBootstrapResult {
    /// Borrow the simulated aggregate reserve samples as a [`crate::capital::reserve_distribution::ReserveDistribution`].
    #[inline]
    pub fn total_distribution(
        &self,
    ) -> crate::capital::reserve_distribution::ReserveDistribution<'_> {
        crate::capital::reserve_distribution::ReserveDistribution::new(&self.simulated_totals)
    }

    /// Borrow the simulated reserve samples for a single origin period, if in bounds.
    #[inline]
    pub fn origin_distribution(
        &self,
        origin: usize,
    ) -> Option<crate::capital::reserve_distribution::ReserveDistribution<'_>> {
        self.simulated_by_origin
            .get(origin)
            .map(|samples| crate::capital::reserve_distribution::ReserveDistribution::new(samples))
    }
}

// ===========================================================================
// 256-Strip Ziggurat Tables for Standard Normal N(0, 1)
// (Marsaglia & Tsang 2000; Doornik 2005; exact equal-area strips to ~2e-15)
// ===========================================================================

pub use actuarial_core::rng::POISSON_NORMAL_APPROX_THRESHOLD;
pub(crate) use actuarial_core::rng::{DeterministicRng, DeterministicRng4};

/// Branch-light batched unbiased index sampler with loop-invariant precomputed
/// Lemire rejection threshold.
///
/// For `bound <= 1024` (full triangles up to `44 × 44`, `N = 990`), `fill_weighted_deltas`
/// extracts 4 independent exact 16-bit Lemire indices per `next_u64()` with
/// zero per-element refill branches and fuses the `pool[idx] * sqrt_mu[k]`
/// product into a single pass. For larger pools (`bound <= u32::MAX`), it
/// extracts 2 independent 32-bit Lemire indices per `next_u64()`.
pub(crate) struct FastIndexSampler {
    bound: usize,
    threshold: u32,
}

impl FastIndexSampler {
    #[inline]
    pub(crate) fn new(bound: usize) -> Self {
        debug_assert!(bound > 0);
        let threshold = if bound <= 1024 {
            65_536u32 % (bound as u32)
        } else if u32::try_from(bound).is_ok() {
            let b = bound as u32;
            b.wrapping_neg() % b
        } else {
            0
        };
        Self { bound, threshold }
    }

    #[cold]
    fn sample_16_slow(rng: &mut DeterministicRng, bound: u32, threshold: u32) -> usize {
        loop {
            let mut w = rng.next_u64();
            for _ in 0..4 {
                let prod = ((w & 0xFFFF) as u32) * bound;
                if (prod & 0xFFFF) >= threshold {
                    return (prod >> 16) as usize;
                }
                w >>= 16;
            }
        }
    }

    #[cold]
    fn sample_32_slow(rng: &mut DeterministicRng, bound: u64, threshold: u32) -> usize {
        loop {
            let w = rng.next_u64();
            let p0 = (w & 0xFFFF_FFFF) * bound;
            if (p0 as u32) >= threshold {
                return (p0 >> 32) as usize;
            }
            let p1 = (w >> 32) * bound;
            if (p1 as u32) >= threshold {
                return (p1 >> 32) as usize;
            }
        }
    }

    #[inline]
    pub(crate) fn next(&mut self, rng: &mut DeterministicRng) -> usize {
        if self.bound <= 1 {
            return 0;
        }
        if self.bound <= 1024 {
            let bound = self.bound as u32;
            let threshold = self.threshold;
            let prod = ((rng.next_u64() & 0xFFFF) as u32) * bound;
            if (prod & 0xFFFF) >= threshold {
                return (prod >> 16) as usize;
            }
            return Self::sample_16_slow(rng, bound, threshold);
        }
        if u32::try_from(self.bound).is_ok() {
            let bound = self.bound as u64;
            let threshold = self.threshold;
            let prod = (rng.next_u64() >> 32) * bound;
            if (prod as u32) >= threshold {
                return (prod >> 32) as usize;
            }
            return Self::sample_32_slow(rng, bound, threshold);
        }
        rng.next_index(self.bound)
    }

    /// Fill `out[k] = pool[idx_k] * sqrt_mu[k]` for every cell using 4-wide
    /// 16-bit Lemire (1 `next_u64()` per 4 cells, 0 refill branches, parallel
    /// multiplies) for `bound <= 1024`, or 2-wide 32-bit Lemire for larger pools.
    #[inline]
    pub(crate) fn fill_weighted_deltas(
        &self,
        pool: &[f64],
        sqrt_mu: &[f64],
        rng: &mut DeterministicRng,
        out: &mut [f64],
    ) {
        debug_assert_eq!(out.len(), sqrt_mu.len());
        if self.bound <= 1 {
            let r0 = pool[0];
            for (dst, &sm) in out.iter_mut().zip(sqrt_mu.iter()) {
                *dst = r0 * sm;
            }
            return;
        }
        if self.bound <= 1024 {
            let bound = self.bound as u32;
            let threshold = self.threshold;
            let (out_chunks, out_rem) = out.as_chunks_mut::<4>();
            let (sm_chunks, sm_rem) = sqrt_mu.as_chunks::<4>();
            for (oc, sc) in out_chunks.iter_mut().zip(sm_chunks.iter()) {
                let w = rng.next_u64();
                let p0 = ((w & 0xFFFF) as u32) * bound;
                let p1 = (((w >> 16) & 0xFFFF) as u32) * bound;
                let p2 = (((w >> 32) & 0xFFFF) as u32) * bound;
                let p3 = ((w >> 48) as u32) * bound;
                let l0 = p0 & 0xFFFF;
                let l1 = p1 & 0xFFFF;
                let l2 = p2 & 0xFFFF;
                let l3 = p3 & 0xFFFF;
                if l0.min(l1).min(l2).min(l3) >= threshold {
                    oc[0] = pool[(p0 >> 16) as usize] * sc[0];
                    oc[1] = pool[(p1 >> 16) as usize] * sc[1];
                    oc[2] = pool[(p2 >> 16) as usize] * sc[2];
                    oc[3] = pool[(p3 >> 16) as usize] * sc[3];
                } else {
                    let i0 = if l0 >= threshold {
                        (p0 >> 16) as usize
                    } else {
                        Self::sample_16_slow(rng, bound, threshold)
                    };
                    let i1 = if l1 >= threshold {
                        (p1 >> 16) as usize
                    } else {
                        Self::sample_16_slow(rng, bound, threshold)
                    };
                    let i2 = if l2 >= threshold {
                        (p2 >> 16) as usize
                    } else {
                        Self::sample_16_slow(rng, bound, threshold)
                    };
                    let i3 = if l3 >= threshold {
                        (p3 >> 16) as usize
                    } else {
                        Self::sample_16_slow(rng, bound, threshold)
                    };
                    oc[0] = pool[i0] * sc[0];
                    oc[1] = pool[i1] * sc[1];
                    oc[2] = pool[i2] * sc[2];
                    oc[3] = pool[i3] * sc[3];
                }
            }
            if !out_rem.is_empty() {
                let mut w = rng.next_u64();
                for (dst, &sm) in out_rem.iter_mut().zip(sm_rem.iter()) {
                    let p = ((w & 0xFFFF) as u32) * bound;
                    w >>= 16;
                    let idx = if (p & 0xFFFF) >= threshold {
                        (p >> 16) as usize
                    } else {
                        Self::sample_16_slow(rng, bound, threshold)
                    };
                    *dst = pool[idx] * sm;
                }
            }
            return;
        }
        if u32::try_from(self.bound).is_ok() {
            let bound = self.bound as u64;
            let threshold = self.threshold;
            let (out_chunks, out_rem) = out.as_chunks_mut::<2>();
            let (sm_chunks, sm_rem) = sqrt_mu.as_chunks::<2>();
            for (oc, sc) in out_chunks.iter_mut().zip(sm_chunks.iter()) {
                let w = rng.next_u64();
                let p0 = (w & 0xFFFF_FFFF) * bound;
                let p1 = (w >> 32) * bound;
                let l0 = p0 as u32;
                let l1 = p1 as u32;
                if l0.min(l1) >= threshold {
                    oc[0] = pool[(p0 >> 32) as usize] * sc[0];
                    oc[1] = pool[(p1 >> 32) as usize] * sc[1];
                } else {
                    let i0 = if l0 >= threshold {
                        (p0 >> 32) as usize
                    } else {
                        Self::sample_32_slow(rng, bound, threshold)
                    };
                    let i1 = if l1 >= threshold {
                        (p1 >> 32) as usize
                    } else {
                        Self::sample_32_slow(rng, bound, threshold)
                    };
                    oc[0] = pool[i0] * sc[0];
                    oc[1] = pool[i1] * sc[1];
                }
            }
            if let (Some(dst), Some(&sm)) = (out_rem.first_mut(), sm_rem.first()) {
                let p = (rng.next_u64() >> 32) * bound;
                let idx = if (p as u32) >= threshold {
                    (p >> 32) as usize
                } else {
                    Self::sample_32_slow(rng, bound, threshold)
                };
                *dst = pool[idx] * sm;
            }
            return;
        }
        for (dst, &sm) in out.iter_mut().zip(sqrt_mu.iter()) {
            *dst = pool[rng.next_index(self.bound)] * sm;
        }
    }
}

// ===========================================================================
// ODP GLM Fit (Exact O(n^2) Tridiagonal Green's Function + O(n^3) Fallback)
// ===========================================================================

struct OdpSolvedDiagnostics {
    residuals: Vec<OdpCellResidual>,
    n_observed: usize,
    structural_zero_cells: usize,
    rank: usize,
    degrees_of_freedom: usize,
    dispersion: f64,
    origin_reserves: Vec<f64>,
    total_reserve: f64,
    analytic_origin_process_se: Vec<f64>,
    analytic_origin_param_se: Vec<f64>,
    analytic_origin_prediction_error: Vec<f64>,
    analytic_total_process_se: f64,
    analytic_total_param_se: f64,
    analytic_total_prediction_error: f64,
}

/// Both component variances are already checked, but their sum can overflow
/// even when the prediction error is representable. Preserve normal rounding.
fn prediction_error(process_var: f64, parameter_var: f64) -> f64 {
    let total = process_var + parameter_var;
    if total.is_finite() {
        total.sqrt()
    } else {
        process_var.sqrt().hypot(parameter_var.sqrt())
    }
}

/// Exact `O(n^2)` time, `O(n)` auxiliary-space solver for full strictly-positive
/// right triangles (`μ_{i,j} = α_i · β_j > 0` for all `i + j < n`).
///
/// In cumulative development coordinates `T_k = sum_{j=1}^k β_j v_j` (`T_0 = 0`),
/// the Schur complement of `X^T W X` reduces to an `(n - 1) × (n - 1)` symmetric
/// positive-definite tridiagonal matrix `K`. Its bidiagonal `L D L^T` factorization
/// takes `O(n)` time, its Green's function yields every hat-matrix leverage `h_{i,j}`
/// in `O(1)` (`O(n^2)` total), and every analytic ODP parameter variance collapses to
/// a 2-term closed form (`O(n)` total across all origins plus portfolio total).
///
/// Returns `None` if any cell has non-positive fitted mass or ill-conditioned pivot,
/// signaling the caller to fall back to the general `O(n^3)` SPD-inverse path.
#[allow(clippy::too_many_arguments)]
fn try_solve_odp_tridiagonal(
    n: usize,
    ldfs: &[f64],
    tail: f64,
    latest: &[f64],
    fitted_cumulative: &[f64],
    fitted_incremental: &[f64],
    observed_incremental: &[f64],
    leverage_tol: f64,
) -> Option<OdpSolvedDiagnostics> {
    let m = n - 1;
    if latest.iter().any(|&v| !(v > 0.0) || !v.is_finite())
        || ldfs.iter().any(|&f| !(f > 1.0) || !f.is_finite())
    {
        return None;
    }

    // Rank-1 factorization μ_{i,j} = α_i · β_j with sum_j β_j = 1.
    let mut cdfs_to_last = vec![0.0; n];
    cdfs_from_ldfs(ldfs, 1.0, &mut cdfs_to_last);
    let mut b_cum = vec![0.0; n];
    let mut beta = vec![0.0; n];
    for j in 0..n {
        let inv_cdf = 1.0 / cdfs_to_last[j];
        if !inv_cdf.is_finite() || !(inv_cdf > 0.0) {
            return None;
        }
        b_cum[j] = inv_cdf;
        beta[j] = if j == 0 {
            inv_cdf
        } else {
            inv_cdf - b_cum[j - 1]
        };
        if !(beta[j] > 0.0) || !beta[j].is_finite() {
            return None;
        }
    }

    let mut alpha = vec![0.0; n];
    let mut inv_alpha = vec![0.0; n];
    for i in 0..n {
        let a = fitted_cumulative[i * n + m];
        if !(a > 0.0) || !a.is_finite() {
            return None;
        }
        alpha[i] = a;
        inv_alpha[i] = 1.0 / a;
    }

    // Shared O(n) L D L^T factor of the tridiagonal Schur complement of X^T W X
    // with rank-1 ODP weights W_{i,j} = μ_{i,j} = α_i β_j (also used by the
    // cross-classified GLM fast paths).
    let mut factor = TridiagonalRank1Factor::new(n);
    if !factor.refactor(&alpha, &beta) {
        return None;
    }
    let mut g_mat = vec![0.0; n * n];
    factor.compute_g_mat_into(&mut g_mat);
    let leverages = factor.compute_leverages(&alpha, &beta, &g_mat);

    // Residuals & exact leverages in row-major order.
    let n_observed = n * (n + 1) / 2;
    let rank = 2 * n - 1;
    let degrees_of_freedom = n_observed - rank;
    let mut residuals = Vec::with_capacity(n_observed);
    let mut pearson_sq_sum = 0.0;
    let mut cell = 0usize;
    for origin in 0..n {
        let ki = m - origin;
        let row_off = origin * n;
        for dev in 0..=ki {
            let obs = observed_incremental[row_off + dev];
            let mu = fitted_incremental[row_off + dev];
            if !(mu > 0.0) || !mu.is_finite() {
                return None;
            }
            let raw_residual = (obs - mu) / mu.sqrt();
            pearson_sq_sum += raw_residual * raw_residual;
            let leverage = leverages[cell];
            cell += 1;
            residuals.push(OdpCellResidual {
                origin,
                dev,
                observed_incremental: obs,
                fitted_incremental: mu,
                raw_pearson_residual: raw_residual,
                leverage,
                saturated: (1.0 - leverage) <= leverage_tol,
            });
        }
    }

    let dispersion = pearson_sq_sum / degrees_of_freedom as f64;
    if !dispersion.is_finite() {
        return None;
    }

    // Closed-form O(n) origin reserves & analytic prediction errors.
    let mut origin_reserves = vec![0.0; n];
    let mut pre_tail = vec![0.0; n];
    let mut analytic_origin_process_se = vec![0.0; n];
    let mut analytic_origin_param_se = vec![0.0; n];
    let mut analytic_origin_prediction_error = vec![0.0; n];
    for origin in 0..n {
        let ki = m - origin;
        let ai = alpha[origin];
        let r_pre_tail = if origin == 0 {
            0.0
        } else {
            ai * (1.0 - b_cum[ki])
        };
        pre_tail[origin] = r_pre_tail;
        origin_reserves[origin] = r_pre_tail + ai * (tail - 1.0);

        let param_quad =
            factor.origin_param_quad_general(&inv_alpha, origin, r_pre_tail, ai, &beta);
        // Fixed tail (England & Verrall 2002 bootstrap convention): R_i =
        // C_i (tail · CDF_i − 1) with C_i observed, so parameter variance
        // scales by tail² and the ODP process variance covers the tail amount.
        let raw_param_var = tail * tail * dispersion * param_quad;
        let raw_proc_var = dispersion * origin_reserves[origin];
        if !origin_reserves[origin].is_finite()
            || !raw_param_var.is_finite()
            || !raw_proc_var.is_finite()
        {
            return None;
        }
        let param_var = raw_param_var.max(0.0);
        let proc_var = raw_proc_var.max(0.0);
        analytic_origin_process_se[origin] = proc_var.sqrt();
        analytic_origin_param_se[origin] = param_var.sqrt();
        analytic_origin_prediction_error[origin] = prediction_error(proc_var, param_var);
    }

    let total_quad = factor.total_param_quad_general(&inv_alpha, &pre_tail, &alpha, &beta);
    let total_reserve: f64 = origin_reserves.iter().sum();
    let raw_total_param_var = tail * tail * dispersion * total_quad;
    let raw_total_proc_var = dispersion * total_reserve;
    if !total_reserve.is_finite()
        || !raw_total_param_var.is_finite()
        || !raw_total_proc_var.is_finite()
    {
        return None;
    }
    let total_param_var = raw_total_param_var.max(0.0);
    let total_proc_var = raw_total_proc_var.max(0.0);

    Some(OdpSolvedDiagnostics {
        residuals,
        n_observed,
        structural_zero_cells: 0,
        rank,
        degrees_of_freedom,
        dispersion,
        origin_reserves,
        total_reserve,
        analytic_origin_process_se,
        analytic_origin_param_se,
        analytic_origin_prediction_error,
        analytic_total_process_se: total_proc_var.sqrt(),
        analytic_total_param_se: total_param_var.sqrt(),
        analytic_total_prediction_error: prediction_error(total_proc_var, total_param_var),
    })
}

/// General `O(n^3)` fallback for triangles with zero-mass fitted cells (e.g., an
/// LDF equal to `1.0` or a zero origin row). Uses `invert_spd` once in `O(p^3)`
/// and computes each hat-matrix leverage in `O(1)` via 3-sparse lookups (`O(N)`
/// total rather than `O(N p^2)`).
///
/// Cells with fitted mean `<= 0` are excluded from the likelihood. They are
/// counted in `structural_zero_cells` when their observed increment is exactly
/// zero; a non-zero observed increment in such a cell is an error (it would
/// otherwise be silently dropped from the residuals, `N` and `φ`).
fn solve_odp_general(
    n: usize,
    tail: f64,
    fitted_cumulative: &[f64],
    fitted_incremental: &[f64],
    observed_incremental: &[f64],
    leverage_tol: f64,
) -> Result<OdpSolvedDiagnostics, ReservingError> {
    let mut active_origins = vec![false; n];
    let mut active_devs = vec![false; n];
    let mut active_cells: Vec<(usize, usize)> = Vec::with_capacity(n * (n + 1) / 2);
    let mut structural_zero_cells = 0usize;
    for origin in 0..n {
        for dev in 0..(n - origin) {
            let mu = fitted_incremental[origin * n + dev];
            if !mu.is_finite() {
                return Err(ReservingError::NotFinite);
            }
            if mu > 0.0 {
                active_origins[origin] = true;
                active_devs[dev] = true;
                active_cells.push((origin, dev));
            } else if observed_incremental[origin * n + dev] == 0.0 {
                structural_zero_cells += 1;
            } else {
                return Err(ReservingError::InvalidParameter(
                    "observed non-zero increment in a cell with zero fitted mean",
                ));
            }
        }
    }

    let mut origin_col = vec![None; n];
    let mut dev_col = vec![None; n];
    let mut param_count = 1usize;
    let mut first_origin_skipped = false;
    for origin in 0..n {
        if active_origins[origin] {
            if first_origin_skipped {
                origin_col[origin] = Some(param_count);
                param_count += 1;
            } else {
                first_origin_skipped = true;
            }
        }
    }
    let mut first_dev_skipped = false;
    for dev in 0..n {
        if active_devs[dev] {
            if first_dev_skipped {
                dev_col[dev] = Some(param_count);
                param_count += 1;
            } else {
                first_dev_skipped = true;
            }
        }
    }

    let n_observed = active_cells.len();
    if n_observed <= param_count {
        return Err(ReservingError::InvalidParameter(
            "ODP model has non-positive residual degrees of freedom",
        ));
    }
    let degrees_of_freedom = n_observed - param_count;

    // Assemble Fisher information matrix M = X^T W X in O(N).
    let mut info = vec![0.0; param_count * param_count];
    for &(origin, dev) in &active_cells {
        let w = fitted_incremental[origin * n + dev];
        let mut cols = [0usize; 3];
        let mut ncols = 1usize;
        if let Some(c) = origin_col[origin] {
            cols[ncols] = c;
            ncols += 1;
        }
        if let Some(c) = dev_col[dev] {
            cols[ncols] = c;
            ncols += 1;
        }
        for a in 0..ncols {
            for b in 0..ncols {
                info[cols[a] * param_count + cols[b]] += w;
            }
        }
    }

    let chol = cholesky_lower(&info, param_count)?;
    let info_inv = invert_spd(&info, param_count)?;

    // Exact hat-matrix leverages in O(1) per cell via 3-sparse quadratic form x^T M^{-1} x.
    let mut residuals = Vec::with_capacity(n_observed);
    let mut pearson_sq_sum = 0.0;
    for &(origin, dev) in &active_cells {
        let obs = observed_incremental[origin * n + dev];
        let mu = fitted_incremental[origin * n + dev];
        let raw_residual = (obs - mu) / mu.sqrt();
        pearson_sq_sum += raw_residual * raw_residual;

        let mut cols = [0usize; 3];
        let mut ncols = 1usize;
        if let Some(c) = origin_col[origin] {
            cols[ncols] = c;
            ncols += 1;
        }
        if let Some(c) = dev_col[dev] {
            cols[ncols] = c;
            ncols += 1;
        }
        let mut qf = 0.0;
        for a in 0..ncols {
            let ca = cols[a];
            qf += info_inv[ca * param_count + ca];
            for b in (a + 1)..ncols {
                qf += 2.0 * info_inv[ca * param_count + cols[b]];
            }
        }
        let leverage = (mu * qf).clamp(0.0, 1.0);
        let saturated = (1.0 - leverage) <= leverage_tol;

        residuals.push(OdpCellResidual {
            origin,
            dev,
            observed_incremental: obs,
            fitted_incremental: mu,
            raw_pearson_residual: raw_residual,
            leverage,
            saturated,
        });
    }

    let dispersion = pearson_sq_sum / degrees_of_freedom as f64;
    if !dispersion.is_finite() {
        return Err(ReservingError::NotFinite);
    }

    let mut origin_reserves = vec![0.0; n];
    let mut analytic_origin_process_se = vec![0.0; n];
    let mut analytic_origin_param_se = vec![0.0; n];
    let mut analytic_origin_prediction_error = vec![0.0; n];
    let mut g_total = vec![0.0; param_count];
    let mut g_origin = vec![0.0; param_count];
    let mut y_buf = vec![0.0; param_count];

    for origin in 0..n {
        g_origin.fill(0.0);
        let mut r_pre_tail = 0.0;
        for dev in (n - origin)..n {
            let mu = fitted_incremental[origin * n + dev];
            r_pre_tail += mu;
            g_origin[0] += mu;
            g_total[0] += mu;
            if let Some(c) = origin_col[origin] {
                g_origin[c] += mu;
                g_total[c] += mu;
            }
            if let Some(c) = dev_col[dev] {
                g_origin[c] += mu;
                g_total[c] += mu;
            }
        }
        let tail_increment = fitted_cumulative[origin * n + (n - 1)] * (tail - 1.0);
        origin_reserves[origin] = r_pre_tail + tail_increment;

        solve_lower_into(&chol, param_count, &g_origin, &mut y_buf);
        // Fixed tail: parameter variance scales by tail², process covers the tail.
        let raw_param_var = tail * tail * dispersion * y_buf.iter().map(|v| v * v).sum::<f64>();
        let raw_proc_var = dispersion * origin_reserves[origin];
        if !origin_reserves[origin].is_finite()
            || !raw_param_var.is_finite()
            || !raw_proc_var.is_finite()
        {
            return Err(ReservingError::NotFinite);
        }
        let param_var = raw_param_var.max(0.0);
        let proc_var = raw_proc_var.max(0.0);
        analytic_origin_process_se[origin] = proc_var.sqrt();
        analytic_origin_param_se[origin] = param_var.sqrt();
        analytic_origin_prediction_error[origin] = prediction_error(proc_var, param_var);
    }

    let total_reserve: f64 = origin_reserves.iter().sum();
    solve_lower_into(&chol, param_count, &g_total, &mut y_buf);
    let raw_total_param_var = tail * tail * dispersion * y_buf.iter().map(|v| v * v).sum::<f64>();
    let raw_total_proc_var = dispersion * total_reserve;
    if !total_reserve.is_finite()
        || !raw_total_param_var.is_finite()
        || !raw_total_proc_var.is_finite()
    {
        return Err(ReservingError::NotFinite);
    }
    let total_param_var = raw_total_param_var.max(0.0);
    let total_proc_var = raw_total_proc_var.max(0.0);

    Ok(OdpSolvedDiagnostics {
        residuals,
        n_observed,
        structural_zero_cells,
        rank: param_count,
        degrees_of_freedom,
        dispersion,
        origin_reserves,
        total_reserve,
        analytic_origin_process_se,
        analytic_origin_param_se,
        analytic_origin_prediction_error,
        analytic_total_process_se: total_proc_var.sqrt(),
        analytic_total_param_se: total_param_var.sqrt(),
        analytic_total_prediction_error: prediction_error(total_proc_var, total_param_var),
    })
}

/// Fit the Over-Dispersed Poisson GLM (`log μ_{i,j} = c + α_i + β_j`) to a
/// cumulative loss triangle.
///
/// Produces fitted expectations, unscaled Pearson residuals, exact GLM hat-
/// matrix diagonal leverages `h_{ii}`, Pearson dispersion `φ`, and England &
/// Verrall (1999, 2002) analytic prediction errors.
///
/// # Errors
///
/// * [`ReservingError::DivideByZero`] when a development link has an all-zero
///   cumulative denominator column.
/// * [`ReservingError::InvalidParameter`] when an observed non-zero increment
///   falls in a cell whose fitted mean is zero (e.g. an origin whose latest
///   cumulative is `0` after non-zero earlier payments under
///   [`MonotonicityPolicy::AllowNegativeIncrements`]); such cells cannot be
///   represented by the ODP likelihood. Observed zero increments with a zero
///   fitted mean are skipped and counted in [`OdpFit::structural_zero_cells`].
pub fn fit_odp(
    triangle: &TriangleView<'_>,
    tail: f64,
    policy: MonotonicityPolicy,
) -> Result<OdpFit, ReservingError> {
    fit_odp_with_numerics(triangle, tail, policy, OdpNumerics::default())
}

/// [`fit_odp`] with explicit [`OdpNumerics`] (leverage saturation tolerance).
pub fn fit_odp_with_numerics(
    triangle: &TriangleView<'_>,
    tail: f64,
    policy: MonotonicityPolicy,
    numerics: OdpNumerics,
) -> Result<OdpFit, ReservingError> {
    numerics.validate()?;
    validate_triangle(triangle)?;
    if policy == MonotonicityPolicy::Strict {
        validate_monotone_cumulative(triangle)?;
    }
    validate_tail(tail)?;

    let n = triangle.n_origins;
    if n < 3 {
        return Err(ReservingError::InvalidParameter(
            "ODP model requires at least a 3x3 triangle for positive degrees of freedom",
        ));
    }

    // Single-pass volume-weighted LDFs without duplicating triangle validation.
    let mut ldfs = vec![0.0; n - 1];
    volume_weighted_ldfs(triangle.data, n, n, &mut ldfs);
    for (k, &f) in ldfs.iter().enumerate() {
        if !f.is_finite() {
            // `volume_weighted_ldfs` writes NaN for a zero-denominator link.
            let den: f64 = (0..n - 1 - k).map(|i| triangle.get(i, k)).sum();
            if den == 0.0 {
                return Err(ReservingError::DivideByZero("development denominator"));
            }
            return Err(ReservingError::NotFinite);
        }
        if f <= 0.0 {
            return Err(ReservingError::DivideByZero("development denominator"));
        }
        if f < 1.0 {
            return Err(ReservingError::InvalidParameter(
                "ODP GLM requires non-negative fitted expectations (all volume-weighted LDFs >= 1.0)",
            ));
        }
    }

    let observed_incremental = cumulative_to_incremental(triangle);
    let latest = latest_diagonal(triangle);

    // Exact ODP GLM MLE via backward + forward chain-ladder recursion in O(n^2).
    let mut fitted_cumulative = vec![0.0; n * n];
    for origin in 0..n {
        let d = n - 1 - origin;
        let row_off = origin * n;
        fitted_cumulative[row_off + d] = latest[origin];
        for dev in (0..d).rev() {
            fitted_cumulative[row_off + dev] = fitted_cumulative[row_off + dev + 1] / ldfs[dev];
        }
        for dev in (d + 1)..n {
            fitted_cumulative[row_off + dev] = fitted_cumulative[row_off + dev - 1] * ldfs[dev - 1];
        }
    }

    let mut fitted_incremental = vec![0.0; n * n];
    for origin in 0..n {
        let row_off = origin * n;
        fitted_incremental[row_off] = fitted_cumulative[row_off];
        for dev in 1..n {
            fitted_incremental[row_off + dev] =
                fitted_cumulative[row_off + dev] - fitted_cumulative[row_off + dev - 1];
        }
    }
    if fitted_cumulative.iter().any(|v| !v.is_finite())
        || fitted_incremental.iter().any(|v| !v.is_finite())
    {
        return Err(ReservingError::NotFinite);
    }

    let solved = match try_solve_odp_tridiagonal(
        n,
        &ldfs,
        tail,
        &latest,
        &fitted_cumulative,
        &fitted_incremental,
        &observed_incremental,
        numerics.leverage_saturation_tol,
    ) {
        Some(fast) => fast,
        None => solve_odp_general(
            n,
            tail,
            &fitted_cumulative,
            &fitted_incremental,
            &observed_incremental,
            numerics.leverage_saturation_tol,
        )?,
    };

    Ok(OdpFit {
        n_origins: n,
        n_devs: n,
        ldfs,
        tail,
        fitted_cumulative,
        fitted_incremental,
        observed_incremental,
        residuals: solved.residuals,
        n_observed: solved.n_observed,
        structural_zero_cells: solved.structural_zero_cells,
        rank: solved.rank,
        degrees_of_freedom: solved.degrees_of_freedom,
        dispersion: solved.dispersion,
        origin_reserves: solved.origin_reserves,
        total_reserve: solved.total_reserve,
        analytic_origin_process_se: solved.analytic_origin_process_se,
        analytic_origin_param_se: solved.analytic_origin_param_se,
        analytic_origin_prediction_error: solved.analytic_origin_prediction_error,
        analytic_total_process_se: solved.analytic_total_process_se,
        analytic_total_param_se: solved.analytic_total_param_se,
        analytic_total_prediction_error: solved.analytic_total_prediction_error,
    })
}

/// Build the adjusted residual pool and pre-centering mean, optionally
/// excluding structurally zero (saturated) residuals from the DOF pool.
pub(crate) fn build_adjusted_residual_pool_with(
    fit: &OdpFit,
    adjustment: ResidualAdjustment,
    center: bool,
    exclude_zero_residuals: bool,
) -> Result<(Vec<f64>, f64), ReservingError> {
    let mut pool = Vec::with_capacity(fit.residuals.len());
    match adjustment {
        ResidualAdjustment::DegreesOfFreedom => {
            let scale = (fit.n_observed as f64 / fit.degrees_of_freedom as f64).sqrt();
            for cell in &fit.residuals {
                if exclude_zero_residuals && cell.saturated {
                    continue;
                }
                pool.push(cell.raw_pearson_residual * scale);
            }
        }
        ResidualAdjustment::HatMatrixLeverage => {
            for cell in &fit.residuals {
                if !cell.saturated {
                    pool.push(cell.raw_pearson_residual / (1.0 - cell.leverage).sqrt());
                }
            }
        }
    }
    if pool.is_empty() {
        return Err(ReservingError::InvalidParameter(
            "no eligible residuals available for ODP bootstrap resampling",
        ));
    }
    let pool_mean = pool.iter().sum::<f64>() / pool.len() as f64;
    if center {
        for r in &mut pool {
            *r -= pool_mean;
        }
    }
    Ok((pool, pool_mean))
}

/// Compact reusable scratch buffers for zero-allocation, single-pass ODP
/// bootstrap iterations.
///
/// Packs only the `N = n(n+1)/2` upper-triangle `sqrt(mu)` values (half the
/// memory of an `n × n` grid), precomputes baseline column denominators and
/// latest-diagonal sums so the hot loop accumulates only zero-mean FMA deltas,
/// and eliminates the `col_num` array via `col_num[k] = col_den[k+1] + latest_pseudo[m-1-k]`.
pub(crate) struct OdpBootstrapScratch {
    n: usize,
    all_observed_positive: bool,
    /// Number of packed cells with positive fitted mean (residual slots per iteration).
    active_cells: usize,
    pub(crate) inv_phi: f64,
    packed_sqrt_mu: Vec<f64>,
    cell_deltas: Vec<f64>,
    base_col_den: Vec<f64>,
    base_latest: Vec<f64>,
    delta_col_den: Vec<f64>,
    latest_pseudo: Vec<f64>,
    pub(crate) pseudo_ldfs: Vec<f64>,
    origin_reserves: Vec<f64>,
}

impl OdpBootstrapScratch {
    pub(crate) fn for_fit(fit: &OdpFit) -> Self {
        let n = fit.n_origins;
        let m = n.saturating_sub(1);
        let upper_len = n * (n + 1) / 2;
        let mut packed_sqrt_mu = Vec::with_capacity(upper_len);
        let mut base_col_den = vec![0.0; m];
        let mut base_latest = vec![0.0; n];

        for origin in 0..n {
            let row_off = origin * n;
            let last_dev = n - 1 - origin;
            for dev in 0..=last_dev {
                let mu = fit.fitted_incremental[row_off + dev];
                packed_sqrt_mu.push(if mu > 0.0 { mu.sqrt() } else { 0.0 });
                if dev < last_dev {
                    base_col_den[dev] += fit.fitted_cumulative[row_off + dev];
                }
            }
            base_latest[origin] = fit.fitted_cumulative[row_off + last_dev];
        }

        let inv_phi = if fit.dispersion > 0.0 && fit.dispersion.is_finite() {
            1.0 / fit.dispersion
        } else {
            0.0
        };

        let active_cells = packed_sqrt_mu.iter().filter(|&&v| v > 0.0).count();
        Self {
            n,
            all_observed_positive: active_cells == upper_len,
            active_cells,
            inv_phi,
            packed_sqrt_mu,
            cell_deltas: vec![0.0; upper_len],
            base_col_den,
            base_latest,
            delta_col_den: vec![0.0; m],
            latest_pseudo: vec![0.0; n],
            pseudo_ldfs: vec![0.0; m],
            origin_reserves: vec![0.0; n],
        }
    }
}

const RESIDUAL_SLICE_TOO_SHORT: &str =
    "sampled residual slice is shorter than the number of active observed cells";

impl OdpBootstrapScratch {
    /// Number of residual slots one iteration consumes (active observed cells).
    #[inline]
    pub(crate) fn active_cell_count(&self) -> usize {
        self.active_cells
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RefitOutcome {
    pub(crate) valid: bool,
    pub(crate) failure_reason: Option<&'static str>,
    all_ldfs_ge_one: bool,
}

/// Complete volume-weighted LDF computation from `delta_col_den` + `latest_pseudo`
/// in a single right-to-left `O(n)` pass using `col_num[k] = col_den[k+1] + latest_pseudo[m-1-k]`.
#[inline]
fn finalize_pseudo_ldfs(scratch: &mut OdpBootstrapScratch) -> RefitOutcome {
    let m = scratch.n.saturating_sub(1);
    let mut all_ge_one = true;
    let mut next_den = 0.0;
    for k in (0..m).rev() {
        let den = scratch.base_col_den[k] + scratch.delta_col_den[k];
        if !(den > 0.0) || !den.is_finite() {
            return RefitOutcome {
                valid: false,
                failure_reason: Some(
                    "pseudo-triangle LDF column denominator became non-positive or non-finite",
                ),
                all_ldfs_ge_one: false,
            };
        }
        let num = next_den + scratch.latest_pseudo[m - 1 - k];
        let f = num / den;
        if !f.is_finite() || f <= 0.0 {
            return RefitOutcome {
                valid: false,
                failure_reason: Some("pseudo-triangle LDF became non-positive or non-finite"),
                all_ldfs_ge_one: false,
            };
        }
        if f < 1.0 {
            all_ge_one = false;
        }
        scratch.pseudo_ldfs[k] = f;
        next_den = den;
    }
    RefitOutcome {
        valid: true,
        failure_reason: None,
        all_ldfs_ge_one: all_ge_one,
    }
}

/// Accumulate zero-mean cell perturbations `cell_deltas[0..N]` into
/// `delta_col_den[0..m]` and `latest_pseudo[0..n]` using paired origin rows
/// (breaking the serial `running += d` FP latency chain into 2 parallel pipes
/// and halving `delta_den` store traffic), then finalize volume-weighted LDFs.
#[inline]
fn accumulate_cell_deltas_and_refit(scratch: &mut OdpBootstrapScratch) -> RefitOutcome {
    let n = scratch.n;
    let m = n.saturating_sub(1);
    let deltas = &scratch.cell_deltas;
    let delta_den = &mut scratch.delta_col_den;
    let latest_out = &mut scratch.latest_pseudo;
    let base_latest = &scratch.base_latest;

    // Pair origins (0, 1) to overwrite delta_den[0..m] directly (no fill(0.0)).
    // Note: fit_odp guarantees n >= 3 so m >= 2.
    let mut row_start = 0usize;
    let mut origin = 0usize;
    if m >= 2 {
        let r0 = &deltas[0..n];
        let r1 = &deltas[n..2 * n - 1];
        row_start = 2 * n - 1;
        let mut run0 = 0.0;
        let mut run1 = 0.0;
        for (den_slot, (&d0, &d1)) in delta_den[..m - 1]
            .iter_mut()
            .zip(r0[..m - 1].iter().zip(r1[..m - 1].iter()))
        {
            run0 += d0;
            run1 += d1;
            *den_slot = run0 + run1;
        }
        run0 += r0[m - 1];
        delta_den[m - 1] = run0;
        latest_out[0] = base_latest[0] + run0 + r0[m];
        latest_out[1] = base_latest[1] + run1 + r1[m - 1];
        origin = 2;
    } else if m == 1 {
        let d0 = deltas[0];
        delta_den[0] = d0;
        latest_out[0] = base_latest[0] + d0 + deltas[1];
        row_start = 2;
        origin = 1;
    }

    // Remaining origin pairs (origin, origin + 1) while origin + 1 < m.
    while origin + 1 < m {
        let len_a = n - origin; // last_dev_a + 1 = m - origin + 1
        let len_b = len_a - 1; // last_dev_b + 1 = m - origin
        let ra = &deltas[row_start..row_start + len_a];
        let rb = &deltas[row_start + len_a..row_start + len_a + len_b];
        row_start += len_a + len_b;

        let last_a = len_a - 1;
        let last_b = len_b - 1;
        let mut run_a = 0.0;
        let mut run_b = 0.0;
        for (den_slot, (&da, &db)) in delta_den[..last_b]
            .iter_mut()
            .zip(ra[..last_b].iter().zip(rb[..last_b].iter()))
        {
            run_a += da;
            run_b += db;
            *den_slot += run_a + run_b;
        }
        run_a += ra[last_b];
        delta_den[last_b] += run_a;
        latest_out[origin] = base_latest[origin] + run_a + ra[last_a];
        latest_out[origin + 1] = base_latest[origin + 1] + run_b + rb[last_b];
        origin += 2;
    }

    if origin < m {
        let last_dev = m - origin;
        let row = &deltas[row_start..=(row_start + last_dev)];
        row_start += last_dev + 1;
        let mut running = 0.0;
        for (den_slot, &d) in delta_den[..last_dev].iter_mut().zip(&row[..last_dev]) {
            running += d;
            *den_slot += running;
        }
        latest_out[origin] = base_latest[origin] + running + row[last_dev];
    }
    latest_out[m] = base_latest[m] + deltas[row_start];

    finalize_pseudo_ldfs(scratch)
}

/// Fused 4-wide batched resampling (`pool[idx] * sqrt_mu`) + bounds-check-free
/// delta accumulation + LDF refit.
#[inline]
pub(crate) fn refit_pseudo_ldfs_from_pool(
    pool: &[f64],
    sampler: &mut FastIndexSampler,
    rng: &mut DeterministicRng,
    scratch: &mut OdpBootstrapScratch,
) -> RefitOutcome {
    if scratch.all_observed_positive {
        sampler.fill_weighted_deltas(pool, &scratch.packed_sqrt_mu, rng, &mut scratch.cell_deltas);
        return accumulate_cell_deltas_and_refit(scratch);
    }

    // General path when some observed cells have zero fitted mass (`sm == 0.0`).
    for (dst, &sm) in scratch
        .cell_deltas
        .iter_mut()
        .zip(scratch.packed_sqrt_mu.iter())
    {
        *dst = if sm > 0.0 {
            pool[sampler.next(rng)] * sm
        } else {
            0.0
        };
    }
    accumulate_cell_deltas_and_refit(scratch)
}

/// Fused single-pass pseudo-triangle delta accumulation + LDF refit from an
/// externally supplied residual slice (used by synchronized multi-line bootstrap).
///
/// `sampled_residuals` must hold at least [`OdpBootstrapScratch::active_cell_count`]
/// entries (one per active observed cell, row-major); a shorter slice yields an
/// invalid outcome instead of indexing out of bounds or reusing stale deltas.
#[inline]
fn refit_pseudo_ldfs_from_slice(
    sampled_residuals: &[f64],
    scratch: &mut OdpBootstrapScratch,
) -> RefitOutcome {
    if sampled_residuals.len() < scratch.active_cell_count() {
        return RefitOutcome {
            valid: false,
            failure_reason: Some(RESIDUAL_SLICE_TOO_SHORT),
            all_ldfs_ge_one: false,
        };
    }
    if scratch.all_observed_positive {
        for ((dst, &r), &sm) in scratch
            .cell_deltas
            .iter_mut()
            .zip(sampled_residuals.iter())
            .zip(scratch.packed_sqrt_mu.iter())
        {
            *dst = r * sm;
        }
        return accumulate_cell_deltas_and_refit(scratch);
    }

    let mut residuals = sampled_residuals.iter();
    for (dst, &sm) in scratch
        .cell_deltas
        .iter_mut()
        .zip(scratch.packed_sqrt_mu.iter())
    {
        *dst = if sm > 0.0 {
            match residuals.next() {
                Some(&r) => r * sm,
                None => {
                    return RefitOutcome {
                        valid: false,
                        failure_reason: Some(RESIDUAL_SLICE_TOO_SHORT),
                        all_ldfs_ge_one: false,
                    };
                }
            }
        } else {
            0.0
        };
    }
    accumulate_cell_deltas_and_refit(scratch)
}

// The underlying Gamma and Poisson samplers return zero for invalid parameters.
// Recover a representable ratio when just the reciprocal overflowed.
#[inline]
fn process_shape(mag: f64, phi: f64, inv_phi: f64) -> f64 {
    let shape = mag * inv_phi;
    if shape.is_finite() && shape > 0.0 {
        shape
    } else {
        mag / phi
    }
}

#[inline]
pub(crate) fn sample_positive_process(
    mag: f64,
    phi: f64,
    inv_phi: f64,
    dist: ProcessDistribution,
    rng: &mut DeterministicRng,
) -> f64 {
    if !(phi > 0.0) || !(mag > 0.0) || !mag.is_finite() || dist == ProcessDistribution::None {
        return mag;
    }
    let shape = process_shape(mag, phi, inv_phi);
    if !shape.is_finite() || shape <= 0.0 {
        return f64::NAN;
    }
    match dist {
        ProcessDistribution::Gamma => rng.sample_gamma(shape, phi),
        ProcessDistribution::OverDispersedPoisson => phi * rng.sample_poisson(shape),
        ProcessDistribution::None => mag,
    }
}

#[inline]
pub(crate) fn sample_process_increment_fast(
    future_mu: f64,
    phi: f64,
    inv_phi: f64,
    dist: ProcessDistribution,
    rng: &mut DeterministicRng,
) -> f64 {
    if !(phi > 0.0) || future_mu == 0.0 || !future_mu.is_finite() {
        return future_mu;
    }
    // Per Shapland (2016) §3.5.3, preserve process variance on negative pseudo-
    // incremental expectations by reflecting the draw: -Sample(|mu|, phi).
    let sign = if future_mu < 0.0 { -1.0 } else { 1.0 };
    sign * sample_positive_process(future_mu.abs(), phi, inv_phi, dist, rng)
}

/// Prepend one positive development link to a suffix of expected increments.
/// Both components are nonnegative magnitudes per unit of current cumulative.
#[inline]
pub(crate) fn prepend_signed_link(positive: f64, negative: f64, link: f64) -> (f64, f64) {
    let step = link - 1.0;
    if step >= 0.0 {
        (step + link * positive, link * negative)
    } else {
        (link * positive, (-step) + link * negative)
    }
}

/// Project per-origin reserves and sample exact process variance in `O(n)`.
///
/// Exploits the reproductive additivity of Gamma(`shape_j`, `φ`) and
/// `φ · Poisson(λ_j)` under common dispersion `φ` so each open origin requires
/// 1 draw (2 when negative pseudo-LDFs create both positive and negative future
/// increments) instead of `O(n)` cell-level draws (`O(n^2)` total).
///
/// Writes `scratch.origin_reserves[0..n]` and returns `Some(total_reserve)`.
#[inline]
fn project_origin_reserves(
    tail: f64,
    phi: f64,
    all_ldfs_ge_one: bool,
    process_distribution: ProcessDistribution,
    rng: &mut DeterministicRng,
    scratch: &mut OdpBootstrapScratch,
) -> Option<f64> {
    let n = scratch.n;
    let inv_phi = scratch.inv_phi;
    let tail_inc = tail - 1.0;

    if all_ldfs_ge_one || process_distribution == ProcessDistribution::None {
        // Walking origin = 0..n traverses latest_dev = n-1 down to 0, so a single
        // register `cdf` compounds pseudo-LDFs right-to-left with zero arrays.
        let mut cdf = tail;
        let l0 = scratch.latest_pseudo[0];
        if !l0.is_finite() {
            return None;
        }
        let r0 = if tail_inc > 0.0 {
            sample_process_increment_fast(l0 * tail_inc, phi, inv_phi, process_distribution, rng)
        } else {
            0.0
        };
        if !r0.is_finite() {
            return None;
        }
        scratch.origin_reserves[0] = r0;
        let mut total = r0;

        match process_distribution {
            ProcessDistribution::Gamma if phi > 0.0 => {
                for origin in 1..n {
                    cdf *= scratch.pseudo_ldfs[n - 1 - origin];
                    let latest_i = scratch.latest_pseudo[origin];
                    let expected_res = latest_i * (cdf - 1.0);
                    let res_i = if expected_res > 0.0 && expected_res.is_finite() {
                        let shape = process_shape(expected_res, phi, inv_phi);
                        if !shape.is_finite() || shape <= 0.0 {
                            return None;
                        }
                        if shape >= 1.0 {
                            rng.sample_gamma_ge1(shape) * phi
                        } else {
                            rng.sample_gamma(shape, phi)
                        }
                    } else if expected_res < 0.0 && expected_res.is_finite() {
                        let shape = process_shape(-expected_res, phi, inv_phi);
                        if !shape.is_finite() || shape <= 0.0 {
                            return None;
                        }
                        -rng.sample_gamma(shape, phi)
                    } else if expected_res == 0.0 {
                        0.0
                    } else {
                        return None;
                    };
                    scratch.origin_reserves[origin] = res_i;
                    total += res_i;
                }
            }
            ProcessDistribution::OverDispersedPoisson if phi > 0.0 => {
                for origin in 1..n {
                    cdf *= scratch.pseudo_ldfs[n - 1 - origin];
                    let latest_i = scratch.latest_pseudo[origin];
                    if !latest_i.is_finite() {
                        return None;
                    }
                    let expected_res = latest_i * (cdf - 1.0);
                    let res_i = sample_process_increment_fast(
                        expected_res,
                        phi,
                        inv_phi,
                        ProcessDistribution::OverDispersedPoisson,
                        rng,
                    );
                    if !res_i.is_finite() {
                        return None;
                    }
                    scratch.origin_reserves[origin] = res_i;
                    total += res_i;
                }
            }
            _ => {
                for origin in 1..n {
                    cdf *= scratch.pseudo_ldfs[n - 1 - origin];
                    let latest_i = scratch.latest_pseudo[origin];
                    let expected_res = latest_i * (cdf - 1.0);
                    if !expected_res.is_finite() {
                        return None;
                    }
                    scratch.origin_reserves[origin] = expected_res;
                    total += expected_res;
                }
            }
        }
        return total.is_finite().then_some(total);
    }

    // General path when any pseudo-LDF < 1.0: track exact positive and negative
    // suffix increment factors in two registers (exact equivalence to Shapland
    // cell-by-cell reflection because every valid pseudo-LDF > 0 preserves signs).
    let mut pos_factor = tail_inc;
    let mut neg_factor = 0.0;

    let l0 = scratch.latest_pseudo[0];
    if !l0.is_finite() {
        return None;
    }
    let r0 = if tail_inc > 0.0 {
        sample_process_increment_fast(l0 * tail_inc, phi, inv_phi, process_distribution, rng)
    } else {
        0.0
    };
    if !r0.is_finite() {
        return None;
    }
    scratch.origin_reserves[0] = r0;
    let mut total = r0;

    for origin in 1..n {
        let f = scratch.pseudo_ldfs[n - 1 - origin];
        (pos_factor, neg_factor) = prepend_signed_link(pos_factor, neg_factor, f);

        let latest_i = scratch.latest_pseudo[origin];
        if !latest_i.is_finite() {
            return None;
        }
        let (pos_mu, neg_mu) = if latest_i >= 0.0 {
            (latest_i * pos_factor, latest_i * neg_factor)
        } else {
            (-latest_i * neg_factor, -latest_i * pos_factor)
        };
        if !pos_mu.is_finite() || !neg_mu.is_finite() {
            return None;
        }
        let pos_draw = if pos_mu > 0.0 {
            sample_positive_process(pos_mu, phi, inv_phi, process_distribution, rng)
        } else {
            0.0
        };
        let neg_draw = if neg_mu > 0.0 {
            sample_positive_process(neg_mu, phi, inv_phi, process_distribution, rng)
        } else {
            0.0
        };
        let res_i = pos_draw - neg_draw;
        if !res_i.is_finite() {
            return None;
        }
        scratch.origin_reserves[origin] = res_i;
        total += res_i;
    }

    total.is_finite().then_some(total)
}

/// Execute one ODP bootstrap iteration into reusable `scratch` buffers using an
/// externally supplied residual slice (used by synchronized multi-line bootstrap).
///
/// Returns `Some(&scratch.origin_reserves)` on valid refit or `None` if the
/// pseudo-triangle has a degenerate non-positive column sum, or if
/// `sampled_residuals` is shorter than [`OdpBootstrapScratch::active_cell_count`]
/// (callers should compare the length with
/// [`OdpBootstrapScratch::active_cell_count`] up front and return an error).
pub(crate) fn run_odp_iteration_with_scratch<'a>(
    fit: &OdpFit,
    sampled_residuals: &[f64],
    process_distribution: ProcessDistribution,
    rng: &mut DeterministicRng,
    scratch: &'a mut OdpBootstrapScratch,
) -> Option<&'a [f64]> {
    let outcome = refit_pseudo_ldfs_from_slice(sampled_residuals, scratch);
    if !outcome.valid {
        return None;
    }
    project_origin_reserves(
        fit.tail,
        fit.dispersion,
        outcome.all_ldfs_ge_one,
        process_distribution,
        rng,
        scratch,
    )?;
    Some(&scratch.origin_reserves)
}

/// Extract 4 independent unbiased 16-bit Lemire indices from a caller-supplied
/// `u64` word, falling back to `rng` only on the rare `< threshold` rejection.
#[inline]
fn decode_4_indices_16(
    w: u64,
    bound: u32,
    threshold: u32,
    rng: &mut DeterministicRng,
) -> [usize; 4] {
    if bound <= 1 {
        return [0; 4];
    }
    let p0 = ((w & 0xFFFF) as u32) * bound;
    let p1 = (((w >> 16) & 0xFFFF) as u32) * bound;
    let p2 = (((w >> 32) & 0xFFFF) as u32) * bound;
    let p3 = ((w >> 48) as u32) * bound;
    let l0 = p0 & 0xFFFF;
    let l1 = p1 & 0xFFFF;
    let l2 = p2 & 0xFFFF;
    let l3 = p3 & 0xFFFF;
    if l0.min(l1).min(l2).min(l3) >= threshold {
        return [
            (p0 >> 16) as usize,
            (p1 >> 16) as usize,
            (p2 >> 16) as usize,
            (p3 >> 16) as usize,
        ];
    }
    [
        if l0 >= threshold {
            (p0 >> 16) as usize
        } else {
            FastIndexSampler::sample_16_slow(rng, bound, threshold)
        },
        if l1 >= threshold {
            (p1 >> 16) as usize
        } else {
            FastIndexSampler::sample_16_slow(rng, bound, threshold)
        },
        if l2 >= threshold {
            (p2 >> 16) as usize
        } else {
            FastIndexSampler::sample_16_slow(rng, bound, threshold)
        },
        if l3 >= threshold {
            (p3 >> 16) as usize
        } else {
            FastIndexSampler::sample_16_slow(rng, bound, threshold)
        },
    ]
}

/// 4-wide SoA lockstep ODP bootstrap fast path: fuses 16-bit Lemire residual
/// resampling (fed by 4-wide `DeterministicRng4` words into a bounds-check-free
/// packed pool) directly into `[f64; 4]` row/column accumulators, refits 4 sets
/// of pseudo-LDFs in parallel, and samples 4-wide vectorized Marsaglia–Tsang
/// Gamma process variance.
#[allow(clippy::too_many_arguments)]
fn run_odp_bootstrap_x4(
    batches: usize,
    fit: &OdpFit,
    pool: &[f64],
    sampler: &FastIndexSampler,
    rng: &mut DeterministicRng,
    scratch: &mut OdpBootstrapScratch,
    simulated_totals: &mut Vec<f64>,
    simulated_by_origin: &mut [Vec<f64>],
    failures: &mut BootstrapFailureTracker,
) {
    let n = scratch.n;
    let m = n - 1;
    let phi = fit.dispersion;
    let inv_phi = scratch.inv_phi;
    let tail = fit.tail;
    let tail_inc = tail - 1.0;
    // Without a tail, fill the constant first origin once after all batches.
    // A totals-only run supplies an empty output slice.
    let skip_first = usize::from(tail_inc == 0.0);
    let bound = sampler.bound as u32;
    let threshold = sampler.threshold;

    // Copy pool into a fixed 1024-entry table so `pool_buf[idx & 0x3FF]` is
    // provably in-bounds at compile time (zero bounds checks in the inner loop).
    let mut pool_buf = [0.0f64; 1024];
    pool_buf[..pool.len()].copy_from_slice(pool);

    let mut rng4 = DeterministicRng4::from_rng(rng);
    let mut delta_col_den_stack = [[0.0f64; 4]; 16];
    let mut latest_pseudo_stack = [[0.0f64; 4]; 16];
    let mut pseudo_ldfs_stack = [[0.0f64; 4]; 16];
    let mut origin_res_stack = [[0.0f64; 4]; 16];

    let mut delta_col_den_heap = if n > 16 {
        vec![[0.0f64; 4]; m]
    } else {
        Vec::new()
    };
    let mut latest_pseudo_heap = if n > 16 {
        vec![[0.0f64; 4]; n]
    } else {
        Vec::new()
    };
    let mut pseudo_ldfs_heap = if n > 16 {
        vec![[0.0f64; 4]; m]
    } else {
        Vec::new()
    };
    let mut origin_res_heap = if n > 16 {
        vec![[0.0f64; 4]; n]
    } else {
        Vec::new()
    };

    let delta_col_den: &mut [[f64; 4]] = if n <= 16 {
        &mut delta_col_den_stack[..m]
    } else {
        &mut delta_col_den_heap[..m]
    };
    let latest_pseudo: &mut [[f64; 4]] = if n <= 16 {
        &mut latest_pseudo_stack[..n]
    } else {
        &mut latest_pseudo_heap[..n]
    };
    let pseudo_ldfs: &mut [[f64; 4]] = if n <= 16 {
        &mut pseudo_ldfs_stack[..m]
    } else {
        &mut pseudo_ldfs_heap[..m]
    };
    let origin_res: &mut [[f64; 4]] = if n <= 16 {
        &mut origin_res_stack[..n]
    } else {
        &mut origin_res_heap[..n]
    };

    let mut words = [0u64; 4];
    let mut word_pos = 4usize;

    for batch in 0..batches {
        // 1. Fused 4-wide resample + row/col accumulation (zero cell_deltas buffer).
        // Origin 0 overwrites delta_col_den[0..m] directly (no fill(0.0)).
        let sqrt_mu = &scratch.packed_sqrt_mu;
        let base_col_den = &scratch.base_col_den;
        let base_latest = &scratch.base_latest;

        macro_rules! next_idx4 {
            () => {{
                if word_pos == 4 {
                    words = rng4.next_u64x4();
                    word_pos = 0;
                }
                let w = words[word_pos];
                word_pos += 1;
                decode_4_indices_16(w, bound, threshold, rng)
            }};
        }

        {
            let mut run = [0.0f64; 4];
            for (den_slot, &sm) in delta_col_den.iter_mut().zip(&sqrt_mu[..m]) {
                let idx = next_idx4!();
                run[0] += pool_buf[idx[0] & 0x3FF] * sm;
                run[1] += pool_buf[idx[1] & 0x3FF] * sm;
                run[2] += pool_buf[idx[2] & 0x3FF] * sm;
                run[3] += pool_buf[idx[3] & 0x3FF] * sm;
                *den_slot = run;
            }
            let sm = sqrt_mu[m];
            let idx = next_idx4!();
            let bl = base_latest[0];
            latest_pseudo[0] = [
                bl + run[0] + pool_buf[idx[0] & 0x3FF] * sm,
                bl + run[1] + pool_buf[idx[1] & 0x3FF] * sm,
                bl + run[2] + pool_buf[idx[2] & 0x3FF] * sm,
                bl + run[3] + pool_buf[idx[3] & 0x3FF] * sm,
            ];
        }

        let mut cell_idx = m + 1;

        // Origins 1..m
        for origin in 1..m {
            let last_dev = m - origin;
            let row_sm = &sqrt_mu[cell_idx..=(cell_idx + last_dev)];
            cell_idx += last_dev + 1;
            let mut run = [0.0f64; 4];
            for (den_slot, &sm) in delta_col_den[..last_dev]
                .iter_mut()
                .zip(&row_sm[..last_dev])
            {
                let idx = next_idx4!();
                run[0] += pool_buf[idx[0] & 0x3FF] * sm;
                run[1] += pool_buf[idx[1] & 0x3FF] * sm;
                run[2] += pool_buf[idx[2] & 0x3FF] * sm;
                run[3] += pool_buf[idx[3] & 0x3FF] * sm;
                den_slot[0] += run[0];
                den_slot[1] += run[1];
                den_slot[2] += run[2];
                den_slot[3] += run[3];
            }
            let sm = row_sm[last_dev];
            let idx = next_idx4!();
            let bl = base_latest[origin];
            latest_pseudo[origin] = [
                bl + run[0] + pool_buf[idx[0] & 0x3FF] * sm,
                bl + run[1] + pool_buf[idx[1] & 0x3FF] * sm,
                bl + run[2] + pool_buf[idx[2] & 0x3FF] * sm,
                bl + run[3] + pool_buf[idx[3] & 0x3FF] * sm,
            ];
        }

        // Final origin row (m, single cell at dev = 0)
        {
            let sm = sqrt_mu[cell_idx];
            let idx = next_idx4!();
            let bl = base_latest[m];
            latest_pseudo[m] = [
                bl + pool_buf[idx[0] & 0x3FF] * sm,
                bl + pool_buf[idx[1] & 0x3FF] * sm,
                bl + pool_buf[idx[2] & 0x3FF] * sm,
                bl + pool_buf[idx[3] & 0x3FF] * sm,
            ];
        }

        // 2. Finalize 4 sets of volume-weighted LDFs right-to-left.
        let mut lane_valid = [true; 4];
        let mut lane_failure_reason: [Option<&'static str>; 4] = [None; 4];
        let mut lane_all_ge_one = [true; 4];
        let mut next_den = [0.0f64; 4];
        for k in (0..m).rev() {
            let bd = base_col_den[k];
            let d = delta_col_den[k];
            let lp = latest_pseudo[m - 1 - k];
            let den = [bd + d[0], bd + d[1], bd + d[2], bd + d[3]];
            let num = [
                next_den[0] + lp[0],
                next_den[1] + lp[1],
                next_den[2] + lp[2],
                next_den[3] + lp[3],
            ];
            let f = [
                num[0] / den[0],
                num[1] / den[1],
                num[2] / den[2],
                num[3] / den[3],
            ];
            for j in 0..4 {
                if !(den[j] > 0.0) || !den[j].is_finite() {
                    lane_valid[j] = false;
                    lane_failure_reason[j].get_or_insert(
                        "pseudo-triangle LDF column denominator became non-positive or non-finite",
                    );
                } else if !f[j].is_finite() || f[j] <= 0.0 {
                    lane_valid[j] = false;
                    lane_failure_reason[j]
                        .get_or_insert("pseudo-triangle LDF became non-positive or non-finite");
                } else if f[j] < 1.0 {
                    lane_all_ge_one[j] = false;
                }
            }
            pseudo_ldfs[k] = f;
            next_den = den;
        }

        let all_fast = lane_valid[0]
            & lane_valid[1]
            & lane_valid[2]
            & lane_valid[3]
            & lane_all_ge_one[0]
            & lane_all_ge_one[1]
            & lane_all_ge_one[2]
            & lane_all_ge_one[3];

        if all_fast {
            let mut cdf = [tail; 4];
            let l0 = latest_pseudo[0];
            let mut batch_ok =
                l0[0].is_finite() & l0[1].is_finite() & l0[2].is_finite() & l0[3].is_finite();
            let r0 = if batch_ok && tail_inc > 0.0 {
                let shapes = [
                    l0[0] * tail_inc * inv_phi,
                    l0[1] * tail_inc * inv_phi,
                    l0[2] * tail_inc * inv_phi,
                    l0[3] * tail_inc * inv_phi,
                ];
                let fast_shapes = shapes[0] >= 1.0
                    && shapes[1] >= 1.0
                    && shapes[2] >= 1.0
                    && shapes[3] >= 1.0
                    && shapes[0].is_finite()
                    && shapes[1].is_finite()
                    && shapes[2].is_finite()
                    && shapes[3].is_finite();
                if fast_shapes {
                    let g = rng4.sample_gamma_ge1_x4(shapes, rng);
                    [g[0] * phi, g[1] * phi, g[2] * phi, g[3] * phi]
                } else {
                    [
                        sample_process_increment_fast(
                            l0[0] * tail_inc,
                            phi,
                            inv_phi,
                            ProcessDistribution::Gamma,
                            rng,
                        ),
                        sample_process_increment_fast(
                            l0[1] * tail_inc,
                            phi,
                            inv_phi,
                            ProcessDistribution::Gamma,
                            rng,
                        ),
                        sample_process_increment_fast(
                            l0[2] * tail_inc,
                            phi,
                            inv_phi,
                            ProcessDistribution::Gamma,
                            rng,
                        ),
                        sample_process_increment_fast(
                            l0[3] * tail_inc,
                            phi,
                            inv_phi,
                            ProcessDistribution::Gamma,
                            rng,
                        ),
                    ]
                }
            } else {
                [0.0; 4]
            };
            origin_res[0] = r0;
            let mut totals = r0;

            if batch_ok {
                for origin in 1..n {
                    let f = pseudo_ldfs[n - 1 - origin];
                    cdf[0] *= f[0];
                    cdf[1] *= f[1];
                    cdf[2] *= f[2];
                    cdf[3] *= f[3];
                    let li = latest_pseudo[origin];
                    let exp_res = [
                        li[0] * (cdf[0] - 1.0),
                        li[1] * (cdf[1] - 1.0),
                        li[2] * (cdf[2] - 1.0),
                        li[3] * (cdf[3] - 1.0),
                    ];
                    let shapes = [
                        exp_res[0] * inv_phi,
                        exp_res[1] * inv_phi,
                        exp_res[2] * inv_phi,
                        exp_res[3] * inv_phi,
                    ];
                    let fast_shapes = shapes[0] >= 1.0
                        && shapes[1] >= 1.0
                        && shapes[2] >= 1.0
                        && shapes[3] >= 1.0
                        && shapes[0].is_finite()
                        && shapes[1].is_finite()
                        && shapes[2].is_finite()
                        && shapes[3].is_finite();
                    let res_i = if fast_shapes {
                        let g = rng4.sample_gamma_ge1_x4(shapes, rng);
                        [g[0] * phi, g[1] * phi, g[2] * phi, g[3] * phi]
                    } else {
                        let mut r = [0.0f64; 4];
                        for j in 0..4 {
                            let er = exp_res[j];
                            if !er.is_finite() {
                                batch_ok = false;
                                break;
                            }
                            r[j] = if er > 0.0 {
                                let sh = process_shape(er, phi, inv_phi);
                                if !sh.is_finite() || sh <= 0.0 {
                                    batch_ok = false;
                                    break;
                                }
                                if sh >= 1.0 {
                                    rng.sample_gamma_ge1(sh) * phi
                                } else {
                                    rng.sample_gamma(sh, phi)
                                }
                            } else if er < 0.0 {
                                let sh = process_shape(-er, phi, inv_phi);
                                if !sh.is_finite() || sh <= 0.0 {
                                    batch_ok = false;
                                    break;
                                }
                                -rng.sample_gamma(sh, phi)
                            } else {
                                0.0
                            };
                        }
                        if !batch_ok {
                            break;
                        }
                        r
                    };
                    origin_res[origin] = res_i;
                    totals[0] += res_i[0];
                    totals[1] += res_i[1];
                    totals[2] += res_i[2];
                    totals[3] += res_i[3];
                }
            }

            if batch_ok
                & totals[0].is_finite()
                & totals[1].is_finite()
                & totals[2].is_finite()
                & totals[3].is_finite()
            {
                simulated_totals.extend_from_slice(&totals);
                for (origin_vec, r4) in simulated_by_origin
                    .iter_mut()
                    .zip(origin_res.iter())
                    .skip(skip_first)
                {
                    origin_vec.extend_from_slice(r4);
                }
                continue;
            }
        }

        // Scalar fallback for any batch containing invalid lanes, LDF < 1, or non-finite values.
        for j in 0..4 {
            let trial_idx = batch * 4 + j;
            if !lane_valid[j] {
                failures.record(
                    trial_idx,
                    lane_failure_reason[j]
                        .unwrap_or("pseudo-triangle LDF became non-positive or non-finite"),
                );
                continue;
            }
            for origin in 0..n {
                scratch.latest_pseudo[origin] = latest_pseudo[origin][j];
            }
            for k in 0..m {
                scratch.pseudo_ldfs[k] = pseudo_ldfs[k][j];
            }
            if let Some(total) = project_origin_reserves(
                tail,
                phi,
                lane_all_ge_one[j],
                ProcessDistribution::Gamma,
                rng,
                scratch,
            ) {
                simulated_totals.push(total);
                for (origin_vec, &r) in simulated_by_origin
                    .iter_mut()
                    .zip(scratch.origin_reserves.iter())
                    .skip(skip_first)
                {
                    origin_vec.push(r);
                }
            } else {
                failures.record(trial_idx, "projected reserve became non-finite");
            }
        }
    }

    if tail_inc == 0.0
        && let Some(first) = simulated_by_origin.first_mut()
    {
        first.resize(simulated_totals.len(), 0.0);
    }
}

/// Run the full England & Verrall (1999, 2002) / Shapland (2016) ODP bootstrap.
///
/// # Example
/// ```rust
/// use reserving_kernels::datasets::genins;
/// use reserving_kernels::prelude::*;
///
/// let tri = genins();
/// let opts = OdpBootstrapOptions {
///     iterations: 200,
///     seed: 42,
///     ..OdpBootstrapOptions::default()
/// };
/// let boot = bootstrap_odp(&tri.view(), 1.0, opts)?;
/// assert_eq!(boot.simulated_totals.len(), 200);
/// assert!(boot.base_total_reserve > 0.0);
/// # Ok::<(), ReservingError>(())
/// ```
///
/// `options.iterations` must lie in `1..=MAX_BOOTSTRAP_ITERATIONS`
/// ([`ReservingError::InvalidIterations`] otherwise).
///
/// Failed iterations (degenerate pseudo-triangles) are dropped and counted in
/// [`OdpBootstrapResult::failed_iterations`]; more than 1% failures
/// ([`OdpNumerics::max_failed_fraction`]) is an error. Use
/// [`bootstrap_odp_with_numerics`] to change numerical tunables.
///
/// Reproducibility: draws are bit-reproducible for a fixed seed on a given
/// platform / toolchain; bit-identity across platforms is not guaranteed
/// (libm `ln` / `exp` / `powf` may differ in the last ulp).
pub fn bootstrap_odp(
    triangle: &TriangleView<'_>,
    tail: f64,
    options: OdpBootstrapOptions,
) -> Result<OdpBootstrapResult, ReservingError> {
    bootstrap_odp_with_numerics(triangle, tail, options, OdpNumerics::default())
}

/// [`bootstrap_odp`] with explicit [`OdpNumerics`].
pub fn bootstrap_odp_with_numerics(
    triangle: &TriangleView<'_>,
    tail: f64,
    options: OdpBootstrapOptions,
    numerics: OdpNumerics,
) -> Result<OdpBootstrapResult, ReservingError> {
    let run = simulate_odp(triangle, tail, options, numerics, true)?;
    Ok(OdpBootstrapResult {
        base_total_reserve: run.totals.base_total_reserve,
        fit: run.fit,
        options,
        simulated_totals: run.totals.simulated_totals,
        simulated_by_origin: run.simulated_by_origin,
        origin_summaries: run.origin_summaries,
        summary: run.totals.summary,
        failed_iterations: run.totals.failed_iterations,
        residual_pool_mean_before_centering: run.pool_mean,
    })
}

struct OdpSimulation {
    totals: BootstrapResult,
    fit: OdpFit,
    pool_mean: f64,
    simulated_by_origin: Vec<Vec<f64>>,
    origin_summaries: Vec<BootstrapSummary>,
}

// Both output modes use the same resampling, projection and failure accounting.
// Only the destination for per-origin draws changes.
fn simulate_odp(
    triangle: &TriangleView<'_>,
    tail: f64,
    options: OdpBootstrapOptions,
    numerics: OdpNumerics,
    retain_origins: bool,
) -> Result<OdpSimulation, ReservingError> {
    validate_bootstrap_iterations(options.iterations)?;

    let fit = fit_odp_with_numerics(triangle, tail, options.monotonicity_policy, numerics)?;
    let (pool, pool_mean) = build_adjusted_residual_pool_with(
        &fit,
        options.residual_adjustment,
        options.center_residuals,
        numerics.exclude_zero_residuals,
    )?;

    let mut rng = DeterministicRng::from_seed(options.seed);
    let mut sampler = FastIndexSampler::new(pool.len());
    let n = fit.n_origins;
    let mut simulated_totals = try_sample_buffer(options.iterations)?;
    let mut simulated_by_origin = if retain_origins {
        try_sample_buffers(n, options.iterations)?
    } else {
        Vec::new()
    };
    let mut scratch = OdpBootstrapScratch::for_fit(&fit);
    let mut failures = BootstrapFailureTracker::default();

    let (batch_offset, remaining) = if options.iterations >= 4
        && scratch.all_observed_positive
        && pool.len() <= 1024
        && options.process_distribution == ProcessDistribution::Gamma
        && fit.dispersion > 0.0
        && n >= 3
    {
        let batches = options.iterations / 4;
        run_odp_bootstrap_x4(
            batches,
            &fit,
            &pool,
            &sampler,
            &mut rng,
            &mut scratch,
            &mut simulated_totals,
            &mut simulated_by_origin,
            &mut failures,
        );
        (batches * 4, options.iterations % 4)
    } else {
        (0, options.iterations)
    };

    for offset in 0..remaining {
        let trial_idx = batch_offset + offset;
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
        if let Some(total) = project_origin_reserves(
            fit.tail,
            fit.dispersion,
            outcome.all_ldfs_ge_one,
            options.process_distribution,
            &mut rng,
            &mut scratch,
        ) {
            simulated_totals.push(total);
            for (origin_vec, &r) in simulated_by_origin
                .iter_mut()
                .zip(scratch.origin_reserves.iter())
            {
                origin_vec.push(r);
            }
        } else {
            failures.record(trial_idx, "projected reserve became non-finite");
        }
    }

    numerics.check_failures(failures, options.iterations)?;
    let failed_iterations = failures.failed;
    if simulated_totals.is_empty() {
        return Err(ReservingError::NotFinite);
    }

    // Reuse a single scratch buffer across portfolio + all n origin summaries
    // and skip redundant finiteness scans (every pushed value is verified finite).
    let mut summary_buf = try_sample_buffer(simulated_totals.len())?;
    let summary = summarize_with_scratch(&simulated_totals, &mut summary_buf, true)?;
    let mut origin_summaries = Vec::with_capacity(simulated_by_origin.len());
    for series in &simulated_by_origin {
        origin_summaries.push(summarize_with_scratch(series, &mut summary_buf, true)?);
    }

    Ok(OdpSimulation {
        totals: BootstrapResult {
            base_total_reserve: fit.total_reserve,
            simulated_totals,
            summary,
            failed_iterations,
        },
        fit,
        pool_mean,
        simulated_by_origin,
        origin_summaries,
    })
}

/// Run the ODP bootstrap returning portfolio totals only.
///
/// Skips retaining and summarizing per-origin draws. For a given seed and
/// options the simulated totals are identical to
/// `bootstrap_odp(..).simulated_totals`, failures are counted in
/// [`BootstrapResult::failed_iterations`], and `iterations == 0` or
/// `iterations > MAX_BOOTSTRAP_ITERATIONS` returns
/// [`ReservingError::InvalidIterations`].
pub fn bootstrap(
    triangle: &TriangleView<'_>,
    tail: f64,
    options: OdpBootstrapOptions,
) -> Result<BootstrapResult, ReservingError> {
    Ok(simulate_odp(triangle, tail, options, OdpNumerics::default(), false)?.totals)
}

/// Summary of [`bootstrap`]. Uses linear memory in the trial count for
/// exact quantiles and releases the simulated totals before returning.
pub fn bootstrap_summary(
    triangle: &TriangleView<'_>,
    tail: f64,
    options: OdpBootstrapOptions,
) -> Result<BootstrapSummary, ReservingError> {
    Ok(bootstrap(triangle, tail, options)?.summary)
}

/// Output of the 1-year Solvency II Claims Development Result (CDR)
/// re-reserving ODP bootstrap (England & Verrall 2002 bootstrap with a
/// one-year re-reserving step in the spirit of Merz & Wüthrich 2008; see
/// [`bootstrap_odp_cdr`] for the exact conventions).
///
/// Payment fields represent incremental development on the input basis.
/// Interpret them as cash payments when running on a cumulative paid triangle.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct OdpCdrBootstrapResult {
    /// Initial deterministic reserve $R^{(0)}$ summed across origins.
    pub base_total_reserve: f64,
    /// Initial deterministic reserve $R_i^{(0)}$ per origin.
    pub base_origin_reserves: Vec<f64>,
    /// Fitted deterministic expected next-calendar-year payments along the first
    /// future diagonal ($i + j = n$, excluding tail).
    #[serde(default)]
    pub base_next_year_payments: f64,
    /// Simulated total 1-year CDR samples: $R^{(0)} - (Y_{\text{next}} + R^{(1)})$.
    /// Negative values represent adverse 1-year development.
    pub simulated_total_cdr: Vec<f64>,
    /// Simulated total next-calendar-year incremental payments $\sum_{i=1}^{n-1} Y_{i, n-i}^{(b)}$
    /// per trial, aligned with [`Self::simulated_total_cdr`].
    #[serde(default)]
    pub simulated_total_paid: Vec<f64>,
    /// Simulated total updated end-of-year reserve $\sum_{i=0}^{n-1} R_i^{(1,b)}$
    /// per trial, aligned with [`Self::simulated_total_cdr`].
    #[serde(default)]
    pub simulated_total_eoy_reserve: Vec<f64>,
    /// Simulated 1-year CDR samples per origin (`n_origins` vectors).
    pub simulated_cdr_by_origin: Vec<Vec<f64>>,
    /// Empirical summary statistics of total 1-year CDR.
    pub summary: BootstrapSummary,
    /// Empirical summary statistics of 1-year CDR per origin.
    pub origin_summaries: Vec<BootstrapSummary>,
    /// Count of skipped iterations due to degenerate pseudo-triangles.
    pub failed_iterations: usize,
}

impl OdpCdrBootstrapResult {
    /// Borrow simulated aggregate 1-year CDR samples as a [`crate::capital::reserve_distribution::ReserveDistribution`].
    #[inline]
    pub fn total_cdr_distribution(
        &self,
    ) -> crate::capital::reserve_distribution::ReserveDistribution<'_> {
        crate::capital::reserve_distribution::ReserveDistribution::new(&self.simulated_total_cdr)
    }

    /// Borrow simulated 1-year CDR samples for a single origin period, if in bounds.
    #[inline]
    pub fn origin_cdr_distribution(
        &self,
        origin: usize,
    ) -> Option<crate::capital::reserve_distribution::ReserveDistribution<'_>> {
        self.simulated_cdr_by_origin
            .get(origin)
            .map(|samples| crate::capital::reserve_distribution::ReserveDistribution::new(samples))
    }

    /// Borrow simulated aggregate next-calendar-year incremental payments.
    #[inline]
    pub fn next_year_paid_distribution(
        &self,
    ) -> crate::capital::reserve_distribution::ReserveDistribution<'_> {
        crate::capital::reserve_distribution::ReserveDistribution::new(&self.simulated_total_paid)
    }

    /// Borrow simulated aggregate updated end-of-year reserves.
    #[inline]
    pub fn eoy_reserve_distribution(
        &self,
    ) -> crate::capital::reserve_distribution::ReserveDistribution<'_> {
        crate::capital::reserve_distribution::ReserveDistribution::new(
            &self.simulated_total_eoy_reserve,
        )
    }
}

/// Run a 1-year Solvency II Claims Development Result (CDR) re-reserving
/// bootstrap on top of the ODP bootstrap model.
///
/// For each simulation $b$:
/// 1. Resample scaled Pearson residuals and refit pseudo-LDFs $\hat{f}_k^{(b)}$.
/// 2. Simulate the next calendar-year incremental payments $Y_{i, n-i}^{(b)}$
///    (with process variance from `options.process_distribution`) for each open
///    origin $i \ge 1$.
/// 3. Append the simulated diagonal $C_{i, n-i}^{(b)} = C_{i, n-1-i} + Y_{i, n-i}^{(b)}$
///    to the observed triangle, re-estimate volume-weighted chain-ladder LDFs
///    on the extended 1-year-later triangle, and compute the updated reserve $R_i^{(1,b)}$.
/// 4. Record $\text{CDR}_i^{(b)}(1) = R_i^{(0)} - (Y_{i, n-i}^{(b)} + R_i^{(1,b)})$.
///
/// # Conventions
///
/// * **Diagonal used for projection.** The pseudo-LDFs $\hat{f}_k^{(b)}$ are
///   applied to the *observed* latest diagonal $C_{i, n-1-i}$ (conditional
///   one-year view). [`bootstrap_odp`] instead projects the full run-off from
///   the *pseudo-triangle's* latest diagonal, so the two functions are not
///   draw-for-draw comparable and their spreads differ by construction.
/// * **Origin 0 and the tail.** With `tail > 1` the oldest origin's tail
///   reserve is held at its deterministic value
///   ($R_0^{(1)} = C_{0,n-1}(\text{tail} - 1)$), so its CDR is the constant
///   $R_0^{(0)} - R_0^{(1)} = 0$; the tail factor is treated as fixed and
///   known for every origin.
/// * **Non-zero mean.** The simulated CDR is centred near zero but its sample
///   mean is not exactly zero: pseudo-LDFs are ratio estimators (biased), the
///   re-estimated LDFs are non-linear in the simulated diagonal, and Monte
///   Carlo error remains. Its standard deviation is comparable to, but not
///   identical with, the Merz & Wüthrich (2008) analytic one-year MSEP.
///
/// `options.iterations` must lie in `1..=MAX_BOOTSTRAP_ITERATIONS`
/// ([`ReservingError::InvalidIterations`] otherwise).
///
/// Successful draws are returned in their original order. The default numerics
/// reject runs that exceed the allowed fraction of failed iterations.
pub fn bootstrap_odp_cdr(
    triangle: &TriangleView<'_>,
    tail: f64,
    options: OdpBootstrapOptions,
) -> Result<OdpCdrBootstrapResult, ReservingError> {
    bootstrap_odp_cdr_with_numerics(triangle, tail, options, OdpNumerics::default())
}

/// Runs the one-year ODP CDR bootstrap with explicit numerical controls.
///
/// Set [`OdpNumerics::max_failed_fraction`] to zero when each returned draw
/// must align with the corresponding trial from another model.
pub fn bootstrap_odp_cdr_with_numerics(
    triangle: &TriangleView<'_>,
    tail: f64,
    options: OdpBootstrapOptions,
    numerics: OdpNumerics,
) -> Result<OdpCdrBootstrapResult, ReservingError> {
    validate_bootstrap_iterations(options.iterations)?;

    let fit = fit_odp_with_numerics(triangle, tail, options.monotonicity_policy, numerics)?;
    let (pool, _) = build_adjusted_residual_pool_with(
        &fit,
        options.residual_adjustment,
        options.center_residuals,
        numerics.exclude_zero_residuals,
    )?;

    let n = fit.n_origins;
    let m = n.saturating_sub(1);
    let mut rng = DeterministicRng::from_seed(options.seed);
    let mut sampler = FastIndexSampler::new(pool.len());

    let base_next_year_payments: f64 = (1..n).map(|i| fit.fitted_incremental[i * n + n - i]).sum();
    if !base_next_year_payments.is_finite() {
        return Err(ReservingError::NotFinite);
    }

    let mut simulated_total_cdr = try_sample_buffer(options.iterations)?;
    let mut simulated_total_paid = try_sample_buffer(options.iterations)?;
    let mut simulated_total_eoy_reserve = try_sample_buffer(options.iterations)?;
    let mut simulated_cdr_by_origin = try_sample_buffers(n, options.iterations)?;
    let mut scratch = OdpBootstrapScratch::for_fit(&fit);
    let inv_phi = scratch.inv_phi;
    let mut ext_ldfs = vec![1.0; m];
    let mut ext_cdfs = vec![tail; n];
    let mut next_pay = vec![0.0; n];
    let mut next_cum_diag = vec![0.0; n];
    let mut failures = BootstrapFailureTracker::default();

    // Precompute observed column sums once: each 1-year CDR draw only appends a
    // single simulated diagonal cell (i = n - 1 - k, j = k + 1) to link k.
    let mut obs_den = vec![0.0; m];
    let mut obs_num = vec![0.0; m];
    for i in 0..m {
        let row = &triangle.data[i * n..i * n + (n - i)];
        for k in 0..(n - 1 - i) {
            let c0 = row[k];
            let c1 = row[k + 1];
            if c0.is_finite() && c1.is_finite() {
                obs_den[k] += c0;
                obs_num[k] += c1;
            }
        }
    }
    let obs_diag: Vec<f64> = (0..n).map(|i| triangle.get(i, n - 1 - i)).collect();
    let r1_origin0 = obs_diag[0] * (tail - 1.0);

    for trial_idx in 0..options.iterations {
        // 1. Fused single-pass resampling + delta accumulation + LDF refit.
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

        // 2. Simulate next calendar diagonal (i + j == n) and update extended LDFs in O(n).
        let mut ext_failure: Option<&'static str> = None;
        for i in 1..n {
            let k = n - 1 - i; // link k -> k + 1 (j_next = k + 1 = n - i)
            let c_prev = obs_diag[i];
            let expected_inc = c_prev * (scratch.pseudo_ldfs[k] - 1.0);
            let sim_inc = sample_process_increment_fast(
                expected_inc,
                fit.dispersion,
                inv_phi,
                options.process_distribution,
                &mut rng,
            );
            let c_next = c_prev + sim_inc;
            next_pay[i] = sim_inc;
            next_cum_diag[i] = c_next;

            let den = obs_den[k] + c_prev;
            let num = obs_num[k] + c_next;
            if !den.is_finite() || den <= 0.0 || !num.is_finite() || num <= 0.0 {
                ext_failure = Some(
                    "extended one-year LDF numerator or denominator became non-positive or non-finite",
                );
                break;
            }
            let ext_f = num / den;
            if !ext_f.is_finite() || ext_f <= 0.0 {
                ext_failure = Some("extended one-year LDF became non-positive or non-finite");
                break;
            }
            ext_ldfs[k] = ext_f;
        }
        if let Some(reason) = ext_failure {
            failures.record(trial_idx, reason);
            continue;
        }

        // 3. Compound extended CDFs right-to-left in O(n).
        ext_cdfs[m] = tail;
        for k in (0..m).rev() {
            ext_cdfs[k] = ext_ldfs[k] * ext_cdfs[k + 1];
        }

        // 4. Compute updated reserve R^{(1)} and 1-year CDR = R^{(0)} - (Y_next + R^{(1)}) in O(n).
        let cdr0 = fit.origin_reserves[0] - r1_origin0;
        if !cdr0.is_finite() {
            failures.record(trial_idx, "simulated one-year CDR became non-finite");
            continue;
        }
        scratch.origin_reserves[0] = cdr0;
        let mut total_cdr = cdr0;
        let mut total_paid = 0.0;
        let mut total_eoy_reserve = r1_origin0;
        let mut ok = true;
        for i in 1..n {
            let j_next = n - i;
            let c_next = next_cum_diag[i];
            let r1 = c_next * (ext_cdfs[j_next] - 1.0);
            let cdr_i = fit.origin_reserves[i] - (next_pay[i] + r1);
            if !cdr_i.is_finite() {
                ok = false;
                break;
            }
            scratch.origin_reserves[i] = cdr_i;
            total_cdr += cdr_i;
            total_paid += next_pay[i];
            total_eoy_reserve += r1;
        }
        if !ok
            || !total_cdr.is_finite()
            || !total_paid.is_finite()
            || !total_eoy_reserve.is_finite()
        {
            failures.record(
                trial_idx,
                "simulated one-year CDR, payments, or closing reserve became non-finite",
            );
            continue;
        }
        simulated_total_cdr.push(total_cdr);
        simulated_total_paid.push(total_paid);
        simulated_total_eoy_reserve.push(total_eoy_reserve);
        for (origin_vec, &r) in simulated_cdr_by_origin
            .iter_mut()
            .zip(scratch.origin_reserves.iter())
        {
            origin_vec.push(r);
        }
    }

    numerics.check_failures(failures, options.iterations)?;
    let failed_iterations = failures.failed;
    if simulated_total_cdr.is_empty() {
        return Err(ReservingError::NotFinite);
    }

    let mut summary_buf = try_sample_buffer(simulated_total_cdr.len())?;
    let summary = summarize_with_scratch(&simulated_total_cdr, &mut summary_buf, true)?;
    let mut origin_summaries = Vec::with_capacity(n);
    for series in &simulated_cdr_by_origin {
        origin_summaries.push(summarize_with_scratch(series, &mut summary_buf, true)?);
    }

    Ok(OdpCdrBootstrapResult {
        base_total_reserve: fit.total_reserve,
        base_origin_reserves: fit.origin_reserves,
        base_next_year_payments,
        simulated_total_cdr,
        simulated_total_paid,
        simulated_total_eoy_reserve,
        simulated_cdr_by_origin,
        summary,
        origin_summaries,
        failed_iterations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datasets::genins;

    #[test]
    fn failure_rate_limit_includes_exact_boundary() {
        let numerics = OdpNumerics {
            max_failed_fraction: 0.29,
            ..OdpNumerics::default()
        };
        let mut tracker = BootstrapFailureTracker::default();
        for trial in 1..=29 {
            tracker.record(trial, "invalid refit");
        }
        numerics.check_failures(tracker, 100).unwrap();
        tracker.record(30, "another failure");
        assert!(matches!(
            numerics.check_failures(tracker, 100),
            Err(ReservingError::BootstrapFailureRateExceeded {
                failed: 30,
                attempted: 100,
                first_failing_trial: 1,
                first_failure_reason: "invalid refit",
                ..
            })
        ));
    }

    #[test]
    fn invalid_process_shapes_cannot_become_zero_draws() {
        // Even when the reciprocal overflows, a finite ratio is recoverable.
        let tiny = 1e-310;
        assert_eq!(process_shape(2.0 * tiny, tiny, 1.0 / tiny), 2.0);
        let mut rng = DeterministicRng::from_seed(17);
        for dist in [
            ProcessDistribution::Gamma,
            ProcessDistribution::OverDispersedPoisson,
        ] {
            for (mu, phi) in [(f64::MAX, 0.5), (-f64::MAX, 0.5), (f64::from_bits(1), 4.0)] {
                assert!(
                    !sample_process_increment_fast(mu, phi, 1.0 / phi, dist, &mut rng).is_finite()
                );
                assert!(
                    !sample_positive_process(mu.abs(), phi, 1.0 / phi, dist, &mut rng).is_finite()
                );
                assert_eq!(
                    sample_process_increment_fast(
                        mu,
                        phi,
                        1.0 / phi,
                        ProcessDistribution::None,
                        &mut rng
                    ),
                    mu
                );
            }
        }
    }

    #[test]
    fn totals_only_simulation_allocates_no_origin_series() {
        let run = simulate_odp(
            &genins().view(),
            1.0,
            OdpBootstrapOptions::shapland(101, 42),
            OdpNumerics::default(),
            false,
        )
        .unwrap();
        assert_eq!(run.totals.simulated_totals.len(), 101);
        assert_eq!(run.simulated_by_origin.capacity(), 0);
        assert_eq!(run.origin_summaries.capacity(), 0);
    }

    #[test]
    fn odp_fit_tridiagonal_matches_general_solver_to_machine_precision() {
        let tri = genins();
        let fit = fit_odp(&tri.view(), 1.05, MonotonicityPolicy::Strict).expect("fast fit");
        let general = solve_odp_general(
            fit.n_origins,
            fit.tail,
            &fit.fitted_cumulative,
            &fit.fitted_incremental,
            &fit.observed_incremental,
            1e-10,
        )
        .expect("general fit");

        assert_eq!(fit.residuals.len(), general.residuals.len());
        for (a, b) in fit.residuals.iter().zip(general.residuals.iter()) {
            assert_eq!((a.origin, a.dev), (b.origin, b.dev));
            assert!((a.leverage - b.leverage).abs() < 1e-12);
            assert!((a.raw_pearson_residual - b.raw_pearson_residual).abs() < 1e-12);
        }
        for i in 0..fit.n_origins {
            let tol = 1e-10 * (1.0 + general.analytic_origin_prediction_error[i]);
            assert!(
                (fit.analytic_origin_param_se[i] - general.analytic_origin_param_se[i]).abs() < tol
            );
            assert!(
                (fit.analytic_origin_prediction_error[i]
                    - general.analytic_origin_prediction_error[i])
                    .abs()
                    < tol
            );
        }
        assert!(
            (fit.analytic_total_param_se - general.analytic_total_param_se).abs()
                < 1e-10 * general.analytic_total_param_se
        );
    }

    #[test]
    fn short_external_residual_slice_is_rejected_without_panicking() {
        // All-positive (fast packed) path and general path with a structural zero.
        let base = genins();
        let mut flat = base.view().data.to_vec();
        flat[9] = flat[8];
        let flat = crate::types::Triangle::try_new(10, 10, flat).expect("triangle");
        for tri in [&base, &flat] {
            let fit = fit_odp(&tri.view(), 1.0, MonotonicityPolicy::Strict).expect("fit");
            let mut scratch = OdpBootstrapScratch::for_fit(&fit);
            let active = scratch.active_cell_count();
            assert_eq!(active, fit.n_observed);
            let mut rng = DeterministicRng::from_seed(7);
            for len in [0, 1, active - 1] {
                let short = vec![0.1; len];
                // Poison the scratch so stale deltas would be visible.
                scratch.cell_deltas.fill(1e300);
                let outcome = refit_pseudo_ldfs_from_slice(&short, &mut scratch);
                assert!(!outcome.valid);
                assert_eq!(outcome.failure_reason, Some(RESIDUAL_SLICE_TOO_SHORT));
                assert!(
                    run_odp_iteration_with_scratch(
                        &fit,
                        &short,
                        ProcessDistribution::Gamma,
                        &mut rng,
                        &mut scratch,
                    )
                    .is_none()
                );
            }
            let zeros = vec![0.0; active];
            let reserves = run_odp_iteration_with_scratch(
                &fit,
                &zeros,
                ProcessDistribution::None,
                &mut rng,
                &mut scratch,
            )
            .expect("full-length slice");
            let total: f64 = reserves.iter().sum();
            assert!((total - fit.total_reserve).abs() <= 1e-6 * fit.total_reserve);
        }
    }

    #[test]
    fn ziggurat_normal_and_fast_index_samplers_match_theoretical_distributions() {
        let mut rng = DeterministicRng::from_seed(1234567);
        let n = 200_000usize;
        let mut sum = 0.0;
        let mut s2 = 0.0;
        let mut s3 = 0.0;
        let mut s4 = 0.0;
        let mut tail_hits = 0usize;
        for _ in 0..n {
            let z = rng.next_standard_normal();
            sum += z;
            let z2 = z * z;
            s2 += z2;
            s3 += z2 * z;
            s4 += z2 * z2;
            if z.abs() >= actuarial_core::rng::ZIG_NORM_R {
                tail_hits += 1;
            }
        }
        let nf = n as f64;
        let mean = sum / nf;
        let var = s2 / nf - mean * mean;
        let skew = s3 / nf;
        let kurt = s4 / nf;
        assert!(mean.abs() < 0.01, "mean={mean}");
        assert!((var - 1.0).abs() < 0.015, "var={var}");
        assert!(skew.abs() < 0.03, "skew={skew}");
        assert!((kurt - 3.0).abs() < 0.08, "kurt={kurt}");
        // P(|Z| >= 3.654153) ≈ 2.58e-4 => ~52 hits in 200k.
        assert!((20..=100).contains(&tail_hits), "tail_hits={tail_hits}");

        // FastIndexSampler uniformity on bound = 53 (16-bit Lemire) and 1500 (32-bit Lemire).
        let mut counts53 = [0usize; 53];
        let mut s53 = FastIndexSampler::new(53);
        for _ in 0..53_000 {
            counts53[s53.next(&mut rng)] += 1;
        }
        let chi2: f64 = counts53
            .iter()
            .map(|&c| {
                let d = c as f64 - 1000.0;
                d * d / 1000.0
            })
            .sum();
        assert!(chi2 < 100.0, "chi2(df=52)={chi2}");

        let mut s1500 = FastIndexSampler::new(1500);
        for _ in 0..5_000 {
            assert!(s1500.next(&mut rng) < 1500);
        }
    }

    #[test]
    fn gamma_and_poisson_samplers_match_theoretical_moments() {
        let mut rng = DeterministicRng::from_seed(42069);
        let n = 40_000usize;

        for &(shape, scale) in &[(0.4, 2.5), (3.5, 10.0), (25.0, 50.0)] {
            let samples: Vec<f64> = (0..n).map(|_| rng.sample_gamma(shape, scale)).collect();
            let mean = samples.iter().sum::<f64>() / n as f64;
            let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
            let expected_mean = shape * scale;
            let expected_var = shape * scale * scale;
            assert!(
                (mean - expected_mean).abs() / expected_mean < 0.03,
                "gamma({shape},{scale}) mean={mean} expected={expected_mean}"
            );
            assert!(
                (var - expected_var).abs() / expected_var < 0.08,
                "gamma({shape},{scale}) var={var} expected={expected_var}"
            );
        }

        for &lambda in &[0.7, 9.5, 10.0, 12.0, 20.0, 45.0, 300.0] {
            let samples: Vec<f64> = (0..n).map(|_| rng.sample_poisson(lambda)).collect();
            let mean = samples.iter().sum::<f64>() / n as f64;
            let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
            assert!(
                (mean - lambda).abs() / lambda < 0.03,
                "poisson({lambda}) mean={mean}"
            );
            assert!(
                (var - lambda).abs() / lambda < 0.06,
                "poisson({lambda}) var={var}"
            );
        }
    }
}
