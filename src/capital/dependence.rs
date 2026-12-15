//! Multi-line portfolio dependence: Iman–Conover rank reordering and
//! synchronized multi-line ODP bootstrapping.
//!
//! Implements two distinct dependence integration points from primary
//! actuarial literature:
//!
//! * **Iman–Conover (1982) / Mildenhall (2006)** — *Correlation and Aggregate
//!   Loss Distributions With an Emphasis on the Iman–Conover Method*, CAS
//!   Winter 2006 Forum, pp. 43–82. Post-simulation batch permutation that
//!   induces target rank correlation across marginal scenario vectors while
//!   preserving each empirical marginal distribution exactly. Returns whole-
//!   scenario index permutations so multi-origin and multi-line scenario
//!   records move coherently.
//! * **Synchronized ODP Bootstrap** — Kirschner, Kerley & Isaacs (2002),
//!   *Two Approaches to Calculating Correlated Reserve Indications Across
//!   Multiple Lines of Business*, CAS Forum, pp. 211–246; Shapland (2016),
//!   CAS Monograph No. 4, §9. Samples a single shared triangle coordinate map
//!   per iteration across aligned lines of business so empirical calendar/
//!   residual cross-line dependence is preserved during parameter resampling.

use crate::capital::correlation::{
    PreparedCorrelation, correlation_matrix, prepare_latent_correlation, rank_match_reorder,
    validate_and_convert_correlation_matrix,
};
use crate::capital::reserve_distribution::{
    ReserveDistribution, ReserveDistributionSummary, summarize_with_scratch,
};
use crate::error::ReservingError;
use crate::linalg::solve_upper_transpose_into;
use crate::stochastic::bootstrap_odp::{
    BootstrapFailureTracker, DeterministicRng, OdpBootstrapOptions, OdpBootstrapScratch, OdpFit,
    OdpNumerics, ProcessDistribution, ResidualAdjustment, build_adjusted_residual_pool_with,
    cholesky_lower, fit_odp_with_numerics, run_odp_iteration_with_scratch, try_sample_buffer,
    try_sample_buffers,
};
use crate::types::{Triangle, TriangleView};
use crate::validate::MonotonicityPolicy;

pub use crate::capital::copulas::{
    CopulaSampleResult, GumbelHac, GumbelHacCluster, apply_copula_reordering,
    clayton_copula_sample, clayton_lower_tail_dependence, clayton_theta_from_tau,
    gumbel_copula_sample, gumbel_theta_from_tau, gumbel_upper_tail_dependence, student_t_cdf,
    student_t_copula_sample, student_t_copula_sample_with_repair, student_t_tail_dependence,
};
pub use crate::capital::correlation::{
    CorrelationRepair, CorrelationType, HighamOptions, NearestCorrelationResult,
    nearest_correlation_matrix, pearson_correlation, repair_correlation_matrix,
    spearman_correlation,
};
/// Inverse standard normal CDF; the canonical implementation lives in
/// [`crate::special`] (re-exported here for existing crate-internal callers).
pub(crate) use crate::special::inv_normal_cdf;

#[derive(serde::Deserialize)]
struct ImanConoverResultRepr {
    n_scenarios: usize,
    n_variables: usize,
    permutations: Vec<Vec<usize>>,
    reordered_columns: Vec<Vec<f64>>,
    effective_latent_correlation: Vec<f64>,
    #[serde(deserialize_with = "crate::types::deserialize_vec_f64_null_as_nan")]
    achieved_spearman: Vec<f64>,
    #[serde(deserialize_with = "crate::types::deserialize_vec_f64_null_as_nan")]
    achieved_pearson: Vec<f64>,
    #[serde(default)]
    repair_frobenius_distance: Option<f64>,
}

/// Output of [`iman_conover`] batch rank reordering.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "ImanConoverResultRepr")]
pub struct ImanConoverResult {
    /// Number of scenarios `N`.
    pub n_scenarios: usize,
    /// Number of correlated variables/lines `K`.
    pub n_variables: usize,
    /// Whole-scenario permutations: `permutations[col][row]` is the original
    /// scenario index placed into output position `row` for variable `col`.
    pub permutations: Vec<Vec<usize>>,
    /// Reordered marginal columns preserving exact empirical multisets.
    pub reordered_columns: Vec<Vec<f64>>,
    /// Row-major `K × K` effective latent Gaussian correlation matrix `S`.
    pub effective_latent_correlation: Vec<f64>,
    /// Row-major `K × K` achieved empirical Spearman rank correlation matrix.
    /// Undefined off-diagonal entries are `NaN` (`null` in JSON).
    #[serde(deserialize_with = "crate::types::deserialize_vec_f64_null_as_nan")]
    pub achieved_spearman: Vec<f64>,
    /// Row-major `K × K` achieved empirical monetary Pearson correlation matrix.
    /// Undefined off-diagonal entries are `NaN` (`null` in JSON).
    #[serde(deserialize_with = "crate::types::deserialize_vec_f64_null_as_nan")]
    pub achieved_pearson: Vec<f64>,
    /// Frobenius distance `‖S_repaired − S_target‖_F` when the latent target was
    /// repaired under [`CorrelationRepair::Higham`]; `None` when no repair was applied.
    #[serde(default)]
    pub repair_frobenius_distance: Option<f64>,
}

impl TryFrom<ImanConoverResultRepr> for ImanConoverResult {
    type Error = ReservingError;

    fn try_from(r: ImanConoverResultRepr) -> Result<Self, Self::Error> {
        if r.reordered_columns.len() != r.n_variables
            || r.permutations.len() != r.n_variables
            || (r.n_variables == 0 && r.n_scenarios != 0)
            || r.reordered_columns
                .iter()
                .any(|col| col.len() != r.n_scenarios)
            || r.permutations.iter().any(|p| p.len() != r.n_scenarios)
        {
            return Err(ReservingError::ShapeMismatch);
        }
        Ok(Self {
            n_scenarios: r.n_scenarios,
            n_variables: r.n_variables,
            permutations: r.permutations,
            reordered_columns: r.reordered_columns,
            effective_latent_correlation: r.effective_latent_correlation,
            achieved_spearman: r.achieved_spearman,
            achieved_pearson: r.achieved_pearson,
            repair_frobenius_distance: r.repair_frobenius_distance,
        })
    }
}

impl ImanConoverResult {
    /// Borrow reordered scenario samples for variable `index` as a [`ReserveDistribution`].
    #[inline]
    pub fn line_distribution(&self, index: usize) -> Option<ReserveDistribution<'_>> {
        self.reordered_columns
            .get(index)
            .map(|col| ReserveDistribution::new(col))
    }

    /// Compute the row-wise portfolio aggregate across all correlated variables (`Σ_k col[k][row]`).
    pub fn aggregate_totals(&self) -> Vec<f64> {
        let n = self
            .reordered_columns
            .first()
            .map_or(0, Vec::len)
            .min(self.n_scenarios);
        let mut totals = vec![0.0; n];
        for col in &self.reordered_columns {
            for (dst, &val) in totals.iter_mut().zip(col.iter()) {
                *dst += val;
            }
        }
        totals
    }

    /// Achieved empirical Spearman rank correlation between variables `i` and `j`
    /// (`NaN` when either index is out of range).
    #[inline]
    pub fn achieved_spearman_at(&self, i: usize, j: usize) -> f64 {
        matrix_entry(&self.achieved_spearman, self.n_variables, i, j)
    }

    /// Achieved empirical Pearson correlation between variables `i` and `j`
    /// (`NaN` when either index is out of range).
    #[inline]
    pub fn achieved_pearson_at(&self, i: usize, j: usize) -> f64 {
        matrix_entry(&self.achieved_pearson, self.n_variables, i, j)
    }
}

/// Eligible and full residual coordinate sets of one line (synchronized bootstrap).
type CoordSignature = (Vec<(usize, usize)>, Vec<(usize, usize)>);

/// Maximum `iterations` accepted by the synchronized ODP bootstrap (10⁸).
pub const SYNCHRONIZED_MAX_ITERATIONS: usize = 100_000_000;

/// Row-major `k × k` entry `(i, j)`, or `NaN` when out of range.
#[inline]
fn matrix_entry(matrix: &[f64], k: usize, i: usize, j: usize) -> f64 {
    if i >= k || j >= k {
        return f64::NAN;
    }
    i.checked_mul(k)
        .and_then(|row| row.checked_add(j))
        .and_then(|idx| matrix.get(idx))
        .copied()
        .unwrap_or(f64::NAN)
}

/// Output of [`synchronized_odp_bootstrap`] across `K` aligned lines of business.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SynchronizedBootstrapResult {
    /// Underlying ODP fits per line.
    pub line_fits: Vec<OdpFit>,
    /// Simulated total reserves per line: `line_totals[line][iter]`.
    pub line_totals: Vec<Vec<f64>>,
    /// Coherent portfolio aggregate reserves: `aggregate_totals[iter] = Σ_k line_totals[k][iter]`.
    pub aggregate_totals: Vec<f64>,
    /// Standalone reserve distribution summary for each line.
    pub line_summaries: Vec<ReserveDistributionSummary>,
    /// Correlated portfolio reserve distribution summary.
    pub aggregate_summary: ReserveDistributionSummary,
    /// Sum of standalone line standard deviations minus correlated portfolio
    /// standard deviation (`>= 0` under diversification).
    pub std_dev_diversification_benefit: f64,
    /// Row-major `K × K` empirical Spearman rank correlation of simulated line reserves.
    /// Undefined off-diagonal entries are `NaN` (`null` in JSON).
    #[serde(deserialize_with = "crate::types::deserialize_vec_f64_null_as_nan")]
    pub achieved_spearman: Vec<f64>,
    /// Row-major `K × K` empirical Pearson correlation of simulated line reserves.
    /// Undefined off-diagonal entries are `NaN` (`null` in JSON).
    #[serde(deserialize_with = "crate::types::deserialize_vec_f64_null_as_nan")]
    pub achieved_pearson: Vec<f64>,
    /// Count of rejected joint iterations (any line failing refit rejects the joint draw).
    pub failed_iterations: usize,
}

impl SynchronizedBootstrapResult {
    /// Borrow the correlated portfolio aggregate reserve distribution.
    #[inline]
    pub fn aggregate_distribution(&self) -> ReserveDistribution<'_> {
        ReserveDistribution::new(&self.aggregate_totals)
    }

    /// Borrow the standalone simulated reserve distribution for line `index`.
    #[inline]
    pub fn line_distribution(&self, index: usize) -> Option<ReserveDistribution<'_>> {
        self.line_totals
            .get(index)
            .map(|col| ReserveDistribution::new(col))
    }

    /// Coherent TVaR diversification benefit at level `p in [0, 1]`:
    /// `Σ_k TVaR_p(line_k) - TVaR_p(aggregate)` (`>= 0` by TVaR subadditivity).
    pub fn tvar_diversification_benefit(&self, p: f64) -> Result<f64, ReservingError> {
        let mut standalone_sum = 0.0;
        for line in &self.line_totals {
            standalone_sum += ReserveDistribution::new(line).tvar(p)?;
        }
        let aggregate_tvar = self.aggregate_distribution().tvar(p)?;
        Ok(standalone_sum - aggregate_tvar)
    }

    /// Achieved empirical Spearman rank correlation between lines `i` and `j`
    /// (`NaN` when either index is out of range).
    #[inline]
    pub fn achieved_spearman_at(&self, i: usize, j: usize) -> f64 {
        matrix_entry(&self.achieved_spearman, self.line_totals.len(), i, j)
    }

    /// Achieved empirical Pearson correlation between lines `i` and `j`
    /// (`NaN` when either index is out of range).
    #[inline]
    pub fn achieved_pearson_at(&self, i: usize, j: usize) -> f64 {
        matrix_entry(&self.achieved_pearson, self.line_totals.len(), i, j)
    }
}

#[derive(Debug, Clone, Copy)]
enum TargetCorrelation<'a> {
    None,
    Matrix(&'a [f64]),
    Equicorrelated(f64),
}

/// Ergonomic builder for Mildenhall (2006) / Iman–Conover (1982) whole-scenario rank reordering.
#[derive(Debug, Clone, Copy)]
pub struct ImanConover<'a> {
    columns: &'a [&'a [f64]],
    target: TargetCorrelation<'a>,
    corr_type: CorrelationType,
    seed: u64,
}

impl<'a> ImanConover<'a> {
    /// Start configuring an Iman–Conover rank reordering over `columns` (`K >= 2`).
    #[inline]
    pub const fn new(columns: &'a [&'a [f64]]) -> Self {
        Self {
            columns,
            target: TargetCorrelation::None,
            corr_type: CorrelationType::LatentGaussian,
            seed: 42,
        }
    }

    /// Set an explicit row-major `K × K` target correlation matrix.
    #[inline]
    pub const fn correlation_matrix(mut self, matrix: &'a [f64]) -> Self {
        self.target = TargetCorrelation::Matrix(matrix);
        self
    }

    /// Set an equicorrelated `K × K` target matrix (`1.0` on diagonal, `rho` off-diagonal).
    #[inline]
    pub const fn equicorrelated(mut self, rho: f64) -> Self {
        self.target = TargetCorrelation::Equicorrelated(rho);
        self
    }

    /// Set how target correlations are interpreted (`LatentGaussian` | `SpearmanTarget` | `KendallTarget`).
    #[inline]
    pub const fn correlation_type(mut self, corr_type: CorrelationType) -> Self {
        self.corr_type = corr_type;
        self
    }

    /// Set the deterministic PRNG seed for tie-breaking / van der Waerden shuffling.
    #[inline]
    pub const fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Execute the Iman–Conover rank reordering.
    pub fn run(self) -> Result<ImanConoverResult, ReservingError> {
        let k = self.columns.len();
        match self.target {
            TargetCorrelation::None => Err(ReservingError::InvalidParameter(
                "ImanConover requires .correlation_matrix(...) or .equicorrelated(...)",
            )),
            TargetCorrelation::Matrix(matrix) => {
                iman_conover(self.columns, matrix, self.corr_type, self.seed)
            }
            TargetCorrelation::Equicorrelated(rho) => {
                let mut matrix = vec![rho; k * k];
                for i in 0..k {
                    matrix[i * k + i] = 1.0;
                }
                iman_conover(self.columns, &matrix, self.corr_type, self.seed)
            }
        }
    }
}

/// Ergonomic builder for Kirschner–Kerley–Isaacs (2002) synchronized multi-line ODP bootstrapping.
#[derive(Debug, Clone, Copy)]
pub struct SynchronizedBootstrap<'a> {
    triangles: &'a [&'a Triangle],
    tails: Option<&'a [f64]>,
    options: OdpBootstrapOptions,
    numerics: OdpNumerics,
}

impl<'a> SynchronizedBootstrap<'a> {
    /// Start configuring a synchronized multi-line ODP bootstrap across `triangles` (`K >= 2`).
    ///
    /// Defaults to `tail = 1.0` for every line, England & Verrall options (`1000`
    /// iterations), and `MonotonicityPolicy::AllowNegativeIncrements`.
    #[inline]
    pub fn new(triangles: &'a [&'a Triangle]) -> Self {
        let options = OdpBootstrapOptions {
            monotonicity_policy: MonotonicityPolicy::default(),
            ..OdpBootstrapOptions::default()
        };
        Self {
            triangles,
            tails: None,
            options,
            numerics: OdpNumerics::default(),
        }
    }

    /// Set per-line tail factors (length must match `triangles.len()`; defaults to `1.0` per line).
    #[inline]
    pub const fn tails(mut self, tails: &'a [f64]) -> Self {
        self.tails = Some(tails);
        self
    }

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

    /// Number of joint bootstrap simulation iterations.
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

    /// Whether to center eligible adjusted residuals to zero mean before resampling.
    #[inline]
    pub fn center_residuals(mut self, center: bool) -> Self {
        self.options.center_residuals = center;
        self
    }

    /// Override the [`MonotonicityPolicy`] for all lines.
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

    /// Override the numerical controls and joint failed-iteration tolerance.
    pub const fn numerics(mut self, numerics: OdpNumerics) -> Self {
        self.numerics = numerics;
        self
    }

    /// Execute the synchronized multi-line ODP bootstrap.
    pub fn run(self) -> Result<SynchronizedBootstrapResult, ReservingError> {
        let views = self
            .triangles
            .iter()
            .map(|t| t.staircase_view())
            .collect::<Result<Vec<_>, _>>()?;
        let default_tails;
        let tails = if let Some(t) = self.tails {
            t
        } else {
            default_tails = vec![1.0; views.len()];
            &default_tails
        };
        synchronized_odp_bootstrap_with_numerics(&views, tails, self.options, self.numerics)
    }
}

// ===========================================================================
// Iman–Conover (1982) / Mildenhall (2006) Batch Rank Permutation
// ===========================================================================

/// Apply Iman–Conover (1982) batch rank reordering following Mildenhall (2006,
/// CAS Winter Forum, pp. 43–50).
///
/// * Preserves each column's empirical marginal multiset **exactly**.
/// * Induces the positive-definite target correlation matrix `target_corr`
///   (row-major `K × K`) on van der Waerden normal reference scores without
///   explicitly inverting triangular Cholesky factors (`F · A = C`).
/// * Returns whole-scenario [`ImanConoverResult::permutations`] so callers can
///   move full multi-origin / multi-layer scenario structures coherently.
/// * Rejects non-positive-definite targets (equivalent to
///   [`iman_conover_with_repair`] with [`CorrelationRepair::Reject`]).
pub fn iman_conover(
    columns: &[&[f64]],
    target_corr: &[f64],
    corr_type: CorrelationType,
    seed: u64,
) -> Result<ImanConoverResult, ReservingError> {
    iman_conover_with_repair(
        columns,
        target_corr,
        corr_type,
        seed,
        CorrelationRepair::Reject,
    )
}

/// [`iman_conover`] with an explicit [`CorrelationRepair`] policy for
/// non-positive-definite latent targets. Under [`CorrelationRepair::Higham`]
/// the repair magnitude is reported in
/// [`ImanConoverResult::repair_frobenius_distance`].
///
/// Ties within each marginal column are broken with the seeded RNG (see
/// [`crate::capital::correlation`] rank-matching tie policy) because the
/// returned whole-scenario permutations expose which tied source row fills
/// each slot.
pub fn iman_conover_with_repair(
    columns: &[&[f64]],
    target_corr: &[f64],
    corr_type: CorrelationType,
    seed: u64,
    repair: CorrelationRepair,
) -> Result<ImanConoverResult, ReservingError> {
    let k = columns.len();
    if k < 2 {
        return Err(ReservingError::InvalidParameter(
            "Iman-Conover requires at least 2 variables",
        ));
    }
    let n = columns[0].len();
    if n <= k {
        return Err(ReservingError::InvalidParameter(
            "Iman-Conover requires more scenarios than variables (N > K)",
        ));
    }
    for col in columns {
        if col.len() != n {
            return Err(ReservingError::ShapeMismatch);
        }
        if col.iter().any(|v| !v.is_finite()) {
            return Err(ReservingError::NotFinite);
        }
    }

    let latent = validate_and_convert_correlation_matrix(target_corr, k, corr_type)?;
    // S = L_S * L_S^T => upper-triangular C = L_S^T satisfies S = C^T * C.
    let (s, l_s, repair_frobenius_distance): PreparedCorrelation =
        prepare_latent_correlation(latent, k, repair)?;

    // Build centered, unit-variance van der Waerden normal scores.
    let mut base_scores: Vec<f64> = (0..n)
        .map(|r| inv_normal_cdf((r as f64 + 1.0) / (n as f64 + 1.0)))
        .collect();
    let mean_z = base_scores.iter().sum::<f64>() / n as f64;
    let var_z = base_scores
        .iter()
        .map(|z| (z - mean_z).powi(2))
        .sum::<f64>()
        / (n as f64 - 1.0);
    let sd_z = var_z.sqrt();
    for z in &mut base_scores {
        *z = (*z - mean_z) / sd_z;
    }

    // Construct shuffled N × K score matrix M with positive-definite empirical correlation E.
    let mut rng = DeterministicRng::from_seed(seed);
    let mut m_cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut l_e_opt = None;
    for _attempt in 0..16 {
        m_cols.clear();
        for _ in 0..k {
            let mut col = base_scores.clone();
            // Fisher–Yates shuffle.
            for i in (1..n).rev() {
                let j = rng.next_index(i + 1);
                col.swap(i, j);
            }
            m_cols.push(col);
        }
        let e = correlation_matrix(&m_cols, false);
        if let Ok(l_e) = cholesky_lower(&e, k) {
            l_e_opt = Some(l_e);
            break;
        }
    }
    let l_e = l_e_opt.ok_or(ReservingError::InvalidParameter(
        "failed to generate full-rank normal score matrix E",
    ))?;

    // Solve F * A = C column-by-column where F = L_E^T and C = L_S^T.
    // Store A column-major as a_cols[j][i] = A[i, j].
    let mut a_cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    for col_j in 0..k {
        let mut c_col = vec![0.0; k];
        for row_i in 0..=col_j {
            // C[row_i, col_j] = L_S[col_j, row_i].
            c_col[row_i] = l_s[col_j * k + row_i];
        }
        let mut a_col = vec![0.0; k];
        solve_upper_transpose_into(&l_e, k, &c_col, &mut a_col);
        a_cols.push(a_col);
    }

    // Form T = M * A and reorder each input column to match the rank order of T[:, col].
    let mut permutations = Vec::with_capacity(k);
    let mut reordered_columns = Vec::with_capacity(k);
    let mut t_col = vec![0.0; n];

    for col_j in 0..k {
        let a_col = &a_cols[col_j];
        t_col.fill(0.0);
        for p in 0..k {
            let ap = a_col[p];
            if ap != 0.0 {
                for (dst, &mp) in t_col.iter_mut().zip(m_cols[p].iter()) {
                    *dst += mp * ap;
                }
            }
        }
        let (perm, reordered) = rank_match_reorder(columns[col_j], &t_col, Some(&mut rng));
        permutations.push(perm);
        reordered_columns.push(reordered);
    }

    let achieved_spearman = correlation_matrix(&reordered_columns, true);
    let achieved_pearson = correlation_matrix(&reordered_columns, false);

    Ok(ImanConoverResult {
        n_scenarios: n,
        n_variables: k,
        permutations,
        reordered_columns,
        effective_latent_correlation: s,
        achieved_spearman,
        achieved_pearson,
        repair_frobenius_distance,
    })
}

// ===========================================================================
// Synchronized Multi-Line ODP Bootstrap (Kirschner, Kerley & Isaacs 2002)
// ===========================================================================

/// Run a synchronized multi-line ODP bootstrap across `K >= 2` aligned loss
/// triangles (Kirschner, Kerley & Isaacs 2002; Shapland 2016, §9).
///
/// On each bootstrap draw, one shared triangle coordinate resampling map is
/// drawn and applied identically to every line, pulling each line's own
/// adjusted Pearson residual from the same `(origin, dev)` source location.
/// Requires identical square dimensions and aligned eligible residual pools
/// across all lines; mismatched geometry or missing pairs fail explicitly.
/// The default numerical policy rejects runs with more than 1% failed joint draws.
pub fn synchronized_odp_bootstrap(
    triangles: &[TriangleView<'_>],
    tails: &[f64],
    options: OdpBootstrapOptions,
) -> Result<SynchronizedBootstrapResult, ReservingError> {
    synchronized_odp_bootstrap_with_numerics(triangles, tails, options, OdpNumerics::default())
}

/// Run the synchronized ODP bootstrap with explicit numerical controls.
///
/// A draw rejected for any line is omitted from every line. Set
/// [`OdpNumerics::max_failed_fraction`] to zero for exact alignment with
/// individually indexed scenarios from other models.
pub fn synchronized_odp_bootstrap_with_numerics(
    triangles: &[TriangleView<'_>],
    tails: &[f64],
    options: OdpBootstrapOptions,
    numerics: OdpNumerics,
) -> Result<SynchronizedBootstrapResult, ReservingError> {
    numerics.validate()?;
    // Result vectors are pre-sized by `iterations`; bound it so a huge value
    // returns an error instead of aborting on allocation.
    if options.iterations == 0 || options.iterations > SYNCHRONIZED_MAX_ITERATIONS {
        return Err(ReservingError::InvalidIterations);
    }
    let k = triangles.len();
    if k < 2 {
        return Err(ReservingError::InvalidParameter(
            "synchronized ODP bootstrap requires at least 2 triangles",
        ));
    }
    if tails.len() != k {
        return Err(ReservingError::ShapeMismatch);
    }

    let n0 = triangles[0].n_origins;
    for t in triangles {
        if t.n_origins != n0 || t.n_devs != n0 {
            return Err(ReservingError::ShapeMismatch);
        }
    }

    let mut line_fits = Vec::with_capacity(k);
    let mut pools = Vec::with_capacity(k);
    let mut coord_signature: Option<CoordSignature> = None;
    let exclude_saturated = numerics.exclude_zero_residuals
        || options.residual_adjustment == ResidualAdjustment::HatMatrixLeverage;

    for (t, &tail) in triangles.iter().zip(tails.iter()) {
        let fit = fit_odp_with_numerics(t, tail, options.monotonicity_policy, numerics)?;
        let coords: Vec<_> = fit
            .residuals
            .iter()
            .filter(|r| !(exclude_saturated && r.saturated))
            .map(|r| (r.origin, r.dev))
            .collect();
        // Every line must expose the same *full* active cell set (not only the
        // eligible, non-saturated one): the shared residual slice is sized
        // from line 0's observed-cell count and replayed into every line.
        let all_coords: Vec<_> = fit.residuals.iter().map(|r| (r.origin, r.dev)).collect();
        if let Some((ref expected, ref expected_all)) = coord_signature {
            if &coords != expected || &all_coords != expected_all {
                return Err(ReservingError::InvalidParameter(
                    "synchronized bootstrap requires identical residual coordinates across lines",
                ));
            }
        } else {
            coord_signature = Some((coords, all_coords));
        }
        let (pool, _) = build_adjusted_residual_pool_with(
            &fit,
            options.residual_adjustment,
            options.center_residuals,
            numerics.exclude_zero_residuals,
        )?;
        line_fits.push(fit);
        pools.push(pool);
    }

    let pool_len = pools[0].len();
    let n_obs = line_fits[0].n_observed;
    if line_fits.iter().any(|f| f.n_observed != n_obs) {
        return Err(ReservingError::InvalidParameter(
            "synchronized bootstrap requires the same observed-cell count across lines",
        ));
    }
    let mut rng = DeterministicRng::from_seed(options.seed);

    let mut line_totals = try_sample_buffers(k, options.iterations)?;
    let mut aggregate_totals = try_sample_buffer(options.iterations)?;
    let mut shared_indices = vec![0usize; n_obs];
    let mut line_residuals = vec![0.0; n_obs];
    let mut scratches: Vec<OdpBootstrapScratch> =
        line_fits.iter().map(OdpBootstrapScratch::for_fit).collect();
    let mut draw_totals = vec![0.0; k];
    let mut failures = BootstrapFailureTracker::default();

    for trial_idx in 0..options.iterations {
        for slot in &mut shared_indices {
            *slot = rng.next_index(pool_len);
        }
        let mut failure_reason: Option<&'static str> = None;
        for line in 0..k {
            for (dst, &pool_idx) in line_residuals.iter_mut().zip(shared_indices.iter()) {
                *dst = pools[line][pool_idx];
            }
            if let Some(origin_res) = run_odp_iteration_with_scratch(
                &line_fits[line],
                &line_residuals,
                options.process_distribution,
                &mut rng,
                &mut scratches[line],
            ) {
                let tot: f64 = origin_res.iter().sum();
                if tot.is_finite() {
                    draw_totals[line] = tot;
                } else {
                    failure_reason = Some("line simulated reserve total became non-finite");
                    break;
                }
            } else {
                failure_reason = Some("pseudo-triangle LDF or projected reserve became invalid");
                break;
            }
        }
        if let Some(reason) = failure_reason {
            failures.record(trial_idx, reason);
        } else {
            let agg: f64 = draw_totals.iter().sum();
            if agg.is_finite() {
                aggregate_totals.push(agg);
                for (line, &tot) in draw_totals.iter().enumerate() {
                    line_totals[line].push(tot);
                }
            } else {
                failures.record(trial_idx, "aggregate simulated reserve became non-finite");
            }
        }
    }

    numerics.check_failures(failures, options.iterations)?;
    let failed_iterations = failures.failed;
    if aggregate_totals.is_empty() {
        return Err(ReservingError::NotFinite);
    }

    let mut summary_buf = try_sample_buffer(aggregate_totals.len())?;
    let mut line_summaries = Vec::with_capacity(k);
    for series in &line_totals {
        line_summaries.push(summarize_with_scratch(series, &mut summary_buf, true)?);
    }
    let aggregate_summary = summarize_with_scratch(&aggregate_totals, &mut summary_buf, true)?;
    let sum_standalone_sd: f64 = line_summaries.iter().map(|s| s.std_dev).sum();
    let std_dev_diversification_benefit = sum_standalone_sd - aggregate_summary.std_dev;
    let achieved_spearman = correlation_matrix(&line_totals, true);
    let achieved_pearson = correlation_matrix(&line_totals, false);

    Ok(SynchronizedBootstrapResult {
        line_fits,
        line_totals,
        aggregate_totals,
        line_summaries,
        aggregate_summary,
        std_dev_diversification_benefit,
        achieved_spearman,
        achieved_pearson,
        failed_iterations,
    })
}
