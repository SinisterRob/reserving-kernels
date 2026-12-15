//! Age-to-age development factors and CDF construction.
//!
//! This module is the Section 2 bridge:
//!
//! ```text
//! cumulative triangle -> selected age-to-age LDFs -> CDFs -> maturity %
//! ```
//!
//! Three layers, all in this file:
//!
//! * **L0 columnar kernels** — operate on flat row-major slices and
//!   caller-provided output buffers (e.g. [`volume_weighted_ldfs`],
//!   [`cdfs_from_ldfs`]). Used by the WASM hot path and the columnar Mack /
//!   Brosius engines.
//! * **L1 view convenience** — take a [`TriangleView`] and return owned
//!   `Vec<f64>` (e.g. [`volume_weighted`], [`simple_average`],
//!   [`cdf_from_ldf`]). Used by tests, the unchecked WASM path, and the
//!   internal raw projection helpers.
//! * **L2 service / engine** — validated entry points returning a typed
//!   [`DevelopmentFactors`] result (see [`DevelopmentFactorEngine`]).
//!
//! Input is a row-major cumulative triangle; unobserved cells are `NaN`.
//! Each LDF vector has length `n − 1`; the trailing tail factor (dev `n − 1`
//! → ultimate) is supplied by the caller.

use crate::deterministic::averaging::{self, LinkSums, accumulate, corrected_ratio};
use crate::error::ReservingError;
use crate::types::TriangleView;
use crate::validate::{
    MonotonicityPolicy, validate_cdfs, validate_monotone_cumulative,
    validate_positive_finite_slice, validate_tail_with_policy, validate_triangle,
};

// ===========================================================================
// Types
// ===========================================================================

/// Selected development factor family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum LdfSelectionMethod {
    /// Volume-weighted link ratios.
    VolumeWeighted,
    /// Simple average link ratios.
    SimpleAverage,
    /// Median link ratios.
    Median,
    /// Exclude the single highest and lowest individual ratio when possible.
    ExHiLo,
    /// Volume-weighted link ratios restricted to the most recent `last_n` origins.
    LastNVolumeWeighted {
        /// Number of most recent origins to include.
        last_n: usize,
    },
    /// Simple-average link ratios restricted to the most recent `last_n` origins.
    LastNSimpleAverage {
        /// Number of most recent origins to include.
        last_n: usize,
    },
    /// Geometric average of positive individual link ratios.
    Geometric,
    /// Caller-selected link ratios. Carries no factor values, so computed
    /// selectors (e.g. [`DevelopmentFactorEngine::select_with_policy`]) reject
    /// it; supply explicit factors via [`DevelopmentFactorEngine::from_selected_ldfs`].
    Selected,
}

/// Selected age-to-age factors and cumulative development factors.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct DevelopmentFactors {
    /// Selected age-to-age LDFs, length `n_dev - 1`.
    pub ldfs: Vec<f64>,
    /// CDFs by development age, length `n_dev`.
    pub cdfs: Vec<f64>,
    /// Tail factor from the final development age to ultimate.
    pub tail: f64,
}

impl DevelopmentFactors {
    /// Construct validated [`DevelopmentFactors`] directly from caller-selected LDFs
    /// with no tail (`tail = 1.0`). Chain [`.with_tail(...)`](Self::with_tail) to
    /// apply a fixed or fitted tail factor.
    pub fn from_ldfs(ldfs: Vec<f64>) -> Result<Self, ReservingError> {
        if ldfs.is_empty() {
            return Err(ReservingError::ShapeMismatch);
        }
        crate::validate::validate_positive_finite_slice(&ldfs, "LDF")?;
        let cdfs = cdf_from_ldf(&ldfs, 1.0);
        validate_cdfs(&cdfs, "CDF")?;
        Ok(Self {
            ldfs,
            cdfs,
            tail: 1.0,
        })
    }

    /// Percent mature/reported at each development age, `1 / cdf[j]`.
    pub fn maturity_percentages(&self) -> Vec<f64> {
        self.cdfs
            .iter()
            .map(|&cdf| if cdf > 0.0 { 1.0 / cdf } else { f64::NAN })
            .collect()
    }

    /// Apply a fixed or parametric [`crate::deterministic::tail::Tail`] and recompute CDFs.
    ///
    /// Supports `Tail::None`, `Tail::Fixed(f64)` (or a bare `f64`), `Tail::Bondy`,
    /// `Tail::GeneralizedBondy`, `Tail::Exponential`, `Tail::InversePower`, and
    /// `Tail::Weibull`.
    ///
    /// A fixed tail must be `>= 1.0` (strict policy). For factors selected under
    /// [`MonotonicityPolicy::AllowNegativeIncrements`] (e.g. incurred triangles
    /// with case releases), use [`Self::with_tail_and_policy`] to accept a
    /// positive tail below `1.0`.
    pub fn with_tail(
        self,
        tail: impl Into<crate::deterministic::tail::Tail>,
    ) -> Result<Self, ReservingError> {
        self.with_tail_and_policy(tail, MonotonicityPolicy::Strict)
    }

    /// [`Self::with_tail`] validating a fixed tail under `policy`
    /// (`AllowNegativeIncrements` accepts `0 < tail < 1`).
    pub fn with_tail_and_policy(
        mut self,
        tail: impl Into<crate::deterministic::tail::Tail>,
        policy: MonotonicityPolicy,
    ) -> Result<Self, ReservingError> {
        let resolved_tail = tail.into().resolve_with_policy(&self.ldfs, policy)?;
        let cdfs = cdf_from_ldf(&self.ldfs, resolved_tail);
        validate_cdfs(&cdfs, "CDF")?;
        self.tail = resolved_tail;
        self.cdfs = cdfs;
        Ok(self)
    }
}

/// Numerator/denominator trail for one selected link ratio.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct LinkRatioDiagnostic {
    /// Development age `j` for the `j -> j + 1` link.
    pub dev: usize,
    /// Sum of observed `C[i, j + 1]`.
    pub numerator: f64,
    /// Sum of observed `C[i, j]`.
    pub denominator: f64,
    /// Selected LDF. Includes rounding residuals from both sums.
    pub selected_ldf: f64,
    /// Number of origin rows included in the link.
    pub included_rows: usize,
}

// ===========================================================================
// L0 — columnar kernels (flat slices + output buffers)
// ===========================================================================

/// Return whether cell `(i, j)` is observed under right-triangle geometry.
#[inline]
pub const fn is_observed_right_triangle(i: usize, j: usize, n_dev: usize) -> bool {
    j < n_dev && i < n_dev - j
}

/// Volume-weighted age-to-age LDF for one development age.
///
/// Only origin rows where both `dev` and `dev + 1` are observed are included.
/// Returns `ShapeMismatch` when `cum.len() != n_origin * n_dev` or
/// `dev + 1 >= n_dev`. A zero denominator yields `Ok(NaN)`.
#[inline]
pub fn volume_weighted_ldf(
    cum: &[f64],
    n_origin: usize,
    n_dev: usize,
    dev: usize,
) -> Result<f64, ReservingError> {
    volume_weighted_link_diagnostic(cum, n_origin, n_dev, dev).map(|d| d.selected_ldf)
}

fn diagnostic_from_sums(dev: usize, sums: LinkSums, included_rows: usize) -> LinkRatioDiagnostic {
    LinkRatioDiagnostic {
        dev,
        numerator: sums.numerator(),
        denominator: sums.denominator(),
        selected_ldf: sums.factor(),
        included_rows,
    }
}

/// Diagnostic numerator/denominator trail for one volume-weighted LDF.
///
/// Returns `ShapeMismatch` when `cum.len() != n_origin * n_dev` or
/// `dev + 1 >= n_dev`.
pub fn volume_weighted_link_diagnostic(
    cum: &[f64],
    n_origin: usize,
    n_dev: usize,
    dev: usize,
) -> Result<LinkRatioDiagnostic, ReservingError> {
    if n_origin.checked_mul(n_dev) != Some(cum.len())
        || dev.checked_add(1).is_none_or(|d| d >= n_dev)
    {
        return Err(ReservingError::ShapeMismatch);
    }

    let mut sums = LinkSums::default();
    let included_rows = n_origin.min(n_dev - dev - 1);
    for row in cum.chunks_exact(n_dev).take(included_rows) {
        sums.add(row[dev], row[dev + 1]);
    }
    Ok(diagnostic_from_sums(dev, sums, included_rows))
}

/// Volume-weighted LDFs for all development links (row-major cache-friendly accumulation).
///
/// Panic-free raw kernel: on a shape mismatch (`cum.len() != n_origin * n_dev`
/// or `out.len() != n_dev - 1`) every element of `out` is set to `NaN`. Use
/// [`try_volume_weighted_ldfs`] to receive a typed error instead.
pub fn volume_weighted_ldfs(cum: &[f64], n_origin: usize, n_dev: usize, out: &mut [f64]) {
    if try_volume_weighted_ldfs(cum, n_origin, n_dev, out).is_err() {
        out.fill(f64::NAN);
    }
}

/// Checked variant of [`volume_weighted_ldfs`]; returns `ShapeMismatch` on
/// inconsistent slice lengths. Zero-denominator links are written as `NaN`.
pub fn try_volume_weighted_ldfs(
    cum: &[f64],
    n_origin: usize,
    n_dev: usize,
    out: &mut [f64],
) -> Result<(), ReservingError> {
    let m = n_dev.saturating_sub(1);
    if n_origin.checked_mul(n_dev) != Some(cum.len()) || out.len() != m {
        return Err(ReservingError::ShapeMismatch);
    }
    if m == 0 {
        return Ok(());
    }
    if n_origin == 0 {
        out.fill(f64::NAN);
        return Ok(());
    }

    staircase_links(cum, n_origin, n_dev, out, |_, _| {});
    Ok(())
}

// Callers validate the shape. The unchecked Mack view can have a row stride
// larger than the staircase width. Return its column sums in the same pass.
pub(crate) fn staircase_links(
    cum: &[f64],
    n_origin: usize,
    n_dev: usize,
    out: &mut [f64],
    mut denominator: impl FnMut(usize, f64),
) {
    const WIDTH: usize = 64;
    let m = out.len();
    // Adjacent links share a column. The numerator for j is the denominator
    // for j+1 plus at most one more origin. Keep one overlap column per tile
    // and append that origin last to preserve the single-link summation order.
    for (block, links) in out.chunks_mut(WIDTH).enumerate() {
        let start = block * WIDTH;
        let mut sums = [0.; WIDTH + 1];
        let mut errors = [0.; WIDTH + 1];
        for (i, row) in cum.chunks_exact(n_dev).take(m - start).enumerate() {
            let count = (links.len() + 1).min(m - start - i);
            let cells = &row[start..start + count];
            for j in 0..count {
                accumulate(&mut sums[j], &mut errors[j], cells[j]);
            }
        }
        for (j, link) in links.iter_mut().enumerate() {
            let mut num = sums[j + 1];
            let mut error = errors[j + 1];
            let col = start + j + 1;
            let extra = m - col;
            if extra < n_origin {
                accumulate(&mut num, &mut error, cum[extra * n_dev + col]);
            }
            *link = corrected_ratio(num, sums[j], error, errors[j]);
            denominator(start + j, sums[j] + errors[j]);
        }
    }
}

fn observed_counts_shape_ok(
    cum: &[f64],
    n_origin: usize,
    n_dev: usize,
    observed_counts: &[usize],
) -> bool {
    n_origin.checked_mul(n_dev) == Some(cum.len())
        && observed_counts.len() == n_origin
        && observed_counts.iter().all(|&width| width <= n_dev)
}

/// Volume-weighted age-to-age LDF for arbitrary observed row widths.
///
/// `observed_counts[i]` is the number of observed development periods in row `i`.
/// Returns `ShapeMismatch` on inconsistent slice lengths or `dev + 1 >= n_dev`.
pub fn volume_weighted_ldf_observed_counts(
    cum: &[f64],
    n_origin: usize,
    n_dev: usize,
    observed_counts: &[usize],
    dev: usize,
) -> Result<f64, ReservingError> {
    volume_weighted_link_diagnostic_observed_counts(cum, n_origin, n_dev, observed_counts, dev)
        .map(|d| d.selected_ldf)
}

/// Diagnostic numerator/denominator trail for arbitrary observed row widths.
///
/// Returns `ShapeMismatch` on inconsistent slice lengths or `dev + 1 >= n_dev`.
pub fn volume_weighted_link_diagnostic_observed_counts(
    cum: &[f64],
    n_origin: usize,
    n_dev: usize,
    observed_counts: &[usize],
    dev: usize,
) -> Result<LinkRatioDiagnostic, ReservingError> {
    if !observed_counts_shape_ok(cum, n_origin, n_dev, observed_counts)
        || dev.checked_add(1).is_none_or(|d| d >= n_dev)
    {
        return Err(ReservingError::ShapeMismatch);
    }
    let mut sums = LinkSums::default();
    let mut included_rows = 0;
    for (row, &width) in cum.chunks_exact(n_dev).zip(observed_counts) {
        if width > dev + 1 {
            sums.add(row[dev], row[dev + 1]);
            included_rows += 1;
        }
    }
    Ok(diagnostic_from_sums(dev, sums, included_rows))
}

/// Volume-weighted LDFs for arbitrary observed row widths.
///
/// Panic-free raw kernel: on a shape mismatch every element of `out` is set to
/// `NaN`. Use [`try_volume_weighted_ldfs_observed_counts`] for a typed error.
pub fn volume_weighted_ldfs_observed_counts(
    cum: &[f64],
    n_origin: usize,
    n_dev: usize,
    observed_counts: &[usize],
    out: &mut [f64],
) {
    if try_volume_weighted_ldfs_observed_counts(cum, n_origin, n_dev, observed_counts, out).is_err()
    {
        out.fill(f64::NAN);
    }
}

/// Checked variant of [`volume_weighted_ldfs_observed_counts`].
pub fn try_volume_weighted_ldfs_observed_counts(
    cum: &[f64],
    n_origin: usize,
    n_dev: usize,
    observed_counts: &[usize],
    out: &mut [f64],
) -> Result<(), ReservingError> {
    if !observed_counts_shape_ok(cum, n_origin, n_dev, observed_counts)
        || out.len() != n_dev.saturating_sub(1)
    {
        return Err(ReservingError::ShapeMismatch);
    }
    volume_weighted_prefixes(cum, n_dev, observed_counts.iter().copied(), out);
    Ok(())
}

// Read each prefix once. Rectangular views discover its length by scanning
// for padding, so recomputing it for every link would cost O(rows * cols²).
fn volume_weighted_prefixes(
    cum: &[f64],
    n_dev: usize,
    widths: impl Iterator<Item = usize>,
    out: &mut [f64],
) {
    if out.is_empty() {
        return;
    }
    let mut sums = vec![LinkSums::default(); out.len()];
    for (row, width) in cum.chunks_exact(n_dev).zip(widths) {
        for (sum, pair) in sums.iter_mut().zip(row[..width].windows(2)) {
            sum.add(pair[0], pair[1]);
        }
    }
    for (slot, sum) in out.iter_mut().zip(sums) {
        *slot = sum.factor();
    }
}

/// CDFs from selected LDFs using the convention:
///
/// ```text
/// cdfs[last_dev] = tail
/// cdfs[j] = ldfs[j] * cdfs[j + 1]
/// ```
///
/// Panic-free raw kernel: if `out.len() != ldfs.len() + 1` every element of
/// `out` is set to `NaN`. Use [`try_cdfs_from_ldfs`] for a typed error.
pub fn cdfs_from_ldfs(ldfs: &[f64], tail: f64, out: &mut [f64]) {
    if try_cdfs_from_ldfs(ldfs, tail, out).is_err() {
        out.fill(f64::NAN);
    }
}

/// Checked variant of [`cdfs_from_ldfs`]; returns `ShapeMismatch` when
/// `out.len() != ldfs.len() + 1`.
pub fn try_cdfs_from_ldfs(ldfs: &[f64], tail: f64, out: &mut [f64]) -> Result<(), ReservingError> {
    if ldfs.len().checked_add(1) != Some(out.len()) {
        return Err(ReservingError::ShapeMismatch);
    }
    let last = ldfs.len();
    out[last] = tail;
    for j in (0..last).rev() {
        out[j] = ldfs[j] * out[j + 1];
    }
    Ok(())
}

/// Latest maturity percentage by origin under right-triangle geometry.
///
/// Returns `ShapeMismatch` when `cdfs.len() != n_dev` or `out.len() != n_origin`.
pub fn latest_maturity_percentages(
    n_origin: usize,
    n_dev: usize,
    cdfs: &[f64],
    out: &mut [f64],
) -> Result<(), ReservingError> {
    if cdfs.len() != n_dev || out.len() != n_origin {
        return Err(ReservingError::ShapeMismatch);
    }

    for (i, slot) in out.iter_mut().enumerate() {
        if i >= n_dev {
            *slot = f64::NAN;
            continue;
        }
        let cdf = cdfs[n_dev - 1 - i];
        *slot = if cdf > 0.0 { 1.0 / cdf } else { f64::NAN };
    }
    Ok(())
}

// ===========================================================================
// L1 — view-based selection methods (returns Vec<f64>)
// ===========================================================================

/// Apply one shared averaging kernel to every development link of `t`.
fn per_link(t: &TriangleView<'_>, average: impl Fn(&[averaging::LinkPair]) -> f64) -> Vec<f64> {
    (0..averaging::n_links(t))
        .map(|j| average(&averaging::link_pairs(t, j)))
        .collect()
}

/// Volume-weighted all-year LDF: `f_j = Σ_i C_{i, j+1} / Σ_i C_{i, j}`
/// summing over origins where both cells are observed (`i ≤ n − j − 2`).
///
/// This is the classical chain-ladder factor. Returns a vector of length
/// `n − 1`. Links whose denominator is zero emit `NaN`; a malformed view
/// (`data.len() < n_origins * n_devs`) emits all-`NaN`. Rectangular views
/// (`n_origins != n_devs`) read each row's observed prefix and return
/// `n_devs − 1` factors.
pub fn volume_weighted(t: &TriangleView<'_>) -> Vec<f64> {
    let m = averaging::n_links(t);
    if m == 0 {
        return Vec::new();
    }
    if !t.is_well_formed() {
        return vec![f64::NAN; m];
    }
    let mut out = vec![0.0; m];
    if t.n_origins == t.n_devs {
        volume_weighted_ldfs(t.data, t.n_origins, t.n_devs, &mut out);
    } else {
        volume_weighted_prefixes(
            t.data,
            t.n_devs,
            (0..t.n_origins).map(|i| t.observed_len(i)),
            &mut out,
        );
    }
    out
}

/// Simple (straight) average of individual age-to-age ratios:
/// `f_j = mean_i( C_{i, j+1} / C_{i, j} )`. Each origin contributes equal
/// weight regardless of loss size. Links with no defined ratio emit `NaN`.
pub fn simple_average(t: &TriangleView<'_>) -> Vec<f64> {
    per_link(t, averaging::simple_average)
}

/// Median of individual age-to-age ratios for each development link
/// (`NaN` for links with no defined ratio).
pub fn median(t: &TriangleView<'_>) -> Vec<f64> {
    per_link(t, averaging::median)
}

/// Ex-hi / ex-lo (trimmed mean) of individual age-to-age ratios:
/// `f_j = mean of the individual ratios after dropping the single max and
/// single min`. When fewer than 3 ratios are available for a link, falls
/// back to [`simple_average`] on that link (`NaN` with no defined ratio).
pub fn ex_hi_lo(t: &TriangleView<'_>) -> Vec<f64> {
    per_link(t, averaging::ex_hi_lo)
}

/// Volume-weighted average restricted to the last `last_n` origin years.
///
/// `f_j = Σ C_{i, j+1} / Σ C_{i, j}` where `i` runs over the most-recent
/// `last_n` observed origins at development `j`. If `last_n == 0` or the
/// link has fewer observations, falls back to all available origins.
pub fn volume_weighted_last_n(t: &TriangleView<'_>, last_n: usize) -> Vec<f64> {
    per_link(t, |pairs| {
        averaging::volume_weighted(averaging::recent(pairs, last_n))
    })
}

/// Simple-average LDF restricted to the last `last_n` origin years
/// (`last_n == 0` uses all origins). The window is taken over observed rows
/// before undefined ratios are skipped.
pub fn simple_average_last_n(t: &TriangleView<'_>, last_n: usize) -> Vec<f64> {
    per_link(t, |pairs| {
        averaging::simple_average(averaging::recent(pairs, last_n))
    })
}

/// Geometric average of positive observed individual link ratios at each
/// development period. Emits `NaN` for links with no strictly positive pair
/// so the checked engine rejects them instead of silently selecting `1.0`.
pub fn geometric_average(t: &TriangleView<'_>) -> Vec<f64> {
    per_link(t, averaging::geometric)
}

/// Convert age-to-age LDFs into cumulative development factors (CDFs).
///
/// `cdf[j] = f[j] × f[j+1] × … × f[n−2] × tail`. CDF at the last development
/// age (`j = n − 1`) is simply `tail`. The returned vector has length
/// `ldf.len() + 1 == n`.
pub fn cdf_from_ldf(ldf: &[f64], tail: f64) -> Vec<f64> {
    let m = ldf.len();
    let mut out = vec![0.0; m + 1];
    out[m] = tail;
    let mut acc = tail;
    for j in (0..m).rev() {
        acc *= ldf[j];
        out[j] = acc;
    }
    out
}

/// Percent-reported vector from CDFs: `pct[j] = 1 / cdf[j]`. Length matches
/// `cdf`. Emits `NaN` where `cdf[j]` is non-positive.
pub fn pct_reported(cdf: &[f64]) -> Vec<f64> {
    cdf.iter()
        .map(|&x| if x > 0.0 { 1.0 / x } else { f64::NAN })
        .collect()
}

/// Volume-weighted LDFs with an explicit row-major cell weight/exclusion mask
/// of length `n_origins * n_devs`. Setting `weights[i * n_devs + j] = 0.0`
/// excludes origin `i` from development link `j -> j + 1`.
pub fn weighted_volume_ldfs(
    t: &TriangleView<'_>,
    weights: &[f64],
) -> Result<Vec<f64>, ReservingError> {
    let Some(expected) = t.n_origins.checked_mul(t.n_devs) else {
        return Err(ReservingError::ShapeMismatch);
    };
    if t.n_origins == 0 || t.data.len() != expected || weights.len() != expected {
        return Err(ReservingError::ShapeMismatch);
    }
    for &w in weights {
        if !w.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        if w < 0.0 {
            return Err(ReservingError::Negative);
        }
    }
    let m = t.n_devs.saturating_sub(1);
    if m == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0.0; m];
    let mut sums = vec![LinkSums::default(); m];
    for (i, row) in t.data.chunks_exact(t.n_devs).enumerate() {
        for j in 0..t.observed_len(i).saturating_sub(1) {
            let w = weights[i * t.n_devs + j];
            if w <= 0.0 {
                continue;
            }
            let a = row[j];
            let b = row[j + 1];
            if a.is_finite() && b.is_finite() && a >= 0.0 {
                sums[j].add(w * a, w * b);
            }
        }
    }
    for j in 0..m {
        let num = sums[j].numerator();
        let den = sums[j].denominator();
        if !den.is_finite() || !num.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        if den <= 0.0 {
            return Err(ReservingError::DivideByZero(
                "weighted development denominator",
            ));
        }
        let ratio = sums[j].factor();
        if !ratio.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        out[j] = ratio;
    }
    Ok(out)
}

// ===========================================================================
// L2 — validated engine
// ===========================================================================

/// Extrapolate missing or final-column development variances via Mack's (1993) min-rule:
/// `sigma_k^2 = min(sigma_{k-1}^4 / sigma_{k-2}^2, sigma_{k-1}^2, sigma_{k-2}^2)`.
pub(crate) fn extrapolate_mack_min_rule(raw: &[Option<f64>]) -> Vec<f64> {
    let mut out = vec![0.0; raw.len()];
    for k in 0..raw.len() {
        if let Some(v) = raw[k] {
            out[k] = v.max(0.0);
        } else if k >= 2 {
            let a = out[k - 1];
            let b = out[k - 2];
            out[k] = if a > 0.0 && b > 0.0 {
                if a >= b { b } else { (a * (a / b)).max(0.0) }
            } else {
                0.0
            };
        } else if k == 1 {
            out[k] = out[0].max(0.0);
        } else {
            out[k] = 0.0;
        }
    }
    out
}

/// Fill undefined variances by log-linear extrapolation, the default of
/// chainladder-python (`sigma_interpolation="log-linear"`) and R ChainLadder
/// (`est.sigma = "log-linear"`).
///
/// Fits `ln σ_k = a + b·k` by unweighted least squares over the defined
/// entries (a zero `σ` enters as `ln(1e-320)`, as in chainladder-python) and
/// replaces each undefined entry with `exp(a + b·k)`. Inputs and outputs are
/// variances `σ²_k`; fitting `ln σ²` is equivalent. With fewer than two
/// defined entries it falls back to [`extrapolate_mack_min_rule`].
pub(crate) fn extrapolate_log_linear(raw: &[Option<f64>]) -> Vec<f64> {
    const ZERO_SIGMA: f64 = 1e-320;
    let points: Vec<(f64, f64)> = raw
        .iter()
        .enumerate()
        .filter_map(|(k, v)| {
            v.map(|s2| {
                let sigma = s2.max(0.0).sqrt();
                let ln_sigma = if sigma > 0.0 {
                    sigma.ln()
                } else {
                    ZERO_SIGMA.ln()
                };
                (k as f64, ln_sigma)
            })
        })
        .collect();
    if points.len() < 2 {
        return extrapolate_mack_min_rule(raw);
    }
    let m = points.len() as f64;
    let x_bar = points.iter().map(|p| p.0).sum::<f64>() / m;
    let y_bar = points.iter().map(|p| p.1).sum::<f64>() / m;
    let sxx: f64 = points.iter().map(|p| (p.0 - x_bar).powi(2)).sum();
    let sxy: f64 = points.iter().map(|p| (p.0 - x_bar) * (p.1 - y_bar)).sum();
    if !(sxx > 0.0) {
        return extrapolate_mack_min_rule(raw);
    }
    let slope = sxy / sxx;
    let intercept = y_bar - slope * x_bar;
    raw.iter()
        .enumerate()
        .map(|(k, v)| {
            if let Some(s2) = v {
                return s2.max(0.0);
            }
            let sigma = (intercept + slope * k as f64).exp();
            if sigma.is_finite() {
                sigma * sigma
            } else {
                0.0
            }
        })
        .collect()
}

/// Unextrapolated Mack (1993) `σ²_k` by link using the shared `n_k − 1`
/// estimator ([`averaging::mack_sigma_sq`]); `NaN` where fewer than two
/// defined ratios exist. Fill with [`extrapolate_mack_min_rule`] or
/// [`extrapolate_log_linear`].
pub(crate) fn mack_sigma_sq_raw_by_link(t: &TriangleView<'_>, ldfs: &[f64]) -> Vec<f64> {
    ldfs.iter()
        .enumerate()
        .map(|(k, &f)| averaging::mack_sigma_sq(&averaging::link_pairs(t, k), f))
        .collect()
}

/// Section 2 development-factor service.
///
/// Every selection method has a strict entry point (gross paid triangles:
/// monotone cumulative rows, `tail >= 1`) and a `_with_policy` variant. Under
/// [`MonotonicityPolicy::AllowNegativeIncrements`] decreasing cumulative rows
/// and positive tails below `1.0` are accepted (incurred / net triangles).
#[derive(Debug, Clone, Copy, Default)]
pub struct DevelopmentFactorEngine;

impl DevelopmentFactorEngine {
    fn factors_from_validated_ldfs(
        n_devs: usize,
        tail: f64,
        ldfs: Vec<f64>,
    ) -> Result<DevelopmentFactors, ReservingError> {
        validate_positive_finite_slice(&ldfs, "development denominator")?;

        let mut cdfs = vec![0.0; n_devs];
        try_cdfs_from_ldfs(&ldfs, tail, &mut cdfs)?;
        validate_cdfs(&cdfs, "CDF")?;

        Ok(DevelopmentFactors { ldfs, cdfs, tail })
    }

    fn select_validated(
        tri: &TriangleView<'_>,
        tail: f64,
        policy: MonotonicityPolicy,
        select: impl FnOnce(&TriangleView<'_>) -> Vec<f64>,
    ) -> Result<DevelopmentFactors, ReservingError> {
        validate_development_inputs_with_policy(tri, tail, policy)?;
        Self::factors_from_validated_ldfs(tri.n_devs, tail, select(tri))
    }

    /// Select factors for any computed [`LdfSelectionMethod`] under an explicit
    /// [`MonotonicityPolicy`].
    ///
    /// [`LdfSelectionMethod::Selected`] carries no factor values and is rejected
    /// with `InvalidParameter`; use [`Self::from_selected_ldfs`] for
    /// caller-selected factors. `last_n == 0` on the last-N variants uses all
    /// origins.
    pub fn select_with_policy(
        tri: &TriangleView<'_>,
        tail: f64,
        method: LdfSelectionMethod,
        policy: MonotonicityPolicy,
    ) -> Result<DevelopmentFactors, ReservingError> {
        match method {
            LdfSelectionMethod::VolumeWeighted => {
                Self::volume_weighted_with_policy(tri, tail, policy)
            }
            LdfSelectionMethod::SimpleAverage => {
                Self::select_validated(tri, tail, policy, simple_average)
            }
            LdfSelectionMethod::Median => Self::select_validated(tri, tail, policy, median),
            LdfSelectionMethod::ExHiLo => Self::select_validated(tri, tail, policy, ex_hi_lo),
            LdfSelectionMethod::Geometric => {
                Self::select_validated(tri, tail, policy, geometric_average)
            }
            LdfSelectionMethod::LastNVolumeWeighted { last_n } => {
                Self::select_validated(tri, tail, policy, |t| volume_weighted_last_n(t, last_n))
            }
            LdfSelectionMethod::LastNSimpleAverage { last_n } => {
                Self::select_validated(tri, tail, policy, |t| simple_average_last_n(t, last_n))
            }
            LdfSelectionMethod::Selected => Err(ReservingError::InvalidParameter(
                "LdfSelectionMethod::Selected requires explicit factors; use DevelopmentFactorEngine::from_selected_ldfs",
            )),
        }
    }

    /// Build validated factors from caller-selected age-to-age LDFs
    /// (`ldfs.len() == n_devs - 1 >= 1`), all finite and strictly positive.
    pub fn from_selected_ldfs(
        ldfs: &[f64],
        tail: f64,
        policy: MonotonicityPolicy,
    ) -> Result<DevelopmentFactors, ReservingError> {
        if ldfs.is_empty() {
            return Err(ReservingError::ShapeMismatch);
        }
        validate_tail_with_policy(tail, policy)?;
        Self::factors_from_validated_ldfs(ldfs.len() + 1, tail, ldfs.to_vec())
    }

    /// Select volume-weighted factors and CDFs from a validated cumulative triangle.
    pub fn volume_weighted(
        tri: &TriangleView<'_>,
        tail: f64,
    ) -> Result<DevelopmentFactors, ReservingError> {
        Self::volume_weighted_with_policy(tri, tail, MonotonicityPolicy::Strict)
    }

    /// Select volume-weighted factors and CDFs under an explicit [`MonotonicityPolicy`].
    pub fn volume_weighted_with_policy(
        tri: &TriangleView<'_>,
        tail: f64,
        policy: MonotonicityPolicy,
    ) -> Result<DevelopmentFactors, ReservingError> {
        validate_development_inputs_with_policy(tri, tail, policy)?;
        let mut ldfs = vec![0.0; tri.n_devs - 1];
        try_volume_weighted_ldfs(tri.data, tri.n_origins, tri.n_devs, &mut ldfs)?;
        Self::factors_from_validated_ldfs(tri.n_devs, tail, ldfs)
    }

    /// Select simple-average factors and CDFs from a validated cumulative triangle.
    pub fn simple_average(
        tri: &TriangleView<'_>,
        tail: f64,
    ) -> Result<DevelopmentFactors, ReservingError> {
        Self::simple_average_with_policy(tri, tail, MonotonicityPolicy::Strict)
    }

    /// Simple-average factors under an explicit [`MonotonicityPolicy`].
    pub fn simple_average_with_policy(
        tri: &TriangleView<'_>,
        tail: f64,
        policy: MonotonicityPolicy,
    ) -> Result<DevelopmentFactors, ReservingError> {
        Self::select_with_policy(tri, tail, LdfSelectionMethod::SimpleAverage, policy)
    }

    /// Select median factors and CDFs from a validated cumulative triangle.
    pub fn median(tri: &TriangleView<'_>, tail: f64) -> Result<DevelopmentFactors, ReservingError> {
        Self::median_with_policy(tri, tail, MonotonicityPolicy::Strict)
    }

    /// Median factors under an explicit [`MonotonicityPolicy`].
    pub fn median_with_policy(
        tri: &TriangleView<'_>,
        tail: f64,
        policy: MonotonicityPolicy,
    ) -> Result<DevelopmentFactors, ReservingError> {
        Self::select_with_policy(tri, tail, LdfSelectionMethod::Median, policy)
    }

    /// Select ex-hi-lo factors and CDFs from a validated cumulative triangle.
    pub fn ex_hi_lo(
        tri: &TriangleView<'_>,
        tail: f64,
    ) -> Result<DevelopmentFactors, ReservingError> {
        Self::ex_hi_lo_with_policy(tri, tail, MonotonicityPolicy::Strict)
    }

    /// Ex-hi-lo factors under an explicit [`MonotonicityPolicy`].
    pub fn ex_hi_lo_with_policy(
        tri: &TriangleView<'_>,
        tail: f64,
        policy: MonotonicityPolicy,
    ) -> Result<DevelopmentFactors, ReservingError> {
        Self::select_with_policy(tri, tail, LdfSelectionMethod::ExHiLo, policy)
    }

    /// Select volume-weighted last-N factors and CDFs from a validated cumulative triangle.
    pub fn volume_weighted_last_n(
        tri: &TriangleView<'_>,
        tail: f64,
        last_n: usize,
    ) -> Result<DevelopmentFactors, ReservingError> {
        Self::volume_weighted_last_n_with_policy(tri, tail, last_n, MonotonicityPolicy::Strict)
    }

    /// Volume-weighted last-N factors under an explicit [`MonotonicityPolicy`].
    pub fn volume_weighted_last_n_with_policy(
        tri: &TriangleView<'_>,
        tail: f64,
        last_n: usize,
        policy: MonotonicityPolicy,
    ) -> Result<DevelopmentFactors, ReservingError> {
        Self::select_with_policy(
            tri,
            tail,
            LdfSelectionMethod::LastNVolumeWeighted { last_n },
            policy,
        )
    }

    /// Select simple-average last-N factors and CDFs from a validated cumulative triangle.
    pub fn simple_average_last_n(
        tri: &TriangleView<'_>,
        tail: f64,
        last_n: usize,
    ) -> Result<DevelopmentFactors, ReservingError> {
        Self::simple_average_last_n_with_policy(tri, tail, last_n, MonotonicityPolicy::Strict)
    }

    /// Simple-average last-N factors under an explicit [`MonotonicityPolicy`].
    pub fn simple_average_last_n_with_policy(
        tri: &TriangleView<'_>,
        tail: f64,
        last_n: usize,
        policy: MonotonicityPolicy,
    ) -> Result<DevelopmentFactors, ReservingError> {
        Self::select_with_policy(
            tri,
            tail,
            LdfSelectionMethod::LastNSimpleAverage { last_n },
            policy,
        )
    }

    /// Select geometric-average factors and CDFs from a validated cumulative triangle.
    ///
    /// Links with no strictly positive `(C_{i,j}, C_{i,j+1})` pair are rejected
    /// with `NotFinite`.
    pub fn geometric_average(
        tri: &TriangleView<'_>,
        tail: f64,
    ) -> Result<DevelopmentFactors, ReservingError> {
        Self::geometric_average_with_policy(tri, tail, MonotonicityPolicy::Strict)
    }

    /// Geometric-average factors under an explicit [`MonotonicityPolicy`].
    pub fn geometric_average_with_policy(
        tri: &TriangleView<'_>,
        tail: f64,
        policy: MonotonicityPolicy,
    ) -> Result<DevelopmentFactors, ReservingError> {
        Self::select_with_policy(tri, tail, LdfSelectionMethod::Geometric, policy)
    }

    /// Select volume-weighted factors with a per-cell weight / outlier-exclusion
    /// mask (`weights[i * n_devs + j] == 0.0` excludes the link `j -> j+1` for
    /// origin `i`).
    pub fn volume_weighted_masked(
        tri: &TriangleView<'_>,
        weights: &[f64],
        tail: f64,
        policy: MonotonicityPolicy,
    ) -> Result<DevelopmentFactors, ReservingError> {
        validate_development_inputs_with_policy(tri, tail, policy)?;
        let ldfs = weighted_volume_ldfs(tri, weights)?;
        Self::factors_from_validated_ldfs(tri.n_devs, tail, ldfs)
    }

    /// Diagnostics for volume-weighted link selections.
    pub fn volume_weighted_diagnostics(
        tri: &TriangleView<'_>,
        tail: f64,
    ) -> Result<Vec<LinkRatioDiagnostic>, ReservingError> {
        Self::volume_weighted_diagnostics_with_policy(tri, tail, MonotonicityPolicy::Strict)
    }

    /// Volume-weighted link diagnostics under an explicit [`MonotonicityPolicy`].
    pub fn volume_weighted_diagnostics_with_policy(
        tri: &TriangleView<'_>,
        tail: f64,
        policy: MonotonicityPolicy,
    ) -> Result<Vec<LinkRatioDiagnostic>, ReservingError> {
        validate_development_inputs_with_policy(tri, tail, policy)?;

        let mut diagnostics = Vec::with_capacity(tri.n_devs - 1);
        for dev in 0..tri.n_devs - 1 {
            let diagnostic =
                volume_weighted_link_diagnostic(tri.data, tri.n_origins, tri.n_devs, dev)?;
            if !diagnostic.selected_ldf.is_finite() {
                return Err(ReservingError::DivideByZero("development denominator"));
            }
            diagnostics.push(diagnostic);
        }
        Ok(diagnostics)
    }
}

fn validate_development_inputs_with_policy(
    tri: &TriangleView<'_>,
    tail: f64,
    policy: MonotonicityPolicy,
) -> Result<(), ReservingError> {
    validate_triangle(tri)?;
    if tri.n_devs < 2 {
        return Err(ReservingError::ShapeMismatch);
    }
    validate_tail_with_policy(tail, policy)?;
    if policy == MonotonicityPolicy::Strict {
        validate_monotone_cumulative(tri)?;
    }
    Ok(())
}
