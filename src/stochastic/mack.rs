//! Mack's distribution-free chain-ladder standard error.
//!
//! Implements:
//!
//! * Mack (1993), *Distribution-Free Calculation of the Standard Error of Chain
//!   Ladder Reserve Estimates*, ASTIN Bulletin, Vol. 23, No. 2, pp. 213–225.
//! * Mack (1999), *The Standard Error of Chain Ladder Reserve Estimates:
//!   Recursive Calculation and Inclusion of a Tail Factor*, ASTIN Bulletin,
//!   Vol. 29, No. 2, pp. 361–366.
//!
//! Notation (0-indexed, square triangle of size `n`):
//!
//! * `f_k = Σ_i C_{i, k+1} / Σ_i C_{i, k}` — volume-weighted LDF at link
//!   `k`, summed over `i = 0..n−k−2`.
//! * `σ²_k = 1/(n_k − 1) × Σ_i C_{i, k} × (C_{i, k+1}/C_{i, k} − f_k)²`
//!   with `n_k = n − k − 1` (observed pairs at link `k`).
//! * For the last link (`k = n − 2`, only one pair observed) `σ²` is
//!   extrapolated via Mack's min-rule:
//!   `σ²_{n−2} = min(σ⁴_{n−3}/σ²_{n−4}, σ²_{n−3}, σ²_{n−4})`.
//! * `Ĉ_{i,k}` — projected cumulative for origin `i` at development `k`,
//!   defined observationally for `k ≤ n − 1 − i` and by chain-ladder for
//!   `k > n − 1 − i`.
//! * `S_k = Σ_{i=0}^{n_k−1} C_{i,k}` — column sum entering the LDF.
//!
//! Per-origin MSE (Mack 1993, Theorem 3 / Eq. 7):
//!
//! `MSE(Û_i) = Û_i² × Σ_{k = n−1−i}^{n−2} σ²_k/f²_k × (1/Ĉ_{i,k} + 1/S_k)`.
//!
//! Total-reserve MSE (Mack 1993, Theorem 3 / Eq. 15):
//!
//! `MSE(ΣR) = Σ MSE(R_i) + 2 × Σ_{i<j} Û_i Û_j × Σ_{k=n−1−i}^{n−2}
//!            σ²_k / (f²_k × S_k)`.
//!
//! With a stochastic tail factor `f_tail` carrying process variance
//! `σ²_tail` and parameter standard error `se(f_tail)` (Mack 1999, Eq. 4):
//!
//! `MSE(Û_i) = f_tail² × MSE(Ĉ_{i,n−1}) + Ĉ_{i,n−1} × σ²_tail + Ĉ_{i,n−1}² × se(f_tail)²`,
//!
//! and every pair `0 ≤ i < j < n` gains cross-origin tail covariance
//! `2 × Ĉ_{i,n−1} × Ĉ_{j,n−1} × se(f_tail)²`.

use crate::deterministic::ldf::volume_weighted_ldfs_observed_counts;
use crate::error::ReservingError;
use crate::preprocessing::triangle::latest_diagonal;
use crate::types::TriangleView;
use crate::validate::{
    MonotonicityPolicy, validate_monotone_cumulative, validate_observed_count_inputs_with_policy,
    validate_tail_with_policy, validate_triangle,
};

/// Tail-factor mean and variance parameters for Mack (1999) recursive standard errors.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MackTailSpec {
    /// Multiplicative tail factor (`>= 1.0` under `Strict`, `> 0.0` under `AllowNegativeIncrements`).
    pub tail_factor: f64,
    /// Tail process variance parameter `sigma_tail^2 >= 0.0` (Mack 1999, Eq. 4).
    pub tail_sigma_sq: f64,
    /// Tail parameter estimation standard error `se(f_tail) >= 0.0` (Mack 1999, Eq. 4).
    pub tail_se: f64,
}

impl MackTailSpec {
    /// Fixed tail factor with zero modeled tail uncertainty.
    #[inline]
    pub const fn fixed(tail_factor: f64) -> Self {
        Self {
            tail_factor,
            tail_sigma_sq: 0.0,
            tail_se: 0.0,
        }
    }
}

/// Full Mack chain-ladder result: point estimates and standard errors.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct Mack {
    /// Volume-weighted LDFs, length `n − 1`.
    pub ldf: Vec<f64>,
    /// Mack σ² per development link, length `n − 1`.
    pub sigma_sq: Vec<f64>,
    /// Chain-ladder ultimates per origin, length `n`.
    pub ultimate: Vec<f64>,
    /// Reserves per origin, length `n`.
    pub reserve: Vec<f64>,
    /// Standard error per origin, length `n`.
    pub standard_error: Vec<f64>,
    /// Coefficient of variation per origin (SE / reserve), length `n`.
    pub cv: Vec<f64>,
    /// Total reserve across origins.
    pub total_reserve: f64,
    /// Total MSE (sum of per-origin MSE plus covariance adjustment).
    pub total_mse: f64,
    /// Total standard error: `sqrt(total_mse)`.
    pub total_standard_error: f64,
    /// Total coefficient of variation: `total_se / total_reserve`.
    pub total_cv: f64,
}

impl std::fmt::Display for Mack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Mack(reserve={:.2}, se={:.2}, cv={:.2}%)",
            self.total_reserve,
            self.total_standard_error,
            self.total_cv * 100.0
        )
    }
}

fn sigma_sq_vec(t: &TriangleView<'_>, f: &[f64]) -> Vec<f64> {
    let n = t.n_origins.min(t.n_devs);
    if n < 2 {
        return Vec::new();
    }
    let mut s: Vec<Option<f64>> = vec![None; n - 1];
    // Links k = 0..n-2; observed pairs n_k = n - k - 1.
    for k in 0..n - 1 {
        let nk = n - k - 1;
        let mut acc = 0.0;
        let mut valid = 0usize;
        let mut invalid_zero = false;
        for i in 0..nk {
            let c_k = t.get(i, k);
            let c_kp1 = t.get(i, k + 1);
            if c_k > 0.0 {
                let ratio = c_kp1 / c_k;
                acc += c_k * (ratio - f[k]).powi(2);
                valid += 1;
            } else if c_k == 0.0 && c_kp1 == 0.0 {
                // Zero prior and zero next contributes 0 to variance and does not
                // provide an independent ratio observation.
            } else {
                invalid_zero = true;
                break;
            }
        }
        if invalid_zero {
            s[k] = Some(f64::NAN);
        } else if valid >= 2 {
            s[k] = Some(acc / (valid as f64 - 1.0));
        }
        // valid < 2 remains None for Mack's extrapolation below.
    }
    extrapolate_missing_sigma(&s)
}

fn sigma_sq_vec_observed_counts(
    t: &TriangleView<'_>,
    observed_counts: &[usize],
    f: &[f64],
    exclude_zero_to_positive: bool,
) -> Vec<f64> {
    let n_dev = t.n_devs;
    if n_dev < 2 {
        return Vec::new();
    }
    let mut s: Vec<Option<f64>> = vec![None; n_dev - 1];
    for k in 0..n_dev - 1 {
        let mut acc = 0.0;
        let mut valid = 0usize;
        let mut invalid_zero = false;
        for (i, &count) in observed_counts.iter().enumerate() {
            if count <= k + 1 {
                continue;
            }
            let c_k = t.get(i, k);
            let c_kp1 = t.get(i, k + 1);
            if c_k > 0.0 {
                let ratio = c_kp1 / c_k;
                acc += c_k * (ratio - f[k]).powi(2);
                valid += 1;
            } else if c_k == 0.0 && (c_kp1 == 0.0 || exclude_zero_to_positive) {
                // A zero start carries no variance weight.
            } else {
                invalid_zero = true;
                break;
            }
        }
        if invalid_zero {
            s[k] = Some(f64::NAN);
        } else if valid >= 2 {
            s[k] = Some(acc / (valid as f64 - 1.0));
        }
    }
    extrapolate_missing_sigma(&s)
}

/// Fill links with fewer than two usable pairs (`None`) by Mack's (1993)
/// min-rule `σ²_k = min(σ⁴_{k−1}/σ²_{k−2}, σ²_{k−1}, σ²_{k−2})` on the two
/// immediately preceding links (`σ²_1 = σ²_0` when only one precedes).
///
/// This is the single σ² extrapolation used by every Mack entry point. A
/// non-finite neighbour propagates `NaN` (checked entry points then reject the
/// fit) instead of silently extrapolating to `0`; a zero neighbour gives `0`.
fn extrapolate_missing_sigma(sigma_sq: &[Option<f64>]) -> Vec<f64> {
    let mut out = vec![f64::NAN; sigma_sq.len()];
    for k in 0..sigma_sq.len() {
        out[k] = match sigma_sq[k] {
            Some(val) => val,
            None if k >= 2 => mack_min_rule(out[k - 1], out[k - 2]),
            None if k == 1 => {
                if out[0].is_finite() {
                    out[0].max(0.0)
                } else {
                    f64::NAN
                }
            }
            None => f64::NAN,
        };
    }
    out
}

/// Mack's min-rule `min(a²/b, a, b)` for `a = σ²_{k−1}`, `b = σ²_{k−2}`.
#[inline]
fn mack_min_rule(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        f64::NAN
    } else if a > 0.0 && b > 0.0 {
        if a >= b { b } else { a * (a / b) }
    } else {
        0.0
    }
}

/// Run the full Mack analysis without validation.
///
/// `tail` is the multiplicative tail factor (pass `1.0` for fully-developed).
/// When a tail > 1 is applied, the reported standard errors capture only the
/// chain-ladder development uncertainty — tail uncertainty is not modelled.
/// Use [`analyze_with_tail_uncertainty`] to include Mack (1999) tail variance.
///
/// Prefer [`analyze`] at external ingress boundaries. Never panics: a view
/// whose `data.len() != n_origins * n_devs` (see
/// [`TriangleView::is_well_formed`]) yields an all-`NaN` result.
pub fn analyze_unchecked(t: &TriangleView<'_>, tail: f64) -> Mack {
    analyze_with_tail_spec_unchecked(t, MackTailSpec::fixed(tail))
}

/// Run the full Mack (1993 / 1999) analysis with an explicit [`MackTailSpec`]
/// without validation.
///
/// Never panics: a view that is not [well formed](TriangleView::is_well_formed)
/// yields an all-`NaN` result of the usual lengths.
pub fn analyze_with_tail_spec_unchecked(t: &TriangleView<'_>, tail_spec: MackTailSpec) -> Mack {
    let n = t.n_origins.min(t.n_devs);
    let m = n.saturating_sub(1);
    if !t.is_well_formed() {
        return nan_mack(n);
    }
    let tail = tail_spec.tail_factor;
    let tail_se_sq = tail_spec.tail_se * tail_spec.tail_se;

    // Fused row-major pass for column sums S_k and numerator sums -> LDFs.
    let mut s_col = vec![0.0; m];
    let mut num_col = vec![0.0; m];
    let n_devs = t.n_devs;
    for i in 0..m {
        let row = &t.data[i * n_devs..i * n_devs + (n - i)];
        let upper = n - 1 - i;
        for k in 0..upper {
            s_col[k] += row[k];
            num_col[k] += row[k + 1];
        }
    }
    let mut ldf = vec![0.0; m];
    for k in 0..m {
        ldf[k] = if s_col[k] > 0.0 {
            num_col[k] / s_col[k]
        } else {
            f64::NAN
        };
    }

    let sigma_sq = sigma_sq_vec(t, &ldf);

    // Precompute per-link parameter & process multipliers once:
    //   link_var[k] = sigma_k^2 / f_k^2
    //   link_param[k] = sigma_k^2 / (f_k^2 * S_k)
    let mut link_var = vec![0.0; m];
    let mut link_param = vec![0.0; m];
    for k in 0..m {
        let fk = ldf[k];
        let sk2 = sigma_sq[k];
        let s = s_col[k];
        if fk > 0.0 && s > 0.0 {
            let lv = sk2 / (fk * fk);
            link_var[k] = lv;
            link_param[k] = lv / s;
        }
    }

    // Suffix sums of link_param for O(1) covariance lookup:
    //   cov_suffix[start] = sum_{k = start}^{m - 1} sigma_k^2 / (f_k^2 * S_k).
    let mut cov_suffix = vec![0.0; n];
    for k in (0..m).rev() {
        cov_suffix[k] = cov_suffix[k + 1] + link_param[k];
    }

    // Compute ultimates, reserves, and per-origin MSE on-the-fly without an n × n matrix.
    let mut ultimate = vec![0.0; n];
    let mut reserve = vec![0.0; n];
    let mut c_last_vec = vec![0.0; n];
    let mut mse = vec![0.0; n];
    let mut total_reserve = 0.0;
    let mut total_mse = 0.0;

    for i in 0..n {
        let start = n - 1 - i;
        let lat = t.get(i, start);
        let mut c_hat = lat;
        let mut acc = 0.0;
        for k in start..m {
            if c_hat > 0.0 {
                acc += link_var[k] / c_hat + link_param[k];
            }
            c_hat *= ldf[k];
        }
        let c_last = c_hat;
        c_last_vec[i] = c_last;
        let ult = c_last * tail;
        let res = ult - lat;
        ultimate[i] = ult;
        reserve[i] = res;
        total_reserve += res;

        let pre_tail_mse = if i >= 1 { c_last * c_last * acc } else { 0.0 };
        let tail_process = if c_last > 0.0 {
            c_last * tail_spec.tail_sigma_sq
        } else {
            0.0
        };
        let tail_param = c_last * c_last * tail_se_sq;
        let mse_i = tail * tail * pre_tail_mse + tail_process + tail_param;
        mse[i] = mse_i;
        total_mse += mse_i;
    }

    let standard_error: Vec<f64> = mse
        .iter()
        .map(|&v| {
            if v.is_finite() {
                v.max(0.0).sqrt()
            } else {
                f64::NAN
            }
        })
        .collect();
    let cv: Vec<f64> = standard_error
        .iter()
        .zip(reserve.iter())
        .map(|(s, r)| if *r > 0.0 { s / r } else { 0.0 })
        .collect();

    // O(n) cross-origin covariance using suffix sums of ultimate[j] and c_last[j]:
    //   2 * sum_{i < j} [ U_i U_j cov_suffix[n - 1 - i] + C_{i,n-1} C_{j,n-1} se(f_tail)^2 ].
    let mut ult_suffix = 0.0;
    let mut c_last_suffix = 0.0;
    for i in (0..n).rev() {
        let start = n - 1 - i;
        if i >= 1 {
            total_mse += 2.0 * ultimate[i] * ult_suffix * cov_suffix[start];
        }
        if tail_se_sq > 0.0 {
            total_mse += 2.0 * c_last_vec[i] * c_last_suffix * tail_se_sq;
        }
        ult_suffix += ultimate[i];
        c_last_suffix += c_last_vec[i];
    }

    let total_standard_error = if total_mse.is_finite() {
        total_mse.max(0.0).sqrt()
    } else {
        f64::NAN
    };
    let total_cv = if total_reserve > 0.0 {
        total_standard_error / total_reserve
    } else {
        0.0
    };

    Mack {
        ldf,
        sigma_sq,
        ultimate,
        reserve,
        standard_error,
        cv,
        total_reserve,
        total_mse,
        total_standard_error,
        total_cv,
    }
}

/// Run Mack analysis for rectangular/ragged triangles using observed row widths.
///
/// `observed_counts[i]` is the number of observed development periods in
/// origin row `i`. The latest value is taken from `observed_counts[i] - 1`, and
/// each development link uses rows where both adjacent cells are observed.
///
/// Defaults to [`MonotonicityPolicy::AllowNegativeIncrements`], matching
/// [`analyze`]; use [`analyze_observed_counts_with_policy`] with
/// [`MonotonicityPolicy::Strict`] to reject decreasing cumulative rows.
pub fn analyze_observed_counts(
    t: &TriangleView<'_>,
    observed_counts: &[usize],
    tail: f64,
) -> Result<Mack, ReservingError> {
    analyze_observed_counts_with_policy(
        t,
        observed_counts,
        tail,
        MonotonicityPolicy::AllowNegativeIncrements,
    )
}

/// [`analyze_observed_counts`] under an explicit [`MonotonicityPolicy`].
pub fn analyze_observed_counts_with_policy(
    t: &TriangleView<'_>,
    observed_counts: &[usize],
    tail: f64,
    policy: MonotonicityPolicy,
) -> Result<Mack, ReservingError> {
    analyze_observed_counts_impl(t, observed_counts, tail, policy, false).map(|(mack, _)| mack)
}

/// Location of an observed pair excluded from a Mack fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MackExcludedPair {
    /// Zero-based origin row index.
    pub origin: usize,
    /// Zero-based development column at the start of the link.
    pub from_dev: usize,
    /// Zero-based development column at the end of the link.
    pub to_dev: usize,
}

/// Analyze a ragged triangle with an explicit exclusion for zero-to-positive pairs.
///
/// Returns the estimates and the excluded pairs. Exclusions apply to both factor
/// and variance fitting. Projection uses the original observed values and latest
/// diagonal. Each affected link requires at least two positive starting values.
pub fn analyze_observed_counts_excluding_zero_to_positive(
    t: &TriangleView<'_>,
    observed_counts: &[usize],
    tail: f64,
    policy: MonotonicityPolicy,
) -> Result<(Mack, Vec<MackExcludedPair>), ReservingError> {
    analyze_observed_counts_impl(t, observed_counts, tail, policy, true)
}

fn analyze_observed_counts_impl(
    t: &TriangleView<'_>,
    observed_counts: &[usize],
    tail: f64,
    policy: MonotonicityPolicy,
    exclude_zero_to_positive: bool,
) -> Result<(Mack, Vec<MackExcludedPair>), ReservingError> {
    validate_observed_count_inputs_with_policy(t, observed_counts, tail, policy)?;

    let mut excluded = zero_to_positive_pairs(t, observed_counts.iter().copied());
    let excluded = if exclude_zero_to_positive {
        excluded.collect::<Vec<_>>()
    } else {
        if let Some(pair) = excluded.next() {
            return Err(zero_to_positive_error(pair));
        }
        Vec::new()
    };
    let n_origin = t.n_origins;
    let n_dev = t.n_devs;
    let mut ldf = vec![0.0; n_dev.saturating_sub(1)];
    volume_weighted_ldfs_observed_counts(t.data, n_origin, n_dev, observed_counts, &mut ldf);
    if !excluded.is_empty() {
        for (age, factor) in ldf.iter_mut().enumerate() {
            if !excluded.iter().any(|pair| pair.from_dev == age) {
                continue;
            }
            let starts = observed_counts
                .iter()
                .enumerate()
                .filter(|&(_, &count)| count > age + 1)
                .map(|(i, _)| (t.get(i, age), t.get(i, age + 1)));
            let (count, numerator, denominator) = starts
                .filter(|&(start, _)| start > 0.0)
                .fold((0, 0.0, 0.0), |(n, num, den), (start, end)| {
                    (n + 1, num + end, den + start)
                });
            if count < 2 {
                return Err(ReservingError::InvalidParameter(
                    "Mack zero-to-positive exclusion requires two positive starts at the affected link",
                ));
            }
            if !numerator.is_finite() || !denominator.is_finite() {
                return Err(ReservingError::NotFinite);
            }
            *factor = numerator / denominator;
        }
    }
    if ldf.iter().any(|value| !value.is_finite()) {
        return Err(ReservingError::DivideByZero("development denominator"));
    }

    let sigma_sq = sigma_sq_vec_observed_counts(t, observed_counts, &ldf, !excluded.is_empty());
    if sigma_sq.iter().any(|value| !value.is_finite()) {
        return Err(ReservingError::NotFinite);
    }

    let mut s_col = vec![0.0; n_dev.saturating_sub(1)];
    for k in 0..n_dev.saturating_sub(1) {
        let mut acc = 0.0;
        for (i, &count) in observed_counts.iter().enumerate() {
            if count > k + 1 {
                acc += t.get(i, k);
            }
        }
        s_col[k] = acc;
    }

    let mut latest = vec![0.0; n_origin];
    let mut latest_dev = vec![0; n_origin];
    for i in 0..n_origin {
        latest_dev[i] = observed_counts[i] - 1;
        latest[i] = t.get(i, latest_dev[i]);
    }

    let mut proj = vec![0.0; n_origin * n_dev];
    for i in 0..n_origin {
        let start = latest_dev[i];
        proj[i * n_dev + start] = latest[i];
        for k in (start + 1)..n_dev {
            proj[i * n_dev + k] = proj[i * n_dev + k - 1] * ldf[k - 1];
        }
    }

    let mut ultimate = vec![0.0; n_origin];
    let mut reserve = vec![0.0; n_origin];
    for i in 0..n_origin {
        ultimate[i] = proj[i * n_dev + (n_dev - 1)] * tail;
        reserve[i] = ultimate[i] - latest[i];
    }

    let mut mse = vec![0.0; n_origin];
    for i in 0..n_origin {
        let start = latest_dev[i];
        let mut acc = 0.0;
        for k in start..n_dev.saturating_sub(1) {
            let fk = ldf[k];
            let sk2 = sigma_sq[k];
            let c_hat = proj[i * n_dev + k];
            let s = s_col[k];
            if fk > 0.0 && c_hat > 0.0 && s > 0.0 {
                acc += (sk2 / (fk * fk)) * (1.0 / c_hat + 1.0 / s);
            }
        }
        let u = ultimate[i];
        mse[i] = u * u * acc;
    }

    let standard_error: Vec<f64> = mse.iter().map(|value| value.sqrt()).collect();
    let cv: Vec<f64> = standard_error
        .iter()
        .zip(reserve.iter())
        .map(|(standard_error, reserve)| {
            if *reserve > 0.0 {
                standard_error / reserve
            } else {
                0.0
            }
        })
        .collect();
    let total_reserve: f64 = reserve.iter().sum();

    let mut total_mse: f64 = mse.iter().sum();
    for i in 0..n_origin {
        for j in (i + 1)..n_origin {
            let start = latest_dev[i].max(latest_dev[j]);
            let mut cov_sum = 0.0;
            for k in start..n_dev.saturating_sub(1) {
                let fk = ldf[k];
                let sk2 = sigma_sq[k];
                let s = s_col[k];
                if fk > 0.0 && s > 0.0 {
                    cov_sum += sk2 / (fk * fk * s);
                }
            }
            total_mse += 2.0 * ultimate[i] * ultimate[j] * cov_sum;
        }
    }

    if !total_mse.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    let total_standard_error = total_mse.max(0.0).sqrt();
    let total_cv = if total_reserve > 0.0 {
        total_standard_error / total_reserve
    } else {
        0.0
    };

    let result = Mack {
        ldf,
        sigma_sq,
        ultimate,
        reserve,
        standard_error,
        cv,
        total_reserve,
        total_mse,
        total_standard_error,
        total_cv,
    };
    validate_mack_result(&result)?;
    Ok((result, excluded))
}

fn zero_to_positive_pairs<'a>(
    t: &'a TriangleView<'_>,
    observed_counts: impl Iterator<Item = usize> + 'a,
) -> impl Iterator<Item = MackExcludedPair> + 'a {
    observed_counts
        .enumerate()
        .flat_map(move |(origin, count)| {
            (0..count.saturating_sub(1)).filter_map(move |from_dev| {
                let to_dev = from_dev + 1;
                (t.get(origin, from_dev) == 0.0 && t.get(origin, to_dev) > 0.0).then_some(
                    MackExcludedPair {
                        origin,
                        from_dev,
                        to_dev,
                    },
                )
            })
        })
}

fn zero_to_positive_error(pair: MackExcludedPair) -> ReservingError {
    ReservingError::ZeroToPositiveDevelopment {
        origin: pair.origin,
        from_dev: pair.from_dev,
        to_dev: pair.to_dev,
    }
}

/// Run Mack analysis after validating square-triangle and development inputs.
///
/// Defaults to [`MonotonicityPolicy::AllowNegativeIncrements`] because Mack's
/// (1993) assumptions do not require monotonically increasing rows (allowing
/// incurred case-reserve releases and canonical benchmarks such as Mack's RAA
/// triangle). Use [`analyze_with_policy`] with [`MonotonicityPolicy::Strict`]
/// to enforce monotone paid triangles, or [`analyze_with_tail_uncertainty`] to
/// incorporate Mack (1999) tail variance.
///
/// # Example
/// ```rust
/// use reserving_kernels::{Triangle, stochastic::mack};
///
/// let tri = Triangle::try_from_upper_rows(&[
///     &[100.0, 160.0, 195.0, 205.0],
///     &[120.0, 190.0, 232.0],
///     &[135.0, 218.0],
///     &[150.0],
/// ])?;
/// let res = mack::analyze(&tri.view(), 1.0)?;
/// assert!(res.total_reserve > 0.0);
/// assert!(res.total_standard_error > 0.0);
/// # Ok::<(), reserving_kernels::ReservingError>(())
/// ```
pub fn analyze(t: &TriangleView<'_>, tail: f64) -> Result<Mack, ReservingError> {
    analyze_with_policy(t, tail, MonotonicityPolicy::AllowNegativeIncrements)
}

/// Run Mack analysis under an explicit [`MonotonicityPolicy`].
pub fn analyze_with_policy(
    t: &TriangleView<'_>,
    tail: f64,
    policy: MonotonicityPolicy,
) -> Result<Mack, ReservingError> {
    analyze_with_tail_uncertainty_and_policy(t, MackTailSpec::fixed(tail), policy)
}

/// Run Mack (1999) recursive standard-error analysis including tail uncertainty.
pub fn analyze_with_tail_uncertainty(
    t: &TriangleView<'_>,
    tail_spec: MackTailSpec,
) -> Result<Mack, ReservingError> {
    analyze_with_tail_uncertainty_and_policy(
        t,
        tail_spec,
        MonotonicityPolicy::AllowNegativeIncrements,
    )
}

/// Run Mack (1999) recursive standard-error analysis with explicit tail
/// uncertainty and [`MonotonicityPolicy`].
pub fn analyze_with_tail_uncertainty_and_policy(
    t: &TriangleView<'_>,
    tail_spec: MackTailSpec,
    policy: MonotonicityPolicy,
) -> Result<Mack, ReservingError> {
    validate_triangle(t)?;
    if policy == MonotonicityPolicy::Strict {
        validate_monotone_cumulative(t)?;
    }
    validate_tail_spec(tail_spec, policy)?;
    let n = t.n_origins;
    if n < 3 {
        return Err(ReservingError::InvalidParameter(
            "Mack variance estimation requires at least a 3x3 triangle",
        ));
    }
    if let Some(pair) = zero_to_positive_pairs(t, (1..=n).rev()).next() {
        return Err(zero_to_positive_error(pair));
    }
    let result = analyze_with_tail_spec_unchecked(t, tail_spec);
    if result.ldf.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(ReservingError::DivideByZero("development denominator"));
    }
    if result.sigma_sq.iter().any(|v| !v.is_finite()) {
        return Err(ReservingError::NotFinite);
    }
    validate_mack_result(&result)?;
    Ok(result)
}

/// Configuration for generalized Mack chain-ladder analysis with custom
/// weighting exponent `alpha` (Murphy 1994; `mages/ChainLadder`) and optional
/// per-cell outlier/exclusion weights.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MackOptions {
    /// Tail factor and optional Mack (1999) tail variance specification.
    pub tail_spec: MackTailSpec,
    /// Variance weighting exponent $\alpha$ (`mages/ChainLadder` convention):
    /// link ratios are weighted by $C_{i,k}^{\alpha}$, so
    /// - `1.0` (default): classical volume-weighted chain ladder (Mack 1993)
    /// - `0.0`: unweighted simple average of individual link ratios
    /// - `2.0`: OLS regression of $C_{i,k+1}$ on $C_{i,k}$ through the origin
    pub alpha: f64,
    /// Monotonicity validation policy for the cumulative input triangle.
    pub policy: MonotonicityPolicy,
    /// Optional row-major cell weight mask of length `n_origins * n_devs`
    /// (`0.0` excludes a link from LDF and $\hat{\sigma}_k^2$ estimation;
    /// positive values scale the cell's weight).
    pub weights: Option<Vec<f64>>,
}

impl Default for MackOptions {
    fn default() -> Self {
        Self {
            tail_spec: MackTailSpec::fixed(1.0),
            alpha: 1.0,
            policy: MonotonicityPolicy::AllowNegativeIncrements,
            weights: None,
        }
    }
}

impl MackOptions {
    /// Set the variance weighting exponent $\alpha$ (`0.0`, `1.0`, or `2.0`).
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    /// Set the tail specification.
    pub fn with_tail_spec(mut self, tail_spec: MackTailSpec) -> Self {
        self.tail_spec = tail_spec;
        self
    }

    /// Set the monotonicity validation policy.
    pub fn with_policy(mut self, policy: MonotonicityPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Set a row-major cell weight / outlier-exclusion mask.
    pub fn with_weights(mut self, weights: Vec<f64>) -> Self {
        self.weights = Some(weights);
        self
    }
}

/// Run generalized Mack (1993 / 1999) / Murphy (1994) analysis with explicit
/// `alpha` weighting and optional cell weight/exclusion mask.
///
/// Zero cells follow [`analyze`]: a pair `C_{i,k} = 0 → C_{i,k+1} > 0` whose
/// start cell has positive weight returns
/// [`ReservingError::ZeroToPositiveDevelopment`] (mask it with weight `0.0`
/// to exclude it), and zero → zero pairs are skipped and not counted in the
/// σ² degrees of freedom. With `alpha = 1` and all-ones weights the result
/// equals [`analyze_with_tail_uncertainty_and_policy`] up to rounding.
pub fn analyze_with_options(
    t: &TriangleView<'_>,
    options: &MackOptions,
) -> Result<Mack, ReservingError> {
    if !options.alpha.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    if options.weights.is_none() && (options.alpha - 1.0).abs() <= 1e-12 {
        return analyze_with_tail_uncertainty_and_policy(t, options.tail_spec, options.policy);
    }

    validate_triangle(t)?;
    if options.policy == MonotonicityPolicy::Strict {
        validate_monotone_cumulative(t)?;
    }
    validate_tail_spec(options.tail_spec, options.policy)?;

    let n = t.n_origins.min(t.n_devs);
    if n < 3 {
        return Err(ReservingError::InvalidParameter(
            "Mack variance estimation requires at least a 3x3 triangle",
        ));
    }
    if let Some(ref w) = options.weights {
        if t.n_origins.checked_mul(t.n_devs) != Some(w.len()) {
            return Err(ReservingError::ShapeMismatch);
        }
        if w.iter().any(|&v| !v.is_finite()) {
            return Err(ReservingError::NotFinite);
        }
        if w.iter().any(|&v| v < 0.0) {
            return Err(ReservingError::Negative);
        }
    }

    let alpha = options.alpha;
    let cell_w = |i: usize, k: usize| -> f64 {
        options
            .weights
            .as_ref()
            .map_or(1.0, |w| w.get(i * t.n_devs + k).copied().unwrap_or(0.0))
    };

    // Same zero-to-positive rule as `analyze` (and in the same origin-major
    // order), applied to every pair whose start cell carries positive weight:
    // a pair `0 -> C > 0` has no defined link ratio. Weight-0 cells are the
    // caller's explicit exclusions and are skipped. Zero -> zero pairs carry no
    // ratio information and are skipped below (not counted in the σ² dof).
    // Negative cells are rejected by `validate_triangle`.
    if let Some(pair) =
        zero_to_positive_pairs(t, (1..=n).rev()).find(|p| cell_w(p.origin, p.from_dev) > 0.0)
    {
        return Err(zero_to_positive_error(pair));
    }

    let n_steps = n - 1;
    let mut ldf = vec![1.0; n_steps];
    let mut s_col = vec![0.0; n_steps];
    let mut sigma_sq_obs: Vec<Option<f64>> = vec![None; n_steps];

    for k in 0..n_steps {
        let nk = n - 1 - k;
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..nk {
            let w = cell_w(i, k);
            if w <= 0.0 {
                continue;
            }
            let c0 = t.get(i, k);
            let c1 = t.get(i, k + 1);
            if !c0.is_finite() || !c1.is_finite() || c0 <= 0.0 {
                continue;
            }
            let c_pow = c0.powf(alpha);
            num += w * c_pow * (c1 / c0);
            den += w * c_pow;
        }
        if !den.is_finite() || !num.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        if den <= 0.0 {
            return Err(ReservingError::DivideByZero("mack weighted denominator"));
        }
        let fk = num / den;
        if !fk.is_finite() || fk <= 0.0 {
            return Err(ReservingError::NotFinite);
        }
        ldf[k] = fk;
        s_col[k] = den;

        let mut active = 0usize;
        let mut sse = 0.0;
        for i in 0..nk {
            let w = cell_w(i, k);
            if w <= 0.0 {
                continue;
            }
            let c0 = t.get(i, k);
            let c1 = t.get(i, k + 1);
            if !c0.is_finite() || !c1.is_finite() || c0 <= 0.0 {
                continue;
            }
            active += 1;
            let diff = (c1 / c0) - fk;
            sse += w * c0.powf(alpha) * diff * diff;
        }
        if active >= 2 {
            if !sse.is_finite() {
                return Err(ReservingError::NotFinite);
            }
            sigma_sq_obs[k] = Some((sse / (active - 1) as f64).max(0.0));
        }
    }

    // Any link with fewer than two active (unmasked, positive-denominator)
    // pairs is treated as missing and extrapolated with Mack's (1993) min-rule,
    // exactly as in `analyze` / `analyze_observed_counts`.
    let sigma_sq = extrapolate_missing_sigma(&sigma_sq_obs);
    if sigma_sq.iter().any(|v| !v.is_finite()) {
        return Err(ReservingError::InvalidParameter(
            "Mack sigma^2 cannot be extrapolated: the first development link has fewer than two active pairs",
        ));
    }

    let tail = options.tail_spec.tail_factor;
    let tail_se_sq = options.tail_spec.tail_se * options.tail_spec.tail_se;
    let latest = latest_diagonal(t);

    let mut proj = vec![0.0; n * n];
    for i in 0..n {
        let start = n - 1 - i;
        proj[i * n + start] = latest[i];
        for k in (start + 1)..n {
            proj[i * n + k] = proj[i * n + k - 1] * ldf[k - 1];
        }
    }

    let mut ultimate = vec![0.0; n];
    let mut reserve = vec![0.0; n];
    for i in 0..n {
        ultimate[i] = proj[i * n + (n - 1)] * tail;
        reserve[i] = ultimate[i] - latest[i];
    }

    let mut mse = vec![0.0; n];
    for i in 0..n {
        let c_last = proj[i * n + (n - 1)];
        let mut pre_tail_mse = 0.0;
        if i >= 1 {
            let start = n - 1 - i;
            let mut acc = 0.0;
            for k in start..n_steps {
                let fk = ldf[k];
                let sk2 = sigma_sq[k];
                let c_hat = proj[i * n + k];
                let s = s_col[k];
                if fk > 0.0 && c_hat > 0.0 && s > 0.0 {
                    acc += (sk2 / (fk * fk)) * (1.0 / c_hat.powf(alpha) + 1.0 / s);
                }
            }
            pre_tail_mse = c_last * c_last * acc;
        }
        let tail_process = if c_last > 0.0 {
            c_last * options.tail_spec.tail_sigma_sq
        } else {
            0.0
        };
        let tail_param = c_last * c_last * tail_se_sq;
        mse[i] = tail * tail * pre_tail_mse + tail_process + tail_param;
    }

    let standard_error: Vec<f64> = mse
        .iter()
        .map(|&m| {
            if m.is_finite() {
                m.max(0.0).sqrt()
            } else {
                f64::NAN
            }
        })
        .collect();
    let cv: Vec<f64> = standard_error
        .iter()
        .zip(reserve.iter())
        .map(|(s, r)| if *r > 0.0 { s / r } else { 0.0 })
        .collect();
    let total_reserve: f64 = reserve.iter().sum();

    let mut total_mse: f64 = mse.iter().sum();
    for i in 0..n {
        let c_last_i = proj[i * n + (n - 1)];
        let start = n - 1 - i;
        let mut cov_sum = 0.0;
        if i >= 1 {
            for k in start..n_steps {
                let fk = ldf[k];
                let sk2 = sigma_sq[k];
                let s = s_col[k];
                if fk > 0.0 && s > 0.0 {
                    cov_sum += sk2 / (fk * fk * s);
                }
            }
        }
        for j in (i + 1)..n {
            let c_last_j = proj[j * n + (n - 1)];
            total_mse +=
                2.0 * ultimate[i] * ultimate[j] * cov_sum + 2.0 * c_last_i * c_last_j * tail_se_sq;
        }
    }

    let total_standard_error = if total_mse.is_finite() {
        total_mse.max(0.0).sqrt()
    } else {
        f64::NAN
    };
    let total_cv = if total_reserve > 0.0 {
        total_standard_error / total_reserve
    } else {
        0.0
    };

    let result = Mack {
        ldf,
        sigma_sq,
        ultimate,
        reserve,
        standard_error,
        cv,
        total_reserve,
        total_mse,
        total_standard_error,
        total_cv,
    };
    validate_mack_result(&result)?;
    Ok(result)
}

/// All-`NaN` result for malformed input to the unchecked kernels.
fn nan_mack(n: usize) -> Mack {
    let m = n.saturating_sub(1);
    Mack {
        ldf: vec![f64::NAN; m],
        sigma_sq: vec![f64::NAN; m],
        ultimate: vec![f64::NAN; n],
        reserve: vec![f64::NAN; n],
        standard_error: vec![f64::NAN; n],
        cv: vec![f64::NAN; n],
        total_reserve: f64::NAN,
        total_mse: f64::NAN,
        total_standard_error: f64::NAN,
        total_cv: f64::NAN,
    }
}

fn validate_mack_result(result: &Mack) -> Result<(), ReservingError> {
    if !result.total_reserve.is_finite()
        || !result.total_mse.is_finite()
        || !result.total_standard_error.is_finite()
        || !result.total_cv.is_finite()
        || result.ultimate.iter().any(|v| !v.is_finite())
        || result.reserve.iter().any(|v| !v.is_finite())
        || result.standard_error.iter().any(|v| !v.is_finite())
        || result.cv.iter().any(|v| !v.is_finite())
    {
        return Err(ReservingError::NotFinite);
    }
    Ok(())
}

fn validate_tail_spec(
    spec: MackTailSpec,
    policy: MonotonicityPolicy,
) -> Result<(), ReservingError> {
    validate_tail_with_policy(spec.tail_factor, policy)?;
    if !spec.tail_sigma_sq.is_finite() || !spec.tail_se.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    if spec.tail_sigma_sq < 0.0 || spec.tail_se < 0.0 {
        return Err(ReservingError::Negative);
    }
    Ok(())
}
