//! Shared link-ratio averaging kernels.
//!
//! Every age-to-age selection method in the crate (square [`crate::deterministic::ldf`]
//! selectors, ragged/observed-count selectors in
//! [`crate::preprocessing::ragged`], and link-ratio diagnostics) reduces to an
//! average over the `(C_{i,j}, C_{i,j+1})` pairs of one development link. This
//! module is the single definition of those averages so all callers agree
//! bit-for-bit.
//!
//! Conventions:
//!
//! * A [`LinkPair`] is one *scheduled-observed* origin row for the link (both
//!   cells inside the observed geometry). Values are passed through unfiltered:
//!   volume-weighted sums propagate `NaN`, while ratio-based methods skip
//!   pairs whose individual ratio is undefined (`C_{i,j} <= 0` or non-finite
//!   `C_{i,j+1}`), exactly like [`crate::preprocessing::triangle::age_to_age`].
//! * Pairs are ordered oldest origin first; "last `n`" windows take the tail.
//! * Every average returns `NaN` when the link has no usable data, so checked
//!   engines surface `NotFinite` / `DivideByZero` instead of a silent `1.0`.

use crate::types::TriangleView;

/// One scheduled-observed origin row for development link `j -> j + 1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LinkPair {
    /// Origin row index.
    pub(crate) origin: usize,
    /// Cumulative value at development `j` (ratio denominator).
    pub(crate) current: f64,
    /// Cumulative value at development `j + 1` (ratio numerator).
    pub(crate) next: f64,
}

impl LinkPair {
    /// Individual link ratio `next / current`, or `None` when undefined.
    #[inline]
    pub(crate) fn ratio(self) -> Option<f64> {
        if self.current.is_finite() && self.current > 0.0 && self.next.is_finite() {
            let r = self.next / self.current;
            r.is_finite().then_some(r)
        } else {
            None
        }
    }
}

/// Number of development links of a view: `n − 1` for square views and
/// `n_devs − 1` for rectangular views (whose rows are read by observed prefix).
pub(crate) fn n_links(t: &TriangleView<'_>) -> usize {
    if t.n_origins == t.n_devs {
        t.n_origins.saturating_sub(1)
    } else {
        t.n_devs.saturating_sub(1)
    }
}

/// Scheduled-observed pairs for link `dev -> dev + 1`.
///
/// Square views use right-triangle geometry (`i + dev + 1 < n`). Rectangular
/// views use each row's observed prefix ([`TriangleView::observed_len`]), so
/// tall and wide triangles contribute every observed link. Out-of-range `dev`
/// or a malformed view yields no pairs.
pub(crate) fn link_pairs(t: &TriangleView<'_>, dev: usize) -> Vec<LinkPair> {
    if t.n_origins != t.n_devs {
        let Some(next_dev) = dev.checked_add(1) else {
            return Vec::new();
        };
        if next_dev >= t.n_devs || !t.is_well_formed() {
            return Vec::new();
        }
        return (0..t.n_origins)
            .filter(|&origin| t.observed_len(origin) > next_dev)
            .map(|origin| LinkPair {
                origin,
                current: t.get(origin, dev),
                next: t.get(origin, next_dev),
            })
            .collect();
    }
    let n = t.n_origins.min(t.n_devs);
    let Some(next_dev) = dev.checked_add(1) else {
        return Vec::new();
    };
    let Some(expected_len) = t.n_origins.checked_mul(t.n_devs) else {
        return Vec::new();
    };
    if next_dev >= n || t.data.len() < expected_len {
        return Vec::new();
    }
    (0..n - next_dev)
        .map(|origin| LinkPair {
            origin,
            current: t.data[origin * t.n_devs + dev],
            next: t.data[origin * t.n_devs + next_dev],
        })
        .collect()
}

/// Scheduled-observed pairs for link `dev -> dev + 1` keyed by per-origin
/// observed counts (`counts[i] > dev + 1`). Shape mismatches yield no pairs.
pub(crate) fn link_pairs_observed_counts(
    cum: &[f64],
    n_origin: usize,
    n_dev: usize,
    counts: &[usize],
    dev: usize,
) -> Vec<LinkPair> {
    let Some(next_dev) = dev.checked_add(1) else {
        return Vec::new();
    };
    if n_origin.checked_mul(n_dev) != Some(cum.len())
        || counts.len() != n_origin
        || next_dev >= n_dev
    {
        return Vec::new();
    }
    (0..n_origin)
        .filter(|&origin| counts[origin] > next_dev)
        .map(|origin| LinkPair {
            origin,
            current: cum[origin * n_dev + dev],
            next: cum[origin * n_dev + next_dev],
        })
        .collect()
}

/// Most recent `last_n` pairs (`last_n == 0` keeps all pairs).
#[inline]
pub(crate) fn recent(pairs: &[LinkPair], last_n: usize) -> &[LinkPair] {
    if last_n == 0 || last_n >= pairs.len() {
        pairs
    } else {
        &pairs[pairs.len() - last_n..]
    }
}

/// Defined individual ratios in pair order.
pub(crate) fn ratios(pairs: &[LinkPair]) -> Vec<f64> {
    pairs.iter().filter_map(|pair| pair.ratio()).collect()
}

// TwoSum recovers the rounding residual without ordering the operands.
#[inline]
pub(crate) fn accumulate(sum: &mut f64, correction: &mut f64, value: f64) {
    let next = *sum + value;
    let part = next - *sum;
    *correction += (*sum - (next - part)) + (value - part);
    *sum = next;
}

#[inline]
pub(crate) fn corrected_ratio(a: f64, b: f64, ac: f64, bc: f64) -> f64 {
    let den = b + bc;
    let num = a + ac;
    if !den.is_finite() || den <= 0.0 || !num.is_finite() {
        return f64::NAN;
    }
    if ac == 0.0 && bc == 0.0 {
        return num / den;
    }
    // With severe cancellation the low component may dominate the high one.
    if b <= 0.0 || bc.abs() > b * f64::EPSILON.sqrt() || ac.abs() > a.abs() * f64::EPSILON.sqrt() {
        return num / den;
    }
    let q = a / b;
    if !q.is_normal() || !a.is_normal() || !b.is_normal() {
        return num / den;
    }
    let residual = (-q).mul_add(b, a) + (-q).mul_add(bc, ac);
    q + residual / b
}

/// Keep the low parts until division so all selection paths round the same way.
#[derive(Clone, Copy, Default)]
pub(crate) struct LinkSums {
    numerator: f64,
    denominator: f64,
    num_error: f64,
    den_error: f64,
}

impl LinkSums {
    #[inline]
    pub(crate) fn add(&mut self, current: f64, next: f64) {
        accumulate(&mut self.denominator, &mut self.den_error, current);
        accumulate(&mut self.numerator, &mut self.num_error, next);
    }

    pub(crate) fn numerator(self) -> f64 {
        self.numerator + self.num_error
    }
    pub(crate) fn denominator(self) -> f64 {
        self.denominator + self.den_error
    }

    #[inline]
    pub(crate) fn factor(self) -> f64 {
        corrected_ratio(
            self.numerator,
            self.denominator,
            self.num_error,
            self.den_error,
        )
    }
}

/// Volume-weighted factor `Σ next / Σ current` over every pair.
///
/// Rows with `current == 0` contribute their `next` mass (the classical
/// chain-ladder definition). Returns `NaN` when `Σ current <= 0`.
pub(crate) fn volume_weighted(pairs: &[LinkPair]) -> f64 {
    let mut sums = LinkSums::default();
    for pair in pairs {
        sums.add(pair.current, pair.next);
    }
    sums.factor()
}

/// Simple (straight) average of defined individual ratios; `NaN` if none.
pub(crate) fn simple_average(pairs: &[LinkPair]) -> f64 {
    let mut sum = 0.0;
    let mut count = 0_usize;
    for ratio in pairs.iter().filter_map(|pair| pair.ratio()) {
        sum += ratio;
        count += 1;
    }
    if count > 0 {
        sum / count as f64
    } else {
        f64::NAN
    }
}

/// Median of defined individual ratios; `NaN` if none.
pub(crate) fn median(pairs: &[LinkPair]) -> f64 {
    let mut values = ratios(pairs);
    median_in_place(&mut values)
}

/// Median of a scratch slice (sorted in place); `NaN` if empty.
pub(crate) fn median_in_place(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let k = values.len();
    if k == 0 {
        f64::NAN
    } else if k % 2 == 1 {
        values[k / 2]
    } else {
        f64::midpoint(values[k / 2 - 1], values[k / 2])
    }
}

/// Mean of defined individual ratios after dropping the first-occurring
/// minimum and maximum (falls back to the simple average below 3 ratios).
/// `NaN` if no ratio is defined.
pub(crate) fn ex_hi_lo(pairs: &[LinkPair]) -> f64 {
    let values = ratios(pairs);
    let k = values.len();
    if k == 0 {
        return f64::NAN;
    }
    if k < 3 {
        return values.iter().sum::<f64>() / k as f64;
    }
    let mut min_idx = 0_usize;
    let mut max_idx = 0_usize;
    for (idx, &v) in values.iter().enumerate().skip(1) {
        if v < values[min_idx] {
            min_idx = idx;
        }
        if v > values[max_idx] {
            max_idx = idx;
        }
    }
    if min_idx == max_idx {
        // All ratios equal: drop any two distinct entries.
        max_idx = 1;
    }
    let mut sum = 0.0;
    for (idx, &v) in values.iter().enumerate() {
        if idx != min_idx && idx != max_idx {
            sum += v;
        }
    }
    sum / ((k - 2) as f64)
}

/// Geometric mean of individual ratios over pairs with strictly positive,
/// finite `current` and `next`; `NaN` if no such pair exists.
pub(crate) fn geometric(pairs: &[LinkPair]) -> f64 {
    let mut log_sum = 0.0;
    let mut count = 0_usize;
    for pair in pairs {
        let (a, b) = (pair.current, pair.next);
        if a.is_finite() && b.is_finite() && a > 0.0 && b > 0.0 {
            log_sum += b.ln() - a.ln();
            count += 1;
        }
    }
    if count > 0 {
        (log_sum / count as f64).exp()
    } else {
        f64::NAN
    }
}

/// Sample (`n − 1`) standard deviation of the defined individual ratios
/// around `mean`; `0.0` with fewer than two ratios.
pub(crate) fn ratio_sample_std_dev(pairs: &[LinkPair], mean: f64) -> f64 {
    let values = ratios(pairs);
    if values.len() <= 1 || !mean.is_finite() {
        return 0.0;
    }
    let variance =
        values.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (values.len() as f64 - 1.0);
    variance.sqrt()
}

/// Mack (1993) link variance estimate
/// `σ²_j = 1/(n_j − 1) · Σ_i C_{i,j} (C_{i,j+1}/C_{i,j} − f_j)²`
/// over pairs with a defined ratio (`n_j` counts those pairs).
///
/// Returns `NaN` when fewer than two pairs contribute (the estimator is
/// undefined; callers extrapolate via the Mack min-rule or skip the link).
pub(crate) fn mack_sigma_sq(pairs: &[LinkPair], factor: f64) -> f64 {
    if !factor.is_finite() {
        return f64::NAN;
    }
    let mut acc = 0.0;
    let mut count = 0_usize;
    for pair in pairs {
        if let Some(ratio) = pair.ratio() {
            acc += pair.current * (ratio - factor).powi(2);
            count += 1;
        }
    }
    if count < 2 {
        f64::NAN
    } else {
        acc / (count as f64 - 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(origin: usize, current: f64, next: f64) -> LinkPair {
        LinkPair {
            origin,
            current,
            next,
        }
    }

    #[test]
    fn averages_match_hand_values() {
        let pairs = [
            pair(0, 100.0, 150.0),
            pair(1, 200.0, 240.0),
            pair(2, 100.0, 160.0),
            pair(3, 0.0, 50.0),
        ];
        // VW includes the zero-denominator row's numerator mass.
        assert!((volume_weighted(&pairs) - 600.0 / 400.0).abs() < 1e-15);
        assert!((simple_average(&pairs) - (1.5 + 1.2 + 1.6) / 3.0).abs() < 1e-15);
        assert!((median(&pairs) - 1.5).abs() < 1e-15);
        assert!((ex_hi_lo(&pairs) - 1.5).abs() < 1e-15);
        let geo = (1.5_f64 * 1.2 * 1.6).cbrt();
        assert!((geometric(&pairs) - geo).abs() < 1e-14);
        assert_eq!(recent(&pairs, 2), &pairs[2..]);
        assert_eq!(recent(&pairs, 0), &pairs[..]);
        assert_eq!(recent(&pairs, 9), &pairs[..]);
    }

    #[test]
    fn no_data_returns_nan() {
        let none: [LinkPair; 0] = [];
        let zero = [pair(0, 0.0, 0.0)];
        for p in [&none[..], &zero[..]] {
            assert!(volume_weighted(p).is_nan());
            assert!(simple_average(p).is_nan());
            assert!(median(p).is_nan());
            assert!(ex_hi_lo(p).is_nan());
            assert!(geometric(p).is_nan());
            assert!(mack_sigma_sq(p, 1.0).is_nan());
        }
    }

    #[test]
    fn mack_sigma_uses_n_minus_one() {
        let pairs = [pair(0, 100.0, 150.0), pair(1, 100.0, 130.0)];
        let f = volume_weighted(&pairs);
        // f = 1.4; Σ C (F - f)² = 100·0.01 + 100·0.01 = 2; σ² = 2 / (2 − 1).
        assert!((mack_sigma_sq(&pairs, f) - 2.0).abs() < 1e-12);
        assert!(mack_sigma_sq(&pairs[..1], f).is_nan());
    }

    #[test]
    fn ex_hi_lo_all_equal_drops_two() {
        let pairs = [pair(0, 1.0, 2.0), pair(1, 1.0, 2.0), pair(2, 1.0, 2.0)];
        assert!((ex_hi_lo(&pairs) - 2.0).abs() < 1e-15);
    }

    #[test]
    fn non_finite_inputs_are_rejected() {
        let inf_den = pair(0, f64::INFINITY, 100.0);
        assert!(inf_den.ratio().is_none());
        assert!(volume_weighted(&[inf_den]).is_nan());
        assert!(simple_average(&[inf_den]).is_nan());
        assert!(mack_sigma_sq(&[inf_den, pair(1, 100.0, 150.0)], 1.5).is_nan());

        let inf_num = pair(0, 100.0, f64::INFINITY);
        assert!(inf_num.ratio().is_none());
        assert!(volume_weighted(&[inf_num]).is_nan());

        // Quotient overflow is rejected rather than yielding +inf.
        let overflow = pair(0, 1e-308, 1e300);
        assert!(overflow.ratio().is_none());
    }

    #[test]
    fn median_and_sample_std_dev_edge_cases() {
        let mut even = [4.0, 1.0, 3.0, 2.0];
        assert!((median_in_place(&mut even) - 2.5).abs() < 1e-15);
        assert!(median_in_place(&mut []).is_nan());

        // Ratios [1.0, 2.0, 3.0], mean 2.0 -> sample variance = 2 / 2 = 1.0.
        let pairs = [
            pair(0, 10.0, 10.0),
            pair(1, 10.0, 20.0),
            pair(2, 10.0, 30.0),
        ];
        assert!((ratio_sample_std_dev(&pairs, 2.0) - 1.0).abs() < 1e-15);
        assert_eq!(ratio_sample_std_dev(&pairs[..1], 1.0), 0.0);
        assert_eq!(ratio_sample_std_dev(&pairs, f64::NAN), 0.0);
    }

    #[test]
    fn link_pairs_guards_overflow_and_bounds() {
        let data = [1.0, 2.0, 3.0, f64::NAN];
        let empty: [LinkPair; 0] = [];
        let view = TriangleView {
            n_origins: 2,
            n_devs: 2,
            data: &data,
        };
        assert_eq!(link_pairs(&view, usize::MAX), empty);
        assert_eq!(link_pairs(&view, 1), empty);

        let huge = TriangleView {
            n_origins: usize::MAX,
            n_devs: 2,
            data: &data,
        };
        assert_eq!(link_pairs(&huge, 0), empty);
        assert_eq!(
            link_pairs_observed_counts(&data, usize::MAX, 2, &[], 0),
            empty
        );
        assert_eq!(
            link_pairs_observed_counts(&data, 2, 2, &[2, 1], usize::MAX),
            empty
        );
    }
}
