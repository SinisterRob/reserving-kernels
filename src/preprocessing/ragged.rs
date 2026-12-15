//! Factor selection for rectangular cumulative triangles.
//!
//! Inputs are row-major losses in consistent units; counts identify each row
//! observed prefix at the caller's valuation date. No calendar assumptions are
//! introduced here. Unselectable links produce NaN; callers validate results.
//!
//! All selectors delegate to the crate's shared averaging kernels (the same
//! definitions used by [`crate::deterministic::ldf`]); they never panic. On a
//! shape mismatch (`cum.len() != n_o * n_d`, `counts.len() != n_o`, or
//! `out.len() != n_d - 1`) every element of `out` is set to `NaN`.

use crate::deterministic::averaging::{self, LinkPair};

fn fill_links(
    cum: &[f64],
    n_o: usize,
    n_d: usize,
    counts: &[usize],
    out: &mut [f64],
    average: impl Fn(&[LinkPair]) -> f64,
) {
    if n_o.checked_mul(n_d) != Some(cum.len())
        || counts.len() != n_o
        || counts.iter().any(|&width| width > n_d)
        || out.len() != n_d.saturating_sub(1)
    {
        out.fill(f64::NAN);
        return;
    }
    for (j, slot) in out.iter_mut().enumerate() {
        *slot = average(&averaging::link_pairs_observed_counts(
            cum, n_o, n_d, counts, j,
        ));
    }
}

/// Counts-aware simple average. `last_n=Some(k)` restricts to the `k` most
/// recent eligible origins per link (origins are ordered with oldest first);
/// the window is applied before undefined ratios are skipped. `Some(0)` and
/// `None` both use every eligible origin.
pub fn simple_average_observed_counts(
    cum: &[f64],
    n_o: usize,
    n_d: usize,
    counts: &[usize],
    last_n: Option<usize>,
    out: &mut [f64],
) {
    let window = last_n.unwrap_or(0);
    fill_links(cum, n_o, n_d, counts, out, |pairs| {
        averaging::simple_average(averaging::recent(pairs, window))
    });
}

/// Counts-aware ex-hi/lo (drop largest and smallest ratio per link;
/// fall back to simple average when fewer than 3 pairs).
pub fn ex_hi_lo_observed_counts(
    cum: &[f64],
    n_o: usize,
    n_d: usize,
    counts: &[usize],
    out: &mut [f64],
) {
    fill_links(cum, n_o, n_d, counts, out, averaging::ex_hi_lo);
}

/// Counts-aware volume-weighted, restricted to the `last_n` most recent eligible
/// origins (largest index = most recent in the right-triangle convention).
/// `last_n == 0` uses every eligible origin.
pub fn volume_weighted_last_n_observed_counts(
    cum: &[f64],
    n_o: usize,
    n_d: usize,
    counts: &[usize],
    last_n: usize,
    out: &mut [f64],
) {
    fill_links(cum, n_o, n_d, counts, out, |pairs| {
        averaging::volume_weighted(averaging::recent(pairs, last_n))
    });
}

/// Counts-aware median of individual ratios per link.
pub fn median_observed_counts(
    cum: &[f64],
    n_o: usize,
    n_d: usize,
    counts: &[usize],
    out: &mut [f64],
) {
    fill_links(cum, n_o, n_d, counts, out, averaging::median);
}

/// Counts-aware geometric average of strictly positive individual ratios.
pub fn geometric_average_observed_counts(
    cum: &[f64],
    n_o: usize,
    n_d: usize,
    counts: &[usize],
    out: &mut [f64],
) {
    fill_links(cum, n_o, n_d, counts, out, averaging::geometric);
}
