//! Triangle sanity-check kernels.
//!
//! This module stays below method selection and reserve indication logic. It
//! answers basic structural questions about a row-major triangle before any
//! reserving method consumes it.

use crate::preprocessing::triangle;
use crate::types::TriangleView;

/// Flag emitted for a cell-level diagnostic condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CellFlag {
    /// Origin row index.
    pub origin: usize,
    /// Development column index.
    pub dev: usize,
}

/// Flag emitted for a row-level diagnostic condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct RowFlag {
    /// Origin row index.
    pub origin: usize,
}

/// Summary diagnostics for one triangle.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TriangleDiagnostics {
    /// Number of origin rows.
    pub n_origin: usize,
    /// Number of development columns.
    pub n_dev: usize,
    /// Count of finite observed cells inside the scheduled triangle.
    pub observed_count: usize,
    /// Count of missing cells (`NaN`) inside the scheduled triangle.
    pub missing_count: usize,
    /// Count of observed incremental cells below zero after cumulative differencing.
    pub negative_increment_count: usize,
    /// Count of origin rows with at least one cumulative decrease.
    pub non_monotone_row_count: usize,
    /// Count of origin rows whose latest observed value is exactly zero.
    pub zero_latest_count: usize,
    /// Count of origin rows with zero or one observed cell.
    pub sparse_origin_count: usize,
    /// Latest observed cumulative value by origin under scheduled triangle geometry.
    pub latest_diagonal: Vec<f64>,
}

/// Build a boolean mask for scheduled observed cells.
pub fn observed_mask(t: &TriangleView<'_>) -> Vec<bool> {
    let mut out = vec![false; t.n_origins * t.n_devs];
    for i in 0..t.n_origins {
        for j in 0..t.n_devs {
            out[i * t.n_devs + j] = t.is_scheduled_observed(i, j);
        }
    }
    out
}

/// Latest finite observed cumulative value by origin.
///
/// Returns `NaN` for rows with no finite scheduled observed cells.
pub fn latest_diagonal(t: &TriangleView<'_>) -> Vec<f64> {
    let ages = development_age_by_origin(t);
    ages.iter()
        .enumerate()
        .map(|(origin, &dev)| {
            if dev < t.n_devs {
                t.get(origin, dev)
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// Convert cumulative to incremental using scheduled triangle geometry.
pub fn incremental_from_cumulative(t: &TriangleView<'_>) -> Vec<f64> {
    triangle::cumulative_to_incremental(t)
}

/// Convert incremental to cumulative using scheduled triangle geometry.
pub fn cumulative_from_incremental(t: &TriangleView<'_>) -> Vec<f64> {
    triangle::incremental_to_cumulative(t)
}

/// Flag cells whose incremental emergence is negative.
pub fn negative_increment_flags(t: &TriangleView<'_>) -> Vec<CellFlag> {
    let mut flags = Vec::new();
    for i in 0..t.n_origins {
        for j in 0..t.n_devs {
            if !t.is_scheduled_observed(i, j) {
                continue;
            }
            let cur = t.get(i, j);
            if !cur.is_finite() {
                continue;
            }
            let inc = if j == 0 {
                cur
            } else {
                let prev = t.get(i, j - 1);
                if !prev.is_finite() {
                    continue;
                }
                cur - prev
            };
            if inc < 0.0 {
                flags.push(CellFlag { origin: i, dev: j });
            }
        }
    }
    flags
}

/// Flag origin rows containing at least one cumulative decrease.
pub fn monotonicity_flags(t: &TriangleView<'_>) -> Vec<RowFlag> {
    let mut flags = Vec::new();
    for origin in 0..t.n_origins {
        let mut previous: Option<f64> = None;
        let mut row_flagged = false;
        for dev in 0..t.n_devs {
            if !t.is_scheduled_observed(origin, dev) {
                continue;
            }
            let value = t.get(origin, dev);
            if !value.is_finite() {
                continue;
            }
            if let Some(prev) = previous
                && value < prev
            {
                row_flagged = true;
                break;
            }
            previous = Some(value);
        }
        if row_flagged {
            flags.push(RowFlag { origin });
        }
    }
    flags
}

/// Latest finite observed development age by origin.
///
/// For rows with no finite scheduled observed cells, returns `n_dev`.
pub fn development_age_by_origin(t: &TriangleView<'_>) -> Vec<usize> {
    let mut out = vec![t.n_devs; t.n_origins];
    for origin in 0..t.n_origins {
        let mut latest = None;
        for dev in 0..t.n_devs {
            if t.is_scheduled_observed(origin, dev) && t.get(origin, dev).is_finite() {
                latest = Some(dev);
            }
        }
        if let Some(dev) = latest {
            out[origin] = dev;
        }
    }
    out
}

/// Summarize the structural state of a triangle in a single pass.
///
/// Square views use staircase geometry; rectangular views read each row's
/// observed prefix (see [`TriangleView::is_scheduled_observed`]).
/// `latest_diagonal` has one entry per origin.
pub fn analyze(t: &TriangleView<'_>) -> TriangleDiagnostics {
    analyze_with_lengths(t, |i| t.observed_len(i))
}

pub(crate) fn analyze_with_lengths(
    t: &TriangleView<'_>,
    length: impl Fn(usize) -> usize,
) -> TriangleDiagnostics {
    let mut latest = vec![f64::NAN; t.n_origins];
    let mut observed_count = 0usize;
    let mut missing_count = 0usize;
    let mut sparse_origin_count = 0usize;
    let mut negative_increment_count = 0usize;
    let mut non_monotone_row_count = 0usize;
    let mut zero_latest_count = 0usize;

    for origin in 0..t.n_origins {
        let mut row_observed = 0usize;
        let mut prev_val: Option<f64> = None;
        let mut row_non_monotone = false;
        for dev in 0..length(origin) {
            let value = t.get(origin, dev);
            if value.is_finite() {
                observed_count += 1;
                row_observed += 1;
                if let Some(prev) = prev_val
                    && value < prev
                {
                    negative_increment_count += 1;
                    row_non_monotone = true;
                }
                prev_val = Some(value);
            } else {
                missing_count += 1;
            }
        }
        if row_observed <= 1 {
            sparse_origin_count += 1;
        }
        if row_non_monotone {
            non_monotone_row_count += 1;
        }
        if let Some(last) = prev_val {
            latest[origin] = last;
            if last == 0.0 {
                zero_latest_count += 1;
            }
        }
    }

    TriangleDiagnostics {
        n_origin: t.n_origins,
        n_dev: t.n_devs,
        observed_count,
        missing_count,
        negative_increment_count,
        non_monotone_row_count,
        zero_latest_count,
        sparse_origin_count,
        latest_diagonal: latest,
    }
}
