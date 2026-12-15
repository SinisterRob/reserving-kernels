//! Prevalidated columnar triangle inputs.
//!
//! A loss-development triangle is an `n_origins × n_devs` grid of cumulative
//! amounts (paid or incurred). Cell `(i, j)` is observed iff `i + j ≤ n - 1`
//! for a square triangle. Unobserved cells are represented as `NaN` so the
//! compute kernels stay branch-light — null-handling lives at the ingress
//! boundary (see [`crate::validate`]).

use std::fmt;

use crate::error::ReservingError;
use crate::validate::{
    MonotonicityPolicy, validate_monotone_cumulative_observed_counts, validate_triangle,
};

/// Common interface for reserving method outputs.
///
/// Implemented by core deterministic and stochastic projection types so
/// downstream exhibits, comparison tables, roll-forwards, and portfolio
/// summaries can consume any method uniformly.
pub trait ReserveResult {
    /// Projected ultimate loss by origin.
    fn ultimates(&self) -> &[f64];
    /// Unpaid reserve by origin (`ultimate - latest`).
    fn reserves(&self) -> &[f64];
    /// Total projected ultimate across origins.
    fn total_ultimate(&self) -> f64;
    /// Total unpaid reserve across origins.
    fn total_reserve(&self) -> f64;
}

fn infer_observed_counts(n_origins: usize, n_devs: usize, data: &[f64]) -> Vec<usize> {
    if n_devs == 0 {
        return vec![0; n_origins];
    }
    (0..n_origins)
        .map(|i| {
            let start = i * n_devs;
            let end = (start + n_devs).min(data.len());
            if start >= end {
                return 0;
            }
            data[start..end]
                .iter()
                .take_while(|v| v.is_finite())
                .count()
        })
        .collect()
}

/// Deserialize a `Vec<f64>` where JSON `null` values map back to `f64::NAN`,
/// enabling lossless `serde_json` round-trips for triangles containing `NaN`
/// sentinels in unobserved cells.
pub(crate) fn deserialize_vec_f64_null_as_nan<'de, D>(deserializer: D) -> Result<Vec<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;
    if !deserializer.is_human_readable() {
        return Vec::deserialize(deserializer);
    }
    let opts: Vec<Option<f64>> = Vec::deserialize(deserializer)?;
    Ok(opts.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect())
}

#[derive(serde::Deserialize)]
struct RawTriangle {
    n_origins: usize,
    n_devs: usize,
    #[serde(deserialize_with = "deserialize_vec_f64_null_as_nan")]
    data: Vec<f64>,
}

impl TryFrom<RawTriangle> for Triangle {
    type Error = ReservingError;

    fn try_from(raw: RawTriangle) -> Result<Self, Self::Error> {
        Self::from_flat(raw.n_origins, raw.n_devs, raw.data)
    }
}

/// An `n_origins × n_devs` cumulative loss triangle in row-major layout.
///
/// `data[i * n_devs + j]` is the cumulative loss for origin `i` at
/// development age `j`. Unobserved cells are `NaN`. Supports both standard
/// upper-triangular square geometry (`i + j ≤ n - 1`) and ragged/rectangular
/// row widths via [`Self::observed_counts`].
///
/// Equality (`PartialEq`) treats two `NaN` cells at the same position as equal
/// so `tri == tri.clone()` holds for triangles with unobserved cells.
/// Deserialization maps JSON `null` to `NaN` and validates via [`Self::from_flat`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "RawTriangle")]
pub struct Triangle {
    n_origins: usize,
    n_devs: usize,
    data: Vec<f64>,
    #[serde(skip)]
    observed_counts: Vec<usize>,
    #[serde(skip)]
    monotonicity: MonotonicityPolicy,
}

impl PartialEq for Triangle {
    fn eq(&self, other: &Self) -> bool {
        self.view() == other.view()
    }
}

impl Triangle {
    /// Construct a triangle from a row-major buffer without validation.
    ///
    /// Crate-internal only: callers must guarantee
    /// `data.len() == n_origins * n_devs` (accessors such as
    /// [`Self::latest_diagonal`] index the buffer directly and would panic in
    /// release builds otherwise). Every in-crate caller derives `data` from an
    /// existing validated triangle of the same shape or from a fixed-size
    /// literal. External users must go through [`Self::try_new`] or the
    /// `try_from_*` constructors.
    #[inline]
    #[must_use]
    pub(crate) fn new(n_origins: usize, n_devs: usize, data: Vec<f64>) -> Self {
        debug_assert_eq!(data.len(), n_origins * n_devs);
        let observed_counts = if n_origins == n_devs {
            (0..n_origins).map(|i| n_origins - i).collect()
        } else {
            infer_observed_counts(n_origins, n_devs, &data)
        };
        Self {
            n_origins,
            n_devs,
            data,
            observed_counts,
            monotonicity: MonotonicityPolicy::default(),
        }
    }

    /// Construct and validate a square cumulative triangle.
    ///
    /// This enforces the same shape, finiteness, and non-negative observed-cell
    /// contract used by the checked reserving engines. For ragged or rectangular
    /// triangles, use [`Self::from_flat`] or [`Self::from_rows`].
    pub fn try_new(
        n_origins: usize,
        n_devs: usize,
        data: Vec<f64>,
    ) -> Result<Self, ReservingError> {
        // Checked product first: with untrusted (e.g. deserialized) dimensions
        // `n_origins * n_devs` can overflow and wrap to `data.len()`, which
        // would otherwise let a `2^32 × 2^32` header with empty data through.
        if n_origins == 0 || n_devs == 0 || n_origins.checked_mul(n_devs) != Some(data.len()) {
            return Err(ReservingError::ShapeMismatch);
        }
        let observed_counts: Vec<usize> = (0..n_origins)
            .map(|i| n_origins.saturating_sub(i))
            .collect();
        let mut triangle = Self {
            n_origins,
            n_devs,
            data,
            observed_counts,
            monotonicity: MonotonicityPolicy::default(),
        };
        validate_triangle(&triangle.view())?;
        // Cells below the anti-diagonal are unobserved by construction: store
        // them as `NaN` so equality, serialization, and `from_flat` round-trips
        // never see stale values the validator deliberately ignored.
        for (i, &count) in triangle.observed_counts.iter().enumerate() {
            let row_start = i * n_devs;
            if let Some(row) = triangle.data.get_mut(row_start + count..row_start + n_devs) {
                row.fill(f64::NAN);
            }
        }
        Ok(triangle)
    }

    /// Construct a validated cumulative triangle from per-origin rows.
    ///
    /// Supports both standard upper-triangular square triangles and
    /// ragged/rectangular triangles. Shorter rows are padded with `NaN`.
    /// Each row must contain at least one cell, and all cells must be finite
    /// and non-negative.
    pub fn from_rows<R: AsRef<[f64]>>(rows: &[R]) -> Result<Self, ReservingError> {
        if rows.is_empty() {
            return Err(ReservingError::ShapeMismatch);
        }
        let n_origins = rows.len();
        let mut n_devs = 0usize;
        let mut observed_counts = Vec::with_capacity(n_origins);
        for row in rows {
            let slice = row.as_ref();
            if slice.is_empty() {
                return Err(ReservingError::ShapeMismatch);
            }
            n_devs = n_devs.max(slice.len());
            observed_counts.push(slice.len());
        }
        let total = n_origins
            .checked_mul(n_devs)
            .ok_or(ReservingError::ShapeMismatch)?;
        let mut data = vec![f64::NAN; total];
        for (i, row) in rows.iter().enumerate() {
            for (j, &value) in row.as_ref().iter().enumerate() {
                if !value.is_finite() {
                    return Err(ReservingError::NotFinite);
                }
                if value < 0.0 {
                    return Err(ReservingError::Negative);
                }
                data[i * n_devs + j] = value;
            }
        }
        Ok(Self {
            n_origins,
            n_devs,
            data,
            observed_counts,
            monotonicity: MonotonicityPolicy::default(),
        })
    }

    /// Construct a validated cumulative triangle from per-origin incremental rows.
    ///
    /// Supports both square and ragged/rectangular triangles. Incremental cells
    /// may be negative (e.g., salvage/subrogation or case-reserve releases),
    /// provided every cell is finite and each cumulative balance is non-negative.
    pub fn from_incremental_rows<R: AsRef<[f64]>>(rows: &[R]) -> Result<Self, ReservingError> {
        if rows.is_empty() {
            return Err(ReservingError::ShapeMismatch);
        }
        let n_origins = rows.len();
        let mut n_devs = 0usize;
        let mut observed_counts = Vec::with_capacity(n_origins);
        for row in rows {
            let slice = row.as_ref();
            if slice.is_empty() {
                return Err(ReservingError::ShapeMismatch);
            }
            n_devs = n_devs.max(slice.len());
            observed_counts.push(slice.len());
        }
        let total = n_origins
            .checked_mul(n_devs)
            .ok_or(ReservingError::ShapeMismatch)?;
        let mut data = vec![f64::NAN; total];
        for (i, row) in rows.iter().enumerate() {
            let mut acc = 0.0_f64;
            for (j, &inc) in row.as_ref().iter().enumerate() {
                if !inc.is_finite() {
                    return Err(ReservingError::NotFinite);
                }
                acc += inc;
                if !acc.is_finite() {
                    return Err(ReservingError::NotFinite);
                }
                if acc < 0.0 {
                    return Err(ReservingError::Negative);
                }
                data[i * n_devs + j] = acc;
            }
        }
        Ok(Self {
            n_origins,
            n_devs,
            data,
            observed_counts,
            monotonicity: MonotonicityPolicy::default(),
        })
    }

    /// Construct a validated cumulative triangle from a flat row-major buffer.
    ///
    /// Supports both square and ragged/rectangular triangles. Each row must
    /// begin with one or more finite, non-negative observed cells; once `NaN`
    /// appears in a row, all remaining cells in that row must also be `NaN`.
    pub fn from_flat(
        n_origins: usize,
        n_devs: usize,
        data: Vec<f64>,
    ) -> Result<Self, ReservingError> {
        if n_origins == 0 || n_devs == 0 || n_origins.checked_mul(n_devs) != Some(data.len()) {
            return Err(ReservingError::ShapeMismatch);
        }
        let mut observed_counts = Vec::with_capacity(n_origins);
        for i in 0..n_origins {
            let row = &data[i * n_devs..(i + 1) * n_devs];
            let mut count = 0usize;
            let mut seen_nan = false;
            for &value in row {
                if value.is_nan() {
                    seen_nan = true;
                } else if !value.is_finite() || seen_nan {
                    return Err(ReservingError::NotFinite);
                } else {
                    if value < 0.0 {
                        return Err(ReservingError::Negative);
                    }
                    count += 1;
                }
            }
            if count == 0 {
                return Err(ReservingError::ShapeMismatch);
            }
            observed_counts.push(count);
        }
        Ok(Self {
            n_origins,
            n_devs,
            data,
            observed_counts,
            monotonicity: MonotonicityPolicy::default(),
        })
    }

    /// Set the transient [`MonotonicityPolicy`] for fluent methods on this triangle (not serialized).
    #[inline]
    #[must_use]
    pub fn with_monotonicity(mut self, policy: MonotonicityPolicy) -> Self {
        self.monotonicity = policy;
        self
    }

    /// Return the [`MonotonicityPolicy`] associated with this triangle.
    #[inline]
    pub fn monotonicity(&self) -> MonotonicityPolicy {
        self.monotonicity
    }

    /// Number of observed development periods for each origin row.
    #[inline]
    pub fn observed_counts(&self) -> &[usize] {
        &self.observed_counts
    }

    /// `true` iff this triangle deviates from standard square upper-triangular
    /// geometry (`n_origins == n_devs` and `observed_counts[i] == n - i`).
    #[inline]
    pub fn is_ragged(&self) -> bool {
        if self.n_origins != self.n_devs {
            return true;
        }
        let n = self.n_origins;
        self.observed_counts
            .iter()
            .enumerate()
            .any(|(i, &count)| count != n - i)
    }

    /// Construct a triangle directly from pre-validated parts (crate-internal).
    #[inline]
    #[must_use]
    pub(crate) fn from_parts(
        n_origins: usize,
        n_devs: usize,
        data: Vec<f64>,
        observed_counts: Vec<usize>,
        monotonicity: MonotonicityPolicy,
    ) -> Self {
        debug_assert_eq!(data.len(), n_origins * n_devs);
        debug_assert_eq!(observed_counts.len(), n_origins);
        Self {
            n_origins,
            n_devs,
            data,
            observed_counts,
            monotonicity,
        }
    }

    /// Validate that observed cumulative rows are monotonically non-decreasing.
    pub fn validate_monotonicity(&self) -> Result<(), ReservingError> {
        validate_monotone_cumulative_observed_counts(&self.view(), &self.observed_counts)
    }

    /// Construct and validate a square cumulative triangle directly from
    /// ragged upper-triangle rows (no manual `f64::NAN` padding required).
    ///
    /// Row `i` must have length `n - i` where `n = rows.len() > 0`.
    /// For owned `Vec<Vec<f64>>` inputs, see [`Self::try_from_rows`].
    ///
    /// # Example
    /// ```rust
    /// use reserving_kernels::Triangle;
    ///
    /// let tri = Triangle::try_from_upper_rows(&[
    ///     &[100.0, 160.0, 195.0],
    ///     &[120.0, 190.0],
    ///     &[135.0],
    /// ])?;
    /// assert_eq!(tri.n(), 3);
    /// assert_eq!(tri.latest_diagonal(), vec![195.0, 190.0, 135.0]);
    /// # Ok::<(), reserving_kernels::ReservingError>(())
    /// ```
    pub fn try_from_upper_rows(rows: &[&[f64]]) -> Result<Self, ReservingError> {
        Self::try_from_rows(rows)
    }

    /// Generic variant of [`Self::try_from_upper_rows`] accepting any slice of
    /// row buffers (`&[Vec<f64>]`, `&[&[f64]]`, etc.).
    pub fn try_from_rows<R: AsRef<[f64]>>(rows: &[R]) -> Result<Self, ReservingError> {
        let n = rows.len();
        if n == 0 {
            return Err(ReservingError::ShapeMismatch);
        }
        let total = n.checked_mul(n).ok_or(ReservingError::ShapeMismatch)?;
        let mut data = vec![f64::NAN; total];
        for (i, row) in rows.iter().enumerate() {
            let row = row.as_ref();
            if row.len() != n - i {
                return Err(ReservingError::ShapeMismatch);
            }
            data[i * n..i * n + row.len()].copy_from_slice(row);
        }
        Self::try_new(n, n, data)
    }

    /// Construct and validate a square cumulative triangle by cumulating
    /// incremental upper-triangle rows along each origin period.
    ///
    /// Row `i` must have length `n - i` where `n = rows.len() > 0`.
    pub fn try_from_incremental_rows(rows: &[&[f64]]) -> Result<Self, ReservingError> {
        let n = rows.len();
        if n == 0 {
            return Err(ReservingError::ShapeMismatch);
        }
        let total = n.checked_mul(n).ok_or(ReservingError::ShapeMismatch)?;
        let mut data = vec![f64::NAN; total];
        for (i, row) in rows.iter().enumerate() {
            if row.len() != n - i {
                return Err(ReservingError::ShapeMismatch);
            }
            let mut acc = 0.0;
            for (j, &inc) in row.iter().enumerate() {
                if !inc.is_finite() {
                    return Err(ReservingError::NotFinite);
                }
                acc += inc;
                data[i * n + j] = acc;
            }
        }
        Self::try_new(n, n, data)
    }

    /// Cumulative value at origin `i`, development `j`. `NaN` if unobserved.
    ///
    /// Returns `NaN` if either coordinate is outside the triangle.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.view().get(i, j)
    }

    /// Observed cumulative slice for origin `i` (length `observed_counts[i]`, excluding trailing `NaN`s).
    #[inline]
    pub fn origin_row(&self, i: usize) -> &[f64] {
        let len = self.observed_counts[i];
        let start = i * self.n_devs;
        &self.data[start..start + len]
    }

    /// Number of origin (accident / policy) periods.
    #[inline]
    pub fn n_origins(&self) -> usize {
        self.n_origins
    }

    /// Number of development periods.
    #[inline]
    pub fn n_devs(&self) -> usize {
        self.n_devs
    }

    /// Borrow the underlying row-major slice of length `n_origins * n_devs`.
    #[inline]
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// Square triangle dimension `min(n_origins, n_devs)`.
    #[inline]
    pub fn n(&self) -> usize {
        self.n_origins.min(self.n_devs)
    }

    /// `true` iff the triangle has zero origins or zero development periods.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n_origins == 0 || self.n_devs == 0
    }

    /// Borrow for a kernel that requires a square staircase.
    ///
    /// Returns [`ReservingError::NotSquare`] for a rectangle and
    /// [`ReservingError::ShapeMismatch`] if observed lengths differ from
    /// `n, n-1, …, 1`. This checks the schedule only, not cell values.
    pub fn staircase_view(&self) -> Result<TriangleView<'_>, ReservingError> {
        if self.n_origins != self.n_devs {
            return Err(ReservingError::NotSquare);
        }
        if self.is_ragged() {
            return Err(ReservingError::ShapeMismatch);
        }
        Ok(self.view())
    }

    /// Borrow the raw dimensions and values. A square [`TriangleView`] uses
    /// staircase geometry. Use [`Self::staircase_view`] to check compatibility
    /// before passing an owned triangle to a staircase-only kernel.
    #[inline]
    #[must_use]
    pub fn view(&self) -> TriangleView<'_> {
        TriangleView {
            n_origins: self.n_origins,
            n_devs: self.n_devs,
            data: &self.data,
        }
    }
}

impl fmt::Display for Triangle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.view().fmt(f)
    }
}

/// A non-owning view over a triangle's row-major buffer.
#[derive(Debug, Clone, Copy)]
pub struct TriangleView<'a> {
    /// Number of origin periods.
    pub n_origins: usize,
    /// Number of development periods.
    pub n_devs: usize,
    /// Row-major buffer.
    pub data: &'a [f64],
}

impl PartialEq for TriangleView<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.n_origins == other.n_origins
            && self.n_devs == other.n_devs
            && self.data.len() == other.data.len()
            && self
                .data
                .iter()
                .zip(other.data.iter())
                .all(|(&a, &b)| (a.is_nan() && b.is_nan()) || a == b)
    }
}

impl fmt::Display for TriangleView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for i in 0..self.n_origins {
            if i > 0 {
                writeln!(f)?;
            }
            for j in 0..self.n_devs {
                if j > 0 {
                    write!(f, "\t")?;
                }
                let v = self.get(i, j);
                if v.is_finite() {
                    write!(f, "{v:.2}")?;
                } else {
                    write!(f, "-")?;
                }
            }
        }
        Ok(())
    }
}

impl TriangleView<'_> {
    /// Cumulative value at origin `i`, development `j`. `NaN` if unobserved.
    ///
    /// Returns `NaN` outside the declared dimensions or backing buffer.
    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        if i >= self.n_origins || j >= self.n_devs {
            return f64::NAN;
        }
        i.checked_mul(self.n_devs)
            .and_then(|row| row.checked_add(j))
            .and_then(|idx| self.data.get(idx))
            .copied()
            .unwrap_or(f64::NAN)
    }

    /// `true` iff `data.len() == n_origins * n_devs` (without overflow).
    ///
    /// `TriangleView` has public fields, so callers can build inconsistent
    /// views. Kernels that slice rows directly must check this first and
    /// return an error (or a `NaN` result for `*_unchecked` kernels).
    #[inline]
    pub fn is_well_formed(&self) -> bool {
        self.n_origins
            .checked_mul(self.n_devs)
            .is_some_and(|len| len == self.data.len())
    }

    /// `true` iff cell `(i, j)` is scheduled to be observed.
    ///
    /// Square views use the upper-triangular convention (`i + j < n`).
    /// Rectangular views (`n_origins != n_devs`) carry no staircase, so a cell
    /// is scheduled when it lies in its row's observed prefix: the run of
    /// finite cells starting at development 0 (the [`Triangle::from_flat`]
    /// convention). See [`Self::observed_len`].
    #[inline]
    pub fn is_scheduled_observed(&self, i: usize, j: usize) -> bool {
        if self.n_origins == self.n_devs {
            let n = self.n_origins;
            i < n && j < n - i
        } else {
            j < self.observed_len(i)
        }
    }

    /// Latest scheduled observed value of every origin row (length
    /// `n_origins`; `NaN` for rows with no observed cell).
    ///
    /// Equals the anti-diagonal for square views and each row's last
    /// observed-prefix cell for rectangular views. Never panics.
    pub fn latest_observed(&self) -> Vec<f64> {
        (0..self.n_origins)
            .map(|i| match self.observed_len(i) {
                0 => f64::NAN,
                len => self.get(i, len - 1),
            })
            .collect()
    }

    /// Number of scheduled observed cells in origin row `i`.
    ///
    /// Square views: `n - i` (staircase). Rectangular views: the length of the
    /// row's finite prefix. Out-of-range rows (or rows outside a malformed
    /// view's buffer) have length `0`.
    #[inline]
    pub fn observed_len(&self, i: usize) -> usize {
        if i >= self.n_origins {
            return 0;
        }
        if self.n_origins == self.n_devs {
            return self.n_origins - i;
        }
        (0..self.n_devs)
            .take_while(|&j| self.get(i, j).is_finite())
            .count()
    }

    /// `true` iff cell `(i, j)` is scheduled observed and holds a finite value.
    #[inline]
    pub fn is_valid_observed(&self, i: usize, j: usize) -> bool {
        self.is_scheduled_observed(i, j)
            && i.checked_mul(self.n_devs)
                .and_then(|row| row.checked_add(j))
                .and_then(|idx| self.data.get(idx))
                .is_some_and(|v| v.is_finite())
    }

    /// `true` iff cell `(i, j)` is scheduled observed and holds a finite value.
    ///
    /// This preserves the original hot-path predicate. Use
    /// [`Self::is_scheduled_observed`] when validation needs to distinguish
    /// triangle geometry from numeric validity.
    #[inline]
    pub fn is_observed(&self, i: usize, j: usize) -> bool {
        self.is_valid_observed(i, j)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_coordinates_cannot_alias_another_row() {
        let tri = Triangle::try_from_upper_rows(&[&[10.0, 12.0], &[30.0]]).unwrap();
        assert_eq!(tri.get(1, 0), 30.0);
        assert!(tri.get(0, 2).is_nan());
        assert!(tri.view().get(0, 2).is_nan());
        let short = TriangleView {
            n_origins: 1,
            n_devs: 2,
            data: &[1.0, 2.0, 3.0],
        };
        assert!(short.get(1, 0).is_nan());
    }

    #[test]
    fn scheduled_geometry_does_not_overflow() {
        let huge = TriangleView {
            n_origins: usize::MAX,
            n_devs: usize::MAX,
            data: &[],
        };
        assert!(!huge.is_scheduled_observed(usize::MAX - 1, 2));
    }

    #[test]
    fn malformed_triangle_view_does_not_panic_on_display_or_is_valid_observed() {
        let short = TriangleView {
            n_origins: 3,
            n_devs: 3,
            data: &[100.0, 200.0],
        };
        assert!(short.is_valid_observed(0, 0));
        assert!(!short.is_valid_observed(0, 2));
        assert!(!short.is_valid_observed(1, 0));
        assert_eq!(short.to_string(), "100.00\t200.00\t-\n-\t-\t-\n-\t-\t-");
        assert!(!short.is_well_formed());
        assert!(short.get(2, 2).is_nan());
        assert!(short.get(usize::MAX, 2).is_nan());
        let ok = TriangleView {
            n_origins: 1,
            n_devs: 2,
            data: &[1.0, 2.0],
        };
        assert!(ok.is_well_formed());
        assert_eq!(ok.get(0, 1), 2.0);
    }
}
