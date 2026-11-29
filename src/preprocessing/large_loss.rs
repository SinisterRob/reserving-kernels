//! Large-loss triangle transforms.
//!
//! ## Semantics: per-claim versus aggregate triangles
//!
//! Capping a cell at a per-claim limit `L` is only meaningful when the cell
//! holds **one claim's** cumulative loss. An accident-year *aggregate*
//! triangle cell is the sum over many claims, so `min(cell, L)` caps the
//! whole accident year rather than removing the large claims inside it.
//!
//! * [`cap_triangle`], [`excess_triangle`], [`layer_triangle`] and
//!   [`large_loss_removed_triangle`] are **cellwise** transforms. Apply them to
//!   individual-claim development triangles (or to any triangle where a cell
//!   is a single risk), never to an aggregate accident-year triangle.
//! * For aggregate triangles use the Friedland (2010, Ch. 6/7) approach:
//!   - build limited and excess aggregate triangles from claim-level
//!     histories with [`aggregate_claims_split`] (each claim is limited at
//!     `L` *before* summing), or
//!   - subtract a separately supplied large-loss (excess) aggregate triangle
//!     with [`remove_large_loss_excess`], and add it back with
//!     [`large_loss_addback`].

use crate::error::ReservingError;
use crate::types::{Triangle, TriangleView};
use crate::validate::validate_triangle;

fn validate_nonnegative_scalar(
    value: f64,
    zero_context: &'static str,
) -> Result<(), ReservingError> {
    if !value.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    if value < 0.0 {
        return Err(ReservingError::Negative);
    }
    if value == 0.0 {
        return Err(ReservingError::DivideByZero(zero_context));
    }
    Ok(())
}

fn transform_triangle<F>(triangle: &TriangleView<'_>, mut f: F) -> Result<Triangle, ReservingError>
where
    F: FnMut(f64) -> f64,
{
    validate_triangle(triangle)?;
    let mut data = vec![f64::NAN; triangle.n_origins * triangle.n_devs];
    for origin in 0..triangle.n_origins {
        for dev in 0..triangle.n_devs {
            if !triangle.is_scheduled_observed(origin, dev) {
                continue;
            }
            let value = triangle.get(origin, dev);
            if value.is_finite() {
                data[origin * triangle.n_devs + dev] = f(value);
            }
        }
    }
    Ok(Triangle::new(triangle.n_origins, triangle.n_devs, data))
}

fn combine_triangles<F>(
    left: &TriangleView<'_>,
    right: &TriangleView<'_>,
    mut f: F,
) -> Result<Triangle, ReservingError>
where
    F: FnMut(f64, f64) -> f64,
{
    validate_triangle(left)?;
    validate_triangle(right)?;
    if left.n_origins != right.n_origins || left.n_devs != right.n_devs {
        return Err(ReservingError::ShapeMismatch);
    }

    let mut data = vec![f64::NAN; left.n_origins * left.n_devs];
    for origin in 0..left.n_origins {
        for dev in 0..left.n_devs {
            if !left.is_scheduled_observed(origin, dev) {
                continue;
            }
            let a = left.get(origin, dev);
            let b = right.get(origin, dev);
            if a.is_finite() && b.is_finite() {
                let out = f(a, b);
                if !out.is_finite() {
                    return Err(ReservingError::NotFinite);
                }
                data[origin * left.n_devs + dev] = out;
            }
        }
    }
    Ok(Triangle::new(left.n_origins, left.n_devs, data))
}

/// Cap every observed triangle cell at `cap` (cellwise).
///
/// Only valid when each cell is a single claim's cumulative loss; see the
/// module docs. For aggregate triangles use [`aggregate_claims_split`].
pub fn cap_triangle(triangle: &TriangleView<'_>, cap: f64) -> Result<Triangle, ReservingError> {
    validate_nonnegative_scalar(cap, "cap")?;
    transform_triangle(triangle, |value| value.min(cap))
}

/// Keep only the portion of each observed cell above `attachment` (cellwise,
/// per-claim semantics; see the module docs).
pub fn excess_triangle(
    triangle: &TriangleView<'_>,
    attachment: f64,
) -> Result<Triangle, ReservingError> {
    if !attachment.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    if attachment < 0.0 {
        return Err(ReservingError::Negative);
    }
    transform_triangle(triangle, |value| (value - attachment).max(0.0))
}

/// Keep only the layer portion `min(max(x - attachment, 0), limit)` (cellwise,
/// per-claim semantics; see the module docs).
pub fn layer_triangle(
    triangle: &TriangleView<'_>,
    attachment: f64,
    limit: f64,
) -> Result<Triangle, ReservingError> {
    if !attachment.is_finite() || !limit.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    if attachment < 0.0 || limit < 0.0 {
        return Err(ReservingError::Negative);
    }
    if limit == 0.0 {
        return Err(ReservingError::DivideByZero("limit"));
    }
    transform_triangle(triangle, |value| (value - attachment).max(0.0).min(limit))
}

/// Cap each observed cell of a **single-claim** triangle at `threshold`.
///
/// This is identical to [`cap_triangle`] and is *not* a large-loss removal
/// for accident-year aggregate triangles (it would cap whole accident years).
/// For aggregate data use [`aggregate_claims_split`] (claim-level limiting)
/// or [`remove_large_loss_excess`] (subtract a supplied excess triangle).
#[deprecated(
    since = "0.5.0",
    note = "cellwise cap is per-claim only; use aggregate_claims_split or remove_large_loss_excess for aggregate triangles"
)]
pub fn large_loss_removed_triangle(
    triangle: &TriangleView<'_>,
    threshold: f64,
) -> Result<Triangle, ReservingError> {
    cap_triangle(triangle, threshold)
}

/// Remove large-loss content from an **aggregate** triangle by subtracting a
/// separately supplied large-loss excess triangle cellwise (Friedland 2010):
/// `limited[i, j] = aggregate[i, j] − excess[i, j]`.
///
/// Both triangles must share shape and observed geometry. Returns `Negative`
/// if any excess cell exceeds its aggregate cell (by more than a relative
/// `1e-12` rounding tolerance; such cells are floored at zero).
pub fn remove_large_loss_excess(
    aggregate: &TriangleView<'_>,
    excess: &TriangleView<'_>,
) -> Result<Triangle, ReservingError> {
    let mut violation = false;
    let out = combine_triangles(aggregate, excess, |total, large| {
        let diff = total - large;
        if diff < -1e-12 * total.abs().max(1.0) {
            violation = true;
        }
        diff.max(0.0)
    })?;
    if violation {
        return Err(ReservingError::Negative);
    }
    Ok(out)
}

/// One claim's cumulative development history for claim-level aggregation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClaimHistory<'a> {
    /// Origin (accident-period) row index of the claim.
    pub origin: usize,
    /// Cumulative loss by development age for every observed age of the
    /// origin row (length `n − origin`; zeros before the claim is reported).
    pub cumulative: &'a [f64],
}

/// Aggregate limited and excess triangles built from claim-level histories.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LargeLossSplit {
    /// Aggregate of `min(claim cell, limit)` — the large-loss-limited triangle.
    pub limited: Triangle,
    /// Aggregate of `max(claim cell − limit, 0)` — the excess (large-loss) triangle.
    pub excess: Triangle,
    /// Number of claims whose latest cumulative value exceeds `limit`.
    pub n_claims_exceeding: usize,
}

/// Build aggregate `n × n` limited and excess triangles from per-claim
/// cumulative histories, limiting **each claim** at `limit` before summing
/// (Friedland 2010 large-loss treatment).
///
/// `limited + excess` reproduces the ground-up aggregate triangle exactly.
/// Validation: `n >= 1`, `limit` finite and `> 0`, every claim origin `< n`,
/// `cumulative.len() == n − origin`, and finite non-negative claim cells.
pub fn aggregate_claims_split(
    claims: &[ClaimHistory<'_>],
    n: usize,
    limit: f64,
) -> Result<LargeLossSplit, ReservingError> {
    validate_nonnegative_scalar(limit, "limit")?;
    if n == 0 {
        return Err(ReservingError::ShapeMismatch);
    }
    let mut limited = vec![f64::NAN; n * n];
    let mut excess = vec![f64::NAN; n * n];
    for i in 0..n {
        for j in 0..(n - i) {
            limited[i * n + j] = 0.0;
            excess[i * n + j] = 0.0;
        }
    }
    let mut n_claims_exceeding = 0_usize;
    for claim in claims {
        if claim.origin >= n || claim.cumulative.len() != n - claim.origin {
            return Err(ReservingError::ShapeMismatch);
        }
        for (j, &value) in claim.cumulative.iter().enumerate() {
            if !value.is_finite() {
                return Err(ReservingError::NotFinite);
            }
            if value < 0.0 {
                return Err(ReservingError::Negative);
            }
            let cell = claim.origin * n + j;
            limited[cell] += value.min(limit);
            excess[cell] += (value - limit).max(0.0);
        }
        if claim.cumulative.last().is_some_and(|&v| v > limit) {
            n_claims_exceeding += 1;
        }
    }
    Ok(LargeLossSplit {
        limited: Triangle::new(n, n, limited),
        excess: Triangle::new(n, n, excess),
        n_claims_exceeding,
    })
}

/// Add a large-loss addback triangle back onto a base triangle cellwise.
pub fn large_loss_addback(
    base_triangle: &TriangleView<'_>,
    addback_triangle: &TriangleView<'_>,
) -> Result<Triangle, ReservingError> {
    combine_triangles(base_triangle, addback_triangle, |base, addback| {
        base + addback
    })
}
