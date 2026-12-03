//! Deterministic trend transforms for vectors and triangles.

use crate::error::ReservingError;
use crate::types::{Triangle, TriangleView};
use crate::validate::{validate_nonnegative_finite_slice, validate_triangle};

fn validate_years(years: &[f64]) -> Result<(), ReservingError> {
    for &value in years {
        if !value.is_finite() {
            return Err(ReservingError::NotFinite);
        }
    }
    Ok(())
}

fn validate_rate(rate: f64) -> Result<(), ReservingError> {
    if !rate.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    if rate <= -1.0 {
        return Err(ReservingError::Negative);
    }
    Ok(())
}

fn trend_factor(rate: f64, years: f64) -> f64 {
    (1.0 + rate).powf(years)
}

fn apply_trend(values: &[f64], years: &[f64], rate: f64) -> Result<Vec<f64>, ReservingError> {
    if values.len() != years.len() {
        return Err(ReservingError::ShapeMismatch);
    }
    validate_nonnegative_finite_slice(values)?;
    validate_years(years)?;
    validate_rate(rate)?;

    let mut out = Vec::with_capacity(values.len());
    for (&value, &elapsed_years) in values.iter().zip(years.iter()) {
        let trended = value * trend_factor(rate, elapsed_years);
        if !trended.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        out.push(trended);
    }
    Ok(out)
}

/// Apply one annual loss-trend rate to a vector using years-to-level by item.
pub fn apply_loss_trend(
    losses: &[f64],
    years_to_level: &[f64],
    annual_rate: f64,
) -> Result<Vec<f64>, ReservingError> {
    apply_trend(losses, years_to_level, annual_rate)
}

/// Apply one annual premium-trend rate to a vector using years-to-level by item.
pub fn apply_premium_trend(
    premium: &[f64],
    years_to_level: &[f64],
    annual_rate: f64,
) -> Result<Vec<f64>, ReservingError> {
    apply_trend(premium, years_to_level, annual_rate)
}

/// Trend values to a common level using the supplied annual rate and item-specific years.
pub fn trend_to_common_level(
    values: &[f64],
    years_to_level: &[f64],
    annual_rate: f64,
) -> Result<Vec<f64>, ReservingError> {
    apply_trend(values, years_to_level, annual_rate)
}

/// Validate per-origin trend factors: one finite, strictly positive factor per origin.
pub(crate) fn validate_origin_factors(
    n_origins: usize,
    origin_factors: &[f64],
) -> Result<(), ReservingError> {
    if n_origins != origin_factors.len() {
        return Err(ReservingError::ShapeMismatch);
    }
    validate_nonnegative_finite_slice(origin_factors)?;
    if origin_factors.iter().any(|&f| f <= 0.0) {
        return Err(ReservingError::DivideByZero("trend factor"));
    }
    Ok(())
}

/// Scale every observed cell of origin row `i` by `op(value, origin_factors[i])`.
fn scale_origin_rows(
    triangle: &TriangleView<'_>,
    origin_factors: &[f64],
    op: fn(f64, f64) -> f64,
) -> Result<Triangle, ReservingError> {
    validate_triangle(triangle)?;
    validate_origin_factors(triangle.n_origins, origin_factors)?;

    let mut data = vec![f64::NAN; triangle.n_origins * triangle.n_devs];
    for origin in 0..triangle.n_origins {
        let factor = origin_factors[origin];
        for dev in 0..triangle.n_devs {
            if !triangle.is_scheduled_observed(origin, dev) {
                continue;
            }
            let value = triangle.get(origin, dev);
            if value.is_finite() {
                let scaled = op(value, factor);
                if !scaled.is_finite() {
                    return Err(ReservingError::NotFinite);
                }
                data[origin * triangle.n_devs + dev] = scaled;
            }
        }
    }
    Ok(Triangle::new(triangle.n_origins, triangle.n_devs, data))
}

/// Detrend each origin row of a triangle by dividing through the supplied origin factor.
pub fn detrend_triangle(
    triangle: &TriangleView<'_>,
    origin_factors: &[f64],
) -> Result<Triangle, ReservingError> {
    scale_origin_rows(triangle, origin_factors, |value, factor| value / factor)
}

/// Retrend each origin row of a triangle by multiplying through the supplied origin factor.
pub fn retrend_triangle(
    triangle: &TriangleView<'_>,
    origin_factors: &[f64],
) -> Result<Triangle, ReservingError> {
    scale_origin_rows(triangle, origin_factors, |value, factor| value * factor)
}
