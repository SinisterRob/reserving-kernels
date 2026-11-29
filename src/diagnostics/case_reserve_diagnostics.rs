//! Case-reserve triangle diagnostics.

use crate::diagnostics::paid_incurred_reconciliation::case_triangle;
use crate::error::ReservingError;
use crate::types::{Triangle, TriangleView};
use crate::validate::validate_triangle;

/// Case-reserve diagnostic bundle by origin and development.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CaseReserveDiagnostics {
    /// Latest case reserve by origin.
    pub latest_case_reserve: Vec<f64>,
    /// Latest case-reserve ratio by origin, `case / incurred`.
    pub latest_case_reserve_ratio: Vec<f64>,
    /// Mean case reserve by development age over observed cells.
    pub case_decay_pattern: Vec<f64>,
}

fn validate_compatible(
    paid: &TriangleView<'_>,
    incurred: &TriangleView<'_>,
) -> Result<(), ReservingError> {
    validate_triangle(paid)?;
    validate_triangle(incurred)?;
    if paid.n_origins != incurred.n_origins || paid.n_devs != incurred.n_devs {
        return Err(ReservingError::ShapeMismatch);
    }
    Ok(())
}

/// Case-reserve ratio triangle `(incurred - paid) / incurred`.
pub fn case_reserve_ratio_triangle(
    paid: &TriangleView<'_>,
    incurred: &TriangleView<'_>,
) -> Result<Triangle, ReservingError> {
    validate_compatible(paid, incurred)?;
    let mut data = vec![f64::NAN; paid.n_origins * paid.n_devs];
    for origin in 0..paid.n_origins {
        for dev in 0..paid.n_devs {
            if !paid.is_scheduled_observed(origin, dev) {
                continue;
            }
            let paid_value = paid.get(origin, dev);
            let incurred_value = incurred.get(origin, dev);
            if paid_value.is_finite() && incurred_value.is_finite() && incurred_value > 0.0 {
                data[origin * paid.n_devs + dev] = (incurred_value - paid_value) / incurred_value;
            }
        }
    }
    Ok(Triangle::new(paid.n_origins, paid.n_devs, data))
}

/// Alias for the case-reserve emergence surface `incurred - paid`.
pub fn incurred_minus_paid_emergence(
    paid: &TriangleView<'_>,
    incurred: &TriangleView<'_>,
) -> Result<Triangle, ReservingError> {
    case_triangle(paid, incurred)
}

/// Mean case reserve by development age across observed cells.
pub fn case_decay_pattern(
    paid: &TriangleView<'_>,
    incurred: &TriangleView<'_>,
) -> Result<Vec<f64>, ReservingError> {
    validate_compatible(paid, incurred)?;
    let mut out = vec![f64::NAN; paid.n_devs];
    for dev in 0..paid.n_devs {
        let mut sum = 0.0;
        let mut count = 0;
        for origin in 0..paid.n_origins {
            if !paid.is_scheduled_observed(origin, dev) {
                continue;
            }
            let paid_value = paid.get(origin, dev);
            let incurred_value = incurred.get(origin, dev);
            if paid_value.is_finite() && incurred_value.is_finite() {
                sum += incurred_value - paid_value;
                count += 1;
            }
        }
        if count > 0 {
            out[dev] = sum / f64::from(count);
        }
    }
    Ok(out)
}

/// Bundle latest case-reserve signals and average decay by development age.
pub fn diagnose(
    paid: &TriangleView<'_>,
    incurred: &TriangleView<'_>,
) -> Result<CaseReserveDiagnostics, ReservingError> {
    validate_compatible(paid, incurred)?;
    let mut latest_case_reserve = Vec::with_capacity(paid.n_origins);
    let mut latest_case_reserve_ratio = Vec::with_capacity(paid.n_origins);
    for origin in 0..paid.n_origins {
        let dev = paid.n_devs - 1 - origin;
        let paid_latest = paid.get(origin, dev);
        let incurred_latest = incurred.get(origin, dev);
        let case_latest = incurred_latest - paid_latest;
        latest_case_reserve.push(case_latest);
        latest_case_reserve_ratio.push(if incurred_latest > 0.0 {
            case_latest / incurred_latest
        } else {
            f64::NAN
        });
    }
    Ok(CaseReserveDiagnostics {
        latest_case_reserve,
        latest_case_reserve_ratio,
        case_decay_pattern: case_decay_pattern(paid, incurred)?,
    })
}
