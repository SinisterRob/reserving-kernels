//! Claim-count development kernels.

use crate::deterministic::chain_ladder::{ChainLadderEngine, ChainLadderProjection};
use crate::deterministic::ldf::{DevelopmentFactorEngine, DevelopmentFactors};
use crate::error::ReservingError;
use crate::types::{Triangle, TriangleView};
use crate::validate::validate_triangle;

/// Open-count triangle `reported - closed`, preserving `NaN` where either cell is missing
/// or outside the scheduled observed region.
pub fn open_count_triangle(
    reported: &TriangleView<'_>,
    closed: &TriangleView<'_>,
) -> Result<Triangle, ReservingError> {
    validate_triangle(reported)?;
    validate_triangle(closed)?;
    if reported.n_origins != closed.n_origins || reported.n_devs != closed.n_devs {
        return Err(ReservingError::ShapeMismatch);
    }
    let mut data = vec![f64::NAN; reported.n_origins * reported.n_devs];
    for origin in 0..reported.n_origins {
        for dev in 0..reported.n_devs {
            if !reported.is_scheduled_observed(origin, dev) {
                continue;
            }
            let reported_value = reported.get(origin, dev);
            let closed_value = closed.get(origin, dev);
            if reported_value.is_finite() && closed_value.is_finite() {
                data[origin * reported.n_devs + dev] = (reported_value - closed_value).max(0.0);
            }
        }
    }
    Ok(Triangle::new(reported.n_origins, reported.n_devs, data))
}

/// Development factors for a reported-count triangle.
pub fn reported_count_ldf(
    reported: &TriangleView<'_>,
    tail: f64,
) -> Result<DevelopmentFactors, ReservingError> {
    DevelopmentFactorEngine::volume_weighted(reported, tail)
}

/// Development factors for a closed-count triangle.
pub fn closed_count_ldf(
    closed: &TriangleView<'_>,
    tail: f64,
) -> Result<DevelopmentFactors, ReservingError> {
    DevelopmentFactorEngine::volume_weighted(closed, tail)
}

/// Ultimate claim counts by origin from a cumulative count triangle.
pub fn ultimate_claim_count(
    counts: &TriangleView<'_>,
    factors: &DevelopmentFactors,
) -> Result<Vec<f64>, ReservingError> {
    Ok(ChainLadderEngine::project(counts, factors)?.ultimates)
}

/// IBNR claim counts by origin from a cumulative reported count triangle.
pub fn ibnr_claim_count(
    reported: &TriangleView<'_>,
    factors: &DevelopmentFactors,
) -> Result<Vec<f64>, ReservingError> {
    Ok(ChainLadderEngine::project(reported, factors)?.reserves)
}

/// Convenience wrapper for count chain-ladder projection with volume-weighted factors.
pub fn project_volume_weighted(
    counts: &TriangleView<'_>,
    tail: f64,
) -> Result<ChainLadderProjection, ReservingError> {
    let factors = DevelopmentFactorEngine::volume_weighted(counts, tail)?;
    ChainLadderEngine::project(counts, &factors)
}
