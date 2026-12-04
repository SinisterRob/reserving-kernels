//! Shared correlation-matrix utilities delegated to [`actuarial_core::correlation`].

use crate::error::ReservingError;

#[allow(unused_imports)]
pub(crate) use crate::special::{average_ranks, scaled_pearson};
pub use crate::special::{pearson_correlation, spearman_correlation};
pub use actuarial_core::correlation::{
    CorrelationRepair, CorrelationType, HighamOptions, NearestCorrelationResult,
    SAMPLING_MIN_EIGENVALUE,
};
#[allow(unused_imports)]
pub(crate) use actuarial_core::correlation::{
    PreparedCorrelation, correlation_matrix, rank_match_reorder,
};

#[inline]
pub(crate) fn validate_and_convert_correlation_matrix(
    target_corr: &[f64],
    dim: usize,
    corr_type: CorrelationType,
) -> Result<Vec<f64>, ReservingError> {
    actuarial_core::correlation::validate_and_convert_correlation_matrix(
        target_corr,
        dim,
        corr_type,
    )
    .map_err(Into::into)
}

/// Higham (2002) nearest correlation matrix projection; delegates to [`actuarial_core::correlation::nearest_correlation_matrix`].
#[inline]
pub fn nearest_correlation_matrix(
    matrix: &[f64],
    dim: usize,
    options: &HighamOptions,
) -> Result<NearestCorrelationResult, ReservingError> {
    actuarial_core::correlation::nearest_correlation_matrix(matrix, dim, options)
        .map_err(Into::into)
}

/// Repair a non-SPD correlation matrix via Higham (2002); delegates to [`actuarial_core::correlation::repair_correlation_matrix`].
#[inline]
pub fn repair_correlation_matrix(corr: &[f64], dim: usize) -> Result<Vec<f64>, ReservingError> {
    actuarial_core::correlation::repair_correlation_matrix(corr, dim).map_err(Into::into)
}

#[inline]
pub(crate) fn prepare_latent_correlation(
    latent: Vec<f64>,
    dim: usize,
    repair: CorrelationRepair,
) -> Result<PreparedCorrelation, ReservingError> {
    actuarial_core::correlation::prepare_latent_correlation(latent, dim, repair).map_err(Into::into)
}
