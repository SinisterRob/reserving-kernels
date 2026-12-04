//! Crate-internal linear algebra delegated to [`actuarial_core::linalg`],
//! mapping [`actuarial_core::CoreError`] into [`ReservingError`].

use crate::error::ReservingError;

#[allow(unused_imports)]
pub(crate) use actuarial_core::linalg::{
    QrWorkspace, WlsQrSolution, quad_form, solve_lower_into, solve_upper_transpose_into,
};

#[inline]
pub(crate) fn cholesky_lower(a: &[f64], dim: usize) -> Result<Vec<f64>, ReservingError> {
    actuarial_core::linalg::cholesky_lower(a, dim).map_err(Into::into)
}

#[allow(dead_code)]
#[inline]
pub(crate) fn cholesky_solve(a: &[f64], dim: usize, b: &[f64]) -> Result<Vec<f64>, ReservingError> {
    actuarial_core::linalg::cholesky_solve(a, dim, b).map_err(Into::into)
}

#[inline]
pub(crate) fn invert_spd(a: &[f64], dim: usize) -> Result<Vec<f64>, ReservingError> {
    actuarial_core::linalg::invert_spd(a, dim).map_err(Into::into)
}

#[inline]
pub(crate) fn solve_general(a: &[f64], dim: usize, b: &[f64]) -> Result<Vec<f64>, ReservingError> {
    actuarial_core::linalg::solve_general(a, dim, b).map_err(Into::into)
}

#[inline]
pub(crate) fn qr_factorize_unit_cm_store_reflectors(
    x_cm: &[f64],
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
) -> Result<(), ReservingError> {
    actuarial_core::linalg::qr_factorize_unit_cm_store_reflectors(x_cm, n, p, ws)
        .map_err(Into::into)
}

#[inline]
pub(crate) fn qr_solve_stored_unit_into(
    y: &[f64],
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
    beta_out: &mut [f64],
) -> Result<(), ReservingError> {
    actuarial_core::linalg::qr_solve_stored_unit_into(y, n, p, ws, beta_out).map_err(Into::into)
}

#[inline]
pub(crate) fn qr_cov_and_leverages_from_factored(
    x_row_major: &[f64],
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
) -> Result<(Vec<f64>, Vec<f64>), ReservingError> {
    actuarial_core::linalg::qr_cov_and_leverages_from_factored(x_row_major, n, p, ws)
        .map_err(Into::into)
}

#[inline]
pub(crate) fn weighted_least_squares_qr_cm_beta_into(
    x_cm: &[f64],
    y: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
    beta_out: &mut [f64],
) -> Result<(), ReservingError> {
    actuarial_core::linalg::weighted_least_squares_qr_cm_beta_into(
        x_cm, y, weights, n, p, ws, beta_out,
    )
    .map_err(Into::into)
}

#[inline]
pub(crate) fn weighted_least_squares_qr_cm_cov_and_leverages(
    x_row_major: &[f64],
    x_cm: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
    ws: &mut QrWorkspace,
) -> Result<(Vec<f64>, Vec<f64>), ReservingError> {
    actuarial_core::linalg::weighted_least_squares_qr_cm_cov_and_leverages(
        x_row_major,
        x_cm,
        weights,
        n,
        p,
        ws,
    )
    .map_err(Into::into)
}

#[inline]
pub(crate) fn weighted_least_squares_qr_beta_only(
    x: &[f64],
    y: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
) -> Result<Vec<f64>, ReservingError> {
    actuarial_core::linalg::weighted_least_squares_qr_beta_only(x, y, weights, n, p)
        .map_err(Into::into)
}

#[inline]
pub(crate) fn weighted_least_squares_qr(
    x: &[f64],
    y: &[f64],
    weights: &[f64],
    n: usize,
    p: usize,
) -> Result<WlsQrSolution, ReservingError> {
    actuarial_core::linalg::weighted_least_squares_qr(x, y, weights, n, p).map_err(Into::into)
}

#[inline]
pub(crate) fn jacobi_eigen_symmetric(
    a: &[f64],
    dim: usize,
) -> Result<(Vec<f64>, Vec<f64>), ReservingError> {
    actuarial_core::linalg::jacobi_eigen_symmetric(a, dim).map_err(Into::into)
}
