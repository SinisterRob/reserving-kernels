//! Coherent capital allocation (Tasche 2008 Euler & Myers–Read 2001) delegated
//! to [`actuarial_core::capital_allocation`].

use crate::error::ReservingError;

pub use actuarial_core::capital_allocation::{EulerAllocationResult, MyersReadAllocationResult};

/// Compute exact coherent Euler allocation of `TVaR_alpha(S)` across `lines`.
#[inline]
pub fn euler_tvar_allocation(
    lines: &[&[f64]],
    alpha: f64,
) -> Result<EulerAllocationResult, ReservingError> {
    actuarial_core::capital_allocation::euler_tvar_allocation(lines, alpha).map_err(Into::into)
}

/// Return coherent TVaR weights in the original scenario order.
#[inline]
pub fn tvar_scenario_weights(
    portfolio_losses: &[f64],
    alpha: f64,
) -> Result<Vec<f64>, ReservingError> {
    actuarial_core::capital_allocation::tvar_scenario_weights(portfolio_losses, alpha)
        .map_err(Into::into)
}

/// Compute exact tie-symmetric Euler allocation of Range VaR `RVaR_{p_low, p_high}(S)` across `lines`.
#[inline]
pub fn euler_rvar_allocation(
    lines: &[&[f64]],
    p_low: f64,
    p_high: f64,
) -> Result<EulerAllocationResult, ReservingError> {
    actuarial_core::capital_allocation::euler_rvar_allocation(lines, p_low, p_high)
        .map_err(Into::into)
}

/// Compute exact Euler allocation under the Standard Deviation principle.
#[inline]
pub fn euler_sd_allocation(
    lines: &[&[f64]],
    kappa: f64,
) -> Result<EulerAllocationResult, ReservingError> {
    actuarial_core::capital_allocation::euler_sd_allocation(lines, kappa).map_err(Into::into)
}

/// Compute Myers & Read (2001) marginal default-put surplus allocation across `lines`.
#[inline]
pub fn myers_read_allocation(
    lines: &[&[f64]],
    total_assets: f64,
) -> Result<MyersReadAllocationResult, ReservingError> {
    actuarial_core::capital_allocation::myers_read_allocation(lines, total_assets)
        .map_err(Into::into)
}

/// Solve for portfolio assets matching `target_default_ratio` and compute Myers & Read allocation.
#[inline]
pub fn myers_read_from_default_ratio(
    lines: &[&[f64]],
    target_default_ratio: f64,
) -> Result<MyersReadAllocationResult, ReservingError> {
    actuarial_core::capital_allocation::myers_read_from_default_ratio(lines, target_default_ratio)
        .map_err(Into::into)
}
