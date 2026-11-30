//! Windows x64 Excel XLL add-in exposing the institutional `reserving-kernels` suite (39 UDFs):
//!
//! * Triangle transforms, LDFs & cashflows: `RK.LDFS`, `RK.TAIL_FIT`, `RK.PROJECT_TRIANGLE`,
//!   `RK.INCREMENTAL`, `RK.CUMULATIVE`, `RK.CASHFLOWS`
//! * Deterministic reserving & LAE: `RK.CHAIN_LADDER`, `RK.BF`, `RK.BENKTANDER`, `RK.CAPE_COD`,
//!   `RK.BROSIUS`, `RK.MUNICH_CL`, `RK.INCREMENTAL_ADDITIVE`, `RK.CASE_OUTSTANDING`,
//!   `RK.SEPARATION`, `RK.MURPHY`, `RK.CREDIBILITY_CL`, `RK.ULAE`
//! * Stochastic, Bayesian & Solvency II: `RK.MACK`, `RK.MERZ_WUTHRICH`, `RK.BOOTSTRAP_ODP`,
//!   `RK.BOOTSTRAP_CDR`, `RK.CLARK_MLE`, `RK.MACK_BF`, `RK.PAID_INCURRED_CHAIN`, `RK.HERTIG`,
//!   `RK.BAYESIAN_ODP`
//! * Diagnostics, backtesting, roll-forward & subannual: `RK.MACK_TESTS`, `RK.DIAGNOSTICS`,
//!   `RK.BACKTEST`, `RK.ROLLFORWARD`, `RK.INTERP_PATTERN`, `RK.ASYMMETRIC_CL`
//! * Capital, dependence & excess layer pricing: `RK.RISK_METRICS`, `RK.EULER_ALLOCATION`,
//!   `RK.IMAN_CONOVER`, `RK.LAYER_LOGNORMAL`, `RK.LAYER_SEVERITY`, `RK.AGGREGATE_LOSS`

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

mod excel;
mod udf_capital;
mod udf_deterministic;
mod udf_diagnostics;
mod udf_stochastic;
mod udf_triangle;

use std::panic::catch_unwind;

use excel::{XLERR_NUM, XLERR_VALUE, XlCell, Xloper12};

pub(crate) const MAX_BOOTSTRAP_ITERS: usize = 50_000;

pub(crate) fn run_udf<const COLS: usize>(
    f: impl FnOnce() -> Result<Vec<[f64; COLS]>, i32>,
) -> *mut Xloper12 {
    let outcome = catch_unwind(std::panic::AssertUnwindSafe(|| {
        let rows = f()?;
        if !rows.iter().flatten().all(|value| value.is_finite()) {
            return Err(XLERR_NUM);
        }
        Ok(rows)
    }));
    match outcome {
        Ok(Ok(rows)) => Xloper12::return_array(rows),
        Ok(Err(error)) => Xloper12::return_error(error),
        Err(_) => Xloper12::return_error(XLERR_VALUE),
    }
}

pub(crate) fn run_matrix_udf(
    f: impl FnOnce() -> Result<(usize, usize, Vec<f64>), i32>,
) -> *mut Xloper12 {
    let outcome = catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (rows, cols, data) = f()?;
        if rows.checked_mul(cols) != Some(data.len()) || !data.iter().all(|v| v.is_finite()) {
            return Err(XLERR_NUM);
        }
        Ok((rows, cols, data))
    }));
    match outcome {
        Ok(Ok((rows, cols, data))) => Xloper12::return_matrix(rows, cols, data),
        Ok(Err(error)) => Xloper12::return_error(error),
        Err(_) => Xloper12::return_error(XLERR_VALUE),
    }
}

pub(crate) fn run_table_udf(
    f: impl FnOnce() -> Result<(usize, usize, Vec<XlCell>), i32>,
) -> *mut Xloper12 {
    let outcome = catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (rows, cols, cells) = f()?;
        if rows.checked_mul(cols) != Some(cells.len()) {
            return Err(XLERR_NUM);
        }
        for cell in &cells {
            if let XlCell::Num(v) = cell
                && !v.is_finite()
            {
                return Err(XLERR_NUM);
            }
        }
        Ok((rows, cols, cells))
    }));
    match outcome {
        Ok(Ok((rows, cols, cells))) => Xloper12::return_table(rows, cols, cells),
        Ok(Err(error)) => Xloper12::return_error(error),
        Err(_) => Xloper12::return_error(XLERR_VALUE),
    }
}
