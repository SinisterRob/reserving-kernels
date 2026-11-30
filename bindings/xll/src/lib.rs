//! Windows x64 Excel XLL add-in exposing the complete institutional `reserving-kernels` suite
//! (**51 UDFs across 7 modules**, matching `src/` 1:1):
//!
//! 1. **Triangle transforms, LDFs, preprocessing & cashflows (`udf_triangle`, 9):**
//!    `RK.LDFS`, `RK.TAIL_FIT`, `RK.PROJECT_TRIANGLE`, `RK.INCREMENTAL`, `RK.CUMULATIVE`,
//!    `RK.CASHFLOWS`, `RK.TREND`, `RK.LAYER_TRIANGLE`, `RK.ONLEVEL`
//! 2. **Deterministic reserving & LAE (`udf_deterministic`, 13):**
//!    `RK.CHAIN_LADDER`, `RK.BF`, `RK.BENKTANDER`, `RK.CAPE_COD`, `RK.BROSIUS`, `RK.MUNICH_CL`,
//!    `RK.INCREMENTAL_ADDITIVE`, `RK.CASE_OUTSTANDING`, `RK.SEPARATION`, `RK.MURPHY`,
//!    `RK.CREDIBILITY_CL`, `RK.ULAE`, `RK.ALAE_RATIO`
//! 3. **Stochastic, GLM, state-space & Bayesian (`udf_stochastic`, 12):**
//!    `RK.MACK`, `RK.MERZ_WUTHRICH`, `RK.BOOTSTRAP_ODP`, `RK.BOOTSTRAP_CDR`, `RK.CLARK_MLE`,
//!    `RK.MACK_BF`, `RK.PAID_INCURRED_CHAIN`, `RK.HERTIG`, `RK.BAYESIAN_ODP`, `RK.GLM`,
//!    `RK.KALMAN`, `RK.PTF`
//! 4. **Diagnostics, backtesting & roll-forward (`udf_diagnostics`, 4):**
//!    `RK.MACK_TESTS`, `RK.DIAGNOSTICS`, `RK.BACKTEST`, `RK.ROLLFORWARD`
//! 5. **Subannual & interim valuation (`udf_subannual`, 5):**
//!    `RK.INTERP_PATTERN`, `RK.ASYMMETRIC_CL`, `RK.INTERIM_BF`, `RK.INTERIM_CAPE_COD`,
//!    `RK.CLARK_EXACT_AGE`
//! 6. **Capital, risk measures & dependence (`udf_capital`, 4):**
//!    `RK.RISK_METRICS`, `RK.EULER_ALLOCATION`, `RK.MYERS_READ`, `RK.IMAN_CONOVER`
//! 7. **Excess layer pricing, ILFs & aggregate loss (`udf_excess`, 4):**
//!    `RK.LAYER_LOGNORMAL`, `RK.LAYER_SEVERITY`, `RK.ILF`, `RK.AGGREGATE_LOSS`

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

mod excel;
mod udf_capital;
mod udf_deterministic;
mod udf_diagnostics;
mod udf_excess;
mod udf_stochastic;
mod udf_subannual;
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
