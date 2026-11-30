//! Capital modeling, coherent risk measures, allocation, and dependence UDFs.

use reserving_kernels::prelude::*;

use crate::excel::{self, XLERR_NUM, XLERR_VALUE, Xloper12};
use crate::{run_matrix_udf, run_udf};

/// `RK.RISK_METRICS(samples, [alpha])` ->
/// `[mean, std_dev, p50, var_alpha, tvar_alpha, rvar_50_alpha]`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_risk_metrics(
    samples: *const Xloper12,
    alpha: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers both arguments as borrowed XLOPER12 values (type Q).
        let (vals, alpha_opt) = unsafe { (excel::vector_any(samples)?, excel::opt_f64(alpha)?) };
        let a = alpha_opt.unwrap_or(0.95);
        if !(0.5..=1.0).contains(&a) {
            return Err(XLERR_NUM);
        }
        let dist = ReserveDistribution::new(&vals);
        let mean = dist.mean().map_err(|_| XLERR_NUM)?;
        let sd = dist.std_dev().map_err(|_| XLERR_NUM)?;
        let p50 = dist.quantile(0.50).map_err(|_| XLERR_NUM)?;
        let var_a = dist.var(a).map_err(|_| XLERR_NUM)?;
        let tvar_a = dist.tvar(a).map_err(|_| XLERR_NUM)?;
        let rvar_50_a = dist.rvar(0.50, a).map_err(|_| XLERR_NUM)?;
        Ok(vec![[mean, sd, p50, var_a, tvar_a, rvar_50_a]])
    })
}

/// `RK.EULER_ALLOCATION(loss_matrix, [alpha])` ->
/// `[mean, standalone_tvar, allocated_total, allocated_capital, share, div_credit]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_euler_allocation(
    loss_matrix: *const Xloper12,
    alpha: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers both arguments as borrowed XLOPER12 values (type Q).
        let ((n_scen, n_lines, flat), alpha_opt) =
            unsafe { (excel::matrix(loss_matrix)?, excel::opt_f64(alpha)?) };
        let a = alpha_opt.unwrap_or(0.95);
        let cols = transpose_columns(n_scen, n_lines, &flat);
        let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let res = euler_tvar_allocation(&slices, a).map_err(|_| XLERR_NUM)?;
        let sum_standalone: f64 = res.standalone_risk_measures.iter().sum();
        let total_div_credit: f64 = res.diversification_credit.iter().sum();
        let mut rows: Vec<[f64; 6]> = Vec::with_capacity(n_lines + 1);
        for l in 0..n_lines {
            rows.push([
                res.standalone_means[l],
                res.standalone_risk_measures[l],
                res.allocated_total[l],
                res.allocated_capital[l],
                res.allocation_shares[l],
                res.diversification_credit[l],
            ]);
        }
        rows.push([
            res.portfolio_mean,
            sum_standalone,
            res.portfolio_risk_measure,
            res.portfolio_risk_capital,
            1.0,
            total_div_credit,
        ]);
        Ok(rows)
    })
}

/// `RK.MYERS_READ(loss_matrix, total_assets)` ->
/// `[liability, cond_tail_loss, allocated_assets, allocated_surplus, surplus_ratio]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_myers_read(
    loss_matrix: *const Xloper12,
    total_assets: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers both arguments as borrowed XLOPER12 values (type Q).
        let ((n_scen, n_lines, flat), assets) = unsafe {
            (
                excel::matrix(loss_matrix)?,
                excel::required_f64(total_assets)?,
            )
        };
        let cols = transpose_columns(n_scen, n_lines, &flat);
        let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let res = myers_read_allocation(&slices, assets).map_err(|_| XLERR_NUM)?;
        let sum_ctl: f64 = res.conditional_tail_losses.iter().sum();
        let mut rows: Vec<[f64; 5]> = Vec::with_capacity(n_lines + 1);
        for l in 0..n_lines {
            rows.push([
                res.line_liabilities[l],
                res.conditional_tail_losses[l],
                res.allocated_assets[l],
                res.allocated_surplus[l],
                res.surplus_ratios[l],
            ]);
        }
        rows.push([
            res.portfolio_liability,
            sum_ctl,
            res.portfolio_assets,
            res.portfolio_surplus,
            res.portfolio_surplus_ratio,
        ]);
        Ok(rows)
    })
}

/// `RK.IMAN_CONOVER(marginals, corr_matrix, [seed])` ->
/// `S × L` reordered simulation matrix matching target rank correlation `corr_matrix` (`L × L`).
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_iman_conover(
    marginals: *const Xloper12,
    corr_matrix: *const Xloper12,
    seed: *const Xloper12,
) -> *mut Xloper12 {
    run_matrix_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let ((n_scen, n_lines, flat), (c_rows, c_cols, corr_flat), seed_val) = unsafe {
            (
                excel::matrix(marginals)?,
                excel::matrix(corr_matrix)?,
                excel::opt_usize(seed, 42, 0, usize::MAX)?,
            )
        };
        if c_rows != n_lines || c_cols != n_lines {
            return Err(XLERR_VALUE);
        }
        let cols = transpose_columns(n_scen, n_lines, &flat);
        let slices: Vec<&[f64]> = cols.iter().map(Vec::as_slice).collect();
        let res = ImanConover::new(&slices)
            .correlation_matrix(&corr_flat)
            .seed(seed_val as u64)
            .run()
            .map_err(|_| XLERR_NUM)?;
        let mut out = Vec::with_capacity(n_scen * n_lines);
        for s in 0..n_scen {
            for col in &res.reordered_columns {
                out.push(col[s]);
            }
        }
        Ok((n_scen, n_lines, out))
    })
}

fn transpose_columns(n_scen: usize, n_lines: usize, flat: &[f64]) -> Vec<Vec<f64>> {
    let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(n_scen); n_lines];
    for s in 0..n_scen {
        for l in 0..n_lines {
            cols[l].push(flat[s * n_lines + l]);
        }
    }
    cols
}
