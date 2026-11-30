//! Capital modeling, dependence, risk measures, excess layers, and aggregate loss UDFs.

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
///
/// `loss_matrix` is an `S × L` matrix of `S` scenarios across `L` lines of business.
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
        // Transpose row-major S x L into L column slices of length S.
        let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(n_scen); n_lines];
        for s in 0..n_scen {
            for l in 0..n_lines {
                cols[l].push(flat[s * n_lines + l]);
            }
        }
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
        let mut cols: Vec<Vec<f64>> = vec![Vec::with_capacity(n_scen); n_lines];
        for s in 0..n_scen {
            for l in 0..n_lines {
                cols[l].push(flat[s * n_lines + l]);
            }
        }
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

/// `RK.LAYER_LOGNORMAL(mean, cv, attachment, limit)` ->
/// `[expected_layer_loss, layer_ratio, lev_attachment, lev_top, prob_attach]`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_layer_lognormal(
    mean: *const Xloper12,
    cv: *const Xloper12,
    attachment: *const Xloper12,
    limit: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (m, c, att, lim) = unsafe {
            (
                excel::required_f64(mean)?,
                excel::required_f64(cv)?,
                excel::required_f64(attachment)?,
                excel::required_f64(limit)?,
            )
        };
        let dist = SeverityDistribution::lognormal_from_mean_cv(m, c).map_err(|_| XLERR_NUM)?;
        eval_layer(&dist, att, lim)
    })
}

/// `RK.LAYER_SEVERITY(dist, param1, param2, attachment, limit)` ->
/// `[expected_layer_loss, layer_ratio, lev_attachment, lev_top, prob_attach]`.
///
/// Supported `dist` names:
/// * `"lognormal"` (`mu`, `sigma`)
/// * `"lognormal_cv"` (`mean`, `cv`)
/// * `"pareto"` (Type II Lomax: `alpha`, `theta`)
/// * `"spp"` (Single-parameter Pareto: `alpha`, `theta`)
/// * `"exp"` / `"exponential"` (`mean`, `param2` ignored/omitted)
/// * `"gpd"` (Generalized Pareto: `xi`, `beta`)
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_layer_severity(
    dist_name: *const Xloper12,
    param1: *const Xloper12,
    param2: *const Xloper12,
    attachment: *const Xloper12,
    limit: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (name_opt, p1, p2_opt, att, lim) = unsafe {
            (
                excel::opt_string(dist_name)?,
                excel::required_f64(param1)?,
                excel::opt_f64(param2)?,
                excel::required_f64(attachment)?,
                excel::required_f64(limit)?,
            )
        };
        let name = name_opt.ok_or(XLERR_VALUE)?;
        let dist = match name.as_str() {
            "lognormal" | "ln" => SeverityDistribution::lognormal(p1, p2_opt.ok_or(XLERR_VALUE)?),
            "lognormal_cv" | "lognormal-cv" => {
                SeverityDistribution::lognormal_from_mean_cv(p1, p2_opt.ok_or(XLERR_VALUE)?)
                    .map_err(|_| XLERR_NUM)?
            }
            "pareto" | "lomax" => SeverityDistribution::pareto(p1, p2_opt.ok_or(XLERR_VALUE)?),
            "spp" | "single_pareto" | "single-pareto" => {
                SeverityDistribution::single_parameter_pareto(p1, p2_opt.ok_or(XLERR_VALUE)?)
            }
            "exp" | "exponential" => SeverityDistribution::exponential(p1),
            "gpd" | "generalized_pareto" | "generalized-pareto" => {
                SeverityDistribution::GeneralizedPareto {
                    xi: p1,
                    beta: p2_opt.ok_or(XLERR_VALUE)?,
                }
            }
            _ => return Err(XLERR_VALUE),
        };
        dist.validate().map_err(|_| XLERR_NUM)?;
        eval_layer(&dist, att, lim)
    })
}

fn eval_layer(dist: &SeverityDistribution, att: f64, lim: f64) -> Result<Vec<[f64; 5]>, i32> {
    let spec = LayerSpec::from_attachment_limit(att, lim).map_err(|_| XLERR_NUM)?;
    let expected_loss = dist.layer(spec).map_err(|_| XLERR_NUM)?;
    let layer_ratio = dist.layer_ratio(att, lim).map_err(|_| XLERR_NUM)?;
    let lev_att = dist.lev(att).map_err(|_| XLERR_NUM)?;
    let lev_top = dist.lev(spec.top()).map_err(|_| XLERR_NUM)?;
    let prob_attach = dist.survival(att);
    Ok(vec![[
        expected_loss,
        layer_ratio,
        lev_att,
        lev_top,
        prob_attach,
    ]])
}

/// `RK.AGGREGATE_LOSS(freq_mean, sev_mean, sev_cv, [alpha])` ->
/// Compound Poisson-Lognormal FFT aggregate loss `[mean, std_dev, p50, var_alpha, tvar_alpha]`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_aggregate_loss(
    freq_mean: *const Xloper12,
    sev_mean: *const Xloper12,
    sev_cv: *const Xloper12,
    alpha: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (lambda, s_mean, s_cv, alpha_opt) = unsafe {
            (
                excel::required_f64(freq_mean)?,
                excel::required_f64(sev_mean)?,
                excel::required_f64(sev_cv)?,
                excel::opt_f64(alpha)?,
            )
        };
        let a = alpha_opt.unwrap_or(0.95);
        if lambda <= 0.0 || s_mean <= 0.0 || s_cv <= 0.0 || !(0.5..=1.0).contains(&a) {
            return Err(XLERR_NUM);
        }
        let sev =
            SeverityDistribution::lognormal_from_mean_cv(s_mean, s_cv).map_err(|_| XLERR_NUM)?;
        let freq = FrequencyDistribution::Poisson { lambda };
        // Choose grid step proportional to expected aggregate SD so FFT resolves both body and tail.
        let agg_mean = lambda * s_mean;
        let agg_sd = (lambda * s_mean * s_mean * (1.0 + s_cv * s_cv)).sqrt();
        let grid_span = (agg_mean + 12.0 * agg_sd).max(10.0 * s_mean);
        let n_fft: usize = 4096;
        let step = grid_span / (n_fft as f64 / 2.0);
        let sev_pmf = sev
            .discretize_mean_preserving(step, n_fft / 2)
            .map_err(|_| XLERR_NUM)?;
        let agg = fft_aggregate_loss(freq, &sev_pmf, step, n_fft, None).map_err(|_| XLERR_NUM)?;
        let p50 = agg.var(0.50).map_err(|_| XLERR_NUM)?;
        let var_a = agg.var(a).map_err(|_| XLERR_NUM)?;
        let tvar_a = agg.tvar(a).map_err(|_| XLERR_NUM)?;
        Ok(vec![[agg.mean, agg.std_dev, p50, var_a, tvar_a]])
    })
}
