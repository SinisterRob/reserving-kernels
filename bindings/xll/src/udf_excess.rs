//! Excess-of-loss layer pricing, Increased Limits Factors (ILFs), and aggregate loss UDFs.

use reserving_kernels::prelude::*;

use crate::excel::{self, XLERR_NUM, XLERR_VALUE, Xloper12};
use crate::run_udf;

fn parse_severity(name: &str, p1: f64, p2_opt: Option<f64>) -> Result<SeverityDistribution, i32> {
    let dist = match name {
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
    Ok(dist)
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
        let dist = parse_severity(&name_opt.ok_or(XLERR_VALUE)?, p1, p2_opt)?;
        eval_layer(&dist, att, lim)
    })
}

/// `RK.ILF(dist, param1, param2, limit, basic_limit)` -> `[ilf, lev_limit, lev_basic]`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_ilf(
    dist_name: *const Xloper12,
    param1: *const Xloper12,
    param2: *const Xloper12,
    limit: *const Xloper12,
    basic_limit: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (name_opt, p1, p2_opt, lim, basic) = unsafe {
            (
                excel::opt_string(dist_name)?,
                excel::required_f64(param1)?,
                excel::opt_f64(param2)?,
                excel::required_f64(limit)?,
                excel::required_f64(basic_limit)?,
            )
        };
        let dist = parse_severity(&name_opt.ok_or(XLERR_VALUE)?, p1, p2_opt)?;
        let ilf = dist.ilf(lim, basic).map_err(|_| XLERR_NUM)?;
        let lev_lim = dist.lev(lim).map_err(|_| XLERR_NUM)?;
        let lev_basic = dist.lev(basic).map_err(|_| XLERR_NUM)?;
        Ok(vec![[ilf, lev_lim, lev_basic]])
    })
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
