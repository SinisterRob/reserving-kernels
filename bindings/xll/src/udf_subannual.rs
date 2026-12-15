//! Subannual pattern interpolation and interim valuation UDFs.

use reserving_kernels::prelude::*;

use crate::excel::{self, XLERR_NUM, XLERR_VALUE, Xloper12};
use crate::run_udf;

/// `RK.INTERP_PATTERN(anchor_ages, anchor_cdfs, target_ages, [method])` ->
/// `[age_months, cdf, pct_reported]` per target age.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_interp_pattern(
    anchor_ages: *const Xloper12,
    anchor_cdfs: *const Xloper12,
    target_ages: *const Xloper12,
    method: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (a_ages, a_cdfs, t_ages, method_name) = unsafe {
            (
                excel::vector_any(anchor_ages)?,
                excel::vector_any(anchor_cdfs)?,
                excel::vector_any(target_ages)?,
                excel::opt_string(method)?,
            )
        };
        let interp_method = match method_name.as_deref().unwrap_or("exp") {
            "exp" | "exponential" => SubannualInterpMethod::Exponential,
            "invpower" | "inverse_power" | "inverse-power" => SubannualInterpMethod::InversePower,
            "swimon" => SubannualInterpMethod::Swimon,
            "weibull" | "spliced_weibull" | "spliced-weibull" => {
                SubannualInterpMethod::SplicedWeibull
            }
            "ivf12" => SubannualInterpMethod::Ivf12,
            "linear_cdf" | "linear-cdf" => SubannualInterpMethod::LinearCdf,
            "linear_pct" | "linear_pct_reported" | "linear-pct" => {
                SubannualInterpMethod::LinearPctReported
            }
            _ => return Err(XLERR_VALUE),
        };
        let pat =
            interpolate_pattern(interp_method, &a_ages, &a_cdfs, &t_ages).map_err(|_| XLERR_NUM)?;
        let rows = pat
            .ages_months
            .into_iter()
            .zip(pat.cdfs)
            .zip(pat.pct_reported)
            .map(|((age, cdf), pct)| [age, cdf, pct])
            .collect();
        Ok(rows)
    })
}

/// `RK.ASYMMETRIC_CL(triangle, origin_step, dev_step, first_age, [method], [tail])` ->
/// `[latest_age_months, cdf, ultimate, ibnr]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_asymmetric_cl(
    triangle: *const Xloper12,
    origin_step: *const Xloper12,
    dev_step: *const Xloper12,
    first_age: *const Xloper12,
    method: *const Xloper12,
    tail_arg: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, o_step, d_step, f_age, ldf_m, tail) = unsafe {
            (
                excel::triangle(triangle)?,
                excel::required_f64(origin_step)?,
                excel::required_f64(dev_step)?,
                excel::required_f64(first_age)?,
                excel::ldf_method(method)?,
                excel::tail_factor(tail_arg)?,
            )
        };
        let grid = asymmetric_age_grid(tri.n_origins(), tri.n_devs(), o_step, d_step, f_age, None)
            .map_err(|_| XLERR_NUM)?;
        if tri.observed_counts() != grid.observed_counts {
            return Err(XLERR_NUM);
        }
        let proj = asymmetric_chain_ladder(tri.data(), &grid, ldf_m, tail, tri.monotonicity())
            .map_err(|_| XLERR_NUM)?;
        let total_cdf = if proj.total_latest > 0.0 {
            proj.total_ultimate / proj.total_latest
        } else {
            1.0
        };
        let mut rows: Vec<_> = proj
            .latest_ages_months
            .into_iter()
            .zip(proj.origin_cdfs)
            .zip(proj.ultimates)
            .zip(proj.ibnr)
            .map(|(((age, cdf), ult), ibnr)| [age, cdf, ult, ibnr])
            .collect();
        rows.push([0.0, total_cdf, proj.total_ultimate, proj.total_ibnr]);
        Ok(rows)
    })
}

/// `RK.INTERIM_BF(latest, cdfs, expected_ultimates, exposure_fractions)` ->
/// `[earned_expected_ult, pct_reported, ultimate, ibnr]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_interim_bf(
    latest: *const Xloper12,
    cdfs: *const Xloper12,
    expected_ultimates: *const Xloper12,
    exposure_fractions: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (lat, cdf_vec, exp_ult, exp_frac) = unsafe {
            (
                excel::vector_any(latest)?,
                excel::vector_any(cdfs)?,
                excel::vector_any(expected_ultimates)?,
                excel::vector_any(exposure_fractions)?,
            )
        };
        let proj = interim_bf(&lat, &cdf_vec, &exp_ult, &exp_frac).map_err(|_| XLERR_NUM)?;
        let total_earned: f64 = proj.earned_expected_ultimate.iter().sum();
        let total_pct = if proj.total_ultimate > 0.0 {
            proj.total_latest / proj.total_ultimate
        } else {
            1.0
        };
        let mut rows: Vec<_> = proj
            .earned_expected_ultimate
            .into_iter()
            .zip(proj.pct_reported)
            .zip(proj.ultimates)
            .zip(proj.ibnr)
            .map(|(((eu, pct), u), ibnr)| [eu, pct, u, ibnr])
            .collect();
        rows.push([
            total_earned,
            total_pct,
            proj.total_ultimate,
            proj.total_ibnr,
        ]);
        Ok(rows)
    })
}

/// `RK.INTERIM_CAPE_COD(latest, cdfs, premium, exposure_fractions)` ->
/// `[earned_premium, elr, ultimate, ibnr]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_interim_cape_cod(
    latest: *const Xloper12,
    cdfs: *const Xloper12,
    premium: *const Xloper12,
    exposure_fractions: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (lat, cdf_vec, prem, exp_frac) = unsafe {
            (
                excel::vector_any(latest)?,
                excel::vector_any(cdfs)?,
                excel::vector_any(premium)?,
                excel::vector_any(exposure_fractions)?,
            )
        };
        let proj = interim_cape_cod(&lat, &cdf_vec, &prem, &exp_frac).map_err(|_| XLERR_NUM)?;
        let total_earned_prem: f64 = proj.earned_premium.iter().sum();
        let elr = proj.elr;
        let mut rows: Vec<_> = proj
            .earned_premium
            .into_iter()
            .zip(proj.ultimates)
            .zip(proj.ibnr)
            .map(|((ep, u), ibnr)| [ep, elr, u, ibnr])
            .collect();
        rows.push([total_earned_prem, elr, proj.total_ultimate, proj.total_ibnr]);
        Ok(rows)
    })
}

/// `RK.CLARK_EXACT_AGE(triangle, origin_step, dev_step, first_age, [curve])` ->
/// `[latest_age, ultimate, reserve, process_se, param_se, total_se]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_clark_exact_age(
    triangle: *const Xloper12,
    origin_step: *const Xloper12,
    dev_step: *const Xloper12,
    first_age: *const Xloper12,
    curve: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, o_step, d_step, f_age, curve_opt) = unsafe {
            (
                excel::triangle(triangle)?,
                excel::required_f64(origin_step)?,
                excel::required_f64(dev_step)?,
                excel::required_f64(first_age)?,
                excel::opt_string(curve)?,
            )
        };
        let opts = match curve_opt.as_deref().unwrap_or("loglogistic") {
            "loglogistic" | "log-logistic" | "ll" => ClarkExactAgeOptions::loglogistic(),
            "weibull" | "w" => ClarkExactAgeOptions::weibull(),
            _ => return Err(XLERR_VALUE),
        };
        let grid = asymmetric_age_grid(tri.n_origins(), tri.n_devs(), o_step, d_step, f_age, None)
            .map_err(|_| XLERR_NUM)?;
        if tri.observed_counts() != grid.observed_counts {
            return Err(XLERR_NUM);
        }
        let res = clark_mle_exact_age(
            tri.data(),
            &grid.cell_ages_months,
            grid.n_origins,
            grid.n_devs,
            &grid.observed_counts,
            None,
            &opts,
        )
        .map_err(|_| XLERR_NUM)?;
        if !res.converged {
            return Err(XLERR_NUM);
        }
        let total_ultimate: f64 = res.ultimates.iter().sum();
        let mut rows: Vec<_> = res
            .latest_ages
            .into_iter()
            .zip(res.ultimates)
            .zip(res.reserves)
            .zip(res.process_se)
            .zip(res.parameter_se)
            .zip(res.total_se)
            .map(|(((((age, u), r), pr), pa), tot)| [age, u, r, pr, pa, tot])
            .collect();
        rows.push([
            0.0,
            total_ultimate,
            res.total_reserve,
            res.total_process_se,
            res.total_parameter_se,
            res.total_se_aggregate,
        ]);
        Ok(rows)
    })
}
