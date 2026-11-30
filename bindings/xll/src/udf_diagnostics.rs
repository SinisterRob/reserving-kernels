//! Diagnostics, holdout backtesting, reserve roll-forward, and subannual UDFs.

use reserving_kernels::prelude::*;

use crate::excel::{self, XLERR_NUM, XLERR_VALUE, XlCell, Xloper12};
use crate::{run_table_udf, run_udf};

/// `RK.MACK_TESTS(triangle)` -> `[corr_t_stat, corr_p_value, cal_z_stat, cal_p_value]`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_mack_tests(triangle: *const Xloper12) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers the argument as a borrowed XLOPER12 value (type Q).
        let tri = unsafe { excel::triangle(triangle)? };
        let diag = tri.diagnostics();
        let corr = diag.mack_correlation_test();
        let cal = diag.mack_calendar_year_test();
        Ok(vec![[
            corr.statistic_t,
            corr.two_sided_p_value,
            cal.statistic_z,
            cal.two_sided_p_value,
        ]])
    })
}

/// `RK.DIAGNOSTICS(triangle)` -> 2-column labeled summary table `[metric, value]`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_diagnostics(
    triangle: *const Xloper12,
) -> *mut Xloper12 {
    run_table_udf(|| {
        // SAFETY: Excel registers the argument as a borrowed XLOPER12 value (type Q).
        let tri = unsafe { excel::triangle(triangle)? };
        let diag = tri.diagnostics();
        let health = diag.health();
        let corr = diag.mack_correlation_test();
        let cal = diag.mack_calendar_year_test();
        let rows: [(&str, f64); 10] = [
            ("n_origins", health.n_origin as f64),
            ("n_devs", health.n_dev as f64),
            ("observed_cells", health.observed_count as f64),
            ("missing_cells", health.missing_count as f64),
            (
                "negative_increments",
                health.negative_increment_count as f64,
            ),
            ("non_monotone_rows", health.non_monotone_row_count as f64),
            ("mack_corr_t", corr.statistic_t),
            ("mack_corr_p", corr.two_sided_p_value),
            ("mack_cal_z", cal.statistic_z),
            ("mack_cal_p", cal.two_sided_p_value),
        ];
        let mut cells = Vec::with_capacity(rows.len() * 2);
        for (label, val) in rows {
            cells.push(XlCell::Str(label.to_owned()));
            cells.push(if val.is_finite() {
                XlCell::Num(val)
            } else {
                XlCell::Blank
            });
        }
        Ok((rows.len(), 2, cells))
    })
}

/// `RK.BACKTEST(triangle, [holdout], [tail])` ->
/// labeled table `[selector, mape, rmse, mean_error]` across `CandidateSelector::standard_family()`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_backtest(
    triangle: *const Xloper12,
    holdout: *const Xloper12,
    tail_arg: *const Xloper12,
) -> *mut Xloper12 {
    run_table_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, k, tail) = unsafe {
            (
                excel::triangle(triangle)?,
                excel::opt_usize(holdout, 1, 1, 16)?,
                excel::tail_factor(tail_arg)?,
            )
        };
        let report = tri
            .backtest()
            .holdout_diagonals(k)
            .tail(tail)
            .run()
            .map_err(|_| XLERR_NUM)?;
        let n_rows = report.scores.len();
        let mut cells = Vec::with_capacity(n_rows * 4);
        for score in report.scores {
            cells.push(XlCell::Str(format!("{:?}", score.selector)));
            cells.push(if score.mape.is_finite() {
                XlCell::Num(score.mape)
            } else {
                XlCell::Blank
            });
            cells.push(if score.rmse.is_finite() {
                XlCell::Num(score.rmse)
            } else {
                XlCell::Blank
            });
            cells.push(if score.mean_error.is_finite() {
                XlCell::Num(score.mean_error)
            } else {
                XlCell::Blank
            });
        }
        Ok((n_rows, 4, cells))
    })
}

/// `RK.ROLLFORWARD(prior_triangle, current_triangle, [tail])` ->
/// `[old_ult, new_ult, activity, change_ult, old_res, new_res, change_res]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_rollforward(
    prior_triangle: *const Xloper12,
    current_triangle: *const Xloper12,
    tail_arg: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (prior_tri, curr_tri, tail_spec) = unsafe {
            (
                excel::triangle(prior_triangle)?,
                excel::triangle(current_triangle)?,
                excel::tail_spec(tail_arg)?,
            )
        };
        let prior_factors = prior_tri
            .ldfs(LdfSelectionMethod::VolumeWeighted)
            .and_then(|f| f.with_tail(tail_spec))
            .map_err(|_| XLERR_NUM)?;
        let curr_factors = curr_tri
            .ldfs(LdfSelectionMethod::VolumeWeighted)
            .and_then(|f| f.with_tail(tail_spec))
            .map_err(|_| XLERR_NUM)?;
        let prior_cl = prior_tri
            .chain_ladder_with(&prior_factors)
            .map_err(|_| XLERR_NUM)?;
        let curr_cl = curr_tri
            .chain_ladder_with(&curr_factors)
            .map_err(|_| XLERR_NUM)?;
        let report = ReserveRollForward::between(&prior_tri, &prior_cl, &curr_tri, &curr_cl)
            .map_err(|_| XLERR_NUM)?;
        let mut rows: Vec<[f64; 7]> = report
            .by_origin
            .into_iter()
            .map(|r| {
                [
                    r.old_ultimate,
                    r.new_ultimate,
                    r.paid_or_reported_activity,
                    r.change_in_ultimate,
                    r.old_reserve,
                    r.new_reserve,
                    r.change_in_reserve,
                ]
            })
            .collect();
        let t = report.total;
        rows.push([
            t.old_ultimate,
            t.new_ultimate,
            t.paid_or_reported_activity,
            t.change_in_ultimate,
            t.old_reserve,
            t.new_reserve,
            t.change_in_reserve,
        ]);
        Ok(rows)
    })
}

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

/// `RK.ASYMMETRIC_CL(triangle, origin_step, dev_step, val_offset, [method], [tail])` ->
/// `[latest_age_months, cdf, ultimate, ibnr]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_asymmetric_cl(
    triangle: *const Xloper12,
    origin_step: *const Xloper12,
    dev_step: *const Xloper12,
    val_offset: *const Xloper12,
    method: *const Xloper12,
    tail_arg: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, o_step, d_step, first_age, ldf_m, tail) = unsafe {
            (
                excel::triangle(triangle)?,
                excel::required_f64(origin_step)?,
                excel::required_f64(dev_step)?,
                excel::required_f64(val_offset)?,
                excel::ldf_method(method)?,
                excel::tail_factor(tail_arg)?,
            )
        };
        let grid = asymmetric_age_grid(
            tri.n_origins(),
            tri.n_devs(),
            o_step,
            d_step,
            first_age,
            None,
        )
        .map_err(|_| XLERR_NUM)?;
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
