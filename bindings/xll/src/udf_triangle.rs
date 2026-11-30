//! Triangle transforms, development factors, tail fitting, squaring, and cash-flow runoff UDFs.

use reserving_kernels::deterministic::tail;
use reserving_kernels::prelude::*;

use crate::excel::{self, XLERR_NUM, XLERR_VALUE, XlCell, Xloper12};
use crate::{run_matrix_udf, run_table_udf, run_udf};

/// `RK.LDFS(triangle, [method], [tail])` -> `[ldf, cdf, pct_reported]` per dev age.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_ldfs(
    triangle: *const Xloper12,
    method: *const Xloper12,
    tail_arg: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, method, tail_spec) = unsafe {
            (
                excel::triangle(triangle)?,
                excel::ldf_method(method)?,
                excel::tail_spec(tail_arg)?,
            )
        };
        let factors = tri
            .ldfs(method)
            .and_then(|f| f.with_tail(tail_spec))
            .map_err(|_| XLERR_NUM)?;
        let pct = factors.maturity_percentages();
        let mut rows = Vec::with_capacity(factors.cdfs.len());
        for j in 0..factors.ldfs.len() {
            rows.push([factors.ldfs[j], factors.cdfs[j], pct[j]]);
        }
        let last_idx = factors.cdfs.len() - 1;
        rows.push([factors.tail, factors.cdfs[last_idx], pct[last_idx]]);
        Ok(rows)
    })
}

/// `RK.TAIL_FIT(triangle, [curve])` -> `[tail_factor, intercept, slope, r_squared]`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_tail_fit(
    triangle: *const Xloper12,
    curve: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers both arguments as borrowed XLOPER12 values (type Q).
        let (tri, curve_name) = unsafe { (excel::triangle(triangle)?, excel::opt_string(curve)?) };
        let factors = tri
            .ldfs(LdfSelectionMethod::VolumeWeighted)
            .map_err(|_| XLERR_NUM)?;
        let fit = match curve_name.as_deref().unwrap_or("invpower") {
            "bondy" => tail::bondy(&factors.ldfs),
            "gbondy" | "generalized_bondy" | "generalized-bondy" => {
                tail::generalized_bondy(&factors.ldfs, 0, Tail::DEFAULT_EXTRAP_PERIODS)
            }
            "exp" | "exponential" => {
                tail::fit_exponential_decay(&factors.ldfs, 0, Tail::DEFAULT_EXTRAP_PERIODS)
            }
            "invpower" | "inverse_power" | "inverse-power" | "sherman" => {
                tail::fit_inverse_power(&factors.ldfs, 0, Tail::DEFAULT_EXTRAP_PERIODS)
            }
            "weibull" => tail::fit_weibull(&factors.ldfs, 0, Tail::DEFAULT_EXTRAP_PERIODS),
            _ => return Err(XLERR_VALUE),
        }
        .map_err(|_| XLERR_NUM)?;
        Ok(vec![[
            fit.tail_factor,
            fit.intercept,
            fit.slope,
            fit.r_squared,
        ]])
    })
}

/// `RK.PROJECT_TRIANGLE(triangle, [tail], [method])` -> full squared-off cumulative matrix.
///
/// Preserves observed cells and projects unobserved lower-right cells using the selected LDFs.
/// When `tail != 1.0`, appends an additional ultimate column (`n_devs + 1` columns total).
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_project_triangle(
    triangle: *const Xloper12,
    tail_arg: *const Xloper12,
    method: *const Xloper12,
) -> *mut Xloper12 {
    run_matrix_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, tail_spec, method) = unsafe {
            (
                excel::triangle(triangle)?,
                excel::tail_spec(tail_arg)?,
                excel::ldf_method(method)?,
            )
        };
        let factors = tri
            .ldfs(method)
            .and_then(|f| f.with_tail(tail_spec))
            .map_err(|_| XLERR_NUM)?;
        let n_origins = tri.n_origins();
        let n_devs = tri.n_devs();
        let has_tail = (factors.tail - 1.0).abs() > 1e-12;
        let out_cols = if has_tail { n_devs + 1 } else { n_devs };
        let counts = tri.observed_counts();
        let mut out = Vec::with_capacity(n_origins * out_cols);
        for (i, &obs) in counts.iter().enumerate() {
            let mut prev = 0.0;
            for j in 0..n_devs {
                let val = if j < obs {
                    tri.get(i, j)
                } else {
                    prev * factors.ldfs[j - 1]
                };
                out.push(val);
                prev = val;
            }
            if has_tail {
                out.push(prev * factors.tail);
            }
        }
        Ok((n_origins, out_cols, out))
    })
}

/// `RK.INCREMENTAL(triangle)` -> `n_origins × n_devs` incremental triangle (blanks in unobserved cells).
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_incremental(
    triangle: *const Xloper12,
) -> *mut Xloper12 {
    run_table_udf(|| {
        // SAFETY: Excel registers the argument as a borrowed XLOPER12 value (type Q).
        let tri = unsafe { excel::triangle(triangle)? };
        let inc = tri.to_incremental();
        let n_origins = inc.n_origins();
        let n_devs = inc.n_devs();
        let counts = inc.observed_counts();
        let mut cells = Vec::with_capacity(n_origins * n_devs);
        for (i, &obs) in counts.iter().enumerate() {
            for j in 0..n_devs {
                if j < obs {
                    cells.push(XlCell::Num(inc.get(i, j)));
                } else {
                    cells.push(XlCell::Blank);
                }
            }
        }
        Ok((n_origins, n_devs, cells))
    })
}

/// `RK.CUMULATIVE(incremental_triangle)` -> `n_origins × n_devs` cumulative triangle.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_cumulative(
    incremental_triangle: *const Xloper12,
) -> *mut Xloper12 {
    run_table_udf(|| {
        // SAFETY: Excel registers the argument as a borrowed XLOPER12 value (type Q).
        let tri = unsafe { excel::incremental_triangle(incremental_triangle)? };
        let n_origins = tri.n_origins();
        let n_devs = tri.n_devs();
        let counts = tri.observed_counts();
        let mut cells = Vec::with_capacity(n_origins * n_devs);
        for (i, &obs) in counts.iter().enumerate() {
            for j in 0..n_devs {
                if j < obs {
                    cells.push(XlCell::Num(tri.get(i, j)));
                } else {
                    cells.push(XlCell::Blank);
                }
            }
        }
        Ok((n_origins, n_devs, cells))
    })
}

/// `RK.CASHFLOWS(triangle, [tail], [method])` -> future calendar-year payout schedule
/// `[year_offset, expected_payment, cumulative_pct_of_reserve]`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_cashflows(
    triangle: *const Xloper12,
    tail_arg: *const Xloper12,
    method: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, tail_spec, method) = unsafe {
            (
                excel::triangle(triangle)?,
                excel::tail_spec(tail_arg)?,
                excel::ldf_method(method)?,
            )
        };
        let factors = tri
            .ldfs(method)
            .and_then(|f| f.with_tail(tail_spec))
            .map_err(|_| XLERR_NUM)?;
        let n_devs = tri.n_devs();
        let has_tail = (factors.tail - 1.0).abs() > 1e-12;
        let counts = tri.observed_counts();

        // Find maximum future calendar offset needed.
        let mut max_steps = 0usize;
        for &obs in counts {
            let rem = n_devs.saturating_sub(obs) + usize::from(has_tail);
            if rem > max_steps {
                max_steps = rem;
            }
        }
        if max_steps == 0 {
            return Ok(vec![[1.0, 0.0, 1.0]]);
        }

        let mut calendar_payments = vec![0.0; max_steps];
        for (i, &obs) in counts.iter().enumerate() {
            let mut prev = tri.get(i, obs - 1);
            let mut step = 0usize;
            for j in obs..n_devs {
                let next = prev * factors.ldfs[j - 1];
                calendar_payments[step] += next - prev;
                prev = next;
                step += 1;
            }
            if has_tail {
                let ult = prev * factors.tail;
                calendar_payments[step] += ult - prev;
            }
        }

        let total_reserve: f64 = calendar_payments.iter().sum();
        let mut cum = 0.0;
        let mut rows = Vec::with_capacity(max_steps);
        for (idx, payment) in calendar_payments.into_iter().enumerate() {
            cum += payment;
            let pct = if total_reserve.abs() > 1e-12 {
                cum / total_reserve
            } else {
                1.0
            };
            rows.push([(idx + 1) as f64, payment, pct]);
        }
        Ok(rows)
    })
}
