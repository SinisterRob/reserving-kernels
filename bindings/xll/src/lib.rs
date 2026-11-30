//! Windows x64 Excel XLL add-in exposing the core `reserving-kernels` suite:
//!
//! * Development factors & tails: `RK.LDFS`, `RK.TAIL_FIT`
//! * Deterministic reserving: `RK.CHAIN_LADDER`, `RK.BF`, `RK.BENKTANDER`,
//!   `RK.CAPE_COD`, `RK.BROSIUS`, `RK.MUNICH_CL`
//! * Stochastic & Solvency II: `RK.MACK`, `RK.MERZ_WUTHRICH`, `RK.BOOTSTRAP_ODP`
//! * Diagnostics & excess layers: `RK.MACK_TESTS`, `RK.LAYER_LOGNORMAL`

#![cfg(all(target_os = "windows", target_arch = "x86_64"))]

mod excel;

use std::panic::catch_unwind;

use excel::{XLERR_NUM, XLERR_VALUE, Xloper12};
use reserving_kernels::deterministic::tail;
use reserving_kernels::prelude::*;

const MAX_BOOTSTRAP_ITERS: usize = 50_000;

fn run_udf<const COLS: usize>(f: impl FnOnce() -> Result<Vec<[f64; COLS]>, i32>) -> *mut Xloper12 {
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

// ===========================================================================
// 1. Development Factors & Tails
// ===========================================================================

/// `RK.LDFS(triangle, [method], [tail])` -> `[ldf, cdf, pct_reported]` per dev age.
#[unsafe(no_mangle)]
unsafe extern "system" fn rk_xll_ldfs(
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
unsafe extern "system" fn rk_xll_tail_fit(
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

// ===========================================================================
// 2. Deterministic Reserving
// ===========================================================================

/// `RK.CHAIN_LADDER(triangle, [tail], [method])` -> `[ultimate, reserve]` + total row.
#[unsafe(no_mangle)]
unsafe extern "system" fn rk_xll_chain_ladder(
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
        let projection = tri.chain_ladder_with(&factors).map_err(|_| XLERR_NUM)?;
        let mut rows: Vec<_> = projection
            .ultimates
            .into_iter()
            .zip(projection.reserves)
            .map(|(ultimate, reserve)| [ultimate, reserve])
            .collect();
        rows.push([projection.total_ultimate, projection.total_reserve]);
        Ok(rows)
    })
}

/// `RK.BF(triangle, expected_ultimates, [tail], [method])` -> `[ultimate, reserve]` + total row.
#[unsafe(no_mangle)]
unsafe extern "system" fn rk_xll_bf(
    triangle: *const Xloper12,
    expected_ultimates: *const Xloper12,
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
        // SAFETY: `expected_ultimates` is a borrowed XLOPER12 array live for this call.
        let exp_ult = unsafe { excel::vector(expected_ultimates, tri.n_origins())? };
        let factors = tri
            .ldfs(method)
            .and_then(|f| f.with_tail(tail_spec))
            .map_err(|_| XLERR_NUM)?;
        let projection = tri
            .bf(&factors, APriori::Ultimates(&exp_ult))
            .map_err(|_| XLERR_NUM)?;
        let mut rows: Vec<_> = projection
            .ultimates
            .into_iter()
            .zip(projection.reserves)
            .map(|(u, r)| [u, r])
            .collect();
        rows.push([projection.total_ultimate, projection.total_reserve]);
        Ok(rows)
    })
}

/// `RK.BENKTANDER(triangle, expected_ultimates, [iterations], [tail])` ->
/// `[ultimate, reserve, credibility_z]` + total row.
#[unsafe(no_mangle)]
unsafe extern "system" fn rk_xll_benktander(
    triangle: *const Xloper12,
    expected_ultimates: *const Xloper12,
    iterations: *const Xloper12,
    tail_arg: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, iters, tail_spec) = unsafe {
            (
                excel::triangle(triangle)?,
                excel::opt_usize(iterations, 2, 1, 1_000)?,
                excel::tail_spec(tail_arg)?,
            )
        };
        // SAFETY: `expected_ultimates` is a borrowed XLOPER12 array live for this call.
        let exp_ult = unsafe { excel::vector(expected_ultimates, tri.n_origins())? };
        let factors = tri
            .ldfs(LdfSelectionMethod::VolumeWeighted)
            .and_then(|f| f.with_tail(tail_spec))
            .map_err(|_| XLERR_NUM)?;
        let projection = tri
            .benktander(&factors, APriori::Ultimates(&exp_ult), iters)
            .map_err(|_| XLERR_NUM)?;
        let mean_z = projection.credibility_weights.iter().sum::<f64>()
            / projection.credibility_weights.len() as f64;
        let mut rows: Vec<_> = projection
            .ultimates
            .into_iter()
            .zip(projection.reserves)
            .zip(projection.credibility_weights)
            .map(|((u, r), z)| [u, r, z])
            .collect();
        rows.push([projection.total_ultimate, projection.total_reserve, mean_z]);
        Ok(rows)
    })
}

/// `RK.CAPE_COD(triangle, premium, [tail], [decay])` -> `[ultimate, reserve, elr]` + total row.
///
/// When `decay` is omitted, runs classical Stanard–Bühlmann Cape Cod; when `decay` is
/// supplied in `(0, 1]`, runs Gluck (1997) Generalized Cape Cod.
#[unsafe(no_mangle)]
unsafe extern "system" fn rk_xll_cape_cod(
    triangle: *const Xloper12,
    premium: *const Xloper12,
    tail_arg: *const Xloper12,
    decay: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, tail_spec, decay_opt) = unsafe {
            (
                excel::triangle(triangle)?,
                excel::tail_spec(tail_arg)?,
                excel::opt_f64(decay)?,
            )
        };
        // SAFETY: `premium` is a borrowed XLOPER12 array live for this call.
        let prem = unsafe { excel::vector(premium, tri.n_origins())? };
        let factors = tri
            .ldfs(LdfSelectionMethod::VolumeWeighted)
            .and_then(|f| f.with_tail(tail_spec))
            .map_err(|_| XLERR_NUM)?;
        if let Some(d) = decay_opt {
            let gcc = tri
                .generalized_cape_cod(&factors, &prem, d)
                .map_err(|_| XLERR_NUM)?;
            let total_prem: f64 = prem.iter().sum();
            let total_elr = if total_prem > 0.0 {
                gcc.bf_projection.total_ultimate / total_prem
            } else {
                0.0
            };
            let mut rows: Vec<_> = gcc
                .bf_projection
                .ultimates
                .into_iter()
                .zip(gcc.bf_projection.reserves)
                .zip(gcc.elr_by_origin)
                .map(|((u, r), e)| [u, r, e])
                .collect();
            rows.push([
                gcc.bf_projection.total_ultimate,
                gcc.bf_projection.total_reserve,
                total_elr,
            ]);
            Ok(rows)
        } else {
            let cc = tri.cape_cod(&factors, &prem).map_err(|_| XLERR_NUM)?;
            let elr = cc.elr;
            let mut rows: Vec<_> = cc
                .bf_projection
                .ultimates
                .into_iter()
                .zip(cc.bf_projection.reserves)
                .map(|(u, r)| [u, r, elr])
                .collect();
            rows.push([
                cc.bf_projection.total_ultimate,
                cc.bf_projection.total_reserve,
                elr,
            ]);
            Ok(rows)
        }
    })
}

/// `RK.BROSIUS(triangle, [tail])` -> `[ultimate, reserve]` + total row.
#[unsafe(no_mangle)]
unsafe extern "system" fn rk_xll_brosius(
    triangle: *const Xloper12,
    tail_arg: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers both arguments as borrowed XLOPER12 values (type Q).
        let (tri, tail) = unsafe { (excel::triangle(triangle)?, excel::tail_factor(tail_arg)?) };
        let projection = tri.brosius_with().tail(tail).run().map_err(|_| XLERR_NUM)?;
        let total_ultimate = projection.total_ultimate();
        let total_reserve = projection.total_reserve();
        let mut rows: Vec<_> = projection
            .ultimate
            .into_iter()
            .zip(projection.reserve)
            .map(|(u, r)| [u, r])
            .collect();
        rows.push([total_ultimate, total_reserve]);
        Ok(rows)
    })
}

/// `RK.MUNICH_CL(paid, incurred, [paid_tail], [incurred_tail])` ->
/// `[paid_ultimate, paid_reserve, incurred_ultimate, incurred_reserve]` + total row.
#[unsafe(no_mangle)]
unsafe extern "system" fn rk_xll_munich_cl(
    paid: *const Xloper12,
    incurred: *const Xloper12,
    paid_tail: *const Xloper12,
    incurred_tail: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (paid_tri, inc_tri, p_tail, i_tail) = unsafe {
            (
                excel::triangle(paid)?,
                excel::triangle(incurred)?,
                excel::tail_factor(paid_tail)?,
                excel::tail_factor(incurred_tail)?,
            )
        };
        let res = MunichChainLadder::new(&paid_tri, &inc_tri)
            .tails(p_tail, i_tail)
            .run()
            .map_err(|_| XLERR_NUM)?;
        let total_paid_ult: f64 = res.paid_ultimates.iter().sum();
        let total_inc_ult: f64 = res.incurred_ultimates.iter().sum();
        let mut rows: Vec<_> = res
            .paid_ultimates
            .into_iter()
            .zip(res.paid_reserves)
            .zip(res.incurred_ultimates)
            .zip(res.incurred_reserves)
            .map(|(((pu, pr), iu), ir)| [pu, pr, iu, ir])
            .collect();
        rows.push([
            total_paid_ult,
            res.total_paid_reserve,
            total_inc_ult,
            res.total_incurred_reserve,
        ]);
        Ok(rows)
    })
}

// ===========================================================================
// 3. Stochastic Reserving & Solvency II
// ===========================================================================

/// `RK.MACK(triangle, [tail])` -> `[ultimate, reserve, standard_error]` + total row.
#[unsafe(no_mangle)]
unsafe extern "system" fn rk_xll_mack(
    triangle: *const Xloper12,
    tail_arg: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers both arguments as borrowed XLOPER12 values (type Q).
        let (tri, tail) = unsafe { (excel::triangle(triangle)?, excel::tail_factor(tail_arg)?) };
        let projection = tri.mack_with().tail(tail).run().map_err(|_| XLERR_NUM)?;
        let total_ultimate = projection.total_ultimate();
        let mut rows: Vec<_> = projection
            .ultimate
            .into_iter()
            .zip(projection.reserve)
            .zip(projection.standard_error)
            .map(|((u, r), se)| [u, r, se])
            .collect();
        rows.push([
            total_ultimate,
            projection.total_reserve,
            projection.total_standard_error,
        ]);
        Ok(rows)
    })
}

/// `RK.MERZ_WUTHRICH(triangle)` -> `[ultimate, reserve, cdr_se, emergence_ratio]` + total row.
#[unsafe(no_mangle)]
unsafe extern "system" fn rk_xll_merz_wuthrich(triangle: *const Xloper12) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers the argument as a borrowed XLOPER12 value (type Q).
        let tri = unsafe { excel::triangle(triangle)? };
        let res = tri.merz_wuthrich().map_err(|_| XLERR_NUM)?;
        let total_ultimate = res.total_ultimate();
        let mut rows: Vec<_> = res
            .ultimate
            .into_iter()
            .zip(res.reserve)
            .zip(res.cdr_standard_error)
            .zip(res.emergence_ratio)
            .map(|(((u, r), se), er)| [u, r, se, er])
            .collect();
        rows.push([
            total_ultimate,
            res.total_reserve,
            res.total_cdr_standard_error,
            res.total_emergence_ratio,
        ]);
        Ok(rows)
    })
}

/// `RK.BOOTSTRAP_ODP(triangle, [iterations], [seed], [tail], [preset])` ->
/// `[mean, sd, p50, p75, p90, p95, p99, tvar_95, tvar_99]`.
#[unsafe(no_mangle)]
unsafe extern "system" fn rk_xll_bootstrap_odp(
    triangle: *const Xloper12,
    iterations: *const Xloper12,
    seed: *const Xloper12,
    tail_arg: *const Xloper12,
    preset: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, iters, seed_val, tail, preset_name) = unsafe {
            (
                excel::triangle(triangle)?,
                excel::opt_usize(iterations, 1_000, 10, MAX_BOOTSTRAP_ITERS)?,
                excel::opt_usize(seed, 42, 0, usize::MAX)?,
                excel::tail_factor(tail_arg)?,
                excel::opt_string(preset)?,
            )
        };
        let mut builder = tri
            .bootstrap_odp()
            .iterations(iters)
            .seed(seed_val as u64)
            .tail(tail);
        builder = match preset_name.as_deref().unwrap_or("shapland") {
            "shapland" => builder.shapland(),
            "ev" | "england_verrall" | "england-verrall" => builder.england_verrall(),
            _ => return Err(XLERR_VALUE),
        };
        let res = builder.run().map_err(|_| XLERR_NUM)?;
        let dist = res.total_distribution();
        let tvar_95 = dist.tvar(0.95).map_err(|_| XLERR_NUM)?;
        let tvar_99 = dist.tvar(0.99).map_err(|_| XLERR_NUM)?;
        let s = res.summary;
        Ok(vec![[
            s.mean, s.std_dev, s.p50, s.p75, s.p90, s.p95, s.p99, tvar_95, tvar_99,
        ]])
    })
}

// ===========================================================================
// 4. Diagnostics & Excess Layer Pricing
// ===========================================================================

/// `RK.MACK_TESTS(triangle)` -> `[corr_t_stat, corr_p_value, cal_z_stat, cal_p_value]`.
#[unsafe(no_mangle)]
unsafe extern "system" fn rk_xll_mack_tests(triangle: *const Xloper12) -> *mut Xloper12 {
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

/// `RK.LAYER_LOGNORMAL(mean, cv, attachment, limit)` ->
/// `[expected_layer_loss, layer_ratio, lev_attachment, lev_top, prob_attach]`.
#[unsafe(no_mangle)]
unsafe extern "system" fn rk_xll_layer_lognormal(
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
    })
}
