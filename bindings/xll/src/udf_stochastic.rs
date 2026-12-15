//! Stochastic, Bayesian, and Solvency II reserving UDFs.

use reserving_kernels::prelude::*;

use crate::excel::{self, XLERR_NUM, XLERR_VALUE, Xloper12};
use crate::{MAX_BOOTSTRAP_ITERS, run_udf};

/// `RK.MACK(triangle, [tail])` -> `[ultimate, reserve, standard_error]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_mack(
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
pub(crate) unsafe extern "system" fn rk_xll_merz_wuthrich(
    triangle: *const Xloper12,
) -> *mut Xloper12 {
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
pub(crate) unsafe extern "system" fn rk_xll_bootstrap_odp(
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

/// `RK.BOOTSTRAP_CDR(triangle, [iterations], [seed], [tail])` ->
/// 1-year Solvency II CDR bootstrap `[mean, sd, p50, p75, p90, p95, p99, tvar_95, tvar_99]`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_bootstrap_cdr(
    triangle: *const Xloper12,
    iterations: *const Xloper12,
    seed: *const Xloper12,
    tail_arg: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, iters, seed_val, tail) = unsafe {
            (
                excel::triangle(triangle)?,
                excel::opt_usize(iterations, 1_000, 10, MAX_BOOTSTRAP_ITERS)?,
                excel::opt_usize(seed, 42, 0, usize::MAX)?,
                excel::tail_factor(tail_arg)?,
            )
        };
        let res = tri
            .bootstrap_odp()
            .iterations(iters)
            .seed(seed_val as u64)
            .tail(tail)
            .run_cdr()
            .map_err(|_| XLERR_NUM)?;
        let dist = ReserveDistribution::new(&res.simulated_total_cdr);
        let s = dist.summary().map_err(|_| XLERR_NUM)?;
        let tvar_95 = dist.tvar(0.95).map_err(|_| XLERR_NUM)?;
        let tvar_99 = dist.tvar(0.99).map_err(|_| XLERR_NUM)?;
        Ok(vec![[
            s.mean, s.std_dev, s.p50, s.p75, s.p90, s.p95, s.p99, tvar_95, tvar_99,
        ]])
    })
}

/// `RK.CLARK_MLE(triangle, [curve])` ->
/// `[ultimate, reserve, process_se, parameter_se, total_se]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_clark_mle(
    triangle: *const Xloper12,
    curve: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers both arguments as borrowed XLOPER12 values (type Q).
        let (tri, curve_name) = unsafe { (excel::triangle(triangle)?, excel::opt_string(curve)?) };
        let opts = match curve_name.as_deref().unwrap_or("loglogistic") {
            "loglogistic" | "log-logistic" | "ll" => ClarkOptions::loglogistic(),
            "weibull" | "w" => ClarkOptions::weibull(),
            _ => return Err(XLERR_VALUE),
        };
        let res = tri.clark_ldf(&opts).map_err(|_| XLERR_NUM)?;
        if !res.converged {
            return Err(XLERR_NUM);
        }
        let total_ultimate: f64 = res.ultimates.iter().sum();
        let mut rows: Vec<_> = res
            .ultimates
            .into_iter()
            .zip(res.reserves)
            .zip(res.process_se)
            .zip(res.parameter_se)
            .zip(res.total_se)
            .map(|((((u, r), pr), pa), tot)| [u, r, pr, pa, tot])
            .collect();
        rows.push([
            total_ultimate,
            res.total_reserve,
            res.total_process_se,
            res.total_parameter_se,
            res.total_se_aggregate,
        ]);
        Ok(rows)
    })
}

/// `RK.MACK_BF(triangle, expected_ultimates, prior_se, [prior_corr])` ->
/// `[ultimate, reserve, process_se, estimation_se, total_se]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_mack_bf(
    triangle: *const Xloper12,
    expected_ultimates: *const Xloper12,
    prior_se: *const Xloper12,
    prior_corr: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, corr_opt) = unsafe { (excel::triangle(triangle)?, excel::opt_f64(prior_corr)?) };
        let n = tri.n_origins();
        // SAFETY: `expected_ultimates` and `prior_se` are borrowed XLOPER12 arrays live for this call.
        let (exp_ult, p_se) = unsafe {
            (
                excel::vector(expected_ultimates, n)?,
                excel::vector(prior_se, n)?,
            )
        };
        let opts = MackBfOptions {
            prior_correlation: corr_opt.unwrap_or(0.0),
            monotonicity_policy: tri.monotonicity(),
            ..MackBfOptions::default()
        };
        let res = tri
            .mack_bf_with(APriori::Ultimates(&exp_ult), &p_se, opts)
            .map_err(|_| XLERR_NUM)?;
        let total_ultimate: f64 = res.ultimates.iter().sum();
        let mut rows: Vec<_> = res
            .ultimates
            .into_iter()
            .zip(res.reserves)
            .zip(res.process_variance)
            .zip(res.estimation_variance)
            .zip(res.standard_error)
            .map(|((((u, r), pv), ev), se)| [u, r, pv.max(0.0).sqrt(), ev.max(0.0).sqrt(), se])
            .collect();
        rows.push([
            total_ultimate,
            res.total_reserve,
            res.total_process_variance.max(0.0).sqrt(),
            res.total_estimation_variance.max(0.0).sqrt(),
            res.total_standard_error,
        ]);
        Ok(rows)
    })
}

/// `RK.PAID_INCURRED_CHAIN(paid, incurred)` ->
/// `[ultimate, reserve, standard_error, incurred_weight]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_paid_incurred_chain(
    paid: *const Xloper12,
    incurred: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers both arguments as borrowed XLOPER12 values (type Q).
        let (paid_tri, inc_tri) = unsafe { (excel::triangle(paid)?, excel::triangle(incurred)?) };
        let res = paid_tri
            .paid_incurred_chain(&inc_tri)
            .map_err(|_| XLERR_NUM)?;
        let mean_w = res.incurred_weights.iter().sum::<f64>() / res.incurred_weights.len() as f64;
        let mut rows: Vec<_> = res
            .ultimates
            .into_iter()
            .zip(res.reserves)
            .zip(res.standard_error)
            .zip(res.incurred_weights)
            .map(|(((u, r), se), w)| [u, r, se, w])
            .collect();
        rows.push([
            res.total_ultimate,
            res.total_reserve,
            res.total_standard_error,
            mean_w,
        ]);
        Ok(rows)
    })
}

/// `RK.HERTIG(triangle)` -> `[ultimate, reserve, standard_error, skewness]`.
/// The fourth column of the total row is the portfolio coefficient of variation.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_hertig(triangle: *const Xloper12) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers the argument as a borrowed XLOPER12 value (type Q).
        let tri = unsafe { excel::triangle(triangle)? };
        let res = tri.hertig().map_err(|_| XLERR_NUM)?;
        let total_ultimate: f64 = res.ultimate.iter().sum();
        let mut rows: Vec<_> = res
            .ultimate
            .into_iter()
            .zip(res.reserve)
            .zip(res.standard_error)
            .zip(res.skewness)
            .map(|(((u, r), se), sk)| [u, r, se, sk])
            .collect();
        rows.push([
            total_ultimate,
            res.total_reserve,
            res.total_standard_error,
            res.total_cv,
        ]);
        Ok(rows)
    })
}

/// `RK.BAYESIAN_ODP(triangle)` -> `[reserve, standard_error]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_bayesian_odp(
    triangle: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers the argument as a borrowed XLOPER12 value (type Q).
        let tri = unsafe { excel::triangle(triangle)? };
        let res = tri.bayesian_odp().map_err(|_| XLERR_NUM)?;
        // The worksheet has no convergence column for a partial fit.
        if !res.converged {
            return Err(XLERR_NUM);
        }
        let mut rows: Vec<_> = res
            .origin_reserves
            .into_iter()
            .zip(res.origin_msep)
            .map(|(r, msep)| [r, msep.max(0.0).sqrt()])
            .collect();
        rows.push([res.total_reserve, res.prediction_error]);
        Ok(rows)
    })
}

/// `RK.GLM(triangle, [family], [power])` ->
/// `[ultimate, reserve, process_se, parameter_se, prediction_error]` + total row.
///
/// `family`: `"odp"` (default), `"gamma"`, `"tweedie"` (uses `power`, default `1.5`), or `"lognormal"`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_glm(
    triangle: *const Xloper12,
    family: *const Xloper12,
    power: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, fam_opt, pow_opt) = unsafe {
            (
                excel::triangle(triangle)?,
                excel::opt_string(family)?,
                excel::opt_f64(power)?,
            )
        };
        let glm_family = match fam_opt.as_deref().unwrap_or("odp") {
            "odp" | "poisson" => GlmFamily::Odp,
            "gamma" => GlmFamily::Gamma,
            "tweedie" => GlmFamily::Tweedie {
                power: pow_opt.unwrap_or(1.5),
            },
            "lognormal" | "ln" => GlmFamily::LogNormal,
            _ => return Err(XLERR_VALUE),
        };
        let opts = GlmOptions {
            family: glm_family,
            monotonicity_policy: tri.monotonicity(),
            ..GlmOptions::default()
        };
        let res = tri.glm(&opts).map_err(|_| XLERR_NUM)?;
        if !res.converged {
            return Err(XLERR_NUM);
        }
        let total_ultimate: f64 = res.ultimates.iter().sum();
        let mut rows: Vec<_> = res
            .ultimates
            .into_iter()
            .zip(res.reserves)
            .zip(res.process_se)
            .zip(res.parameter_se)
            .zip(res.prediction_error)
            .map(|((((u, r), pr), pa), pe)| [u, r, pr, pa, pe])
            .collect();
        rows.push([
            total_ultimate,
            res.total_reserve,
            res.total_process_se,
            res.total_parameter_se,
            res.total_prediction_error,
        ]);
        Ok(rows)
    })
}

/// `RK.KALMAN(triangle)` -> `[ultimate, reserve, standard_error]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_kalman(triangle: *const Xloper12) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers the argument as a borrowed XLOPER12 value (type Q).
        let tri = unsafe { excel::triangle(triangle)? };
        let res = tri.kalman().map_err(|_| XLERR_NUM)?;
        let total_ultimate: f64 = res.ultimate.iter().sum();
        let mut rows: Vec<_> = res
            .ultimate
            .into_iter()
            .zip(res.reserve)
            .zip(res.standard_error)
            .map(|((u, r), se)| [u, r, se])
            .collect();
        rows.push([total_ultimate, res.total_reserve, res.total_standard_error]);
        Ok(rows)
    })
}

/// `RK.PTF(triangle)` -> Barnett & Zehnwirth (2000) PTF regression `[ultimate, reserve, se]` + total.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_ptf(triangle: *const Xloper12) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers the argument as a borrowed XLOPER12 value (type Q).
        let tri = unsafe { excel::triangle(triangle)? };
        let res = tri.ptf(&PtfOptions::default()).map_err(|_| XLERR_NUM)?;
        let total_ultimate: f64 = res.ultimates.iter().sum();
        let mut rows: Vec<_> = res
            .ultimates
            .into_iter()
            .zip(res.reserves)
            .zip(res.standard_error)
            .map(|((u, r), se)| [u, r, se])
            .collect();
        rows.push([total_ultimate, res.total_reserve, res.total_standard_error]);
        Ok(rows)
    })
}
