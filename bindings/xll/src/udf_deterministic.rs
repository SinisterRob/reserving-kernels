//! Deterministic reserving and LAE UDFs.

use reserving_kernels::deterministic::credibility_cl;
use reserving_kernels::deterministic::separation;
use reserving_kernels::prelude::*;

use crate::excel::{self, XLERR_NUM, XLERR_VALUE, Xloper12};
use crate::run_udf;

/// `RK.CHAIN_LADDER(triangle, [tail], [method])` -> `[ultimate, reserve]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_chain_ladder(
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
pub(crate) unsafe extern "system" fn rk_xll_bf(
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
pub(crate) unsafe extern "system" fn rk_xll_benktander(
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
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_cape_cod(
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
pub(crate) unsafe extern "system" fn rk_xll_brosius(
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
pub(crate) unsafe extern "system" fn rk_xll_munich_cl(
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

/// `RK.INCREMENTAL_ADDITIVE(triangle, exposure, [trend])` -> `[ultimate, reserve]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_incremental_additive(
    triangle: *const Xloper12,
    exposure: *const Xloper12,
    trend: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, trend_opt) = unsafe { (excel::triangle(triangle)?, excel::opt_f64(trend)?) };
        // SAFETY: `exposure` is a borrowed XLOPER12 array live for this call.
        let exp = unsafe { excel::vector(exposure, tri.n_origins())? };
        let opts = IncrementalAdditiveOptions {
            trend: trend_opt.unwrap_or(0.0),
            policy: tri.monotonicity(),
            ..IncrementalAdditiveOptions::default()
        };
        let proj = tri
            .incremental_additive_with(&exp, &opts)
            .map_err(|_| XLERR_NUM)?;
        let total_ultimate: f64 = proj.ultimate.iter().sum();
        let mut rows: Vec<_> = proj
            .ultimate
            .into_iter()
            .zip(proj.reserve)
            .map(|(u, r)| [u, r])
            .collect();
        rows.push([total_ultimate, proj.total_reserve]);
        Ok(rows)
    })
}

/// `RK.CASE_OUTSTANDING(paid, incurred)` -> `[ultimate, reserve, ibnr]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_case_outstanding(
    paid: *const Xloper12,
    incurred: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers both arguments as borrowed XLOPER12 values (type Q).
        let (paid_tri, inc_tri) = unsafe { (excel::triangle(paid)?, excel::triangle(incurred)?) };
        let opts = CaseOutstandingOptions {
            paid_policy: paid_tri.monotonicity(),
            ..CaseOutstandingOptions::default()
        };
        let proj = project_from_paid_incurred(
            &paid_tri.staircase_view().map_err(|_| XLERR_NUM)?,
            &inc_tri.staircase_view().map_err(|_| XLERR_NUM)?,
            &opts,
        )
        .map_err(|_| XLERR_NUM)?;
        let total_ultimate: f64 = proj.ultimate.iter().sum();
        let mut rows: Vec<_> = proj
            .ultimate
            .into_iter()
            .zip(proj.reserve)
            .zip(proj.ibnr)
            .map(|((u, r), ibnr)| [u, r, ibnr])
            .collect();
        rows.push([total_ultimate, proj.total_reserve, proj.total_ibnr]);
        Ok(rows)
    })
}

/// `RK.SEPARATION(triangle, exposures, [method])` ->
/// `[ultimate, reserve, delay_proportion, calendar_index]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_separation(
    triangle: *const Xloper12,
    exposures: *const Xloper12,
    method: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, method_name) =
            unsafe { (excel::triangle(triangle)?, excel::opt_string(method)?) };
        // SAFETY: `exposures` is a borrowed XLOPER12 array live for this call.
        let exp = unsafe { excel::vector(exposures, tri.n_origins())? };
        let sep_method = match method_name.as_deref().unwrap_or("geometric") {
            "geometric" | "geo" => SeparationMethod::Geometric,
            "arithmetic" | "arith" => SeparationMethod::Arithmetic,
            _ => return Err(XLERR_VALUE),
        };
        let res = separation::analyze(
            &tri.staircase_view().map_err(|_| XLERR_NUM)?,
            &exp,
            sep_method,
            &InflationProjection::HistoricalGeometricMean,
        )
        .map_err(|_| XLERR_NUM)?;
        let total_ultimate: f64 = res.ultimate.iter().sum();
        let sum_delay: f64 = res.delay_proportions.iter().sum();
        let last_cal = res.calendar_indices.last().copied().unwrap_or(0.0);
        let mut rows: Vec<_> = res
            .ultimate
            .into_iter()
            .zip(res.reserve)
            .zip(res.delay_proportions)
            .zip(res.calendar_indices)
            .map(|(((u, r), dp), ci)| [u, r, dp, ci])
            .collect();
        rows.push([total_ultimate, res.total_reserve, sum_delay, last_cal]);
        Ok(rows)
    })
}

/// `RK.MURPHY(triangle, [delta], [include_intercept], [tail])` -> `[ultimate, reserve, se]` + total.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_murphy(
    triangle: *const Xloper12,
    delta: *const Xloper12,
    include_intercept: *const Xloper12,
    tail_arg: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, delta_opt, intercept, tail) = unsafe {
            (
                excel::triangle(triangle)?,
                excel::opt_f64(delta)?,
                excel::opt_bool(include_intercept, false)?,
                excel::tail_factor(tail_arg)?,
            )
        };
        let opts = MurphyOptions {
            variance_power: delta_opt.unwrap_or(1.0),
            include_intercept: intercept,
            tail,
            policy: tri.monotonicity(),
        };
        let res = tri.murphy_with(opts).map_err(|_| XLERR_NUM)?;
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

/// `RK.CREDIBILITY_CL(triangle, prior_ldfs, tau_sq, [tail])` -> `[ultimate, reserve, se]` + total.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_credibility_cl(
    triangle: *const Xloper12,
    prior_ldfs: *const Xloper12,
    tau_sq: *const Xloper12,
    tail_arg: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (tri, tail) = unsafe { (excel::triangle(triangle)?, excel::tail_factor(tail_arg)?) };
        let n_links = tri.n_origins().saturating_sub(1);
        // SAFETY: `prior_ldfs` and `tau_sq` are borrowed XLOPER12 arrays live for this call.
        let (prior_ldf, tau) = unsafe {
            (
                excel::vector(prior_ldfs, n_links)?,
                excel::vector(tau_sq, n_links)?,
            )
        };
        let prior = CredibilityClPrior {
            prior_ldf,
            tau_sq: tau,
            sigma_sq_override: None,
            tail,
            policy: tri.monotonicity(),
        };
        let res = credibility_cl::analyze(&tri.staircase_view().map_err(|_| XLERR_NUM)?, &prior)
            .map_err(|_| XLERR_NUM)?;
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

/// `RK.ULAE(paid_ulae, paid_loss, case_reserves, ibnr, [opening_weight])` ->
/// `[selected_ratio, reserve_base, ulae_reserve]`.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_ulae(
    paid_ulae: *const Xloper12,
    paid_loss: *const Xloper12,
    case_reserves: *const Xloper12,
    ibnr: *const Xloper12,
    opening_weight: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (u_vec, p_vec, case_res, ibnr_val, w_open) = unsafe {
            (
                excel::vector_any(paid_ulae)?,
                excel::vector_any(paid_loss)?,
                excel::required_f64(case_reserves)?,
                excel::required_f64(ibnr)?,
                excel::opt_f64(opening_weight)?,
            )
        };
        let opts = UlaeOptions {
            opening_weight: w_open.unwrap_or(0.5),
            ..UlaeOptions::default()
        };
        let res =
            ulae_paid_to_paid(&u_vec, &p_vec, case_res, ibnr_val, opts).map_err(|_| XLERR_NUM)?;
        Ok(vec![[res.selected_ratio, res.reserve_base, res.reserve]])
    })
}

/// `RK.ALAE_RATIO(paid_loss, paid_alae, ultimate_loss, [tail])` ->
/// `[ultimate_ratio, ultimate_alae, alae_reserve]` + total row.
#[unsafe(no_mangle)]
pub(crate) unsafe extern "system" fn rk_xll_alae_ratio(
    paid_loss: *const Xloper12,
    paid_alae: *const Xloper12,
    ultimate_loss: *const Xloper12,
    tail_arg: *const Xloper12,
) -> *mut Xloper12 {
    run_udf(|| {
        // SAFETY: Excel registers all arguments as borrowed XLOPER12 values (type Q).
        let (loss_tri, alae_tri, tail) = unsafe {
            (
                excel::triangle(paid_loss)?,
                excel::triangle(paid_alae)?,
                excel::tail_factor(tail_arg)?,
            )
        };
        // SAFETY: `ultimate_loss` is a borrowed XLOPER12 array live for this call.
        let ult_loss = unsafe { excel::vector(ultimate_loss, loss_tri.n_origins())? };
        let res = alae_ratio_triangle(
            &loss_tri.staircase_view().map_err(|_| XLERR_NUM)?,
            &alae_tri.staircase_view().map_err(|_| XLERR_NUM)?,
            &ult_loss,
            tail,
            AlaeRatioWeighting::LossWeighted,
        )
        .map_err(|_| XLERR_NUM)?;
        let total_ult_alae: f64 = res.ultimate_alae.iter().sum();
        let total_ult_loss: f64 = ult_loss.iter().sum();
        let total_ratio = if total_ult_loss > 0.0 {
            total_ult_alae / total_ult_loss
        } else {
            0.0
        };
        let mut rows: Vec<_> = res
            .ultimate_ratios
            .into_iter()
            .zip(res.ultimate_alae)
            .zip(res.reserves)
            .map(|((ratio, ult), r)| [ratio, ult, r])
            .collect();
        rows.push([total_ratio, total_ult_alae, res.total_reserve]);
        Ok(rows)
    })
}
