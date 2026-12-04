//! Adversarial hardening regression tests (Phase 1 & 2):
//! - `GumbelHac` serde validation and `total_dim` overflow guard
//! - Copula / micro-reserving / lognormal layer sample-count caps
//! - `micro_reserving` non-finite claim timestamp rejection & `exp()` overflow guard
//! - `euler_sd_allocation` extreme-scale invariance (no `inf / inf = NaN`)
//! - `asymmetric_chain_ladder` policy-aware tail validation & overflow guard
//! - `onlevel` & `excess::severity` overflow-to-`NotFinite` guards
//! - WASM C-ABI `rk_mack` and `rk_bf_expected_from_premium` error/overflow guards

use reserving_kernels::ReservingError;
use reserving_kernels::capital::aggregate_loss::{
    FrequencyDistribution, MAX_AGGREGATE_GRID_SIZE, discretize_mean_preserving,
    discretize_rounding, fft_aggregate_loss, panjer_recursion,
};
use reserving_kernels::capital::capital_allocation::euler_sd_allocation;
use reserving_kernels::capital::copulas::{
    GumbelHac, GumbelHacCluster, MAX_COPULA_SAMPLES, clayton_copula_sample, gumbel_copula_sample,
    student_t_copula_sample,
};
use reserving_kernels::capital::correlation::CorrelationType;
use reserving_kernels::deterministic::ldf::LdfSelectionMethod;
use reserving_kernels::excess::excess_layers::{LognormalLayerModel, LognormalLayerSampler};
use reserving_kernels::excess::severity::{
    SeverityDistribution, frequency_severity_ultimate, paid_severity,
};
use reserving_kernels::preprocessing::onlevel::{
    onlevel_premium, parallelogram_onlevel_factor, rate_change_chain,
};
use reserving_kernels::stochastic::bootstrap_odp::MAX_BOOTSTRAP_ITERATIONS;
use reserving_kernels::stochastic::hertig::{self, HertigOptions};
use reserving_kernels::stochastic::micro_reserving::{
    ClaimPayment, ClaimRecord, MicroReservingModel, fit_from_claims, simulate_reserves,
};
use reserving_kernels::subannual::grid::asymmetric_age_grid;
use reserving_kernels::subannual::reserving::asymmetric_chain_ladder;
use reserving_kernels::validate::MonotonicityPolicy;

const SEED: u64 = 42069;

#[test]
fn gumbel_hac_rejects_malformed_json_and_total_dim_overflow() {
    // Malformed JSON claiming total_dim=0 with non-empty clusters or invalid nesting must fail.
    let bad_nesting =
        r#"{"root_theta": 2.0, "clusters": [{"theta": 1.5, "size": 2}], "total_dim": 2}"#;
    assert!(serde_json::from_str::<GumbelHac>(bad_nesting).is_err());

    let bad_empty = r#"{"root_theta": 2.0, "clusters": [], "total_dim": 0}"#;
    assert!(serde_json::from_str::<GumbelHac>(bad_empty).is_err());

    // Valid JSON recomputes total_dim via try_new even if the serialized field was tampered.
    let tampered_dim =
        r#"{"root_theta": 1.5, "clusters": [{"theta": 2.0, "size": 2}], "total_dim": 0}"#;
    let parsed: GumbelHac = serde_json::from_str(tampered_dim).expect("valid clusters");
    assert_eq!(parsed.total_dim(), 2);
    let sample = parsed.sample(4, SEED).expect("sample must not panic");
    assert_eq!(sample.columns.len(), 2);

    // Overflowing cluster sizes must return ShapeMismatch rather than wrapping.
    let overflow = GumbelHac::try_new(
        1.5,
        vec![
            GumbelHacCluster {
                theta: 2.0,
                size: usize::MAX / 2 + 10,
            },
            GumbelHacCluster {
                theta: 2.0,
                size: usize::MAX / 2 + 10,
            },
        ],
    );
    assert_eq!(overflow, Err(ReservingError::ShapeMismatch));
}

#[test]
fn copula_and_layer_samplers_enforce_sample_caps() {
    let eye2 = [1.0, 0.0, 0.0, 1.0];
    assert_eq!(
        student_t_copula_sample(
            &eye2,
            2,
            4.0,
            CorrelationType::LatentGaussian,
            MAX_COPULA_SAMPLES,
            SEED,
        ),
        Err(ReservingError::InvalidIterations),
        "dim * n_samples > MAX_COPULA_SAMPLES must be rejected"
    );
    assert_eq!(
        clayton_copula_sample(2, 1.0, MAX_COPULA_SAMPLES + 1, SEED),
        Err(ReservingError::InvalidIterations)
    );
    assert_eq!(
        gumbel_copula_sample(2, 1.5, usize::MAX, SEED),
        Err(ReservingError::InvalidIterations)
    );

    let hac = GumbelHac::try_new(
        1.5,
        vec![GumbelHacCluster {
            theta: 2.0,
            size: 2,
        }],
    )
    .unwrap();
    assert_eq!(
        hac.sample(MAX_COPULA_SAMPLES, SEED),
        Err(ReservingError::InvalidIterations)
    );

    let model = LognormalLayerModel::try_new(100_000.0, 1.2).unwrap();
    assert_eq!(
        LognormalLayerSampler::try_new(model, MAX_BOOTSTRAP_ITERATIONS + 1, SEED).unwrap_err(),
        ReservingError::InvalidIterations
    );
}

#[test]
fn micro_reserving_rejects_nonfinite_claims_huge_sims_and_exp_overflow() {
    let valid_claim = ClaimRecord {
        claim_id: 1,
        occurrence_time: 0.2,
        report_time: 0.5,
        settlement_time: Some(1.0),
        payments: vec![ClaimPayment {
            time: 1.0,
            amount: 100.0,
        }],
    };
    let nan_report = ClaimRecord {
        claim_id: 2,
        occurrence_time: 0.3,
        report_time: f64::NAN,
        settlement_time: Some(0.9),
        payments: vec![],
    };
    assert_eq!(
        fit_from_claims(&[valid_claim.clone(), nan_report.clone()], 2.0, 2),
        Err(ReservingError::NotFinite)
    );

    let inf_occ = ClaimRecord {
        claim_id: 3,
        occurrence_time: f64::INFINITY,
        report_time: 0.5,
        settlement_time: Some(1.0),
        payments: vec![],
    };
    assert_eq!(
        fit_from_claims(&[valid_claim.clone(), inf_occ], 2.0, 2),
        Err(ReservingError::NotFinite)
    );

    let model = MicroReservingModel {
        occurrence_intensities: vec![1.0, 1.0],
        reporting_delay_rate: 2.0,
        interim_payment_hazard: 0.5,
        settlement_hazard: 1.0,
        interim_severity_mu: 5.0,
        interim_severity_sigma: 0.5,
        settlement_payment_prob: 1.0,
        settlement_severity_mu: 5.0,
        settlement_severity_sigma: 0.5,
    };
    assert_eq!(
        simulate_reserves(&[nan_report], &model, 2.0, 10, SEED).unwrap_err(),
        ReservingError::NotFinite
    );
    assert_eq!(
        simulate_reserves(
            std::slice::from_ref(&valid_claim),
            &model,
            2.0,
            MAX_BOOTSTRAP_ITERATIONS + 1,
            SEED,
        )
        .unwrap_err(),
        ReservingError::InvalidIterations
    );

    // Huge lognormal mu causes exp() overflow; must return NotFinite, never Ok(inf/NaN).
    let open_claim = ClaimRecord {
        claim_id: 4,
        occurrence_time: 0.2,
        report_time: 0.5,
        settlement_time: None,
        payments: vec![],
    };
    let overflow_model = MicroReservingModel {
        settlement_severity_mu: 800.0,
        ..model
    };
    assert_eq!(
        simulate_reserves(&[open_claim], &overflow_model, 2.0, 10, SEED).unwrap_err(),
        ReservingError::NotFinite
    );
}

#[test]
fn euler_sd_allocation_survives_extreme_scales_without_nan() {
    let scale = 1e160;
    let l1 = [1.0 * scale, 2.0 * scale, 3.0 * scale, 5.0 * scale];
    let l2 = [2.0 * scale, 1.0 * scale, 4.0 * scale, 6.0 * scale];
    let res = euler_sd_allocation(&[&l1, &l2], 1.5).expect("scaled SD allocation must succeed");
    assert!(res.portfolio_risk_measure.is_finite());
    assert!(res.allocated_total.iter().all(|v| v.is_finite()));
    let sum_alloc: f64 = res.allocated_total.iter().sum();
    let rel_err = (sum_alloc - res.portfolio_risk_measure).abs() / res.portfolio_risk_measure;
    assert!(
        rel_err < 1e-12,
        "Euler conservation violated: rel_err={rel_err}"
    );
}

#[test]
fn asymmetric_chain_ladder_honors_policy_for_sub_unity_tail() {
    let grid = asymmetric_age_grid(3, 3, 12.0, 12.0, 12.0, None).unwrap();
    let cum = [
        100.0,
        150.0,
        180.0, //
        110.0,
        165.0,
        f64::NAN, //
        120.0,
        f64::NAN,
        f64::NAN,
    ];
    // Strict rejects sub-unity tail; AllowNegativeIncrements accepts it.
    assert!(matches!(
        asymmetric_chain_ladder(
            &cum,
            &grid,
            LdfSelectionMethod::VolumeWeighted,
            0.95,
            MonotonicityPolicy::Strict,
        ),
        Err(ReservingError::InvalidTail { .. })
    ));
    let res = asymmetric_chain_ladder(
        &cum,
        &grid,
        LdfSelectionMethod::VolumeWeighted,
        0.95,
        MonotonicityPolicy::AllowNegativeIncrements,
    )
    .expect("sub-unity tail allowed under AllowNegativeIncrements");
    assert!(res.total_ultimate.is_finite());
    assert!((res.cdfs[2] - 0.95).abs() < 1e-12);
}

#[test]
fn onlevel_and_severity_reject_overflow_to_infinity() {
    assert_eq!(
        onlevel_premium(&[1e200], &[1e200]),
        Err(ReservingError::NotFinite)
    );
    assert_eq!(
        rate_change_chain(&[1e200, 1e200]),
        Err(ReservingError::NotFinite)
    );
    assert_eq!(
        parallelogram_onlevel_factor(&[1e200], &[1.0, 0.0]),
        Ok(1e200)
    );
    assert_eq!(
        parallelogram_onlevel_factor(&[1e200, 1e200], &[1.0, 0.0, 0.0]),
        Err(ReservingError::NotFinite)
    );
    assert_eq!(
        paid_severity(&[1e300], &[1e-20]),
        Err(ReservingError::NotFinite)
    );
    assert_eq!(
        frequency_severity_ultimate(&[1e200], &[1e200]),
        Err(ReservingError::NotFinite)
    );
}

#[test]
fn aggregate_loss_enforces_grid_size_caps_and_prevents_usize_overflow() {
    let freq = FrequencyDistribution::poisson(2.0);
    let pmf = [0.5, 0.5];
    assert!(matches!(
        panjer_recursion(freq, &pmf, 1.0, MAX_AGGREGATE_GRID_SIZE + 1),
        Err(ReservingError::InvalidParameter(_))
    ));
    assert!(matches!(
        fft_aggregate_loss(freq, &pmf, 1.0, MAX_AGGREGATE_GRID_SIZE * 2, None),
        Err(ReservingError::InvalidParameter(_))
    ));

    let sev = SeverityDistribution::exponential(100.0);
    assert!(matches!(
        discretize_rounding(&sev, 1.0, usize::MAX, true),
        Err(ReservingError::InvalidParameter(_))
    ));
    assert!(matches!(
        discretize_mean_preserving(&sev, 1.0, usize::MAX),
        Err(ReservingError::InvalidParameter(_))
    ));
}

#[test]
fn hertig_rejects_overflowing_lognormal_moments() {
    // Huge scale (> 1e154) causes u_i^2 variance overflow; must return NotFinite, never Ok(inf).
    let scale = 1e160;
    let tri = reserving_kernels::Triangle::from_rows(&[
        &[1.0 * scale, 1.5 * scale, 1.8 * scale][..],
        &[1.2 * scale, 2.0 * scale][..],
        &[1.1 * scale][..],
    ])
    .unwrap();
    assert_eq!(
        hertig::analyze(&tri.view(), HertigOptions::default()).unwrap_err(),
        ReservingError::NotFinite
    );
}

#[cfg(feature = "wasm")]
#[test]
fn wasm_mack_and_bf_expected_reject_invalid_and_overflow_cleanly() {
    use reserving_kernels::wasm_exports::{
        rk_bf_expected_from_premium, rk_exp_ptr, rk_ldf_ptr, rk_mack, rk_mack_total_reserve,
        rk_prem_ptr, rk_tri_ptr, rk_tri_stride,
    };

    // 1. Overflow in premium * elr must fail and clear EXP to NaN.
    // SAFETY: Test-local single-threaded access to WASM exchange buffers.
    unsafe {
        *rk_prem_ptr() = 1e300;
        let written = rk_bf_expected_from_premium(1, 1e100);
        assert_eq!(written, 0);
        assert!((*rk_exp_ptr()).is_nan());
    }

    // 2. Triangle with zero-to-positive development must be rejected by rk_mack
    //    and clear all output buffers (LDF, MACK_TOTAL_RESERVE) to NaN.
    let stride = rk_tri_stride() as usize;
    // SAFETY: Test-local single-threaded access to WASM exchange buffers.
    unsafe {
        let tri = rk_tri_ptr();
        // 3x3 triangle with 0 -> 100 in row 0
        *tri = 0.0;
        *tri.add(1) = 100.0;
        *tri.add(2) = 120.0;
        *tri.add(stride) = 50.0;
        *tri.add(stride + 1) = 80.0;
        *tri.add(2 * stride) = 60.0;

        let se = rk_mack(3, 1.0);
        assert!(se.is_nan());
        assert!(rk_mack_total_reserve(3).is_nan());
        assert!((*rk_ldf_ptr()).is_nan());
    }
}

#[test]
fn pass3_serde_invariants_iman_conover_hertig_micro_and_lognormal() {
    use reserving_kernels::capital::dependence::ImanConoverResult;
    use reserving_kernels::excess::excess_layers::LognormalLayerModel;
    use reserving_kernels::stochastic::hertig::HertigResult;

    // 1. ImanConoverResult with bogus huge n_scenarios is rejected on deserialize.
    let bad_ic = r#"{
        "n_scenarios": 18446744073709551615,
        "n_variables": 0,
        "permutations": [],
        "reordered_columns": [],
        "effective_latent_correlation": [],
        "achieved_spearman": [],
        "achieved_pearson": []
    }"#;
    assert!(serde_json::from_str::<ImanConoverResult>(bad_ic).is_err());

    // 2. HertigResult with mismatched vectors returns ShapeMismatch instead of OOB panic.
    let bad_hertig: HertigResult = serde_json::from_str(
        r#"{
        "mu": [], "sigma_sq": [], "n_obs": [],
        "latest": [100.0], "log_mean": [], "log_variance": [],
        "ultimate": [100.0], "reserve": [0.0], "variance": [0.0],
        "standard_error": [0.0], "skewness": [0.0],
        "total_reserve": 0.0, "total_variance": 0.0,
        "total_standard_error": 0.0, "total_cv": 0.0
    }"#,
    )
    .unwrap();
    assert_eq!(
        bad_hertig.origin_reserve_quantile(0, 0.95),
        Err(ReservingError::ShapeMismatch)
    );

    // 3. LognormalLayerModel rejects invalid deserialized parameters (via actuarial-core 0.2.1).
    let bad_ln =
        r#"{"mean": -100.0, "sigma": 0.5, "inv_sigma": 2.0, "log_mean": 0.0, "pdf_scale": 1.0}"#;
    assert!(serde_json::from_str::<LognormalLayerModel>(bad_ln).is_err());

    // 4. MicroReservingModel rejects invalid deserialized hazard rates.
    let bad_micro = r#"{
        "occurrence_intensities": [10.0],
        "reporting_delay_rate": 0.0,
        "interim_payment_hazard": 1.0,
        "settlement_hazard": 0.0,
        "interim_severity_mu": 5.0,
        "interim_severity_sigma": 0.5,
        "settlement_payment_prob": 0.5,
        "settlement_severity_mu": 6.0,
        "settlement_severity_sigma": 0.5
    }"#;
    assert!(serde_json::from_str::<MicroReservingModel>(bad_micro).is_err());
}

#[test]
fn pass3_subannual_interp_and_stub_reject_overflow_and_inf() {
    use reserving_kernels::subannual::{
        interp_linear_cdf, interp_linear_pct_reported, interp_swimon, stub_exposure_scale,
        stub_natural_log, stub_plus12,
    };

    // Extreme CDF ratios overflowing LDF = cdfs[0] / cdfs[1] to Inf must error.
    assert_eq!(
        interp_linear_cdf(&[12.0, 24.0], &[1e200, 1e-200], &[12.0, 24.0]),
        Err(ReservingError::NotFinite)
    );
    assert_eq!(
        interp_linear_pct_reported(&[12.0, 24.0], &[1e300, 1.0], &[1e-20]),
        Err(ReservingError::NotFinite)
    );
    assert_eq!(
        interp_swimon(&[1e-310, 2e-310], &[2.0, 1.5], &[1.5e-310]),
        Err(ReservingError::NotFinite)
    );

    // Stub underflow producing Inf pct_reported / full_year_combined_cdf must error.
    assert_eq!(
        stub_plus12(6.0, 1e-200, 1e200),
        Err(ReservingError::NotFinite)
    );
    assert_eq!(
        stub_natural_log(1e-320, 1.0, 2.0),
        Err(ReservingError::NotFinite)
    );
    assert_eq!(
        stub_exposure_scale(1000.0, 2.0, 1e-300, 1e100),
        Err(ReservingError::NotFinite)
    );
}
