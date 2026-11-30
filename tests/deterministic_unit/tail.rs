use reserving_kernels::deterministic::tail::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;

const TAIL_SAMPLE_PAID_LDFS: [f64; 9] = [
    2.026_309_092_4,
    1.559_086_954_1,
    1.320_122_537_1,
    1.184_491_104_5,
    1.107_263_962_6,
    1.074_001_009_1,
    1.046_207_298_4,
    1.032_158_277_7,
    1.023_924_521_2,
];

const RAA_LDFS: [f64; 9] = [
    2.999_359, 1.623_523, 1.270_888, 1.171_675, 1.113_385, 1.041_935, 1.033_264, 1.016_936,
    1.009_217,
];

#[test]
fn bondy_repeats_last_ldf() {
    let fit = bondy(&RAA_LDFS).expect("bondy");
    assert!((fit.tail_factor - 1.009_217).abs() < 1e-9);
}

#[test]
fn generalized_bondy_matches_raa_exponent() {
    let fit = generalized_bondy(&RAA_LDFS, 0, 5).expect("gen bondy");
    assert!((fit.slope - 0.4845).abs() < 0.002, "b={}", fit.slope);
    assert!(
        (fit.tail_factor - 1.0031).abs() < 0.0005,
        "tail={}",
        fit.tail_factor
    );
}

#[test]
fn exponential_and_inverse_power_match_tail_sample() {
    let exp_fit = fit_exponential_decay(&TAIL_SAMPLE_PAID_LDFS, 0, 100).expect("exp");
    let inv_fit = fit_inverse_power(&TAIL_SAMPLE_PAID_LDFS, 0, 100).expect("inv");
    let weibull_fit = fit_weibull(&TAIL_SAMPLE_PAID_LDFS, 0, 100).expect("weibull");

    // Reference values from CAS TFWP / chainladder TailCurve on tail_sample paid.
    assert!(
        (exp_fit.tail_factor - 1.0324).abs() < 0.001,
        "exp tail={}",
        exp_fit.tail_factor
    );
    assert!(
        (inv_fit.tail_factor - 1.3615).abs() < 0.005,
        "inv tail={}",
        inv_fit.tail_factor
    );
    assert!(weibull_fit.tail_factor > 1.0 && weibull_fit.tail_factor < 1.2);
    assert!(exp_fit.r_squared > 0.98);
}

#[test]
fn estimate_mack_tail_spec_returns_positive_variance_for_tail_gt_one() {
    let sigma_sq = [1000.0, 500.0, 250.0, 125.0, 62.5];
    let ldf_se = [0.20, 0.12, 0.07, 0.04, 0.025];
    let spec = estimate_mack_tail_spec(&sigma_sq, &ldf_se, 1.05).expect("spec");
    assert!(spec.tail_sigma_sq > 0.0 && spec.tail_sigma_sq <= 62.5);
    assert!(spec.tail_se > 0.0 && spec.tail_se <= 0.025);

    let fixed = estimate_mack_tail_spec(&sigma_sq, &ldf_se, 1.0).expect("fixed");
    assert_eq!(fixed, MackTailSpec::fixed(1.0));
}

#[test]
fn estimate_mack_tail_spec_rejects_negative_and_non_finite_inputs() {
    let valid = [100.0, 50.0, 25.0];
    assert_eq!(
        estimate_mack_tail_spec(&[100.0, -5.0, 25.0], &valid, 1.05),
        Err(ReservingError::Negative)
    );
    assert_eq!(
        estimate_mack_tail_spec(&valid, &[0.2, f64::NAN, 0.05], 1.05),
        Err(ReservingError::NotFinite)
    );
    assert_eq!(
        estimate_mack_tail_spec(&[100.0, f64::INFINITY, 25.0], &valid, 1.05),
        Err(ReservingError::NotFinite)
    );
    // Zero entries remain valid and are skipped in the log-linear regression.
    let with_zero =
        estimate_mack_tail_spec(&[100.0, 0.0, 25.0], &[0.2, 0.0, 0.05], 1.05).expect("zero ok");
    assert!(with_zero.tail_sigma_sq > 0.0 && with_zero.tail_sigma_sq <= 25.0);
    assert!(with_zero.tail_se > 0.0 && with_zero.tail_se <= 0.05);
}
