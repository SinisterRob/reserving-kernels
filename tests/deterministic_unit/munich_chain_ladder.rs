use reserving_kernels::deterministic::munich_chain_ladder::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

/// Quarg & Mack (2004) / Variance (2008) 7×7 benchmark paid and incurred triangles.
fn quarg_mack_2004_triangles() -> (Triangle, Triangle) {
    const NAN: f64 = f64::NAN;
    #[rustfmt::skip]
    let paid = vec![
        576.0, 1804.0, 1970.0, 2024.0, 2074.0, 2102.0, 2131.0,
        866.0, 1948.0, 2162.0, 2232.0, 2284.0, 2348.0,    NAN,
       1412.0, 3758.0, 4252.0, 4416.0, 4494.0,    NAN,    NAN,
       2286.0, 5292.0, 5724.0, 5850.0,    NAN,    NAN,    NAN,
       1868.0, 3778.0, 4648.0,    NAN,    NAN,    NAN,    NAN,
       1442.0, 4010.0,    NAN,    NAN,    NAN,    NAN,    NAN,
       2044.0,    NAN,    NAN,    NAN,    NAN,    NAN,    NAN,
    ];
    #[rustfmt::skip]
    let incurred = vec![
        978.0, 2104.0, 2134.0, 2144.0, 2174.0, 2182.0, 2174.0,
       1844.0, 2552.0, 2466.0, 2480.0, 2508.0, 2454.0,    NAN,
       2904.0, 4354.0, 4698.0, 4600.0, 4644.0,    NAN,    NAN,
       3502.0, 5958.0, 6070.0, 6142.0,    NAN,    NAN,    NAN,
       2812.0, 4882.0, 4852.0,    NAN,    NAN,    NAN,    NAN,
       2642.0, 4406.0,    NAN,    NAN,    NAN,    NAN,    NAN,
       5022.0,    NAN,    NAN,    NAN,    NAN,    NAN,    NAN,
    ];
    (
        Triangle::try_new(7, 7, paid).unwrap(),
        Triangle::try_new(7, 7, incurred).unwrap(),
    )
}

#[test]
fn munich_chain_ladder_reduces_paid_incurred_gap_on_quarg_mack_2004() {
    let (paid, incurred) = quarg_mack_2004_triangles();
    let mcl = project(&paid.view(), &incurred.view(), 1.0, 1.0).expect("mcl");

    // In Quarg & Mack (2004), both lambda^P and lambda^I are positive on this
    // dataset: high I/P predicts faster subsequent paid development (lambda^P > 0),
    // and high P/I (thin case reserves) predicts upward subsequent incurred
    // development (lambda^I > 0).
    assert!(
        (mcl.lambda_paid - 0.636_021).abs() < 1e-4,
        "lambda_paid={}",
        mcl.lambda_paid
    );
    assert!(
        (mcl.lambda_incurred - 0.436_187).abs() < 1e-4,
        "lambda_incurred={}",
        mcl.lambda_incurred
    );
    // The core property of MCL: dramatically shrinks the paid/incurred ultimate gap,
    // especially on the immature youngest origin year (2300.5 -> 150.8, >90% reduction).
    let trad_youngest_gap =
        (mcl.traditional_paid_ultimates[6] - mcl.traditional_incurred_ultimates[6]).abs();
    let mcl_youngest_gap = (mcl.paid_ultimates[6] - mcl.incurred_ultimates[6]).abs();
    assert!(
        mcl_youngest_gap < trad_youngest_gap * 0.10,
        "youngest gap: munich={mcl_youngest_gap} vs trad={trad_youngest_gap}"
    );
    assert!(
        mcl.munich_total_ultimate_gap() < mcl.traditional_total_ultimate_gap() * 0.45,
        "total gap: munich={} vs traditional={}",
        mcl.munich_total_ultimate_gap(),
        mcl.traditional_total_ultimate_gap()
    );
}

/// Pinned Quarg–Mack (2004) ultimates under the reference default
/// (log-linear σ/τ extrapolation).
///
/// * The crate's λ (0.636 / 0.436) matches the published paper; the
///   chainladder-python 0.9.2 oracle reports 0.618 / 0.406 (an oracle quirk),
///   so ultimates are compared to it within 0.2% rather than exactly.
/// * Oracle (`MunichAdjustment`, `sigma_interpolation="log-linear"`) paid
///   ultimates: 2131.0, 2381.5731, 4613.0512, 6137.8102, 4956.8846,
///   4673.5966, 7571.4087.
#[test]
fn munich_log_linear_default_matches_reference_ultimates() {
    let d = reserving_kernels::datasets::quarg_mack_2004();
    let mcl = project(&d.paid.view(), &d.incurred.view(), 1.0, 1.0).unwrap();
    assert!((mcl.lambda_paid - 0.636_021).abs() < 1e-6);
    assert!((mcl.lambda_incurred - 0.436_187).abs() < 1e-6);

    let pinned_paid = [
        2131.0, 2381.8386, 4609.6235, 6133.6516, 4954.3102, 4671.8878, 7561.2197,
    ];
    let pinned_incurred = [
        2174.0, 2443.3314, 4632.3253, 6180.0192, 4955.0701, 4669.756, 7653.3216,
    ];
    let oracle_paid = [
        2131.0, 2381.5731, 4613.0512, 6137.8102, 4956.8846, 4673.5966, 7571.4087,
    ];
    let oracle_incurred = [
        2174.0, 2443.5787, 4628.4826, 6175.2939, 4948.9264, 4661.698, 7659.3132,
    ];
    for i in 0..7 {
        assert!(
            (mcl.paid_ultimates[i] - pinned_paid[i]).abs() < 1e-3,
            "paid {i}"
        );
        assert!(
            (mcl.incurred_ultimates[i] - pinned_incurred[i]).abs() < 1e-3,
            "inc {i}"
        );
        assert!(((mcl.paid_ultimates[i] - oracle_paid[i]) / oracle_paid[i]).abs() < 2e-3);
        assert!(
            ((mcl.incurred_ultimates[i] - oracle_incurred[i]) / oracle_incurred[i]).abs() < 2e-3
        );
    }

    // The pre-0.7 Mack min-rule remains available and gives the old numbers.
    let legacy = project_with_sigma_extrapolation(
        &d.paid.view(),
        &d.incurred.view(),
        1.0,
        1.0,
        SigmaExtrapolation::MackMinRule,
    )
    .unwrap();
    assert!((legacy.paid_ultimates[6] - 7504.5759).abs() < 1e-3);
    assert_eq!(legacy.sigma_paid[5], legacy.sigma_paid[3]);
}
