#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::merz_wuthrich::*;
use reserving_kernels::types::Triangle;

const NAN: f64 = f64::NAN;

fn mini_triangle() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        100.0, 160.0, 200.0, 215.0, 220.0,
        115.0, 178.0, 225.0, 240.0,   NAN,
        130.0, 212.0, 260.0,   NAN,   NAN,
        145.0, 228.0,   NAN,   NAN,   NAN,
        165.0,   NAN,   NAN,   NAN,   NAN,
    ];
    Triangle::try_new(5, 5, data).unwrap()
}

#[test]
fn runoff_sum_equals_mack_ultimate_msep_to_machine_precision() {
    let tri = mini_triangle();
    let mw1 = analyze(&tri.view()).expect("mw");
    let decomp = runoff_decomposition(&tri.view(), MonotonicityPolicy::Strict).expect("decomp");

    // Step 1 of run-off matches standalone 1-year Merz-Wuthrich identically.
    assert!((decomp.step_total_msep[0] - mw1.total_cdr_msep).abs() < 1e-10);
    for i in 0..5 {
        assert!((decomp.step_origin_msep[0][i] - mw1.cdr_msep[i]).abs() < 1e-10);
    }

    // Exact telescoping identity: sum_t msep(CDR_t) == msep_Mack(Ultimate).
    assert!(
        (decomp.cumulative_cdr_msep - decomp.mack_ultimate_msep).abs() / decomp.mack_ultimate_msep
            < 1e-12
    );
    // 1-year emergence factor lies strictly in (0, 1).
    assert!(mw1.total_emergence_ratio > 0.0 && mw1.total_emergence_ratio < 1.0);
}
