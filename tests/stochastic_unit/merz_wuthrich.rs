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

#[test]
fn mw2008_published_cdr_figures() {
    // Merz & Wüthrich (2008), "Modelling the claims development result for
    // solvency purposes", CAS E-Forum, Table 3 (9x9 paid triangle shipped as
    // `datasets::mw2008`): CDR MSEP^{1/2} by accident year and in total, and
    // Mack's ultimate MSEP^{1/2}.
    let tri = reserving_kernels::datasets::mw2008();
    let mw = analyze(&tri.view()).expect("mw2008");
    let published = [
        0.0, 566.0, 1_487.0, 3_923.0, 9_723.0, 28_443.0, 20_954.0, 28_119.0, 53_321.0,
    ];
    for (i, (&got, &want)) in mw.cdr_standard_error.iter().zip(&published).enumerate() {
        assert!((got - want).abs() <= 0.5, "origin {i}: {got} vs {want}");
    }
    assert!((mw.total_cdr_standard_error - 81_080.5).abs() <= 0.1);
    assert!((mw.total_ultimate_standard_error - 108_401.4).abs() <= 0.1);
    // Origin 1 has a single future link: its CDR equals its Mack ultimate SE.
    assert!((mw.cdr_standard_error[1] - mw.ultimate_standard_error[1]).abs() < 1e-9);
}

#[test]
fn undersized_triangle_is_rejected_by_mack_validation() {
    let tri = Triangle::try_from_upper_rows(&[&[100.0, 150.0], &[110.0]]).unwrap();
    assert!(matches!(
        analyze(&tri.view()),
        Err(ReservingError::InvalidParameter(_))
    ));
    assert!(matches!(
        runoff_decomposition(&tri.view(), MonotonicityPolicy::Strict),
        Err(ReservingError::InvalidParameter(_))
    ));
}
