use reserving_kernels::diagnostics::case_reserve_diagnostics::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;

fn paid_triangle() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        1000.0, 1500.0, 1700.0, 1800.0,
        1200.0, 1800.0, 2000.0, f64::NAN,
        1500.0, 2100.0, f64::NAN, f64::NAN,
        1800.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(4, 4, data).unwrap()
}

fn incurred_triangle() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        1200.0, 1650.0, 1785.0, 1840.0,
        1400.0, 1950.0, 2120.0, f64::NAN,
        1700.0, 2280.0, f64::NAN, f64::NAN,
        2000.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(4, 4, data).unwrap()
}

#[test]
fn builds_case_reserve_ratio_and_decay_pattern() {
    let ratio = case_reserve_ratio_triangle(&paid_triangle().view(), &incurred_triangle().view())
        .expect("ratio");
    let decay =
        case_decay_pattern(&paid_triangle().view(), &incurred_triangle().view()).expect("decay");

    assert!(ratio.data()[0].is_finite());
    assert_eq!(decay.len(), 4);
    assert!(decay[0].is_finite());
}

#[test]
fn diagnosis_returns_latest_signals() {
    let diagnostics =
        diagnose(&paid_triangle().view(), &incurred_triangle().view()).expect("diagnostics");
    assert_eq!(diagnostics.latest_case_reserve.len(), 4);
    assert_eq!(diagnostics.latest_case_reserve_ratio.len(), 4);
    assert_eq!(diagnostics.case_decay_pattern.len(), 4);
}
