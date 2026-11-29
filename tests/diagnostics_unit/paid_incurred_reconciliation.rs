use reserving_kernels::diagnostics::paid_incurred_reconciliation::*;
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

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + b.abs())
}

#[test]
fn case_and_ratio_triangles_are_derived_cellwise() {
    let paid = paid_triangle();
    let incurred = incurred_triangle();

    let case = case_triangle(&paid.view(), &incurred.view()).expect("case triangle");
    let ratio =
        paid_to_incurred_ratio_triangle(&paid.view(), &incurred.view()).expect("ratio triangle");

    assert!(close(case.data()[0], 200.0));
    assert!(close(case.data()[1], 150.0));
    assert!(close(ratio.data()[0], 1000.0 / 1200.0));
    assert!(ratio.data()[7].is_nan());
}

#[test]
fn reconcile_volume_weighted_returns_origin_level_signals() {
    let paid = paid_triangle();
    let incurred = incurred_triangle();

    let reconciliation =
        reconcile_volume_weighted(&paid.view(), &incurred.view(), 1.0).expect("reconciliation");

    assert_eq!(reconciliation.paid_latest.len(), 4);
    assert_eq!(reconciliation.incurred_latest.len(), 4);
    assert!(close(
        reconciliation.case_reserve_latest[0],
        reconciliation.incurred_latest[0] - reconciliation.paid_latest[0]
    ));
    assert!(
        reconciliation
            .paid_to_incurred_ratio
            .iter()
            .all(|value| value.is_finite())
    );
    assert_eq!(
        reconciliation.ultimate_gap,
        reconciliation.case_adequacy_signal
    );
}

#[test]
fn reconcile_rejects_shape_mismatch() {
    let paid = paid_triangle();
    let incurred = Triangle::try_new(
        3,
        3,
        vec![1.0, 2.0, 3.0, 2.0, 3.0, f64::NAN, 3.0, f64::NAN, f64::NAN],
    )
    .unwrap();

    assert_eq!(
        reconcile_volume_weighted(&paid.view(), &incurred.view(), 1.0),
        Err(ReservingError::ShapeMismatch)
    );
}
