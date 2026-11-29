#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::count_development::*;

fn reported_triangle() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        100.0, 140.0, 150.0, 155.0,
        110.0, 145.0, 153.0, f64::NAN,
        120.0, 150.0, f64::NAN, f64::NAN,
        130.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(4, 4, data).unwrap()
}

fn closed_triangle() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        80.0, 120.0, 140.0, 150.0,
        90.0, 125.0, 142.0, f64::NAN,
        100.0, 130.0, f64::NAN, f64::NAN,
        110.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(4, 4, data).unwrap()
}

#[test]
fn builds_open_count_triangle() {
    let open =
        open_count_triangle(&reported_triangle().view(), &closed_triangle().view()).expect("open");
    assert_eq!(open.data()[0], 20.0);
    assert_eq!(open.data()[1], 20.0);
}

#[test]
fn count_projection_returns_ultimate_and_ibnr() {
    let reported = reported_triangle();
    let factors = reported_count_ldf(&reported.view(), 1.0).expect("factors");
    let ultimate = ultimate_claim_count(&reported.view(), &factors).expect("ultimate");
    let ibnr = ibnr_claim_count(&reported.view(), &factors).expect("ibnr");

    assert_eq!(ultimate.len(), 4);
    assert_eq!(ibnr.len(), 4);
    assert!(ultimate[3] >= reported.data()[12]);
    assert!(ibnr[0] >= 0.0);
}
