#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::trend::*;

fn triangle_3x3() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        100.0, 150.0, 180.0,
        120.0, 180.0, f64::NAN,
        140.0, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(3, 3, data).unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
}

#[test]
fn applies_loss_trend_by_years() {
    let trended = apply_loss_trend(&[100.0, 200.0], &[1.0, 2.0], 0.05).expect("trend");

    assert!(close(trended[0], 105.0));
    assert!(close(trended[1], 200.0 * 1.05_f64.powi(2)));
}

#[test]
fn detrend_and_retrend_triangle_round_trip() {
    let triangle = triangle_3x3();
    let factors = [1.10, 1.05, 1.00];

    let detrended = detrend_triangle(&triangle.view(), &factors).expect("detrend");
    let retrended = retrend_triangle(&detrended.view(), &factors).expect("retrend");

    for (left, right) in triangle.data().iter().zip(retrended.data().iter()) {
        if left.is_nan() {
            assert!(right.is_nan());
        } else {
            assert!(close(*left, *right));
        }
    }
}

#[test]
fn detrend_divides_and_rejects_zero_factor() {
    let triangle = triangle_3x3();
    let detrended = detrend_triangle(&triangle.view(), &[2.0, 1.0, 4.0]).expect("detrend");
    assert!(close(detrended.data()[0], 50.0));
    assert!(close(detrended.data()[6], 35.0));
    assert!(detrended.data()[8].is_nan());
    assert_eq!(
        retrend_triangle(&triangle.view(), &[1.0, 0.0, 1.0]),
        Err(ReservingError::DivideByZero("trend factor"))
    );
    assert_eq!(
        detrend_triangle(&triangle.view(), &[1.0, 1.0]),
        Err(ReservingError::ShapeMismatch)
    );
}
