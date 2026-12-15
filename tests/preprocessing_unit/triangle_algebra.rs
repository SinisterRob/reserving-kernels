#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::triangle_algebra::*;

#[test]
fn row_cumulative_to_incremental() {
    let cum = [100.0, 150.0, 170.0, 175.0];
    let mut out = [0.0; 4];

    cumulative_to_incremental_row(&cum, &mut out).expect("row");

    assert_eq!(out, [100.0, 50.0, 20.0, 5.0]);
}

#[test]
fn row_incremental_to_cumulative() {
    let incr = [100.0, 50.0, 20.0, 5.0];
    let mut out = [0.0; 4];

    incremental_to_cumulative_row(&incr, &mut out).expect("row");

    assert_eq!(out, [100.0, 150.0, 170.0, 175.0]);
}

#[test]
fn flat_round_trip() {
    let cum = [100.0, 150.0, 170.0, 120.0, 180.0, 0.0];
    let mut incr = [0.0; 6];
    let mut round_trip = [0.0; 6];

    cumulative_to_incremental_flat(&cum, 2, 3, &mut incr).expect("flat");
    incremental_to_cumulative_flat(&incr, 2, 3, &mut round_trip).expect("flat");

    assert_eq!(round_trip, cum);
}

#[test]
fn right_triangle_observed_geometry() {
    assert!(is_observed_right_triangle(0, 4, 5, 5));
    assert!(is_observed_right_triangle(4, 0, 5, 5));
    assert!(!is_observed_right_triangle(1, 4, 5, 5));
    assert!(!is_observed_right_triangle(4, 1, 5, 5));
    assert!(!is_observed_right_triangle(2, 0, 2, 5));
    assert!(!is_observed_right_triangle(1, usize::MAX, 5, 5));
}

#[test]
fn latest_observed_right_triangle() {
    let values = [
        100.0, 150.0, 170.0, 175.0, 110.0, 165.0, 190.0, 0.0, 120.0, 180.0, 0.0, 0.0, 130.0, 0.0,
        0.0, 0.0,
    ];
    let mut latest_value = [0.0; 4];
    let mut latest_dev = [0; 4];

    latest_observed_by_origin(&values, 4, 4, &mut latest_value, &mut latest_dev).expect("latest");

    assert_eq!(latest_value, [175.0, 190.0, 180.0, 130.0]);
    assert_eq!(latest_dev, [3, 2, 1, 0]);
}

#[test]
fn shape_mismatches_return_errors_instead_of_panicking() {
    let mut out = [0.0; 3];
    assert_eq!(
        cumulative_to_incremental_row(&[1.0, 2.0], &mut out),
        Err(ReservingError::ShapeMismatch)
    );
    assert_eq!(
        incremental_to_cumulative_row(&[1.0, 2.0], &mut out),
        Err(ReservingError::ShapeMismatch)
    );
    let mut flat = [0.0; 5];
    assert_eq!(
        cumulative_to_incremental_flat(&[0.0; 6], 2, 3, &mut flat),
        Err(ReservingError::ShapeMismatch)
    );
    assert_eq!(
        incremental_to_cumulative_flat(&[0.0; 6], 3, 3, &mut [0.0; 6]),
        Err(ReservingError::ShapeMismatch)
    );
    let mut latest = [0.0; 2];
    let mut dev = [0_usize; 3];
    assert_eq!(
        latest_observed_by_origin(&[0.0; 9], 3, 3, &mut latest, &mut dev),
        Err(ReservingError::ShapeMismatch)
    );
}
