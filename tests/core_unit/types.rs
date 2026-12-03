use reserving_kernels::error::ReservingError;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;

#[test]
fn try_new_rejects_shape_mismatch() {
    assert_eq!(
        Triangle::try_new(2, 2, vec![1.0, 2.0, 3.0]),
        Err(ReservingError::ShapeMismatch)
    );
}

#[test]
fn try_new_accepts_valid_square_triangle() {
    let triangle = Triangle::try_new(2, 2, vec![1.0, 2.0, 3.0, f64::NAN]).expect("triangle");

    assert_eq!(triangle.n_origins(), 2);
    assert_eq!(triangle.n_devs(), 2);
    assert_eq!(triangle, triangle.clone());
    assert_eq!(triangle.view(), triangle.view());
}

#[test]
fn triangle_serde_json_roundtrips_nan_and_validates() {
    let triangle =
        Triangle::try_from_upper_rows(&[&[100.0, 160.0, 195.0], &[120.0, 190.0], &[135.0]])
            .expect("triangle");
    let json = serde_json::to_string(&triangle).expect("serialize");
    let decoded: Triangle = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(triangle, decoded);

    let malformed = r#"{"n_origins":3,"n_devs":3,"data":[1.0]}"#;
    assert!(serde_json::from_str::<Triangle>(malformed).is_err());
}

#[test]
fn ragged_and_rectangular_triangle_serde_origin_row_and_monotonicity() {
    let rect = Triangle::from_rows(&[
        &[100.0, 160.0, 195.0, 210.0][..],
        &[120.0, 190.0, 230.0][..],
    ])
    .expect("rect");
    let json = serde_json::to_string(&rect).expect("serialize rect");
    let decoded: Triangle = serde_json::from_str(&json).expect("deserialize rect");
    assert_eq!(decoded, rect);
    assert_eq!(decoded.observed_counts(), &[4, 3]);
    assert_eq!(decoded.origin_row(0), &[100.0, 160.0, 195.0, 210.0]);
    assert_eq!(decoded.origin_row(1), &[120.0, 190.0, 230.0]);
    assert!(decoded.validate_monotonicity().is_ok());

    // Square ragged triangle with extra observed cell below anti-diagonal.
    let sq_ragged = Triangle::from_rows(&[
        &[100.0, 160.0, 195.0][..],
        &[120.0, 190.0, 180.0][..],
        &[135.0][..],
    ])
    .expect("sq_ragged");
    let sq_json = serde_json::to_string(&sq_ragged).expect("serialize sq_ragged");
    let sq_dec: Triangle = serde_json::from_str(&sq_json).expect("deserialize sq_ragged");
    assert_eq!(sq_dec.observed_counts(), &[3, 3, 1]);
    assert_eq!(sq_dec.origin_row(1), &[120.0, 190.0, 180.0]);
    assert_eq!(
        sq_dec.validate_monotonicity(),
        Err(ReservingError::NonMonotoneCumulative {
            origin: 1,
            dev: 2,
            previous: 190.0,
            value: 180.0,
        })
    );

    // Tall rectangular triangle (n_origins > n_devs) catches non-monotone row past n_devs.
    let tall = Triangle::from_rows(&[&[100.0, 120.0][..], &[110.0, 130.0][..], &[90.0, 80.0][..]])
        .expect("tall");
    assert_eq!(tall.origin_row(2), &[90.0, 80.0]);
    assert_eq!(
        tall.validate_monotonicity(),
        Err(ReservingError::NonMonotoneCumulative {
            origin: 2,
            dev: 1,
            previous: 90.0,
            value: 80.0,
        })
    );
}

#[test]
fn try_new_normalises_unobserved_cells_and_rejects_empty_shapes() {
    #[rustfmt::skip]
    let dirty = vec![
        100.0, 150.0, 170.0,
        110.0, 168.0, -1e300,
        120.0, f64::INFINITY, 5.0,
    ];
    #[rustfmt::skip]
    let clean = vec![
        100.0, 150.0, 170.0,
        110.0, 168.0, f64::NAN,
        120.0, f64::NAN, f64::NAN,
    ];
    let a = Triangle::try_new(3, 3, dirty).expect("unobserved cells are ignored");
    let b = Triangle::try_new(3, 3, clean).expect("clean");
    assert_eq!(a, b);
    assert!(a.get(1, 2).is_nan() && a.get(2, 1).is_nan() && a.get(2, 2).is_nan());
    // Serde round-trip goes through `from_flat` and must accept the output.
    let json = serde_json::to_string(&a).expect("serialize");
    let back: Triangle = serde_json::from_str(&json).expect("round-trip");
    assert_eq!(back, a);
    assert_eq!(back.observed_counts(), a.observed_counts());

    assert!(Triangle::try_new(0, 0, vec![]).is_err());
    assert!(Triangle::try_new(0, 3, vec![]).is_err());
}
