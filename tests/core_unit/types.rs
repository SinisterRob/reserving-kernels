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
