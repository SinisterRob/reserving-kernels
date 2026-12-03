#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::exhibit::*;
use reserving_kernels::types::Triangle;

fn sample_triangle() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        1000.0, 1500.0, 1700.0, 1800.0,
        1200.0, 1800.0, 2000.0, f64::NAN,
        1500.0, 2100.0, f64::NAN, f64::NAN,
        1800.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(4, 4, data).unwrap()
}

#[test]
fn bundle_contains_core_exhibits() {
    let triangle = sample_triangle();
    let premium = [4000.0, 4500.0, 5000.0, 5500.0];
    let expected = [2500.0, 2750.0, 3000.0, 3250.0];

    let bundle = build_exhibit_bundle(&triangle.view(), Some(&premium), Some(&expected), 1.0)
        .expect("bundle");

    assert!(bundle.validation.ok);
    assert_eq!(bundle.triangle.cells.len(), 16);
    assert_eq!(bundle.incremental_triangle.cells.len(), 16);
    assert_eq!(bundle.factors.rows.len(), 3);
    assert_eq!(bundle.projections.rows.len(), 4);
    assert!(bundle.projections.totals.chain_ladder_reserve.is_some());
    assert!(bundle.projections.totals.bf_reserve.is_some());
    assert!(bundle.projections.totals.cape_cod_reserve.is_some());
    assert!(bundle.mack.is_some());
    assert!(bundle.brosius.is_some());
}

#[test]
fn bundle_allows_optional_bf_and_cape_cod_inputs() {
    let triangle = sample_triangle();

    let bundle = build_exhibit_bundle(&triangle.view(), None, None, 1.0).expect("bundle");

    assert!(
        bundle
            .projections
            .rows
            .iter()
            .all(|row| row.bf_reserve.is_none())
    );
    assert!(
        bundle
            .projections
            .rows
            .iter()
            .all(|row| row.cape_cod_reserve.is_none())
    );
    assert_eq!(bundle.validation.warnings.len(), 2);
}

#[test]
fn triangle_exhibit_honours_allow_negative_increments_policy() {
    // Incurred-style triangle with a downward development (case release).
    let tri = Triangle::from_rows(&[
        &[1000.0, 1500.0, 1450.0, 1460.0][..],
        &[1200.0, 1800.0, 1750.0][..],
        &[1500.0, 2100.0][..],
        &[1800.0][..],
    ])
    .unwrap();
    let strict = tri.clone().with_monotonicity(MonotonicityPolicy::Strict);
    assert!(strict.exhibit(None, None, 1.0).is_err());
    let lenient = tri.with_monotonicity(MonotonicityPolicy::AllowNegativeIncrements);
    assert!(lenient.chain_ladder().is_ok());
    let bundle = lenient
        .exhibit(None, None, 1.0)
        .expect("policy-aware exhibit");
    assert_eq!(bundle.projections.rows.len(), 4);
    // Optional sections either succeed or are reported, never silently dropped.
    assert_eq!(
        bundle.validation.ok,
        bundle.mack.is_some() && bundle.brosius.is_some()
    );
    assert_eq!(bundle.validation.ok, bundle.validation.errors.is_empty());
}
