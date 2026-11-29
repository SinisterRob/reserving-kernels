use reserving_kernels::deterministic::ldf::DevelopmentFactorEngine;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

#[test]
fn cape_cod_elr_and_used_premium_conservation() {
    let tri = Triangle::try_from_upper_rows(&[
        &[100.0, 160.0, 195.0, 205.0],
        &[120.0, 190.0, 232.0],
        &[135.0, 218.0],
        &[150.0],
    ])
    .expect("triangle");
    let prem = [300.0, 340.0, 380.0, 420.0];
    let factors = DevelopmentFactorEngine::volume_weighted(&tri.view(), 1.0).expect("factors");
    let proj = CapeCodEngine::project(&tri.view(), &factors, &prem).expect("cape cod");

    assert!((proj.elr - proj.total_latest / proj.total_used_premium).abs() < 1e-12);
    assert!(proj.bf_projection.total_reserve > 0.0);
    for (i, (&p, &eu)) in prem.iter().zip(proj.expected_ultimate.iter()).enumerate() {
        assert!((eu - p * proj.elr).abs() < 1e-10, "origin {i}");
    }
}

#[test]
fn cape_cod_rejects_non_positive_premium() {
    let tri = Triangle::try_from_upper_rows(&[&[100.0, 160.0, 195.0], &[120.0, 190.0], &[135.0]])
        .expect("triangle");
    let factors = DevelopmentFactorEngine::volume_weighted(&tri.view(), 1.0).expect("factors");
    assert_eq!(
        CapeCodEngine::project(&tri.view(), &factors, &[300.0, 0.0, 380.0]),
        Err(ReservingError::NonPositive("premium"))
    );
}
