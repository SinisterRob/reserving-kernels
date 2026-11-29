use reserving_kernels::deterministic::chain_ladder::*;
use reserving_kernels::deterministic::ldf::DevelopmentFactorEngine;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

fn tiny_triangle() -> Triangle {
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
fn project_ultimates_kernel_projects_by_latest_dev() {
    let latest = [180.0, 180.0, 140.0];
    let latest_dev = [2, 1, 0];
    let cdfs = [1.8, 1.2, 1.0];
    let mut out = [0.0; 3];

    project_ultimates(&latest, &latest_dev, &cdfs, &mut out).expect("project");

    assert_eq!(out, [180.0, 216.0, 252.0]);
}

#[test]
fn reserves_kernel_subtracts_latest() {
    let latest = [180.0, 180.0, 140.0];
    let ultimates = [180.0, 216.0, 252.0];
    let mut out = [0.0; 3];

    reserves(&latest, &ultimates, &mut out).expect("reserves");

    assert_eq!(out, [0.0, 36.0, 112.0]);
}

#[test]
fn latest_observed_counts_handles_rectangular_schedule() {
    #[rustfmt::skip]
    let cum = [
        100.0, 150.0, 180.0, 198.0,
        120.0, 180.0, f64::NAN, f64::NAN,
        140.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    let observed_counts = [4, 2, 1];
    let mut latest = [0.0; 3];
    let mut latest_dev = [0; 3];

    latest_observed_by_origin_observed_counts(
        &cum,
        3,
        4,
        &observed_counts,
        &mut latest,
        &mut latest_dev,
    )
    .expect("latest");

    assert_eq!(latest, [198.0, 180.0, 140.0]);
    assert_eq!(latest_dev, [3, 1, 0]);
}

#[test]
fn l0_kernels_return_shape_errors_instead_of_panicking() {
    let mut out = [0.0; 2];
    assert_eq!(
        project_ultimates(&[1.0, 2.0], &[0, 5], &[1.0, 1.0], &mut out),
        Err(ReservingError::ShapeMismatch)
    );
    assert_eq!(
        project_ultimates(&[1.0, 2.0, 3.0], &[0, 0, 0], &[1.0], &mut out),
        Err(ReservingError::ShapeMismatch)
    );
    assert_eq!(
        reserves(&[1.0], &[1.0, 2.0], &mut out),
        Err(ReservingError::ShapeMismatch)
    );
    let mut latest = [0.0; 2];
    let mut dev = [0_usize; 2];
    assert_eq!(
        latest_observed_by_origin_observed_counts(&[0.0; 4], 2, 2, &[3, 1], &mut latest, &mut dev),
        Err(ReservingError::ShapeMismatch)
    );
    assert_eq!(
        latest_observed_by_origin(&[0.0; 3], 2, 2, &mut latest, &mut dev),
        Err(ReservingError::ShapeMismatch)
    );
}

#[test]
fn project_unchecked_short_ldfs_yields_nan_not_panic() {
    let tri = tiny_triangle();
    let projected = project_unchecked(&tri.view(), &[1.5], 1.0);
    assert!(projected.ultimates[0].is_nan());
    assert!(projected.ultimates[2].is_finite());
}

#[test]
fn project_with_policy_accepts_sub_unity_tail_only_when_allowed() {
    let tri = tiny_triangle();
    let factors = DevelopmentFactorEngine::volume_weighted_with_policy(
        &tri.view(),
        0.95,
        MonotonicityPolicy::AllowNegativeIncrements,
    )
    .expect("factors");
    assert_eq!(
        ChainLadderEngine::project(&tri.view(), &factors),
        Err(ReservingError::InvalidTail { tail: 0.95 })
    );
    let projected = ChainLadderEngine::project_with_policy(
        &tri.view(),
        &factors,
        MonotonicityPolicy::AllowNegativeIncrements,
    )
    .expect("projection");
    assert!(close(projected.ultimates[0], 180.0 * 0.95));
    assert!(projected.reserves[0] < 0.0);
}

#[test]
fn project_unchecked_matches_engine_on_valid_input() {
    let tri = tiny_triangle();
    let factors = DevelopmentFactorEngine::volume_weighted(&tri.view(), 1.0).expect("factors");

    let unchecked = project_unchecked(&tri.view(), &factors.ldfs, factors.tail);
    let engine = ChainLadderEngine::project(&tri.view(), &factors).expect("engine");

    assert_eq!(unchecked, engine);
}

#[test]
fn chain_ladder_projection_known_triangle() {
    let tri = tiny_triangle();
    let factors = DevelopmentFactorEngine::volume_weighted(&tri.view(), 1.0).expect("factors");

    let projected = ChainLadderEngine::project(&tri.view(), &factors).expect("projection");

    assert_eq!(projected.latest, vec![180.0, 180.0, 140.0]);
    assert_eq!(projected.latest_dev, vec![2, 1, 0]);
    assert!(close(projected.ultimates[0], 180.0));
    assert!(close(projected.ultimates[1], 216.0));
    assert!(close(projected.ultimates[2], 252.0));
    assert!(close(projected.reserves[0], 0.0));
    assert!(close(projected.reserves[1], 36.0));
    assert!(close(projected.reserves[2], 112.0));
    assert!(close(projected.total_latest, 500.0));
    assert!(close(projected.total_ultimate, 648.0));
    assert!(close(projected.total_reserve, 148.0));
}
