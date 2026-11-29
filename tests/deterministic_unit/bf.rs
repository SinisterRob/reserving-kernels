use reserving_kernels::deterministic::bf::*;
use reserving_kernels::deterministic::ldf::DevelopmentFactors;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::apriori::AprioriInput;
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

fn factors() -> DevelopmentFactors {
    DevelopmentFactorEngine::from_selected_ldfs(&[1.5, 1.2], 1.0, MonotonicityPolicy::Strict)
        .unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + b.abs())
}

#[test]
fn expected_ultimate_from_elr_kernel_multiplies_vectors() {
    let premium = [100.0, 200.0, 300.0];
    let elr = [0.6, 0.7, 0.8];
    let mut out = [0.0; 3];

    expected_ultimate_from_elr(&premium, &elr, &mut out).expect("expected");

    assert_eq!(out, [60.0, 140.0, 240.0]);
}

#[test]
fn bf_reserves_kernel_uses_unreported_percentage() {
    let expected = [200.0, 240.0, 300.0];
    let maturity = [1.0, 1.0 / 1.2, 1.0 / 1.8];
    let mut out = [0.0; 3];

    bf_reserves(&expected, &maturity, &mut out).expect("reserves");

    assert!(close(out[0], 0.0));
    assert!(close(out[1], 40.0));
    assert!(close(out[2], 133.33333333333334));
}

#[test]
fn bf_ultimates_kernel_adds_latest_and_reserve() {
    let latest = [180.0, 180.0, 140.0];
    let reserves = [0.0, 40.0, 133.33333333333334];
    let mut out = [0.0; 3];

    bf_ultimates(&latest, &reserves, &mut out).expect("ultimates");

    assert!(close(out[0], 180.0));
    assert!(close(out[1], 220.0));
    assert!(close(out[2], 273.33333333333337));
}

#[test]
fn project_unchecked_matches_engine_on_valid_input() {
    let tri = tiny_triangle();
    let expected = [200.0, 240.0, 300.0];

    let unchecked = project_unchecked(&tri.view(), &factors().ldfs, factors().tail, &expected);
    let engine = BornhuetterFergusonEngine::project_from_expected_ultimate(
        &tri.view(),
        &factors(),
        &expected,
    )
    .expect("engine");

    assert_eq!(unchecked, engine);
}

#[test]
fn bf_projection_known_example() {
    let tri = tiny_triangle();
    let expected = [200.0, 240.0, 300.0];

    let projected = BornhuetterFergusonEngine::project_from_expected_ultimate(
        &tri.view(),
        &factors(),
        &expected,
    )
    .expect("projection");

    assert_eq!(projected.latest, vec![180.0, 180.0, 140.0]);
    assert_eq!(projected.latest_dev, vec![2, 1, 0]);
    assert!(close(projected.maturity[0], 1.0));
    assert!(close(projected.maturity[1], 1.0 / 1.2));
    assert!(close(projected.maturity[2], 1.0 / 1.8));
    assert!(close(projected.reserves[0], 0.0));
    assert!(close(projected.reserves[1], 40.0));
    assert!(close(projected.reserves[2], 133.33333333333334));
    assert!(close(projected.ultimates[0], 180.0));
    assert!(close(projected.ultimates[1], 220.0));
    assert!(close(projected.ultimates[2], 273.33333333333337));
    assert!(close(projected.total_latest, 500.0));
    assert!(close(projected.total_expected_ultimate, 740.0));
    assert!(close(projected.total_reserve, 173.33333333333334));
    assert!(close(projected.total_ultimate, 673.3333333333334));
}

#[test]
fn bf_projection_from_elr_matches_expected_ultimate() {
    let tri = tiny_triangle();
    let premium = [400.0, 300.0, 600.0];
    let elr = [0.5, 0.8, 0.5];

    let projected =
        BornhuetterFergusonEngine::project_from_elr(&tri.view(), &factors(), &premium, &elr)
            .expect("projection");

    assert_eq!(projected.expected_ultimate, vec![200.0, 240.0, 300.0]);
    assert!(close(projected.total_ultimate, 673.3333333333334));
}

#[test]
fn bf_projection_from_scalar_elr_matches_vector_elr() {
    let tri = tiny_triangle();
    let premium = [400.0, 300.0, 600.0];

    let scalar =
        BornhuetterFergusonEngine::project_from_scalar_elr(&tri.view(), &factors(), &premium, 0.5)
            .expect("scalar projection");

    let vector = BornhuetterFergusonEngine::project_from_elr(
        &tri.view(),
        &factors(),
        &premium,
        &[0.5, 0.5, 0.5],
    )
    .expect("vector projection");

    assert_eq!(scalar, vector);
}

#[test]
fn bf_projection_from_apriori_matches_scalar_elr() {
    let tri = tiny_triangle();
    let premium = [400.0, 300.0, 600.0];

    let from_apriori = BornhuetterFergusonEngine::project_from_apriori(
        &tri.view(),
        &factors(),
        &premium,
        AprioriInput::ScalarElr(0.5),
    )
    .expect("apriori projection");

    let scalar =
        BornhuetterFergusonEngine::project_from_scalar_elr(&tri.view(), &factors(), &premium, 0.5)
            .expect("scalar projection");

    assert_eq!(from_apriori, scalar);
}

#[test]
fn bf_rejects_expected_ultimate_length_mismatch() {
    let tri = tiny_triangle();

    assert_eq!(
        BornhuetterFergusonEngine::project_from_expected_ultimate(
            &tri.view(),
            &factors(),
            &[200.0, 240.0],
        ),
        Err(ReservingError::ShapeMismatch)
    );
}

#[test]
fn bf_rejects_negative_premium() {
    let tri = tiny_triangle();

    assert_eq!(
        BornhuetterFergusonEngine::project_from_elr(
            &tri.view(),
            &factors(),
            &[400.0, -300.0, 600.0],
            &[0.5, 0.8, 0.5],
        ),
        Err(ReservingError::Negative)
    );
}

#[test]
fn bf_rejects_negative_elr() {
    let tri = tiny_triangle();

    assert_eq!(
        BornhuetterFergusonEngine::project_from_elr(
            &tri.view(),
            &factors(),
            &[400.0, 300.0, 600.0],
            &[0.5, -0.8, 0.5],
        ),
        Err(ReservingError::Negative)
    );
}

#[test]
fn bf_rejects_non_finite_maturity_from_cdf() {
    let tri = tiny_triangle();
    let mut bad_factors = factors();
    bad_factors.cdfs[1] = f64::NAN;

    assert_eq!(
        BornhuetterFergusonEngine::project_from_expected_ultimate(
            &tri.view(),
            &bad_factors,
            &[200.0, 240.0, 300.0],
        ),
        Err(ReservingError::NotFinite)
    );
}

#[test]
fn bf_rejects_non_cumulative_triangle() {
    #[rustfmt::skip]
    let tri = Triangle::try_new(3, 3, vec![
        100.0, 90.0, 180.0,
        120.0, 180.0, f64::NAN,
        140.0, f64::NAN, f64::NAN,
    ]).unwrap();

    assert_eq!(
        BornhuetterFergusonEngine::project_from_expected_ultimate(
            &tri.view(),
            &factors(),
            &[200.0, 240.0, 300.0],
        ),
        Err(ReservingError::NonMonotoneCumulative {
            origin: 0,
            dev: 1,
            previous: 100.0,
            value: 90.0,
        })
    );
}
