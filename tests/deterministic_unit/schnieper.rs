use reserving_kernels::Triangle;
use reserving_kernels::deterministic::schnieper::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::mack;

#[test]
fn exact_ibnr_plus_ibner_equals_total_reserve() {
    let new_claims = Triangle::try_from_upper_rows(&[
        &[100.0, 30.0, 10.0, 3.0],
        &[110.0, 35.0, 12.0],
        &[120.0, 38.0],
        &[130.0],
    ])
    .unwrap();
    // Signed development on prior known claims (can include releases).
    let dev_data = vec![
        0.0,
        15.0,
        -5.0,
        -2.0,
        0.0,
        18.0,
        -6.0,
        f64::NAN,
        0.0,
        20.0,
        f64::NAN,
        f64::NAN,
        0.0,
        f64::NAN,
        f64::NAN,
        f64::NAN,
    ];
    let known_dev = TriangleView {
        n_origins: 4,
        n_devs: 4,
        data: &dev_data,
    };
    let exposures = [1000.0, 1100.0, 1200.0, 1300.0];

    let res = analyze(&new_claims.view(), &known_dev, &exposures).unwrap();

    for i in 0..4 {
        let expected_res = res.ultimate[i] - res.latest_incurred[i];
        assert!(((res.ibnr_reserve[i] + res.ibner_reserve[i]) - expected_res).abs() < 1e-10);
    }
    assert!(((res.total_ibnr + res.total_ibner) - res.total_reserve).abs() < 1e-10);
    assert!(res.total_ibnr > 0.0);
    assert!(res.total_standard_error > 0.0);
}

#[test]
fn zero_new_claims_after_age_0_reduces_identically_to_mack() {
    let cum = Triangle::try_from_upper_rows(&[
        &[100.0, 165.0, 200.0, 212.0, 218.0],
        &[120.0, 190.0, 238.0, 250.0],
        &[135.0, 222.0, 268.0],
        &[150.0, 240.0],
        &[160.0],
    ])
    .unwrap();
    let n = 5;
    let mut n_data = vec![f64::NAN; n * n];
    let mut d_data = vec![f64::NAN; n * n];
    for i in 0..n {
        n_data[i * n] = cum.get(i, 0);
        d_data[i * n] = 0.0;
        for j in 1..(n - i) {
            n_data[i * n + j] = 0.0;
            d_data[i * n + j] = cum.get(i, j) - cum.get(i, j - 1);
        }
    }
    let n_tri = Triangle::try_new(n, n, n_data).unwrap();
    let d_tri = Triangle::try_new(n, n, d_data).unwrap();
    let exposures = [100.0; 5];

    let m = mack::analyze(&cum.view(), 1.0).unwrap();
    let sc = analyze(&n_tri.view(), &d_tri.view(), &exposures).unwrap();

    assert!(sc.total_ibnr.abs() < 1e-12);
    assert!((sc.total_reserve - m.total_reserve).abs() < 1e-10);
    assert!((sc.total_standard_error - m.total_standard_error).abs() < 1e-9);
}
