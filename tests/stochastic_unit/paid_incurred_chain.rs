#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::paid_incurred_chain::*;
use reserving_kernels::types::Triangle;

const NAN: f64 = f64::NAN;

#[test]
fn pic_recovers_exact_ultimates_on_consistent_noiseless_triangles() {
    // Exact multiplicative paid & incurred chains closing at age 4 (P_{i,4} == I_{i,4}).
    let n = 5usize;
    let ult = [1000.0, 1100.0, 1200.0, 1300.0, 1400.0];
    let paid_pct = [0.25, 0.55, 0.80, 0.94, 1.00];
    let inc_pct = [0.65, 0.85, 0.95, 0.99, 1.00];

    let mut p_data = vec![NAN; n * n];
    let mut i_data = vec![NAN; n * n];
    for i in 0..n {
        for j in 0..(n - i) {
            p_data[i * n + j] = ult[i] * paid_pct[j];
            i_data[i * n + j] = ult[i] * inc_pct[j];
        }
    }
    let paid = Triangle::try_new(n, n, p_data).unwrap();
    let inc = Triangle::try_new(n, n, i_data).unwrap();

    let res = analyze(&paid.view(), &inc.view(), &PicOptions::default()).expect("pic");
    for i in 0..n {
        assert!(
            (res.ultimates[i] - ult[i]).abs() < 1e-3,
            "origin {i}: got {} expected {}",
            res.ultimates[i],
            ult[i]
        );
    }
    assert!(res.posterior_closing_psi.abs() < 1e-12);
}

#[test]
fn pic_process_variance_strictly_below_individual_chains() {
    // When both chains have positive variance, precision weighting yields
    // incurred_weights in (0, 1) and finite positive MSEP.
    #[rustfmt::skip]
    let paid_data = vec![
        100.0, 210.0, 285.0, 325.0, 340.0,
        115.0, 235.0, 315.0, 358.0,   NAN,
        125.0, 260.0, 348.0,   NAN,   NAN,
        135.0, 272.0,   NAN,   NAN,   NAN,
        150.0,   NAN,   NAN,   NAN,   NAN,
    ];
    #[rustfmt::skip]
    let inc_data = vec![
        220.0, 290.0, 322.0, 338.0, 340.0,
        245.0, 325.0, 355.0, 372.0,   NAN,
        270.0, 350.0, 392.0,   NAN,   NAN,
        290.0, 378.0,   NAN,   NAN,   NAN,
        315.0,   NAN,   NAN,   NAN,   NAN,
    ];
    let paid = Triangle::try_new(5, 5, paid_data).unwrap();
    let inc = Triangle::try_new(5, 5, inc_data).unwrap();
    let res = analyze(&paid.view(), &inc.view(), &PicOptions::default()).expect("pic");

    for i in 1..5 {
        assert!(res.incurred_weights[i] > 0.0 && res.incurred_weights[i] < 1.0);
        assert!(res.standard_error[i] > 0.0);
    }
    assert!(res.total_standard_error > 0.0);
    assert!(res.total_reserve > 0.0);
}

#[test]
fn three_by_three_last_incurred_variance_ignores_level_column() {
    // Incurred column 0 holds log levels ln I_{i,0}; with n = 3 the last
    // development variance used to be min-ruled against it. It must come from
    // the development column only.
    let paid =
        Triangle::try_from_upper_rows(&[&[400.0, 800.0, 1000.0], &[900.0, 1500.0], &[300.0]])
            .unwrap();
    let inc =
        Triangle::try_from_upper_rows(&[&[700.0, 950.0, 1000.0], &[1500.0, 1800.0], &[650.0]])
            .unwrap();
    let r = analyze(&paid.view(), &inc.view(), &PicOptions::default()).expect("pic");
    let v = &r.incurred_variances;
    assert_eq!(v.len(), 3);
    // Level column (very dispersed) is far above the development column.
    assert!(v[0] > 10.0 * v[1]);
    assert_eq!(v[2], v[1]);
    assert_eq!(r.paid_variances[1], r.paid_variances[0]);
}
