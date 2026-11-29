use reserving_kernels::diagnostics::mack_tests::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

#[test]
fn calendar_test_detects_strong_calendar_year_inflation_shock() {
    // Construct an 8x8 triangle with a strong calendar-year inflation shock
    // on the latest two diagonals (every factor on those diagonals is high).
    let n = 8usize;
    let base_ldfs = [2.0, 1.5, 1.25, 1.15, 1.10, 1.05, 1.02];
    let mut data = vec![f64::NAN; n * n];
    for i in 0..n {
        let mut c = 1000.0 + 50.0 * i as f64;
        data[i * n] = c;
        for j in 1..(n - i) {
            let cal = i + j;
            let shock = if cal >= n - 2 {
                1.25
            } else if cal <= 3 {
                0.90
            } else {
                1.0
            };
            c *= base_ldfs[j - 1] * shock;
            data[i * n + j] = c;
        }
    }
    let tri = Triangle::try_new(n, n, data).unwrap();
    let cal_test = calendar_year_effect_test(&tri.view());
    assert!(cal_test.z_score < -1.96, "z={}", cal_test.z_score);
    assert!(cal_test.lower_tail_p_value < 0.025);
}

#[test]
fn correlation_test_computes_exact_null_variance() {
    let n = 6usize;
    let mut data = vec![f64::NAN; n * n];
    for i in 0..n {
        let mut c = 100.0 * (i + 1) as f64;
        data[i * n] = c;
        for j in 1..(n - i) {
            let jitter = 1.0 + 0.02 * ((i * 3 + j) % 5) as f64;
            c *= (1.4 - 0.05 * j as f64) * jitter;
            data[i * n + j] = c;
        }
    }
    let tri = Triangle::try_new(n, n, data).unwrap();
    let res = adjacent_factor_correlation_test(&tri.view());
    // Total weight for n=6: (n-2)(n-3)/2 = 4*3/2 = 6 -> Var(T) = 1/6.
    assert!((res.null_variance - 1.0 / 6.0).abs() < 1e-12);
    assert!(res.two_sided_p_value >= 0.0 && res.two_sided_p_value <= 1.0);
}
