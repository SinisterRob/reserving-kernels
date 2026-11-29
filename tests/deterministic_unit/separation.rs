use reserving_kernels::Triangle;
use reserving_kernels::deterministic::separation::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;

#[test]
fn exact_recovery_on_synthetic_stepped_inflation_triangle() {
    let true_r = [0.40, 0.30, 0.18, 0.08, 0.04];
    let true_lam = [100.0, 108.0, 120.0, 140.0, 165.0];
    let exposures = [50.0, 55.0, 60.0, 62.0, 70.0];
    let n = 5;

    let mut inc_rows: Vec<Vec<f64>> = Vec::new();
    for i in 0..n {
        let mut row = Vec::new();
        for j in 0..(n - i) {
            row.push(exposures[i] * true_r[j] * true_lam[i + j]);
        }
        inc_rows.push(row);
    }
    let slices: Vec<&[f64]> = inc_rows.iter().map(std::vec::Vec::as_slice).collect();
    let tri = Triangle::try_from_incremental_rows(&slices).unwrap();

    for method in [SeparationMethod::Arithmetic, SeparationMethod::Geometric] {
        let res = analyze(
            &tri.view(),
            &exposures,
            method,
            &InflationProjection::ConstantRate(0.10),
        )
        .unwrap();

        let sum_r: f64 = res.delay_proportions.iter().sum();
        assert!((sum_r - 1.0).abs() < 1e-12);
        for j in 0..n {
            assert!(
                (res.delay_proportions[j] - true_r[j]).abs() < 1e-10,
                "{method:?} r[{j}] mismatch"
            );
            assert!(
                (res.calendar_indices[j] - true_lam[j]).abs() < 1e-9,
                "{method:?} lam[{j}] mismatch"
            );
        }
        assert!(res.total_reserve > 0.0);
    }
}
