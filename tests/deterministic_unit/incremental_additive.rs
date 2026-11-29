#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

#[test]
fn exact_recovery_with_trend() {
    let n = 5;
    let exposures = vec![1000.0, 1100.0, 1200.0, 1300.0, 1400.0];
    let base_zeta = [0.30, 0.20, 0.10, 0.05, 0.02];
    let trend = 0.05_f64;
    let mut data = vec![f64::NAN; n * n];
    let mut expected_res = 0.0;

    for i in 0..n {
        let tr = (1.0 + trend).powi(i as i32 - (n - 1) as i32);
        let mut cum = 0.0;
        for j in 0..n {
            let y = exposures[i] * base_zeta[j] * tr;
            if i + j < n {
                cum += y;
                data[i * n + j] = cum;
            } else {
                expected_res += y;
            }
        }
    }

    let tri = Triangle::try_new(n, n, data).unwrap();
    let opts = IncrementalAdditiveOptions {
        trend,
        ..Default::default()
    };
    let res = project_incremental_additive(&tri.view(), &exposures, &opts).expect("inc add");
    for (a, b) in res.zeta.iter().zip(base_zeta.iter()) {
        assert!((a - b).abs() < 1e-12, "zeta mismatch: {a} vs {b}");
    }
    assert!(
        (res.total_reserve - expected_res).abs() < 1e-8,
        "reserve={} vs expected={}",
        res.total_reserve,
        expected_res
    );
}
