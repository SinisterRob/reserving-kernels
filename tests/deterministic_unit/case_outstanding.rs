#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

#[test]
fn exact_multiplicative_paid_and_case_recovery() {
    // Construct exact paid & case triangles with constant r_p = 0.5, r_c = 0.4.
    let n = 4;
    let mut paid = vec![f64::NAN; n * n];
    let mut case = vec![f64::NAN; n * n];
    for i in 0..n {
        let mut p = 100.0 * (1.0 + 0.1 * i as f64);
        let mut c = 200.0 * (1.0 + 0.1 * i as f64);
        for j in 0..(n - i) {
            if j > 0 {
                p += 0.5 * c;
                c *= 0.4;
            }
            paid[i * n + j] = p;
            case[i * n + j] = c;
        }
    }
    let pt = Triangle::try_new(n, n, paid).unwrap();
    let ct = Triangle::try_new(n, n, case).unwrap();
    let res = project_case_outstanding(&pt.view(), &ct.view(), &CaseOutstandingOptions::default())
        .expect("case outstanding");
    for &rp in &res.paid_to_case_ratios {
        assert!((rp - 0.5).abs() < 1e-12, "rp={rp}");
    }
    for &rc in &res.case_to_case_ratios {
        assert!((rc - 0.4).abs() < 1e-12, "rc={rc}");
    }
    assert!(res.total_reserve > 0.0);
}
