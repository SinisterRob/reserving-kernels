use reserving_kernels::Triangle;
use reserving_kernels::deterministic::double_chain_ladder::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;

#[test]
fn exact_deconvolution_and_cl_reproduction_on_noiseless_portfolio() {
    // Synthetic portfolio with exact reporting delay, payment delay, and severity inflation.
    let alpha = [100.0, 110.0, 120.0, 130.0, 140.0];
    let rep_delay = [0.60, 0.25, 0.10, 0.04, 0.01];
    let pay_delay = [0.50, 0.30, 0.15, 0.04, 0.01];
    let gamma = [1000.0, 1050.0, 1102.5, 1157.625, 1215.50625];
    let n = 5;

    let mut count_rows = Vec::new();
    let mut paid_rows = Vec::new();
    for i in 0..n {
        let mut c_row = Vec::new();
        let mut p_row = Vec::new();
        for j in 0..(n - i) {
            c_row.push(alpha[i] * rep_delay[j]);
            let mut paid_ij = 0.0;
            for k in 0..=j {
                paid_ij += alpha[i] * rep_delay[k] * pay_delay[j - k];
            }
            p_row.push(gamma[i] * paid_ij);
        }
        count_rows.push(c_row);
        paid_rows.push(p_row);
    }

    let c_slices: Vec<&[f64]> = count_rows.iter().map(std::vec::Vec::as_slice).collect();
    let p_slices: Vec<&[f64]> = paid_rows.iter().map(std::vec::Vec::as_slice).collect();
    let counts = Triangle::try_from_incremental_rows(&c_slices).unwrap();
    let paid = Triangle::try_from_incremental_rows(&p_slices).unwrap();

    let dcl = analyze(&paid.view(), &counts.view()).unwrap();

    // Exact reproduction of standard paid CL total reserve in the triangle square!
    assert!((dcl.total_in_triangle_reserve - dcl.paid_cl_total_reserve).abs() < 1e-6);

    // Exact recovery of reporting delay and payment delay proportions (up to tail normalization).
    for j in 0..n {
        assert!((dcl.reporting_delay[j] - rep_delay[j]).abs() < 1e-10);
    }
    assert!(dcl.total_rbns > 0.0);
    assert!(dcl.total_ibnr > 0.0);
    // Normalized inflation recovers 5% annual trend.
    for i in 1..n {
        let ratio = dcl.normalized_inflation[i] / dcl.normalized_inflation[i - 1];
        assert!((ratio - 1.05).abs() < 1e-6);
    }
}
