#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::{stochastic::mack, types::Triangle};

#[test]
fn diagonal_mcl_matches_univariate_mack_exactly() {
    #[rustfmt::skip]
    let genins = Triangle::try_new(10, 10, vec![
        357848.0, 1124788.0, 1735330.0, 2218270.0, 2745596.0, 3319994.0, 3466336.0, 3606286.0, 3833515.0, 3901463.0,
        352118.0, 1236139.0, 2170033.0, 3353322.0, 3799067.0, 4120063.0, 4647867.0, 4914039.0, 5339085.0, f64::NAN,
        290507.0, 1292306.0, 2218525.0, 3235179.0, 3985995.0, 4132918.0, 4628910.0, 4909315.0, f64::NAN, f64::NAN,
        310608.0, 1418858.0, 2195047.0, 3757447.0, 4029929.0, 4381982.0, 4588268.0, f64::NAN, f64::NAN, f64::NAN,
        443160.0, 1136350.0, 2128333.0, 2897821.0, 3402672.0, 3873311.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN,
        396132.0, 1333217.0, 2180715.0, 2985752.0, 3691712.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN,
        440832.0, 1288463.0, 2419861.0, 3483130.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN,
        359480.0, 1421128.0, 2864498.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN,
        376686.0, 1363294.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN,
        344014.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN,
    ]).unwrap();
    let m_uni = mack::analyze(&genins.view(), 1.0).expect("mack");
    let m_multi =
        analyze_multivariate_cl(&[genins.view()], &MultivariateClOptions::default()).expect("mcl");
    assert!((m_multi.portfolio_total_reserve - m_uni.total_reserve).abs() < 1e-6);
    assert!(
        (m_multi.portfolio_standard_error - m_uni.total_standard_error).abs() < 1e-6,
        "multi SE={} vs uni SE={}",
        m_multi.portfolio_standard_error,
        m_uni.total_standard_error
    );
}

fn close_rel(a: f64, b: f64, rel_tol: f64) -> bool {
    (a - b).abs() <= rel_tol * (1.0 + b.abs())
}

fn line_a() -> Triangle {
    Triangle::try_from_upper_rows(&[
        &[100.0, 150.0, 180.0, 190.0, 195.0],
        &[0.0, 0.0, 0.0, 0.0],
        &[110.0, 160.0, 200.0],
        &[120.0, 170.0],
        &[130.0],
    ])
    .unwrap()
}

fn line_b() -> Triangle {
    Triangle::try_from_upper_rows(&[
        &[80.0, 130.0, 150.0, 162.0, 166.0],
        &[95.0, 140.0, 171.0, 180.0],
        &[90.0, 150.0, 178.0],
        &[105.0, 160.0],
        &[115.0],
    ])
    .unwrap()
}

#[test]
fn diagonal_mcl_zero_row_matches_mack() {
    // A zero -> zero origin row carries no ratio information: Mack drops it
    // from the σ² degrees of freedom and extrapolates the thinned link. The
    // old MCL counted it (σ² = 0 on link 2) and gave MSE 128.4 vs Mack 1389.1.
    let t = line_a();
    let m = mack::analyze(&t.view(), 1.0).unwrap();
    let r = analyze_multivariate_cl(&[t.view()], &MultivariateClOptions::default()).unwrap();
    assert!(close_rel(r.total_msep_matrix[0], m.total_mse, 1e-12));
    assert!(close_rel(r.total_msep_matrix[0], 1389.1276, 1e-7));
    for k in 0..4 {
        assert!(
            close_rel(r.sigma_matrices[k][0], m.sigma_sq[k], 1e-12),
            "k={k}"
        );
        assert!(close_rel(r.development_matrices[k][0], m.ldf[k], 1e-14));
    }
    assert_eq!(r.fallback_links, Vec::<usize>::new());
}

#[test]
fn diagonal_mcl_rejects_zero_cells_like_mack() {
    let zero_to_positive = Triangle::try_from_upper_rows(&[
        &[0.0, 0.0, 80.0, 90.0, 95.0],
        &[100.0, 150.0, 180.0, 190.0],
        &[110.0, 160.0, 200.0],
        &[120.0, 170.0],
        &[130.0],
    ])
    .unwrap();
    let zero_column = Triangle::try_from_upper_rows(&[
        &[0.0, 0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0],
        &[0.0, 0.0],
        &[7.0],
    ])
    .unwrap();
    for t in [zero_to_positive, zero_column] {
        let mack_err = mack::analyze(&t.view(), 1.0).unwrap_err();
        for model in [
            MultivariateModel::DiagonalMcl,
            MultivariateModel::GeneralGmcl,
        ] {
            let opts = MultivariateClOptions {
                model,
                policy: MonotonicityPolicy::AllowNegativeIncrements,
            };
            let err = analyze_multivariate_cl(&[t.view(), t.view()], &opts).unwrap_err();
            assert_eq!(err, mack_err, "{model:?}");
        }
    }
}

#[test]
fn two_line_mcl_with_zero_row_keeps_marginals_and_cauchy_schwarz() {
    let (a, b) = (line_a(), line_b());
    let r =
        analyze_multivariate_cl(&[a.view(), b.view()], &MultivariateClOptions::default()).unwrap();
    let ma = mack::analyze(&a.view(), 1.0).unwrap();
    let mb = mack::analyze(&b.view(), 1.0).unwrap();
    assert!(close_rel(
        r.line_standard_errors[0],
        ma.total_standard_error,
        1e-12
    ));
    assert!(close_rel(
        r.line_standard_errors[1],
        mb.total_standard_error,
        1e-12
    ));
    for sig in &r.sigma_matrices {
        assert!(sig[1].abs() <= (sig[0] * sig[3]).sqrt() * (1.0 + 1e-12));
        assert_eq!(sig[1], sig[2]);
    }
    // Link 2 has only one origin positive in both lines (Braun needs two):
    // its covariance carries link 1's correlation instead of dropping to 0.
    let rho = |s: &Vec<f64>| s[1] / (s[0] * s[3]).sqrt();
    assert!(r.sigma_matrices[2][1] != 0.0);
    assert!(close_rel(
        rho(&r.sigma_matrices[2]),
        rho(&r.sigma_matrices[1]),
        1e-12
    ));
    assert!(r.portfolio_standard_error.is_finite());
}
