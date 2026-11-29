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
