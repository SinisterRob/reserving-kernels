#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::mack;
use reserving_kernels::stochastic::mack_bf::*;
use reserving_kernels::types::Triangle;

const NAN: f64 = f64::NAN;

#[test]
fn analytical_component_identities_hold_exactly() {
    let latest = [1000.0, 850.0, 600.0, 300.0];
    let prior = [1000.0, 1020.0, 1050.0, 1100.0];
    let prior_se = [50.0, 60.0, 70.0, 80.0];
    let z = [0.30, 0.60, 0.85, 1.00];
    let z_se = [0.04, 0.03, 0.015, 0.0];
    let s_sq = [40.0, 25.0, 12.0, 4.0];

    let indep =
        analyze_from_components(&latest, &prior, &prior_se, &z, &z_se, &s_sq, 0.0).expect("indep");
    let corr =
        analyze_from_components(&latest, &prior, &prior_se, &z, &z_se, &s_sq, 1.0).expect("corr");

    // Origin 0 is fully developed (z_3 = 1, s(z_3) = 0) -> zero reserve & zero SE.
    assert_eq!(indep.reserves[0], 0.0);
    assert_eq!(indep.standard_error[0], 0.0);

    // Per-origin variance decomposition identity.
    for i in 0..4 {
        let sum_parts = indep.process_variance[i]
            + indep.prior_variance[i]
            + indep.pattern_variance[i]
            + indep.interaction_variance[i];
        assert!((indep.msep[i] - sum_parts).abs() < 1e-10);
    }

    // Positively correlated priors strictly increase aggregate SE while
    // leaving single-origin SEs unchanged.
    for i in 0..4 {
        assert!((indep.standard_error[i] - corr.standard_error[i]).abs() < 1e-12);
    }
    assert!(corr.total_standard_error > indep.total_standard_error);
    assert!(indep.total_covariance > 0.0);
}

#[test]
fn bf_msep_dominates_chain_ladder_on_noisy_youngest_origin() {
    // Construct a noisy 5x5 triangle where origin 4 has an unusually volatile first cell.
    #[rustfmt::skip]
    let data = vec![
        100.0, 220.0, 310.0, 360.0, 380.0,
        150.0, 250.0, 340.0, 390.0,   NAN,
         70.0, 210.0, 300.0,   NAN,   NAN,
        130.0, 260.0,   NAN,   NAN,   NAN,
        180.0,   NAN,   NAN,   NAN,   NAN,
    ];
    let tri = Triangle::try_new(5, 5, data).unwrap();
    let prior = [380.0, 395.0, 390.0, 405.0, 410.0];
    let prior_se = [20.0; 5]; // 5% a priori CoV

    let m_cl = mack::analyze(&tri.view(), 1.0).unwrap();
    let m_bf =
        analyze_from_triangle(&tri.view(), &prior, &prior_se, MackBfOptions::default()).unwrap();

    assert!(
        m_bf.standard_error[4] < m_cl.standard_error[4],
        "BF SE={} should be < CL SE={}",
        m_bf.standard_error[4],
        m_cl.standard_error[4]
    );
}
