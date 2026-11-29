use reserving_kernels::deterministic::benktander::*;
use reserving_kernels::deterministic::bf::BornhuetterFergusonEngine;
use reserving_kernels::deterministic::chain_ladder::ChainLadderEngine;
use reserving_kernels::deterministic::ldf::DevelopmentFactorEngine;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

fn sample_triangle() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        1000.0, 1500.0, 1700.0, 1800.0,
        1200.0, 1800.0, 2000.0, f64::NAN,
        1500.0, 2100.0, f64::NAN, f64::NAN,
        1800.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(4, 4, data).unwrap()
}

#[test]
fn benktander_interpolates_between_bf_and_chain_ladder() {
    let tri = sample_triangle();
    let factors = DevelopmentFactorEngine::volume_weighted(&tri.view(), 1.0).expect("factors");
    let expected = [2000.0, 2200.0, 2600.0, 3200.0];

    let bf =
        BornhuetterFergusonEngine::project_from_expected_ultimate(&tri.view(), &factors, &expected)
            .expect("bf");
    let cl = ChainLadderEngine::project(&tri.view(), &factors).expect("cl");
    let bk1 = BenktanderEngine::project_from_expected_ultimate(&tri.view(), &factors, &expected, 1)
        .expect("bk1");
    let bk2 = BenktanderEngine::project_from_expected_ultimate(&tri.view(), &factors, &expected, 2)
        .expect("bk2");
    let bk_inf =
        BenktanderEngine::project_from_expected_ultimate(&tri.view(), &factors, &expected, 200)
            .expect("bk200");

    for i in 0..4 {
        assert!((bk1.ultimates[i] - bf.ultimates[i]).abs() < 1e-10);
        assert!((bk_inf.ultimates[i] - cl.ultimates[i]).abs() < 1e-9);
        // m = 2 recursion check: U^{(2)} = latest + (1 - p) * U^{BF}.
        let manual = bk2.latest[i] + (1.0 - bk2.maturity[i]) * bf.ultimates[i];
        assert!((bk2.ultimates[i] - manual).abs() < 1e-10);
    }
}

#[test]
fn mack_optimal_credibility_matches_special_cases() {
    let p = 0.4;
    // Mack (2000, Theorem 3) CL/BF reserve weight c* = p / (p + t):
    // t = 0 -> CL (c* = 1), t = 1 - p -> Benktander (c* = p), large t -> BF (c* -> 0).
    assert!((mack_optimal_credibility(p, 0.0).unwrap() - 1.0).abs() < 1e-12);
    assert!((mack_optimal_credibility(p, 1.0 - p).unwrap() - p).abs() < 1e-12);
    assert!(mack_optimal_credibility(p, 1e12).unwrap() < 1e-11);

    // Equivalent CL / a priori ultimate weight Z* = p + (1 - p) c*:
    // t = 0 -> CL (Z* = 1), t = 1 - p -> Benktander (Z* = p(2 - p)), large t -> BF (Z* -> p).
    assert!((mack_optimal_ultimate_credibility(p, 0.0).unwrap() - 1.0).abs() < 1e-12);
    assert!((mack_optimal_ultimate_credibility(p, 1.0 - p).unwrap() - p * (2.0 - p)).abs() < 1e-12);
    assert!((mack_optimal_ultimate_credibility(p, 1e12).unwrap() - p).abs() < 1e-11);

    // Cross-check CL/BF reserve blend identity:
    // C + c* R_CL + (1 - c*) R_BF == Z* U_CL + (1 - Z*) E.
    let tri = sample_triangle();
    let factors = DevelopmentFactorEngine::volume_weighted(&tri.view(), 1.0).expect("factors");
    let expected = [2000.0, 2200.0, 2600.0, 3200.0];
    let bf =
        BornhuetterFergusonEngine::project_from_expected_ultimate(&tri.view(), &factors, &expected)
            .expect("bf");
    let cl = ChainLadderEngine::project(&tri.view(), &factors).expect("cl");
    let bk2 = BenktanderEngine::project_from_expected_ultimate(&tri.view(), &factors, &expected, 2)
        .expect("bk2");

    for i in 0..4 {
        let pi = bk2.maturity[i];
        let c_bk = mack_optimal_credibility(pi, 1.0 - pi).unwrap();
        let z_bk = mack_optimal_ultimate_credibility(pi, 1.0 - pi).unwrap();
        let res_from_c = c_bk * cl.reserves[i] + (1.0 - c_bk) * bf.reserves[i];
        let ult_from_z = z_bk * cl.ultimates[i] + (1.0 - z_bk) * expected[i];
        assert!((res_from_c - bk2.reserves[i]).abs() < 1e-10);
        assert!((ult_from_z - bk2.ultimates[i]).abs() < 1e-10);
    }
}
