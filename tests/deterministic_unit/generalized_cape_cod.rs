use reserving_kernels::deterministic::cape_cod::CapeCodEngine;
use reserving_kernels::deterministic::chain_ladder::ChainLadderEngine;
use reserving_kernels::deterministic::generalized_cape_cod::*;
use reserving_kernels::deterministic::ldf::DevelopmentFactorEngine;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

const NAN: f64 = f64::NAN;

fn sample_triangle() -> (Triangle, Vec<f64>) {
    #[rustfmt::skip]
    let data = vec![
        100.0, 160.0, 200.0, 210.0,
        120.0, 190.0, 245.0,   NAN,
        150.0, 245.0,   NAN,   NAN,
        200.0,   NAN,   NAN,   NAN,
    ];
    (
        Triangle::try_new(4, 4, data).unwrap(),
        vec![300.0, 320.0, 350.0, 400.0],
    )
}

#[test]
fn decay_one_matches_standard_cape_cod_exactly() {
    let (tri, prem) = sample_triangle();
    let factors = DevelopmentFactorEngine::volume_weighted(&tri.view(), 1.0).unwrap();
    let cc = CapeCodEngine::project(&tri.view(), &factors, &prem).unwrap();
    let gcc = GeneralizedCapeCodEngine::project(&tri.view(), &factors, &prem, 1.0).unwrap();

    for i in 0..4 {
        assert!((gcc.elr_by_origin[i] - cc.elr).abs() < 1e-12);
        assert!((gcc.bf_projection.reserves[i] - cc.bf_projection.reserves[i]).abs() < 1e-10);
    }
}

#[test]
fn decay_near_zero_converges_to_chain_ladder() {
    let (tri, prem) = sample_triangle();
    let factors = DevelopmentFactorEngine::volume_weighted(&tri.view(), 1.0).unwrap();
    let cl = ChainLadderEngine::project(&tri.view(), &factors).unwrap();
    let gcc = GeneralizedCapeCodEngine::project(&tri.view(), &factors, &prem, 1e-12).unwrap();

    for i in 0..4 {
        assert!(
            (gcc.bf_projection.reserves[i] - cl.reserves[i]).abs() < 1e-6,
            "origin {i}: gcc={} cl={}",
            gcc.bf_projection.reserves[i],
            cl.reserves[i]
        );
    }
}

#[test]
fn rejects_invalid_decay() {
    let (tri, prem) = sample_triangle();
    let factors = DevelopmentFactorEngine::volume_weighted(&tri.view(), 1.0).unwrap();
    assert!(GeneralizedCapeCodEngine::project(&tri.view(), &factors, &prem, 0.0).is_err());
    assert!(GeneralizedCapeCodEngine::project(&tri.view(), &factors, &prem, 1.1).is_err());
}
