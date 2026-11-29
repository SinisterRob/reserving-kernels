#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::onlevel::*;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
}

#[test]
fn chains_rate_changes() {
    let factor = rate_change_chain(&[0.10, 0.05]).expect("factor");
    assert!(close(factor, 1.155));
}

#[test]
fn onlevels_premium_originwise() {
    let adjusted = onlevel_premium(&[100.0, 200.0], &[1.1, 0.9]).expect("premium");
    assert!(close(adjusted[0], 110.0));
    assert!(close(adjusted[1], 180.0));
}

#[test]
fn parallelogram_factor_matches_exact_weighted_regime_levels() {
    // Regimes: L0 = 1.0 (weight 0.25), L1 = 1.10 (weight 0.50), L2 = 1.155 (weight 0.25)
    // Average level = 0.25*1.0 + 0.50*1.10 + 0.25*1.155 = 1.08875
    // On-level factor = 1.155 / 1.08875
    let factor =
        parallelogram_onlevel_factor(&[0.10, 0.05], &[0.25, 0.50, 0.25]).expect("on-level factor");
    assert!(close(factor, 1.155 / 1.08875));
    // No rate changes -> factor == 1.0.
    assert!(close(
        parallelogram_onlevel_factor(&[], &[1.0]).expect("no change"),
        1.0
    ));
}
