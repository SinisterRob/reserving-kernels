use reserving_kernels::deterministic::ldf::LdfSelectionMethod;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::subannual::grid::asymmetric_age_grid;

#[test]
fn asymmetric_cl_recovers_exact_synthetic_pattern() {
    // 4 annual origins × 6 semiannual devs, valued at full year 4 (48m) -> counts = [6, 6, 4, 2].
    let grid = asymmetric_age_grid(4, 6, 12.0, 6.0, 6.0, None).unwrap();
    assert_eq!(grid.observed_counts, vec![6, 6, 4, 2]);
    let true_ldfs = [1.5, 1.3, 1.15, 1.08, 1.03];
    let base_first = [100.0, 120.0, 140.0, 160.0];
    let mut cum = vec![f64::NAN; 4 * 6];
    for i in 0..4 {
        let mut val = base_first[i];
        for j in 0..grid.observed_counts[i] {
            if j > 0 {
                val *= true_ldfs[j - 1];
            }
            cum[i * 6 + j] = val;
        }
    }

    let res = asymmetric_chain_ladder(
        &cum,
        &grid,
        LdfSelectionMethod::VolumeWeighted,
        1.0,
        MonotonicityPolicy::Strict,
    )
    .unwrap();
    for (got, expected) in res.ldfs.iter().zip(true_ldfs.iter()) {
        assert!((got - expected).abs() < 1e-12);
    }
    assert!(res.total_ibnr > 0.0);
}

#[test]
fn interim_bf_and_cape_cod_pro_rate_stub_row() {
    let latest = [1000.0, 800.0, 300.0];
    let cdfs = [1.0, 1.25, 2.0];
    let full_exp = [1000.0, 1000.0, 1000.0];
    let fracs = [1.0, 1.0, 0.5];

    let bf = interim_bf(&latest, &cdfs, &full_exp, &fracs).unwrap();
    // Origin 2: earned expected = 500, pct unreported = 0.5 -> IBNR = 250, Ult = 550.
    assert!((bf.earned_expected_ultimate[2] - 500.0).abs() < 1e-12);
    assert!((bf.ibnr[2] - 250.0).abs() < 1e-12);
    assert!((bf.ultimates[2] - 550.0).abs() < 1e-12);

    let cc = interim_cape_cod(&latest, &cdfs, &full_exp, &fracs).unwrap();
    // Used-up premiums: 1000/1 + 1000/1.25 + 500/2 = 1000 + 800 + 250 = 2050.
    // ELR = 2100 / 2050.
    assert!((cc.elr - (2100.0 / 2050.0)).abs() < 1e-12);
    assert!((cc.ibnr[2] - 500.0 * cc.elr * 0.5).abs() < 1e-12);
}
