//! Integration tests for the ergonomic core API: `triangle!`, ragged constructors,
//! composable LDFs + `Tail`, `APriori`, `ReserveResult`, zero-arg + builders,
//! `diagnostics()` facade, `backtest()` builder, `ReserveRollForward::between`,
//! `SynchronizedBootstrap`, `ImanConover`, `ReserveDistribution`, `PortfolioSummary`,
//! and `raw::*` hot-path re-exports.

use reserving_kernels::prelude::*;

fn sample_square() -> Triangle {
    triangle![[100, 160, 195, 205], [120, 190, 232], [135, 218], [150],].expect("square triangle")
}

#[test]
fn ragged_constructors_and_monotonicity_policy() {
    let ragged =
        triangle![[100, 160, 195, 205], [120, 190, 232, 244], [135, 218],].expect("ragged");
    assert!(ragged.is_ragged());
    assert_eq!(ragged.observed_counts(), &[4, 4, 2]);
    assert_eq!(
        ragged.monotonicity(),
        MonotonicityPolicy::AllowNegativeIncrements
    );

    let cl = ragged.chain_ladder().expect("ragged cl");
    let mack = ragged.mack().expect("ragged mack");
    let brosius = ragged.brosius().expect("ragged brosius");
    assert_eq!(cl.ultimates.len(), 3);
    assert_eq!(mack.ultimate.len(), 3);
    assert_eq!(brosius.ultimate.len(), 3);

    let inc = Triangle::from_incremental_rows(&[
        &[100.0, 60.0, -10.0][..],
        &[120.0, 70.0][..],
        &[140.0][..],
    ])
    .expect("incremental");
    assert!(inc.mack().is_ok());
    assert!(inc.mack_with().strict().run().is_err());
}

#[test]
fn composable_ldfs_tails_apriori_and_reserve_result() {
    let tri = sample_square();
    let factors = tri
        .ldfs(LdfSelectionMethod::LastNVolumeWeighted { last_n: 3 })
        .expect("ldfs")
        .with_tail(Tail::Fixed(1.02))
        .expect("tail");

    let cl = tri.chain_ladder_with(&factors).expect("cl");
    let prem = [250.0, 280.0, 310.0, 340.0];
    let bf = tri
        .bornhuetter_ferguson(
            &factors,
            APriori::ScalarElr {
                premium: &prem,
                elr: 0.70,
            },
        )
        .expect("bf");
    let bk1 = tri
        .benktander(
            &factors,
            APriori::ScalarElr {
                premium: &prem,
                elr: 0.70,
            },
            1,
        )
        .expect("bk1");
    let cc = tri.cape_cod(&factors, &prem).expect("cc");
    let mack = tri.mack().expect("mack");
    let brosius = tri.brosius().expect("brosius");

    assert!((bf.total_reserve() - bk1.total_reserve()).abs() < 1e-10);
    let results: [&dyn ReserveResult; 6] = [&cl, &bf, &bk1, &cc, &mack, &brosius];
    let portfolio = PortfolioSummary::from_results(&results);
    assert_eq!(portfolio.n_lines, 6);
    assert!(portfolio.total_reserve.is_finite());
}

#[test]
fn stochastic_diagnostics_backtest_rollforward_and_dependence() {
    let tri = sample_square();
    let mack = tri.mack().expect("mack");
    let cdr = tri.merz_wuthrich().expect("cdr");
    assert!(cdr.total_cdr_standard_error <= mack.total_standard_error);

    let boot = tri
        .bootstrap_odp()
        .shapland()
        .iterations(200)
        .seed(42)
        .process(ProcessDistribution::Gamma)
        .run()
        .expect("boot");
    let dist = boot.total_distribution();
    assert!(dist.tvar(0.95).expect("tvar") >= dist.var(0.95).expect("var"));
    assert!(boot.origin_distribution(3).is_some());

    // Diagnostics facade + summary bundle
    let summary = tri.diagnostics().summary();
    assert_eq!(summary.link_ratios.len(), 3);
    assert!(summary.mack_variance.is_some());

    // Backtest builder
    let bt = tri.backtest().holdout_diagonals(1).run().expect("backtest");
    assert_eq!(bt.scores.len(), 8);
    assert!(bt.best_by_mape().is_some());
    assert!(bt.best_by_rmse().is_some());

    // Roll-forward between valuations
    let prior = triangle![[100, 160, 195], [120, 190], [135]].expect("prior");
    let current = triangle![[100, 160, 195, 205], [120, 190, 232], [135, 218]].expect("current");
    let rf = ReserveRollForward::between(
        &prior,
        &prior.chain_ladder().expect("prior cl"),
        &current,
        &current.chain_ladder().expect("current cl"),
    )
    .expect("rf");
    assert_eq!(rf.by_origin.len(), 3);

    // SynchronizedBootstrap + ImanConover + raw re-export
    let gl = triangle![[80, 140, 185, 200], [95, 165, 215], [110, 190], [125],].expect("gl");
    let sync = SynchronizedBootstrap::new(&[&tri, &gl])
        .shapland()
        .iterations(200)
        .seed(7)
        .run()
        .expect("sync");
    assert!(sync.tvar_diversification_benefit(0.95).expect("div") >= -1e-9);

    let b2 = gl
        .bootstrap_odp()
        .iterations(200)
        .seed(13)
        .run()
        .expect("b2");
    let ic = ImanConover::new(&[&boot.simulated_totals, &b2.simulated_totals])
        .equicorrelated(0.5)
        .correlation_type(CorrelationType::SpearmanTarget)
        .seed(17)
        .run()
        .expect("ic");
    assert!(ic.achieved_spearman_at(0, 1) > 0.3);

    let raw_ldfs = reserving_kernels::raw::ldf::volume_weighted(&tri.view());
    assert_eq!(raw_ldfs.len(), 3);
}
