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

#[test]
fn excess_severity_preprocessing_and_extended_stochastic_ergonomics() {
    // LayerSpec reinsurance notation + SeverityDistribution shorthands
    let layer = LayerSpec::xs(1_000_000.0, 500_000.0).expect("xs layer");
    assert_eq!(layer.attachment, 500_000.0);
    assert_eq!(layer.limit, 1_000_000.0);
    let gu = LayerSpec::ground_up(250_000.0).expect("ground_up");
    assert_eq!(gu.attachment, 0.0);

    let sev = SeverityDistribution::Lognormal {
        mu: 10.0,
        sigma: 1.2,
    };
    let lev_250k = sev.lev(250_000.0).expect("lev");
    let ilf_1m = sev.ilf(1_000_000.0, 250_000.0).expect("ilf");
    let layer_ev = sev.layer(layer).expect("layer");
    assert!(lev_250k > 0.0);
    assert!(ilf_1m >= 1.0);
    assert!(layer_ev > 0.0);

    // Triangle preprocessing transforms: cap, excess, layer, detrend, retrend
    let tri = sample_square();
    let capped = tri.cap(180.0).expect("cap");
    let excess = tri.excess(180.0).expect("excess");
    assert!((capped.get(0, 3) + excess.get(0, 3) - tri.get(0, 3)).abs() < 1e-12);
    let layered = tri
        .layer(LayerSpec::xs(50.0, 100.0).expect("layer"))
        .expect("tri layer");
    assert!((layered.get(0, 3) - 50.0).abs() < 1e-12);

    let factors = [1.0, 1.05, 1.1025, 1.157625];
    let roundtrip = tri
        .detrend(&factors)
        .expect("detrend")
        .retrend(&factors)
        .expect("retrend");
    assert!((roundtrip.get(2, 1) - tri.get(2, 1)).abs() < 1e-10);

    // Extended stochastic methods + ODP CDR & 1-yr runoff via unified OdpBootstrapBuilder
    let murphy = tri.murphy().expect("murphy");
    let hertig = tri.hertig().expect("hertig");
    let kalman = tri.kalman().expect("kalman");
    let mw = tri.merz_wuthrich().expect("mw");

    let boot_cdr = tri
        .bootstrap_odp()
        .shapland()
        .iterations(200)
        .seed(42)
        .run_cdr()
        .expect("run_cdr");
    assert!(
        boot_cdr
            .total_cdr_distribution()
            .std_dev()
            .expect("se")
            .is_finite()
    );
    assert!(
        boot_cdr
            .next_year_paid_distribution()
            .mean()
            .expect("paid")
            .is_finite()
    );

    let runoff = tri
        .bootstrap_odp()
        .shapland()
        .iterations(200)
        .seed(42)
        .run_one_year_runoff()
        .expect("run_one_year_runoff");
    assert!(
        runoff
            .adverse_development_distribution()
            .tvar(0.95)
            .expect("tvar")
            .is_finite()
    );

    // PortfolioSummary works across deterministic + stochastic ReserveResult models
    let summary = PortfolioSummary::from_results(&[&murphy, &hertig, &kalman, &mw]);
    assert_eq!(summary.n_lines, 4);
    assert!(summary.total_reserve.is_finite());

    // Additional Triangle shorthand methods & consistent Display formatting
    let factors = tri.ldfs(LdfSelectionMethod::VolumeWeighted).expect("ldfs");
    let prem = [250.0, 280.0, 310.0, 340.0];
    let cl = tri.chain_ladder_with(&factors).expect("cl");
    let bf = tri
        .bf(
            &factors,
            APriori::ScalarElr {
                premium: &prem,
                elr: 0.70,
            },
        )
        .expect("bf shorthand");
    let ia = tri.incremental_additive(&prem).expect("ia");
    let mack_bf = tri
        .mack_bf(
            APriori::ScalarElr {
                premium: &prem,
                elr: 0.70,
            },
            &[15.0, 18.0, 20.0, 22.0],
        )
        .expect("mack_bf");
    let bayes = tri.bayesian_odp().expect("bayesian_odp");
    assert!(ia.total_reserve().is_finite());
    assert!(mack_bf.total_reserve().is_finite());
    assert!(bayes.total_reserve.is_finite());

    let paid = tri.clone();
    let incurred =
        triangle![[120, 175, 200, 205], [145, 210, 240], [165, 235], [185],].expect("incurred");
    let pic = paid.paid_incurred_chain(&incurred).expect("pic");
    assert!(pic.total_reserve().is_finite());

    assert!(factors.to_string().starts_with("DevelopmentFactors("));
    assert!(cl.to_string().starts_with("ChainLadder("));
    assert!(bf.to_string().starts_with("BornhuetterFerguson("));
    assert!(summary.to_string().starts_with("PortfolioSummary("));
    assert!(
        tri.diagnostics()
            .summary()
            .to_string()
            .starts_with("DiagnosticsSummary(")
    );
    assert!(
        tri.backtest()
            .run()
            .expect("bt")
            .to_string()
            .starts_with("BacktestReport(")
    );
}

#[test]
fn ragged_to_incremental_preserves_shape_counts_and_policy() {
    let rect = Triangle::from_rows(&[
        &[100.0, 160.0, 195.0, 210.0][..],
        &[120.0, 190.0, 232.0][..],
    ])
    .expect("rect")
    .with_monotonicity(MonotonicityPolicy::Strict);
    let inc = rect.to_incremental();
    assert_eq!(inc.n_origins(), 2);
    assert_eq!(inc.n_devs(), 4);
    assert_eq!(inc.observed_counts(), &[4, 3]);
    assert_eq!(inc.monotonicity(), MonotonicityPolicy::Strict);
    assert_eq!(inc.origin_row(0), &[100.0, 60.0, 35.0, 15.0]);
    assert_eq!(inc.origin_row(1), &[120.0, 70.0, 42.0]);
}

#[test]
fn triangle_benktander_closed_form_large_iterations_and_maturity_validation() {
    let tri = sample_square().with_monotonicity(MonotonicityPolicy::Strict);
    let factors = tri.ldfs(LdfSelectionMethod::VolumeWeighted).expect("ldfs");
    let cl = tri.chain_ladder_with(&factors).expect("cl");
    let apriori = [250.0, 280.0, 310.0, 340.0];

    // Large iteration count must execute in O(1) without wrapping `as i32` and match CL.
    let bk_inf = tri
        .benktander(&factors, APriori::Ultimates(&apriori), usize::MAX)
        .expect("bk_inf");
    for (u_bk, u_cl) in bk_inf.ultimates().iter().zip(cl.ultimates().iter()) {
        assert!((u_bk - u_cl).abs() < 1e-9, "{u_bk} vs {u_cl}");
    }

    // Maturity > 2.0 (cdf < 0.5) must be rejected even under AllowNegativeIncrements.
    let tri_neg = sample_square().with_monotonicity(MonotonicityPolicy::AllowNegativeIncrements);
    let bad_factors = DevelopmentFactors::from_ldfs(vec![0.4, 1.0, 1.0]).expect("factors");
    assert!(matches!(
        tri_neg.benktander(&bad_factors, APriori::Ultimates(&apriori), 2),
        Err(ReservingError::InvalidMaturity { .. })
    ));
}

#[test]
fn mack_bf_respects_triangle_monotonicity_policy() {
    let tri = triangle![[100, 160, 195, 185], [120, 190, 232], [135, 218], [150],]
        .expect("square triangle with a negative increment")
        .with_monotonicity(MonotonicityPolicy::AllowNegativeIncrements);
    let prior = APriori::Ultimates(&[225.0, 250.0, 275.0, 300.0]);
    let prior_se = [15.0, 18.0, 20.0, 22.0];

    let result = tri
        .mack_bf(prior, &prior_se)
        .expect("negative increment allowed");
    assert!(result.total_reserve().is_finite());
    assert!(matches!(
        tri.mack_bf_with(prior, &prior_se, MackBfOptions::default()),
        Err(ReservingError::NonMonotoneCumulative {
            origin: 0,
            dev: 3,
            ..
        })
    ));
    assert!(matches!(
        tri.with_monotonicity(MonotonicityPolicy::Strict)
            .mack_bf(prior, &prior_se),
        Err(ReservingError::NonMonotoneCumulative {
            origin: 0,
            dev: 3,
            ..
        })
    ));
}

#[test]
fn backtest_builder_respects_triangle_monotonicity_policy() {
    let strict_tri = sample_square().with_monotonicity(MonotonicityPolicy::Strict);
    assert!(matches!(
        strict_tri.backtest().tail(0.98).run(),
        Err(ReservingError::InvalidTail { .. })
    ));

    let neg_tri = sample_square().with_monotonicity(MonotonicityPolicy::AllowNegativeIncrements);
    assert!(neg_tri.backtest().tail(0.98).run().is_ok());
}
