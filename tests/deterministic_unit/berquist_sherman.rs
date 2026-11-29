use reserving_kernels::deterministic::berquist_sherman::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;

const NAN: f64 = f64::NAN;

#[test]
fn case_reserve_adjustment_removes_case_strengthening_bias() {
    // Construct a 5x5 triangle where true severity grows at 5% continuous rate,
    // paid & open counts are stationary, and a 25% case-strengthening jump occurs
    // on the final diagonal (calendar year 4).
    let n = 5usize;
    let r_true = 0.05_f64;
    let base_paid = [100.0, 220.0, 320.0, 380.0, 410.0];
    let base_open = [20.0, 12.0, 6.0, 2.0, 0.0];
    let base_avg_case = [10.0, 11.0, 12.0, 13.0, 0.0];

    let mut paid = vec![NAN; n * n];
    let mut reported = vec![NAN; n * n];
    let mut open = vec![NAN; n * n];
    let mut true_ult = vec![0.0; n];

    for i in 0..n {
        let inflation = (r_true * i as f64).exp();
        true_ult[i] = base_paid[n - 1] * inflation;
        for j in 0..(n - i) {
            let idx = i * n + j;
            let p = base_paid[j] * inflation;
            let o = base_open[j];
            // Case strengthening +25% on latest calendar diagonal (i + j == n - 1).
            let adequacy = if i + j == n - 1 { 1.25 } else { 1.00 };
            let c = o * base_avg_case[j] * inflation * adequacy;
            paid[idx] = p;
            open[idx] = o;
            reported[idx] = p + c;
        }
    }

    let paid_tri = Triangle::try_new(n, n, paid).unwrap();
    let rep_tri = Triangle::try_new(n, n, reported).unwrap();
    let open_tri = Triangle::try_new(n, n, open).unwrap();

    let naive_f = DevelopmentFactorEngine::volume_weighted(&rep_tri.view(), 1.0).unwrap();
    let naive_cl = ChainLadderEngine::project(&rep_tri.view(), &naive_f).unwrap();

    let adj = adjust_case_reserves(
        &rep_tri.view(),
        &paid_tri.view(),
        &open_tri.view(),
        CaseReserveTrend::ExponentialRate(r_true),
        1.0,
        MonotonicityPolicy::AllowNegativeIncrements,
    )
    .expect("case adj");

    // Latest diagonal must be preserved identically.
    for i in 0..n {
        let d = n - 1 - i;
        assert!((adj.adjusted_reported.view().get(i, d) - rep_tri.view().get(i, d)).abs() < 1e-10);
    }

    // True total ultimate; case-strengthening inflates naive CL, whereas BS corrects it.
    let true_total: f64 = true_ult.iter().sum();
    let naive_err = (naive_cl.total_ultimate - true_total).abs();
    let adj_err = (adj.total_ultimate - true_total).abs();
    assert!(
        adj_err < naive_err * 0.25,
        "adj_err={adj_err} naive_err={naive_err}"
    );
}

#[test]
fn paid_disposal_rate_adjustment_corrects_settlement_speedup() {
    // True claim payment curve P(c) = 10 * c + 0.02 * c^2 for closed count c in [0, 100].
    // Historical years closed at [20, 50, 75, 90, 100], while latest calendar diagonal
    // sped up by +10% disposal rate.
    let n = 5usize;
    let base_d = [0.20, 0.50, 0.75, 0.90, 1.00];
    let fast_d = [0.28, 0.60, 0.82, 0.94, 1.00];
    let ult_counts = [100.0, 110.0, 120.0, 130.0, 140.0];

    let mut paid = vec![NAN; n * n];
    let mut closed = vec![NAN; n * n];
    let mut true_ult = vec![0.0; n];

    for i in 0..n {
        let n_i = ult_counts[i];
        true_ult[i] = 10.0 * n_i + 0.02 * n_i * n_i;
        for j in 0..(n - i) {
            let d = if i + j == n - 1 { fast_d[j] } else { base_d[j] };
            let c = n_i * d;
            closed[i * n + j] = c;
            paid[i * n + j] = 10.0 * c + 0.02 * c * c;
        }
    }

    let paid_tri = Triangle::try_new(n, n, paid).unwrap();
    let closed_tri = Triangle::try_new(n, n, closed).unwrap();

    let naive_f = DevelopmentFactorEngine::volume_weighted(&paid_tri.view(), 1.0).unwrap();
    let naive_cl = ChainLadderEngine::project(&paid_tri.view(), &naive_f).unwrap();

    let adj = adjust_paid_disposal_rate(
        &paid_tri.view(),
        &closed_tri.view(),
        &ult_counts,
        None,
        DisposalInterpolation::PiecewiseLinear,
        1.0,
    )
    .expect("paid adj");

    let true_total: f64 = true_ult.iter().sum();
    let naive_err = (naive_cl.total_ultimate - true_total).abs();
    let adj_err = (adj.total_ultimate - true_total).abs();
    assert!(
        adj_err < naive_err * 0.20,
        "adj_err={adj_err} naive_err={naive_err} adj_tot={} true_tot={true_total}",
        adj.total_ultimate
    );
}
