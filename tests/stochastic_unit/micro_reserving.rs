#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::micro_reserving::*;

#[test]
fn synthetic_event_log_parameter_recovery_and_reserve_unbiasedness() {
    let true_model = MicroReservingModel {
        occurrence_intensities: vec![250.0, 250.0, 250.0, 250.0, 250.0],
        reporting_delay_rate: 2.0,
        interim_payment_hazard: 0.8,
        settlement_hazard: 1.2,
        interim_severity_mu: 7.0,
        interim_severity_sigma: 0.4,
        settlement_payment_prob: 0.9,
        settlement_severity_mu: 8.0,
        settlement_severity_sigma: 0.5,
    };
    let tau = 5.0;
    let (claims, true_rbns, true_ibnr) =
        simulate_synthetic_portfolio(&true_model, tau, 12345).unwrap();

    let fitted = fit_from_claims(&claims, tau, 5).unwrap();
    assert!((fitted.reporting_delay_rate - true_model.reporting_delay_rate).abs() < 0.35);
    assert!((fitted.settlement_hazard - true_model.settlement_hazard).abs() < 0.20);
    assert!((fitted.interim_payment_hazard - true_model.interim_payment_hazard).abs() < 0.20);

    let sim = simulate_reserves(&claims, &fitted, tau, 2_000, 99).unwrap();
    let true_total = true_rbns + true_ibnr;
    assert!(
        (sim.mean_total - true_total).abs() / true_total < 0.15,
        "sim.mean_total={} vs true_total={}",
        sim.mean_total,
        true_total
    );
    // Quantiles must be monotonically non-decreasing.
    for w in sim.total_quantiles.windows(2) {
        assert!(w[0] <= w[1]);
    }
}
