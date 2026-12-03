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

fn base_model() -> MicroReservingModel {
    MicroReservingModel {
        occurrence_intensities: vec![50.0, 50.0],
        reporting_delay_rate: 2.0,
        interim_payment_hazard: 0.8,
        settlement_hazard: 1.2,
        interim_severity_mu: 7.0,
        interim_severity_sigma: 0.4,
        settlement_payment_prob: 0.9,
        settlement_severity_mu: 8.0,
        settlement_severity_sigma: 0.5,
    }
}

#[test]
fn reporting_delay_mle_without_interior_maximum_is_an_error() {
    // Every claim reported just before its truncation point: the right-truncated
    // exponential likelihood increases as rho -> 0 (no interior MLE). The fit
    // used to stop silently at the floor rho = 1e-6.
    let claims: Vec<ClaimRecord> = (0..6)
        .map(|k| ClaimRecord {
            claim_id: k,
            occurrence_time: 0.1 * k as f64,
            report_time: 3.9,
            settlement_time: Some(3.95),
            payments: vec![ClaimPayment {
                time: 3.95,
                amount: 100.0,
            }],
        })
        .collect();
    assert!(matches!(
        fit_from_claims(&claims, 4.0, 4),
        Err(ReservingError::InvalidParameter(_))
    ));
}

#[test]
fn extreme_interim_to_settlement_ratio_is_rejected_by_simulators() {
    let mut model = base_model();
    model.interim_payment_hazard = 1.0e7;
    model.settlement_hazard = 1.0;
    let claims = vec![ClaimRecord {
        claim_id: 1,
        occurrence_time: 0.5,
        report_time: 0.6,
        settlement_time: None,
        payments: Vec::new(),
    }];
    assert!(matches!(
        simulate_reserves(&claims, &model, 2.0, 10, 1),
        Err(ReservingError::InvalidParameter(_))
    ));
    assert!(matches!(
        simulate_synthetic_portfolio(&model, 2.0, 1),
        Err(ReservingError::InvalidParameter(_))
    ));
    // A moderate ratio still simulates.
    model.interim_payment_hazard = 2.0;
    assert!(simulate_reserves(&claims, &model, 2.0, 10, 1).is_ok());
}
