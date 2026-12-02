#[allow(unused_imports)]
use reserving_kernels::prelude::*;

#[test]
fn tvar_weights_reproduce_portfolio_and_component_attribution_across_ties() {
    let alpha = 0.625;
    for (line_a, line_b) in [
        ([0.0, 2.0, 0.0, 5.0], [0.0, 0.0, 2.0, 1.0]),
        ([5.0, 0.0, 2.0, 0.0], [1.0, 2.0, 0.0, 0.0]),
    ] {
        let portfolio: Vec<_> = line_a.iter().zip(line_b).map(|(a, b)| a + b).collect();
        let weights = tvar_scenario_weights(&portfolio, alpha).unwrap();
        let apply = |values: &[f64]| values.iter().zip(&weights).map(|(x, w)| x * w).sum::<f64>();
        for (&loss, &weight) in portfolio.iter().zip(&weights) {
            let expected = if loss == 6.0 {
                2.0 / 3.0
            } else if loss == 2.0 {
                1.0 / 6.0
            } else {
                0.0
            };
            assert!((weight - expected).abs() < 1e-14);
        }
        let euler = euler_tvar_allocation(&[&line_a, &line_b], alpha).unwrap();
        assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        assert!((apply(&portfolio) - 14.0 / 3.0).abs() < 1e-14);
        assert!((apply(&portfolio) - tvar_coherent(&portfolio, alpha).unwrap()).abs() < 1e-14);
        assert!((apply(&line_a) - 11.0 / 3.0).abs() < 1e-14);
        assert!((apply(&line_b) - 1.0).abs() < 1e-14);
        assert!((apply(&line_a) - euler.allocated_total[0]).abs() < 1e-14);
        assert!((apply(&line_b) - euler.allocated_total[1]).abs() < 1e-14);
    }
}

#[test]
fn tvar_weights_cover_endpoints_and_reject_invalid_inputs() {
    let losses = [5.0, 2.0, 5.0];
    assert_eq!(tvar_scenario_weights(&losses, 0.0), Ok(vec![1.0 / 3.0; 3]));
    assert_eq!(tvar_scenario_weights(&losses, 1.0), Ok(vec![0.5, 0.0, 0.5]));
    assert_eq!(
        tvar_scenario_weights(&losses, 1.0_f64.next_down()),
        Ok(vec![0.5, 0.0, 0.5])
    );
    assert_eq!(
        tvar_scenario_weights(&[], 0.5),
        Err(ReservingError::ShapeMismatch)
    );
    assert_eq!(
        tvar_scenario_weights(&[f64::INFINITY], 0.5),
        Err(ReservingError::NotFinite)
    );
    assert_eq!(
        tvar_scenario_weights(&losses, 1.1),
        Err(ReservingError::InvalidProbability { value: 1.1 })
    );
}

#[test]
fn euler_tvar_conserves_sum_exactly_with_ties_and_non_integer_tail() {
    // 10 scenarios with boundary ties and non-integer tail at alpha = 0.73.
    let line_a = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 70.0, 90.0, 120.0];
    let line_b = [15.0, 10.0, 25.0, 30.0, 35.0, 40.0, 50.0, 50.0, 60.0, 110.0];
    let line_c = [5.0, 12.0, 18.0, 22.0, 28.0, 30.0, 30.0, 30.0, 40.0, 70.0];

    let res = euler_tvar_allocation(&[&line_a, &line_b, &line_c], 0.73).expect("euler tvar");
    let sum_ac: f64 = res.allocated_total.iter().sum();
    let sum_cap: f64 = res.allocated_capital.iter().sum();

    assert!((sum_ac - res.portfolio_risk_measure).abs() < 1e-12);
    assert!((sum_cap - res.portfolio_risk_capital).abs() < 1e-12);
    assert!(res.diversification_ratio <= 1.0 + 1e-12);
    for i in 0..3 {
        assert!(res.allocated_total[i] <= res.standalone_risk_measures[i] + 1e-12);
    }
}

#[test]
fn myers_read_conserves_surplus_and_assets_exactly() {
    let line_a = [80.0, 90.0, 95.0, 100.0, 105.0, 115.0, 130.0, 180.0];
    let line_b = [40.0, 45.0, 50.0, 52.0, 55.0, 60.0, 70.0, 140.0];
    let assets = 220.0;

    let mr = myers_read_allocation(&[&line_a, &line_b], assets).expect("myers read");
    let sum_surplus: f64 = mr.allocated_surplus.iter().sum();
    let sum_assets: f64 = mr.allocated_assets.iter().sum();

    assert!((sum_surplus - mr.portfolio_surplus).abs() < 1e-12);
    assert!((sum_assets - mr.portfolio_assets).abs() < 1e-12);
    assert!(mr.default_probability > 0.0);
    assert!(mr.default_put_value > 0.0);

    // Round-trip via target default ratio recovers the same allocation.
    let mr2 = myers_read_from_default_ratio(&[&line_a, &line_b], mr.default_value_ratio)
        .expect("from ratio");
    assert!((mr2.portfolio_assets - assets).abs() < 1e-6);
}
