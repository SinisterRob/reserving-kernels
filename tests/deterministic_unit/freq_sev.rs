#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

#[test]
fn golden_adler_kline_friedland_method_2() {
    const NAN: f64 = f64::NAN;
    let closed = Triangle::try_new(
        3,
        3,
        vec![50.0, 80.0, 100.0, 55.0, 88.0, NAN, 60.0, NAN, NAN],
    )
    .unwrap();
    let inc_paid = Triangle::try_new(
        3,
        3,
        vec![
            50_000.0, 60_000.0, 50_000.0, 57_750.0, 69_300.0, NAN, 66_150.0, NAN, NAN,
        ],
    )
    .unwrap();
    let ults = [100.0, 110.0, 120.0];
    let opts = AdlerKlineOptions {
        severity_trend: 0.05,
        ..AdlerKlineOptions::default()
    };

    let res =
        adler_kline_reserve(&closed.view(), &inc_paid.view(), &ults, opts).expect("Adler-Kline");

    assert!((res.selected_disposal_rates[0] - 0.50).abs() < 1e-12);
    assert!((res.selected_disposal_rates[1] - 0.80).abs() < 1e-12);
    assert!((res.selected_disposal_rates[2] - 1.00).abs() < 1e-12);

    assert!((res.selected_trended_severities[0] - 1102.50).abs() < 1e-9);
    assert!((res.selected_trended_severities[1] - 2205.00).abs() < 1e-9);
    assert!((res.selected_trended_severities[2] - 2756.25).abs() < 1e-9);

    assert!(res.reserves[0].abs() < 1e-9);
    assert!((res.reserves[1] - 57_750.0).abs() < 1e-6);
    assert!((res.reserves[2] - 145_530.0).abs() < 1e-6);
    assert!((res.total_reserve - 203_280.0).abs() < 1e-6);
}

#[test]
fn wright_operational_time_recovers_exact_synthetic_hoerl_severity() {
    // Exact synthetic triangle generated from Wright's Gamma log-link model
    // with varying settlement speeds across origins.
    let n = 5usize;
    let b0 = 6.5;
    let b1 = 0.8;
    let b2 = 0.3;
    let delta = 0.04;
    let ults = [200.0, 220.0, 240.0, 260.0, 280.0];
    let base_disp = [0.25, 0.55, 0.78, 0.92, 1.0];

    let mut closed_data = vec![f64::NAN; n * n];
    let mut inc_paid_data = vec![f64::NAN; n * n];

    for i in 0..n {
        // Slight settlement speedup in newer accident years.
        let speed = 1.0 + 0.03 * i as f64;
        let mut prev_t = 0.0;
        for j in 0..(n - i) {
            let t = (base_disp[j] * speed).min(1.0);
            let t = t.max(prev_t + 1e-4).min(1.0);
            closed_data[i * n + j] = ults[i] * t;
            let c_inc = ults[i] * (t - prev_t);
            let tau_mid = f64::midpoint(prev_t, t);
            let sev = (b0 + b1 * tau_mid + b2 * tau_mid.ln() + delta * (i + j) as f64).exp();
            inc_paid_data[i * n + j] = c_inc * sev;
            prev_t = t;
        }
    }
    let closed = Triangle::try_new(n, n, closed_data).unwrap();
    let inc_paid = Triangle::try_new(n, n, inc_paid_data).unwrap();

    let res = wright_operational_time_reserve(
        &closed.view(),
        &inc_paid.view(),
        &ults,
        WrightOperationalTimeOptions::default(),
    )
    .expect("Wright operational time");

    assert!(res.converged);
    assert!((res.beta_0 - b0).abs() < 1e-6, "b0={}", res.beta_0);
    assert!((res.beta_1 - b1).abs() < 1e-6, "b1={}", res.beta_1);
    assert!((res.beta_2 - b2).abs() < 1e-6, "b2={}", res.beta_2);
    assert!(
        (res.calendar_inflation - delta).abs() < 1e-6,
        "delta={}",
        res.calendar_inflation
    );
    assert!(res.total_reserve > 0.0);
}
