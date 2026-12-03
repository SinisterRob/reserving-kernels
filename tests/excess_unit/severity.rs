use reserving_kernels::excess::severity::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;

#[test]
fn computes_paid_and_ultimate_severity() {
    let paid = paid_severity(&[100.0, 120.0], &[10.0, 12.0]).expect("paid severity");
    let ultimate = ultimate_severity(&[150.0, 180.0], &[10.0, 12.0]).expect("ultimate severity");

    assert_eq!(paid, vec![10.0, 10.0]);
    assert_eq!(ultimate, vec![15.0, 15.0]);
}

#[test]
fn computes_frequency_severity_ultimate() {
    let loss =
        frequency_severity_ultimate(&[10.0, 12.0], &[15.0, 20.0]).expect("frequency severity");
    assert_eq!(loss, vec![150.0, 240.0]);
}

#[test]
fn parametric_lev_matches_numerical_survival_integral() {
    let dists = [
        SeverityDistribution::lognormal_from_mean_cv(100_000.0, 1.5).unwrap(),
        SeverityDistribution::Pareto {
            alpha: 2.5,
            theta: 150_000.0,
        },
        SeverityDistribution::Pareto {
            alpha: 1.0,
            theta: 100_000.0,
        },
        SeverityDistribution::SingleParameterPareto {
            alpha: 2.0,
            theta: 50_000.0,
        },
        SeverityDistribution::Exponential { mean: 100_000.0 },
        SeverityDistribution::MixedExponential {
            weights: vec![0.7, 0.3],
            means: vec![40_000.0, 240_000.0],
        },
        SeverityDistribution::GeneralizedPareto {
            xi: 0.35,
            beta: 80_000.0,
        },
    ];

    // Lee (1988) identity: E[X ∧ L] = ∫_0^L S(x) dx.
    let limit = 250_000.0;
    let steps = 5_000usize;
    let dx = limit / steps as f64;
    for dist in &dists {
        let exact = dist.limited_expected_value(limit).expect("lev");
        let mut trap = 0.0;
        for i in 0..steps {
            let x_mid = (i as f64 + 0.5) * dx;
            trap += dist.survival(x_mid) * dx;
        }
        assert!(
            (exact - trap).abs() / exact < 5e-4,
            "dist={dist:?} exact={exact} numerical={trap}"
        );
    }
}

#[test]
fn lognormal_lev_is_accurate_when_the_mean_overflows() {
    // mu = 700, sigma = 0.5 -> exp(mu + sigma^2/2) overflows f64; at L = e^700
    // (z = 0): LEV / L = e^{0.125} * Phi(-0.5) + 0.5 = 0.84962...
    let dist = SeverityDistribution::Lognormal {
        mu: 700.0,
        sigma: 0.5,
    };
    let limit = 700.0_f64.exp();
    let lev = dist.lev(limit).unwrap();
    let expected = 0.125_f64.exp() * 0.308_537_538_725_986_9 + 0.5;
    assert!(
        (lev / limit - expected).abs() < 1e-9,
        "LEV/L = {}, expected {expected}",
        lev / limit
    );
}
