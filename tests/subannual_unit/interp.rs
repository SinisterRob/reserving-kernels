#[allow(unused_imports)]
use reserving_kernels::prelude::*;

fn sample_annual() -> ([f64; 5], [f64; 5]) {
    // Annual ages 12..60 months, smooth decelerating pattern.
    let ages = [12.0, 24.0, 36.0, 48.0, 60.0];
    let cdfs = [2.50, 1.45, 1.18, 1.06, 1.00];
    (ages, cdfs)
}

#[test]
fn all_interpolators_preserve_exact_annual_knots() {
    let (ages, cdfs) = sample_annual();
    let targets = [12.0, 18.0, 24.0, 30.0, 36.0, 42.0, 48.0, 54.0, 60.0];
    let methods = [
        SubannualInterpMethod::LinearCdf,
        SubannualInterpMethod::LinearPctReported,
        SubannualInterpMethod::Exponential,
        SubannualInterpMethod::InversePower,
        SubannualInterpMethod::Swimon,
        SubannualInterpMethod::SplicedWeibull,
        SubannualInterpMethod::Ivf12,
    ];
    for method in methods {
        let pat = interpolate_pattern(method, &ages, &cdfs, &targets).expect("interp");
        for (k, &expected) in cdfs.iter().enumerate() {
            let got = pat.cdfs[k * 2];
            assert!(
                (got - expected).abs() < 1e-10,
                "{method:?} knot {k}: got {got}, expected {expected}"
            );
        }
        // Monotonic non-increasing CDFs across all targets.
        for w in pat.cdfs.windows(2) {
            assert!(
                w[0] >= w[1] - 1e-10,
                "{method:?} non-monotone: {} < {}",
                w[0],
                w[1]
            );
        }
    }
}

#[test]
fn linear_cdf_exceeds_linear_pct_reported_between_knots() {
    // Jensen's inequality: 1/p is strictly convex, so linear CDF >= linear % reported.
    let (ages, cdfs) = sample_annual();
    let targets = [18.0, 30.0, 42.0, 54.0];
    let lin_cdf = interp_linear_cdf(&ages, &cdfs, &targets).unwrap();
    let lin_pct = interp_linear_pct_reported(&ages, &cdfs, &targets).unwrap();
    for (a, b) in lin_cdf.cdfs.iter().zip(lin_pct.cdfs.iter()) {
        assert!(
            a > b,
            "expected linear CDF ({a}) > linear pct reported ({b})"
        );
    }
}

#[test]
fn swimon_produces_non_increasing_monthly_emergence() {
    let (ages, cdfs) = sample_annual();
    let targets: Vec<f64> = (1..=60).map(f64::from).collect();
    let pat = interp_swimon(&ages, &cdfs, &targets).unwrap();
    let mut prev_inc = pat.pct_reported[0];
    for k in 1..pat.pct_reported.len() {
        let inc = pat.pct_reported[k] - pat.pct_reported[k - 1];
        assert!(
            inc <= prev_inc + 1e-9,
            "SWIMON sawtooth at month {}: inc={inc} > prev={prev_inc}",
            k + 1
        );
        prev_inc = inc;
    }
}
