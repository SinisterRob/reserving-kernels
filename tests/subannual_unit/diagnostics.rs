#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::subannual::interp::{
    SubannualInterpMethod, interp_exponential, interp_swimon, interpolate_pattern,
};

#[test]
fn swimon_passes_equilibrium_ibnr_check_while_exponential_oscillates() {
    let annual_ages = [12.0, 24.0, 36.0, 48.0, 60.0];
    let annual_cdfs = [2.50, 1.45, 1.18, 1.06, 1.00];
    let monthly_ages: Vec<f64> = (12..=60).map(f64::from).collect();

    let sw = interp_swimon(&annual_ages, &annual_cdfs, &monthly_ages).unwrap();
    let sw_check = equilibrium_ibnr_check(&sw.ages_months, &sw.cdfs, 12, 1e-9).unwrap();
    assert!(
        sw_check.passed,
        "SWIMON should pass equilibrium check: {sw_check:?}"
    );
    assert_eq!(sw_check.oscillation_count, 0);

    let ex = interp_exponential(&annual_ages, &annual_cdfs, &monthly_ages).unwrap();
    let ex_check = equilibrium_ibnr_check(&ex.ages_months, &ex.cdfs, 12, 1e-9).unwrap();
    assert!(
        !ex_check.passed && ex_check.oscillation_count > 0,
        "Exponential CDF should exhibit intra-year sawtooth oscillations"
    );
}

#[test]
fn all_interpolators_satisfy_subannual_product_parity() {
    let annual_ages = [12.0, 24.0, 36.0, 48.0, 60.0];
    let annual_cdfs = [2.50, 1.45, 1.18, 1.06, 1.00];
    let annual_ldfs: Vec<f64> = annual_cdfs.windows(2).map(|w| w[0] / w[1]).collect();
    let quarterly_ages: Vec<f64> = (4..=20).map(|q| f64::from(q * 3)).collect();

    for method in [
        SubannualInterpMethod::LinearCdf,
        SubannualInterpMethod::LinearPctReported,
        SubannualInterpMethod::Exponential,
        SubannualInterpMethod::InversePower,
        SubannualInterpMethod::Swimon,
        SubannualInterpMethod::SplicedWeibull,
        SubannualInterpMethod::Ivf12,
    ] {
        let pat = interpolate_pattern(method, &annual_ages, &annual_cdfs, &quarterly_ages)
            .expect("interp");
        let parity = subannual_product_parity(
            &annual_ages,
            &annual_ldfs,
            &pat.ages_months,
            &pat.ldfs,
            1e-9,
        )
        .expect("parity");
        assert!(
            parity.passed,
            "{method:?} failed product parity: max_abs_error={}",
            parity.max_abs_error
        );
    }
}
