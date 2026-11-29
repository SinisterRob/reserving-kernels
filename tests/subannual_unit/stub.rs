#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::subannual::stub::*;

#[test]
fn stub_methods_match_cdf12_at_12_months() {
    let cdf_12 = 2.40;
    let cdf_24 = 1.50;
    let ldf_12_24 = cdf_12 / cdf_24;
    let ldf_24_36 = 1.25;

    let p12 = stub_plus12(12.0, cdf_12, cdf_24).unwrap();
    let pr = stub_power_ratio(12.0, cdf_12, ldf_12_24, ldf_24_36).unwrap();
    let nl = stub_natural_log(12.0, cdf_12, cdf_24).unwrap();

    assert!((p12.stub_cdf - cdf_12).abs() < 1e-12);
    assert!((pr.stub_cdf - cdf_12).abs() < 1e-12);
    assert!((nl.stub_cdf - cdf_12).abs() < 1e-12);
}

#[test]
fn natural_log_is_more_conservative_than_plus12() {
    let cdf_12 = 2.40;
    let cdf_24 = 1.50;
    for s in [3.0, 6.0, 9.0] {
        let p12 = stub_plus12(s, cdf_12, cdf_24).unwrap();
        let nl = stub_natural_log(s, cdf_12, cdf_24).unwrap();
        assert!(
            nl.stub_cdf > p12.stub_cdf,
            "at {s}m: natural_log ({}) should exceed plus12 ({})",
            nl.stub_cdf,
            p12.stub_cdf
        );
    }
}

#[test]
fn stub_exposure_scale_separates_exposure_and_reporting() {
    let res = stub_exposure_scale(1_000.0, 2.0, 6.0, 12.0).unwrap();
    assert!((res.exposure_fraction - 0.5).abs() < 1e-12);
    assert!((res.earned_expected_loss - 500.0).abs() < 1e-12);
    assert!((res.full_year_combined_cdf - 4.0).abs() < 1e-12);
    assert!((res.stub_average_age_months - 3.0).abs() < 1e-12);

    let roundtrip = decompose_combined_stub_cdf(1_000.0, 4.0, 6.0, 12.0).unwrap();
    assert!((roundtrip.pure_reporting_cdf - 2.0).abs() < 1e-12);
}
