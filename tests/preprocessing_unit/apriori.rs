#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::apriori::AprioriInput;
use reserving_kernels::preprocessing::apriori::*;

#[test]
fn builds_scalar_elr_apriori() {
    let premiums = [100.0, 200.0, 300.0];
    let apriori = build_apriori(&premiums, AprioriInput::ScalarElr(0.6)).expect("apriori");

    assert_eq!(apriori.source, AprioriSource::ScalarElr);
    assert_eq!(apriori.expected_ultimate, vec![60.0, 120.0, 180.0]);
}

#[test]
fn builds_by_origin_elr_apriori() {
    let premiums = [100.0, 200.0, 300.0];
    let elr = [0.5, 0.6, 0.7];
    let apriori = build_apriori(&premiums, AprioriInput::ByOriginElr(&elr)).expect("apriori");

    assert_eq!(apriori.source, AprioriSource::ByOriginElr);
    assert_eq!(apriori.expected_ultimate, vec![50.0, 120.0, 210.0]);
}

#[test]
fn builds_expected_ultimate_passthrough() {
    let basis = [1.0, 1.0, 1.0];
    let expected = [80.0, 90.0, 100.0];
    let apriori =
        build_apriori(&basis, AprioriInput::ExpectedUltimate(&expected)).expect("apriori");

    assert_eq!(apriori.source, AprioriSource::ExpectedUltimate);
    assert_eq!(apriori.expected_ultimate, expected);
}

#[test]
fn builds_pure_premium_apriori() {
    let basis = [1.0, 1.0, 1.0];
    let exposures = [10.0, 12.0, 14.0];
    let apriori = build_apriori(
        &basis,
        AprioriInput::PurePremium {
            exposures: &exposures,
            pure_premium: 25.0,
        },
    )
    .expect("apriori");

    assert_eq!(apriori.source, AprioriSource::PurePremium);
    assert_eq!(apriori.expected_ultimate, vec![250.0, 300.0, 350.0]);
}

#[test]
fn builds_frequency_severity_apriori() {
    let basis = [1.0, 1.0, 1.0];
    let exposures = [100.0, 120.0, 140.0];
    let frequency = [0.10, 0.11, 0.12];
    let severity = [50.0, 55.0, 60.0];
    let apriori = build_apriori(
        &basis,
        AprioriInput::FrequencySeverity {
            exposures: &exposures,
            frequency: &frequency,
            severity: &severity,
        },
    )
    .expect("apriori");

    assert_eq!(apriori.source, AprioriSource::FrequencySeverity);
    assert_eq!(apriori.expected_ultimate, vec![500.0, 726.0, 1008.0]);
}

#[test]
fn rejects_negative_inputs() {
    let premiums = [100.0, 200.0, 300.0];
    assert_eq!(
        build_apriori(&premiums, AprioriInput::ScalarElr(-0.1)),
        Err(ReservingError::Negative)
    );
}
