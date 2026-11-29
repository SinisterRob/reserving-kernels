use reserving_kernels::datasets::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;

fn revalidate(t: &Triangle) {
    let checked = Triangle::try_new(t.n_origins(), t.n_devs(), t.data().to_vec());
    assert_eq!(checked.as_ref(), Ok(t));
}

fn assert_checksum(t: &Triangle, expected_observed_sum: f64, expected_latest_diag_sum: f64) {
    let observed_sum: f64 = t.data().iter().copied().filter(|v| !v.is_nan()).sum();
    let latest_diag_sum: f64 = t.latest_diagonal().into_iter().sum();
    assert_eq!(observed_sum, expected_observed_sum);
    assert_eq!(latest_diag_sum, expected_latest_diag_sum);
}

#[test]
fn datasets_pass_try_new_validation() {
    revalidate(&abc());
    let auto = auto_multi_line();
    revalidate(&auto.personal_auto_paid);
    revalidate(&auto.commercial_auto_paid);
    let bs = berquist_sherman_1977_medmal();
    revalidate(&bs.paid);
    revalidate(&bs.incurred);
    revalidate(&bs.reported_counts);
    revalidate(&bs.closed_counts);
    let fr = friedland_us_industry_auto();
    revalidate(&fr.paid);
    revalidate(&fr.reported);
    assert_eq!(fr.earned_premium.len(), fr.paid.n_origins());
    assert!(fr.earned_premium.iter().all(|v| v.is_finite() && *v > 0.0));
    revalidate(&genins());
    revalidate(&mw2008());
    let qm = quarg_mack_2004();
    revalidate(&qm.paid);
    revalidate(&qm.incurred);
    revalidate(&raa());
    revalidate(&uk_motor());
}

#[test]
fn datasets_match_reference_checksums() {
    assert_checksum(&abc(), 44_769_076.0, 10_221_194.0);
    let auto = auto_multi_line();
    assert_checksum(&auto.personal_auto_paid, 15_666_566.0, 3_290_539.0);
    assert_checksum(&auto.commercial_auto_paid, 4_480_077.0, 1_043_851.0);
    let bs = berquist_sherman_1977_medmal();
    assert_checksum(&bs.paid, 190_069_000.0, 90_356_000.0);
    assert_checksum(&bs.incurred, 939_618_000.0, 367_167_000.0);
    assert_checksum(&bs.reported_counts, 52_143.0, 13_048.0);
    assert_checksum(&bs.closed_counts, 9_280.0, 3_364.0);
    let fr = friedland_us_industry_auto();
    assert_checksum(&fr.paid, 2_411_501_431.0, 498_050_368.0);
    assert_checksum(&fr.reported, 2_796_498_095.0, 543_481_587.0);
    assert_eq!(fr.earned_premium.iter().sum::<f64>(), 820_771_905.0);
    assert_checksum(&genins(), 140_447_514.0, 34_358_090.0);
    assert_checksum(&mw2008(), 148_774_372.0, 30_986_807.0);
    let qm = quarg_mack_2004();
    assert_checksum(&qm.paid, 79_795.0, 25_525.0);
    assert_checksum(&qm.incurred, 95_682.0, 29_694.0);
    assert_checksum(&raa(), 707_622.0, 160_987.0);
    assert_checksum(&uk_motor(), 248_278.0, 75_672.0);
}
