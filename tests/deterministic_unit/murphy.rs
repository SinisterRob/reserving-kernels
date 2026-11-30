use reserving_kernels::Triangle;
use reserving_kernels::deterministic::brosius;
use reserving_kernels::deterministic::murphy::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::mack;

#[test]
fn exact_equivalence_to_mack_at_delta_1_no_intercept() {
    let tri = Triangle::try_from_upper_rows(&[
        &[100.0, 165.0, 200.0, 212.0, 218.0],
        &[120.0, 190.0, 238.0, 250.0],
        &[135.0, 222.0, 268.0],
        &[150.0, 240.0],
        &[160.0],
    ])
    .unwrap();

    let m = mack::analyze(&tri.view(), 1.0).unwrap();
    let mu = analyze(&tri.view(), MurphyOptions::mack_equivalent()).unwrap();

    for j in 0..4 {
        assert!((mu.links[j].slope - m.ldf[j]).abs() < 1e-12);
        assert!((mu.links[j].sigma_sq - m.sigma_sq[j]).abs() < 1e-10);
    }
    for i in 0..5 {
        assert!((mu.reserve[i] - m.reserve[i]).abs() < 1e-10);
        assert!((mu.standard_error[i] - m.standard_error[i]).abs() < 1e-10);
    }
    assert!((mu.total_reserve - m.total_reserve).abs() < 1e-10);
    assert!((mu.total_standard_error - m.total_standard_error).abs() < 1e-10);
}

#[test]
fn exact_equivalence_to_brosius_at_delta_0_with_intercept() {
    let tri = Triangle::try_from_upper_rows(&[
        &[100.0, 165.0, 200.0, 212.0, 218.0],
        &[120.0, 190.0, 238.0, 250.0],
        &[135.0, 222.0, 268.0],
        &[150.0, 240.0],
        &[160.0],
    ])
    .unwrap();

    let br = brosius::project(&tri.view(), 1.0).unwrap();
    let mu = analyze(&tri.view(), MurphyOptions::brosius_equivalent()).unwrap();

    for j in 0..4 {
        assert!((mu.links[j].intercept - br.intercept[j]).abs() < 1e-10);
        assert!((mu.links[j].slope - br.slope[j]).abs() < 1e-10);
    }
    for i in 0..5 {
        assert!((mu.ultimate[i] - br.ultimate[i]).abs() < 1e-9);
        assert!((mu.reserve[i] - br.reserve[i]).abs() < 1e-9);
    }
    assert!(mu.total_standard_error > 0.0);
}

#[test]
fn delta_2_recovers_simple_average_ldf() {
    let tri = Triangle::try_from_upper_rows(&[&[100.0, 150.0, 180.0], &[200.0, 340.0], &[150.0]])
        .unwrap();

    let mu = analyze(&tri.view(), MurphyOptions::simple_average()).unwrap();
    let expected_f0 = f64::midpoint(150.0 / 100.0, 340.0 / 200.0);
    assert!((mu.links[0].slope - expected_f0).abs() < 1e-12);
}

#[test]
fn murphy_respects_policy_for_sub_unity_tail_and_rejects_weight_overflow() {
    let tri = Triangle::try_from_upper_rows(&[&[100.0, 150.0, 180.0], &[120.0, 180.0], &[140.0]])
        .unwrap();

    let mut strict_opts = MurphyOptions::mack_equivalent();
    strict_opts.tail = 0.95;
    assert_eq!(
        analyze(&tri.view(), strict_opts).unwrap_err(),
        ReservingError::InvalidTail { tail: 0.95 }
    );

    let mut relaxed_opts = strict_opts;
    relaxed_opts.policy = MonotonicityPolicy::AllowNegativeIncrements;
    let res = analyze(&tri.view(), relaxed_opts).expect("sub-unity tail allowed");
    assert!((res.ultimate[0] - 180.0 * 0.95).abs() < 1e-12);
    assert!(res.reserve[0] < 0.0);

    let tiny_tri =
        Triangle::try_from_upper_rows(&[&[1e-100, 2e-100, 3e-100], &[2e-100, 4e-100], &[3e-100]])
            .unwrap();
    let mut overflow_opts = MurphyOptions::mack_equivalent();
    overflow_opts.variance_power = 5.0;
    assert_eq!(
        analyze(&tiny_tri.view(), overflow_opts).unwrap_err(),
        ReservingError::NotFinite
    );
}
