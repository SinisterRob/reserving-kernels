use reserving_kernels::datasets::genins;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::bootstrap_odp::{MAX_BOOTSTRAP_ITERATIONS, bootstrap_odp_cdr};
use reserving_kernels::stochastic::merz_wuthrich;
use reserving_kernels::types::Triangle;

fn small_integer_triangle() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        100.0, 150.0, 180.0, 198.0,
        120.0, 192.0, 224.0, f64::NAN,
        110.0, 154.0, f64::NAN, f64::NAN,
        130.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(4, 4, data).unwrap()
}

fn noiseless_integer_triangle() -> Triangle {
    // Exact LDFs: f_0 = 2.0, f_1 = 1.5, f_2 = 1.1
    #[rustfmt::skip]
    let data = vec![
        100.0, 200.0, 300.0, 330.0,
        150.0, 300.0, 450.0, f64::NAN,
        200.0, 400.0, f64::NAN, f64::NAN,
        250.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(4, 4, data).unwrap()
}

#[test]
fn roll_forward_rejects_invalid_history_and_overflowing_opening_totals() {
    let oversized = TriangleView {
        n_origins: usize::MAX,
        n_devs: usize::MAX,
        data: &[],
    };
    assert_eq!(
        ChainLadderRollForward::from_triangle(&oversized, 1.0, vec![]),
        Err(ReservingError::ShapeMismatch)
    );

    let sparse = Triangle::from_rows(&[&[100.0, 200.0, 300.0][..], &[120.0], &[140.0]]).unwrap();
    assert_eq!(
        ChainLadderRollForward::from_triangle(&sparse.view(), 1.0, vec![0.0; 3]),
        Err(ReservingError::NotFinite)
    );

    let triangle = noiseless_integer_triangle();
    assert_eq!(
        ChainLadderRollForward::from_triangle(&triangle.view(), 1.0, vec![f64::MAX; 4]),
        Err(ReservingError::NotFinite)
    );
}

#[test]
fn roll_forward_refits_each_link_on_the_observed_history_and_appended_diagonal() {
    let triangle = small_integer_triangle();
    let opening = vec![0.0, 25.0, 80.0, 170.0];
    let roll =
        ChainLadderRollForward::from_triangle(&triangle.view(), 1.0, opening.clone()).unwrap();
    let closing_tail = 1.05;
    let result = roll
        .evaluate(&[198.0, 270.0, 190.0, 190.0], closing_tail)
        .unwrap();

    let final_link = (198.0 + 270.0) / (180.0 + 224.0);
    let penultimate_link = (180.0 + 224.0 + 190.0) / (150.0 + 192.0 + 154.0);
    let expected_reserves = [
        198.0 * (closing_tail - 1.0),
        270.0 * (closing_tail - 1.0),
        190.0 * (final_link * closing_tail - 1.0),
        190.0 * (penultimate_link * final_link * closing_tail - 1.0),
    ];
    assert_eq!(result.origin_payments, [0.0, 46.0, 36.0, 60.0]);
    assert_eq!(result.total_payments, 142.0);
    for (origin, expected) in expected_reserves.into_iter().enumerate() {
        assert!((result.origin_closing_reserves[origin] - expected).abs() < 1e-12);
        assert!(
            (result.origin_adverse_development[origin]
                - (result.origin_payments[origin] + expected - opening[origin]))
                .abs()
                < 1e-12
        );
    }
    let expected_total: f64 = expected_reserves.iter().sum();
    assert!((result.total_closing_reserve - expected_total).abs() < 1e-12);
    assert!((result.total_adverse_development - (142.0 + expected_total - 275.0)).abs() < 1e-12);
}

#[test]
fn small_integer_fixture_satisfies_exact_accounting_identity_on_every_path() {
    let tri = small_integer_triangle();
    let res = mack_one_year_runoff(&tri.view(), 500, 12_345).expect("mack runoff");
    assert_eq!(res.failed_iterations, 0);
    assert_eq!(res.total_adverse_development.len(), 500);
    assert!(res.adverse_development_summary.std_dev > 0.0);

    let r_t = res.opening_total_reserve;
    for s in 0..res.total_adverse_development.len() {
        let p_tot = res.next_year_total_payments[s];
        let r1_tot = res.closing_total_reserves[s];
        let l_tot = res.total_adverse_development[s];
        let expected_l = p_tot + r1_tot - r_t;
        assert!(
            (l_tot - expected_l).abs() <= 1e-11 * (1.0 + r_t.abs()),
            "scenario {s}: L={l_tot}, P+R1-R0={expected_l}"
        );

        // Origin-level identity and cohort aggregation.
        let mut sum_p = 0.0;
        let mut sum_r1 = 0.0;
        let mut sum_l = 0.0;
        for i in 0..4 {
            let p_i = res.next_year_origin_payments[i][s];
            let r1_i = res.closing_origin_reserves[i][s];
            let l_i = res.origin_adverse_development[i][s];
            let r0_i = res.opening_origin_reserves[i];
            assert!(
                (l_i - (p_i + r1_i - r0_i)).abs() <= 1e-11 * (1.0 + r0_i.abs()),
                "origin {i}, scenario {s}: L_i={l_i}, P_i+R1_i-R0_i={}",
                p_i + r1_i - r0_i
            );
            sum_p += p_i;
            sum_r1 += r1_i;
            sum_l += l_i;
        }
        assert!((sum_p - p_tot).abs() <= 1e-11);
        assert!((sum_r1 - r1_tot).abs() <= 1e-11);
        assert!((sum_l - l_tot).abs() <= 1e-11);
    }

    // Origin 0 is fully developed (tail = 1.0): zero payments, closing reserve, adverse dev.
    assert!(res.next_year_origin_payments[0].iter().all(|&x| x == 0.0));
    assert!(res.closing_origin_reserves[0].iter().all(|&x| x == 0.0));
    assert!(res.origin_adverse_development[0].iter().all(|&x| x == 0.0));
}

#[test]
fn noiseless_triangle_has_zero_adverse_development_and_exact_rollforward() {
    let tri = noiseless_integer_triangle();
    let res = mack_one_year_runoff(&tri.view(), 50, 99).expect("noiseless runoff");
    assert_eq!(res.failed_iterations, 0);
    // Opening reserves:
    // i=0: 0
    // i=1: 450 * (1.1 - 1) = 45
    // i=2: 400 * (1.5 * 1.1 - 1) = 260
    // i=3: 250 * (2.0 * 1.5 * 1.1 - 1) = 575
    // Total R_t = 880
    assert!((res.opening_total_reserve - 880.0).abs() < 1e-10);
    // Next-year payments: 45 + 200 + 250 = 495; closing reserve: 0 + 60 + 325 = 385.
    for s in 0..50 {
        assert!((res.next_year_total_payments[s] - 495.0).abs() < 1e-10);
        assert!((res.closing_total_reserves[s] - 385.0).abs() < 1e-10);
        assert!(res.total_adverse_development[s].abs() < 1e-10);
        assert!((res.lifetime_total_reserves[s] - 880.0).abs() < 1e-10);
    }
    assert!(res.adverse_development_summary.std_dev.abs() < 1e-10);
}

#[test]
fn genins_mack_runoff_matches_england_verrall_wuthrich_2019_table_2() {
    let tri = genins();
    let mw = merz_wuthrich::analyze(&tri.view()).expect("merz wuthrich");
    assert!((mw.total_reserve - 18_680_855.61).abs() < 1.0);
    assert!((mw.total_cdr_standard_error - 1_778_968.0).abs() < 5.0);
    assert!((mw.total_ultimate_standard_error - 2_447_095.0).abs() < 5.0);

    // Parametric Normal Mack simulation: exact moment match within tight MC tolerance.
    let normal_res = mack_one_year_runoff_with_options(
        &tri.view(),
        1.0,
        MackRunoffOptions::new(25_000, 20_190_111).with_innovation(MackInnovation::Normal),
    )
    .expect("normal mack runoff");
    assert_eq!(normal_res.failed_iterations, 0);
    assert!((normal_res.opening_total_reserve - 18_680_855.61).abs() < 1.0);

    let rel_1yr_normal =
        (normal_res.adverse_development_summary.std_dev - 1_778_968.0).abs() / 1_778_968.0;
    let rel_life_normal =
        (normal_res.lifetime_reserve_summary.std_dev - 2_447_095.0).abs() / 2_447_095.0;
    assert!(
        rel_1yr_normal < 0.03,
        "Normal Mack 1yr SD={} vs target 1,778,968 (rel={:.4})",
        normal_res.adverse_development_summary.std_dev,
        rel_1yr_normal
    );
    assert!(
        rel_life_normal < 0.03,
        "Normal Mack life SD={} vs target 2,447,095 (rel={:.4})",
        normal_res.lifetime_reserve_summary.std_dev,
        rel_life_normal
    );
    // Mean adverse development should be near zero (unbiased re-reserving).
    assert!(
        normal_res.adverse_development_summary.mean.abs() < 60_000.0,
        "Normal Mack mean L={}",
        normal_res.adverse_development_summary.mean
    );

    // Non-parametric Mack bootstrap residuals (default).
    let boot_res =
        mack_one_year_runoff(&tri.view(), 25_000, 20_190_111).expect("bootstrap mack runoff");
    assert_eq!(boot_res.failed_iterations, 0);
    let rel_1yr_boot =
        (boot_res.adverse_development_summary.std_dev - 1_778_968.0).abs() / 1_778_968.0;
    let rel_life_boot =
        (boot_res.lifetime_reserve_summary.std_dev - 2_447_095.0).abs() / 2_447_095.0;
    assert!(
        rel_1yr_boot < 0.08,
        "Bootstrap Mack 1yr SD={} vs target 1,778,968 (rel={:.4})",
        boot_res.adverse_development_summary.std_dev,
        rel_1yr_boot
    );
    assert!(
        rel_life_boot < 0.08,
        "Bootstrap Mack life SD={} vs target 2,447,095 (rel={:.4})",
        boot_res.lifetime_reserve_summary.std_dev,
        rel_life_boot
    );

    // VaR and TVaR on one-year adverse development must satisfy TVaR >= VaR.
    let var995 = boot_res.var_adverse_development(0.995).expect("var995");
    let tvar995 = boot_res.tvar_adverse_development(0.995).expect("tvar995");
    assert!(tvar995 >= var995 && var995 > 0.0);
    assert!(boot_res.emergence_ratio() > 0.65 && boot_res.emergence_ratio() < 0.85);
}

#[test]
fn odp_one_year_runoff_reuses_rollforward_and_matches_bootstrap_odp_cdr() {
    let tri = genins();
    let opts = OdpBootstrapOptions::shapland(2_000, 42_069);
    let odp_res = odp_one_year_runoff(&tri.view(), 1.0, opts).expect("odp runoff");
    let cdr_res = bootstrap_odp_cdr(&tri.view(), 1.0, opts).expect("odp cdr");

    assert_eq!(odp_res.failed_iterations, 0);
    assert!((odp_res.opening_total_reserve - cdr_res.base_total_reserve).abs() < 1e-8);

    // Accounting identity holds on every ODP scenario path.
    for s in 0..odp_res.total_adverse_development.len() {
        let lhs = odp_res.total_adverse_development[s];
        let rhs = odp_res.next_year_total_payments[s] + odp_res.closing_total_reserves[s]
            - odp_res.opening_total_reserve;
        assert!((lhs - rhs).abs() <= 1e-8 * (1.0 + odp_res.opening_total_reserve));
    }

    // ODP 1-year SD must agree with bootstrap_odp_cdr SD within MC tolerance
    // (they use the same underlying ODP bootstrap model, differing only in
    // extra RNG draws for the remaining lifetime reserve on each path).
    let rel_sd = (odp_res.adverse_development_summary.std_dev - cdr_res.summary.std_dev).abs()
        / cdr_res.summary.std_dev;
    assert!(
        rel_sd < 0.06,
        "ODP runoff 1yr SD={} vs bootstrap_odp_cdr SD={} (rel={:.4})",
        odp_res.adverse_development_summary.std_dev,
        cdr_res.summary.std_dev,
        rel_sd
    );
    assert!(odp_res.adverse_development_summary.std_dev < odp_res.lifetime_reserve_summary.std_dev);
}

#[test]
fn mack_runoff_checks_trial_count_before_allocating() {
    let tri = small_integer_triangle();
    for count in [usize::MAX, MAX_BOOTSTRAP_ITERATIONS + 1, 0] {
        assert_eq!(
            mack_one_year_runoff(&tri.view(), count, 42),
            Err(ReservingError::InvalidIterations)
        );
    }
}

#[test]
fn odp_runoff_checks_trial_count_before_allocating() {
    let tri = small_integer_triangle();
    for count in [usize::MAX, MAX_BOOTSTRAP_ITERATIONS + 1, 0] {
        assert_eq!(
            odp_one_year_runoff(&tri.view(), 1.0, OdpBootstrapOptions::shapland(count, 42)),
            Err(ReservingError::InvalidIterations)
        );
    }
}

#[test]
fn deterministic_seed_and_validation_guards() {
    let tri = small_integer_triangle();
    let a = mack_one_year_runoff(&tri.view(), 100, 777).expect("run a");
    let b = mack_one_year_runoff(&tri.view(), 100, 777).expect("run b");
    assert_eq!(a, b);

    assert_eq!(
        mack_one_year_runoff(&tri.view(), 0, 777),
        Err(ReservingError::InvalidIterations)
    );
    assert_eq!(
        mack_one_year_runoff_with_options(&tri.view(), 0.9, MackRunoffOptions::new(10, 1)),
        Err(ReservingError::InvalidTail { tail: 0.9 })
    );
}
