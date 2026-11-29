#[allow(unused_imports)]
use reserving_kernels::prelude::*;

fn ks_uniform_statistic(vals: &[f64]) -> f64 {
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len() as f64;
    let mut d_max = 0.0_f64;
    for (i, &u) in sorted.iter().enumerate() {
        let f_hi = (i + 1) as f64 / n;
        let f_lo = i as f64 / n;
        d_max = d_max.max((f_hi - u).abs()).max((u - f_lo).abs());
    }
    d_max
}

fn empirical_upper_tail_dep(u1: &[f64], u2: &[f64], q: f64) -> f64 {
    let mut denom = 0usize;
    let mut num = 0usize;
    for (&a, &b) in u1.iter().zip(u2.iter()) {
        if a > q {
            denom += 1;
            if b > q {
                num += 1;
            }
        }
    }
    num as f64 / denom.max(1) as f64
}

#[test]
fn analytical_tail_dependence_identities_match_specification() {
    // Gumbel theta = 2.0 => lambda_U = 2 - sqrt(2) ~= 0.5857864376.
    let lam_g = gumbel_upper_tail_dependence(2.0).expect("gumbel");
    assert!((lam_g - (2.0 - 2.0_f64.sqrt())).abs() < 1e-12);

    // Student-t (nu = 4, rho = 0.5) => 2 * F_{t_5}(-sqrt(5/3)) = 0.2531699951...
    let lam_t = student_t_tail_dependence(4.0, 0.5).expect("student-t");
    assert!((lam_t - 0.253_169_995_1).abs() < 1e-8, "lam_t={lam_t}");

    // Clayton theta = 2.0 => lambda_L = 2^{-1/2} ~= 0.70710678.
    let lam_c = clayton_lower_tail_dependence(2.0).expect("clayton");
    assert!((lam_c - 2.0_f64.powf(-0.5)).abs() < 1e-12);
}

#[test]
fn student_t_and_gumbel_marginals_and_tail_dependence_hold() {
    let n = 50_000usize;
    let ks_crit = 1.63 / (n as f64).sqrt(); // 1% critical value

    // Gumbel (theta = 2.0)
    let g = gumbel_copula_sample(2, 2.0, n, 42069).expect("gumbel sample");
    for col in &g.columns {
        assert!(ks_uniform_statistic(col) < ks_crit);
    }
    let emp_g = empirical_upper_tail_dep(&g.columns[0], &g.columns[1], 0.99);
    let ana_g = gumbel_upper_tail_dependence(2.0).expect("ana");
    assert!(
        (emp_g - ana_g).abs() < 0.06,
        "gumbel empirical={emp_g}, analytical={ana_g}"
    );

    // Student-t (nu = 4, rho = 0.5)
    let corr = [1.0, 0.5, 0.5, 1.0];
    let t = student_t_copula_sample(&corr, 2, 4.0, CorrelationType::LatentGaussian, n, 42069)
        .expect("student-t sample");
    for col in &t.columns {
        assert!(ks_uniform_statistic(col) < ks_crit);
    }
    let emp_t = empirical_upper_tail_dep(&t.columns[0], &t.columns[1], 0.99);
    let ana_t = student_t_tail_dependence(4.0, 0.5).expect("ana");
    assert!(
        (emp_t - ana_t).abs() < 0.06,
        "student-t empirical={emp_t}, analytical={ana_t}"
    );
}

#[test]
fn student_t_rejects_non_pd_by_default_and_reports_repair_distance() {
    #[rustfmt::skip]
    let bad = [
        1.0,  0.9,  0.9,
        0.9,  1.0, -0.9,
        0.9, -0.9,  1.0,
    ];
    assert!(
        student_t_copula_sample(&bad, 3, 4.0, CorrelationType::LatentGaussian, 10, 42069).is_err()
    );
    let res = student_t_copula_sample_with_repair(
        &bad,
        3,
        4.0,
        CorrelationType::LatentGaussian,
        10,
        42069,
        CorrelationRepair::Higham(
            reserving_kernels::capital::correlation::HighamOptions::default(),
        ),
    )
    .expect("repaired");
    let dist = res.repair_frobenius_distance.expect("distance");
    assert!(dist > 0.1 && dist.is_finite());
}

#[test]
fn gumbel_hac_enforces_nesting_condition_and_preserves_cluster_hierarchy() {
    // Violates child >= parent.
    let err = GumbelHac::try_new(
        2.5,
        vec![
            GumbelHacCluster {
                theta: 2.0,
                size: 2,
            },
            GumbelHacCluster {
                theta: 3.0,
                size: 2,
            },
        ],
    );
    assert!(err.is_err());

    // Valid hierarchy: within-cluster theta=3.0 > across-cluster theta=1.5.
    let hac = GumbelHac::try_new(
        1.5,
        vec![
            GumbelHacCluster {
                theta: 3.0,
                size: 2,
            },
            GumbelHacCluster {
                theta: 2.5,
                size: 2,
            },
        ],
    )
    .expect("valid hac");
    let draws = hac.sample(15_000, 42069).expect("hac sample");
    let within_c1 = reserving_kernels::capital::correlation::spearman_correlation(
        &draws.columns[0],
        &draws.columns[1],
    );
    let across = reserving_kernels::capital::correlation::spearman_correlation(
        &draws.columns[0],
        &draws.columns[2],
    );
    assert!(
        within_c1 > across + 0.25,
        "within={within_c1}, across={across}"
    );
}
