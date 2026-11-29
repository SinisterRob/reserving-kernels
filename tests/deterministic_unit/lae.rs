#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

#[test]
fn golden_ulae_classical_kittel_and_johnson() {
    // 1. Classical 50/50 (Kittel 1981 comparison)
    let classical = ulae_paid_to_paid(&[110.0], &[1000.0], 300.0, 500.0, UlaeOptions::default())
        .expect("classical ULAE");
    assert!((classical.selected_ratio - 0.11).abs() < 1e-12);
    assert!((classical.reserve - 71.5).abs() < 1e-12);

    // 2. Kittel (1981) growth-adjusted
    let kittel = ulae_kittel(
        &[110.0],
        &[1000.0],
        &[1200.0],
        300.0,
        500.0,
        UlaeOptions::default(),
    )
    .expect("Kittel ULAE");
    assert!((kittel.selected_ratio - 0.10).abs() < 1e-12);
    assert!((kittel.reserve - 65.0).abs() < 1e-12);

    // 3. Wendy Johnson (1989) count-based 2-yr runoff
    let johnson = ulae_johnson_count_based(
        &[200.0],
        &[ClaimCountYear {
            newly_reported: 1000.0,
            open: 0.0,
            closed: 0.0,
        }],
        &[
            ClaimCountYear {
                newly_reported: 600.0,
                open: 0.0,
                closed: 0.0,
            },
            ClaimCountYear {
                newly_reported: 200.0,
                open: 0.0,
                closed: 0.0,
            },
        ],
        JohnsonUlaeWeights {
            newly_reported: 1.0,
            open: 0.0,
            closed: 0.0,
        },
        0.05,
    )
    .expect("Johnson ULAE");
    assert!((johnson.base_unit_cost - 0.20).abs() < 1e-12);
    assert!((johnson.projected_unit_costs[0] - 0.21).abs() < 1e-12);
    assert!((johnson.projected_unit_costs[1] - 0.2205).abs() < 1e-12);
    assert!((johnson.reserve - 170.1).abs() < 1e-12);
}

#[test]
fn mango_allen_expected_emergence_smooths_denominators() {
    let ults = [1000.0, 1100.0, 1200.0];
    let pay_pat = [0.5, 0.3, 0.2];
    let inc_pat = [0.8, 0.15, 0.05];
    let exp_paid = expected_calendar_emergence(&ults, &pay_pat).expect("exp_paid");
    let exp_inc = expected_calendar_emergence(&ults, &inc_pat).expect("exp_inc");
    // t=0: 1000*0.5=500; t=1: 1000*0.3 + 1100*0.5=850; t=2: 1000*0.2 + 1100*0.3 + 1200*0.5=1130.
    assert!((exp_paid[0] - 500.0).abs() < 1e-12);
    assert!((exp_paid[1] - 850.0).abs() < 1e-12);
    assert!((exp_paid[2] - 1130.0).abs() < 1e-12);

    let ma = ulae_mango_allen(
        &[65.0, 90.0, 115.0],
        &exp_paid,
        &exp_inc,
        300.0,
        500.0,
        UlaeOptions::default(),
    )
    .expect("Mango-Allen");
    assert!(ma.reserve > 0.0 && ma.selected_ratio.is_finite());
}

#[test]
fn alae_ratio_triangle_and_clark_alae_recover_exact_synthetic_alae() {
    // Exact synthetic triangle where ALAE follows LogLogistic(omega=1.8, theta=2.2), ELR_A=0.12.
    let ults = [10000.0, 11000.0, 12000.0, 13000.0, 14000.0];
    let omega_true = 1.8_f64;
    let theta_true = 2.2_f64;
    let elr_true = 0.12_f64;
    let n = ults.len();

    let mut alae_data = vec![f64::NAN; n * n];
    let mut loss_data = vec![f64::NAN; n * n];
    for i in 0..n {
        for j in 0..(n - i) {
            // Default origin_offset = 0.5: ages 0.5, 1.5, ...
            let t = j as f64 + 0.5;
            let g_alae = GrowthCurve::Loglogistic.eval(t, omega_true, theta_true);
            let g_loss = GrowthCurve::Loglogistic.eval(t, 1.4, 1.5);
            alae_data[i * n + j] = ults[i] * elr_true * g_alae;
            loss_data[i * n + j] = ults[i] * g_loss;
        }
    }
    let alae_tri = Triangle::try_new(n, n, alae_data).unwrap();
    let loss_tri = Triangle::try_new(n, n, loss_data).unwrap();

    let clark = clark_alae_mle(&alae_tri.view(), &ults, ClarkAlaeOptions::default())
        .expect("Clark ALAE MLE");
    assert!(clark.converged);
    assert!(
        (clark.omega - omega_true).abs() < 1e-3,
        "omega={}",
        clark.omega
    );
    assert!(
        (clark.theta - theta_true).abs() < 1e-3,
        "theta={}",
        clark.theta
    );
    assert!(
        (clark.elr_alae - elr_true).abs() < 1e-4,
        "elr={}",
        clark.elr_alae
    );

    let ratio = alae_ratio_triangle(
        &loss_tri.view(),
        &alae_tri.view(),
        &ults,
        1.0,
        AlaeRatioWeighting::LossWeighted,
    )
    .expect("ALAE ratio triangle");
    assert!(ratio.total_reserve > 0.0);
    assert_eq!(ratio.reserves.len(), n);
}
