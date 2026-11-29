#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

const NAN: f64 = f64::NAN;

#[test]
fn validation_error_precedence_preserved_in_single_pass() {
    // Non-monotone at (0, 1) AND NaN at (1, 1) -> must report NotFinite first.
    #[rustfmt::skip]
    let data = vec![
        200.0, 150.0, 300.0,
        100.0,   NAN,   NAN,
        120.0,   NAN,   NAN,
    ];
    let tri = TriangleView {
        n_origins: 3,
        n_devs: 3,
        data: &data,
    };
    let err = fit_glm(&tri, &GlmOptions::odp()).unwrap_err();
    assert_eq!(err, ReservingError::NotFinite);
}

#[test]
fn hoerl_gamma_and_tweedie_recover_exact_synthetic_hoerl_triangle() {
    let n = 7usize;
    let b0 = 6.0;
    let b1 = 1.25;
    let b2 = -0.65;
    let mut data = vec![NAN; n * n];
    let mut true_reserve = 0.0;
    for i in 0..n {
        let alpha_i = 0.08 * i as f64;
        let mut cum = 0.0;
        for j in 0..n {
            let d = (j + 1) as f64;
            let inc = (b0 + alpha_i + b1 * d.ln() + b2 * d).exp();
            if i + j < n {
                cum += inc;
                data[i * n + j] = cum;
            } else {
                true_reserve += inc;
            }
        }
    }
    let tri = Triangle::try_new(n, n, data).unwrap();

    for family in [
        GlmFamily::Odp,
        GlmFamily::Tweedie { power: 1.5 },
        GlmFamily::Gamma,
        GlmFamily::LogNormal,
    ] {
        let res = fit_glm(
            &tri.view(),
            &GlmOptions::new(
                family,
                GlmDesign::Hoerl {
                    per_origin_intercepts: true,
                },
            ),
        )
        .expect("hoerl fit");
        assert!(res.converged);
        assert!(
            (res.total_reserve - true_reserve).abs() / true_reserve < 1e-8,
            "family={family:?}: got {} expected {}",
            res.total_reserve,
            true_reserve
        );
        assert!(
            res.deviance < 1e-12,
            "family={family:?}: dev={}",
            res.deviance
        );
    }
}
