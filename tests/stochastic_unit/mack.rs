#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::mack::*;

fn rectangular_data() -> Vec<f64> {
    #[rustfmt::skip]
    let data = vec![
        100.0, 150.0, 180.0, 198.0,
        120.0, 180.0, 216.0, f64::NAN,
        140.0, 210.0, f64::NAN, f64::NAN,
    ];
    data
}

#[test]
fn analyze_observed_counts_projects_rectangular_triangle() {
    let data = rectangular_data();
    let view = TriangleView {
        n_origins: 3,
        n_devs: 4,
        data: &data,
    };

    let result = analyze_observed_counts(&view, &[4, 3, 2], 1.0).expect("mack");

    assert_eq!(result.ldf.len(), 3);
    assert_eq!(result.reserve.len(), 3);
    assert_eq!(result.standard_error.len(), 3);
    assert!(result.total_reserve.is_finite());
    assert!(result.total_standard_error.is_finite());
    assert!(result.ultimate[0] >= 198.0);
    assert!(result.ultimate[2] > 210.0);
}

#[test]
fn analyze_observed_counts_rejects_bad_count() {
    let data = rectangular_data();
    let view = TriangleView {
        n_origins: 3,
        n_devs: 4,
        data: &data,
    };

    assert_eq!(
        analyze_observed_counts(&view, &[4, 5, 2], 1.0).map(|_| ()),
        Err(ReservingError::ShapeMismatch)
    );
}

#[test]
fn mack_identifies_zero_to_positive_development() {
    let mut data = rectangular_data();
    data[4] = 0.0;
    let view = TriangleView {
        n_origins: 3,
        n_devs: 4,
        data: &data,
    };
    let expected = ReservingError::ZeroToPositiveDevelopment {
        origin: 1,
        from_dev: 0,
        to_dev: 1,
    };
    assert_eq!(
        analyze_observed_counts(&view, &[4, 3, 2], 1.0).unwrap_err(),
        expected
    );

    let square =
        Triangle::try_from_upper_rows(&[&[10.0, 20.0, 30.0], &[0.0, 15.0], &[5.0]]).unwrap();
    assert_eq!(analyze(&square.view(), 1.0).unwrap_err(), expected);
}

#[test]
fn ragged_mack_can_exclude_zero_to_positive_from_factor_and_variance() {
    let na = f64::NAN;
    #[rustfmt::skip]
    let data = [
        10.0, 20.0, 30.0, 35.0, 40.0,
         0.0, 15.0, 25.0,   na,   na,
        20.0, 30.0,   na,   na,   na,
        15.0,   na,   na,   na,   na,
    ];
    let counts = [5, 3, 2, 1];
    let view = TriangleView {
        n_origins: 4,
        n_devs: 5,
        data: &data,
    };
    let (result, excluded) = analyze_observed_counts_excluding_zero_to_positive(
        &view,
        &counts,
        1.0,
        MonotonicityPolicy::AllowNegativeIncrements,
    )
    .unwrap();
    assert_eq!(
        excluded,
        vec![MackExcludedPair {
            origin: 1,
            from_dev: 0,
            to_dev: 1
        }]
    );
    assert!((result.ldf[0] - 50.0 / 30.0).abs() < 1e-12);
    assert!((result.sigma_sq[0] - 5.0 / 3.0).abs() < 1e-12);
    assert!((result.ultimate[1] - result.reserve[1] - 25.0).abs() < 1e-12);
    assert_eq!(view.get(1, 0), 0.0);
    assert!(view.get(1, 3).is_nan());
}

#[test]
fn ragged_mack_exclusion_requires_two_positive_starts() {
    let na = f64::NAN;
    let data = [
        10.0, 20.0, 30.0, 35.0, 0.0, 15.0, 25.0, na, 20.0, na, na, na,
    ];
    let view = TriangleView {
        n_origins: 3,
        n_devs: 4,
        data: &data,
    };
    assert!(matches!(
        analyze_observed_counts_excluding_zero_to_positive(
            &view,
            &[4, 3, 1],
            1.0,
            MonotonicityPolicy::AllowNegativeIncrements,
        ),
        Err(ReservingError::InvalidParameter(_))
    ));
}

// ---------------------------------------------------------------------------
// 0.7.0 review: zero cells, unchecked guard, σ² extrapolation, alpha, Mack 1999
// ---------------------------------------------------------------------------

use reserving_kernels::datasets::{genins, mw2008, raa};

const NA: f64 = f64::NAN;

fn close_rel(a: f64, b: f64, rel_tol: f64) -> bool {
    (a - b).abs() <= rel_tol * (1.0 + b.abs())
}

fn assert_mack_eq(a: &Mack, b: &Mack, tol: f64) {
    let pairs: [(&[f64], &[f64], &str); 6] = [
        (&a.ldf, &b.ldf, "ldf"),
        (&a.sigma_sq, &b.sigma_sq, "sigma_sq"),
        (&a.ultimate, &b.ultimate, "ultimate"),
        (&a.reserve, &b.reserve, "reserve"),
        (&a.standard_error, &b.standard_error, "standard_error"),
        (&a.cv, &b.cv, "cv"),
    ];
    for (x, y, name) in pairs {
        assert_eq!(x.len(), y.len(), "{name} length");
        for (k, (&u, &v)) in x.iter().zip(y).enumerate() {
            assert!(close_rel(u, v, tol), "{name}[{k}]: {u} vs {v}");
        }
    }
    assert!(close_rel(a.total_reserve, b.total_reserve, tol));
    assert!(close_rel(a.total_mse, b.total_mse, tol));
    assert!(close_rel(
        a.total_standard_error,
        b.total_standard_error,
        tol
    ));
}

fn zero_row_triangle() -> Triangle {
    Triangle::try_from_upper_rows(&[
        &[100.0, 150.0, 180.0, 190.0, 195.0],
        &[0.0, 0.0, 0.0, 0.0],
        &[110.0, 160.0, 200.0],
        &[120.0, 170.0],
        &[130.0],
    ])
    .unwrap()
}

#[test]
fn options_reject_zero_to_positive_like_analyze_unless_masked() {
    let tri = Triangle::try_from_upper_rows(&[
        &[0.0, 50.0, 80.0, 90.0, 95.0],
        &[100.0, 150.0, 180.0, 190.0],
        &[110.0, 160.0, 200.0],
        &[120.0, 170.0],
        &[130.0],
    ])
    .unwrap();
    let expected = ReservingError::ZeroToPositiveDevelopment {
        origin: 0,
        from_dev: 0,
        to_dev: 1,
    };
    assert_eq!(analyze(&tri.view(), 1.0).unwrap_err(), expected);
    // Previously: Ok with reserve 259.49 (the pair was silently skipped).
    let unit = MackOptions::default().with_weights(vec![1.0; 25]);
    assert_eq!(
        analyze_with_options(&tri.view(), &unit).unwrap_err(),
        expected
    );
    for alpha in [0.0, 2.0] {
        assert_eq!(
            analyze_with_options(&tri.view(), &MackOptions::default().with_alpha(alpha))
                .unwrap_err(),
            expected
        );
    }
    // Masking the start cell is the explicit exclusion.
    let mut w = vec![1.0; 25];
    w[0] = 0.0;
    let masked =
        analyze_with_options(&tri.view(), &MackOptions::default().with_weights(w)).expect("masked");
    assert!(close_rel(
        masked.ldf[0],
        (150.0 + 160.0 + 170.0) / (100.0 + 110.0 + 120.0),
        1e-14
    ));
}

#[test]
fn options_with_unit_weights_reproduce_analyze_exactly() {
    let spec = MackTailSpec {
        tail_factor: 1.04,
        tail_sigma_sq: 2.5,
        tail_se: 0.01,
    };
    for tri in [raa(), genins(), mw2008(), zero_row_triangle()] {
        let n = tri.n_origins();
        for tail in [MackTailSpec::fixed(1.0), spec] {
            let base = analyze_with_tail_uncertainty(&tri.view(), tail).expect("analyze");
            let opts = MackOptions::default()
                .with_tail_spec(tail)
                .with_weights(vec![1.0; n * n]);
            let unit = analyze_with_options(&tri.view(), &opts).expect("options");
            assert_mack_eq(&unit, &base, 1e-12);
        }
    }
}

#[test]
fn unchecked_kernel_returns_nan_on_malformed_view() {
    let data = [1.0; 10];
    let bad = TriangleView {
        n_origins: 4,
        n_devs: 4,
        data: &data,
    };
    assert!(!bad.is_well_formed());
    let m = analyze_unchecked(&bad, 1.0);
    assert_eq!(m.ldf.len(), 3);
    assert_eq!(m.reserve.len(), 4);
    assert!(m.ldf.iter().chain(&m.standard_error).all(|v| v.is_nan()));
    assert!(m.total_reserve.is_nan() && m.total_standard_error.is_nan());
}

#[test]
fn sigma_extrapolation_propagates_non_finite_neighbour() {
    // Unchecked input with a negative start at link 2 makes σ²_2 NaN; the
    // single shared min-rule must propagate it to the extrapolated last link
    // instead of silently returning 0 (the old square-path behaviour).
    let data = [
        100.0, 150.0, -10.0, 20.0, 25.0, //
        110.0, 160.0, 170.0, 175.0, NA, //
        120.0, 170.0, 185.0, NA, NA, //
        130.0, 180.0, NA, NA, NA, //
        140.0, NA, NA, NA, NA,
    ];
    let view = TriangleView {
        n_origins: 5,
        n_devs: 5,
        data: &data,
    };
    let m = analyze_unchecked(&view, 1.0);
    assert!(m.sigma_sq[2].is_nan());
    assert!(m.sigma_sq[3].is_nan(), "sigma3 = {}", m.sigma_sq[3]);
    // The checked entry point rejects the negative cell outright.
    assert_eq!(analyze(&view, 1.0).unwrap_err(), ReservingError::Negative);
}

/// Mack (1999) / Murphy (1994) recursion under the alpha model
/// `Var(C_{k+1} | C_k) = σ²_k C_k^{2−α}`, `Var(f̂_k) = σ²_k / Σ_i C_{i,k}^α`:
/// `mse(Ĉ_{k+1}) = Ĉ_k^{2−α} σ²_k + Ĉ_k² Var(f̂_k) + f̂_k² mse(Ĉ_k)`.
fn alpha_recursive_origin_se(tri: &Triangle, m: &Mack, alpha: f64) -> Vec<f64> {
    let n = tri.n_origins();
    (0..n)
        .map(|i| {
            let start = n - 1 - i;
            let mut c = tri.get(i, start);
            let mut mse = 0.0;
            for k in start..(n - 1) {
                let s_alpha: f64 = (0..(n - 1 - k)).map(|r| tri.get(r, k).powf(alpha)).sum();
                mse = c.powf(2.0 - alpha) * m.sigma_sq[k]
                    + c * c * m.sigma_sq[k] / s_alpha
                    + m.ldf[k] * m.ldf[k] * mse;
                c *= m.ldf[k];
            }
            mse.sqrt()
        })
        .collect()
}

#[test]
fn alpha_zero_and_two_follow_chainladder_conventions() {
    let tri = raa();
    let n = tri.n_origins();
    // chainladder-python 0.9.2 `Development(average="simple" | "regression")`
    // LDFs on RAA (independent oracle): alpha = 0 is the simple average of
    // link ratios, alpha = 2 the zero-intercept OLS of C_{k+1} on C_k.
    let simple = [
        8.206099279541355,
        1.695894465809439,
        1.3145103085560856,
        1.182925612687387,
        1.1269622370881962,
        1.0433276371038955,
        1.0343554004888613,
        1.0179949927802037,
        1.0092165898617511,
    ];
    let regression = [
        2.217241161732642,
        1.56895156603115,
        1.2608889366948441,
        1.1619717188681509,
        1.0997074088014136,
        1.0405343848242203,
        1.032196150466565,
        1.0158883310105506,
        1.0092165898617511,
    ];
    for (alpha, want) in [(0.0, simple), (2.0, regression)] {
        let m = analyze_with_options(&tri.view(), &MackOptions::default().with_alpha(alpha))
            .expect("alpha");
        for k in 0..(n - 1) {
            assert!(close_rel(m.ldf[k], want[k], 1e-12), "alpha={alpha} k={k}");
        }
        // σ²_k = Σ C^α (F − f)² / (n_k − 1) on links with two or more pairs.
        for k in 0..(n - 2) {
            let nk = n - 1 - k;
            let ss: f64 = (0..nk)
                .map(|i| {
                    let c0 = tri.get(i, k);
                    c0.powf(alpha) * (tri.get(i, k + 1) / c0 - m.ldf[k]).powi(2)
                })
                .sum();
            assert!(close_rel(m.sigma_sq[k], ss / (nk - 1) as f64, 1e-12));
        }
        // Closed-form MSE equals the independent Mack (1999) recursion.
        let rec = alpha_recursive_origin_se(&tri, &m, alpha);
        for i in 0..n {
            assert!(
                close_rel(m.standard_error[i], rec[i], 1e-10),
                "alpha={alpha} origin {i}: {} vs {}",
                m.standard_error[i],
                rec[i]
            );
        }
    }
}

#[test]
fn alpha_results_scale_linearly_with_currency_unit() {
    // Rescaling every cell by c must scale reserves and standard errors by c
    // for any alpha (σ² ∝ c^α cancels against Ĉ^{−α} and Σ C^α).
    let tri = raa();
    let n = tri.n_origins();
    let c = 1000.0;
    let scaled = Triangle::try_new(n, n, tri.data().iter().map(|v| v * c).collect()).unwrap();
    for alpha in [0.0, 0.5, 1.0, 2.0] {
        let opts = MackOptions::default()
            .with_alpha(alpha)
            .with_weights(vec![1.0; n * n]);
        let a = analyze_with_options(&tri.view(), &opts).expect("base");
        let b = analyze_with_options(&scaled.view(), &opts).expect("scaled");
        assert!(close_rel(b.total_reserve, c * a.total_reserve, 1e-10));
        assert!(
            close_rel(b.total_standard_error, c * a.total_standard_error, 1e-10),
            "alpha={alpha}"
        );
        for i in 0..n {
            assert!(close_rel(
                b.standard_error[i],
                c * a.standard_error[i],
                1e-10
            ));
        }
    }
    // alpha = 1 through the generic path equals the default analysis.
    let one = analyze_with_options(
        &tri.view(),
        &MackOptions::default()
            .with_alpha(1.0)
            .with_weights(vec![1.0; n * n]),
    )
    .unwrap();
    let default = analyze_with_options(&tri.view(), &MackOptions::default()).unwrap();
    assert_mack_eq(&one, &default, 1e-12);
}

#[test]
fn mack_1999_tail_uncertainty_matches_recursive_calculation() {
    // Mack (1999) recursion, run independently of the closed form:
    //   per origin: mse(Ĉ_{k+1}) = Ĉ_k σ²_k + Ĉ_k² σ²_k / S_k + f_k² mse(Ĉ_k), then
    //   mse(Û) = Ĉ_n σ²_tail + Ĉ_n² se(f_tail)² + f_tail² mse(Ĉ_n);
    //   aggregate: the same recursion on T_k = Σ_active Ĉ_{i,k} with each
    //   origin entering at its latest diagonal (f̂_k is shared by all origins).
    let tri = raa();
    let n = tri.n_origins();
    let spec = MackTailSpec {
        tail_factor: 1.05,
        tail_sigma_sq: 1.8,
        tail_se: 0.02,
    };
    let m = analyze_with_tail_uncertainty(&tri.view(), spec).expect("mack 1999");
    let s_col: Vec<f64> = (0..(n - 1))
        .map(|k| (0..(n - 1 - k)).map(|i| tri.get(i, k)).sum())
        .collect();
    let step = |c: f64, mse: f64, k: usize| {
        c * m.sigma_sq[k] + c * c * m.sigma_sq[k] / s_col[k] + m.ldf[k] * m.ldf[k] * mse
    };
    let tail_step = |c: f64, mse: f64| {
        c * spec.tail_sigma_sq
            + c * c * spec.tail_se * spec.tail_se
            + spec.tail_factor * spec.tail_factor * mse
    };
    for i in 0..n {
        let start = n - 1 - i;
        let (mut c, mut mse) = (tri.get(i, start), 0.0);
        for k in start..(n - 1) {
            mse = step(c, mse, k);
            c *= m.ldf[k];
        }
        let se = tail_step(c, mse).sqrt();
        assert!(
            close_rel(m.standard_error[i], se, 1e-10),
            "origin {i}: {} vs {se}",
            m.standard_error[i]
        );
    }
    let (mut t, mut mse_t) = (0.0, 0.0);
    for k in 0..(n - 1) {
        t += tri.get(n - 1 - k, k);
        mse_t = step(t, mse_t, k);
        t *= m.ldf[k];
    }
    t += tri.get(0, n - 1);
    let total_se = tail_step(t, mse_t).sqrt();
    assert!(
        close_rel(m.total_standard_error, total_se, 1e-10),
        "{} vs {total_se}",
        m.total_standard_error
    );
    // The fixed-tail fit is the same recursion with σ²_tail = se_tail = 0.
    let fixed = analyze(&tri.view(), 1.05).unwrap();
    assert!(fixed.total_standard_error < m.total_standard_error);
}
