use reserving_kernels::Triangle;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::hertig::*;
struct TestRng(u64);

impl TestRng {
    fn from_seed(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn next_standard_normal(&mut self) -> f64 {
        let u1 = self.next_uniform();
        let u2 = self.next_uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[test]
fn analytical_moments_and_quantiles_match_monte_carlo_lognormal_links() {
    let tri = Triangle::try_from_upper_rows(&[
        &[100.0, 165.0, 200.0, 212.0, 218.0],
        &[120.0, 190.0, 238.0, 250.0],
        &[135.0, 222.0, 268.0],
        &[150.0, 240.0],
        &[160.0],
    ])
    .unwrap();

    // Process-only mode for direct MC verification of exact moments & quantiles.
    let opts = HertigOptions {
        include_parameter_error: false,
        policy: MonotonicityPolicy::Strict,
    };
    let h = analyze(&tri.view(), opts).unwrap();

    let mut rng = TestRng::from_seed(42);
    let n_sim = 40_000usize;
    let mut samples = Vec::with_capacity(n_sim);
    let origin = 4; // youngest origin develops through all 4 links
    for _ in 0..n_sim {
        let mut log_cdf = 0.0;
        for k in 0..4 {
            log_cdf += h.mu[k] + h.sigma_sq[k].sqrt() * rng.next_standard_normal();
        }
        samples.push(h.latest[origin] * log_cdf.exp_m1());
    }

    let mc_mean: f64 = samples.iter().sum::<f64>() / n_sim as f64;
    let mc_var: f64 =
        samples.iter().map(|&x| (x - mc_mean).powi(2)).sum::<f64>() / (n_sim as f64 - 1.0);
    samples.sort_by(f64::total_cmp);
    let mc_q90 = samples[(0.90 * n_sim as f64) as usize];

    assert!((mc_mean - h.reserve[origin]).abs() / h.reserve[origin] < 0.02);
    assert!((mc_var.sqrt() - h.standard_error[origin]).abs() / h.standard_error[origin] < 0.03);
    let exact_q90 = h.origin_reserve_quantile(origin, 0.90).unwrap();
    assert!((mc_q90 - exact_q90).abs() / exact_q90 < 0.02);
    assert!(h.skewness[origin] > 0.0);
}

#[test]
fn two_by_two_triangle_is_rejected_instead_of_zero_standard_error() {
    // One link ratio: σ² can be neither estimated nor extrapolated (was σ² = 0,
    // SE = 0 silently).
    let tri = Triangle::try_from_upper_rows(&[&[100.0, 150.0], &[110.0]]).unwrap();
    assert!(matches!(
        analyze(&tri.view(), HertigOptions::default()),
        Err(ReservingError::InvalidParameter(_))
    ));
    let tri3 = Triangle::try_from_upper_rows(&[&[100.0, 150.0, 160.0], &[110.0, 170.0], &[120.0]])
        .unwrap();
    let r = analyze(&tri3.view(), HertigOptions::default()).unwrap();
    // 3x3: the single-ratio last link copies link 0's variance (Mack's rule).
    assert_eq!(r.sigma_sq[1], r.sigma_sq[0]);
    assert!(r.total_standard_error > 0.0);
}
