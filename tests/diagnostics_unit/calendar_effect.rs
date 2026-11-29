use reserving_kernels::diagnostics::calendar_effect::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::types::Triangle;

fn triangle_4x4() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        1000.0, 1500.0, 1700.0, 1800.0,
        1200.0, 1800.0, 2000.0, f64::NAN,
        1500.0, 2100.0, f64::NAN, f64::NAN,
        1800.0, f64::NAN, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(4, 4, data).unwrap()
}

#[test]
fn diagnoses_calendar_bias_surface() {
    let diagnostics = diagnose(&triangle_4x4().view(), &[1.5, 1.2, 1.1]);
    assert_eq!(diagnostics.calendar_scores.len(), 7);
    assert!(diagnostics.diagonal_bias_score >= 0.0);
    assert!((0.0..=1.0).contains(&diagnostics.p_value));
    assert!(diagnostics.degrees_of_freedom > 0);
    assert!(diagnostics.strongest_calendar.is_some());
}

fn shocked_triangle(shocked: bool) -> Triangle {
    // 8x8 triangle with base development plus small deterministic jitter;
    // optionally a +25% shock on the last two calendar diagonals and a
    // −10% shock on early diagonals.
    let n = 8usize;
    let base = [2.0, 1.5, 1.25, 1.15, 1.10, 1.05, 1.02];
    let mut data = vec![f64::NAN; n * n];
    for i in 0..n {
        let mut c = 1000.0 + 37.0 * i as f64;
        data[i * n] = c;
        for j in 1..(n - i) {
            let cal = i + j;
            let jitter = 1.0 + 0.01 * ((i * 7 + j * 3) % 5) as f64;
            let shock = match (shocked, cal) {
                (true, c) if c >= n - 2 => 1.25,
                (true, c) if c <= 3 => 0.90,
                _ => 1.0,
            };
            c *= base[j - 1] * shock * jitter;
            data[i * n + j] = c;
        }
    }
    Triangle::try_new(n, n, data).unwrap()
}

#[test]
fn calendar_shock_lowers_p_value_below_five_percent() {
    let p_value = |tri: &Triangle| {
        let ldfs = reserving_kernels::deterministic::ldf::volume_weighted(&tri.view());
        diagnose(&tri.view(), &ldfs).p_value
    };
    let shocked = p_value(&shocked_triangle(true));
    let clean = p_value(&shocked_triangle(false));
    assert!(shocked < 0.05, "shocked p={shocked}");
    assert!(clean > shocked, "clean p={clean} shocked p={shocked}");
}
