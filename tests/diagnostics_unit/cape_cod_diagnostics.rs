use reserving_kernels::deterministic::ldf::DevelopmentFactorEngine;
use reserving_kernels::diagnostics::cape_cod_diagnostics::*;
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

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + b.abs())
}

#[test]
fn used_up_premium_multiplies_originwise() {
    let premium = [1000.0, 1200.0, 1400.0];
    let reported = [1.0, 0.8, 0.5];
    let used = used_up_premium(&premium, &reported).expect("used premium");

    assert_eq!(used, vec![1000.0, 960.0, 700.0]);
}

#[test]
fn leave_one_out_elr_recomputes_totals() {
    let latest = [180.0, 120.0, 100.0];
    let used = [90.0, 60.0, 50.0];
    let leave_one_out = cape_cod_elr_leave_one_out(&latest, &used).expect("leave one out");

    assert_eq!(leave_one_out.len(), 3);
    assert!(close(leave_one_out[0], (220.0_f64) / 110.0));
    assert!(close(leave_one_out[1], (280.0_f64) / 140.0));
    assert!(close(leave_one_out[2], (300.0_f64) / 150.0));
}

#[test]
fn credibility_score_penalizes_used_premium_concentration() {
    let balanced = cape_cod_elr_credibility_score(&[100.0, 100.0, 100.0], 0.9).expect("balanced");
    let concentrated =
        cape_cod_elr_credibility_score(&[290.0, 5.0, 5.0], 0.9).expect("concentrated");

    assert!(balanced <= 0.9);
    assert!(concentrated < balanced);
}

#[test]
fn diagnose_returns_elr_breakdown_and_stability() {
    let triangle = triangle_4x4();
    let premium = [1000.0, 1100.0, 1200.0, 1300.0];
    let factors = DevelopmentFactorEngine::volume_weighted(&triangle.view(), 1.0).expect("factors");

    let diagnostics = diagnose(&triangle.view(), &factors, &premium).expect("diagnostics");

    assert_eq!(diagnostics.latest.len(), 4);
    assert_eq!(diagnostics.used_premium.len(), 4);
    assert_eq!(diagnostics.elr_by_origin.len(), 4);
    assert_eq!(diagnostics.leave_one_out_elr.len(), 4);
    assert!(diagnostics.elr.is_finite());
    assert!(diagnostics.stability_score.is_finite());
    assert!(diagnostics.credibility_score.is_finite());
    assert!(diagnostics.stability_score > 0.0);
    assert!(diagnostics.stability_score <= 1.0);
    assert!(diagnostics.credibility_score > 0.0);
    assert!(diagnostics.credibility_score <= diagnostics.stability_score);
    assert!(close(
        diagnostics.total_used_premium,
        diagnostics.used_premium.iter().sum()
    ));
    assert!(close(
        diagnostics.expected_ultimate[0],
        premium[0] * diagnostics.elr
    ));
    assert!(diagnostics.high_leverage_origin.is_some());
}

#[test]
fn rejects_invalid_reported_percentage() {
    let premium = [1000.0];
    let reported = [1.2];

    assert_eq!(
        used_up_premium(&premium, &reported),
        Err(ReservingError::InvalidMaturity {
            index: 0,
            value: 1.2
        })
    );
}
