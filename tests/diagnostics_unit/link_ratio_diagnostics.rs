use reserving_kernels::deterministic::ldf::DevelopmentFactorEngine;
use reserving_kernels::deterministic::ldf::LdfSelectionMethod;
use reserving_kernels::diagnostics::link_ratio_diagnostics::*;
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
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
}

fn vw(t: &TriangleView<'_>, dev: usize) -> LinkRatioDiagnostics {
    diagnose_link(t, dev, LdfSelectionMethod::VolumeWeighted).expect("diagnose")
}

#[test]
fn diagnose_link_reports_core_statistics() {
    let tri = triangle_4x4();
    let diagnostics = vw(&tri.view(), 0);

    assert_eq!(diagnostics.dev_age, 0);
    assert_eq!(diagnostics.n_obs, 3);
    assert_eq!(diagnostics.n_pairs, 3);
    assert!(close(diagnostics.simple_average, (1.5 + 1.5 + 1.4) / 3.0));
    assert!(close(diagnostics.volume_weighted, 5400.0 / 3700.0));
    assert!(close(diagnostics.median, 1.5));
    assert!(close(diagnostics.min, 1.4));
    assert!(close(diagnostics.max, 1.5));
    assert_eq!(diagnostics.leave_one_out_factors.len(), 3);
}

#[test]
fn leave_one_out_highlights_high_leverage_origin() {
    let tri = triangle_4x4();
    let diagnostics = vw(&tri.view(), 0);

    assert_eq!(diagnostics.high_leverage_origin, Some(2));
    assert!(
        diagnostics
            .leave_one_out_factors
            .iter()
            .all(|value| value.is_finite())
    );
}

#[test]
fn method_specific_selected_factor_changes_with_selector() {
    let tri = triangle_4x4();
    let simple = diagnose_link(&tri.view(), 0, LdfSelectionMethod::SimpleAverage).expect("simple");
    let volume = vw(&tri.view(), 0);

    assert!(simple.selected_factor.is_finite());
    assert!(volume.selected_factor.is_finite());
    assert_ne!(simple.selected_factor, volume.selected_factor);
}

#[test]
fn zero_denominator_row_matches_engine_volume_weighted() {
    // Origin 2 has C_{2,0} = 0 -> 50: it has no individual ratio but its
    // numerator mass enters the classical volume-weighted factor.
    #[rustfmt::skip]
    let tri = Triangle::try_new(4, 4, vec![
        100.0, 150.0, 170.0, 180.0,
        120.0, 180.0, 200.0, f64::NAN,
          0.0,  50.0, f64::NAN, f64::NAN,
        140.0, f64::NAN, f64::NAN, f64::NAN,
    ]).unwrap();
    let engine = DevelopmentFactorEngine::volume_weighted(&tri.view(), 1.0).expect("engine");
    let diag = diagnose_all(&tri.view(), LdfSelectionMethod::VolumeWeighted).expect("diag");
    for (d, &f) in diag.iter().zip(&engine.ldfs) {
        assert_eq!(d.volume_weighted.to_bits(), f.to_bits());
        assert_eq!(d.selected_factor.to_bits(), f.to_bits());
    }
    // (150 + 180 + 50) / (100 + 120 + 0) = 380 / 220, not 330 / 220.
    assert!(close(diag[0].volume_weighted, 380.0 / 220.0));
    assert_eq!(diag[0].n_obs, 2);
    assert_eq!(diag[0].n_pairs, 3);
    assert_eq!(diag[0].leave_one_out_factors.len(), 3);
    assert!(close(diag[0].leave_one_out_factors[2], 330.0 / 220.0));
}

#[test]
fn selected_method_requires_explicit_factors() {
    let tri = triangle_4x4();
    assert!(matches!(
        diagnose_link(&tri.view(), 0, LdfSelectionMethod::Selected),
        Err(ReservingError::InvalidParameter(_))
    ));
    assert!(matches!(
        diagnose_all(&tri.view(), LdfSelectionMethod::Selected),
        Err(ReservingError::InvalidParameter(_))
    ));
    let manual = diagnose_all_selected(&tri.view(), &[1.45, 1.12, 1.05]).expect("manual");
    assert_eq!(manual.len(), 3);
    assert!(close(manual[0].selected_factor, 1.45));
    assert!(
        manual[0]
            .leave_one_out_factors
            .iter()
            .all(|&f| close(f, 1.45))
    );
    assert_eq!(manual[0].high_leverage_origin, None);
    assert_eq!(
        diagnose_all_selected(&tri.view(), &[1.45]),
        Err(ReservingError::ShapeMismatch)
    );
}
