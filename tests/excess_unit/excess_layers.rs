use reserving_kernels::excess::excess_layers::*;
#[allow(unused_imports)]
use reserving_kernels::prelude::*;

#[test]
fn first_layer_matches_reference_values() {
    for (sigma, reference) in [(0.55, 78_331.62), (1.00, 61_707.51), (1.55, 43_833.97)] {
        let model = LognormalLayerModel::try_new(100_000.0, sigma).expect("model");
        assert!((model.exact_layer(0.0, 100_000.0) - reference).abs() < 0.03);
    }
}

#[test]
fn layer_width_and_tail_change_relativities() {
    let mut previous_ratio = 1.0;
    for sigma in [0.55, 1.00, 1.55] {
        let model = LognormalLayerModel::try_new(100_000.0, sigma).expect("model");
        let lower = model.exact_layer(0.0, 100_000.0);
        assert_eq!(model.exact_layer(100_000.0, 100_000.0), 0.0);
        assert_eq!(model.exact_layer(100_000.0, 50_000.0), 0.0);
        let mut previous_upper = 0.0;
        for top in (150_000..=750_000).step_by(25_000) {
            let upper = model.exact_layer(100_000.0, f64::from(top));
            assert!(upper > previous_upper);
            assert!(lower + upper <= model.mean());
            previous_upper = upper;
        }
        let ratio = 1.0 + model.exact_layer(100_000.0, 350_000.0) / lower;
        assert!(ratio > previous_ratio);
        previous_ratio = ratio;
    }
}

#[test]
fn fixed_seed_simulation_agrees_with_limited_expectations() {
    for sigma in [0.55, 1.00, 1.55] {
        let model = LognormalLayerModel::try_new(100_000.0, sigma).expect("model");
        let sampler = LognormalLayerSampler::try_new(model, 65_536, 2026).expect("sampler");
        for top in (150_000..=750_000).step_by(50_000) {
            let exact = model.exact_layer(100_000.0, f64::from(top));
            let simulated = sampler.simulated_layer(100_000.0, f64::from(top));
            assert!(
                (exact - simulated).abs() < 1_000.0,
                "sigma {sigma}, top {top}: {exact} vs. {simulated}"
            );
        }
    }
}

#[test]
fn exceedance_and_pdf_are_consistent() {
    let model = LognormalLayerModel::try_new(100_000.0, 1.0).expect("model");
    let p_att = model.exceedance_prob(100_000.0);
    let p_top = model.exceedance_prob(350_000.0);
    assert!(p_att > 0.0 && p_att < 1.0);
    assert!(p_top > 0.0 && p_top < p_att);
    assert_eq!(model.exceedance_prob(0.0), 1.0);
    assert_eq!(model.pdf(0.0), 0.0);
    assert!(model.pdf(50_000.0) > 0.0);
    let dx = 1_000.0;
    let area: f64 = (0..2_000)
        .map(|i| model.pdf((f64::from(i) + 0.5) * dx) * dx)
        .sum();
    assert!(area > 0.95 && area <= 1.001, "area={area}");
}

#[test]
fn validates_model_and_sampler_inputs() {
    assert_eq!(
        LognormalLayerModel::try_new(0.0, 1.0),
        Err(ReservingError::NonPositive("ground-up mean"))
    );
    assert_eq!(
        LognormalLayerModel::try_new(100_000.0, -0.5),
        Err(ReservingError::NonPositive("lognormal sigma"))
    );
    let model = LognormalLayerModel::try_new(100_000.0, 1.0).expect("model");
    assert!(LognormalLayerSampler::try_new(model, 1, 42).is_err());
}

#[test]
fn layer_spec_rejects_inverted_layers_and_unlimited_layer_uses_direct_excess() {
    assert!(LayerSpec::from_attachment_top(500.0, 100.0).is_err());
    let zero_width = LayerSpec::from_attachment_top(100.0, 100.0).unwrap();
    assert_eq!(zero_width.limit, 0.0);

    let model = LognormalLayerModel::try_new(100_000.0, 1.0).unwrap();
    // Unlimited layer equals the limit of very wide finite layers.
    for att in [0.0, 1e5, 1e7] {
        let unlimited = model.exact_layer(att, f64::INFINITY);
        let wide = model.exact_layer(att, 1e15);
        assert!(
            (unlimited - wide).abs() <= 1e-9 * unlimited.max(1e-300),
            "att={att}: {unlimited} vs {wide}"
        );
    }
    // Deep attachment keeps relative precision instead of cancelling to 0.
    let deep = model.exact_layer(5e7, f64::INFINITY);
    assert!(deep > 0.0 && deep.is_finite());
}
