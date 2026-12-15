//! The observed prefixes of an owned triangle are part of its input.
use reserving_kernels::prelude::*;

fn sample(counts: &[usize]) -> Triangle {
    let rows = [
        [100., 145., 170., 185.],
        [115., 170., 203., 231.],
        [138., 194., 219., 240.],
        [126., 185., 212., 243.],
    ];
    let rows: Vec<_> = rows.iter().zip(counts).map(|(r, &n)| &r[..n]).collect();
    Triangle::from_rows(&rows).unwrap()
}

fn check_layout(counts: &[usize], expected: ReservingError) {
    let t = sample(counts);
    let regular = sample(&[4, 3, 2, 1]);
    let premium = vec![350.; t.n_origins()];
    let f = regular.ldfs(LdfSelectionMethod::VolumeWeighted).unwrap();
    let mut failures = Vec::new();
    macro_rules! rejects {
        ($($call:expr),* $(,)?) => {
            $(match $call.err() {
                Some(error) if error == expected => {},
                actual => failures.push((stringify!($call), actual)),
            })*
        };
    }
    rejects!(
        t.generalized_cape_cod(&f, &premium, 0.8),
        t.fit_odp(),
        t.exhibit(None, None, 1.),
        t.merz_wuthrich(),
        t.murphy(),
        t.hertig(),
        t.kalman(),
        t.clark_ldf(&ClarkOptions::default()),
        t.clark_cape_cod(&premium, &ClarkOptions::default()),
        t.ptf(&PtfOptions::default()),
        t.incremental_additive(&premium),
        t.mack_bf(APriori::Ultimates(&premium), &premium),
        t.bootstrap_odp().iterations(3).run(),
        t.bootstrap_odp().iterations(3).run_cdr(),
        t.bootstrap_odp().iterations(3).run_one_year_runoff(),
        SynchronizedBootstrap::new(&[&regular, &t])
            .iterations(3)
            .run(),
        t.diagnostics().mack_variance(),
    );
    for (paid, incurred) in [(&t, &regular), (&regular, &t), (&t, &t)] {
        rejects!(
            paid.paid_incurred_chain(incurred),
            MunichChainLadder::new(paid, incurred).run(),
            paid.diagnostics().case_reserves(incurred),
            paid.diagnostics().reconcile_incurred(incurred, 1.0),
        );
    }
    assert!(
        failures.is_empty(),
        "expected {expected:?}, got {failures:#?}"
    );
}

#[test]
fn extra_observations_are_not_treated_as_padding() {
    check_layout(&[4, 4, 2, 1], ReservingError::ShapeMismatch);
}

#[test]
fn missing_observations_are_a_layout_error() {
    check_layout(&[4, 2, 2, 1], ReservingError::ShapeMismatch);
}

#[test]
fn rectangular_inputs_require_a_compatible_method() {
    check_layout(&[4, 4, 2], ReservingError::NotSquare);
}

#[test]
fn projections_and_diagnostics_use_the_same_maturities() {
    for counts in [&[4, 4, 2, 1][..], &[4, 2, 2, 1], &[4, 4, 2]] {
        let t = sample(counts);
        let n: usize = counts.iter().sum();
        let expected: Vec<_> = counts.iter().map(|&i| i - 1).collect();
        let f = t.ldfs(LdfSelectionMethod::VolumeWeighted).unwrap();
        let premium = vec![350.; t.n_origins()];
        assert_eq!(t.chain_ladder().unwrap().latest_dev, expected);
        assert_eq!(
            t.bf(&f, APriori::Ultimates(&premium)).unwrap().latest_dev,
            expected
        );
        assert!(t.mack().is_ok());
        assert!(t.brosius().is_ok());
        let d = t.diagnostics();
        let health = d.health();
        assert_eq!(health.observed_count, n);
        assert_eq!(health.missing_count, 0);
        assert_eq!(health.latest_diagonal, t.latest_diagonal());
        let diag = d.cape_cod(&f, &premium).unwrap();
        assert_eq!(diag.latest_dev, expected);
        assert_eq!(diag.elr, t.cape_cod(&f, &premium).unwrap().elr);
        assert_eq!(d.actual_expected(&f).len(), n - counts.len());
        let links = d.link_ratios(LdfSelectionMethod::VolumeWeighted).unwrap();
        for (j, link) in links.iter().enumerate() {
            assert_eq!(link.n_pairs, counts.iter().filter(|&&c| c > j + 1).count());
            assert_eq!(link.selected_factor, f.ldfs[j]);
        }
        assert!(d.try_mack_calendar_year_test().is_err());
        assert_eq!(d.mack_calendar_year_test().diagonals, []);
        let periods: Vec<_> = (0..t.data().len()).map(|i| i / 4 + i % 4).collect();
        assert!(d.mack_calendar_year_test_with_periods(&periods).is_ok());
    }
}

#[test]
fn extra_link_enters_calendar_standardization_and_correlation() {
    let t = sample(&[4, 4, 2, 1]);
    let f = t.ldfs(LdfSelectionMethod::VolumeWeighted).unwrap();
    let d = t.diagnostics();
    let residual = 231. - 203. * f.ldfs[2];
    let sigma = ((185. - 170. * f.ldfs[2]).powi(2) / 170. + residual.powi(2) / 203.).sqrt();
    let expected = residual / (sigma * 203_f64.sqrt());
    assert!((d.calendar_effect(&f).calendar_scores[4] - expected).abs() < 1e-12);
    assert_eq!(d.mack_correlation_test().by_link[1].n_pairs, 2);
    // The caller can still explicitly request raw square geometry.
    assert_eq!(t.view().latest_observed()[1], 203.);
}
