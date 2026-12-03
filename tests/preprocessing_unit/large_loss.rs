#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::large_loss::*;

fn triangle_3x3() -> Triangle {
    #[rustfmt::skip]
    let data = vec![
        100.0, 250.0, 500.0,
        120.0, 400.0, f64::NAN,
        140.0, f64::NAN, f64::NAN,
    ];
    Triangle::try_new(3, 3, data).unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
}

#[test]
fn triangle_transforms_keep_cells_beyond_the_anti_diagonal_and_ragged_shapes() {
    // Square shape whose second row is observed past the anti-diagonal.
    let tri = Triangle::from_rows(&[
        &[100.0, 150.0, 170.0][..],
        &[110.0, 168.0, 190.0][..],
        &[120.0][..],
    ])
    .unwrap();
    let capped = tri.cap(1e9).unwrap();
    assert_eq!(capped.observed_counts(), &[3, 3, 1]);
    assert_eq!(capped.get(1, 2), 190.0);
    assert_eq!(capped, tri.clone().with_monotonicity(tri.monotonicity()));
    let cl_before = tri.chain_ladder().unwrap().total_ultimate();
    let cl_after = capped.chain_ladder().unwrap().total_ultimate();
    assert!((cl_before - cl_after).abs() < 1e-9);

    let detrended = tri.detrend(&[1.0, 1.1, 1.2]).unwrap();
    assert_eq!(detrended.observed_counts(), &[3, 3, 1]);
    assert!(close(detrended.get(1, 2), 190.0 / 1.1));
    let back = detrended.retrend(&[1.0, 1.1, 1.2]).unwrap();
    assert!(close(back.get(1, 2), 190.0));

    // Rectangular (more origins than development ages) is accepted too.
    let rect = Triangle::from_rows(&[
        &[100.0, 150.0][..],
        &[110.0, 160.0][..],
        &[120.0, 170.0][..],
        &[130.0][..],
    ])
    .unwrap();
    let layered = rect
        .layer(LayerSpec::from_attachment_limit(100.0, 50.0).unwrap())
        .unwrap();
    assert_eq!(layered.observed_counts(), &[2, 2, 2, 1]);
    assert!(close(layered.get(2, 1), 50.0));
    assert!(close(rect.excess(100.0).unwrap().get(3, 0), 30.0));
    assert!(
        rect.detrend(&[1.0, 1.0, 1.0]).is_err(),
        "factor count must match origins"
    );
    assert!(
        rect.detrend(&[1.0, 1.0, 0.0, 1.0]).is_err(),
        "factors must be positive"
    );
}

#[test]
fn caps_triangle_cells() {
    let triangle = triangle_3x3();
    let capped = cap_triangle(&triangle.view(), 300.0).expect("cap");

    assert!(close(capped.data()[0], 100.0));
    assert!(close(capped.data()[1], 250.0));
    assert!(close(capped.data()[2], 300.0));
    assert!(close(capped.data()[4], 300.0));
}

#[test]
fn builds_excess_and_layer_triangles() {
    let triangle = triangle_3x3();
    let excess = excess_triangle(&triangle.view(), 200.0).expect("excess");
    let layer = layer_triangle(&triangle.view(), 200.0, 150.0).expect("layer");

    assert!(close(excess.data()[0], 0.0));
    assert!(close(excess.data()[2], 300.0));
    assert!(close(layer.data()[1], 50.0));
    assert!(close(layer.data()[2], 150.0));
}

#[test]
#[allow(deprecated)]
fn addback_combines_triangles_cellwise() {
    let triangle = triangle_3x3();
    let removed = large_loss_removed_triangle(&triangle.view(), 300.0).expect("removed");
    let excess = excess_triangle(&triangle.view(), 300.0).expect("excess");
    let restored = large_loss_addback(&removed.view(), &excess.view()).expect("restored");

    for (left, right) in triangle.data().iter().zip(restored.data().iter()) {
        if left.is_nan() {
            assert!(right.is_nan());
        } else {
            assert!(close(*left, *right));
        }
    }
}

/// Two origins, three claims. AY0: claims A (big) and B (small); AY1: C.
fn claims() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    (vec![200.0, 900.0], vec![50.0, 80.0], vec![120.0])
}

#[test]
fn claim_level_split_limits_each_claim_before_aggregation() {
    let (a, b, c) = claims();
    let histories = [
        ClaimHistory {
            origin: 0,
            cumulative: &a,
        },
        ClaimHistory {
            origin: 0,
            cumulative: &b,
        },
        ClaimHistory {
            origin: 1,
            cumulative: &c,
        },
    ];
    let split = aggregate_claims_split(&histories, 2, 500.0).expect("split");
    // AY0 dev1 limited = min(900, 500) + min(80, 500) = 580; excess = 400.
    assert!(close(split.limited.data()[0], 250.0));
    assert!(close(split.limited.data()[1], 580.0));
    assert!(close(split.excess.data()[1], 400.0));
    assert!(close(split.limited.data()[2], 120.0));
    assert!(split.limited.data()[3].is_nan());
    assert_eq!(split.n_claims_exceeding, 1);

    // The naive aggregate cap would wrongly cap AY0 at 500 (losing 80 of
    // non-large loss): ground-up aggregate is [250, 980; 120].
    let aggregate = Triangle::try_new(2, 2, vec![250.0, 980.0, 120.0, f64::NAN]).unwrap();
    let naive = cap_triangle(&aggregate.view(), 500.0).expect("naive");
    assert!(close(naive.data()[1], 500.0));
    assert!(naive.data()[1] < split.limited.data()[1]);

    // Friedland aggregate API: aggregate − excess == claim-level limited,
    // and limited + excess reproduces the ground-up aggregate.
    let removed =
        remove_large_loss_excess(&aggregate.view(), &split.excess.view()).expect("removed");
    let restored = large_loss_addback(&removed.view(), &split.excess.view()).expect("add");
    for k in [0, 1, 2] {
        assert!(close(removed.data()[k], split.limited.data()[k]));
        assert!(close(restored.data()[k], aggregate.data()[k]));
    }
}

#[test]
fn excess_larger_than_aggregate_is_rejected() {
    let aggregate = Triangle::try_new(2, 2, vec![100.0, 150.0, 80.0, f64::NAN]).unwrap();
    let excess = Triangle::try_new(2, 2, vec![0.0, 200.0, 0.0, f64::NAN]).unwrap();
    assert_eq!(
        remove_large_loss_excess(&aggregate.view(), &excess.view()),
        Err(ReservingError::Negative)
    );
}

#[test]
fn claim_split_validates_shapes_and_limit() {
    let bad = [1.0, 2.0, 3.0];
    let histories = [ClaimHistory {
        origin: 0,
        cumulative: &bad,
    }];
    assert_eq!(
        aggregate_claims_split(&histories, 2, 10.0),
        Err(ReservingError::ShapeMismatch)
    );
    let ok = [1.0];
    let histories = [ClaimHistory {
        origin: 2,
        cumulative: &ok,
    }];
    assert_eq!(
        aggregate_claims_split(&histories, 2, 10.0),
        Err(ReservingError::ShapeMismatch)
    );
    assert_eq!(
        aggregate_claims_split(&[], 2, 0.0),
        Err(ReservingError::DivideByZero("limit"))
    );
}
