#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::reserve_rollforward::*;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
}

#[test]
fn reserve_change_overflow_is_rejected_at_every_level() {
    let large = f64::MAX;
    assert_eq!(
        rollforward(0.0, large, large, 0.0),
        Err(ReservingError::NotFinite)
    );
    assert_eq!(
        rollforward_by_origin(&[0.0], &[large], &[large], &[0.0]),
        Err(ReservingError::NotFinite)
    );
    let row = rollforward(0.0, large / 2.0, large / 2.0, 0.0).unwrap();
    assert_eq!(row.change_in_reserve, large);
    assert_eq!(
        aggregate_rollforward(&[row.clone(), row]),
        Err(ReservingError::NotFinite)
    );
}

#[test]
fn scalar_rollforward_balances() {
    let row = rollforward(1000.0, 1100.0, 600.0, 700.0).expect("rollforward");

    assert!(close(row.paid_or_reported_activity, 100.0));
    assert!(close(row.change_in_ultimate, 100.0));
    assert!(close(row.old_reserve, 400.0));
    assert!(close(row.new_reserve, 400.0));
    assert!(close(row.change_in_reserve, 0.0));
}

#[test]
fn origin_and_aggregate_rollforward_match() {
    let rows = rollforward_by_origin(
        &[1000.0, 800.0],
        &[1100.0, 760.0],
        &[600.0, 500.0],
        &[700.0, 540.0],
    )
    .expect("rows");
    let total = aggregate_rollforward(&rows).expect("aggregate");

    assert_eq!(rows.len(), 2);
    assert!(close(total.old_ultimate, 1800.0));
    assert!(close(total.new_ultimate, 1860.0));
    assert!(close(total.old_reserve, 700.0));
    assert!(close(total.new_reserve, 620.0));
    assert!(close(total.change_in_reserve, -80.0));
}

#[test]
fn rollforward_rejects_shape_mismatch() {
    assert_eq!(
        rollforward_by_origin(&[1.0, 2.0], &[1.0], &[1.0, 2.0], &[1.0, 2.0]),
        Err(ReservingError::ShapeMismatch)
    );
}

#[test]
fn between_valuations_accepts_a_new_origin_with_zero_opening_position() {
    let prior = Triangle::from_rows(&[&[100.0, 160.0][..], &[120.0][..]]).unwrap();
    let current = Triangle::from_rows(&[
        &[100.0, 160.0, 170.0][..],
        &[120.0, 190.0][..],
        &[130.0][..],
    ])
    .unwrap();
    let prior_cl = prior.chain_ladder().unwrap();
    let current_cl = current.chain_ladder().unwrap();
    let report = ReserveRollForward::between(&prior, &prior_cl, &current, &current_cl).unwrap();
    assert_eq!(report.by_origin.len(), 3);
    let new_origin = &report.by_origin[2];
    assert_eq!(new_origin.old_ultimate, 0.0);
    assert_eq!(new_origin.old_latest, 0.0);
    assert_eq!(new_origin.new_latest, 130.0);
    for row in report
        .by_origin
        .iter()
        .chain(std::iter::once(&report.total))
    {
        let lhs = row.old_reserve + row.change_in_ultimate - row.paid_or_reported_activity;
        assert!((lhs - row.new_reserve).abs() < 1e-9);
    }
    // Dropping an origin is still a shape error.
    assert!(ReserveRollForward::between(&current, &current_cl, &prior, &prior_cl).is_err());
}
