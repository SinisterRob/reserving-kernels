#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::reserve_rollforward::*;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + b.abs())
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
