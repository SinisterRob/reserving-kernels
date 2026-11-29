#[allow(unused_imports)]
use reserving_kernels::prelude::*;

#[test]
fn higham_leaves_valid_correlation_unchanged() {
    let c = [1.0, 0.3, 0.3, 1.0];
    let res = nearest_correlation_matrix(&c, 2, &HighamOptions::default()).expect("higham");
    assert!(res.frobenius_distance < 1e-12);
    assert_eq!(res.iterations, 1);
}
