#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::preprocessing::triangle::*;
use reserving_kernels::types::Triangle;

#[test]
fn latest_diagonal_conversions_and_age_to_age_work() {
    let tri = Triangle::try_from_upper_rows(&[&[100.0, 150.0, 180.0], &[120.0, 180.0], &[140.0]])
        .expect("triangle");
    let v = tri.view();
    assert_eq!(latest_diagonal(&v), vec![180.0, 180.0, 140.0]);
    assert!((age_to_age(&v, 0, 0) - 1.5).abs() < 1e-12);
    assert!((age_to_age(&v, 0, 1) - 1.2).abs() < 1e-12);
    assert!(age_to_age(&v, 2, 0).is_nan());
    assert_eq!(link_count(3, 0), 2);
    assert_eq!(link_count(3, 1), 1);
    assert_eq!(link_count(3, 2), 0);
    assert_eq!(link_count(3, usize::MAX), 0);
    assert_eq!(link_count(usize::MAX, usize::MAX - 1), 0);

    let inc = cumulative_to_incremental(&v);
    let inc_view = TriangleView {
        n_origins: 3,
        n_devs: 3,
        data: &inc,
    };
    let roundtrip = incremental_to_cumulative(&inc_view);
    assert_eq!(
        v,
        TriangleView {
            n_origins: 3,
            n_devs: 3,
            data: &roundtrip,
        }
    );
}
