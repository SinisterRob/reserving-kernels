#[allow(unused_imports)]
use reserving_kernels::prelude::*;
use reserving_kernels::subannual::grid::*;

fn age(grid: &AsymmetricAgeGrid, i: usize, j: usize) -> f64 {
    grid.cell_age(i, j).unwrap_or(f64::NAN)
}

fn avg_age(grid: &AsymmetricAgeGrid, i: usize, j: usize) -> f64 {
    grid.cell_average_age(i, j).unwrap_or(f64::NAN)
}

#[test]
fn annual_by_semiannual_grid_with_6m_stub() {
    // 4 annual origins × 8 semiannual devs, valued at 6 months into AY 3 (month 42).
    let grid = asymmetric_age_grid(4, 8, 12.0, 6.0, 6.0, Some(6.0)).expect("grid");
    assert!((grid.stride_ratio - 2.0).abs() < 1e-12);
    assert_eq!(grid.observed_counts, vec![7, 5, 3, 1]);
    assert!((grid.valuation_month - 42.0).abs() < 1e-12);
    // Latest origin is a 6m stub -> age 6m, avg claim age 3m.
    assert!((age(&grid, 3, 0) - 6.0).abs() < 1e-12);
    assert!((avg_age(&grid, 3, 0) - 3.0).abs() < 1e-12);
    // AY 2 at latest valuation (18m) -> full 12m origin -> avg claim age 12m.
    assert!((age(&grid, 2, 2) - 18.0).abs() < 1e-12);
    assert!((avg_age(&grid, 2, 2) - 12.0).abs() < 1e-12);
    // Unobserved and out-of-bounds cells are `None`, never a panic.
    assert_eq!(grid.cell_age(3, 1), None);
    assert_eq!(grid.cell_age(4, 0), None);
    assert_eq!(grid.cell_age(0, 8), None);
    assert!(!grid.is_observed(0, 8));
    assert!(!grid.is_observed(9, 0));
}

#[test]
fn calendar_diagonals_align_stride_2_to_1() {
    let grid = asymmetric_age_grid(3, 6, 12.0, 6.0, 6.0, None).expect("grid");
    let map = calendar_diagonal_index(&grid).expect("cal map");
    // AY 0 at 18m (dev 2) and AY 1 at 6m (dev 0) are both valued at calendar month 18.
    assert_eq!(map.diagonal_of(0, 2), map.diagonal_of(1, 0));
    // AY 0 at 30m (dev 4), AY 1 at 18m (dev 2), AY 2 at 6m (dev 0) share month 30.
    assert_eq!(map.diagonal_of(0, 4), map.diagonal_of(1, 2));
    assert_eq!(map.diagonal_of(1, 2), map.diagonal_of(2, 0));
    // `dev >= n_devs` must not alias into the next row.
    assert_eq!(map.diagonal_of(0, 6), None);
    assert!(map.validate().is_ok());
}

#[test]
fn stub_average_age_uniform_and_weighted() {
    assert!((stub_average_age(6.0, 6.0).unwrap() - 3.0).abs() < 1e-12);
    assert!((stub_average_age(6.0, 12.0).unwrap() - 3.0).abs() < 1e-12);
    assert!((stub_average_age(12.0, 12.0).unwrap() - 6.0).abs() < 1e-12);
    assert!((stub_average_age(18.0, 12.0).unwrap() - 12.0).abs() < 1e-12);

    // Uniform weights across 6 monthly slices should match uniform stub_average_age(6, 6) = 3.0.
    let w = [1.0; 6];
    let avg = stub_average_age_weighted(6.0, 1.0, &w).unwrap();
    assert!((avg - 3.0).abs() < 1e-12);
}
