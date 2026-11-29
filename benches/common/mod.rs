//! Shared fixtures for the Criterion bench targets (`kernels`, `triangle_algebra`).

use std::time::Duration;

use criterion::Criterion;
use reserving_kernels::types::Triangle;

/// House-default seed for every stochastic benchmark.
pub const BENCH_SEED: u64 = 42069;

/// Returns the number of observed cells in an n×n upper-left (run-off) triangle.
pub const fn observed_cells(n: usize) -> u64 {
    (n * (n + 1) / 2) as u64
}

/// Returns the shared Criterion settings, tuned so the full `kernels` suite runs in about a
/// minute: short warm-up and measurement windows, 50 samples, 2% noise threshold.
pub fn criterion_config() -> Criterion {
    Criterion::default()
        .warm_up_time(Duration::from_millis(250))
        .measurement_time(Duration::from_millis(750))
        .sample_size(50)
        .noise_threshold(0.02)
}

/// Returns a synthetic n×n cumulative `Triangle` with smooth, strictly increasing rows,
/// for benchmarking beyond the bundled 10×10 datasets.
pub fn synthetic_cumulative_triangle(n: usize) -> Triangle {
    let mut data = vec![f64::NAN; n * n];
    for i in 0..n {
        let mut acc = 1_000.0 + (i as f64 * 17.0);
        for j in 0..(n - i) {
            acc += 10.0 + (j as f64 * 0.25) + ((i + j) % 3) as f64 * 0.7; // small repeating wobble
            data[i * n + j] = acc;
        }
    }
    Triangle::try_new(n, n, data).expect("valid triangle")
}
