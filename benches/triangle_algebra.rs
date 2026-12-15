use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
// Types (options, Triangle) come from the prelude; functions are called by their
// domain path, e.g. `preprocessing::triangle::latest_diagonal`.
use reserving_kernels::prelude::*;
use reserving_kernels::{capital, preprocessing, stochastic};

mod common;
use common::{BENCH_SEED, criterion_config, observed_cells, synthetic_cumulative_triangle};

/// Triangle sizes for the algebra sweeps: small to very large, 4× apart.
const SIZES: [usize; 4] = [8, 32, 128, 512];

/// Wide rectangular views use the observed prefix of each origin.
fn bench_weighted_rectangular(c: &mut Criterion) {
    let mut group = c.benchmark_group("triangle/weighted_rectangular");
    for n_devs in [32, 128, 512] {
        let n_origins = 64;
        let mut data = vec![f64::NAN; n_origins * n_devs];
        for (i, row) in data.chunks_exact_mut(n_devs).enumerate() {
            for (j, cell) in row[..n_devs - i % 8].iter_mut().enumerate() {
                *cell = (100 + i + j) as f64;
            }
        }
        let weights = vec![1.0; data.len()];
        let view = TriangleView {
            n_origins,
            n_devs,
            data: &data,
        };
        group.throughput(Throughput::Elements(data.len() as u64));
        group.bench_function(BenchmarkId::from_parameter(n_devs), |b| {
            b.iter(|| {
                reserving_kernels::deterministic::ldf::weighted_volume_ldfs(
                    black_box(&view),
                    black_box(&weights),
                )
                .expect("estimable links")
            });
        });
    }
    group.finish();
}

/// Benchmarks extracting the latest diagonal (one value per origin) across `SIZES`.
fn bench_latest_diagonal(c: &mut Criterion) {
    let mut group = c.benchmark_group("triangle/latest_diagonal");
    for n in SIZES {
        let tri = synthetic_cumulative_triangle(n);
        group.throughput(Throughput::Elements(n as u64)); // per diagonal cell
        group.bench_with_input(BenchmarkId::from_parameter(n), &tri, |b, tri| {
            let view = tri.view();
            b.iter(|| preprocessing::triangle::latest_diagonal(black_box(&view)));
        });
    }
    group.finish();
}

/// Benchmarks converting a cumulative triangle to incremental across `SIZES`.
fn bench_cumulative_to_incremental(c: &mut Criterion) {
    let mut group = c.benchmark_group("triangle/cumulative_to_incremental");
    for n in SIZES {
        let tri = synthetic_cumulative_triangle(n);
        group.throughput(Throughput::Elements(observed_cells(n)));
        group.bench_with_input(BenchmarkId::from_parameter(n), &tri, |b, tri| {
            let view = tri.view();
            b.iter(|| preprocessing::triangle::cumulative_to_incremental(black_box(&view)));
        });
    }
    group.finish();
}

/// Benchmarks converting an incremental triangle back to cumulative across `SIZES`.
fn bench_incremental_to_cumulative(c: &mut Criterion) {
    let mut group = c.benchmark_group("triangle/incremental_to_cumulative");
    for n in SIZES {
        let tri = synthetic_cumulative_triangle(n);
        // Build the incremental input outside the timed loop.
        let incremental = preprocessing::triangle::cumulative_to_incremental(&tri.view());
        let incr = Triangle::try_new(n, n, incremental).expect("valid triangle");
        group.throughput(Throughput::Elements(observed_cells(n)));
        group.bench_with_input(BenchmarkId::from_parameter(n), &incr, |b, incr| {
            let view = incr.view();
            b.iter(|| preprocessing::triangle::incremental_to_cumulative(black_box(&view)));
        });
    }
    group.finish();
}

/// Benchmarks small-input stochastic kernels: a 200-iteration ODP bootstrap on a synthetic
/// 10×10 and Iman–Conover on 1,000 × 3 marginals. (Mack and ODP fit at 10×10 are in
/// `kernels`' `scaling` group.)
fn bench_stochastic_kernels(c: &mut Criterion) {
    let mut group = c.benchmark_group("stochastic/kernels");
    let tri10 = synthetic_cumulative_triangle(10);
    let view10 = tri10.view();

    let opts = OdpBootstrapOptions::shapland(200, BENCH_SEED);
    group.bench_function("odp_bootstrap_10x10_200iter", |b| {
        b.iter(|| {
            stochastic::bootstrap_odp::bootstrap_odp(black_box(&view10), 1.0, opts)
                .expect("odp boot")
        });
    });

    // Three deterministic, differently-ordered marginals (7 and 13 are coprime with 1000).
    let x: Vec<f64> = (0..1000).map(|i| (f64::from(i) + 1.0) * 1.13).collect();
    let y: Vec<f64> = (0..1000)
        .map(|i| f64::from((i * 7 + 3) % 1000) + 1.0)
        .collect();
    let z: Vec<f64> = (0..1000)
        .map(|i| f64::from((i * 13 + 5) % 1000) + 1.0)
        .collect();
    let corr = [1.0, 0.5, 0.2, 0.5, 1.0, 0.3, 0.2, 0.3, 1.0]; // 3×3 target, row-major
    group.bench_function("iman_conover_1000x3", |b| {
        b.iter(|| {
            capital::dependence::iman_conover(
                black_box(&[&x[..], &y[..], &z[..]]),
                black_box(&corr),
                CorrelationType::SpearmanTarget,
                BENCH_SEED,
            )
            .expect("ic")
        });
    });
    group.finish();
}

criterion_group! {
    name = benches;
    config = criterion_config();
    targets =
        bench_weighted_rectangular,
        bench_latest_diagonal,
        bench_cumulative_to_incremental,
        bench_incremental_to_cumulative,
        bench_stochastic_kernels
}
criterion_main!(benches);
