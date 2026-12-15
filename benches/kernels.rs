use std::hint::black_box;

use criterion::measurement::WallTime;
use criterion::{
    BenchmarkGroup, BenchmarkId, Criterion, SamplingMode, Throughput, criterion_group,
    criterion_main,
};
// Types (options, models, Triangle) come from the prelude; functions are called by
// their domain path, e.g. `stochastic::mack::analyze`.
use reserving_kernels::prelude::*;
use reserving_kernels::{capital, datasets, deterministic, excess, stochastic, subannual};

mod common;
use common::{BENCH_SEED, criterion_config, observed_cells, synthetic_cumulative_triangle};

// ---------------------------------------------------------------------------
// Shared constants and fixtures (built outside the timed loops)
// ---------------------------------------------------------------------------

/// Triangle sizes for the scaling sweeps, 2× apart.
const SCALING_SIZES: [usize; 4] = [10, 20, 40, 80];

/// Knuth's multiplicative hash constant, used to pseudo-shuffle synthetic values.
const KNUTH_HASH: usize = 2_654_435_761;

/// Returns a benchmark group for slow runs: same iteration count per sample, fewer samples.
fn slow_group<'a>(
    c: &'a mut Criterion,
    name: &str,
    sample_size: usize,
) -> BenchmarkGroup<'a, WallTime> {
    let mut group = c.benchmark_group(name);
    group.sampling_mode(SamplingMode::Flat);
    group.sample_size(sample_size); // Criterion's minimum is 10
    group
}

/// Returns a copy of `tri` with every observed cell multiplied by `factor`.
fn scale_triangle(tri: &Triangle, factor: f64) -> Triangle {
    let data = tri
        .data()
        .iter()
        .map(|&v| if v.is_finite() { v * factor } else { f64::NAN })
        .collect();
    Triangle::try_new(tri.n_origins(), tri.n_devs(), data).expect("valid triangle")
}

/// Returns a second synthetic n×n line with different growth and wobble, so that pairing it
/// with `synthetic_cumulative_triangle` gives two lines that aren't proportional.
fn synthetic_second_line_triangle(n: usize) -> Triangle {
    let mut data = vec![f64::NAN; n * n];
    for i in 0..n {
        let mut acc = 1_300.0 + (i as f64 * 23.0);
        for j in 0..(n - i) {
            acc += 14.0 + (j as f64 * 0.35) + ((i * 3 + j) % 5) as f64 * 0.9;
            data[i * n + j] = acc;
        }
    }
    Triangle::try_new(n, n, data).expect("valid triangle")
}

/// Returns `n` pseudo-shuffled positive losses for capital line `line`, scaled by `line + 1`.
fn synthetic_line_losses(n: usize, line: usize) -> Vec<f64> {
    (0..n)
        .map(|i| (((i * (KNUTH_HASH + line * 97)) % n) as f64 + 10.0) * (line + 1) as f64)
        .collect()
}

/// Returns a discretised exponential severity PMF: zero mass at 0, weight `exp(-k / decay)`
/// at bucket k, normalised to sum to 1.
fn discretized_exp_severity(buckets: usize, decay: f64) -> Vec<f64> {
    let mut sev = vec![0.0; buckets];
    let mut sum = 0.0;
    for (k, slot) in sev.iter_mut().enumerate().skip(1) {
        let w = (-(k as f64) / decay).exp();
        *slot = w;
        sum += w;
    }
    for slot in &mut sev {
        *slot /= sum;
    }
    sev
}

/// Returns illustrative micro-level model parameters and `n_claims` reported, open claims
/// with no payments yet.
fn sample_micro_fixture(n_claims: u64) -> (MicroReservingModel, Vec<ClaimRecord>) {
    let model = MicroReservingModel {
        occurrence_intensities: vec![40.0; 5],
        reporting_delay_rate: 2.5,
        interim_payment_hazard: 1.2,
        settlement_hazard: 0.8,
        interim_severity_mu: 7.0,
        interim_severity_sigma: 0.6,
        settlement_payment_prob: 0.75,
        settlement_severity_mu: 8.0,
        settlement_severity_sigma: 0.7,
    };
    let claims = (0..n_claims)
        .map(|id| ClaimRecord {
            claim_id: id,
            occurrence_time: 4.0 + (id as f64) * 0.02,
            report_time: 4.1 + (id as f64) * 0.02,
            settlement_time: None,
            payments: Vec::new(),
        })
        .collect();
    (model, claims)
}

// ---------------------------------------------------------------------------
// Benchmark groups
// ---------------------------------------------------------------------------

/// Benchmarks LDF selection, Mack and Merz–Wüthrich on RAA (10×10) and a synthetic 40×40.
fn bench_ldf_and_deterministic(c: &mut Criterion) {
    let mut group = c.benchmark_group("deterministic");
    let tri40 = synthetic_cumulative_triangle(40); // 4× RAA's size, to measure scaling
    let view40 = tri40.view();
    let mut out40 = vec![0.0; 39]; // one LDF per development link (n - 1)

    // Throughput persists across a group's benches, so it is set before each size change.
    group.throughput(Throughput::Elements(observed_cells(40)));
    group.bench_function("volume_weighted_ldfs_40x40", |b| {
        b.iter(|| {
            deterministic::ldf::volume_weighted_ldfs(
                black_box(tri40.data()),
                40,
                40,
                black_box(&mut out40), // output is never read, so keep the writes observable
            );
        });
    });

    let raa = datasets::raa(); // has downward revisions, so uses AllowNegativeIncrements
    let raa_view = raa.view();
    group.throughput(Throughput::Elements(observed_cells(10)));
    group.bench_function("mack_raa_10x10", |b| {
        b.iter(|| {
            stochastic::mack::analyze_with_policy(
                black_box(&raa_view),
                1.0,
                MonotonicityPolicy::AllowNegativeIncrements,
            )
            .expect("mack raa")
        });
    });

    group.throughput(Throughput::Elements(observed_cells(40)));
    group.bench_function("mack_40x40", |b| {
        b.iter(|| stochastic::mack::analyze(black_box(&view40), 1.0).expect("mack 40"));
    });

    group.throughput(Throughput::Elements(observed_cells(10)));
    group.bench_function("merz_wuthrich_raa_10x10", |b| {
        b.iter(|| {
            stochastic::merz_wuthrich::analyze_with_policy(
                black_box(&raa_view),
                MonotonicityPolicy::AllowNegativeIncrements,
            )
            .expect("mw raa")
        });
    });

    group.throughput(Throughput::Elements(observed_cells(40)));
    group.bench_function("merz_wuthrich_40x40", |b| {
        b.iter(|| stochastic::merz_wuthrich::analyze(black_box(&view40)).expect("mw 40"));
    });
    group.finish();
}

/// Benchmarks the iterative fitters on GenIns: Clark MLE, ODP and Gamma GLMs, and the ODP fit.
fn bench_mle_and_glm(c: &mut Criterion) {
    let mut group = c.benchmark_group("mle_glm");
    let genins = datasets::genins();
    let view = genins.view();
    group.throughput(Throughput::Elements(observed_cells(10))); // every bench here uses GenIns

    // Same kernel, different model family: only the options differ.
    for (name, opts) in [
        ("clark_loglogistic_genins", ClarkOptions::loglogistic()),
        ("clark_weibull_genins", ClarkOptions::weibull()),
    ] {
        group.bench_function(name, |b| {
            b.iter(|| {
                stochastic::clark_mle::fit_clark_ldf(black_box(&view), black_box(&opts))
                    .expect(name)
            });
        });
    }

    for (name, opts) in [
        ("glm_odp_genins", GlmOptions::odp()),
        ("glm_gamma_genins", GlmOptions::gamma()),
    ] {
        group.bench_function(name, |b| {
            b.iter(|| {
                stochastic::glm_reserving::fit_glm(black_box(&view), black_box(&opts)).expect(name)
            });
        });
    }

    group.bench_function("odp_fit_genins", |b| {
        b.iter(|| {
            stochastic::bootstrap_odp::fit_odp(black_box(&view), 1.0, MonotonicityPolicy::Strict)
                .expect("odp fit")
        });
    });
    group.finish();
}

/// Benchmarks every Monte Carlo kernel on GenIns: ODP bootstraps (plain, one-year CDR,
/// two-line synchronized), micro-level claim simulation, and Mack/ODP one-year run-off.
fn bench_simulation(c: &mut Criterion) {
    let mut group = slow_group(c, "simulation", 15);
    let genins = datasets::genins();
    let view = genins.view();

    for iters in [1_000usize, 10_000usize, 100_000usize] {
        let opts = OdpBootstrapOptions::shapland(iters, BENCH_SEED);
        group.throughput(Throughput::Elements(iters as u64)); // per simulation
        group.bench_with_input(BenchmarkId::new("odp_genins", iters), &opts, |b, &o| {
            b.iter(|| {
                stochastic::bootstrap_odp::bootstrap_odp(black_box(&view), 1.0, o).expect("boot")
            });
        });
        group.bench_with_input(
            BenchmarkId::new("odp_totals_genins", iters),
            &opts,
            |b, &o| {
                b.iter(|| {
                    stochastic::bootstrap_odp::bootstrap(black_box(&view), 1.0, o).expect("totals")
                });
            },
        );
    }

    let cdr_opts = OdpBootstrapOptions::shapland(1_000, BENCH_SEED);
    group.throughput(Throughput::Elements(1_000));
    group.bench_function("odp_cdr_genins_1000", |b| {
        b.iter(|| {
            stochastic::bootstrap_odp::bootstrap_odp_cdr(black_box(&view), 1.0, cdr_opts)
                .expect("cdr")
        });
    });

    let sync_opts = OdpBootstrapOptions::shapland(500, BENCH_SEED);
    let genins2 = scale_triangle(&genins, 1.35); // second line: same NaN pattern, larger book
    let views = [genins.view(), genins2.view()];
    group.throughput(Throughput::Elements(500));
    group.bench_function("synchronized_odp_2line_500", |b| {
        b.iter(|| {
            capital::dependence::synchronized_odp_bootstrap(
                black_box(&views),
                &[1.0, 1.0],
                sync_opts,
            )
            .expect("sync")
        });
    });

    let (micro_model, open_claims) = sample_micro_fixture(30);
    group.throughput(Throughput::Elements(1_000));
    group.bench_function("micro_simulate_1000", |b| {
        b.iter(|| {
            stochastic::micro_reserving::simulate_reserves(
                black_box(&open_claims),
                black_box(&micro_model),
                5.0, // valuation time
                1_000,
                BENCH_SEED,
            )
            .expect("micro")
        });
    });

    group.bench_function("mack_one_year_runoff_genins_1000", |b| {
        b.iter(|| {
            stochastic::reserve_runoff::mack_one_year_runoff(black_box(&view), 1_000, BENCH_SEED)
                .expect("mack runoff")
        });
    });

    let odp_runoff_opts = OdpBootstrapOptions {
        iterations: 1_000,
        seed: BENCH_SEED,
        ..OdpBootstrapOptions::default()
    };
    group.bench_function("odp_one_year_runoff_genins_1000", |b| {
        b.iter(|| {
            stochastic::reserve_runoff::odp_one_year_runoff(black_box(&view), 1.0, odp_runoff_opts)
                .expect("odp runoff")
        });
    });
    group.finish();
}

/// Benchmarks Iman–Conover rank reordering and summary statistics on simulated reserves.
fn bench_dependence_and_distribution(c: &mut Criterion) {
    let mut group = c.benchmark_group("dependence_dist");
    let n = 2_000usize;
    // Three deterministic, differently-ordered marginals (7 and 13 are coprime with n).
    let x: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 1.13).collect();
    let y: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % n) as f64 + 1.0).collect();
    let z: Vec<f64> = (0..n).map(|i| ((i * 13 + 5) % n) as f64 + 1.0).collect();
    let corr = [1.0, 0.5, 0.2, 0.5, 1.0, 0.3, 0.2, 0.3, 1.0]; // 3×3 target, row-major

    group.throughput(Throughput::Elements(n as u64));
    group.bench_function("iman_conover_2000x3", |b| {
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

    let samples: Vec<f64> = (0..10_000) // pseudo-shuffled reserve outcomes
        .map(|i| ((i * KNUTH_HASH) % 10_000) as f64 * 123.45)
        .collect();
    group.throughput(Throughput::Elements(samples.len() as u64));
    group.bench_function("reserve_dist_summarize_10k", |b| {
        b.iter(|| capital::reserve_distribution::summarize(black_box(&samples)).expect("sum"));
    });
    group.bench_function("reserve_dist_tvar_coherent_10k", |b| {
        b.iter(|| {
            capital::reserve_distribution::tvar_coherent(black_box(&samples), 0.95).expect("tvar")
        });
    });
    group.finish();
}

/// Benchmarks aggregate loss convolution (Panjer, FFT) and lognormal excess layer pricing.
fn bench_aggregate_and_excess(c: &mut Criterion) {
    let mut group = c.benchmark_group("aggregate_excess");
    let freq = FrequencyDistribution::Poisson { lambda: 5.0 };
    let sev = discretized_exp_severity(64, 8.0);

    group.bench_function("panjer_recursion_512", |b| {
        b.iter(|| {
            // bucket width 100, 512 output steps
            capital::aggregate_loss::panjer_recursion(freq, black_box(&sev), 100.0, 512)
                .expect("panjer")
        });
    });
    group.bench_function("fft_aggregate_loss_4096", |b| {
        b.iter(|| {
            // bucket width 100, FFT size 4096, no exponential tilt
            capital::aggregate_loss::fft_aggregate_loss(freq, black_box(&sev), 100.0, 4096, None)
                .expect("fft")
        });
    });

    // Lognormal severity with mean 100k and sigma 1; sampler draws 65,536 values.
    let layer_model =
        excess::excess_layers::LognormalLayerModel::try_new(100_000.0, 1.0).expect("model");
    let layer_sampler =
        excess::excess_layers::LognormalLayerSampler::try_new(layer_model, 65_536, BENCH_SEED)
            .expect("sampler");
    group.bench_function("excess_layers_lookup_65k", |b| {
        // 250k xs 100k layer
        b.iter(|| layer_sampler.simulated_layer(black_box(100_000.0), black_box(350_000.0)));
    });
    group.bench_function("excess_layers_build_65k", |b| {
        b.iter(|| {
            excess::excess_layers::LognormalLayerSampler::try_new(
                black_box(layer_model),
                65_536,
                black_box(BENCH_SEED),
            )
            .expect("sampler")
        });
    });
    group.finish();
}

/// Benchmarks kernels that combine two triangles: paid–incurred chain, multivariate Mack,
/// general multivariate CL, double chain ladder and Munich chain ladder.
fn bench_multivariate(c: &mut Criterion) {
    let mut group = c.benchmark_group("multivariate");
    let auto = datasets::friedland_us_industry_auto();
    let paid_view = auto.paid.view();
    let inc_view = auto.reported.view(); // reported (incurred) losses pair with paid

    let pic_opts = PicOptions::default();
    group.bench_function("pic_friedland_10x10", |b| {
        b.iter(|| {
            stochastic::paid_incurred_chain::analyze(
                black_box(&paid_view),
                black_box(&inc_view),
                black_box(&pic_opts),
            )
            .expect("pic")
        });
    });

    let tri40_a = synthetic_cumulative_triangle(40);
    let tri40_b = synthetic_second_line_triangle(40);
    let mv_views_40 = [tri40_a.view(), tri40_b.view()];
    group.bench_function("multivariate_mack_2line_40x40", |b| {
        b.iter(|| {
            stochastic::multivariate_mack::analyze(black_box(&mv_views_40), 1.0).expect("mv mack")
        });
    });

    let mv_views_10 = [paid_view, inc_view];
    let gmcl_opts = MultivariateClOptions {
        model: MultivariateModel::GeneralGmcl,
        policy: MonotonicityPolicy::AllowNegativeIncrements,
    };
    group.bench_function("multivariate_cl_gmcl_2line_10x10", |b| {
        b.iter(|| {
            stochastic::multivariate_cl::analyze_multivariate_cl(
                black_box(&mv_views_10),
                black_box(&gmcl_opts),
            )
            .expect("gmcl")
        });
    });

    group.bench_function("dcl_40x40", |b| {
        b.iter(|| {
            deterministic::double_chain_ladder::analyze(
                black_box(&mv_views_40[0]),
                black_box(&mv_views_40[1]),
            )
            .expect("dcl")
        });
    });

    let qm = datasets::quarg_mack_2004();
    let qm_paid = qm.paid.view();
    let qm_inc = qm.incurred.view();
    group.bench_function("munich_cl_quarg_mack_7x7", |b| {
        b.iter(|| {
            deterministic::munich_chain_ladder::project(
                black_box(&qm_paid),
                black_box(&qm_inc),
                1.0, // paid tail
                1.0, // incurred tail
            )
            .expect("munich cl")
        });
    });
    group.finish();
}

/// Benchmarks single-triangle methods: Kalman filter, PTF regression, BF, Cape Cod,
/// Clark Cape Cod, Mack-BF and sub-annual CDF interpolation.
fn bench_single_line(c: &mut Criterion) {
    let mut group = c.benchmark_group("single_line");
    let genins = datasets::genins();
    let genins_view = genins.view();
    let friedland = datasets::friedland_us_industry_auto();
    let friedland_rep = friedland.reported.view();

    let kalman_opts = KalmanReservingOptions::default();
    group.bench_function("kalman_genins_10x10", |b| {
        b.iter(|| {
            stochastic::kalman_reserving::analyze(black_box(&genins_view), black_box(kalman_opts))
                .expect("kalman")
        });
    });

    let ptf_opts = PtfOptions::default();
    group.bench_function("ptf_genins_10x10", |b| {
        b.iter(|| {
            stochastic::ptf_regression::fit_ptf(black_box(&genins_view), black_box(&ptf_opts))
                .expect("ptf")
        });
    });

    // BF a-priori ultimates: an assumed 72% expected loss ratio on earned premium.
    let expected_ult: Vec<f64> = friedland.earned_premium.iter().map(|&p| p * 0.72).collect();
    group.bench_function("bf_friedland_10x10", |b| {
        b.iter(|| friedland_rep.bf(black_box(&expected_ult), 1.0).expect("bf"));
    });
    group.bench_function("cape_cod_friedland_10x10", |b| {
        b.iter(|| {
            friedland_rep
                .cape_cod(black_box(&friedland.earned_premium), 1.0)
                .expect("cape cod")
        });
    });

    let clark_opts = ClarkOptions::default();
    group.bench_function("clark_cape_cod_friedland_10x10", |b| {
        b.iter(|| {
            stochastic::clark_mle::fit_clark_cape_cod(
                black_box(&friedland_rep),
                black_box(&friedland.earned_premium),
                black_box(&clark_opts),
            )
            .expect("clark cape cod")
        });
    });

    let genins_prior = vec![5_000_000.0; 10]; // flat prior ultimate per origin
    let genins_prior_se = vec![500_000.0; 10]; // 10% prior standard error
    let mack_bf_opts = MackBfOptions::default(); // built outside the timed loop like the others
    group.bench_function("mack_bf_genins_10x10", |b| {
        b.iter(|| {
            stochastic::mack_bf::analyze_from_triangle(
                black_box(&genins_view),
                black_box(&genins_prior),
                black_box(&genins_prior_se),
                mack_bf_opts,
            )
            .expect("mack bf")
        });
    });

    // Annual CDF anchors (12–120 months), interpolated to every month.
    let anchor_ages = [12.0, 24.0, 36.0, 48.0, 60.0, 72.0, 84.0, 96.0, 108.0, 120.0];
    let anchor_cdfs = [3.49, 1.75, 1.35, 1.18, 1.09, 1.04, 1.02, 1.01, 1.003, 1.0];
    let target_ages: Vec<f64> = (1..=120).map(f64::from).collect();
    group.bench_function("subannual_swimon_120m", |b| {
        b.iter(|| {
            subannual::interp::interp_swimon(
                black_box(&anchor_ages),
                black_box(&anchor_cdfs),
                black_box(&target_ages),
            )
            .expect("swimon")
        });
    });
    group.finish();
}

/// Benchmarks capital allocation across 5 lines × 10k scenarios: Euler TVaR and Myers–Read.
fn bench_capital_allocation(c: &mut Criterion) {
    let mut group = c.benchmark_group("capital_allocation");
    let lines_owned: Vec<Vec<f64>> = (0..5).map(|l| synthetic_line_losses(10_000, l)).collect();
    let line_slices: Vec<&[f64]> = lines_owned.iter().map(Vec::as_slice).collect();
    group.throughput(Throughput::Elements(10_000)); // per scenario

    group.bench_function("euler_tvar_10k_x_5", |b| {
        b.iter(|| {
            capital::capital_allocation::euler_tvar_allocation(black_box(&line_slices), 0.95)
                .expect("euler tvar")
        });
    });
    group.bench_function("myers_read_ratio_10k_x_5", |b| {
        b.iter(|| {
            capital::capital_allocation::myers_read_from_default_ratio(
                black_box(&line_slices),
                0.01, // target E[(S - A)+] / E[S]
            )
            .expect("myers read")
        });
    });
    group.finish();
}

/// Benchmarks how Mack and the ODP fit scale with triangle size (n = 10…80).
fn bench_scaling(c: &mut Criterion) {
    // Default sampling: these run in microseconds, so Criterion's linear fit removes overhead.
    let mut group = c.benchmark_group("scaling");
    for n in SCALING_SIZES {
        let tri = synthetic_cumulative_triangle(n);
        let view = tri.view();
        // Cells/s stays flat if a kernel is linear in observed cells, i.e. O(n²).
        group.throughput(Throughput::Elements(observed_cells(n)));

        group.bench_with_input(BenchmarkId::new("mack", n), &view, |b, v| {
            b.iter(|| stochastic::mack::analyze(black_box(v), 1.0).expect("mack"));
        });
        group.bench_with_input(BenchmarkId::new("odp_fit", n), &view, |b, v| {
            b.iter(|| {
                stochastic::bootstrap_odp::fit_odp(black_box(v), 1.0, MonotonicityPolicy::Strict)
                    .expect("odp fit")
            });
        });
    }
    group.finish();
}

/// Benchmarks how a 1,000-iteration ODP bootstrap scales with triangle size (n = 10…80).
fn bench_scaling_bootstrap(c: &mut Criterion) {
    let mut group = slow_group(c, "scaling_bootstrap", 15); // 80×80 takes ~7 ms per run
    let boot_opts = OdpBootstrapOptions::shapland(1_000, BENCH_SEED);
    for n in SCALING_SIZES {
        let tri = synthetic_cumulative_triangle(n);
        let view = tri.view();
        group.throughput(Throughput::Elements(observed_cells(n)));
        group.bench_with_input(BenchmarkId::new("odp_1000", n), &view, |b, v| {
            b.iter(|| {
                stochastic::bootstrap_odp::bootstrap_odp(black_box(v), 1.0, boot_opts)
                    .expect("boot")
            });
        });
        group.bench_with_input(BenchmarkId::new("odp_totals_1000", n), &view, |b, v| {
            b.iter(|| {
                stochastic::bootstrap_odp::bootstrap(black_box(v), 1.0, boot_opts).expect("totals")
            });
        });
    }
    group.finish();
}

/// Benchmarks the slowest 0.5 kernels on GenIns: Meyers LCL/CCL importance sampling and the
/// Tweedie power grid search.
fn bench_bayesian_and_selection(c: &mut Criterion) {
    let mut group = slow_group(c, "bayesian_selection", 10); // each Meyers fit is ~0.3 s
    let genins = datasets::genins();
    let view = genins.view();

    // Defaults: CAS Monograph 1 priors, M = 4096 draws per round, seed 42069; CCL is the default.
    for (name, model) in [
        ("meyers_lcl_genins", MeyersModel::Lcl),
        ("meyers_ccl_genins", MeyersModel::Ccl),
    ] {
        let opts = MeyersOptions {
            model,
            ..MeyersOptions::default()
        };
        group.bench_function(name, |b| {
            b.iter(|| {
                stochastic::bayesian_reserving::meyers_laplace_snis(
                    black_box(&view),
                    black_box(&opts),
                )
                .expect(name)
            });
        });
    }

    let p_grid = [1.0, 1.25, 1.5, 1.75, 2.0]; // ODP (p = 1) through Gamma (p = 2)
    group.bench_function("tweedie_power_select_5_genins", |b| {
        b.iter(|| {
            stochastic::glm_reserving::select_tweedie_power(
                black_box(&view),
                GlmDesign::CrossClassified,
                black_box(&p_grid),
            )
            .expect("tweedie select")
        });
    });
    group.finish();
}

criterion_group! {
    name = benches;
    config = criterion_config();
    targets =
        bench_ldf_and_deterministic,
        bench_mle_and_glm,
        bench_simulation,
        bench_dependence_and_distribution,
        bench_aggregate_and_excess,
        bench_multivariate,
        bench_single_line,
        bench_capital_allocation,
        bench_scaling,
        bench_scaling_bootstrap,
        bench_bayesian_and_selection
}
criterion_main!(benches);
