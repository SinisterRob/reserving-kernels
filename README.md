<p align="center">
  <img src="https://raw.githubusercontent.com/SinisterRob/reserving-kernels/main/assets/banner.png" alt="reserving-kernels — Actuarial computing in Rust" width="100%" />
</p>

# reserving-kernels — Loss Reserving in Rust

## Purpose

`reserving-kernels` is a pure-Rust numerical library for property and casualty loss development, stochastic reserving, and reserve-risk capital modeling. It implements deterministic point estimators, analytical standard errors, one-year Claims Development Result (CDR) models, ODP and Bayesian bootstraps, multi-line dependence, and capital allocation directly from peer-reviewed actuarial literature.

The library depends only on [`actuarial-core`](https://crates.io/crates/actuarial-core) and `serde`, forbids `unsafe` code in default builds, and carries no external BLAS, LAPACK, or FFTW requirements. Linear algebra, Householder QR IRLS, and tilted radix-2 FFT routines are pure Rust, allowing identical code to run natively on a server, in a browser via WebAssembly (`--features wasm`), or inside 64-bit Windows Excel via the companion XLL add-in.

`reserving-kernels` is part of the standalone actuarial kernel family alongside [`pricing-kernels`](https://github.com/SinisterRob/pricing-kernels), [`reinsurance-kernels`](https://github.com/SinisterRob/reinsurance-kernels), and [`esg-kernels`](https://github.com/SinisterRob/esg-kernels), composed by [`lossflow`](https://github.com/SinisterRob/lossflow).

## API Stability

`reserving-kernels` is at `v0.7.x`. The core triangle types (`Triangle`, `TriangleView`, `triangle!`), fluent builders (`mack`, `merz_wuthrich`, `bootstrap_odp`, `ldfs`, `diagnostics`), and result traits are in active use and covered by parity tests against published datasets; minor pre-1.0 releases may still refine signatures and are documented in [`CHANGELOG.md`](https://github.com/SinisterRob/reserving-kernels/blob/main/CHANGELOG.md). The `wasm_exports` C-ABI surface (`--features wasm`) is single-threaded and intended for browser builds.

## Documentation & Repository

- API documentation: <https://docs.rs/reserving-kernels>
- Source repository: <https://github.com/SinisterRob/reserving-kernels>
- Literature citations and equation mappings: [`docs/SOURCES.md`](https://github.com/SinisterRob/reserving-kernels/blob/main/docs/SOURCES.md)
- [Actuarial vignette library and authoring template](https://github.com/SinisterRob/reserving-kernels/blob/main/docs/examples/README.md)
- Worked walkthrough (Mack 1993 on RAA): [`docs/examples/mack-chain-ladder-raa.md`](https://github.com/SinisterRob/reserving-kernels/blob/main/docs/examples/mack-chain-ladder-raa.md)

## Installation

`reserving-kernels` requires Rust 1.97 or later.

```bash
cargo add reserving-kernels
```

Or add it to `Cargo.toml`:

```toml
[dependencies]
reserving-kernels = "0.7"
```

The default feature set enables the full pure-Rust library with `#![forbid(unsafe_code)]`. Enable `--features wasm` to expose the single-threaded C-ABI exports for `wasm32-unknown-unknown` builds.

## Getting Started

The example below constructs a cumulative loss triangle, fits volume-weighted development factors with a fixed tail, computes Mack (1993) ultimate reserve standard errors, and evaluates the Solvency II one-year Merz–Wüthrich CDR standard error.

```rust
use reserving_kernels::prelude::*;

fn main() -> Result<(), ReservingError> {
    let triangle = triangle![
        [100, 160, 195, 205],
        [120, 190, 232],
        [135, 218],
        [150],
    ]?;

    let factors = triangle
        .ldfs(LdfSelectionMethod::LastNVolumeWeighted { last_n: 3 })?
        .with_tail(Tail::Fixed(1.02))?;
    let cl = triangle.chain_ladder_with(&factors)?;

    let mack = triangle.mack()?;
    println!(
        "Mack reserve: {:.2} (SE: {:.2}, CV: {:.1}%)",
        mack.total_reserve,
        mack.total_standard_error,
        mack.total_cv * 100.0,
    );
    // => Mack reserve: 231.31 (SE: 3.41, CV: 1.5%)

    let cdr = triangle.merz_wuthrich()?;
    println!("1-yr CDR SE:  {:.2}", cdr.total_cdr_standard_error);
    // => 1-yr CDR SE:  3.38

    assert!(cdr.total_cdr_standard_error <= mack.total_standard_error);
    assert!(cl.total_reserve().is_finite());
    Ok(())
}
```

## Modules

| Module | Scope |
| --- | --- |
| `deterministic` | Chain Ladder, Bornhuetter–Ferguson, Benktander, Cape Cod, Berquist–Sherman, Brosius, Murphy, Munich & Double Chain Ladder, ULAE/ALAE, and frequency–severity methods |
| `stochastic` | Mack (univariate, multivariate, BF), Merz–Wüthrich 1-yr CDR, ODP/Gamma/Tweedie/Log-normal GLMs, ODP Bootstrap, Clark MLE, Kalman, PTF regression, Paid–Incurred Chain, and Bayesian ODP / Meyers CCL |
| `capital` | Iman–Conover, Student-*t* / Clayton / Gumbel / HAC copulas, Panjer & tilted FFT aggregate loss, empirical VaR/TVaR/RVaR, Euler and Myers–Read allocation |
| `excess` | Parametric severity, closed-form LEV and excess ratios, excess-layer simulation, and excess/limited loss development |
| `subannual` | Asymmetric grids (2:1, 4:1, 12:1), seven CDF/LDF interpolators (including SWIMON and IVF12), Bloom stubs, and exact-age Clark/ODP |
| `preprocessing` & `diagnostics` | Ragged triangle transforms, large-loss capping, trending, on-leveling, LDF backtesting, roll-forwards, and Mack (1994) assumption tests |
| `raw` | Zero-allocation columnar slice kernels and unchecked view entry points for benchmarks and WASM hot paths |

## Performance

Sub-microsecond deterministic fits and millisecond 10,000-trial bootstraps make nested one-year CDR re-reserving, interactive exhibits, and large-portfolio capital runs practical on a single core.

Single-threaded timings on an Intel Core i9-14900K comparing `reserving-kernels` (`--release`) against `mages/ChainLadder` 0.2.21 (R) and `casact/chainladder-python` 0.10.1 (Python) on identical triangles. Reference scripts ([`scripts/parity_r.R`](https://github.com/SinisterRob/reserving-kernels/blob/main/scripts/parity_r.R) and [`scripts/parity_python.py`](https://github.com/SinisterRob/reserving-kernels/blob/main/scripts/parity_python.py)) assert numerical parity within explicit tolerances before reporting timings.

<p align="center">
  <img src="https://raw.githubusercontent.com/SinisterRob/reserving-kernels/main/assets/benchmarks.svg" alt="reserving-kernels vs R ChainLadder and chainladder-python benchmark comparison" width="100%" />
</p>

| Benchmark | `reserving-kernels` | R `ChainLadder` | `chainladder-python` | vs. R | vs. Python |
| --- | :---: | :---: | :---: | :---: | :---: |
| Volume-Weighted LDFs (40×40) | **0.27 µs** | 840 µs | 5,710 µs | 3,090× | 20,990× |
| Mack Chain Ladder (RAA 10×10) | **0.26 µs** | 5,840 µs | 25,446 µs | 22,230× | 96,860× |
| Mack Chain Ladder (40×40) | **2.42 µs** | 24,650 µs | 30,077 µs | 10,190× | 12,440× |
| Merz–Wüthrich 1-Yr CDR (RAA) | **0.37 µs** | 9,420 µs | — | 25,740× | — |
| Clark Loglogistic MLE (GenIns) | **11.9 µs** | 8,300 µs | 12,026 µs | 696× | 1,010× |
| ODP GLM Reserve (GenIns) | **1.14 µs** | 5,300 µs | 219.6 ms | 4,670× | 193,270× |
| ODP Bootstrap (GenIns, 1k sims) | **0.15 ms** | 216.5 ms | 76.8 ms | 1,420× | 505× |
| ODP Bootstrap (GenIns, 10k sims) | **1.61 ms** | 2,223 ms | 416.2 ms | 1,380× | 259× |

Ratios compare a compiled Rust kernel against end-to-end R and Python calls and therefore include interpreter and object overhead. For the cross-classified ODP design, `stochastic::glm_reserving` uses the exact closed-form volume-weighted chain-ladder MLE fast path, whereas R `glmReserve` and `chainladder-python` fit by iterative IRLS; iterative GLM fits in this crate (such as Gamma GLM at 87.3 µs) are the closer like-for-like comparison.

## Verification & Determinism

Kernels are verified against published actuarial datasets—Mack (1993) RAA, Taylor & Ashe / England & Verrall GenIns, Friedland US Industry Auto, Quarg & Mack (2004), England–Verrall–Wüthrich (2019), and Robbin (2018)—and exact mathematical identities (Merz–Wüthrich run-off summing to Mack ultimate MSEP, Panjer vs. FFT agreement, and Euler / Myers–Read full-allocation conservation). Published fixture tests live in [`tests/source_benchmarks.rs`](https://github.com/SinisterRob/reserving-kernels/blob/main/tests/source_benchmarks.rs).

Triangles use row-major `f64` grids with `NaN` for unobserved lower-triangle cells and explicit monotonicity policies (accepting negative development in incurred or reinsurance data by default). Fixed-seed PRNG streams produce bit-identical runs on the same target and platform; cross-platform results may differ in the last few ULPs where transcendental functions call the platform `libm`.

### Choosing a triangle layout

Use `Triangle::from_rows` or `Triangle::from_flat` to retain the observed prefix in each row. A square matrix can still have an irregular schedule. For example, four rows of lengths `4, 4, 2, 1` include a second observation at the final development age.

| Input | Methods |
| --- | --- |
| Varying prefix lengths, including rectangles | Chain ladder, BF, Benktander, Cape Cod, fixed-tail Mack, Brosius, backtesting, health, link ratios, actual vs. expected, calendar residuals and Cape Cod diagnostics |
| Square staircase with lengths `n, n-1, …, 1` | Generalized Cape Cod, Murphy, incremental additive, exhibits, Mack BF, Mack variance diagnostics, Merz–Wüthrich, ODP fits and bootstraps, GLM, Bayesian ODP, Clark, PTF, Hertig and Kalman |
| Matching staircases on every input | Munich chain ladder, paid-incurred chain, paid-incurred reconciliation, case reserve diagnostics and synchronized bootstrap |
| Explicit observation schedule | Exact-age Clark and asymmetric models use the supplied counts and age grid. Use `mack_calendar_year_test_with_periods` for nonstandard calendar periods. |

These layout rules are separate from each method's data requirements. In particular, enough observed pairs must be available to estimate the requested factors. An incompatible staircase method returns `NotSquare` for a rectangle or `ShapeMismatch` for irregular square rows. The diagnostic summary omits unsupported Mack variance estimates and leaves the automatic calendar test undefined.

A raw `TriangleView` carries dimensions and values only. Its square staircase solvers treat cells beyond the anti-diagonal as padding. Use `triangle.staircase_view()?` before calling one of those kernels directly. The check does not alter the data.

Check `converged` before using a fitted model. For Meyers estimates also inspect `ess`, `min_ess` and `laplace_fallback`. The sampler retains all rounds for exact weighted prediction. Its main draw buffer uses `8 × n_samples × (adaptation_rounds + 1) × nonlinear_parameters` bytes at full capacity. Leave room for weights, working matrices and model outputs.

## Running the Tests

```bash
cargo test --all-targets --all-features
cargo test --doc --all-features
cargo run --example mack_raa
cargo bench --bench kernels
```

### Live cross-language checks

Run the comparison from a source checkout with R ChainLadder 0.2.21 and
jsonlite. To restore the 82 pinned R packages into a separate library,
start with R 4.6.2 and renv 1.3.1 installed. Use an empty directory for
the restore. The Python command uses the pinned Linux environment.

```bash
mkdir -p target/parity-r
Rscript --vanilla -e 'renv::restore(library="target/parity-r", lockfile="scripts/parity-renv.lock", prompt=FALSE)'
R_LIBS_USER="$PWD/target/parity-r" uv run --no-project --python 3.12 \
  --with-requirements scripts/parity-requirements.txt python scripts/verify_parity.py --output parity.json
```

If both environments are already active, run `python3 scripts/verify_parity.py` directly.

The script builds `parity_reference` with the Cargo lockfile and runs both
external fits in fresh processes. It checks every RAA and GenIns cell, the
observation masks and 13 estimates against the current Rust output. Missing
models, unexpected versions or metrics, and deviations beyond the per-metric
tolerances fail the run. The optional JSON report records each comparison
and the Clark parameters in years. The checker evaluates a common profile
log likelihood at those parameters. Python's Clark fitter omits optimizer
status. The two standalone scripts still check their fixed references and
support `--skip-timings`.

### Choosing simulation output

Use `stochastic::bootstrap_odp::bootstrap` for trial totals and exact summary
statistics, or `bootstrap_summary` for just the summary. Both use one total
per trial and temporary space for exact quantiles. Use `bootstrap_odp` when
you also need the fitted model and per-origin draws. The three functions
share the same seeded simulation and failure accounting.

Mack and ODP one-year runoff retain four portfolio series and three series
per origin. Allow eight bytes per sample per series plus working memory.
The limit of 100 million trials still permits requests larger than available
memory. Lifetime ODP draws include process variance for offsetting increases
and releases beyond year one. Recompute cached lifetime distributions when
upgrading.

Additional worked examples (`export_exhibit`, `odp_bootstrap_capital`, `multivariate_pic`, `ragged_subannual`) can be run with `cargo run --example <name>`.

The [one-year reserve capital worked example](https://github.com/SinisterRob/reserving-kernels/blob/main/docs/examples/one-year-reserve-capital.md) shows how to fit paid triangles, carry complete cash-flow records through dependent trials, and reconcile Euler capital from JSON and CSV.

## WebAssembly & Excel XLL

Build and smoke-test the browser WebAssembly binary locally (or download it from [GitHub Releases](https://github.com/SinisterRob/reserving-kernels/releases)):

```bash
rustup target add wasm32-unknown-unknown
cargo rustc --release --target wasm32-unknown-unknown --features wasm --lib --crate-type cdylib
node scripts/wasm-smoke.mjs
```

Call `rk_mack_total_reserve(n)` with the same dimension as the last successful `rk_mack(n, tail)`. A failed fit clears the total. A dimension mismatch returns `NaN` and leaves the stored result available for the correct dimension.

A 64-bit Windows Excel XLL add-in (`bindings/xll`) exposes 51 dynamic-array `RK.*` formulas across seven modules (triangle transforms, deterministic reserving, stochastic/Bayesian models, diagnostics/backtesting, subannual valuation, capital allocation, and excess layer pricing). See [`bindings/xll/README.md`](https://github.com/SinisterRob/reserving-kernels/blob/main/bindings/xll/README.md) or [GitHub Releases](https://github.com/SinisterRob/reserving-kernels/releases) for installation instructions and the complete formula reference.

## Actuarial Standards

`reserving-kernels` is provided "as-is" under the MIT or Apache-2.0 license and does not constitute an actuarial opinion, Statement of Actuarial Opinion, or regulatory advice. Under ASOP 23, ASOP 43, and ASOP 56, the practitioner remains solely responsible for data validation, assumption selection, and independent verification of all outputs.

## License

Dual-licensed under [MIT](https://github.com/SinisterRob/reserving-kernels/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/SinisterRob/reserving-kernels/blob/main/LICENSE-APACHE), at your option.

## Contributions

Bug reports, numerical parity checks, and feature requests are welcome via GitHub issues. External code pull requests are not being accepted at this stage.
