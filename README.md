<p align="center">
  <img src="https://raw.githubusercontent.com/SinisterRob/reserving-kernels/main/assets/banner.png" alt="reserving-kernels — Actuarial computing in Rust" width="100%" />
</p>

<p align="center">
  <strong>Pure Rust numeric kernels for P&amp;C actuarial reserving and reserve-risk capital modeling.</strong>
</p>

<p align="center">
  <a href="https://crates.io/crates/reserving-kernels"><img src="https://img.shields.io/crates/v/reserving-kernels?style=flat" alt="Crates.io" /></a>
  <a href="https://docs.rs/reserving-kernels"><img src="https://img.shields.io/docsrs/reserving-kernels?style=flat" alt="docs.rs" /></a>
  <a href="https://github.com/SinisterRob/reserving-kernels/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/SinisterRob/reserving-kernels/ci.yml?branch=main&label=CI&style=flat" alt="CI" /></a>
  <a href="https://github.com/SinisterRob/reserving-kernels/blob/main/Cargo.toml"><img src="https://img.shields.io/badge/Rust-1.97%2B-f97316?style=flat" alt="Rust 1.97+" /></a>
  <a href="#license"><img src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-30363d?style=flat" alt="License: MIT or Apache-2.0" /></a>
  <a href="https://github.com/SinisterRob/reserving-kernels/blob/main/src/lib.rs"><img src="https://img.shields.io/badge/unsafe-forbidden-30363d?style=flat" alt="No unsafe code" /></a>
  <a href="https://github.com/SinisterRob/reserving-kernels/blob/main/Cargo.toml"><img src="https://img.shields.io/badge/deps-serde%20only-30363d?style=flat" alt="Dependencies: serde only" /></a>
  <a href="#building-and-testing"><img src="https://img.shields.io/badge/target-wasm32-30363d?style=flat" alt="WebAssembly target" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="https://github.com/SinisterRob/reserving-kernels/blob/main/docs/examples/mack-chain-ladder-raa.md">Worked Example</a> &nbsp;·&nbsp;
  <a href="#implemented-modules">Modules</a> &nbsp;·&nbsp;
  <a href="#performance">Performance</a> &nbsp;·&nbsp;
  <a href="#verification">Verification</a> &nbsp;·&nbsp;
  <a href="#building-and-testing">Build &amp; Test</a> &nbsp;·&nbsp;
  <a href="https://github.com/SinisterRob/reserving-kernels/blob/main/docs/SOURCES.md">Literature</a>
</p>

---

`reserving-kernels` covers retrospective loss development, stochastic reserving, and the **reserve risk** module of capital modeling (1-year CDR, multi-line dependence, and capital allocation). Its companion crate [`pricing-kernels`](https://github.com/SinisterRob/pricing-kernels) covers prospective ratemaking and underwriting risk. Every method is implemented from peer-reviewed actuarial literature ([`docs/SOURCES.md`](https://github.com/SinisterRob/reserving-kernels/blob/main/docs/SOURCES.md)) and verified against published benchmark triangles ([`tests/source_benchmarks.rs`](https://github.com/SinisterRob/reserving-kernels/blob/main/tests/source_benchmarks.rs)).

## Why `reserving-kernels`?

- **Zero heavy dependencies:** Pure Rust with no BLAS, LAPACK, FFTW, or `ndarray`. Linear algebra, IRLS, and FFT routines are built in and compile cleanly to `wasm32` (`--features wasm`).
- **Validated flat triangles:** Row-major `f64` grids using `NaN` for unobserved cells, with explicit monotonicity validation and support for negative development in incurred or reinsurance triangles.
- **Deterministic by design:** Fixed-seed PRNG streams and custom samplers make ODP bootstraps, multi-line correlations, and Monte Carlo runs bit-identical across reruns on the same target/platform. Samplers call the platform `libm` (`exp`, `ln`, …), so results across different targets or OS toolchains may differ in the last few ulps.

## Quick Start

Add `reserving-kernels` to your `Cargo.toml`:

```toml
[dependencies]
reserving-kernels = "0.5"
```

Basic triangle reserving and aggregate loss convolution:

```rust
use reserving_kernels::{prelude::*, triangle};

fn main() -> Result<(), ReservingError> {
    // Build from upper-triangle rows (no manual NaN padding needed)
    let triangle = triangle![
        [100, 160, 195, 205],
        [120, 190, 232],
        [135, 218],
        [150],
    ]?;

    // Mack ultimate reserve & standard error
    let mack = triangle.mack(1.0)?;
    println!(
        "Mack reserve: {:.2} (SE: {:.2}, CV: {:.1}%)",
        mack.total_reserve,
        mack.total_standard_error,
        mack.total_cv * 100.0,
    );

    // Merz–Wüthrich 1-year Claims Development Result (Solvency II)
    let cdr = triangle.merz_wuthrich()?;
    println!("1-yr CDR SE:  {:.2}", cdr.total_cdr_standard_error);
    assert!(cdr.total_cdr_standard_error <= mack.total_standard_error);

    // Aggregate loss: Panjer recursion vs. FFT
    let freq = FrequencyDistribution::Poisson { lambda: 3.0 };
    let severity_pmf = [0.0, 0.5, 0.3, 0.2];
    let panjer = panjer_recursion(freq, &severity_pmf, 100.0, 128)?;
    let fft = fft_aggregate_loss(freq, &severity_pmf, 100.0, 128, None)?;
    assert!((panjer.mean - fft.mean).abs() < 1e-8);

    Ok(())
}
```

## Implemented Modules

`reserving-kernels` is organized into clean domain modules (`deterministic`, `stochastic`, `capital`, `excess`, `preprocessing`, `diagnostics`, `subannual`, `datasets`, `types`, `error`, `validate`, plus the zero-dep `triangle!` macro and optional `wasm_exports` behind `--features wasm`).

| Domain Module | Highlights |
| --- | --- |
| **`deterministic`** | Chain Ladder, Bornhuetter–Ferguson, Benktander, Cape Cod (standard & generalized), Berquist–Sherman, Munich & Double Chain Ladder, Schnieper, Separation, Credibility CL, ULAE/ALAE (`lae`), Adler–Kline & Wright Operational Time (`freq_sev`) |
| **`stochastic`** | Mack (uni/multivariate & BF), Merz–Wüthrich 1-yr CDR, England–Verrall–Wüthrich 1-yr run-off, ODP/Gamma/Tweedie GLMs, ODP Bootstrap, Paid–Incurred Chain, Clark MLE, PTF, Kalman, micro-reserving, Bayesian ODP Laplace & Meyers LCL/CCL |
| **`capital`** | Iman–Conover rank correlation, Student-$t$ / Clayton / Gumbel / HAC tail-dependent copulas, synchronized multi-line bootstrap, Panjer & FFT aggregate loss convolution, VaR/TVaR/RVaR, Euler & Myers–Read allocation |
| **`excess`** | Parametric severity & LEV/excess ratios, excess-layer simulation, and excess/limited loss development |
| **`preprocessing` & `diagnostics`** | Triangle transforms, ragged helpers, large-loss capping, trending, on-leveling, holdout LDF backtesting, roll-forwards, exhibits, and Mack diagnostic tests |
| **`subannual`** | Asymmetric grids (2:1/4:1/12:1), 7 sub-annual CDF/LDF interpolators (SWIMON, Spliced Weibull, IVF12), Bloom stubs, exact-age Clark & asymmetric ODP |

<details>
<summary><strong>Full module directory</strong></summary>

### Core (`types`, `error`, `validate`, `datasets`, `triangle!`)

| Module | Capabilities |
| --- | --- |
| `types`, `error`, `validate` | Pure row-major `Triangle` / `TriangleView`, `ReservingError` / `Result`, monotonicity policies, input validation, and `triangle!` literal macro |
| `datasets` | Zero-I/O benchmark triangles (RAA, GenIns, Quarg & Mack, Friedland Auto) |

### `deterministic` — Loss Development & Point Estimators

| Module | Capabilities |
| --- | --- |
| `deterministic::ldf` | Volume-weighted, simple, geometric, median, trimmed, last-N, and masked LDFs/CDFs |
| `deterministic::tail` | Bondy, Generalized Bondy, Exponential, Inverse Power, Weibull, Clark growth-curve, and Mack tail variance |
| `deterministic::chain_ladder` | Unchecked hot-path kernels and checked `ChainLadderEngine` |
| `deterministic::bf` | Bornhuetter–Ferguson reserve indications with scalar, vector, or a priori inputs |
| `deterministic::benktander` | Closed-form m-iteration credibility recursion and MSE-optimal weights |
| `deterministic::cape_cod`, `generalized_cape_cod` | Standard and decay-weighted Cape Cod ELR estimation |
| `deterministic::case_outstanding` | Paid-to-case and case-to-case development from aligned triangles |
| `deterministic::incremental_additive` | Exposure-weighted incremental loss ratios with optional trend |
| `deterministic::berquist_sherman` | Case-reserve adequacy restatement and paid disposal-rate interpolation |
| `deterministic::brosius`, `murphy` | Centered OLS credibility and generalized weighted-regression CL with exact MSE |
| `deterministic::separation` | Arithmetic and geometric separation of delay patterns and calendar inflation |
| `deterministic::credibility_cl` | Bühlmann–Straub shrinkage of LDFs toward collective priors with analytical MSEP |
| `deterministic::munich_chain_ladder` | Bivariate paid/incurred CL closing the paid-vs-incurred gap |
| `deterministic::schnieper` | Two-triangle True IBNR vs. IBNER separation with Mack-style MSEP |
| `deterministic::double_chain_ladder` | Paid + count deconvolution into reporting/payment delays, severity inflation, and RBNS/IBNR |
| `deterministic::lae` | Classical Paid-to-Paid, Kittel (1981), Mango–Allen (1995), and Johnson (1989) ULAE; paid-to-paid ALAE ratio triangles and Clark (2003) ALAE ODP-MLE |
| `deterministic::freq_sev` | Friedland Method 2 / Adler–Kline (1988) disposal-rate × severity and Wright (1990) operational-time Gamma GLM reserving |

### `stochastic` — Stochastic Reserving, 1-Year Risk & GLMs

| Module | Capabilities |
| --- | --- |
| `stochastic::mack`, `multivariate_mack` | Distribution-free CL standard errors (single & correlated multi-line) with stochastic tails |
| `stochastic::mack_bf` | Analytical BF MSEP decomposing process, prior, pattern, and interaction variance |
| `stochastic::merz_wuthrich` | 1-year Solvency II CDR analytical MSEP and multi-year run-off decomposition |
| `stochastic::reserve_runoff` | England–Verrall–Wüthrich (2019) fixed-history 1-year re-reserving simulation (Mack & ODP) |
| `stochastic::multivariate_cl` | Joint K-line Diagonal MCL and General GMCL with full cross-line covariance |
| `stochastic::paid_incurred_chain` | Bayesian log-normal joint paid/incurred model with closed-form posterior & MSEP |
| `stochastic::hertig` | Exact closed-form log-normal link-ratio moments and quantiles |
| `stochastic::kalman_reserving` | Recursive Kalman filter over calendar diagonals for dynamic inflation shifts |
| `stochastic::micro_reserving` | Individual-claim reserving (NHPP, reporting delay, multi-state RBNS + IBNR simulation) |
| `stochastic::clark_mle` | Loglogistic & Weibull growth-curve ODP MLE with Cramér–Rao standard errors |
| `stochastic::ptf_regression` | Probabilistic Trend Family log-linear regression for accident, dev, and calendar trends |
| `stochastic::glm_reserving` | Built-in Householder QR IRLS engine for ODP, Gamma, Tweedie, and Log-normal GLMs |
| `stochastic::bootstrap_odp` | ODP GLM bootstrap with hat-matrix leverages, process variance, and 1-year CDR re-reserving |
| `stochastic::bayesian_reserving` | Empirical Bayes / Laplace-approximated Bayesian ODP Chain Ladder and Laplace-SNIS Meyers LCL, CCL, and Bivariate CCL (CAS Monograph 1) |

### `capital` — Dependence, Aggregate Loss & Capital Allocation

| Module | Capabilities |
| --- | --- |
| `capital::dependence` | Iman–Conover rank reordering, synchronized multi-line ODP bootstrap, and re-exported tail-dependent copulas |
| `capital::copulas` | Multivariate Student-$t$ (with Jacobi non-PSD repair), $d$-dimensional Clayton & Gumbel Marshall–Olkin copulas, and Gumbel Hierarchical Archimedean Copulas (HAC) |
| `capital::reserve_distribution` | Empirical moments, VaR, coherent TVaR, and RVaR |
| `capital::aggregate_loss` | Panjer (a, b, 0) recursion, exponentially tilted FFT, and severity discretization |
| `capital::capital_allocation` | Euler allocation (TVaR, RVaR, SD) and Myers–Read marginal default-put allocation |

### `excess`, `preprocessing`, `diagnostics` & `subannual`

| Module | Capabilities |
| --- | --- |
| `excess::severity`, `excess_layers`, `excess_development` | Closed-form LEV/survival/PDF, excess layer simulation, and excess/limited development factors |
| `diagnostics` | Mack Spearman & calendar-year tests, actual vs. expected, leave-one-out fragility, and paid/incurred reconciliation |
| `subannual` | Asymmetric grids (2:1/4:1/12:1), 7 CDF/LDF interpolators (SWIMON, Spliced Weibull, IVF12), Bloom stubs, asymmetric CL/BF/Cape Cod/Clark/ODP, and parity checks |
| `preprocessing::triangle`, `triangle_algebra`, `ragged` | Cumulative/incremental transforms, ragged link selectors, and allocation-free slice kernels |
| `preprocessing::selection`, `reserve_rollforward`, `exhibit` | Holdout LDF backtesting, valuation roll-forwards, and JSON exhibit DTOs |
| `preprocessing::large_loss`, `trend`, `onlevel`, `count_development`, `apriori`, `aggregate` | Large-loss capping, trending, parallelogram on-leveling, count development, a priori builders, and aggregation |

</details>

## Performance

Single-threaded benchmarks on an Intel Core i9-14900K comparing `reserving-kernels` (`--release`) against `mages/ChainLadder` 0.2.21 (R) and `casact/chainladder-python` 0.10.1 (Python) on identical triangles. Reference numbers come from [`scripts/parity_r.R`](https://github.com/SinisterRob/reserving-kernels/blob/main/scripts/parity_r.R) and [`scripts/parity_python.py`](https://github.com/SinisterRob/reserving-kernels/blob/main/scripts/parity_python.py), which assert numerical parity within explicit tolerances (and exit non-zero on mismatch) before reporting timings:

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

<details>
<summary><strong>Additional i9-14900K Rust kernel latencies (29 more kernels in <code>benches/kernels.rs</code>)</strong></summary>

| Kernel | Median (`i9-14900K`) | Domain |
| --- | :---: | :---: |
| Excess Layers Lookup (65k sims) | **34.6 ns** | `excess` |
| Bornhuetter–Ferguson (Friedland 10×10) | **0.29 µs** | `deterministic` |
| Cape Cod (Friedland 10×10) | **0.42 µs** | `deterministic` |
| Munich Chain Ladder (Quarg & Mack 7×7) | **0.56 µs** | `deterministic` |
| Mack (2008) BF MSEP (GenIns 10×10) | **0.58 µs** | `stochastic` |
| ODP Fit (GenIns 10×10) | **0.73 µs** | `stochastic` |
| SWIMON Sub-Annual Interpolation (120m) | **1.86 µs** | `subannual` |
| General Multivariate CL (GMCL, 2-line 10×10) | **3.32 µs** | `stochastic` |
| Merz–Wüthrich 1-Yr CDR (40×40) | **4.56 µs** | `stochastic` |
| Paid–Incurred Chain (Friedland 10×10) | **6.94 µs** | `stochastic` |
| Coherent TVaR (10k scenarios) | **9.83 µs** | `capital` |
| Panjer Recursion (512 steps) | **13.9 µs** | `capital` |
| Double Chain Ladder (40×40) | **15.4 µs** | `deterministic` |
| Clark Cape Cod MLE (Friedland 10×10) | **15.5 µs** | `stochastic` |
| PTF Log-Linear Regression (GenIns 10×10) | **16.9 µs** | `stochastic` |
| Reserve Distribution Summary (10k scenarios) | **19.3 µs** | `capital` |
| Multivariate Mack (2-line 40×40) | **22.3 µs** | `stochastic` |
| Clark Weibull MLE (GenIns 10×10) | **25.9 µs** | `stochastic` |
| Kalman State-Space Filter (GenIns 10×10) | **26.7 µs** | `stochastic` |
| Gamma GLM Reserve (GenIns 10×10) | **87.3 µs** | `stochastic` |
| Tilted Radix-2 FFT Aggregate Loss (4,096 pts) | **122 µs** | `capital` |
| Euler TVaR Capital Allocation (10k × 5 lines) | **129 µs** | `capital` |
| Myers–Read Allocation (10k × 5 lines) | **168 µs** | `capital` |
| Synchronized Multi-Line ODP Bootstrap (2-line, 500 sims) | **191 µs** | `capital` |
| ODP 1-Yr CDR Bootstrap (GenIns, 1k sims) | **226 µs** | `stochastic` |
| Iman–Conover Rank Correlation (2k × 3 lines) | **314 µs** | `capital` |
| ODP 1-Yr Reserve Run-Off (GenIns, 1k sims) | **0.34 ms** | `stochastic` |
| Mack 1-Yr Reserve Run-Off (GenIns, 1k sims) | **0.40 ms** | `stochastic` |
| Individual-Claim Micro-Reserving (1k sims) | **1.57 ms** | `stochastic` |

</details>

*Notes:*

- *Ratios compare a compiled Rust kernel against end-to-end R / Python calls, so they include interpreter, DataFrame, and S3/S4 object overhead, not just the numerical work.*
- *The ODP GLM row is not like-for-like: for the cross-classified ODP design `stochastic::glm_reserving` uses the exact closed-form volume-weighted chain-ladder MLE fast path, whereas R `glmReserve` and chainladder-python fit the GLM by iterative IRLS. Iterative GLM fits in this crate (e.g. Gamma GLM, 87.3 µs above) are the closer comparison.*
- *All point estimates and Mack / Merz–Wüthrich standard errors were verified for numerical parity before timing.*

## Verification

Kernels are tested against published actuarial datasets and closed-form mathematical identities:

- **Worked example:** [Mack Chain-Ladder in Rust: A Worked Example](https://github.com/SinisterRob/reserving-kernels/blob/main/docs/examples/mack-chain-ladder-raa.md) reproduces Mack (1993) Table 2 on the RAA 10×10 triangle cell-for-cell (`cargo run --example mack_raa`).
- **Benchmark triangles:** Mack (1993) RAA, Taylor & Ashe / England & Verrall GenIns, Friedland US Industry Auto, and Quarg & Mack (2004).
- **1-Year Solvency & Sub-Annual Parity:** England, Verrall & Wüthrich (2019) Table 2 fixed-history 1-year re-reserving (`stochastic::reserve_runoff`) and Robbin (2018) SWIMON equilibrium IBNR monotonicity (`subannual`).
- **Exact identities:** Merz–Wüthrich multi-year run-off summing to Mack ultimate MSEP; ODP GLM matching exact analytical leverages and dispersion; Panjer vs. FFT aggregate loss agreement; and full-allocation conservation for Euler TVaR and Myers–Read.

Full citations and equation mappings live in [`docs/SOURCES.md`](https://github.com/SinisterRob/reserving-kernels/blob/main/docs/SOURCES.md); parity tests live in [`tests/source_benchmarks.rs`](https://github.com/SinisterRob/reserving-kernels/blob/main/tests/source_benchmarks.rs).

## Building and Testing

```bash
# Run unit, integration, doctest, and benchmark-parity tests
cargo test --all-targets --all-features
cargo test --doc --all-features

# Run the Mack (1993) RAA worked example or JSON exhibit example
cargo run --example mack_raa
cargo run --example export_exhibit

# Run Criterion benchmarks (benches/kernels.rs & benches/triangle_algebra.rs)
cargo bench --bench kernels -- --save-baseline main
cargo bench --bench kernels -- --baseline main

# Profile a specific kernel under release optimization (requires samply)
samply record cargo bench --bench kernels -- glm_odp_genins --profile-time 5
```

## WebAssembly

Get the `.wasm` binary from [GitHub Releases](https://github.com/SinisterRob/reserving-kernels/releases) or build and smoke-test it locally.

```bash
rustup target add wasm32-unknown-unknown
cargo build --release --target wasm32-unknown-unknown --features wasm
node scripts/wasm-smoke.mjs
```

The module exports a C ABI callable from JavaScript. Serve the binary over HTTP and instantiate it from a browser ES module. This example fits Mack to a 4×4 cumulative triangle and copies the per-origin reserves out of WASM memory.

```javascript
const response = await fetch("./reserving_kernels.wasm");
const { instance } = await WebAssembly.instantiate(await response.arrayBuffer());
const rk = instance.exports;
const rows = [[100, 160, 195, 205], [120, 190, 232], [135, 218], [150]];
const n = rows.length;
const stride = rk.rk_tri_stride();
if (n > rk.rk_n_max()) throw new RangeError("Triangle exceeds WASM capacity");

const input = new Float64Array(rk.memory.buffer, rk.rk_tri_ptr(), stride ** 2);
input.fill(NaN);
rows.forEach((row, index) => input.set(row, index * stride));

const standardError = rk.rk_mack(n, 1.0);
if (!Number.isFinite(standardError)) throw new Error("Mack calculation failed");
const reserves = new Float64Array(rk.memory.buffer, rk.rk_res_ptr(), n).slice();
const totalReserve = rk.rk_mack_total_reserve(n);
console.log({ reserves, totalReserve, standardError });
```

Each instance uses shared scratch buffers and supports up to `rk_n_max()` (20) origins; a larger `n` is rejected rather than truncated. The `rk_ldf_*` exports return the number of LDFs written (`0` is valid for `n = 1`) or `-1` on invalid input; other count exports return `0` and scalar exports return `NaN` on invalid input, with stale output buffers cleared to `NaN`. Panics are converted to these error statuses only on native/Miri builds; on `wasm32-unknown-unknown` (`panic = "abort"`) a panic traps the instance, so re-instantiate it after a `WebAssembly.RuntimeError`. Finish each calculation and copy its outputs before starting another on the same instance. The [runtime smoke test](scripts/wasm-smoke.mjs) also shows how to call Chain Ladder, Bornhuetter–Ferguson, Cape Cod, and Brosius.

## Excel XLL

Use `reserving-kernels-<version>-windows-x64.xll` from [GitHub Releases](https://github.com/SinisterRob/reserving-kernels/releases) when available. CI also uploads an XLL artifact. To build it yourself, run these commands from the repository root in PowerShell with 64-bit Windows Rust and the MSVC build tools installed.

```powershell
rustup target add x86_64-pc-windows-msvc
cargo build --manifest-path bindings/xll/Cargo.toml --release --target x86_64-pc-windows-msvc
Copy-Item bindings/xll/target/release/reserving_kernels_xll.dll reserving-kernels-windows-x64.xll
```

In 64-bit desktop Excel for Windows, go to **File → Options → Add-ins → Manage Excel Add-ins → Go → Browse** and select the `.xll`. Use a version of Excel that supports dynamic arrays for the spill results shown below. [Microsoft's add-in installation instructions](https://support.microsoft.com/en-us/excel/add-or-remove-add-ins-in-excel)

If Excel blocks a downloaded XLL, verify it against the release checksum before unblocking the file. [Microsoft's instructions for unblocking a single trusted XLL](https://support.microsoft.com/en-gb/excel/excel-is-blocking-untrusted-xll-add-ins-by-default)

| Formula | Spill columns in order | Minimum input |
| :--- | :--- | :---: |
| `=RK.CHAIN_LADDER(A1:D4)` | Ultimate, reserve | 2×2 |
| `=RK.MACK(A1:D4, 1.05)` | Ultimate, reserve, standard error | 3×3 |

Use a square cumulative triangle of up to 512 origins with the oldest origin first, development ages from left to right, and blank cells below the observed triangle. Both functions use volume-weighted development factors and append a totals row. Mack's total standard error includes covariance across origins. The optional tail factor defaults to `1.0` and must be finite and at least `1.0`. Invalid layouts or input types return `#VALUE!`. Numeric validation failures return `#NUM!`.

## Actuarial Standards & Disclaimer

`reserving-kernels` is a general-purpose open-source numerical library provided **"as-is"** under the MIT or Apache-2.0 license. It does **not** constitute an actuarial opinion, Statement of Actuarial Opinion (SAO), reserve certification, or regulatory advice. Under **ASOP 56 (Modeling)**, **ASOP 23 (Data Quality)**, and **ASOP 43 (Property/Casualty Unpaid Claim Estimates)**, the actuary or practitioner using this software remains solely responsible for data validation, model and assumption selection, jurisdictional compliance, and independent verification of all outputs for their specific portfolio and intended purpose.

## License

Licensed under either of [MIT](https://github.com/SinisterRob/reserving-kernels/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/SinisterRob/reserving-kernels/blob/main/LICENSE-APACHE) at your option.
