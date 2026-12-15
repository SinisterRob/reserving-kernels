# Changelog

All notable changes to `reserving-kernels` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.4] - 2026-12-15

### Upgrade guidance
- Recheck projections that used irregular observation schedules or extreme loss scales. Previously ignored observations, stricter validation and corrected variances can affect reserves and uncertainty estimates.
- Check fit status and worksheet errors when recalculating models. Some seeded stochastic results also change. Keep the previous inputs and seeds for comparison.

### Added
- Use `Triangle::staircase_view()` to verify that a raw square solver can use all observations. The existing `view()` method still returns raw dimensions and data.
- Compare eight R and five Python estimates with the current Rust build using `scripts/verify_parity.py`. Export fixture cells, results and Clark fit diagnostics as JSON.

### Fixed
- Use compensated sums for volume-weighted development in raw, owned, masked, Mack, diagnostic and WASM calculations. When large and small origins occur together, selected factors and downstream estimates can change in the last few digits.
- Reject row widths larger than the development grid. Ragged selectors return NaN on overflowing dimensions.
- Preserve finite fractional powers for extreme stub development ratios. Flag exact-age Clark fits near the shape limits as unconverged.
- Limit publication to matching tag pushes. Manual Release runs verify and build only. Stable releases retire strictly older versions after verifying the new assets or active crate, and reject a stale tag if a newer stable version is already live.
- The ODP GLM uses paired origins for link ratios even when the newest origin dominates the column. GLMs reject non-finite results in the original currency units. Tweedie powers just above one reject negative increments consistently.
- Owned staircase-only fits reject irregular observation counts across single, paired and synchronized inputs. Check for `NotSquare` and `ShapeMismatch` when migrating. Rerun any fit that previously ignored payments below the anti-diagonal.
- Health, residuals, link ratios, calendar effects and Cape Cod diagnostics follow the owned triangle's observed prefixes. Supply calendar periods for the Mack calendar test on irregular data.
- Clark and exact-age Clark use loss-relative optimization steps and convergence checks. PTF preserves model selection scores and uncertainty when all precision weights are rescaled.
- Kalman updates preserve small observation variance with diffuse priors. Mack BF retains late-period uncertainty and rejects non-finite totals. Hertig and paid-incurred calculations handle extreme log links. The mature paid-incurred ultimate equals observed incurred exactly.
- Bayesian ODP and Meyers projections preserve representable losses outside the previous log range of −40 to 40. Meyers prior centers also preserve amounts below one. Recompute affected fits, including seeded simulations.
- An exhausted Meyers optimizer line search keeps the last accepted state. Non-finite gradients no longer signal convergence. Weighted spreads handle extreme units and ignore zero-weight draws.
- WASM returns NaN for a Mack total requested at a different dimension. Excel distinguishes numeric NaN from a blank, checks observed rows against subannual grids, preserves small tails and cash flow fractions, and truncates UTF-16 strings at character boundaries.
- Excel `RK.CLARK_MLE`, `RK.CLARK_EXACT_AGE`, `RK.GLM` and `RK.BAYESIAN_ODP` return `#NUM!` for unconverged fits. The Rust results retain their convergence flags and diagnostics.
- Mack and ODP one-year runoff reject scenario counts outside 1 through 100,000,000 before allocating. Bootstrap failure rates exactly equal to the configured maximum are accepted.
- ODP process sampling rejects unrepresentable Gamma and Poisson parameters. Analytic prediction errors stay finite when adding two finite variances would overflow.
- Correct lifetime ODP runoff variance when future increases and releases offset. Seeded lifetime results can change for these paths. Year-one simulation uses the original draw stream.
- Triangle accessors now reject coordinates that would alias another row. Right-triangle geometry handles extreme indices without wrapping.
- Validated development factors reject unrepresentable cumulative factors and maturity percentages. WASM projection errors clear the affected outputs.
- Reject overflowing reserve movements, interim BF and Cape Cod results, and invalid subannual grid dimensions. Weighted stub ages remain finite for large exposure weights.
- Repair the independent R and Python comparisons for GLM totals, Mack variance selection and Clark projections.
- Skip invalid or already observed backtest targets and scale signed and squared prediction errors before aggregation.

### Changed
- Meyers importance sampling pools draws in place and reuses the nonlinear parameter storage for per-origin predictions. Bayesian ODP reuses a converged fixed-prior fit.
- `bootstrap` and `bootstrap_summary` skip retaining and summarizing per-origin simulations. `bootstrap_odp` continues to provide the full origin distributions.
- Accumulate volume-weighted development factors in row order, scanning each rectangular observation prefix once.
- Refresh the Serde lockfiles for Rust and Excel and the development dependency on serde_json. Reconcile one-year capital exports in Linux CI.

## [0.7.3] - 2026-12-04

### Changed
- Depend on published [`actuarial-core`](https://crates.io/crates/actuarial-core) `0.2.1` from crates.io (standalone CI and packaging ready) and aligned `reserving-kernels-xll` to `0.7.3`.

### Fixed (Pass 3 adversarial hardening: XLL FFI, subannual, serde)
- **Excel XLL FFI (`bindings/xll`)**: capped `vector_any` and `matrix` at `1_048_576` cells before allocation (preventing Excel host OOM abort on full-sheet ranges); rejected out-of-range `f64` values in `opt_usize` instead of saturating to `usize::MAX`; accepted 1-element scalar Excel inputs in `vector()`.
- **Subannual kernels (`subannual`)**: rejected non-finite `pos_mu` / `pos_mu * inv_phi` in `odp_asymmetric` (preventing silent `0.0` reserve bias); checked reciprocals, ratios, and scale-normalized slopes in `interp` and `stub`; capped `clark_exact` Fisher matrix dimension (`2_048`) and guarded `sigma_sq` / covariance finiteness.
- **Deserialization invariants**: added `#[serde(try_from)]` validation on `ImanConoverResult` and `MicroReservingModel`, vector-length bounds in `HertigResult::origin_reserve_quantile`, and inherited `LognormalLayerModel` serde validation from `actuarial-core 0.2.1`.

## [0.7.2] - 2026-12-04

### Changed
- Extracted shared pure-Rust numerical primitives and risk building blocks into [`actuarial-core`](https://crates.io/crates/actuarial-core) (`0.2`) and delegated `linalg`, `special`, `DeterministicRng` / `DeterministicRng4`, `correlation`, `copulas`, `capital_allocation`, `reserve_distribution`, `aggregate_loss`, `excess::severity`, and `excess::excess_layers` to it (-4,448 LOC with full API compatibility).

### Fixed
- **Safety & deserialization:** `GumbelHac` validates on deserialization (`#[serde(try_from)]`) and checks `total_dim` addition for overflow; added `MAX_COPULA_SAMPLES`, `MAX_AGGREGATE_GRID_SIZE`, and sample caps in `micro_reserving::simulate_reserves` and `LognormalLayerSampler::try_new`.
- **Micro-reserving:** `fit_from_claims` and `simulate_reserves` reject non-finite claim timestamps up front and guard `exp()` / Welford moments against overflow to `inf`/`NaN`.
- **Numerical scale & overflow:** scale-normalized `euler_sd_allocation` by `‖·‖_∞` (preventing `inf / inf = NaN` at `~1e160`); added finiteness guards in `hertig`, `kalman_reserving`, `onlevel`, and `excess::severity`; switched all four remaining `(a * a / b)` Mack min-rule copies (`hertig`, `paid_incurred_chain`, `multivariate_mack`, `mack_bf`) to overflow-safe `a * (a / b)`.
- **Policy & WASM boundary:** `asymmetric_chain_ladder` honors `MonotonicityPolicy` for tail validation; `rk_mack` routes through checked `mack::analyze` (clearing all static buffers on error) and `rk_bf_expected_from_premium` guards product overflow.

## [0.7.1] - 2026-12-02

Fixes the two review findings on PR #14.

### Fixed

- `special::student_t_cdf` (and the Student-t copula) no longer returns `NaN` for
  finite `|x| > ~1.34e154`, where `x²` overflows; the transformation switches to
  log space and returns the correct endpoint probabilities.
- `bayesian_odp_laplace` reports the dispersion at which the MAP, posterior
  covariance and log marginal likelihood were evaluated (previously a fresh
  Pearson estimate, inconsistent when the `(θ, φ)` fixed point hit its
  iteration cap), and `converged` is now `false` when that fixed point does not
  converge.

## [0.7.0] - 2026-12-02

This release applies the 2026-12-02 peer review. It is **breaking** (pre-1.0 minor):
some result structs gain fields, several inputs that used to return `Ok` with
wrong or NaN numbers now return errors, and a few defaults move to the
reference conventions. Numbers change where noted.

### Fixed (critical)
- **Backtest look-ahead and ragged geometry** (`preprocessing::selection::backtest`, `Triangle::backtest`): holdouts are now whole calendar periods built from each row's observed counts, and every cell in a held-out period (including first-development cells) is masked from training. Previously ragged/rectangular triangles held out interior cells while training on later diagonals, and `holdout_diagonals >= 2` predicted held-out cells from same-window data. New `holdout_last_k_calendar_periods(&Triangle, k)`; `LastN(0)` candidates are rejected; composite scores use the same holdout.

### Fixed
- **Panics on public input:** `rvar` / `euler_rvar_allocation` on adjacent-float probability bands; `Triangle::get` / `TriangleView::get` out of range (now `NaN`), and row-slicing kernels on malformed views (`chain_ladder`/`bf`/`brosius`/`cape_cod` unchecked projections, diagnostics, `preprocessing::triangle`, Mack unchecked); bootstraps with huge `iterations` (now `InvalidIterations` above `MAX_BOOTSTRAP_ITERATIONS` / `SYNCHRONIZED_MAX_ITERATIONS` / `ASYMMETRIC_MAX_ITERATIONS` = 10⁸).
- **Silent data loss:** `Triangle::cap`, `excess`, `layer`, `detrend`, `retrend` keep every observed cell (they dropped cells beyond the anti-diagonal and rejected rectangular triangles).
- **Rectangular views:** `TriangleView::is_scheduled_observed` uses each row's observed prefix when `n_origins != n_devs`; view-based LDF selectors, link-ratio and structural diagnostics, `latest_diagonal`, and `total_paid` read every observed link instead of the leading square block. New `TriangleView::observed_len`, `latest_observed`, `is_well_formed`.
- **WASM C-ABI:** exports reject non-finite or negative observed cells, invalid LDF buffers, and negative premium / expected ultimates with the error status (previously success with NaN or wrong outputs).
- **Munich Chain Ladder:** undefined `σ`/`τ` are filled by log-linear extrapolation by default, matching chainladder-python and R ChainLadder (paid ultimates moved 1–1.6% toward the references); `SigmaExtrapolation::MackMinRule` keeps the old rule (`project_with_sigma_extrapolation`, builder `.sigma_extrapolation(..)`).
- **Mack family:** `analyze_with_options` rejects zero-to-positive pairs like `analyze`; diagonal multivariate CL uses Mack LDFs/σ² (it inflated LDFs and under-stated MSE on zero cells); GMCL falls back per link when the Gram matrix is ill-conditioned (`fallback_links`, `GMCL_MAX_CONDITION`) and clamps Σ off-diagonals; Mack-BF chain-ladder-implied cross-origin covariance and direct-incremental pattern SE corrected (GenIns total SE 1,336,267 → 1,189,395).
- **Clark:** `ClarkMleResult` gains `converged` / `at_bound` and `ClarkExactAgeResult` gains `converged`, using gradient tolerances relative to the likelihood scale (fits on the search box were reported as clean `Ok`).
- **ODP bootstrap:** an observed non-zero increment in a zero-mean cell is an error (it was dropped from residuals, `N` and φ); `OdpFit::structural_zero_cells`.
- **GLM / Bayesian / PTF:** `fit_glm` drops non-estimable columns like `fit_odp` (`structural_zero_cells`); internal scale normalisation makes log-link GLMs unit-invariant; exhausted step-halving keeps the previous iterate and reports `converged = false`; PTF skips non-positive cells as documented; the Meyers ESS gate compares pooled ESS with pooled draws (`n_draws`) and the bivariate CCL gate runs after box rejection.
- **Capital / excess:** Higham repair feeding a sampler floors `δ` at `SAMPLING_MIN_EIGENVALUE`; `stop_loss_premium` checks truncated/aliased mass (`stop_loss_premium_with_tolerance`); lognormal LEV is accurate when the mean overflows; unlimited lognormal layers use the direct excess; `LayerSpec::from_attachment_top` rejects `top < attachment`; `achieved_*_at` return `NaN` out of range; the synchronized bootstrap checks full residual coordinate sets.
- **Special functions:** one implementation in `special` — Student-t CDF accurate for huge `ν` (was above `Φ` at `ν = 9e7`) and correct at `±∞`; inverse normal CDF refined by a Halley step (≈1e-15); a single Pearson/Spearman shared by diagnostics and capital.
- **Other:** `Triangle::try_new` stores unobserved cells as `NaN` and rejects `0 × 0`; `Triangle::latest_diagonal` never returns silent zeros; `ReserveRollForward::between` accepts new origins; the exhibit bundle honours the monotonicity policy and reports optional Mack/Brosius failures in `validation`; `DevelopmentFactors::with_tail_and_policy` / `Tail::resolve_with_policy` accept sub-unity tails under `AllowNegativeIncrements`; inverse-power sub-annual extrapolation no longer jumps to 1 past a sub-unity anchor; `fit_odp` reports an all-zero denominator as `DivideByZero`; XLL strings capped at the XLOPER12 limit and empty ranges return `#N/A`.

### Changed
- Kalman, Hertig and micro-reserving now return errors on inputs they previously answered with placeholder values (2×2 triangles without an observation variance, non-converged ρ).
- `Cargo.lock` is committed; a yanked dev-only `pin-project-lite` was updated.
- README build instructions use `cargo rustc --crate-type cdylib` for the WASM module.

### Tests
- Pinned published values: Merz–Wüthrich (2008) per-origin and total CDR, Mack (1994) Appendix G/H on RAA, Quarg–Mack MCL ultimates (vs chainladder-python), the Clark/MW parity-script values, and high-precision special-function references.

### Added
- `var_least_index` returns the least-quantile rank for callers with a sorted sample.
- `tvar_scenario_weights` exposes tie-symmetric weights for applying the same portfolio tail to any scenario-aligned component.
- A worked one-year reserve-capital example exports two lines' paid development, closing reserves, and portfolio tail weights as JSON or CSV.

### Changed
- Synchronized ODP bootstrap applies the ODP family's default 1% joint failure limit. Use `synchronized_odp_bootstrap_with_numerics` or `SynchronizedBootstrap::numerics` to set an explicit tolerance, including zero for alignment with another model.

### Fixed
- Least-quantile VaR selects the correct rank at floating-point empirical CDF boundaries and distinguishes neighboring probabilities.
- Roll-forward rejects oversized and sparse triangle views and non-finite opening totals with typed errors.
- Dependence diagnostics preserve Pearson correlation across extreme monetary scales. JSON round-trips preserve undefined correlations and unobserved ODP increments as `NaN` in Rust and `null` in JSON.
- Local Serena configuration is excluded from crate packaging.

## [0.6.1] - 2026-11-30

### Added
- **Excel XLL 7-module finalization (`bindings/xll`, 51 `RK.*` UDFs):**
  - Refactored the XLL into 7 modules matching `src/` 1:1 (`udf_triangle`, `udf_deterministic`, `udf_stochastic`, `udf_diagnostics`, `udf_subannual`, `udf_capital`, `udf_excess`).
  - Added 12 final institutional UDFs: `RK.TREND`, `RK.LAYER_TRIANGLE`, `RK.ONLEVEL`, `RK.ALAE_RATIO`, `RK.GLM`, `RK.KALMAN`, `RK.PTF`, `RK.INTERIM_BF`, `RK.INTERIM_CAPE_COD`, `RK.CLARK_EXACT_AGE`, `RK.MYERS_READ`, and `RK.ILF`, with full Formula Wizard metadata, unit tests, and grouped `README.md` tables.

## [0.6.0] - 2026-11-30

### Added
- **Ergonomic core API (`Triangle`, `prelude`, `triangle_ops`):**
  - Ragged/rectangular `Triangle` constructors (`from_rows`, `from_incremental_rows`, `from_flat`, `triangle!` macro), `MonotonicityPolicy::AllowNegativeIncrements` default, `.with_monotonicity(...)`, `.observed_counts()`, and `.is_ragged()`.
  - Composable `triangle.ldfs(method)?.with_tail(Tail::...)`, `DevelopmentFactors::from_ldfs(...)`, `APriori<'a>`, and unified `ReserveResult` trait across 23 deterministic, stochastic, and subannual models.
  - Zero-argument defaults plus fluent builders (`mack`/`mack_with`, `merz_wuthrich`/`merz_wuthrich_with`, `brosius`/`brosius_with`, `bootstrap_odp` with `.run()`, `.run_cdr()`, `.run_one_year_runoff()`, `MunichChainLadder::new`, `murphy`/`hertig`/`kalman`, `bf`, `incremental_additive`, `mack_bf`, `bayesian_odp`, `paid_incurred_chain`).
  - `triangle.diagnostics()` facade + `.summary()`, `triangle.backtest()` builder + `CandidateSelector::standard_family()`, `ReserveRollForward::between(...)`, `ReserveDistribution<'a>`, `SynchronizedBootstrap` & `ImanConover` builders, `PortfolioSummary`, `LayerSpec::xs`/`ground_up`, `SeverityDistribution::lev`/`layer`/`ilf`, `Triangle::cap`/`excess`/`layer`/`detrend`/`retrend`, grouped `raw::*` L0/L1 re-exports, and concise `fmt::Display` implementations across core result types.
- **Excel XLL add-in (`bindings/xll`) expanded to 39 institutional `RK.*` UDFs** across 5 modules:
  - Triangle transforms, LDFs & cashflows: `RK.LDFS`, `RK.TAIL_FIT`, `RK.PROJECT_TRIANGLE`, `RK.INCREMENTAL`, `RK.CUMULATIVE`, `RK.CASHFLOWS`
  - Deterministic reserving & LAE: `RK.CHAIN_LADDER`, `RK.BF`, `RK.BENKTANDER`, `RK.CAPE_COD`, `RK.BROSIUS`, `RK.MUNICH_CL`, `RK.INCREMENTAL_ADDITIVE`, `RK.CASE_OUTSTANDING`, `RK.SEPARATION`, `RK.MURPHY`, `RK.CREDIBILITY_CL`, `RK.ULAE`
  - Stochastic, Bayesian & Solvency II: `RK.MACK`, `RK.MERZ_WUTHRICH`, `RK.BOOTSTRAP_ODP`, `RK.BOOTSTRAP_CDR`, `RK.CLARK_MLE`, `RK.MACK_BF`, `RK.PAID_INCURRED_CHAIN`, `RK.HERTIG`, `RK.BAYESIAN_ODP`
  - Diagnostics, backtesting, roll-forward & subannual: `RK.MACK_TESTS`, `RK.DIAGNOSTICS`, `RK.BACKTEST`, `RK.ROLLFORWARD`, `RK.INTERP_PATTERN`, `RK.ASYMMETRIC_CL`
  - Capital, dependence & excess layer pricing: `RK.RISK_METRICS`, `RK.EULER_ALLOCATION`, `RK.IMAN_CONOVER`, `RK.LAYER_LOGNORMAL`, `RK.LAYER_SEVERITY`, `RK.AGGREGATE_LOSS`
  - Added ragged/rectangular Excel range marshaling, dynamic matrix and mixed string/number/blank table returns with safe `xlAutoFree12` cleanup, Formula Wizard help strings, and comprehensive unit tests.

### Changed
- **Release automation (`.github/workflows/release.yml`):** Stable `v*` releases now automatically prune older GitHub Releases (preserving git tags) in addition to auto-yanking older active crates.io versions so only the latest stable release remains active on both channels.

## [0.5.1] - 2026-11-29

### Fixed
- **LDF & CDF guards (`deterministic::ldf`):** Added CDF finiteness checks to `DevelopmentFactors::from_ldfs` and `with_tail`, switched all L0/L1 shape checks to `checked_mul`/`checked_add` (including overflow-safe `is_observed_right_triangle`), aligned L0/L1 volume-weighted and `weighted_volume_ldfs` non-finite denominator guards with `averaging::volume_weighted`, and made `extrapolate_mack_min_rule` overflow-safe (`a * (a / b)`).
- **Bornhuetter–Ferguson (`deterministic::bf`):** `project_unchecked` now keeps `expected_ultimate` length `n` (padded with `NaN` if short / sliced if long) consistent with all other projection vectors.
- **Tail fitting (`deterministic::tail`):** Added `slope`/`intercept` finiteness guard in `ols_fit`, `tail_factor` finiteness guard and overflow-safe `process_se` ratio in `clark_tail`, and upfront `validate_nonnegative_finite_slice` validation in `estimate_mack_tail_spec`.
- **Policy-aware tail validation (`deterministic::brosius`, `murphy`, `berquist_sherman`):** Switched `brosius::project_with_fit_rule`, `murphy::analyze`, and `berquist_sherman::adjust_case_reserves` to `validate_tail_with_policy` so sub-unity tails (`0 < tail < 1`) are accepted under `MonotonicityPolicy::AllowNegativeIncrements`.
- **Murphy (`deterministic::murphy`):** Guarded `m_ult` and `total_mse` finiteness *before* `.max(0.0)` so `NaN` cannot silently become `0.0`, and added fail-fast weight finiteness checks on `x.powf(-delta)`.
- **Cape Cod, Generalized Cape Cod, Case Outstanding & Incremental Additive:** Aligned non-finite denominator guards (`NotFinite` vs `DivideByZero`), unified validation through `validate_cumulative_with_factors`, and guarded `fit_severity_trend` rate finiteness.

### Changed
- **Release workflow & docs:** Enabled automatic yanking of older active crates.io versions after stable publishes in `.github/workflows/release.yml`, and listed all five worked examples in `README.md`.

## [0.5.0] - 2026-11-29

### Fixed
- **QR leverages & Jacobi (`linalg`):** `qr_cov_and_leverages_from_factored` now folds `sqrt(w_i)` in before squaring so extreme IRLS weight disparities cannot overflow `z^2` into `NaN`; `jacobi_eigen_symmetric` checks finiteness of `max_off`, eigenvalues, and eigenvectors so extreme `~f64::MAX` rotations return `NotFinite` instead of silently passing `NaN > off_tol`.
- **Special functions (`special`):** `ln_gamma` rejects non-positive and non-finite inputs with `NaN`; `pearson_correlation` normalizes deviations by their infinity norm before squaring so extreme magnitudes cannot overflow/underflow to `0.0`.
- **Averaging & ODP tridiagonal (`averaging`, `odp_tridiagonal`):** Guarded against `+inf` link ratios, `usize` overflow in `link_pairs*`, and subnormal `b[0]` reciprocals; `geometric` uses `b.ln() - a.ln()` and `odp_tridiagonal` removes the dead `off_dt` slab slot.
- **Core validation & triangle ops (`types`, `validate`, `triangle_ops`):** Added `checked_mul` in `try_from_rows` / `try_from_incremental_rows` and monotone validators, rejected `n_origins == 0` in ragged count validation, made `TriangleView::Display` / `is_valid_observed` / `Triangle::to_incremental` panic-free, and added finiteness guards on deterministic totals/CDFs.
- **Excel XLL binding (`bindings/xll`):** Synced crate version to `0.5.0`, fixed Windows Clippy digit-grouping lints, and added explicit tail and error-path tests.
- **QR rank test (`linalg`):** Rank deficiency was judged by the smallest diagonal of `R` relative to the largest, so it depended on column units. An independent column scaled by `1e-12` was rejected, and a collinear column scaled by `1e6` was accepted and returned coefficients near `1e13`. Each `|R_kk|` is now compared with its own column norm (as `pricing-kernels` does since its QR rank fix). Column norms are scaled by their largest entry, so magnitudes from `1e-170` to `1e160` factor correctly.
- **QR workspace reuse (`linalg`):** `qr_solve_stored_unit_into` and `qr_cov_and_leverages_from_factored` now error when the workspace was never factored, was factored for another shape, or (for the stored solve) no longer holds stored reflectors. Before, a stale workspace silently returned wrong coefficients.
- **GLM reserving (log link):** A design column with no positive observed increment, such as a development period with zero total increment under ODP, has no finite MLE. It is now rejected up front as "not estimable". Before, it was rejected only by accident, through the old QR rank tolerance.
- **Benchmarks:** Criterion keeps a group's `Throughput` for every later bench in that group, so the RAA 10×10 benches reported elements/s as if they processed the 40×40 triangle's 820 cells. Throughput is now set before each size change.
- **CI:** The Miri job passed four positional test names to `cargo miri test`, which accepts a single `TESTNAME`, so the main CI run was red. It now passes them to libtest after `--` with `--exact`. Miri also runs the new WASM status-code regression test.
- **WASM exports:** `n > rk_n_max()` used to be silently clamped to 20, returning results for a truncated triangle. It is now rejected with `0` (counts), `NaN` (scalars), or `-1` (`rk_ldf_*`), and stale output buffers are cleared to `NaN`.
- **WASM docs:** Removed the claim that `catch_unwind` maps panics to `0`/`NaN` on `wasm32-unknown-unknown`. That target aborts on panic and traps the instance; status mapping applies only to native and Miri builds.
- **`Triangle::try_new`:** Untrusted dimensions are now checked with `checked_mul`. Before this, a `2^32 × 2^32` header with empty `data` could wrap `n_origins * n_devs` to `0`, which panicked in debug builds and slipped past the shape check in release builds.
- **Parity scripts:** `scripts/parity_r.R` and `scripts/parity_python.py` now check every parity value against reference values within explicit tolerances and exit non-zero on a mismatch. They exit `2` when the packages are missing. The R `bench_us` helper re-evaluates its expression on every repetition; the old `force()` evaluated it only once.
- **Subannual:** `interp_ivf12` was numerically identical to `interp_exponential`. It now applies PCHIP interpolation to the log 12-month factor and chains the result back to a smooth CDF. Knots are preserved, the CDF is monotone and ≥ 1, and the result differs from exponential between knots.
- **Subannual:** Grid and map accessors and `diagnose_asymmetric_calendar_effects` could panic on malformed input, and deserializing `AsymmetricAgeGrid` and `CalendarDiagonalMap` did not validate anything. Both are fixed; `n_origins * n_devs` is overflow-checked.
- **LDF engines:** `geometric_average` returned `1.0` for links with no positive pairs. It now returns `NaN`, and the checked engine returns `NotFinite`.
- **Link-ratio diagnostics:** The volume-weighted factor dropped `C_ij = 0` rows. It is now bit-identical to the LDF engine.
- **Diagnostics:** `residual_scale_by_dev` uses the unbiased Mack `n − 1` estimator.
- **Shape validation:** `validate_triangle` and the observed-count validators use `checked_mul`.
- **Brosius:** Now applies the Brosius (1993) fallbacks: negative slope uses the budget method, negative intercept uses the link-ratio method. Each link reports its fallback in a `BrosiusFallback` diagnostic.
- **Case Outstanding / Incremental Additive:** When a ratio or factor that a projection needs cannot be estimated, these now return an error. Before, a silent `0.0` dropped known case reserves.
- **Clark ALAE:** Uses the `clark_mle` age convention (`origin_offset`, default 0.5) and supports `max_age` truncation.
- **Berquist–Sherman:** Disposal-rate projections develop the adjusted latest diagonal (Friedland Ch. 13). Custom target rates must be non-decreasing.
- **Adler–Kline:** Lags with no closings carry the prior severity forward. If no closings exist at all, it returns an error.
- **Aggregate loss TVaR/VaR:** `AggregateLossDistribution::tvar` no longer renormalises truncated grids. It returns an error when missing or aliased mass exceeds 1% of the tail. `var(1)` and `tvar(1)` return the top of the support, and TVaR is monotone in alpha.
- **Clayton copula:** The sampler is correct for large θ (log-space Gamma frailty). The t-copula draws its chi-square in log space.
- **Severity layers:** Layer and excess-ratio values use direct closed forms, so they no longer lose precision through cancellation at high attachments.
- **Jacobi eigensolver:** Returns an error instead of silently returning an unconverged result.
- **Mack:** `analyze_with_options` now extrapolates σ² for every link with fewer than 2 active pairs, using the Mack min-rule. Before, it extrapolated only an exact-zero last link, which understated the SE on masked or 3×3 triangles. The `alpha` doc had 0 and 2 swapped: 0 is the simple average and 2 is OLS through the origin.
- **Mack-BF:** The pattern SE uses the Mack (2008) min-rule over the lower and upper sums. The chain-ladder-implied pattern SE is now consistent with the z actually used (delta method).
- **Meyers LCL/CCL:** Importance sampling collapsed on real 10×10 triangles: on GenIns CCL the effective sample size was 1, and `converged` was still `true`. The sampler now integrates (α, β) exactly and runs a tempered adaptive t-mixture proposal. Effective sample size is now about 1,800–6,000 at M = 4096. Below `min_ess_fraction` the fit returns an error, or with `fallback_to_laplace` it returns the Laplace result flagged `laplace_fallback = true`. Bivariate CCL runs Newton polish and reports `converged`.
- **Log-normal GLM:** The mean is bias-corrected as `exp(η̂ + (σ̂² − v)/2)` (Verrall 1991); before, the reserve was overstated by 4–17% on small triangles. The diagonal and off-diagonal MSEP terms are now consistent, and the "exact MSEP" doc claim is removed.
- **ODP analytic prediction error:** Now includes the tail factor. Before, with a tail of 1.10 on GenIns, the reserve rose 28% while the prediction error was unchanged.
- **Tweedie:** `power >= 2` rejects zero increments (it previously reported a meaningless Gamma deviance). `select_tweedie_power` skips fits that did not converge. Its doc now says it uses EQL.
- **ODP deviance:** With negative increments, the reported deviance now equals the objective being optimised.
- **`bootstrap()`:** Now a projection of `bootstrap_odp`, so draws are identical for the same seed. It reports `failed_iterations`, and zero iterations returns `InvalidIterations`.
- **Braun (2004):** One shared cross-covariance estimator for `multivariate_mack` and the diagonal MCL; the two previously used different denominators.

### Changed (Breaking)
- **`Triangle::new` is now `pub(crate)`.** It skipped validation and relied on a `debug_assert`, so malformed buffers could panic in release builds inside `latest_diagonal` and `diagnostics`. External callers must use `Triangle::try_new`, `try_from_rows`, `try_from_upper_rows`, `try_from_incremental_rows`, or the `triangle!` macro.
- **WASM `rk_ldf_*` exports now return `i32`:** the number of LDFs written (`0` is a valid result for `n = 1`), or `RK_STATUS_ERR` (`-1`) on invalid input. They returned `u32` before, so an error and `n = 1` both returned `0`.
- **Error type:** `validate::ValidationError` is replaced by `error::ReservingError`, re-exported as `reserving_kernels::{ReservingError, Result}`. There is no alias (refactor 4cde5c4).
- **Selection:** `LdfSelectionMethod::Selected` now returns `InvalidParameter` from computed selectors instead of silently using volume-weighted factors. Use `DevelopmentFactorEngine::from_selected_ldfs` instead.
- **Selection:** New `LdfSelectionMethod::Geometric` variant.
- **L0 kernels:** `project_ultimates`, `reserves`, `latest_observed_by_origin*`, the BF kernels, the `triangle_algebra` helpers, `volume_weighted_ldf*` and `volume_weighted_link_diagnostic*` return `Result` instead of panicking. `try_volume_weighted_ldfs`, `try_cdfs_from_ldfs` and related functions are added.
- **Diagnostics:** `diagnose_link` and `diagnose_all` return `Result`. `CalendarEffectDiagnostics::p_value_like_score` is replaced by `chi_square_statistic`, `degrees_of_freedom` and `p_value`.
- **Subannual:** `AsymmetricAgeGrid::cell_age` and `cell_average_age` return `Option`, and `latest_ages_months` returns `Result`. `#[non_exhaustive]` is added to public `subannual` structs; build `ClarkExactAgeOptions` with its new builder methods.
- **`#[non_exhaustive]`:** Added to public deterministic, diagnostics and preprocessing result structs.
- **Student-t copula:** Rejects `SpearmanTarget` (use `KendallTarget`) and rejects non-PD targets by default. Repair is opt-in through `*_with_repair`, which reports `repair_frobenius_distance`.
- **Behaviour changes:**
  - `brosius::project` gives different results on triangles with links where a < 0 or b < 0, such as GenIns. `BrosiusFitRule::RawOls` restores the previous fit.
  - The Clark ALAE default ages move from `j+1` to `j+0.5`.
  - `LognormalLayerSampler` uses the crate RNG, so the same seed now gives different draws.
- **Mack observed counts:** `mack::analyze_observed_counts` defaults to `AllowNegativeIncrements`, the same as `analyze`. `analyze_observed_counts_with_policy` is added.
- **Clark:** Parameter covariance uses the observed information by default (`ClarkCovariance::Observed`, as in Clark 2003). If that matrix is not positive definite it falls back to the expected information and sets `covariance_fallback`. Parameter SEs change.
- **Meyers:** The default priors follow CAS Monograph 1 (`MeyersPriors::monograph_2015`); the old Gaussian priors are available as a preset. New result fields.
- **Log-normal GLM:** Reserves and prediction errors change because of the bias correction.
- **Run-off:** `MackRunoffOptions` adds `max_failed_fraction` (default 1%) and no longer derives `Eq`. A run-off returns an error when the failed fraction exceeds it.

### Changed
- **Benchmark workflow:** A baseline refresh now commits straight to `main` instead of opening a PR, pushing as the repo admin via an optional `BENCH_PUSH_TOKEN` secret and falling back to a branch without it. Each run clears `target/criterion` on the self-hosted runner first, and the new `bench-report.py --prune-baseline` drops renamed or deleted benches from the baseline (refusing if a README-compared bench would be lost). This removes 26 stale entries left in the baseline by earlier runs.
- **Benchmarks:** The `advanced` group is split into `multivariate`, `single_line` and `capital_allocation`; `bootstrap` plus the micro-level and one-year run-off benches become `simulation`. Benchmark names, inputs and the baseline numbers are unchanged; baseline keys are renamed to match. Fixtures are shared helpers, every stochastic bench uses seed `42069` (the excess layer sampler used `2026`), and `benches/common` holds the synthetic triangle, `BENCH_SEED` and `observed_cells` used by both bench targets. `triangle_algebra` uses the same prelude-and-domain-path imports. Both targets share one `criterion_config` (250 ms warm-up, 750 ms measurement, 50 samples), so the full `kernels` suite runs in about a minute; slow groups use 15 samples (10 for Meyers). `triangle_algebra` drops `mack_10x10` and `odp_fit_10x10`, which duplicated `scaling/mack/10` and `scaling/odp_fit/10`.
- **Release workflow:** Removed automatic deletion of older GitHub Releases and automatic `cargo yank` of every older crates.io version. Yanking is now a manual step, used only for broken releases.
- **Release workflow:** Runs the full CI workflow (reused through `workflow_call`) as a required gate before verifying, building, or publishing a tag. The release clippy gate now also denies `clippy::expect_used`, matching CI.
- **README:** States that the ODP GLM benchmark row uses the closed-form chain-ladder fast path, while R and Python use IRLS. States that the R and Python ratios include interpreter overhead. Matches the chainladder-python version to the parity script (`>= 0.10`, timings on 0.10.1). Narrows the determinism claim to bit-identical results per target/platform, because samplers use the platform `libm`. Documents the WASM status convention.
- **Monotonicity policy:** Every `DevelopmentFactorEngine` method has a `_with_policy` variant, plus `select_with_policy`. Positive tails below 1.0 are accepted under `AllowNegativeIncrements`.
- **Large loss:** The module documents that it operates on per-claim triangles. `large_loss_removed_triangle` is deprecated in favour of `remove_large_loss_excess` and `aggregate_claims_split`.
- **Internal:** Added a shared `deterministic::averaging` kernel module and a neutral `special` module (removing the lateral dependency from `diagnostics` on `capital`/`stochastic`). Refactored the tail-curve and trend clones. New `capital::correlation` module gives `copulas` and `dependence` a one-way dependency. One lognormal LEV implementation.
- **Toolchain:** Added `rust-toolchain.toml`, pinned to 1.100.1 with rustfmt, clippy, rust-analyzer, rust-src and the wasm32 target. The CI MSRV job runs `cargo +1.97.0` explicitly.
- **Configurable numerics:**
  - `GlmOptions` adds `eta_clamp`, `y_floor_relative` and `max_step_halvings`. `GlmReservingResult::eta_clamp_hits` reports how many cells the clamp bound.
  - New `OdpNumerics` (`exclude_zero_residuals`, `leverage_saturation_tol`, `max_failed_fraction`), with `fit_odp_with_numerics`, `bootstrap_odp_with_numerics` and `odp_one_year_runoff_with_numerics`.
- **Internal:** The tridiagonal ODP solver now lives in one module (`stochastic::odp_tridiagonal`), shared by the bootstrap and the GLM. One log-normal MSEP helper.
- **Determinism:** The stochastic docs claim bit-reproducibility only within the same platform.
- **Internal (`triangle_ops`):** Split `src/triangle_ops.rs` into `src/triangle_ops/{mod,builders,diagnostics,methods,reserve_result,view}.rs` with zero public API change, and added crate-level `#![cfg_attr(not(test), deny(clippy::panic))]`.

### Added
- **Worked examples:** Added `examples/odp_bootstrap_capital.rs`, `examples/multivariate_pic.rs`, and `examples/ragged_subannual.rs`.
- **Raw LDF parity (`raw`):** Re-exported `geometric_average`, `median_observed_counts`, and `geometric_average_observed_counts`.
- **Benchmarks:** `scaling` (Mack and ODP fit at n = 10, 20, 40, 80, reported per observed cell) and `scaling_bootstrap` (a 1,000-iteration ODP bootstrap at the same sizes, on slow-run sampling) and a `bayesian_selection` group (Meyers LCL and CCL on GenIns, Tweedie power selection over 5 powers).
- **Review tracking:** `scripts/review.py` with `.review/config.toml` and `.review/ledger.tsv` records the git blob of each manually reviewed file. `status` lists files changed since review or never reviewed, with line counts; `mark` records reviewed files at HEAD; `diff` shows only the lines changed since the last review. Excluded from the crate package.
- `tests/infra_regressions.rs` adds a seeded (seed `42069`) mutation fuzz over `Triangle` JSON. It covers truncation, byte flips, NaN/null/huge/negative values, shape and overflow mismatches, and structural damage, and checks that nothing panics and that every accepted triangle meets the invariants. The file also tests the `Triangle` construction invariants and the WASM status codes.
- `wasm_exports::RK_STATUS_ERR` constant. `scripts/wasm-smoke.mjs` now covers the status convention.
- Unit test asserting every bundled dataset passes `Triangle::try_new`.
- Brosius: `BrosiusFitRule`, `project_with_fit_rule`. Berquist–Sherman: `fit_severity_trend` (paid-on-closed severity). Clark ALAE: `ages` and `ultimate_emergence` in the result.
- Aggregate loss: `tvar_with_tolerance`, `var_with_tolerance`, `missing_mass`, `FftOptions` / `fft_aggregate_loss_with_options` with an aliasing bound, and `PanjerOptions` with scaling-and-squaring for Poisson/NB at large λ and clipped-mass reporting.
- Higham (2002) `nearest_correlation_matrix` / `HighamOptions`, now used by `repair_correlation_matrix`.
- Severity: `excess_expected_value`, `layer_ratio`.
- New regression suites: `tests/deterministic_regressions.rs` (Friedland Auto goldens derived with exact rational arithmetic, policy coverage, panic-free kernels), `tests/methods_regressions.rs`, `tests/subannual_regressions.rs` and `tests/capital_regressions.rs` (Clayton/Gumbel KS and Kendall τ, high-layer precision, Panjer vs FFT, Higham example, Euler and Myers–Read checks against finite differences).
- **Stochastic tests:** pins for Merz–Wüthrich GenIns CDR (total SE 1,778,967.66), the 4-wide/scalar bootstrap paths with negative pseudo-LDFs, bootstrap and `bootstrap_odp` giving equal draws, ODP analytic PE with a tail against the bootstrap, Clark observed vs expected covariance, Braun parity, Mack-BF min-rule, and a linux-x86_64 golden test of the first bootstrap draws.
- **Slow test:** a seeded log-normal GLM bias/MSEP Monte Carlo, marked `#[ignore]`; run it with `--include-ignored`.

## [0.4.0] - 2026-11-26

### Changed (Breaking)
- **Phase 2 domain architecture:** Reorganized about 50 modules into the `deterministic`, `stochastic`, `capital`, `excess`, `preprocessing`, `diagnostics`, and `subannual` domains. Method facades moved out of `types.rs` into `triangle_ops.rs`.

### Added
- `triangle!` macro for validated literal triangles.
- `stochastic::reserve_runoff`: Mack and ODP one-year re-reserving simulation, with Merz & Wüthrich (2014) traceability.
- Mack (1993) RAA worked example (`docs/examples/mack-chain-ladder-raa.md`, `cargo run --example mack_raa`).
- Eight new Criterion benchmarks and more than 20 published kernel latencies in the README.

### Changed
- Updated `criterion` to 0.8. Benchmarks use `std::hint::black_box`.
- Hardened the pre-commit and pre-push hooks, added a `cargo-deny` and CI security gate, and fixed `nullglob` in the script syntax check.
- The release workflow yanked previous crates.io versions automatically. This is reverted in 0.5.0.
- Removed the tracked `__pycache__`, then removed `CITATION.cff`.

## [0.3.0] - 2026-11-26

### Changed (Breaking)
- **Encapsulated `Triangle` fields:** `n_origins`, `n_devs`, and `data` are now private with read-only accessors (`n_origins()`, `n_devs()`, `data()`) so invariants validated by `try_new` and `Deserialize` cannot be bypassed.
- **Parameterized `excess_layers`:** Replaced hardcoded demo constants, magic `u32` preset codes, and global `OnceLock` caches with `LognormalLayerModel` (closed-form LEV/layer/exceedance/PDF) and caller-owned `LognormalLayerSampler` (deterministic antithetic Monte Carlo with $O(\log N)$ sorted prefix-sum queries).
- **SemVer hardening:** Marked headline result structs (`Mack`, `MerzWuthrichResult`, `ChainLadderProjection`, `BornhuetterFergusonProjection`, `CapeCodProjection`, `BenktanderProjection`, `OdpFit`, `OdpBootstrapResult`, `GlmReservingResult`, `ClarkMleResult`, `AggregateLossDistribution`, `DevelopmentFactors`) as `#[non_exhaustive]`.

### Added
- Reproducible R (`scripts/parity_r.R`) and Python (`scripts/parity_python.py`) parity and timing scripts.
- Dedicated unit tests for `cape_cod`, `validate`, `ragged`, and `triangle`, and split multi-source benchmarks in `tests/source_benchmarks.rs`.
- Refreshed i9-14900K benchmark baseline (`benches/baseline-i9-14900k.json`), `assets/benchmarks.svg`, and `README.md` performance table.

## [0.2.3] - 2026-11-26

### Fixed
- `Triangle` JSON deserialization now maps `null` to `NaN` and validates shape/values via `Triangle::try_new`, preventing invalid triangles from being deserialized.
- Implemented `PartialEq` for `Triangle` and `TriangleView` treating `NaN == NaN` so `tri == tri.clone()` holds for triangles with unobserved cells.
- Mack and Merz–Wüthrich now reject `< 3x3` triangles instead of silently returning `sigma_sq = [0.0]` / `SE = 0` (`analyze_unchecked` returns `NaN` for unestimable `sigma_sq`).
- Panjer and FFT compound aggregate loss now require the severity PMF to sum to `1.0` within `1e-6` instead of accepting defective PMFs.
- Added dedicated `ValidationError` variants (`InvalidProbability`, `InvalidIterations`, `NonPositive`) for out-of-range probabilities, zero bootstrap iterations, and non-positive premiums.

### Changed
- Mack (`mack::analyze`, `mack::analyze_with_tail_uncertainty`, `MackOptions::default`) and Merz–Wüthrich (`merz_wuthrich::analyze`) now default to `MonotonicityPolicy::AllowNegativeIncrements` so canonical triangles with downward revisions (such as Mack's RAA dataset) work out of the box.
- Added `Triangle::merz_wuthrich_with_policy` and `TriangleView::merz_wuthrich_with_policy`.
- Narrowed the README determinism claim to per-target reproducibility.

## [0.2.2] - 2026-11-26

### Changed
- Moved `serde_json` from `[dependencies]` to `[dev-dependencies]` so the library has `serde` as its sole runtime dependency.
- Marked `ValidationError` as `#[non_exhaustive]` and derived `Copy`.
- Derived `Debug`, `Clone`, `Copy`, and `Default` on the checked reserving engine unit structs (`DevelopmentFactorEngine`, `ChainLadderEngine`, `BornhuetterFergusonEngine`, `BenktanderEngine`, `CapeCodEngine`, `GeneralizedCapeCodEngine`).
- Derived `PartialEq` and implemented `Display` for `TriangleView`.
- Marked `wasm_exports` as `#[doc(hidden)]` and documented its single-threaded `wasm32` C-ABI contract.
- Updated `README.md` for crates.io and docs.rs (crates.io install snippet, absolute image and repository links, badges, and full 54-module directory).
- Added `[package.metadata.docs.rs]` and `documentation` metadata in `Cargo.toml`.

## [0.2.1] - 2026-11-26

### Changed
- Decoupled ILF pricing calculations to `pricing-kernels` and focused crate scope on actuarial reserving and reserve-risk capital modeling.
- Optimized GLM/linalg kernels, enabled strict Clippy pedantic/nursery lints, and updated MSRV to Rust 1.97.
- Upgraded benchmark SVG report and CI workflows.

## [0.2.0] - 2026-11-26

### Added
- Sub-annual development, asymmetric grids (2:1/4:1/12:1), stub-period extrapolations, 7 sub-annual CDF/LDF interpolators, and asymmetric CL/BF/Cape Cod/Clark MLE/ODP bootstrap kernels (`subannual`).
- O(n²) `fit_odp` and optimized ODP bootstrap, reserving, and capital allocation kernels.

## [0.1.0] - 2026-11-26

### Added
- Initial release of pure-Rust P&C actuarial reserving, stochastic variance, dependence, aggregate loss convolution, excess layering, and capital allocation kernels with benchmark parity tests and WASM C-ABI exports.
