# reserving-kernels Excel XLL Add-In

Use `reserving-kernels-<version>-windows-x64.xll` from [GitHub Releases](https://github.com/SinisterRob/reserving-kernels/releases) when available. CI also uploads an XLL artifact. To build it yourself, run these commands from the repository root in PowerShell with 64-bit Windows Rust and the MSVC build tools installed.

```powershell
rustup target add x86_64-pc-windows-msvc
cargo build --manifest-path bindings/xll/Cargo.toml --release --target x86_64-pc-windows-msvc
Copy-Item bindings/xll/target/release/reserving_kernels_xll.dll reserving-kernels-windows-x64.xll
```

In 64-bit desktop Excel for Windows, go to **File → Options → Add-ins → Manage Excel Add-ins → Go → Browse** and select the `.xll`. Use a version of Excel that supports dynamic arrays for the spill results shown below. [Microsoft's add-in installation instructions](https://support.microsoft.com/en-us/excel/add-or-remove-add-ins-in-excel)

If Excel blocks a downloaded XLL, verify it against the release checksum before unblocking the file. [Microsoft's instructions for unblocking a single trusted XLL](https://support.microsoft.com/en-gb/excel/excel-is-blocking-untrusted-xll-add-ins-by-default)

## Triangle Transforms, Development Factors, Preprocessing & Cashflows (9)

| Formula | Spill columns in order | Notes |
| :--- | :--- | :--- |
| `=RK.LDFS(A1:D4, [method], [tail])` | LDF, CDF, % reported | `method`: `vw`, `simple`, `median`, `exhilo`, `geo`, `lastN` |
| `=RK.TAIL_FIT(A1:D4, [curve])` | Tail factor, intercept, slope, R² | `curve`: `bondy`, `gbondy`, `exp`, `invpower`, `weibull` |
| `=RK.PROJECT_TRIANGLE(A1:D4, [tail], [method])` | Full squared-off cumulative matrix | Appends ultimate column when `tail != 1.0` |
| `=RK.INCREMENTAL(A1:D4)` | Incremental triangle | Preserves blank cells in unobserved lower-right |
| `=RK.CUMULATIVE(A1:D4)` | Cumulative triangle | Converts an incremental triangle to cumulative |
| `=RK.CASHFLOWS(A1:D4, [tail], [method])` | Year offset, payment, cum % of reserve | Future calendar-year expected payout schedule |
| `=RK.TREND(A1:D4, F1:F4, [retrend])` | Detrended / retrended triangle | Origin-level trend adjustment (`retrend` defaults to `FALSE`) |
| `=RK.LAYER_TRIANGLE(A1:D4, att, [limit])` | Capped, excess, or layered triangle | Cap (`att=0`), excess (omit `limit`), or `limit xs att` |
| `=RK.ONLEVEL(A1:A5, B1:B5)` | On-level premium (+ total row) | Multiplies earned premium by on-level factors |

## Deterministic Reserving & LAE (13)

| Formula | Spill columns in order | Notes |
| :--- | :--- | :--- |
| `=RK.CHAIN_LADDER(A1:D4, [tail], [method])` | Ultimate, reserve (+ total row) | Supports square & ragged triangles |
| `=RK.BF(A1:D4, F1:F4, [tail], [method])` | Ultimate, reserve (+ total row) | Bornhuetter–Ferguson (`F1:F4` = expected ultimates) |
| `=RK.BENKTANDER(A1:D4, F1:F4, [iters], [tail])` | Ultimate, reserve, credibility Z (+ total) | `iters` defaults to `2` (classical Benktander) |
| `=RK.CAPE_COD(A1:D4, F1:F4, [tail], [decay])` | Ultimate, reserve, ELR (+ total row) | Omit `decay` for Cape Cod; pass `(0,1]` for Gluck GCC |
| `=RK.BROSIUS(A1:D4, [tail])` | Ultimate, reserve (+ total row) | Brosius (1993) OLS credibility |
| `=RK.MUNICH_CL(A1:D4, F1:I4, [p_tail], [i_tail])` | Paid ult/res, incurred ult/res (+ total) | Quarg & Mack (2004) bivariate paid/incurred CL |
| `=RK.INCREMENTAL_ADDITIVE(A1:D4, F1:F4, [trend])` | Ultimate, reserve (+ total row) | Exposure-based Incremental Additive (optional annual trend) |
| `=RK.CASE_OUTSTANDING(A1:D4, F1:I4)` | Ultimate, reserve, IBNR (+ total row) | Paid-to-case and case-to-case development |
| `=RK.SEPARATION(A1:D4, F1:F4, [method])` | Ultimate, reserve, delay prop, cal index (+ total) | Taylor Separation (`geometric` or `arithmetic`) |
| `=RK.MURPHY(A1:D4, [delta], [intercept], [tail])` | Ultimate, reserve, SE (+ total row) | Murphy (1994) weighted regression (`delta`: 0, 1, 2) |
| `=RK.CREDIBILITY_CL(A1:D4, F1:H1, F2:H2, [tail])` | Ultimate, reserve, SE (+ total row) | Gisler & Wüthrich (2008) Bühlmann–Straub CL |
| `=RK.ULAE(A1:A5, B1:B5, case, ibnr, [w_open])` | Selected ratio, reserve base, ULAE reserve | Classical Paid-to-Paid ULAE (`w_open` defaults to `0.5`) |
| `=RK.ALAE_RATIO(A1:D4, F1:I4, K1:K4, [tail])` | Ultimate ratio, ultimate ALAE, ALAE reserve (+ total) | Paid-to-paid ALAE ratio triangle development |

## Stochastic, GLM, State-Space & Bayesian (12)

| Formula | Spill columns in order | Notes |
| :--- | :--- | :--- |
| `=RK.MACK(A1:D4, [tail])` | Ultimate, reserve, SE (+ total row) | Mack (1993) distribution-free SE with covariance |
| `=RK.MERZ_WUTHRICH(A1:D4)` | Ultimate, reserve, CDR SE, emergence (+ total) | Solvency II 1-year Claims Development Result |
| `=RK.BOOTSTRAP_ODP(A1:D4, [iters], [seed], [tail], [preset])` | Mean, SD, p50/75/90/95/99, TVaR95/99 | `preset`: `shapland` (default) or `ev` |
| `=RK.BOOTSTRAP_CDR(A1:D4, [iters], [seed], [tail])` | Mean, SD, p50/75/90/95/99, TVaR95/99 | 1-year Solvency II CDR bootstrap distribution |
| `=RK.CLARK_MLE(A1:D4, [curve])` | Ultimate, reserve, proc/param/total SE (+ total) | Clark (2003) MLE (`loglogistic` or `weibull`) |
| `=RK.MACK_BF(A1:D4, F1:F4, G1:G4, [prior_corr])` | Ultimate, reserve, proc/est/total SE (+ total) | Mack (2008) analytical stochastic BF |
| `=RK.PAID_INCURRED_CHAIN(A1:D4, F1:I4)` | Ultimate, reserve, SE, incurred weight (+ total) | Merz & Wüthrich (2010) Paid-Incurred Chain |
| `=RK.HERTIG(A1:D4)` | Ultimate, reserve, SE, origin skewness (portfolio CV in the total row) | Hertig (1985) closed-form log-normal reserving |
| `=RK.BAYESIAN_ODP(A1:D4)` | Reserve, SE (+ total row) | Bayesian ODP Laplace approximation |
| `=RK.GLM(A1:D4, [family], [power])` | Ultimate, reserve, proc/param/total SE (+ total) | `family`: `odp` (default), `gamma`, `tweedie`, `lognormal` |
| `=RK.KALMAN(A1:D4)` | Ultimate, reserve, SE (+ total row) | State-space Kalman filter reserving |
| `=RK.PTF(A1:D4)` | Ultimate, reserve, SE (+ total row) | Barnett & Zehnwirth (2000) PTF regression |

## Diagnostics, Backtesting & Roll-Forward (4)

| Formula | Spill columns in order | Notes |
| :--- | :--- | :--- |
| `=RK.MACK_TESTS(A1:D4)` | Corr T-stat, corr p-val, cal Z-stat, cal p-val | Mack (1994) Appendix G & H assumption tests |
| `=RK.DIAGNOSTICS(A1:D4)` | Metric name, value (10 rows) | Labeled triangle health & Mack diagnostic table |
| `=RK.BACKTEST(A1:D4, [holdout], [tail])` | Selector, MAPE, RMSE, mean error | Holdout backtest across standard LDF selector family |
| `=RK.ROLLFORWARD(A1:D4, F1:I4, [tail])` | Old/new ult, activity, Δult, old/new res, Δres (+ total) | Actual vs. Expected reserve roll-forward |

## Subannual & Interim Valuation (5)

| Formula | Spill columns in order | Notes |
| :--- | :--- | :--- |
| `=RK.INTERP_PATTERN(A1:D1, A2:D2, A3:C3, [method])` | Age (months), CDF, % reported | `method`: `exp`, `invpower`, `swimon`, `weibull`, `ivf12`, `linear_cdf`, `linear_pct` |
| `=RK.ASYMMETRIC_CL(A1:D4, o_step, d_step, first_age, [method], [tail])` | Latest age, CDF, ultimate, IBNR (+ total) | Subannual/interim asymmetric Chain Ladder |
| `=RK.INTERIM_BF(A1:A4, B1:B4, C1:C4, D1:D4)` | Earned exp ult, % reported, ultimate, IBNR (+ total) | Interim-date BF with pro-rated stub exposure |
| `=RK.INTERIM_CAPE_COD(A1:A4, B1:B4, C1:C4, D1:D4)` | Earned premium, ELR, ultimate, IBNR (+ total) | Interim-date Cape Cod with pro-rated stub exposure |
| `=RK.CLARK_EXACT_AGE(A1:D4, o_step, d_step, first_age, [curve])` | Latest age, ultimate, reserve, proc/param/total SE (+ total) | Exact-age Clark MLE (`loglogistic` or `weibull`) |

## Capital, Risk Measures & Dependence (4)

| Formula | Spill columns in order | Notes |
| :--- | :--- | :--- |
| `=RK.RISK_METRICS(A1:A1000, [alpha])` | Mean, SD, p50, VaR, TVaR, RVaR(50%, α) | Coherent empirical distribution risk measures |
| `=RK.EULER_ALLOCATION(A1:C1000, [alpha])` | Mean, standalone TVaR, alloc total/cap, share, div credit (+ total) | Exact Euler TVaR capital allocation across lines |
| `=RK.MYERS_READ(A1:C1000, total_assets)` | Liability, cond tail, alloc assets/surplus, surplus ratio (+ total) | Myers & Read (2001) marginal default-put surplus allocation |
| `=RK.IMAN_CONOVER(A1:C1000, E1:G3, [seed])` | Reordered `S × L` matrix | Induces target rank correlation across marginals |

## Excess Layer Pricing, ILFs & Aggregate Loss (4)

| Formula | Spill columns in order | Notes |
| :--- | :--- | :--- |
| `=RK.LAYER_LOGNORMAL(mean, cv, att, limit)` | Layer loss, layer ratio, LEV(att), LEV(top), S(att) | Closed-form lognormal excess layer pricing |
| `=RK.LAYER_SEVERITY(dist, p1, p2, att, limit)` | Layer loss, layer ratio, LEV(att), LEV(top), S(att) | `dist`: `lognormal`, `lognormal_cv`, `pareto`, `spp`, `exp`, `gpd` |
| `=RK.ILF(dist, p1, p2, limit, basic_limit)` | ILF, LEV(limit), LEV(basic) | Closed-form Increased Limits Factors |
| `=RK.AGGREGATE_LOSS(lambda, sev_mean, sev_cv, [alpha])` | Mean, SD, p50, VaR, TVaR | Compound Poisson–Lognormal FFT aggregate loss |

Use a square or ragged/rectangular cumulative triangle of up to 512×512 with the oldest origin first, development ages left to right, and blank cells to the right of each row's observed prefix (no interior gaps). Optional tail arguments accept either a numeric factor `>= 1.0` (default `1.0`) or a parametric curve name (`"bondy"`, `"gbondy"`, `"exp"`, `"invpower"`, `"weibull"`). Invalid layouts or input types return `#VALUE!`. Numeric validation failures return `#NUM!`.

Use actual blank cells after the last observation in each row. `RK.CHAIN_LADDER`, `RK.MACK` and `RK.BROSIUS` support varying row lengths. `RK.DIAGNOSTICS` counts every observed cell and leaves unavailable calendar statistics blank.

The standard Clark, GLM, Bayesian ODP, bootstrap, Mack BF, Merz–Wüthrich, Hertig, Kalman, PTF, Murphy, incremental additive, separation, credibility and Mack test formulas require a square staircase. The first row must be complete and each successive row must have one fewer observation. Both input ranges must follow this rule for Munich, paid-incurred chain, case outstanding and ALAE ratios. `RK.ASYMMETRIC_CL` and `RK.CLARK_EXACT_AGE` require the counts implied by the supplied ages. An incompatible model layout returns `#NUM!`.

`RK.CLARK_MLE`, `RK.CLARK_EXACT_AGE`, `RK.GLM` and `RK.BAYESIAN_ODP` also return `#NUM!` if the fit does not converge. The corresponding Rust results expose `converged` for inspecting the last iterate.
