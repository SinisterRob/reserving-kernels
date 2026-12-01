# One-year reserve capital

This worked example measures the undiscounted one-year reserve risk of two existing paid-loss cohorts. It uses the Merz–Wüthrich 2008 9×9 paid triangle with an England–Verrall ODP bootstrap and the Taylor–Ashe GenIns 10×10 paid triangle with normal Mack runoff. The example treats both as illustrative portfolios in a common currency unit and uses fixed 1.0 tails. The public data and methods are described in [Sources](../SOURCES.md).

For each line and trial, the model advances the observed triangle by one calendar diagonal and refits volume-weighted development factors to estimate the closing reserve. Positive adverse development equals simulated year-one payments plus re-estimated closing reserves minus the opening reserve. For ODP, the example reverses the sign of the kernel's favorable-positive CDR. Payment fields represent incremental development on the input basis. Use cumulative paid triangles for cash-flow interpretation.

## Run and reproduce

Run from the repository root with Rust and Python 3.12 or later.

```sh
cargo run --example one_year_reserve_capital > portfolio.json
cargo run --example one_year_reserve_capital -- --csv > cash_flows.csv
cargo run --example one_year_reserve_capital -- 0.0 > portfolio-independent.json
cargo run --example one_year_reserve_capital -- 0.85 > portfolio-high-dependence.json
python3 scripts/verify-one-year-capital.py portfolio.json cash_flows.csv \
  portfolio-independent.json portfolio-high-dependence.json
```

Both models use 4,096 accepted trials and require zero failures. The seeds are 42 for ODP, 43 for Mack, and 44 for Iman–Conover reordering. Iman–Conover ranks each line by adverse development and uses the same permutation for payments and closing reserve. The JSON includes allocations and their line order. The CSV contains one row per trial and line with the original source trial and portfolio tail weight.

## Validation evidence

| Target Spearman | Achieved Spearman | 99% portfolio TVaR | Capital above mean |
| ---: | ---: | ---: | ---: |
| 0.00 | 0.004269 | 4,845,071.80 | 4,877,976.24 |
| 0.60 | 0.602850 | 5,006,802.70 | 5,039,707.14 |
| 0.85 | 0.849988 | 5,063,244.04 | 5,096,148.49 |

Opening reserves were 2,237,826.11 for Merz–Wüthrich and 18,680,855.61 for GenIns. At the default dependence target the Euler capital contributions were 188,247.28 and 4,851,459.87. The verifier compared all 8,192 JSON and CSV records, matched each complete source record across the dependence sweep, and independently calculated the rank correlations, fractional empirical tail weights, and capital allocations. The largest cash-flow reconciliation residual was 1.86 × 10⁻⁹. Two runs of the default JSON example matched byte for byte on the validation host.

The kernel tests also cover the GenIns Mack and Merz–Wüthrich standard errors, seeded simulation, ODP and Mack cash-flow identities, an independently hand-calculated closing diagonal, an exact VaR rank at 11,200 of 20,000, TVaR ties, rejected joint draws, and JSON compatibility for missing legacy fields. These checks document model testing, output validation, and sensitivity in the areas described by ASOP No. 56 §§3.6–3.7. [Actuarial Standards Board modeling standard](https://www.actuarialstandardsboard.org/asops/modeling-3/)

## Scope and limitations

Dependence is a scenario assumption. The sensitivity results apply to these fixtures and seeds. Production use needs validation of triangle basis and valuation dates, selected tails, dependence assumptions, and Monte Carlo precision at the intended confidence level. This example covers existing-origin reserve risk with a common currency basis and without discounting, reinsurance, or prospective underwriting. Marginal simulation failures require explicit attention because rejected draws can change the estimated tail.
