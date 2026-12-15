# One-year reserve capital

Suppose we set aside 100 for existing claims. Over the next year we pay
30 and revise the remaining reserve to 78. The new estimate of total cost
is 30 + 78 = 108. We are **8 worse off** than expected.

| Opening reserve | Paid this year | Closing reserve | Adverse development |
| ---: | ---: | ---: | ---: |
| 100 | 30 | 70 | 0 |
| 100 | 30 | 78 | +8 |
| 100 | 30 | 65 | −5 |

The payments are identical in all three scenarios. The question is how
much our view of total cost changes after another year of information.
These small numbers illustrate the arithmetic. The simulation below uses
two published triangles.

## Follow one simulated year

1. Start with two paid triangles in a common currency. Use the Merz–Wüthrich
   9×9 data with the England–Verrall overdispersed Poisson (ODP) bootstrap
   and the Taylor–Ashe GenIns 10×10 data with normal Mack runoff.
2. Simulate one new calendar diagonal for each line. The increments on
   that diagonal are the year's payments.
3. Refit volume-weighted factors with a fixed tail of 1.0 to estimate the
   closing reserves. Add payments and closing reserves, then subtract
   opening reserves. Positive values mean deterioration. This reverses the
   ODP kernel's favorable-positive Claims Development Result (CDR).
4. Pair the two lines' outcomes at different levels of dependence. When
   bad years tend to coincide, how much larger are the worst portfolio losses?

See [Sources](../SOURCES.md) for the datasets and methods. The calculation
uses undiscounted payments and excludes new business.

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

## What changes when bad years coincide?

Spearman correlation measures how closely the two lines rank their bad
years together. The 99% tail value at risk (TVaR) averages adverse
development in the worst 1% of portfolio outcomes. Capital above mean
subtracts average adverse development across *all* trials from that tail average.

| Target Spearman | Achieved Spearman | 99% portfolio TVaR | Capital above mean |
| ---: | ---: | ---: | ---: |
| 0.00 | 0.004269 | 4,845,071.80 | 4,877,976.24 |
| 0.60 | 0.602850 | 5,006,802.70 | 5,039,707.14 |
| 0.85 | 0.849988 | 5,063,244.04 | 5,096,148.49 |

Moving from target correlation 0 to 0.85 adds **218,172.24** to tail
losses. At the default target of 0.60, capital exceeds TVaR because the
mean adverse development is negative, approximately −32,904.44.

## Reconcile the outputs

Opening reserves were 2,237,826.11 for Merz–Wüthrich and 18,680,855.61 for GenIns. At the default dependence target the Euler capital contributions were 188,247.28 and 4,851,459.87. The verifier compared all 8,192 JSON and CSV records, matched each complete source record across the dependence sweep, and independently calculated the rank correlations, fractional empirical tail weights, and capital allocations. The largest cash-flow reconciliation residual was 1.86 × 10⁻⁹. Two runs of the default JSON example matched byte for byte on the validation host.

The kernel tests also cover the GenIns Mack and Merz–Wüthrich standard errors, seeded simulation, ODP and Mack cash-flow identities, an independently hand-calculated closing diagonal, an exact VaR rank at 11,200 of 20,000, TVaR ties, rejected joint draws, and JSON compatibility for missing legacy fields. These checks document model testing, output validation, and sensitivity in the areas described by ASOP No. 56 §§3.6–3.7. [Actuarial Standards Board modeling standard](https://www.actuarialstandardsboard.org/asops/modeling-3/)

## Scope and limitations

Dependence is a scenario assumption. The sensitivity results apply to these fixtures and seeds. Production use needs validation of triangle basis and valuation dates, selected tails, dependence assumptions, and Monte Carlo precision at the intended confidence level. This example covers existing-origin reserve risk with a common currency basis and without discounting, reinsurance, or prospective underwriting. Marginal simulation failures require explicit attention because rejected draws can change the estimated tail.
