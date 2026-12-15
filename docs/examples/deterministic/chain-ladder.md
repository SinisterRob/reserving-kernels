# Chain ladder with volume-weighted factors

At year-end 2025 we have paid 120 on claims from that year. How much more will we pay? Chain ladder uses the pace of payments in older years to project **105 more**, bringing the 2025 total to **225**. Amounts are in thousands of dollars.

## Read the triangle

Synthetic cumulative paid losses in thousands of dollars. Blanks are future
observations. Each row ends at the valuation date.

| Accident year | 12 months | 24 months | 36 months |
| --- | ---: | ---: | ---: |
| 2023 | 100 | 160 | 200 |
| 2024 | 200 | 290 | |
| 2025 | 120 | | |

Read across a row to follow one accident year. The last filled loss cells give
the cumulative amounts paid so far, 200 + 290 + 120 = **610**.

Payment timing and business mix are stable. Claims are fully paid by 36
months, so the tail factor is one. We use all available matched pairs.

## Estimate the two development factors

Compare only years with payments recorded at both ages. Let $C_{i,j}$ be cumulative paid for year $i$ at age $j$, and $P_j$ the set of paired years. The factor is the ratio of their column totals.

$$f_j = \frac{\sum_{i\in P_j} C_{i,j+1}}{\sum_{i\in P_j} C_{i,j}}.$$

The first factor is $(160+290)/(100+200)=1.5$. Including 2025 in the
denominator would count its exposure without a corresponding payment at
24 months. Only 2023 informs the last factor, $200/160=1.25$.

## From 120 paid to 225 ultimate

The first 12 months are observed. At 24 months we project 120 × 1.5 = 180. At 36 months we project 180 × 1.25 = 225. The two future payments are 60 and 45. Adding 180 and 225 would count earlier payments twice.

![The 2025 cumulative total grows from 120 to 180 to 225.](../figures/development.svg)

For 2024 only the last factor remains. Its ultimate is 290 × 1.25 = 362.5, leaving 72.5 unpaid. The 2023 row has reached 36 months, so its reserve is zero.

## Reconcile the three years

| Year | Latest paid | Ultimate | Unpaid |
| --- | ---: | ---: | ---: |
| 2023 | 200 | 200 | 0 |
| 2024 | 290 | 362.5 | 72.5 |
| 2025 | 120 | 225 | 105 |
| Total | 610 | 787.5 | 177.5 |

## What drives the estimate?

The estimated unpaid amount is \$177,500. The youngest year contributes
\$105,000 because it still has two development periods ahead. A change in
settlement speed could distort both factors. Review the single mature
year before relying on its last factor. This projection gives no range
of possible outcomes.

## Check the arithmetic in Rust

Run `cargo test --doc --all-features vignettes::chain_ladder` from the crate root. A passing test confirms the figures asserted below.


All factors and outputs here are exactly representable in binary.

```rust
use reserving_kernels::prelude::*;

fn main() -> Result<(), ReservingError> {
    let paid = triangle![[100, 160, 200], [200, 290], [120]]?;
    let fit = paid.chain_ladder()?;
    assert_eq!(fit.latest, [200.0, 290.0, 120.0]);
    assert_eq!(fit.ultimates, [200.0, 362.5, 225.0]);
    assert_eq!(fit.reserves, [0.0, 72.5, 105.0]);
    assert_eq!(fit.total_latest, 610.0);
    assert_eq!(fit.total_ultimate, 787.5);
    assert_eq!(fit.total_reserve, 177.5);
    assert_eq!(fit.total_ultimate - fit.total_latest, fit.total_reserve);
    Ok(())
}
```

## References

See [Mack on the RAA triangle](../mack-chain-ladder-raa.md) for the same
factor calculation with a standard error estimate and the Mack (1993) citation.

[What if pricing expected larger losses?](bornhuetter-ferguson.md)
