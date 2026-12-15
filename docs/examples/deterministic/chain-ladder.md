# Chain ladder with volume-weighted factors

## Question

How much remains unpaid at year-end 2025 if recent accident years follow
the payment pattern of older years?

## Assumptions

Payment timing and business mix are stable. Claims are fully paid by 36
months, so the tail factor is one. We use all available matched pairs.

## Data

Synthetic cumulative paid losses in thousands of dollars. Blanks are future
observations. Each row ends at the valuation date.

| Accident year | 12 months | 24 months | 36 months |
| --- | ---: | ---: | ---: |
| 2023 | 100 | 160 | 200 |
| 2024 | 200 | 290 | |
| 2025 | 120 | | |

## Calculation

For each age $j$, let $P_j$ contain years observed at both ages. Divide
the paired column totals to estimate the factor

$$f_j = \frac{\sum_{i\in P_j} C_{i,j+1}}{\sum_{i\in P_j} C_{i,j}}.$$

The first factor is $(160+290)/(100+200)=1.5$. Including 2025 in the
denominator would count its exposure without a corresponding payment at
24 months. Only 2023 informs the last factor, $200/160=1.25$.

Multiply the latest paid amount by all remaining factors. For 2025 this
gives $120 \times 1.5 \times 1.25=225$, leaving $225-120=105$ unpaid.

## Expected results

| Year | Latest paid | Ultimate | Unpaid |
| --- | ---: | ---: | ---: |
| 2023 | 200 | 200 | 0 |
| 2024 | 290 | 362.5 | 72.5 |
| 2025 | 120 | 225 | 105 |
| Total | 610 | 787.5 | 177.5 |

## Executable check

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

## Interpretation and limitations

The estimated unpaid amount is $177,500. The youngest year contributes
$105,000 because it still has two development periods ahead. A change in
settlement speed could distort both factors. Review the single mature
year before relying on its last factor. This projection gives no range
of possible outcomes.

## References

See [Mack on the RAA triangle](../mack-chain-ladder-raa.md) for the same
factor calculation with a standard error estimate and the Mack (1993) citation.
