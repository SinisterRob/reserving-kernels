# Bornhuetter–Ferguson on a paid triangle

## Question

How much remains unpaid if pricing supplied a 60% expected loss ratio before we saw these payments?

## Assumptions

Payment timing is stable across years. All claims settle by 36 months.
Earned premiums are on a common rate level and cover the same risks as
the payments. We accept that independent pricing assumption for all three years.

## Data

Synthetic cumulative paid losses and earned premiums at 31 December 2025,
in thousands of dollars. Blanks are future observations.

| Accident year | 12 months | 24 months | 36 months | Premium |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 100 | 160 | 200 | 360 |
| 2024 | 200 | 290 | | 500 |
| 2025 | 120 | | | 450 |

## Calculation

The [chain-ladder example](chain-ladder.md) gives volume-weighted factors
of 450/300 = 1.5 and 200/160 = 1.25. The paid fraction $p$ is the reciprocal
of the product of remaining factors. In year order it is 1, 4/5 and 8/15.
The unpaid fraction $q=1-p$ is therefore 0, 1/5 and 7/15.

For premium $P$ and latest paid $C$, set prior ultimate $E=0.60P$.
Estimate unpaid loss as $R=qE$ and ultimate as $U=C+R$.

For 2025 the prior is $0.60 \times 450 = 270$. Only the unpaid portion enters
the reserve, giving $270 \times 7/15 = 126$. Add 120 already paid to obtain 246.
For 2024 the reserve is $300 \times 1/5 = 60$. Together they give 186.
The mature year contributes zero even though its prior exceeds actual payments.

## Expected results

| Year | Prior ultimate | Paid | Unpaid | Ultimate |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 216 | 200 | 0 | 200 |
| 2024 | 300 | 290 | 60 | 350 |
| 2025 | 270 | 120 | 126 | 246 |
| Total | 786 | 610 | 186 | 796 |

## Executable check

The checks allow $10^{-9}$ thousand dollars for floating-point rounding
in the hand calculations, well below one cent.

```rust
use reserving_kernels::prelude::*;

fn check(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() < 1e-9, "{a} vs {e}");
    }
}

fn main() -> Result<(), ReservingError> {
    let paid = triangle![[100, 160, 200], [200, 290], [120]]?;
    let factors = paid.ldfs(LdfSelectionMethod::VolumeWeighted)?;
    let premium = &[360.0, 500.0, 450.0];
    let fit = paid.bf(&factors, APriori::ScalarElr { premium, elr: 0.60 })?;
    check(&fit.expected_ultimate, &[216.0, 300.0, 270.0]);
    check(&fit.reserves, &[0.0, 60.0, 126.0]);
    check(&fit.ultimates, &[200.0, 350.0, 246.0]);
    check(&[fit.total_reserve, fit.total_ultimate], &[186.0, 796.0]);
    check(&[fit.total_ultimate - fit.total_reserve], &[610.0]);
    Ok(())
}
```

## Interpretation and limitations

The reserve is \$186,000. For 2025 the prior implied 144 paid by now,
but only 120 has emerged. The method carries that 24 shortfall into the
ultimate while retaining the original allowance for future payments.
If the shortfall reflects slower settlement, review the paid fractions.
Each percentage point added to the prior raises the reserve by
$0.01 \times (500/5 + 450 \times 7/15) = 3.1$ thousand dollars.
[Cape Cod](cape-cod.md) illustrates exactly that change.

## References

Bornhuetter and Ferguson (1972), *The Actuary and IBNR*, PCAS 59, pp. 181–195. See the [source map](../../SOURCES.md) for
implementation and benchmark details. All numerical inputs are synthetic.
