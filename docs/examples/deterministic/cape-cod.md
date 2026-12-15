# Cape Cod on a paid triangle

The three years earned 1,310 in premium and have paid 610 in claims. Dividing gives 46.6%, but two years still have payments ahead. Cape Cod adjusts for their age and estimates an ultimate loss ratio of **61%**. Monetary amounts are in thousands of dollars.

## Read the triangle

Synthetic cumulative paid losses and earned premiums at 31 December 2025,
in thousands of dollars. Blanks are future observations.

| Accident year | 12 months | 24 months | 36 months | Premium |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 100 | 160 | 200 | 360 |
| 2024 | 200 | 290 | | 500 |
| 2025 | 120 | | | 450 |

Read across a row to follow one accident year. The last filled loss cells give
the cumulative amounts paid so far, 200 + 290 + 120 = **610**.

Payment timing is stable across years. All claims settle by 36 months.
Earned premiums are on a common rate level and cover the same risks as
the payments. Assume a common underlying loss ratio across years. We use no external loss ratio.

## How far along is each year?

The [chain-ladder example](chain-ladder.md) gives volume-weighted factors
of 450/300 = 1.5 and 200/160 = 1.25. The paid fraction $p$ is the reciprocal
of the product of remaining factors. In year order it is 1, 4/5 and 8/15.
The unpaid fraction $q=1-p$ is therefore 0, 1/5 and 7/15.

For 2025 the remaining growth factor is 1.5 × 1.25 = 1.875. The share paid to date is therefore 1/1.875 = 8/15.

## Which premium belongs in the denominator?

For 2025 we expect only 8/15 of ultimate losses to have been paid. We therefore count 8/15 of its 450 premium, or 240, when fitting the ratio. The other 210 will help estimate future payments. All 450 has already been earned.

![Used premiums are 360, 400 and 240. Remaining premiums are 0, 100 and 210.](../figures/premium.svg)

For each year multiply premium $P$ by the paid fraction $p$ to obtain
used premium. The common loss ratio $L$ equals total paid divided by
total used premium. This matches the portion of premium in the denominator
to the maturity of the losses in the numerator.

The 2025 used premium is $450 \times 8/15=240$. Combining years gives
$L=(200+290+120)/(360+400+240)=610/1000=0.61$.
Apply [Bornhuetter–Ferguson](bornhuetter-ferguson.md) with prior $LP$.
For 2025 this gives $274.5 \times 7/15=128.1$ unpaid and $120+128.1=248.1$
ultimate. Across all years, unused premium is $1310-1000=310$, so
the reserve must equal $310 \times 0.61=189.1$.

## Reconcile the three years

| Year | Used premium | Prior ultimate | Unpaid | Ultimate |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 360 | 219.6 | 0 | 200 |
| 2024 | 400 | 305 | 61 | 351 |
| 2025 | 240 | 274.5 | 128.1 | 248.1 |
| Total | 1000 | 799.1 | 189.1 | 799.1 |

## What drives the estimate?

The \$189,100 reserve exceeds the 60% pricing scenario by \$3,100.
The aggregate prior equals the aggregate projected ultimate because the
fitted ratio reproduces total paid on used premium. Individual years
can still differ. As a sensitivity check, excluding 2024 from the ratio
fit while keeping factors fixed gives $320/600=53.33\%$. Investigate
that year's high payments and any change in pricing before pooling years.

## Check the arithmetic in Rust

Run `cargo test --doc --all-features vignettes::cape_cod` from the crate root. A passing test confirms the figures asserted below.


The tolerance of $10^{-9}$ accommodates floating-point rounding.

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
    let cape = paid.cape_cod(&factors, premium)?;
    check(&cape.used_premium, &[360.0, 400.0, 240.0]);
    check(&[cape.total_used_premium], &[1000.0]);
    assert!((cape.elr - 0.61).abs() < 1e-12);
    check(&cape.expected_ultimate, &[219.6, 305.0, 274.5]);
    let fit = cape.bf_projection;
    check(&fit.reserves, &[0.0, 61.0, 128.1]);
    check(&fit.ultimates, &[200.0, 351.0, 248.1]);
    check(&[fit.total_reserve, fit.total_ultimate], &[189.1, 799.1]);
    let external = paid.bf(&factors, APriori::ScalarElr { premium, elr: 0.60 })?;
    check(&[fit.total_reserve - external.total_reserve], &[3.1]);
    check(&[fit.total_ultimate - fit.total_reserve], &[610.0]);
    Ok(())
}
```

## References

Stanard (1985), *A Simulation Test of Prediction Errors of Loss Reserve Estimation Techniques*, PCAS 72, pp. 124–148. See the [source map](../../SOURCES.md) for
implementation and benchmark details. All numerical inputs are synthetic.

[Compare the four estimates](../README.md)
