# Benktander on a paid triangle

For 2025, pricing projected 270 in total losses. The first update brought that estimate down to 246. Benktander uses 246 as the starting point for a second update, giving **234.8**. All amounts are in thousands of dollars.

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
the payments. Start with an independent 60% pricing loss ratio. Hold the development pattern fixed for both updates.

## How far along is each year?

The [chain-ladder example](chain-ladder.md) gives volume-weighted factors
of 450/300 = 1.5 and 200/160 = 1.25. The paid fraction $p$ is the reciprocal
of the product of remaining factors. In year order it is 1, 4/5 and 8/15.
The unpaid fraction $q=1-p$ is therefore 0, 1/5 and 7/15.

For 2025 the remaining growth factor is 1.5 × 1.25 = 1.875. The share paid to date is therefore 1/1.875 = 8/15.

## What changes on the second pass?

Both updates use the same 120 paid and the same unpaid fraction of 7/15. Imagine replacing just one cell in a spreadsheet. Change the prior from 270 to 246. The allowance for future payments falls by 24 × 7/15 = 11.2.

![The 2025 ultimate moves from 270 to 246 to 234.8, approaching the chain-ladder estimate of 225.](../figures/updates.svg)

Start with $U_0=0.60P$ for premium $P$. With latest paid $C$, update
$U_m=C+qU_{m-1}$. The first update gives [Bornhuetter–Ferguson](bornhuetter-ferguson.md).
The second gives the Benktander estimate. Each update uses the same observed payments.

For 2025, $U_1=120+(7/15)270=246$. Then $U_2=120+(7/15)246=234.8$.
The reserve is 114.8. For 2024, $U_1=290+300/5=350$ and the second
reserve is $350/5=70$. Thus the portfolio reserve is $70+114.8=184.8$.

As a cross-check, the second ultimate weights chain ladder by $1-q^2$
and the initial prior by $q^2$. For 2025 this gives
$(176 \times 225 + 49 \times 270)/225 = 234.8$.

## Reconcile the three years

| Year | Initial prior | First ultimate | Second ultimate | Second unpaid |
| --- | ---: | ---: | ---: | ---: |
| 2023 | 216 | 200 | 200 | 0 |
| 2024 | 300 | 350 | 360 | 70 |
| 2025 | 270 | 246 | 234.8 | 114.8 |
| Total | 786 | 796 | 794.8 | 184.8 |

## What drives the estimate?

The second update cuts the portfolio reserve by \$1,200. That small net
change hides a \$10,000 increase for 2024 and an \$11,200 decrease for
2025. The two years pull in opposite directions because their chain-ladder
ultimates lie on opposite sides of their priors. Further iterations give
more weight to observed development. Check that the single mature year
supports the last factor before increasing that weight.

## Check the arithmetic in Rust

Run `cargo test --doc --all-features vignettes::benktander` from the crate root. A passing test confirms the figures asserted below.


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
    let prior = || APriori::ScalarElr { premium, elr: 0.60 };
    let first = paid.benktander(&factors, prior(), 1)?;
    check(&first.ultimates, &[200.0, 350.0, 246.0]);
    check(&first.ultimates, &paid.bf(&factors, prior())?.ultimates);
    let fit = paid.benktander(&factors, prior(), 2)?;
    check(&fit.ultimates, &[200.0, 360.0, 234.8]);
    check(&fit.reserves, &[0.0, 70.0, 114.8]);
    check(&[fit.total_reserve, fit.total_ultimate], &[184.8, 794.8]);
    check(&[fit.total_ultimate - fit.total_reserve], &[610.0]);
    Ok(())
}
```

## References

Mack (2000), *Credible Claims Reserve: The Benktander Method*, ASTIN Bulletin 30, pp. 333–347, Theorems 1 and 3. See the [source map](../../SOURCES.md) for
implementation and benchmark details. All numerical inputs are synthetic.

[Can we estimate the loss ratio from these payments?](cape-cod.md)
