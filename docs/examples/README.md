# Reserving vignettes

At the end of 2025, an insurer has paid **610,000 dollars** across three
accident years. How much more should it expect to pay?

The first four walkthroughs use the same synthetic claims. Read them in
order to see how each method answers that question, or open any one for a
self-contained example. You can follow the arithmetic without Rust.

1. [Chain ladder](deterministic/chain-ladder.md) uses older years to project the next payment.
2. [Bornhuetter–Ferguson (BF)](deterministic/bornhuetter-ferguson.md) brings in the pricing team's original estimate.
3. [Benktander](deterministic/benktander.md) feeds the BF estimate back into the calculation.
4. [Cape Cod](deterministic/cape-cod.md) estimates a loss ratio from the portfolio itself.

## Why do the reserves differ?

**Ultimate** means the total we expect to pay over the life of the claims.
Subtract payments to date and we have the **reserve**. The chart and table
show reserves in thousands of dollars.

![Four portfolio reserves range from 177.5 to 189.1. The 2024 and 2025 components move in opposite directions.](figures/comparison.svg)

| Method | 2023 | 2024 | 2025 | Total |
| --- | ---: | ---: | ---: | ---: |
| Chain ladder | 0 | 72.5 | 105 | 177.5 |
| Bornhuetter–Ferguson | 0 | 60 | 126 | 186 |
| Benktander | 0 | 70 | 114.8 | 184.8 |
| Cape Cod | 0 | 61 | 128.1 | 189.1 |

Follow **2025** first. Chain ladder turns 120 paid into 225 ultimate,
leaving 105 unpaid. BF starts from a higher pricing estimate and allows
126 for future payments. That adds 21 to the youngest year's reserve.
Why does the portfolio rise by only 8.5? The 2024 estimate falls by 12.5.

## How uncertain is the estimate?

These walkthroughs use different datasets. Their amounts aren't comparable
with the three-year example above.

- [Mack chain ladder](mack-chain-ladder-raa.md) estimates the prediction error over the remaining life of the claims.
- [One-year reserve capital](one-year-reserve-capital.md) follows payments and reserve revisions through the next year across two lines of business.

## For contributors

Use [the source map](../SOURCES.md) to identify further methods. Count one
page per distinct actuarial calculation or diagnostic. Keep equivalent API
entry points and parameter choices together. Give a variant its own page
when it changes the estimation problem or requires a different derivation.

## Add a method

1. Copy [the template](TEMPLATE.md) to `<family>/<method>.md` under this directory.
   Replace every prompt and link the page in the table above.
2. Add a line such as `brosius => "deterministic/brosius.md",` in
   [the registry](../../src/vignettes.rs). Use a unique Rust identifier.
3. Run both commands from the crate root. CI already runs both suites.

```sh
cargo nextest run --lib vignettes::registration
cargo test --doc --all-features vignettes
```

The first check matches Markdown files to registered paths and index links.
The second runs the Rust blocks. Review prose, equations and tables against
the assertions separately. Doctests execute code only.
