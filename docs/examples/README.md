# Reserving vignettes

Start with the three-year paid triangle to learn the arithmetic. Then move
to the RAA data to examine uncertainty.

| Actuarial method | Data | Verification |
| --- | --- | --- |
| [Volume-weighted chain ladder](deterministic/chain-ladder.md) | Synthetic paid triangle | Doctest checks each origin and totals |
| [Bornhuetter–Ferguson](deterministic/bornhuetter-ferguson.md) | Paid triangle and 60% pricing ratio | Prior and projected losses |
| [Benktander](deterministic/benktander.md) | Same 60% prior | First update matches BF, second checked by origin |
| [Cape Cod](deterministic/cape-cod.md) | Paid triangle and earned premiums | Used premiums, fitted ratio and change from BF |
| [Mack chain ladder](mack-chain-ladder-raa.md) | RAA incurred triangle | Doctest checks reserve and standard error to published display precision |

## Portfolio walkthroughs

[One-year reserve capital](one-year-reserve-capital.md) combines several
methods. CI reconciles its exported JSON and CSV separately.

## Comparing estimates

The four deterministic examples share the same paid losses. Compare unpaid amounts in thousands of dollars.

| Method | 2023 | 2024 | 2025 | Total |
| --- | ---: | ---: | ---: | ---: |
| Chain ladder | 0 | 72.5 | 105 | 177.5 |
| Bornhuetter–Ferguson | 0 | 60 | 126 | 186 |
| Benktander | 0 | 70 | 114.8 | 184.8 |
| Cape Cod | 0 | 61 | 128.1 | 189.1 |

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
