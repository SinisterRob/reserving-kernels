# <Actuarial method> on <dataset>

<!-- Copy into a family directory. Replace all prompts, including the Rust
example. Keep enough detail to reproduce the estimate without running code. -->

<!-- Open with the decision, one concrete number and the takeaway. -->

What quantity are we estimating, at what valuation date and over what
horizon? Name the decision this estimate informs.

## Assumptions

Describe the data requirements and why the model is appropriate here.
State selections, exclusions, tail treatment and any external priors.
Which assumptions have to be checked against the portfolio?

## Data

Give the source, units, origin and development conventions, and whether
losses are paid or incurred, incremental or cumulative. Distinguish missing
cells from zeros. Include the full small input or link a versioned fixture
and explain every transformation. Label synthetic data.

## <Walk through one decision in plain language>

<!-- Use a figure when it reveals a pattern. Label units and values, add
alt text and keep the arithmetic in the text for readers without images. -->

Define symbols and index sets alongside each equation. Work through one
origin or one iteration numerically. Show intermediate selections and
derive the aggregate independently of the implementation. For simulations,
explain the sampling unit, dependence, seed and trial count.

## Expected results

| Quantity and units | Independent value | Derivation or source | Tolerance and reason |
| --- | ---: | --- | --- |
| <Intermediate> | … | … | … |
| <Decision quantity> | … | … | … |

Keep full precision until display. For a rounded reference use half the
last displayed unit where appropriate. For random estimates justify error
bounds or check an analytical invariant.

## Interpretation and limitations

Translate the result back into portfolio units. Explain the main driver,
a plausible failure mode and a diagnostic or sensitivity check. Distinguish
the point estimate from any uncertainty measure.

## Executable check

<!-- Replace this working illustration with the method under study.
Use one self-contained rust fence. Check the intermediate and final
values against the table, plus a reconciliation or limiting case.
Never derive the expected value by calling the same kernel again. -->

```rust
use reserving_kernels::prelude::*;

fn main() -> Result<(), ReservingError> {
    let paid = triangle![[100, 150], [80]]?;
    let fit = paid.chain_ladder()?;
    // 80 × (150 / 100) = 120. The mature year has no unpaid loss.
    assert_eq!(fit.ultimates, [150.0, 120.0]);
    assert_eq!(fit.total_reserve, 40.0);
    assert_eq!(fit.total_ultimate - fit.total_latest, fit.total_reserve);
    Ok(())
}
```

## References

Cite the original paper with page, equation or table where available.
Separate method, data and benchmark provenance. Link the relevant entry
in [the source map](../SOURCES.md) (adjust the relative path after copying) and a related vignette.
