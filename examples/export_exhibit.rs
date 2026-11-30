//! Builds and prints a JSON exhibit bundle for the Friedland US Industry Auto dataset.

use std::io;

use reserving_kernels::datasets;
use reserving_kernels::prelude::APriori;
use reserving_kernels::preprocessing::exhibit::build_exhibit_bundle;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dataset = datasets::friedland_us_industry_auto();
    let expected_ultimate = APriori::ScalarElr {
        premium: &dataset.earned_premium,
        elr: 0.70,
    }
    .resolve(dataset.paid.n_origins())?;
    let bundle = build_exhibit_bundle(
        &dataset.paid.view(),
        Some(&dataset.earned_premium),
        Some(&expected_ultimate),
        1.0,
    )?;

    serde_json::to_writer_pretty(io::stdout(), &bundle)?;
    println!();
    Ok(())
}
