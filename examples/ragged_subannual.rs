//! Worked example: Ragged (non-square) triangle reserving and SWIMON sub-annual pattern interpolation.

use reserving_kernels::prelude::*;

fn main() -> Result<(), ReservingError> {
    // 1. Ragged/rectangular cumulative triangle (5 origins x up to 4 dev ages).
    let ragged = Triangle::from_rows(&[
        &[100.0, 165.0, 200.0, 212.0][..],
        &[115.0, 188.0, 228.0, 241.0][..],
        &[130.0, 210.0, 255.0][..],
        &[145.0, 238.0][..],
        &[160.0][..],
    ])?;

    let ldfs = ragged.ldfs(LdfSelectionMethod::VolumeWeighted)?;
    let cl = ragged.chain_ladder()?;

    println!("Ragged & Sub-Annual Reserving Worked Example");
    println!("============================================\n");
    println!(
        "1. Ragged Triangle ({}x{}, ragged = {})",
        ragged.n_origins(),
        ragged.n_devs(),
        ragged.is_ragged()
    );
    println!("--------------------------------------------");
    println!("Observed counts: {:?}", ragged.observed_counts());
    println!(
        "Volume-weighted LDFs: {:?}",
        ldfs.ldfs
            .iter()
            .map(|v| (v * 1e4).round() / 1e4)
            .collect::<Vec<_>>()
    );
    println!("Chain-Ladder total ultimate: {:>10.2}", cl.total_ultimate());
    println!("Chain-Ladder total reserve:  {:>10.2}", cl.total_reserve());

    // 2. Interpolate annual CDFs (12, 24, 36, 48m) onto a quarterly grid via SWIMON.
    let anchor_ages = [12.0, 24.0, 36.0, 48.0];
    let target_ages = [6.0, 12.0, 18.0, 24.0, 30.0, 36.0, 42.0, 48.0];
    let pattern = interp_swimon(&anchor_ages, &ldfs.cdfs, &target_ages)?;

    println!("\n2. SWIMON Sub-Annual Interpolation (Semi-Annual Grid)");
    println!("--------------------------------------------");
    println!("{:<10} {:>12} {:>14}", "Age (mo)", "CDF(t)", "% Reported");
    for ((&age, &cdf), &pct) in pattern
        .ages_months
        .iter()
        .zip(&pattern.cdfs)
        .zip(&pattern.pct_reported)
    {
        println!("{:<10.1} {:>12.4} {:>13.1}%", age, cdf, pct * 100.0);
    }

    // 3. Asymmetric age grid: 3 annual origins (12m) evaluated at 6 semi-annual dev ages (6m).
    let grid = asymmetric_age_grid(3, 6, 12.0, 6.0, 6.0, None)?;
    #[rustfmt::skip]
    let asym_cum = [
        50.0, 100.0, 140.0, 165.0, 180.0, 190.0,
        55.0, 112.0, 154.0, 182.0, f64::NAN, f64::NAN,
        62.0, 126.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN,
    ];
    let asym_cl = asymmetric_chain_ladder(
        &asym_cum,
        &grid,
        LdfSelectionMethod::VolumeWeighted,
        1.0,
        MonotonicityPolicy::Strict,
    )?;

    println!("\n3. Asymmetric Chain Ladder (12m origins x 6m dev steps)");
    println!("--------------------------------------------");
    println!("Observed counts: {:?}", grid.observed_counts);
    println!("Total ultimate: {:>10.2}", asym_cl.total_ultimate());
    println!("Total reserve:  {:>10.2}", asym_cl.total_reserve());

    Ok(())
}
