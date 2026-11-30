//! Worked example: ODP Bootstrap reserve distribution, 1-year Solvency II runoff, and Euler TVaR capital allocation on GenIns.

use reserving_kernels::datasets;
use reserving_kernels::prelude::*;

fn main() -> Result<(), ReservingError> {
    let genins = datasets::genins();
    let n_sims = 2_000;
    let seed = 42;

    // 1. ODP Bootstrap (England & Verrall 2002) on Taylor & Ashe GenIns 10x10.
    let boot = genins.bootstrap_odp().iterations(n_sims).seed(seed).run()?;
    let ult_dist = ReserveDistribution::new(&boot.simulated_totals);

    println!("ODP Bootstrap & Capital Allocation — Taylor & Ashe GenIns (n = {n_sims})");
    println!("=======================================================================\n");
    println!("1. Ultimate Reserve Distribution");
    println!("-----------------------------------------------------------------------");
    println!("Mean:       {:>14.2}", ult_dist.mean()?);
    println!("Std Dev:    {:>14.2}", ult_dist.std_dev()?);
    println!("VaR 95.0%:  {:>14.2}", ult_dist.var(0.95)?);
    println!("VaR 99.5%:  {:>14.2}", ult_dist.var(0.995)?);
    println!("TVaR 95.0%: {:>14.2}", ult_dist.tvar(0.95)?);
    println!("TVaR 99.0%: {:>14.2}", ult_dist.tvar(0.99)?);

    // 2. 1-Year Solvency II runoff (claims development result distribution).
    let opts = OdpBootstrapOptions {
        iterations: n_sims,
        seed,
        ..OdpBootstrapOptions::default()
    };
    let runoff = odp_one_year_runoff(&genins.view(), 1.0, opts)?;
    let cdr_dist = ReserveDistribution::new(&runoff.total_adverse_development);

    println!("\n2. One-Year Reserve Runoff (Adverse Development L_{{t+1}})");
    println!("-----------------------------------------------------------------------");
    println!("Opening Reserve:   {:>14.2}", runoff.opening_total_reserve);
    println!("1-Yr CDR Mean:     {:>14.2}", cdr_dist.mean()?);
    println!("1-Yr CDR Std Dev:  {:>14.2}", cdr_dist.std_dev()?);
    println!("1-Yr CDR VaR 99.5%:{:>14.2}", cdr_dist.var(0.995)?);
    println!("1-Yr CDR TVaR 95%: {:>14.2}", cdr_dist.tvar(0.95)?);

    // 3. Euler TVaR(95%) capital allocation across origin cohorts 1..n.
    let origin_slices: Vec<&[f64]> = boot.simulated_by_origin[1..]
        .iter()
        .map(Vec::as_slice)
        .collect();
    let alloc = euler_tvar_allocation(&origin_slices, 0.95)?;

    println!("\n3. Euler TVaR(95%) Capital Allocation by Origin Cohort");
    println!("-----------------------------------------------------------------------");
    println!(
        "{:<8} {:>14} {:>14} {:>14}",
        "Origin", "Mean Reserve", "Standalone", "Euler Capital"
    );
    for (idx, ((&mean, &standalone), &cap)) in alloc
        .standalone_means
        .iter()
        .zip(&alloc.standalone_risk_measures)
        .zip(&alloc.allocated_capital)
        .enumerate()
    {
        println!(
            "{:<8} {:>14.2} {:>14.2} {:>14.2}",
            idx + 1,
            mean,
            standalone,
            cap
        );
    }
    println!("-----------------------------------------------------------------------");
    println!(
        "{:<8} {:>14.2} {:>14.2} {:>14.2}",
        "Total", alloc.portfolio_mean, alloc.portfolio_risk_measure, alloc.portfolio_risk_capital
    );

    Ok(())
}
