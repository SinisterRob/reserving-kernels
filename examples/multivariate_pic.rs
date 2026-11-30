//! Worked example: Paid-Incurred Chain (Merz & Wuthrich 2010), Munich Chain Ladder, and Iman-Conover multi-line aggregation.

use reserving_kernels::datasets;
use reserving_kernels::deterministic::munich_chain_ladder;
use reserving_kernels::prelude::*;
use reserving_kernels::stochastic::paid_incurred_chain;

fn main() -> Result<(), ReservingError> {
    // 1. Paired Paid & Incurred reserving on Quarg & Mack (2004).
    let qm = datasets::quarg_mack_2004();
    let mcl = munich_chain_ladder::project(&qm.paid.view(), &qm.incurred.view(), 1.0, 1.0)?;
    let pic =
        paid_incurred_chain::analyze(&qm.paid.view(), &qm.incurred.view(), &PicOptions::default())?;

    println!("Multivariate & Paid-Incurred Reserving Worked Example");
    println!("=====================================================\n");
    println!("1. Quarg & Mack (2004) Paid + Incurred Reconciliation");
    println!("-----------------------------------------------------");
    println!(
        "Munich CL paid total reserve:     {:>12.2}",
        mcl.total_paid_reserve
    );
    println!(
        "Munich CL incurred total reserve: {:>12.2}",
        mcl.total_incurred_reserve
    );
    println!(
        "Munich CL ultimate gap:           {:>12.2}",
        mcl.munich_total_ultimate_gap()
    );
    println!(
        "PIC Bayesian total reserve:       {:>12.2}",
        pic.total_reserve
    );
    println!(
        "PIC total standard error:         {:>12.2} (CV = {:.1}%)",
        pic.total_standard_error,
        pic.total_cv * 100.0
    );

    // 2. Correlated two-line reserve aggregation via Iman-Conover (rank correlation 0.50).
    let auto = datasets::auto_multi_line();
    let n_sims = 2_000;
    let personal = auto
        .personal_auto_paid
        .bootstrap_odp()
        .iterations(n_sims)
        .seed(101)
        .run()?;
    let commercial = auto
        .commercial_auto_paid
        .bootstrap_odp()
        .iterations(n_sims)
        .seed(202)
        .run()?;

    let target_corr = [1.0, 0.50, 0.50, 1.0];
    let ic = iman_conover(
        &[&personal.simulated_totals, &commercial.simulated_totals],
        &target_corr,
        CorrelationType::SpearmanTarget,
        303,
    )?;

    let cols: Vec<&[f64]> = ic.reordered_columns.iter().map(Vec::as_slice).collect();
    let alloc = euler_tvar_allocation(&cols, 0.95)?;
    let standalone_sum: f64 = alloc
        .standalone_risk_measures
        .iter()
        .zip(&alloc.standalone_means)
        .map(|(r, m)| r - m)
        .sum();
    let diversification_benefit = standalone_sum - alloc.portfolio_risk_capital;

    println!("\n2. Two-Line Auto Aggregation (Iman-Conover rho = 0.50, n = {n_sims})");
    println!("-----------------------------------------------------");
    println!(
        "Achieved Spearman correlation:    {:>12.4}",
        ic.achieved_spearman[1]
    );
    println!(
        "Personal Auto Euler TVaR(95%) cap:{:>12.2}",
        alloc.allocated_capital[0]
    );
    println!(
        "Commercial Auto Euler TVaR(95%):  {:>12.2}",
        alloc.allocated_capital[1]
    );
    println!(
        "Portfolio TVaR(95%) risk capital: {:>12.2}",
        alloc.portfolio_risk_capital
    );
    println!("Diversification benefit:          {diversification_benefit:>12.2}");

    Ok(())
}
