//! Two-line one-year reserve capital with whole-trial dependence and JSON/CSV output.

use std::io::{self, Write};

use reserving_kernels::{datasets, prelude::*};
use serde::Serialize;

const TRIALS: usize = 4096;
const CONFIDENCE: f64 = 0.99;

#[derive(Serialize)]
struct TrialRow {
    trial: usize,
    line: &'static str,
    source_trial: usize,
    opening_reserve: f64,
    paid: f64,
    closing_reserve: f64,
    adverse_development: f64,
    portfolio_tail_weight: f64,
}

impl TrialRow {
    fn write_csv(&self, out: &mut impl Write) -> io::Result<()> {
        writeln!(
            out,
            "{},{},{},{},{},{},{},{}",
            self.trial,
            self.line,
            self.source_trial,
            self.opening_reserve,
            self.paid,
            self.closing_reserve,
            self.adverse_development,
            self.portfolio_tail_weight,
        )
    }
}

#[derive(Serialize)]
struct Portfolio {
    lines: [&'static str; 2],
    trials: usize,
    target_spearman: f64,
    achieved_spearman: f64,
    confidence: f64,
    allocation: EulerAllocationResult,
    cash_flows: Vec<TrialRow>,
}

fn portfolio(target_spearman: f64) -> Result<Portfolio, ReservingError> {
    // Use published loss triangles as illustrative businesses in a common unit.
    let genins = datasets::genins();
    let mw2008 = datasets::mw2008();
    let strict = OdpNumerics {
        max_failed_fraction: 0.0,
        ..OdpNumerics::default()
    };
    let odp = bootstrap_odp_cdr_with_numerics(
        &mw2008.view(),
        1.0,
        OdpBootstrapOptions::england_verrall(TRIALS, 42),
        strict,
    )?;
    let mack = mack_one_year_runoff_with_options(
        &genins.view(),
        1.0,
        MackRunoffOptions::new(TRIALS, 43)
            .with_innovation(MackInnovation::Normal)
            .with_max_failed_fraction(0.0),
    )?;

    let lines = ["mw2008_odp", "genins_mack"];
    let opening = [odp.base_total_reserve, mack.opening_total_reserve];
    let paid = [&odp.simulated_total_paid, &mack.next_year_total_payments];
    let closing = [
        &odp.simulated_total_eoy_reserve,
        &mack.closing_total_reserves,
    ];
    let odp_adverse: Vec<_> = odp.simulated_total_cdr.iter().map(|cdr| -cdr).collect();
    let dependence = ImanConover::new(&[&odp_adverse, &mack.total_adverse_development])
        .equicorrelated(target_spearman)
        .correlation_type(CorrelationType::SpearmanTarget)
        .seed(44)
        .run()?;
    let losses: Vec<_> = dependence
        .reordered_columns
        .iter()
        .map(Vec::as_slice)
        .collect();
    let allocation = euler_tvar_allocation(&losses, CONFIDENCE)?;
    let tail_weights = tvar_scenario_weights(&dependence.aggregate_totals(), CONFIDENCE)?;
    let mut cash_flows = Vec::with_capacity(TRIALS * lines.len());
    // Apply each line's permutation to its entire cash-flow record.
    for (trial, &portfolio_tail_weight) in tail_weights.iter().enumerate() {
        for (line, &name) in lines.iter().enumerate() {
            let source_trial = dependence.permutations[line][trial];
            cash_flows.push(TrialRow {
                trial,
                line: name,
                source_trial,
                opening_reserve: opening[line],
                paid: paid[line][source_trial],
                closing_reserve: closing[line][source_trial],
                adverse_development: losses[line][trial],
                portfolio_tail_weight,
            });
        }
    }
    Ok(Portfolio {
        lines,
        trials: TRIALS,
        target_spearman,
        achieved_spearman: dependence.achieved_spearman_at(0, 1),
        confidence: CONFIDENCE,
        allocation,
        cash_flows,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let first = args.next();
    let csv = first.as_deref() == Some("--csv");
    let target = if csv { args.next() } else { first };
    let target = target.map_or(Ok(0.6), |value| value.parse::<f64>())?;
    if args.next().is_some() {
        return Err(io::Error::other("usage: one_year_reserve_capital [--csv] [spearman]").into());
    }

    let result = portfolio(target)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    if csv {
        writeln!(
            out,
            "trial,line,source_trial,opening_reserve,paid,closing_reserve,adverse_development,portfolio_tail_weight"
        )?;
        for row in &result.cash_flows {
            row.write_csv(&mut out)?;
        }
    } else {
        serde_json::to_writer_pretty(&mut out, &result)?;
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}
