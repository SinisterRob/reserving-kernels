//! Consistent one-line [`fmt::Display`] implementations for core reserving outputs.

use std::fmt;

use crate::capital::reserve_distribution::ReserveDistributionSummary;
use crate::deterministic::benktander::BenktanderProjection;
use crate::deterministic::bf::BornhuetterFergusonProjection;
use crate::deterministic::brosius::Brosius;
use crate::deterministic::cape_cod::CapeCodProjection;
use crate::deterministic::chain_ladder::ChainLadderProjection;
use crate::deterministic::generalized_cape_cod::GeneralizedCapeCodProjection;
use crate::deterministic::ldf::DevelopmentFactors;
use crate::preprocessing::aggregate::PortfolioSummary;
use crate::preprocessing::reserve_rollforward::RollForwardReport;
use crate::types::ReserveResult;

use super::diagnostics::{BacktestReport, DiagnosticsSummary};

impl fmt::Display for DevelopmentFactors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cdf0 = self.cdfs.first().copied().unwrap_or(f64::NAN);
        write!(
            f,
            "DevelopmentFactors(links={}, tail={:.4}, cdf_0={:.4})",
            self.ldfs.len(),
            self.tail,
            cdf0
        )
    }
}

impl fmt::Display for ChainLadderProjection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ChainLadder(latest={:.2}, ultimate={:.2}, reserve={:.2})",
            self.total_latest, self.total_ultimate, self.total_reserve
        )
    }
}

impl fmt::Display for BornhuetterFergusonProjection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "BornhuetterFerguson(latest={:.2}, ultimate={:.2}, reserve={:.2})",
            self.total_latest, self.total_ultimate, self.total_reserve
        )
    }
}

impl fmt::Display for BenktanderProjection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Benktander(m={}, latest={:.2}, ultimate={:.2}, reserve={:.2})",
            self.iterations, self.total_latest, self.total_ultimate, self.total_reserve
        )
    }
}

impl fmt::Display for CapeCodProjection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "CapeCod(elr={:.2}%, ultimate={:.2}, reserve={:.2})",
            self.elr * 100.0,
            self.bf_projection.total_ultimate,
            self.bf_projection.total_reserve
        )
    }
}

impl fmt::Display for GeneralizedCapeCodProjection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "GeneralizedCapeCod(decay={:.2}, ultimate={:.2}, reserve={:.2})",
            self.decay, self.bf_projection.total_ultimate, self.bf_projection.total_reserve
        )
    }
}

impl fmt::Display for Brosius {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let total_latest: f64 = self.latest.iter().sum();
        write!(
            f,
            "Brosius(latest={:.2}, ultimate={:.2}, reserve={:.2})",
            total_latest,
            self.total_ultimate(),
            self.total_reserve()
        )
    }
}

impl fmt::Display for ReserveDistributionSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ReserveDistribution(mean={:.2}, sd={:.2}, p50={:.2}, p95={:.2}, p99={:.2})",
            self.mean, self.std_dev, self.p50, self.p95, self.p99
        )
    }
}

impl fmt::Display for PortfolioSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "PortfolioSummary(lines={}, ultimate={:.2}, reserve={:.2})",
            self.n_lines, self.total_ultimate, self.total_reserve
        )
    }
}

impl fmt::Display for RollForwardReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "RollForward(origins={}, old_reserve={:.2}, paid={:.2}, ult_chg={:+.2}, new_reserve={:.2})",
            self.by_origin.len(),
            self.total.old_reserve,
            self.total.paid_or_reported_activity,
            self.total.change_in_ultimate,
            self.total.new_reserve
        )
    }
}

impl fmt::Display for BacktestReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(best) = self.best_by_mape() {
            write!(
                f,
                "BacktestReport(diagonals={}, candidates={}, best_mape={:.2}%)",
                self.holdout_diagonals,
                self.scores.len(),
                best.mape * 100.0
            )
        } else {
            write!(
                f,
                "BacktestReport(diagonals={}, candidates={}, best_mape=n/a)",
                self.holdout_diagonals,
                self.scores.len()
            )
        }
    }
}

impl fmt::Display for DiagnosticsSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(ref mack_var) = self.mack_variance {
            write!(
                f,
                "DiagnosticsSummary(origins={}, devs={}, links={}, mack_se={:.2})",
                self.health.n_origin,
                self.health.n_dev,
                self.link_ratios.len(),
                mack_var.total_standard_error
            )
        } else {
            write!(
                f,
                "DiagnosticsSummary(origins={}, devs={}, links={}, mack_se=n/a)",
                self.health.n_origin,
                self.health.n_dev,
                self.link_ratios.len()
            )
        }
    }
}
