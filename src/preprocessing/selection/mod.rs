//! LDF selector backtesting and holdout scoring for deterministic factor choices.

pub mod backtest;
pub mod scoring;

/// Candidate LDF selector family for holdout backtesting and scoring.
#[derive(Debug, Clone, PartialEq)]
pub enum CandidateSelector {
    /// Volume-weighted all-year link ratios.
    VolumeWeighted,
    /// Simple-average all-year link ratios.
    SimpleAverage,
    /// Median all-year link ratios.
    Median,
    /// Ex-high-low trimmed-average all-year link ratios.
    ExHiLo,
    /// Volume-weighted link ratios using the most recent `n` origins.
    VolumeWeightedLastN(usize),
    /// Simple-average link ratios using the most recent `n` origins.
    SimpleAverageLastN(usize),
    /// Caller-supplied age-to-age factor vector (one per development period).
    Manual(Vec<f64>),
}
