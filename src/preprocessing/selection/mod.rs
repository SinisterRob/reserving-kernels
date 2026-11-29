//! LDF selector backtesting and holdout scoring for deterministic factor choices.

pub mod backtest;
pub mod scoring;

use crate::deterministic::ldf::LdfSelectionMethod;
use crate::error::ReservingError;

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

impl CandidateSelector {
    /// Canonical 8-selector P&C reserving candidate family for backtesting and
    /// composite scoring: all-year and recent (3- and 5-year) volume-weighted
    /// and simple averages, plus outlier-resistant ex-hi-lo and median.
    pub fn standard_family() -> Vec<Self> {
        vec![
            Self::VolumeWeighted,
            Self::VolumeWeightedLastN(3),
            Self::VolumeWeightedLastN(5),
            Self::SimpleAverage,
            Self::SimpleAverageLastN(3),
            Self::SimpleAverageLastN(5),
            Self::ExHiLo,
            Self::Median,
        ]
    }
}

impl TryFrom<LdfSelectionMethod> for CandidateSelector {
    type Error = ReservingError;

    fn try_from(method: LdfSelectionMethod) -> Result<Self, Self::Error> {
        match method {
            LdfSelectionMethod::VolumeWeighted => Ok(Self::VolumeWeighted),
            LdfSelectionMethod::SimpleAverage => Ok(Self::SimpleAverage),
            LdfSelectionMethod::Median => Ok(Self::Median),
            LdfSelectionMethod::ExHiLo => Ok(Self::ExHiLo),
            LdfSelectionMethod::LastNVolumeWeighted { last_n } => {
                Ok(Self::VolumeWeightedLastN(last_n))
            }
            LdfSelectionMethod::LastNSimpleAverage { last_n } => {
                Ok(Self::SimpleAverageLastN(last_n))
            }
            LdfSelectionMethod::Geometric => Err(ReservingError::InvalidParameter(
                "LdfSelectionMethod::Geometric is not a built-in CandidateSelector; supply factors via CandidateSelector::Manual",
            )),
            LdfSelectionMethod::Selected => Err(ReservingError::InvalidParameter(
                "LdfSelectionMethod::Selected requires explicit factors via CandidateSelector::Manual",
            )),
        }
    }
}
