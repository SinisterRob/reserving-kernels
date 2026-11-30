//! Ergonomic reserving method facades, builders, and diagnostics on [`Triangle`].
//!
//! Kept separate from [`crate::types`] so `types` remains a pure data/geometry
//! layer with zero upward dependencies on reserving methods.
//!
//! [`Triangle`]: crate::types::Triangle

mod builders;
mod diagnostics;
mod display;
mod methods;
mod reserve_result;
mod view;

pub use builders::{
    BrosiusBuilder, MackBuilder, MerzWuthrichBuilder, MunichChainLadderBuilder, OdpBootstrapBuilder,
};
pub use diagnostics::{
    BacktestBuilder, BacktestReport, DiagnosticsSummary, TriangleDiagnosticsFacade,
};
