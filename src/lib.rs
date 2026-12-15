#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "wasm"), forbid(unsafe_code))]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]
#![warn(missing_docs)]
#![allow(clippy::needless_range_loop)]
// Intentional NaN-rejecting numeric guards such as `!(x > 0.0)`.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

// Public API modules
pub mod capital;
pub mod datasets;
pub mod deterministic;
pub mod diagnostics;
pub mod error;
pub mod excess;
pub mod prelude;
pub mod preprocessing;
pub mod raw;
pub mod stochastic;
pub mod subannual;
pub mod types;
pub mod validate;

// Internal crate modules
pub(crate) mod linalg;
pub(crate) mod special;
mod triangle_ops;

#[cfg(feature = "wasm")]
#[doc(hidden)]
pub mod wasm_exports;

pub use capital::dependence::{
    ImanConover, ImanConoverResult, SynchronizedBootstrap, SynchronizedBootstrapResult,
};
pub use capital::reserve_distribution::ReserveDistribution;
pub use deterministic::tail::Tail;
pub use error::{ReservingError, Result};
pub use preprocessing::aggregate::PortfolioSummary;
pub use preprocessing::apriori::APriori;
pub use preprocessing::reserve_rollforward::{ReserveRollForward, RollForwardReport};
pub use preprocessing::selection::CandidateSelector;
pub use triangle_ops::{
    BacktestBuilder, BacktestReport, BrosiusBuilder, DiagnosticsSummary, MackBuilder,
    MerzWuthrichBuilder, MunichChainLadderBuilder, OdpBootstrapBuilder, TriangleDiagnosticsFacade,
};
pub use types::{ReserveResult, Triangle, TriangleView};

/// Declarative constructor for a validated cumulative [`Triangle`] from row
/// literals (coercing integer or float literals to `f64`).
///
/// Supports both standard square upper-triangular inputs and ragged/rectangular
/// row widths. Returns `Result<Triangle, ReservingError>`.
///
/// # Example
/// ```rust
/// use reserving_kernels::prelude::*;
///
/// let tri = triangle![
///     [100, 160, 195, 205],
///     [120, 190, 232],
///     [135, 218],
///     [150],
/// ]?;
/// assert_eq!(tri.n(), 4);
/// assert_eq!(tri.latest_diagonal(), vec![205.0, 232.0, 218.0, 150.0]);
/// # Ok::<(), ReservingError>(())
/// ```
#[macro_export]
macro_rules! triangle {
    ( $( [ $( $val:expr ),+ $(,)? ] ),+ $(,)? ) => {{
        $crate::types::Triangle::from_rows(&[
            $( &[ $( ($val) as f64 ),+ ] as &[f64] ),+
        ])
    }};
}

#[cfg(any(test, doctest))]
mod vignettes;
