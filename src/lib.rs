#![doc = include_str!("../README.md")]
#![cfg_attr(not(feature = "wasm"), forbid(unsafe_code))]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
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

pub use error::{ReservingError, Result};
pub use types::{Triangle, TriangleView};

/// Declarative constructor for a validated square cumulative [`Triangle`] from
/// upper-triangle rows (coercing integer or float literals to `f64`).
///
/// Returns `Result<Triangle, ReservingError>`.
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
        $crate::types::Triangle::try_from_upper_rows(&[
            $( &[ $( ($val) as f64 ),+ ] as &[f64] ),+
        ])
    }};
}
