//! Error and result types for `reserving-kernels`.

use std::fmt;

/// Convenience `Result` alias using [`ReservingError`].
pub type Result<T> = std::result::Result<T, ReservingError>;

/// Error modes for triangle validation and reserving kernels.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
#[non_exhaustive]
pub enum ReservingError {
    /// Too many bootstrap iterations failed numerical checks.
    BootstrapFailureRateExceeded {
        /// Number of failed bootstrap iterations.
        failed: usize,
        /// Number of attempted bootstrap iterations.
        attempted: usize,
        /// Effective maximum allowed failure fraction.
        max_failed_fraction: f64,
        /// Zero-based index of the first failing trial.
        first_failing_trial: usize,
        /// Underlying numerical condition that caused the first failure.
        first_failure_reason: &'static str,
    },
    /// A required denominator was zero (column sum or observed-cell value).
    DivideByZero(&'static str),
    /// Simulation or bootstrap iteration count is zero.
    InvalidIterations,
    /// Maturity or credibility weight is outside `[0, 1]`.
    InvalidMaturity {
        /// Index of the invalid entry.
        index: usize,
        /// Supplied value.
        value: f64,
    },
    /// Model or matrix specification is invalid or numerically singular.
    InvalidParameter(&'static str),
    /// Probability or confidence level is outside `[0, 1]`.
    InvalidProbability {
        /// Supplied probability value.
        value: f64,
    },
    /// Tail factor is below the supported minimum (`>= 1.0` under strict monotonicity,
    /// `> 0.0` otherwise).
    InvalidTail {
        /// Supplied tail factor.
        tail: f64,
    },
    /// An input or observed cell held a negative value where a non-negative value is required.
    Negative,
    /// An observed cumulative row decreased between consecutive development ages.
    NonMonotoneCumulative {
        /// Origin row index.
        origin: usize,
        /// Development index holding the lower value.
        dev: usize,
        /// Previous cumulative value.
        previous: f64,
        /// Current cumulative value.
        value: f64,
    },
    /// A required strictly positive input was zero or negative.
    NonPositive(&'static str),
    /// An input or observed cell held a `NaN` or infinite value.
    NotFinite,
    /// Triangle must be square (`n_origins == n_devs`) for the reserving kernels.
    NotSquare,
    /// Input dimensions or vector lengths do not match the expected shape.
    ShapeMismatch,
    /// A cumulative observation advanced from zero to a positive amount.
    ZeroToPositiveDevelopment {
        /// Zero-based origin row index.
        origin: usize,
        /// Zero-based development column at the start of the link.
        from_dev: usize,
        /// Zero-based development column at the end of the link.
        to_dev: usize,
    },
}

impl fmt::Display for ReservingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BootstrapFailureRateExceeded {
                failed,
                attempted,
                max_failed_fraction,
                first_failing_trial,
                first_failure_reason,
            } => write!(
                f,
                "bootstrap failed {failed}/{attempted} trials (max_failed_fraction={max_failed_fraction}); first failure at trial {first_failing_trial}: {first_failure_reason}"
            ),
            Self::DivideByZero(ctx) => write!(f, "division by zero in {ctx}"),
            Self::InvalidIterations => write!(f, "iteration count must be at least 1"),
            Self::InvalidMaturity { index, value } => write!(
                f,
                "invalid maturity or credibility weight {value} at index {index} (must be in [0, 1])"
            ),
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::InvalidProbability { value } => {
                write!(f, "invalid probability {value} (must be in [0, 1])")
            }
            Self::InvalidTail { tail } => write!(
                f,
                "invalid tail factor {tail} (must be >= 1.0 under strict monotonicity, > 0.0 otherwise)"
            ),
            Self::Negative => write!(
                f,
                "input contains negative values where non-negative required"
            ),
            Self::NonMonotoneCumulative {
                origin,
                dev,
                previous,
                value,
            } => write!(
                f,
                "non-monotone cumulative triangle at origin {origin}, dev {dev}: {value} < {previous}"
            ),
            Self::NonPositive(ctx) => write!(f, "{ctx} must be strictly positive"),
            Self::NotFinite => write!(f, "input contains NaN or infinite values"),
            Self::NotSquare => write!(f, "triangle must be square (n_origins == n_devs)"),
            Self::ShapeMismatch => write!(f, "input dimensions do not match expected shape"),
            Self::ZeroToPositiveDevelopment {
                origin,
                from_dev,
                to_dev,
            } => write!(
                f,
                "zero-to-positive development at origin {origin}, development {from_dev} to {to_dev}"
            ),
        }
    }
}

impl std::error::Error for ReservingError {}

impl From<actuarial_core::CoreError> for ReservingError {
    fn from(err: actuarial_core::CoreError) -> Self {
        match err {
            actuarial_core::CoreError::DivideByZero(ctx) => Self::DivideByZero(ctx),
            actuarial_core::CoreError::InvalidIterations => Self::InvalidIterations,
            actuarial_core::CoreError::InvalidParameter(msg) => Self::InvalidParameter(msg),
            actuarial_core::CoreError::InvalidProbability { value } => {
                Self::InvalidProbability { value }
            }
            actuarial_core::CoreError::Negative => Self::Negative,
            actuarial_core::CoreError::NonPositive(ctx) => Self::NonPositive(ctx),
            actuarial_core::CoreError::NotFinite => Self::NotFinite,
            actuarial_core::CoreError::ShapeMismatch => Self::ShapeMismatch,
            _ => Self::InvalidParameter("actuarial-core error"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cases() -> [(ReservingError, &'static str); 14] {
        [
            (
                ReservingError::BootstrapFailureRateExceeded {
                    failed: 12,
                    attempted: 5000,
                    max_failed_fraction: 0.0,
                    first_failing_trial: 7,
                    first_failure_reason: "pseudo-triangle LDF column denominator became non-positive or non-finite",
                },
                "bootstrap failed 12/5000 trials (max_failed_fraction=0); first failure at trial 7: pseudo-triangle LDF column denominator became non-positive or non-finite",
            ),
            (
                ReservingError::DivideByZero("development denominator"),
                "division by zero in development denominator",
            ),
            (
                ReservingError::InvalidIterations,
                "iteration count must be at least 1",
            ),
            (
                ReservingError::InvalidMaturity {
                    index: 2,
                    value: 1.25,
                },
                "invalid maturity or credibility weight 1.25 at index 2 (must be in [0, 1])",
            ),
            (
                ReservingError::InvalidParameter("singular matrix"),
                "invalid parameter: singular matrix",
            ),
            (
                ReservingError::InvalidProbability { value: -0.1 },
                "invalid probability -0.1 (must be in [0, 1])",
            ),
            (
                ReservingError::InvalidTail { tail: 0.95 },
                "invalid tail factor 0.95 (must be >= 1.0 under strict monotonicity, > 0.0 otherwise)",
            ),
            (
                ReservingError::Negative,
                "input contains negative values where non-negative required",
            ),
            (
                ReservingError::NonMonotoneCumulative {
                    origin: 1,
                    dev: 3,
                    previous: 1500.0,
                    value: 1400.0,
                },
                "non-monotone cumulative triangle at origin 1, dev 3: 1400 < 1500",
            ),
            (
                ReservingError::NonPositive("premium"),
                "premium must be strictly positive",
            ),
            (
                ReservingError::NotFinite,
                "input contains NaN or infinite values",
            ),
            (
                ReservingError::NotSquare,
                "triangle must be square (n_origins == n_devs)",
            ),
            (
                ReservingError::ShapeMismatch,
                "input dimensions do not match expected shape",
            ),
            (
                ReservingError::ZeroToPositiveDevelopment {
                    origin: 1,
                    from_dev: 0,
                    to_dev: 1,
                },
                "zero-to-positive development at origin 1, development 0 to 1",
            ),
        ]
    }

    #[test]
    fn display_formats_every_variant() {
        for (err, want) in sample_cases() {
            assert_eq!(err.to_string(), want);
            // Verify `std::error::Error` trait object compatibility.
            let dyn_err: &dyn std::error::Error = &err;
            assert!(dyn_err.source().is_none());
        }
    }

    #[test]
    fn variants_serialize_to_json() {
        for (err, _) in sample_cases() {
            let json = serde_json::to_string(&err).expect("error should serialize");
            assert_ne!(json, "");
        }
    }

    #[test]
    fn error_is_send_sync_static() {
        fn assert_traits<T: std::error::Error + Send + Sync + 'static>() {}
        assert_traits::<ReservingError>();
    }
}
