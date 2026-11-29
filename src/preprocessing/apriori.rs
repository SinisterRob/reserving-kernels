//! Shared a priori expected-ultimate builders for BF-style methods.

use crate::error::ReservingError;
use crate::validate::{validate_nonnegative_finite_slice, validate_nonnegative_finite_vector};

/// Self-contained a priori expected-ultimate specification for BF and Benktander methods.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum APriori<'a> {
    /// Expected ultimate loss supplied directly by origin.
    Ultimates(&'a [f64]),
    /// Earned premium by origin multiplied by a single scalar ELR.
    ScalarElr {
        /// Earned premium by origin.
        premium: &'a [f64],
        /// Constant expected loss ratio applied to every origin.
        elr: f64,
    },
    /// Earned premium by origin multiplied by an origin-specific ELR vector.
    ElrByOrigin {
        /// Earned premium by origin.
        premium: &'a [f64],
        /// Expected loss ratio by origin.
        elr: &'a [f64],
    },
    /// Exposure vector multiplied by a scalar pure premium.
    PurePremium {
        /// Exposure units by origin.
        exposures: &'a [f64],
        /// Scalar pure premium per exposure unit.
        pure_premium: f64,
    },
    /// Exposure × frequency × severity by origin.
    FrequencySeverity {
        /// Exposure units by origin.
        exposures: &'a [f64],
        /// Expected claim frequency by origin.
        frequency: &'a [f64],
        /// Expected claim severity by origin.
        severity: &'a [f64],
    },
}

impl APriori<'_> {
    /// Validate and resolve this a priori specification into an expected-ultimate vector of length `n_origins`.
    pub fn resolve(self, n_origins: usize) -> Result<Vec<f64>, ReservingError> {
        match self {
            Self::Ultimates(ultimates) => {
                validate_nonnegative_finite_vector(ultimates, n_origins)?;
                Ok(ultimates.to_vec())
            }
            Self::ScalarElr { premium, elr } => {
                validate_nonnegative_finite_vector(premium, n_origins)?;
                validate_scalar_nonnegative(elr)?;
                Ok(premium.iter().map(|&p| p * elr).collect())
            }
            Self::ElrByOrigin { premium, elr } => multiply_two(premium, elr, n_origins),
            Self::PurePremium {
                exposures,
                pure_premium,
            } => {
                validate_nonnegative_finite_vector(exposures, n_origins)?;
                validate_scalar_nonnegative(pure_premium)?;
                Ok(exposures.iter().map(|&e| e * pure_premium).collect())
            }
            Self::FrequencySeverity {
                exposures,
                frequency,
                severity,
            } => multiply_three(exposures, frequency, severity, n_origins),
        }
    }
}

/// Provenance for a built a priori vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AprioriSource {
    /// One ELR applied to all origins.
    ScalarElr,
    /// ELR supplied by origin.
    ByOriginElr,
    /// Expected ultimate supplied directly.
    ExpectedUltimate,
    /// Pure premium multiplied by exposures.
    PurePremium,
    /// Exposure × frequency × severity by origin.
    FrequencySeverity,
}

/// Borrowed a priori input forms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AprioriInput<'a> {
    /// Same expected loss ratio for every origin.
    ScalarElr(f64),
    /// Expected loss ratio by origin.
    ByOriginElr(&'a [f64]),
    /// Expected ultimate by origin.
    ExpectedUltimate(&'a [f64]),
    /// Exposure vector with one scalar pure premium.
    PurePremium {
        /// Exposure by origin.
        exposures: &'a [f64],
        /// Pure premium assumption.
        pure_premium: f64,
    },
    /// Exposure × frequency × severity by origin.
    FrequencySeverity {
        /// Exposure by origin.
        exposures: &'a [f64],
        /// Frequency by origin.
        frequency: &'a [f64],
        /// Severity by origin.
        severity: &'a [f64],
    },
}

/// Built expected-ultimate vector plus provenance.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AprioriVector {
    /// Expected ultimate loss by origin.
    pub expected_ultimate: Vec<f64>,
    /// Source type used to build it.
    pub source: AprioriSource,
}

fn validate_scalar_nonnegative(value: f64) -> Result<(), ReservingError> {
    if !value.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    if value < 0.0 {
        return Err(ReservingError::Negative);
    }
    Ok(())
}

fn multiply_two(a: &[f64], b: &[f64], expected_len: usize) -> Result<Vec<f64>, ReservingError> {
    validate_nonnegative_finite_vector(a, expected_len)?;
    validate_nonnegative_finite_vector(b, expected_len)?;
    Ok(a.iter().zip(b.iter()).map(|(x, y)| x * y).collect())
}

fn multiply_three(
    a: &[f64],
    b: &[f64],
    c: &[f64],
    expected_len: usize,
) -> Result<Vec<f64>, ReservingError> {
    validate_nonnegative_finite_vector(a, expected_len)?;
    validate_nonnegative_finite_vector(b, expected_len)?;
    validate_nonnegative_finite_vector(c, expected_len)?;
    Ok(a.iter()
        .zip(b.iter())
        .zip(c.iter())
        .map(|((x, y), z)| x * y * z)
        .collect())
}

/// Build an expected-ultimate vector from one of the supported a priori forms.
pub fn build_apriori(
    premium_or_exposure: &[f64],
    input: AprioriInput<'_>,
) -> Result<AprioriVector, ReservingError> {
    let n = premium_or_exposure.len();
    validate_nonnegative_finite_vector(premium_or_exposure, n)?;

    let (expected_ultimate, source) = match input {
        AprioriInput::ScalarElr(elr) => {
            validate_scalar_nonnegative(elr)?;
            (
                premium_or_exposure
                    .iter()
                    .map(|value| value * elr)
                    .collect(),
                AprioriSource::ScalarElr,
            )
        }
        AprioriInput::ByOriginElr(elr) => (
            multiply_two(premium_or_exposure, elr, n)?,
            AprioriSource::ByOriginElr,
        ),
        AprioriInput::ExpectedUltimate(expected) => {
            validate_nonnegative_finite_vector(expected, n)?;
            (expected.to_vec(), AprioriSource::ExpectedUltimate)
        }
        AprioriInput::PurePremium {
            exposures,
            pure_premium,
        } => {
            validate_scalar_nonnegative(pure_premium)?;
            validate_nonnegative_finite_vector(exposures, n)?;
            (
                exposures.iter().map(|value| value * pure_premium).collect(),
                AprioriSource::PurePremium,
            )
        }
        AprioriInput::FrequencySeverity {
            exposures,
            frequency,
            severity,
        } => (
            multiply_three(exposures, frequency, severity, n)?,
            AprioriSource::FrequencySeverity,
        ),
    };

    validate_nonnegative_finite_slice(&expected_ultimate)?;
    Ok(AprioriVector {
        expected_ultimate,
        source,
    })
}
