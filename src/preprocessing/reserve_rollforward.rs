//! Reserve roll-forward kernels.

use crate::deterministic::chain_ladder::latest_observed_by_origin_observed_counts;
use crate::error::ReservingError;
use crate::types::{ReserveResult, Triangle};
use crate::validate::validate_nonnegative_finite_vector;

/// Paired per-origin and aggregate reserve roll-forward report between two valuations.
#[derive(Debug, Clone, PartialEq)]
pub struct RollForwardReport {
    /// Origin-by-origin reserve movement decomposition.
    pub by_origin: Vec<ReserveRollForward>,
    /// Portfolio-level aggregate reserve movement.
    pub total: ReserveRollForward,
}

/// Basic reserve movement decomposition.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ReserveRollForward {
    /// Prior ultimate indication.
    pub old_ultimate: f64,
    /// Current ultimate indication.
    pub new_ultimate: f64,
    /// Prior latest observed/reported amount.
    pub old_latest: f64,
    /// Current latest observed/reported amount.
    pub new_latest: f64,
    /// Change in latest observed/reported amount.
    pub paid_or_reported_activity: f64,
    /// Change in ultimate indication.
    pub change_in_ultimate: f64,
    /// Prior reserve, `old_ultimate - old_latest`.
    pub old_reserve: f64,
    /// Current reserve, `new_ultimate - new_latest`.
    pub new_reserve: f64,
    /// Change in reserve, `new_reserve - old_reserve`.
    pub change_in_reserve: f64,
}

impl ReserveRollForward {
    /// Decompose reserve movement between a `prior` and `current` valuation
    /// using their respective [`Triangle`] latest diagonals and [`ReserveResult`] ultimates.
    ///
    /// The current valuation may contain new origin periods appended after the
    /// prior's last origin (the usual year-over-year roll); they enter with a
    /// zero opening ultimate and latest amount, so the identity
    /// `old_reserve + change_in_ultimate − activity = new_reserve` still holds
    /// per origin and in total. Fewer current origins than prior origins is a
    /// `ShapeMismatch`.
    pub fn between(
        prior_triangle: &Triangle,
        prior: &impl ReserveResult,
        current_triangle: &Triangle,
        current: &impl ReserveResult,
    ) -> Result<RollForwardReport, ReservingError> {
        let mut old_latest = vec![0.0; prior_triangle.n_origins()];
        let mut old_dev = vec![0usize; prior_triangle.n_origins()];
        latest_observed_by_origin_observed_counts(
            prior_triangle.data(),
            prior_triangle.n_origins(),
            prior_triangle.n_devs(),
            prior_triangle.observed_counts(),
            &mut old_latest,
            &mut old_dev,
        )?;

        let mut new_latest = vec![0.0; current_triangle.n_origins()];
        let mut new_dev = vec![0usize; current_triangle.n_origins()];
        latest_observed_by_origin_observed_counts(
            current_triangle.data(),
            current_triangle.n_origins(),
            current_triangle.n_devs(),
            current_triangle.observed_counts(),
            &mut new_latest,
            &mut new_dev,
        )?;

        // A later valuation normally adds new origin periods at the end. Their
        // opening position is zero (no prior ultimate, nothing reported), so
        // pad the prior vectors; fewer current origins than prior is an error.
        let n_new = current_triangle.n_origins();
        if n_new < prior_triangle.n_origins() || prior.ultimates().len() != old_latest.len() {
            return Err(ReservingError::ShapeMismatch);
        }
        let mut old_ultimate = prior.ultimates().to_vec();
        old_ultimate.resize(n_new, 0.0);
        old_latest.resize(n_new, 0.0);

        let by_origin =
            rollforward_by_origin(&old_ultimate, current.ultimates(), &old_latest, &new_latest)?;
        let total = aggregate_rollforward(&by_origin)?;
        Ok(RollForwardReport { by_origin, total })
    }
}

fn validate_scalar(value: f64) -> Result<(), ReservingError> {
    if !value.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    if value < 0.0 {
        return Err(ReservingError::Negative);
    }
    Ok(())
}

fn build_one(
    old_ultimate: f64,
    new_ultimate: f64,
    old_latest: f64,
    new_latest: f64,
) -> Result<ReserveRollForward, ReservingError> {
    let paid_or_reported_activity = new_latest - old_latest;
    let change_in_ultimate = new_ultimate - old_ultimate;
    let old_reserve = old_ultimate - old_latest;
    let new_reserve = new_ultimate - new_latest;
    let change_in_reserve = new_reserve - old_reserve;

    // The two reserves can have opposite signs even with nonnegative inputs.
    if !change_in_reserve.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    Ok(ReserveRollForward {
        old_ultimate,
        new_ultimate,
        old_latest,
        new_latest,
        paid_or_reported_activity,
        change_in_ultimate,
        old_reserve,
        new_reserve,
        change_in_reserve,
    })
}

/// Build one reserve roll-forward decomposition from scalar inputs.
pub fn rollforward(
    old_ultimate: f64,
    new_ultimate: f64,
    old_latest: f64,
    new_latest: f64,
) -> Result<ReserveRollForward, ReservingError> {
    validate_scalar(old_ultimate)?;
    validate_scalar(new_ultimate)?;
    validate_scalar(old_latest)?;
    validate_scalar(new_latest)?;
    build_one(old_ultimate, new_ultimate, old_latest, new_latest)
}

/// Build reserve roll-forwards by origin from vector inputs.
pub fn rollforward_by_origin(
    old_ultimate: &[f64],
    new_ultimate: &[f64],
    old_latest: &[f64],
    new_latest: &[f64],
) -> Result<Vec<ReserveRollForward>, ReservingError> {
    let n = old_ultimate.len();
    validate_nonnegative_finite_vector(old_ultimate, n)?;
    validate_nonnegative_finite_vector(new_ultimate, n)?;
    validate_nonnegative_finite_vector(old_latest, n)?;
    validate_nonnegative_finite_vector(new_latest, n)?;

    (0..n)
        .map(|index| {
            build_one(
                old_ultimate[index],
                new_ultimate[index],
                old_latest[index],
                new_latest[index],
            )
        })
        .collect()
}

/// Aggregate many origin-level roll-forwards into one total movement row.
pub fn aggregate_rollforward(
    rows: &[ReserveRollForward],
) -> Result<ReserveRollForward, ReservingError> {
    let mut old_ultimate = 0.0;
    let mut new_ultimate = 0.0;
    let mut old_latest = 0.0;
    let mut new_latest = 0.0;

    for row in rows {
        validate_scalar(row.old_ultimate)?;
        validate_scalar(row.new_ultimate)?;
        validate_scalar(row.old_latest)?;
        validate_scalar(row.new_latest)?;
        old_ultimate += row.old_ultimate;
        new_ultimate += row.new_ultimate;
        old_latest += row.old_latest;
        new_latest += row.new_latest;
    }
    if !old_ultimate.is_finite()
        || !new_ultimate.is_finite()
        || !old_latest.is_finite()
        || !new_latest.is_finite()
    {
        return Err(ReservingError::NotFinite);
    }

    build_one(old_ultimate, new_ultimate, old_latest, new_latest)
}
