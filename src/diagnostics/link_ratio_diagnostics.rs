//! Link-ratio diagnostics and fragility measures.
//!
//! All factor computations delegate to the shared averaging kernels used by
//! [`crate::deterministic::ldf`], so `volume_weighted` here is bit-identical to
//! [`crate::deterministic::ldf::DevelopmentFactorEngine::volume_weighted`]
//! (rows with `C_{i,j} = 0` contribute their `C_{i,j+1}` mass, exactly like
//! the engine).

use crate::deterministic::averaging::{self, LinkPair};
use crate::deterministic::ldf::LdfSelectionMethod;
use crate::error::ReservingError;
use crate::types::TriangleView;

/// Diagnostics for one development-age link ratio selection.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct LinkRatioDiagnostics {
    /// Development link start age `j` for `j -> j + 1`.
    pub dev_age: usize,
    /// Factor selected by the requested method (or the caller-selected factor).
    pub selected_factor: f64,
    /// Simple average of individual observed ratios.
    pub simple_average: f64,
    /// Volume-weighted link ratio (same definition as the LDF engine).
    pub volume_weighted: f64,
    /// Median observed ratio.
    pub median: f64,
    /// Minimum observed ratio.
    pub min: f64,
    /// Maximum observed ratio.
    pub max: f64,
    /// Sample standard deviation of observed ratios.
    pub std_dev: f64,
    /// Coefficient of variation of observed ratios.
    pub coeff_var: f64,
    /// Number of defined individual ratios (`C_{i,j} > 0`).
    pub n_obs: usize,
    /// Number of observed origin rows feeding the link (including rows with
    /// `C_{i,j} = 0`, which still enter the volume-weighted factor).
    pub n_pairs: usize,
    /// Origin with the largest non-zero leave-one-out delta versus the
    /// selected factor (`None` when no removal moves the factor).
    pub high_leverage_origin: Option<usize>,
    /// Leave-one-out selected factors, one per observed origin row in
    /// ascending origin order (length `n_pairs`).
    pub leave_one_out_factors: Vec<f64>,
}

fn method_selector(
    method: LdfSelectionMethod,
) -> Result<impl Fn(&[LinkPair]) -> f64, ReservingError> {
    let selector = move |pairs: &[LinkPair]| match method {
        LdfSelectionMethod::VolumeWeighted => averaging::volume_weighted(pairs),
        LdfSelectionMethod::SimpleAverage => averaging::simple_average(pairs),
        LdfSelectionMethod::Median => averaging::median(pairs),
        LdfSelectionMethod::ExHiLo => averaging::ex_hi_lo(pairs),
        LdfSelectionMethod::Geometric => averaging::geometric(pairs),
        LdfSelectionMethod::LastNVolumeWeighted { last_n } => {
            averaging::volume_weighted(averaging::recent(pairs, last_n))
        }
        LdfSelectionMethod::LastNSimpleAverage { last_n } => {
            averaging::simple_average(averaging::recent(pairs, last_n))
        }
        LdfSelectionMethod::Selected => f64::NAN,
    };
    if method == LdfSelectionMethod::Selected {
        return Err(ReservingError::InvalidParameter(
            "LdfSelectionMethod::Selected has no computable factor; use diagnose_link_selected / diagnose_all_selected",
        ));
    }
    Ok(selector)
}

fn diagnose_with(
    pairs: &[LinkPair],
    dev_age: usize,
    select: impl Fn(&[LinkPair]) -> f64,
) -> LinkRatioDiagnostics {
    let ratios = averaging::ratios(pairs);
    let simple_average = averaging::simple_average(pairs);
    let volume_weighted = averaging::volume_weighted(pairs);
    let median = averaging::median(pairs);
    let selected_factor = select(pairs);
    let min = ratios
        .iter()
        .copied()
        .min_by(f64::total_cmp)
        .unwrap_or(f64::NAN);
    let max = ratios
        .iter()
        .copied()
        .max_by(f64::total_cmp)
        .unwrap_or(f64::NAN);
    let std_dev = averaging::ratio_sample_std_dev(pairs, simple_average);
    let coeff_var = if simple_average.abs() > 0.0 {
        std_dev / simple_average.abs()
    } else {
        f64::NAN
    };

    let mut high_leverage_origin = None;
    let mut max_delta = 0.0;
    let mut leave_one_out_factors = Vec::with_capacity(pairs.len());
    let mut scratch = Vec::with_capacity(pairs.len());
    for (idx, removed) in pairs.iter().enumerate() {
        scratch.clear();
        scratch.extend(
            pairs
                .iter()
                .enumerate()
                .filter(|&(k, _)| k != idx)
                .map(|(_, p)| *p),
        );
        let factor = select(&scratch);
        let delta = (selected_factor - factor).abs();
        if delta.is_finite() && delta > max_delta {
            max_delta = delta;
            high_leverage_origin = Some(removed.origin);
        }
        leave_one_out_factors.push(factor);
    }

    LinkRatioDiagnostics {
        dev_age,
        selected_factor,
        simple_average,
        volume_weighted,
        median,
        min,
        max,
        std_dev,
        coeff_var,
        n_obs: ratios.len(),
        n_pairs: pairs.len(),
        high_leverage_origin,
        leave_one_out_factors,
    }
}

/// Diagnose one development-age link for a computed selection method.
///
/// Returns `InvalidParameter` for [`LdfSelectionMethod::Selected`] (it carries
/// no factor values); use [`diagnose_link_selected`] with the explicit factor.
pub fn diagnose_link(
    t: &TriangleView<'_>,
    dev_age: usize,
    method: LdfSelectionMethod,
) -> Result<LinkRatioDiagnostics, ReservingError> {
    let select = method_selector(method)?;
    Ok(diagnose_with(
        &averaging::link_pairs(t, dev_age),
        dev_age,
        select,
    ))
}

/// Diagnose one development-age link against an explicit caller-selected factor.
///
/// Leave-one-out factors equal `selected_factor` (a judgmental selection does
/// not move when one origin is removed), so `high_leverage_origin` is `None`.
pub fn diagnose_link_selected(
    t: &TriangleView<'_>,
    dev_age: usize,
    selected_factor: f64,
) -> LinkRatioDiagnostics {
    diagnose_with(&averaging::link_pairs(t, dev_age), dev_age, |_| {
        selected_factor
    })
}

/// Diagnose all development-age links for a computed selection method.
///
/// Returns `InvalidParameter` for [`LdfSelectionMethod::Selected`]; use
/// [`diagnose_all_selected`].
pub fn diagnose_all(
    t: &TriangleView<'_>,
    method: LdfSelectionMethod,
) -> Result<Vec<LinkRatioDiagnostics>, ReservingError> {
    diagnose_all_with_pairs(t, method, |j| averaging::link_pairs(t, j))
}

pub(crate) fn diagnose_all_with_pairs(
    t: &TriangleView<'_>,
    method: LdfSelectionMethod,
    pairs: impl Fn(usize) -> Vec<LinkPair>,
) -> Result<Vec<LinkRatioDiagnostics>, ReservingError> {
    let select = method_selector(method)?;
    if !t.is_well_formed() {
        return Err(ReservingError::ShapeMismatch);
    }
    Ok((0..crate::deterministic::averaging::n_links(t))
        .map(|dev_age| diagnose_with(&pairs(dev_age), dev_age, &select))
        .collect())
}

/// Diagnose all development-age links against explicit caller-selected
/// factors (`selected.len()` must equal the number of links: `n − 1` for
/// square views, `n_devs − 1` for rectangular views).
pub fn diagnose_all_selected(
    t: &TriangleView<'_>,
    selected: &[f64],
) -> Result<Vec<LinkRatioDiagnostics>, ReservingError> {
    if !t.is_well_formed() || selected.len() != crate::deterministic::averaging::n_links(t) {
        return Err(ReservingError::ShapeMismatch);
    }
    Ok(selected
        .iter()
        .enumerate()
        .map(|(dev_age, &factor)| diagnose_link_selected(t, dev_age, factor))
        .collect())
}
