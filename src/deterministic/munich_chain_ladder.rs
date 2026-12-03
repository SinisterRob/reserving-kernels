//! Munich Chain Ladder (MCL) bivariate paid/incurred reserving method.
//!
//! Implements:
//!
//! * Quarg & Mack (2004), *Munich Chain Ladder: A Reserving Method that Reduces
//!   the Gap between IBNR Projections Based on Paid Losses and IBNR Projections
//!   Based on Incurred Losses*, Blätter der DGVFM, Vol. 26, No. 4, pp. 597–630;
//!   reprinted in English in *Variance*, Vol. 2, No. 2 (2008), pp. 266–299.
//!
//! ## Overview
//!
//! Classical univariate Chain Ladder applied separately to paid (`P`) and
//! incurred (`I`) triangles often yields materially divergent ultimates when
//! case-reserve adequacy shifts across origin years. Munich Chain Ladder
//! links the two triangles by regressing standardized paid and incurred
//! development-factor residuals on prior-age `I/P` and `P/I` ratio residuals
//! through the origin (`λ^P` and `λ^I`), then projecting the lower triangles
//! jointly:
//!
//! ```text
//! P̂_{i, k+1} = P̂_{i, k} · [ f_k^P + λ^P · (σ_k^P / τ_k^P) · (Î_{i,k}/P̂_{i,k} - q_k^{-1}) ]
//! Î_{i, k+1} = Î_{i, k} · [ f_k^I + λ^I · (σ_k^I / τ_k^I) · (P̂_{i,k}/Î_{i,k} - q_k) ]
//! ```

use crate::deterministic::ldf::{mack_sigma_sq_raw_by_link, volume_weighted};
use crate::error::ReservingError;
use crate::preprocessing::triangle::latest_diagonal;
use crate::types::TriangleView;
use crate::validate::{validate_tail, validate_triangle};

/// Full bivariate Munich Chain Ladder result.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct MunichChainLadder {
    /// Traditional univariate volume-weighted paid LDFs (length `n - 1`).
    pub paid_ldfs: Vec<f64>,
    /// Traditional univariate volume-weighted incurred LDFs (length `n - 1`).
    pub incurred_ldfs: Vec<f64>,
    /// Mack conditional standard deviations `σ_k^P` for paid links (length `n - 1`).
    pub sigma_paid: Vec<f64>,
    /// Mack conditional standard deviations `σ_k^I` for incurred links (length `n - 1`).
    pub sigma_incurred: Vec<f64>,
    /// Volume-weighted `P/I` ratios `q_k = Σ P_{i,k} / Σ I_{i,k}` (length `n`).
    pub q_paid_to_incurred: Vec<f64>,
    /// Volume-weighted `I/P` ratios `q_k^{-1} = Σ I_{i,k} / Σ P_{i,k}` (length `n`).
    pub q_incurred_to_paid: Vec<f64>,
    /// Conditional standard deviations `τ_k^P` of `I/P` around `q_k^{-1}` (length `n`).
    pub tau_paid: Vec<f64>,
    /// Conditional standard deviations `τ_k^I` of `P/I` around `q_k` (length `n`).
    pub tau_incurred: Vec<f64>,
    /// Regression slope `λ^P` linking paid link residuals to prior `I/P` residuals.
    pub lambda_paid: f64,
    /// Regression slope `λ^I` linking incurred link residuals to prior `P/I` residuals.
    pub lambda_incurred: f64,
    /// Completed `n × n` paid cumulative triangle (row-major).
    pub full_paid: Vec<f64>,
    /// Completed `n × n` incurred cumulative triangle (row-major).
    pub full_incurred: Vec<f64>,
    /// Munich Chain Ladder paid ultimates by origin (including tail).
    pub paid_ultimates: Vec<f64>,
    /// Munich Chain Ladder incurred ultimates by origin (including tail).
    pub incurred_ultimates: Vec<f64>,
    /// Munich Chain Ladder paid reserves (`paid_ultimates - paid_latest`).
    pub paid_reserves: Vec<f64>,
    /// Munich Chain Ladder incurred reserves (`incurred_ultimates - incurred_latest`).
    pub incurred_reserves: Vec<f64>,
    /// Traditional univariate chain-ladder paid ultimates for gap comparison.
    pub traditional_paid_ultimates: Vec<f64>,
    /// Traditional univariate chain-ladder incurred ultimates for gap comparison.
    pub traditional_incurred_ultimates: Vec<f64>,
    /// Total Munich paid reserve.
    pub total_paid_reserve: f64,
    /// Total Munich incurred reserve.
    pub total_incurred_reserve: f64,
}

impl MunichChainLadder {
    /// Aggregate absolute gap between paid and incurred ultimates under Munich CL.
    pub fn munich_total_ultimate_gap(&self) -> f64 {
        let p: f64 = self.paid_ultimates.iter().sum();
        let i: f64 = self.incurred_ultimates.iter().sum();
        (p - i).abs()
    }

    /// Aggregate absolute gap between paid and incurred ultimates under traditional CL.
    pub fn traditional_total_ultimate_gap(&self) -> f64 {
        let p: f64 = self.traditional_paid_ultimates.iter().sum();
        let i: f64 = self.traditional_incurred_ultimates.iter().sum();
        (p - i).abs()
    }
}

/// How undefined variances (links or ratio ages with a single observation:
/// the last development link `σ_{n−2}` and the last ratio age `τ_{n−1}`) are
/// filled before projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub enum SigmaExtrapolation {
    /// Log-linear regression of `ln σ` on the development index over all
    /// defined entries. Default of chainladder-python (`MunichAdjustment`,
    /// `sigma_interpolation="log-linear"`) and R ChainLadder (`MunichChainLadder`,
    /// `est.sigmaP = est.sigmaI = "log-linear"`).
    #[default]
    LogLinear,
    /// Mack (1993) rule `σ²_{k} = min(σ⁴_{k−1}/σ²_{k−2}, σ²_{k−2}, σ²_{k−1})`
    /// (the crate's behaviour before 0.7.0).
    MackMinRule,
}

impl SigmaExtrapolation {
    fn fill(self, s: &mut [f64]) {
        let raw: Vec<Option<f64>> = s.iter().map(|&v| v.is_finite().then_some(v)).collect();
        let filled = match self {
            Self::LogLinear => crate::deterministic::ldf::extrapolate_log_linear(&raw),
            Self::MackMinRule => crate::deterministic::ldf::extrapolate_mack_min_rule(&raw),
        };
        s.copy_from_slice(&filled);
    }
}

/// Fit and project the Quarg & Mack (2004) Munich Chain Ladder model from
/// aligned cumulative paid and incurred triangles, filling undefined
/// variances by [`SigmaExtrapolation::LogLinear`] (the reference default).
///
/// Both triangles must share square `n × n` geometry (`n >= 3`) with strictly
/// positive observed cells so `P/I` and `I/P` ratios are well defined.
/// Non-monotone cumulative incurred rows (case-reserve releases) are permitted
/// natively as in Quarg & Mack (2004).
pub fn project(
    paid: &TriangleView<'_>,
    incurred: &TriangleView<'_>,
    paid_tail: f64,
    incurred_tail: f64,
) -> Result<MunichChainLadder, ReservingError> {
    project_with_sigma_extrapolation(
        paid,
        incurred,
        paid_tail,
        incurred_tail,
        SigmaExtrapolation::default(),
    )
}

/// [`project`] with an explicit [`SigmaExtrapolation`] rule for the
/// undefined development (`σ`) and ratio (`τ`) variances.
pub fn project_with_sigma_extrapolation(
    paid: &TriangleView<'_>,
    incurred: &TriangleView<'_>,
    paid_tail: f64,
    incurred_tail: f64,
    sigma_extrapolation: SigmaExtrapolation,
) -> Result<MunichChainLadder, ReservingError> {
    validate_triangle(paid)?;
    validate_triangle(incurred)?;
    validate_tail(paid_tail)?;
    validate_tail(incurred_tail)?;

    if paid.n_origins != incurred.n_origins || paid.n_devs != incurred.n_devs {
        return Err(ReservingError::ShapeMismatch);
    }
    let n = paid.n_origins;
    if n < 3 {
        return Err(ReservingError::InvalidParameter(
            "Munich Chain Ladder requires at least a 3x3 triangle",
        ));
    }

    for i in 0..n {
        for j in 0..(n - i) {
            if paid.get(i, j) <= 0.0 {
                return Err(ReservingError::DivideByZero("paid cell"));
            }
            if incurred.get(i, j) <= 0.0 {
                return Err(ReservingError::DivideByZero("incurred cell"));
            }
        }
    }

    let paid_ldfs = volume_weighted(paid);
    let incurred_ldfs = volume_weighted(incurred);
    if paid_ldfs.iter().any(|f| !f.is_finite() || *f <= 0.0)
        || incurred_ldfs.iter().any(|f| !f.is_finite() || *f <= 0.0)
    {
        return Err(ReservingError::DivideByZero("univariate LDF"));
    }

    let mut sigma_sq_paid = mack_sigma_sq_raw_by_link(paid, &paid_ldfs);
    let mut sigma_sq_incurred = mack_sigma_sq_raw_by_link(incurred, &incurred_ldfs);
    sigma_extrapolation.fill(&mut sigma_sq_paid);
    sigma_extrapolation.fill(&mut sigma_sq_incurred);
    let sigma_paid: Vec<f64> = sigma_sq_paid
        .into_iter()
        .map(|v| {
            if v.is_finite() {
                Ok(v.max(0.0).sqrt())
            } else {
                Err(ReservingError::NotFinite)
            }
        })
        .collect::<Result<_, _>>()?;
    let sigma_incurred: Vec<f64> = sigma_sq_incurred
        .into_iter()
        .map(|v| {
            if v.is_finite() {
                Ok(v.max(0.0).sqrt())
            } else {
                Err(ReservingError::NotFinite)
            }
        })
        .collect::<Result<_, _>>()?;

    // Paid-to-incurred ratios q_k and incurred-to-paid ratios q_k^{-1} = 1 / q_k,
    // plus conditional variance scales tau_k^P and tau_k^I (Quarg & Mack 2004 §4.2).
    let mut q_paid_to_incurred = vec![0.0; n];
    let mut q_incurred_to_paid = vec![0.0; n];
    let mut tau_paid_sq = vec![f64::NAN; n];
    let mut tau_incurred_sq = vec![f64::NAN; n];

    for k in 0..n {
        let mk = n - k;
        let mut sum_p = 0.0;
        let mut sum_i = 0.0;
        for i in 0..mk {
            sum_p += paid.get(i, k);
            sum_i += incurred.get(i, k);
        }
        let qk = sum_p / sum_i;
        let qk_inv = sum_i / sum_p;
        if !sum_p.is_finite() || !sum_i.is_finite() || !qk.is_finite() || !qk_inv.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        q_paid_to_incurred[k] = qk;
        q_incurred_to_paid[k] = qk_inv;

        if mk >= 2 {
            let mut acc_p = 0.0;
            let mut acc_i = 0.0;
            for i in 0..mk {
                let p = paid.get(i, k);
                let inc = incurred.get(i, k);
                acc_p += p * (inc / p - qk_inv).powi(2);
                acc_i += inc * (p / inc - qk).powi(2);
            }
            if !acc_p.is_finite() || !acc_i.is_finite() {
                return Err(ReservingError::NotFinite);
            }
            tau_paid_sq[k] = acc_p / (mk as f64 - 1.0);
            tau_incurred_sq[k] = acc_i / (mk as f64 - 1.0);
        }
    }
    sigma_extrapolation.fill(&mut tau_paid_sq);
    sigma_extrapolation.fill(&mut tau_incurred_sq);

    let tau_paid: Vec<f64> = tau_paid_sq
        .into_iter()
        .map(|v| {
            if v.is_finite() {
                Ok(v.max(0.0).sqrt())
            } else {
                Err(ReservingError::NotFinite)
            }
        })
        .collect::<Result<_, _>>()?;
    let tau_incurred: Vec<f64> = tau_incurred_sq
        .into_iter()
        .map(|v| {
            if v.is_finite() {
                Ok(v.max(0.0).sqrt())
            } else {
                Err(ReservingError::NotFinite)
            }
        })
        .collect::<Result<_, _>>()?;

    // Estimate lambda^P and lambda^I via OLS through the origin over observed
    // links with >= 2 pairs (k = 0..n-2; at k = n-2 only 1 pair exists so link residual is 0).
    let mut num_p = 0.0;
    let mut den_p = 0.0;
    let mut num_i = 0.0;
    let mut den_i = 0.0;

    for k in 0..(n - 2) {
        let nk = n - k - 1;
        let sp = sigma_paid[k];
        let si = sigma_incurred[k];
        let tp = tau_paid[k];
        let ti = tau_incurred[k];

        for i in 0..nk {
            let p_k = paid.get(i, k);
            let p_kp1 = paid.get(i, k + 1);
            let i_k = incurred.get(i, k);
            let i_kp1 = incurred.get(i, k + 1);

            if sp > 0.0 && tp > 0.0 {
                let r_p = (p_kp1 / p_k - paid_ldfs[k]) / sp * p_k.sqrt();
                let r_qinv = (i_k / p_k - q_incurred_to_paid[k]) / tp * p_k.sqrt();
                num_p += r_qinv * r_p;
                den_p += r_qinv * r_qinv;
            }
            if si > 0.0 && ti > 0.0 {
                let r_i = (i_kp1 / i_k - incurred_ldfs[k]) / si * i_k.sqrt();
                let r_q = (p_k / i_k - q_paid_to_incurred[k]) / ti * i_k.sqrt();
                num_i += r_q * r_i;
                den_i += r_q * r_q;
            }
        }
    }

    if !num_p.is_finite() || !den_p.is_finite() || !num_i.is_finite() || !den_i.is_finite() {
        return Err(ReservingError::NotFinite);
    }
    let lambda_paid = if den_p > 0.0 { num_p / den_p } else { 0.0 };
    let lambda_incurred = if den_i > 0.0 { num_i / den_i } else { 0.0 };
    if !lambda_paid.is_finite() || !lambda_incurred.is_finite() {
        return Err(ReservingError::NotFinite);
    }

    // Complete lower triangles jointly step-by-step across development columns.
    let mut full_paid = vec![0.0; n * n];
    let mut full_incurred = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..(n - i) {
            full_paid[i * n + j] = paid.get(i, j);
            full_incurred[i * n + j] = incurred.get(i, j);
        }
    }

    for k in 0..(n - 1) {
        let coeff_p = if tau_paid[k] > 0.0 {
            lambda_paid * sigma_paid[k] / tau_paid[k]
        } else {
            0.0
        };
        let coeff_i = if tau_incurred[k] > 0.0 {
            lambda_incurred * sigma_incurred[k] / tau_incurred[k]
        } else {
            0.0
        };

        for i in (n - 1 - k)..n {
            let p_prev = full_paid[i * n + k];
            let i_prev = full_incurred[i * n + k];
            if !p_prev.is_finite() || !i_prev.is_finite() || p_prev <= 0.0 || i_prev <= 0.0 {
                return Err(ReservingError::NotFinite);
            }
            let f_p_adj = paid_ldfs[k] + coeff_p * (i_prev / p_prev - q_incurred_to_paid[k]);
            let f_i_adj = incurred_ldfs[k] + coeff_i * (p_prev / i_prev - q_paid_to_incurred[k]);
            full_paid[i * n + k + 1] = p_prev * f_p_adj;
            full_incurred[i * n + k + 1] = i_prev * f_i_adj;
        }
    }

    let paid_latest = latest_diagonal(paid);
    let incurred_latest = latest_diagonal(incurred);
    let mut paid_ultimates = vec![0.0; n];
    let mut incurred_ultimates = vec![0.0; n];
    let mut paid_reserves = vec![0.0; n];
    let mut incurred_reserves = vec![0.0; n];

    for i in 0..n {
        let p_end = full_paid[i * n + (n - 1)];
        let i_end = full_incurred[i * n + (n - 1)];
        if !p_end.is_finite() || !i_end.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        if p_end < 0.0 || i_end < 0.0 {
            return Err(ReservingError::Negative);
        }
        paid_ultimates[i] = p_end * paid_tail;
        incurred_ultimates[i] = i_end * incurred_tail;
        paid_reserves[i] = paid_ultimates[i] - paid_latest[i];
        incurred_reserves[i] = incurred_ultimates[i] - incurred_latest[i];
    }

    let paid_cdfs = crate::deterministic::ldf::cdf_from_ldf(&paid_ldfs, paid_tail);
    let incurred_cdfs = crate::deterministic::ldf::cdf_from_ldf(&incurred_ldfs, incurred_tail);
    let mut traditional_paid_ultimates = vec![0.0; n];
    let mut traditional_incurred_ultimates = vec![0.0; n];
    for i in 0..n {
        let d = n - 1 - i;
        traditional_paid_ultimates[i] = paid_latest[i] * paid_cdfs[d];
        traditional_incurred_ultimates[i] = incurred_latest[i] * incurred_cdfs[d];
    }

    let total_paid_reserve: f64 = paid_reserves.iter().sum();
    let total_incurred_reserve: f64 = incurred_reserves.iter().sum();
    if !total_paid_reserve.is_finite()
        || !total_incurred_reserve.is_finite()
        || paid_ultimates.iter().any(|v| !v.is_finite())
        || incurred_ultimates.iter().any(|v| !v.is_finite())
        || traditional_paid_ultimates.iter().any(|v| !v.is_finite())
        || traditional_incurred_ultimates
            .iter()
            .any(|v| !v.is_finite())
    {
        return Err(ReservingError::NotFinite);
    }

    Ok(MunichChainLadder {
        paid_ldfs,
        incurred_ldfs,
        sigma_paid,
        sigma_incurred,
        q_paid_to_incurred,
        q_incurred_to_paid,
        tau_paid,
        tau_incurred,
        lambda_paid,
        lambda_incurred,
        full_paid,
        full_incurred,
        paid_ultimates,
        incurred_ultimates,
        paid_reserves,
        incurred_reserves,
        traditional_paid_ultimates,
        traditional_incurred_ultimates,
        total_paid_reserve,
        total_incurred_reserve,
    })
}
