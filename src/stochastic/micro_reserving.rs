//! Antonio & Plat (2014) micro-level individual-claim stochastic reserving.
//!
//! Implements:
//!
//! * K. Antonio & R. Plat (2014), *Micro-Level Stochastic Loss Reserving for
//!   General Insurance*, Scandinavian Actuarial Journal, Vol. 2014, No. 7,
//!   pp. 649–669.
//!
//! Models individual claim life-cycles directly rather than aggregating into
//! run-off triangles:
//!
//! 1. **Occurrence process**: piecewise-constant Non-Homogeneous Poisson
//!    Process (NHPP) with intensity $\lambda_k$ over accident period $k$,
//!    estimated with exact right-truncation correction
//!    $\hat{\lambda}_k = N_k^{\text{obs}} / \int_{t_k}^{t_{k+1}} F_R(\tau - t)\,dt$.
//! 2. **Reporting delay**: exponential ($F_R(r) = 1 - e^{-\rho r}$) delay from
//!    occurrence to reporting, estimated via right-truncated maximum likelihood.
//! 3. **Multi-state development & settlement hazard**: open claims evolve in
//!    continuous time under competing Poisson hazards:
//!    * Interim payment hazard $h_{\text{pay}}$ with lognormal severity $(\mu_{\text{pay}}, \sigma_{\text{pay}})$,
//!    * Settlement (closure) hazard $h_{\text{settle}}$ with probability $p_{\text{close}}$
//!      of a final settlement payment with lognormal severity $(\mu_{\text{close}}, \sigma_{\text{close}})$.
//! 4. **RBNS + IBNR Monte Carlo simulation**: deterministic simulation of
//!    open RBNS claims to settlement and thinned-NHPP IBNR claims from
//!    occurrence through reporting to settlement.

use crate::error::ReservingError;
use crate::stochastic::bootstrap_odp::{DeterministicRng, MAX_BOOTSTRAP_ITERATIONS};

/// A single payment transaction on an individual claim.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ClaimPayment {
    /// Calendar time of the payment ($t \ge \text{report\_time}$).
    pub time: f64,
    /// Payment amount ($> 0$).
    pub amount: f64,
}

/// Individual claim record observed as of the valuation date.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ClaimRecord {
    /// Unique claim identifier.
    pub claim_id: u64,
    /// Calendar time of loss occurrence ($0 \le t_{\text{occ}} \le \tau$).
    pub occurrence_time: f64,
    /// Calendar time of claim reporting ($t_{\text{rep}} \ge t_{\text{occ}}$).
    pub report_time: f64,
    /// Settlement/closure calendar time if settled on or before $\tau$; `None` if open (RBNS).
    pub settlement_time: Option<f64>,
    /// Historical payments made on or before $\tau$.
    pub payments: Vec<ClaimPayment>,
}

/// Parametric Antonio & Plat (2014) micro-level reserving model.
#[derive(serde::Deserialize)]
struct MicroReservingModelRepr {
    occurrence_intensities: Vec<f64>,
    reporting_delay_rate: f64,
    interim_payment_hazard: f64,
    settlement_hazard: f64,
    interim_severity_mu: f64,
    interim_severity_sigma: f64,
    settlement_payment_prob: f64,
    settlement_severity_mu: f64,
    settlement_severity_sigma: f64,
}

/// Parametric claim-level micro-reserving model (Antonio & Plat 2014).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "MicroReservingModelRepr")]
pub struct MicroReservingModel {
    /// Piecewise-constant NHPP occurrence intensities $\lambda_k$ per unit period, length `n_periods`.
    pub occurrence_intensities: Vec<f64>,
    /// Exponential reporting-delay rate $\rho > 0$ (mean reporting delay $= 1 / \rho$).
    pub reporting_delay_rate: f64,
    /// Interim payment hazard rate $h_{\text{pay}} \ge 0$ per unit time while open.
    pub interim_payment_hazard: f64,
    /// Settlement (closure) hazard rate $h_{\text{settle}} > 0$ per unit time while open.
    pub settlement_hazard: f64,
    /// Lognormal $\mu$ parameter for interim payments.
    pub interim_severity_mu: f64,
    /// Lognormal $\sigma \ge 0$ parameter for interim payments.
    pub interim_severity_sigma: f64,
    /// Probability $p_{\text{close}} \in [0, 1]$ of a final payment upon settlement.
    pub settlement_payment_prob: f64,
    /// Lognormal $\mu$ parameter for settlement payments.
    pub settlement_severity_mu: f64,
    /// Lognormal $\sigma \ge 0$ parameter for settlement payments.
    pub settlement_severity_sigma: f64,
}

impl TryFrom<MicroReservingModelRepr> for MicroReservingModel {
    type Error = ReservingError;

    fn try_from(r: MicroReservingModelRepr) -> Result<Self, Self::Error> {
        let model = Self {
            occurrence_intensities: r.occurrence_intensities,
            reporting_delay_rate: r.reporting_delay_rate,
            interim_payment_hazard: r.interim_payment_hazard,
            settlement_hazard: r.settlement_hazard,
            interim_severity_mu: r.interim_severity_mu,
            interim_severity_sigma: r.interim_severity_sigma,
            settlement_payment_prob: r.settlement_payment_prob,
            settlement_severity_mu: r.settlement_severity_mu,
            settlement_severity_sigma: r.settlement_severity_sigma,
        };
        model.validate()?;
        Ok(model)
    }
}

impl MicroReservingModel {
    /// Validate all model parameters.
    pub fn validate(&self) -> Result<(), ReservingError> {
        if self.occurrence_intensities.is_empty() {
            return Err(ReservingError::InvalidParameter(
                "occurrence_intensities must not be empty",
            ));
        }
        for &lam in &self.occurrence_intensities {
            if !lam.is_finite() || lam < 0.0 {
                return Err(ReservingError::InvalidParameter(
                    "occurrence intensities must be finite and non-negative",
                ));
            }
        }
        if !self.reporting_delay_rate.is_finite() || self.reporting_delay_rate <= 0.0 {
            return Err(ReservingError::InvalidParameter(
                "reporting_delay_rate must be finite and positive",
            ));
        }
        if !self.interim_payment_hazard.is_finite() || self.interim_payment_hazard < 0.0 {
            return Err(ReservingError::InvalidParameter(
                "interim_payment_hazard must be finite and non-negative",
            ));
        }
        if !self.settlement_hazard.is_finite() || self.settlement_hazard <= 0.0 {
            return Err(ReservingError::InvalidParameter(
                "settlement_hazard must be finite and positive",
            ));
        }
        if !self.interim_severity_mu.is_finite()
            || !self.interim_severity_sigma.is_finite()
            || self.interim_severity_sigma < 0.0
            || !self.settlement_severity_mu.is_finite()
            || !self.settlement_severity_sigma.is_finite()
            || self.settlement_severity_sigma < 0.0
            || !self.settlement_payment_prob.is_finite()
            || self.settlement_payment_prob < 0.0
            || self.settlement_payment_prob > 1.0
        {
            return Err(ReservingError::InvalidParameter(
                "invalid severity or settlement payment probability parameter",
            ));
        }
        Ok(())
    }

    /// Exact theoretical expected total cost per claim from reporting to settlement.
    pub fn expected_claim_severity(&self) -> f64 {
        if self.validate().is_err() {
            return f64::NAN;
        }
        let mean_open_duration = 1.0 / self.settlement_hazard;
        let expected_interim_count = self.interim_payment_hazard * mean_open_duration;
        let mean_interim =
            (self.interim_severity_mu + 0.5 * self.interim_severity_sigma.powi(2)).exp();
        let mean_close =
            (self.settlement_severity_mu + 0.5 * self.settlement_severity_sigma.powi(2)).exp();
        expected_interim_count * mean_interim + self.settlement_payment_prob * mean_close
    }

    /// Exact theoretical expected unreported IBNR claim count over `[0, tau]`
    /// assuming unit-length periods `0..n_periods` and `tau = n_periods as f64`.
    pub fn expected_ibnr_count(&self, valuation_time: f64) -> f64 {
        if self.validate().is_err() || !valuation_time.is_finite() {
            return f64::NAN;
        }
        let rho = self.reporting_delay_rate;
        let mut total = 0.0;
        for (k, &lam) in self.occurrence_intensities.iter().enumerate() {
            let a = k as f64;
            let b = ((k + 1) as f64).min(valuation_time);
            if b <= a {
                continue;
            }
            // Integral_{a}^{b} exp(-rho * (tau - t)) dt = (exp(-rho*(tau-b)) - exp(-rho*(tau-a))) / rho
            let integral =
                ((-rho * (valuation_time - b)).exp() - (-rho * (valuation_time - a)).exp()) / rho;
            total += lam * integral;
        }
        total
    }
}

/// Summary statistics of a micro-level stochastic reserve simulation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct MicroReservingResult {
    /// Number of Monte Carlo scenarios simulated.
    pub n_simulations: usize,
    /// Number of open RBNS claims at valuation date.
    pub n_open_claims: usize,
    /// Mean simulated IBNR claim count.
    pub mean_ibnr_count: f64,
    /// Mean RBNS reserve.
    pub mean_rbns: f64,
    /// Mean IBNR reserve.
    pub mean_ibnr: f64,
    /// Mean total reserve (`mean_rbns + mean_ibnr`).
    pub mean_total: f64,
    /// Standard deviation of RBNS reserve.
    pub sd_rbns: f64,
    /// Standard deviation of IBNR reserve.
    pub sd_ibnr: f64,
    /// Standard deviation of total reserve.
    pub sd_total: f64,
    /// 50th, 75th, 90th, 95th, and 99th percentiles of total reserve.
    pub total_quantiles: [f64; 5],
    /// Simulated total reserve draws (length `n_simulations`).
    pub total_draws: Vec<f64>,
}

impl std::fmt::Display for MicroReservingResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "MicroReserving(rbns={:.2}, ibnr={:.2}, total={:.2}, sd={:.2})",
            self.mean_rbns, self.mean_ibnr, self.mean_total, self.sd_total
        )
    }
}

/// Newton iteration cap for the reporting-delay rate.
const RHO_MAX_ITER: usize = 100;
/// Lower bound on the reporting-delay rate during the Newton iteration.
const RHO_MIN: f64 = 1e-6;
/// Largest admissible expected number of interim payments per open claim
/// (`h_pay / h_settle`): the simulators draw payments one at a time, so a
/// larger ratio would make a single claim take unbounded time.
pub const MAX_EXPECTED_INTERIM_PAYMENTS: f64 = 1.0e6;

/// Validate that every claim record has finite timestamps.
fn validate_claim_timestamps(claims: &[ClaimRecord]) -> Result<(), ReservingError> {
    for c in claims {
        if !c.occurrence_time.is_finite() || !c.report_time.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        if let Some(ts) = c.settlement_time
            && !ts.is_finite()
        {
            return Err(ReservingError::NotFinite);
        }
    }
    Ok(())
}

/// Fit an Antonio & Plat (2014) [`MicroReservingModel`] from an observed
/// individual-claim event log up to `valuation_time` across `n_periods` unit
/// accident periods `[0, 1), ..., [n_periods - 1, n_periods)`.
///
/// Returns [`ReservingError::InvalidParameter`] if the right-truncated
/// reporting-delay MLE does not converge to an interior maximum.
pub fn fit_from_claims(
    claims: &[ClaimRecord],
    valuation_time: f64,
    n_periods: usize,
) -> Result<MicroReservingModel, ReservingError> {
    if claims.is_empty() || n_periods == 0 || !valuation_time.is_finite() || valuation_time <= 0.0 {
        return Err(ReservingError::InvalidParameter(
            "non-empty claims, positive valuation_time, and n_periods >= 1 required",
        ));
    }
    validate_claim_timestamps(claims)?;

    // 1. Right-truncated MLE for exponential reporting-delay rate rho.
    // Log-likelihood: sum_i [ ln(rho) - rho * r_i - ln(1 - exp(-rho * T_i)) ], T_i = tau - t_occ_i.
    let mut delays = Vec::new();
    let mut truncs = Vec::new();
    for c in claims {
        if c.report_time <= valuation_time && c.report_time >= c.occurrence_time {
            let t_cap = valuation_time - c.occurrence_time;
            if t_cap > 1e-9 {
                delays.push(c.report_time - c.occurrence_time);
                truncs.push(t_cap);
            }
        }
    }
    if delays.is_empty() {
        return Err(ReservingError::InvalidParameter(
            "no valid reported claims before valuation_time",
        ));
    }
    let mean_delay = delays.iter().sum::<f64>() / delays.len() as f64;
    let mut rho = if mean_delay > 1e-9 {
        1.0 / mean_delay
    } else {
        10.0
    };
    // Damped Newton-Raphson for right-truncated exponential MLE. The
    // log-likelihood is strictly concave in rho (ln rho − ln(1 − e^{−rho T}) is
    // minus the log of a Laplace transform), so Newton converges whenever an
    // interior maximum exists; anything else is reported as an error rather
    // than silently returning the last iterate.
    let mut rho_converged = false;
    for _ in 0..RHO_MAX_ITER {
        let mut grad = 0.0;
        let mut hess = 0.0;
        for (&r, &cap) in delays.iter().zip(truncs.iter()) {
            let x = (rho * cap).min(500.0);
            let ex = (-x).exp();
            let one_minus_ex = (-(-x).exp_m1()).max(1e-15);
            grad += 1.0 / rho - r - (cap * ex) / one_minus_ex;
            hess += -1.0 / (rho * rho) + (cap * cap * ex) / (one_minus_ex * one_minus_ex);
        }
        if !grad.is_finite() || !hess.is_finite() || hess >= -1e-15 {
            break;
        }
        let step = (grad / hess).clamp(-0.5 * rho, 0.5 * rho);
        let next = (rho - step).max(RHO_MIN);
        if next <= RHO_MIN && grad < 0.0 {
            // The score still points below the floor: no interior MLE (the
            // delays look uniform on their truncation windows).
            break;
        }
        rho = next;
        if step.abs() < 1e-10 * rho {
            rho_converged = true;
            break;
        }
    }
    if !rho_converged || !rho.is_finite() {
        return Err(ReservingError::InvalidParameter(
            "reporting-delay MLE did not converge (no interior maximum or iteration cap reached)",
        ));
    }

    // 2. Truncation-corrected NHPP occurrence intensities per period k.
    let mut period_counts = vec![0.0; n_periods];
    for c in claims {
        if c.report_time <= valuation_time && c.occurrence_time >= 0.0 {
            let k = (c.occurrence_time.floor() as usize).min(n_periods - 1);
            period_counts[k] += 1.0;
        }
    }
    let mut occurrence_intensities = vec![0.0; n_periods];
    for k in 0..n_periods {
        let a = k as f64;
        let b = ((k + 1) as f64).min(valuation_time);
        if b <= a {
            continue;
        }
        // Observed fraction integral: int_a^b (1 - exp(-rho * (tau - t))) dt
        let unreported_int =
            ((-rho * (valuation_time - b)).exp() - (-rho * (valuation_time - a)).exp()) / rho;
        let obs_exposure = ((b - a) - unreported_int).max(1e-9);
        occurrence_intensities[k] = period_counts[k] / obs_exposure;
    }

    // 3. Multi-state settlement and interim payment hazards & lognormal severities.
    let mut total_exposure_open = 0.0;
    let mut n_settled = 0usize;
    let mut n_settled_with_pay = 0usize;
    let mut interim_logs = Vec::new();
    let mut close_logs = Vec::new();

    for c in claims {
        if c.report_time > valuation_time {
            continue;
        }
        let end_time = match c.settlement_time {
            Some(ts) if ts <= valuation_time => {
                n_settled += 1;
                ts
            }
            _ => valuation_time,
        };
        total_exposure_open += (end_time - c.report_time).max(0.0);

        let settled_at = c.settlement_time.filter(|&ts| ts <= valuation_time);
        let mut had_close_pay = false;
        for p in &c.payments {
            if p.time > valuation_time || !p.amount.is_finite() || p.amount <= 0.0 {
                continue;
            }
            if let Some(ts) = settled_at
                && (p.time - ts).abs() <= 1e-6
            {
                close_logs.push(p.amount.ln());
                had_close_pay = true;
                continue;
            }
            interim_logs.push(p.amount.ln());
        }
        if had_close_pay {
            n_settled_with_pay += 1;
        }
    }

    if total_exposure_open <= 0.0 || n_settled == 0 {
        return Err(ReservingError::InvalidParameter(
            "insufficient settled claim exposure to estimate settlement hazard",
        ));
    }
    let settlement_hazard = n_settled as f64 / total_exposure_open;
    let interim_payment_hazard = interim_logs.len() as f64 / total_exposure_open;
    let settlement_payment_prob = n_settled_with_pay as f64 / n_settled as f64;

    let (interim_severity_mu, interim_severity_sigma) = fit_lognormal(&interim_logs);
    let (settlement_severity_mu, settlement_severity_sigma) = fit_lognormal(&close_logs);

    let model = MicroReservingModel {
        occurrence_intensities,
        reporting_delay_rate: rho,
        interim_payment_hazard,
        settlement_hazard,
        interim_severity_mu,
        interim_severity_sigma,
        settlement_payment_prob,
        settlement_severity_mu,
        settlement_severity_sigma,
    };
    model.validate()?;
    Ok(model)
}

fn fit_lognormal(log_amounts: &[f64]) -> (f64, f64) {
    if log_amounts.is_empty() {
        return (0.0, 0.0);
    }
    let m = log_amounts.len() as f64;
    let mu = log_amounts.iter().sum::<f64>() / m;
    if log_amounts.len() < 2 {
        return (mu, 0.0);
    }
    let var = log_amounts.iter().map(|&v| (v - mu).powi(2)).sum::<f64>() / (m - 1.0);
    (mu, var.max(0.0).sqrt())
}

#[inline]
fn simulate_single_open_claim(
    model: &MicroReservingModel,
    p_interim: f64,
    rng: &mut DeterministicRng,
) -> f64 {
    let mut paid = 0.0;
    // Competing exponential hazards: geometrically distributed number of interim
    // payments before settlement (memoryless property).
    loop {
        if rng.next_open01() < p_interim {
            let z = rng.next_standard_normal();
            paid += (model.interim_severity_mu + model.interim_severity_sigma * z).exp();
        } else {
            if model.settlement_payment_prob > 0.0
                && rng.next_open01() < model.settlement_payment_prob
            {
                let z = rng.next_standard_normal();
                paid += (model.settlement_severity_mu + model.settlement_severity_sigma * z).exp();
            }
            break;
        }
    }
    paid
}

/// Simulate RBNS and IBNR reserve distributions from a fitted [`MicroReservingModel`]
/// and the observed claim log as of `valuation_time`.
///
/// Returns [`ReservingError::InvalidParameter`] when
/// `interim_payment_hazard / settlement_hazard` exceeds
/// [`MAX_EXPECTED_INTERIM_PAYMENTS`] (each simulated claim would need that many
/// draws on average).
pub fn simulate_reserves(
    claims: &[ClaimRecord],
    model: &MicroReservingModel,
    valuation_time: f64,
    n_simulations: usize,
    seed: u64,
) -> Result<MicroReservingResult, ReservingError> {
    model.validate()?;
    validate_claim_timestamps(claims)?;
    if n_simulations == 0 || n_simulations > MAX_BOOTSTRAP_ITERATIONS {
        return Err(ReservingError::InvalidIterations);
    }
    if !valuation_time.is_finite() || valuation_time <= 0.0 {
        return Err(ReservingError::InvalidParameter(
            "valuation_time must be finite and > 0",
        ));
    }

    let n_open_claims = claims
        .iter()
        .filter(|c| {
            c.report_time <= valuation_time
                && match c.settlement_time {
                    Some(ts) => ts > valuation_time,
                    None => true,
                }
        })
        .count();

    let expected_ibnr = model.expected_ibnr_count(valuation_time);
    if !expected_ibnr.is_finite() || expected_ibnr > 1.0e9 {
        return Err(ReservingError::NotFinite);
    }
    let p_interim = interim_probability(model)?;
    let mut rng = DeterministicRng::from_seed(seed);

    let mut total_draws = Vec::with_capacity(n_simulations);
    let mut ibnr_count_sum = 0.0;
    let mut w_rbns = OnlineMoments::default();
    let mut w_ibnr = OnlineMoments::default();
    let mut w_total = OnlineMoments::default();

    for _ in 0..n_simulations {
        let mut rbns = 0.0;
        for _ in 0..n_open_claims {
            rbns += simulate_single_open_claim(model, p_interim, &mut rng);
        }

        let n_ibnr = rng.sample_poisson(expected_ibnr).round() as usize;
        ibnr_count_sum += n_ibnr as f64;
        let mut ibnr = 0.0;
        for _ in 0..n_ibnr {
            ibnr += simulate_single_open_claim(model, p_interim, &mut rng);
        }

        let tot = rbns + ibnr;
        if !rbns.is_finite() || !ibnr.is_finite() || !tot.is_finite() {
            return Err(ReservingError::NotFinite);
        }
        w_rbns.push(rbns);
        w_ibnr.push(ibnr);
        w_total.push(tot);
        total_draws.push(tot);
    }

    let (mean_rbns, sd_rbns) = w_rbns.finish();
    let (mean_ibnr, sd_ibnr) = w_ibnr.finish();
    let (mean_total, sd_total) = w_total.finish();
    if !mean_rbns.is_finite()
        || !sd_rbns.is_finite()
        || !mean_ibnr.is_finite()
        || !sd_ibnr.is_finite()
        || !mean_total.is_finite()
        || !sd_total.is_finite()
    {
        return Err(ReservingError::NotFinite);
    }

    // Cascading single-clone selection for [50%, 75%, 90%, 95%, 99%] quantiles (O(N)).
    let total_quantiles = five_quantiles(&total_draws);

    Ok(MicroReservingResult {
        n_simulations,
        n_open_claims,
        mean_ibnr_count: ibnr_count_sum / n_simulations as f64,
        mean_rbns,
        mean_ibnr,
        mean_total,
        sd_rbns,
        sd_ibnr,
        sd_total,
        total_quantiles,
        total_draws,
    })
}

/// Generate a synthetic individual-claim event log from a known [`MicroReservingModel`]
/// up to `valuation_time` (for validation, backtesting, and benchmark tests).
///
/// Returns `(observed_claims, true_unpaid_rbns, true_unpaid_ibnr)`.
pub fn simulate_synthetic_portfolio(
    model: &MicroReservingModel,
    valuation_time: f64,
    seed: u64,
) -> Result<(Vec<ClaimRecord>, f64, f64), ReservingError> {
    model.validate()?;
    if !valuation_time.is_finite() || valuation_time <= 0.0 {
        return Err(ReservingError::NonPositive("valuation_time"));
    }
    let mut rng = DeterministicRng::from_seed(seed);
    let mut observed = Vec::new();
    let mut true_rbns = 0.0;
    let mut true_ibnr = 0.0;
    let mut next_id = 1u64;

    let total_rate = model.interim_payment_hazard + model.settlement_hazard;
    let p_interim = interim_probability(model)?;

    for (k, &lam) in model.occurrence_intensities.iter().enumerate() {
        let a = k as f64;
        let b = ((k + 1) as f64).min(valuation_time);
        if b <= a {
            continue;
        }
        let expected_occ = lam * (b - a);
        if !expected_occ.is_finite() || expected_occ > 1.0e9 {
            return Err(ReservingError::NotFinite);
        }
        let n_occ = rng.sample_poisson(expected_occ).round() as usize;
        for _ in 0..n_occ {
            let t_occ = a + (b - a) * rng.next_open01();
            let rep_delay = -rng.next_open01().ln() / model.reporting_delay_rate;
            let t_rep = t_occ + rep_delay;

            let mut cur_t = t_rep;
            let mut obs_payments = Vec::new();
            let mut future_paid = 0.0;
            let t_settle;

            loop {
                let dt = -rng.next_open01().ln() / total_rate;
                cur_t += dt;
                if rng.next_open01() < p_interim {
                    let amt = (model.interim_severity_mu
                        + model.interim_severity_sigma * rng.next_standard_normal())
                    .exp();
                    if cur_t <= valuation_time {
                        obs_payments.push(ClaimPayment {
                            time: cur_t,
                            amount: amt,
                        });
                    } else {
                        future_paid += amt;
                    }
                } else {
                    if model.settlement_payment_prob > 0.0
                        && rng.next_open01() < model.settlement_payment_prob
                    {
                        let amt = (model.settlement_severity_mu
                            + model.settlement_severity_sigma * rng.next_standard_normal())
                        .exp();
                        if cur_t <= valuation_time {
                            obs_payments.push(ClaimPayment {
                                time: cur_t,
                                amount: amt,
                            });
                        } else {
                            future_paid += amt;
                        }
                    }
                    t_settle = cur_t;
                    break;
                }
            }

            if t_rep <= valuation_time {
                let settlement_time = if t_settle <= valuation_time {
                    Some(t_settle)
                } else {
                    true_rbns += future_paid;
                    None
                };
                observed.push(ClaimRecord {
                    claim_id: next_id,
                    occurrence_time: t_occ,
                    report_time: t_rep,
                    settlement_time,
                    payments: obs_payments,
                });
                next_id += 1;
            } else {
                true_ibnr += future_paid;
            }
        }
    }

    Ok((observed, true_rbns, true_ibnr))
}

/// Probability that the next event on an open claim is an interim payment,
/// rejecting hazard ratios whose geometric payment count would make the
/// one-payment-at-a-time simulation effectively unbounded.
fn interim_probability(model: &MicroReservingModel) -> Result<f64, ReservingError> {
    let ratio = model.interim_payment_hazard / model.settlement_hazard;
    let p_interim =
        model.interim_payment_hazard / (model.interim_payment_hazard + model.settlement_hazard);
    if !(ratio <= MAX_EXPECTED_INTERIM_PAYMENTS) || !(p_interim < 1.0) {
        return Err(ReservingError::InvalidParameter(
            "interim_payment_hazard / settlement_hazard ratio is too large to simulate",
        ));
    }
    Ok(p_interim)
}

#[derive(Default)]
struct OnlineMoments {
    n: usize,
    mean: f64,
    m2: f64,
}

impl OnlineMoments {
    #[inline]
    fn push(&mut self, x: f64) {
        self.n += 1;
        let delta = x - self.mean;
        self.mean += delta / self.n as f64;
        self.m2 += delta * (x - self.mean);
    }

    fn finish(&self) -> (f64, f64) {
        if self.n < 2 {
            return (self.mean, 0.0);
        }
        (self.mean, (self.m2 / (self.n - 1) as f64).max(0.0).sqrt())
    }
}

fn five_quantiles(xs: &[f64]) -> [f64; 5] {
    const PROBS: [f64; 5] = [0.50, 0.75, 0.90, 0.95, 0.99];
    let n = xs.len();
    if n == 0 {
        return [0.0; 5];
    }
    if n == 1 {
        return [xs[0]; 5];
    }
    let mut buf = xs.to_vec();
    let mut out = [0.0; 5];
    let mut start = 0usize;
    let last = (n - 1) as f64;
    for (slot, &p) in out.iter_mut().zip(PROBS.iter()) {
        let pos = p * last;
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let weight = pos - lo as f64;
        let (_, v_lo_ref, right) = buf[start..].select_nth_unstable_by(lo - start, f64::total_cmp);
        let v_lo = *v_lo_ref;
        if lo == hi {
            *slot = v_lo;
        } else {
            let v_hi = right.iter().copied().min_by(f64::total_cmp).unwrap_or(v_lo);
            *slot = v_lo * (1.0 - weight) + v_hi * weight;
        }
        start = lo;
    }
    out
}
