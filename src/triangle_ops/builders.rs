//! Fluent builders for Mack, Merz–Wüthrich, Brosius, ODP bootstrap, and Munich Chain Ladder.

use crate::deterministic::brosius::{self, Brosius};
use crate::deterministic::munich_chain_ladder::{self, MunichChainLadder};
use crate::error::ReservingError;
use crate::stochastic::bootstrap_odp::{
    OdpBootstrapOptions, OdpBootstrapResult, OdpCdrBootstrapResult, ProcessDistribution,
    ResidualAdjustment, bootstrap_odp, bootstrap_odp_cdr,
};
use crate::stochastic::mack::{self, Mack, MackTailSpec};
use crate::stochastic::merz_wuthrich::{self, MerzWuthrichResult};
use crate::stochastic::reserve_runoff::{self, OneYearRunoffResult};
use crate::types::Triangle;
use crate::validate::MonotonicityPolicy;

/// Builder for configuring Mack (1993 / 1999) Chain Ladder analysis.
#[derive(Debug, Clone, Copy)]
pub struct MackBuilder<'a> {
    triangle: &'a Triangle,
    tail_spec: MackTailSpec,
    policy: MonotonicityPolicy,
}

impl<'a> MackBuilder<'a> {
    #[inline]
    pub(super) fn new(
        triangle: &'a Triangle,
        tail_spec: MackTailSpec,
        policy: MonotonicityPolicy,
    ) -> Self {
        Self {
            triangle,
            tail_spec,
            policy,
        }
    }

    /// Set a fixed multiplicative tail factor (`>= 1.0`, zero modeled tail variance).
    #[inline]
    pub fn tail(mut self, tail_factor: f64) -> Self {
        self.tail_spec = MackTailSpec::fixed(tail_factor);
        self
    }

    /// Set a Mack (1999) stochastic tail specification (`tail_factor`, `tail_sigma_sq`, `tail_se`).
    #[inline]
    pub fn tail_spec(mut self, spec: MackTailSpec) -> Self {
        self.tail_spec = spec;
        self
    }

    /// Override the [`MonotonicityPolicy`] for this run.
    #[inline]
    pub fn monotonicity(mut self, policy: MonotonicityPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Allow downward cumulative movements (case-reserve releases, recoveries).
    #[inline]
    pub fn allow_negative_increments(mut self) -> Self {
        self.policy = MonotonicityPolicy::AllowNegativeIncrements;
        self
    }

    /// Enforce strict non-decreasing cumulative rows.
    #[inline]
    pub fn strict(mut self) -> Self {
        self.policy = MonotonicityPolicy::Strict;
        self
    }

    /// Execute the Mack analysis.
    pub fn run(self) -> Result<Mack, ReservingError> {
        let view = self.triangle.view();
        if self.triangle.is_ragged() {
            if self.tail_spec.tail_sigma_sq != 0.0 || self.tail_spec.tail_se != 0.0 {
                return Err(ReservingError::InvalidParameter(
                    "stochastic tail uncertainty (Mack 1999) currently requires a square triangle",
                ));
            }
            mack::analyze_observed_counts_with_policy(
                &view,
                self.triangle.observed_counts(),
                self.tail_spec.tail_factor,
                self.policy,
            )
        } else {
            mack::analyze_with_tail_uncertainty_and_policy(&view, self.tail_spec, self.policy)
        }
    }
}

/// Builder for configuring Merz–Wüthrich (2008) 1-year Claims Development Result.
#[derive(Debug, Clone, Copy)]
pub struct MerzWuthrichBuilder<'a> {
    triangle: &'a Triangle,
    policy: MonotonicityPolicy,
}

impl<'a> MerzWuthrichBuilder<'a> {
    #[inline]
    pub(super) fn new(triangle: &'a Triangle, policy: MonotonicityPolicy) -> Self {
        Self { triangle, policy }
    }

    /// Override the [`MonotonicityPolicy`] for this run.
    #[inline]
    pub fn monotonicity(mut self, policy: MonotonicityPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Allow downward cumulative movements.
    #[inline]
    pub fn allow_negative_increments(mut self) -> Self {
        self.policy = MonotonicityPolicy::AllowNegativeIncrements;
        self
    }

    /// Enforce strict non-decreasing cumulative rows.
    #[inline]
    pub fn strict(mut self) -> Self {
        self.policy = MonotonicityPolicy::Strict;
        self
    }

    /// Execute the Merz–Wüthrich 1-year CDR analysis.
    pub fn run(self) -> Result<MerzWuthrichResult, ReservingError> {
        merz_wuthrich::analyze_with_policy(&self.triangle.staircase_view()?, self.policy)
    }
}

/// Builder for configuring Brosius (1993) credibility development.
#[derive(Debug, Clone, Copy)]
pub struct BrosiusBuilder<'a> {
    triangle: &'a Triangle,
    tail: f64,
    policy: MonotonicityPolicy,
}

impl<'a> BrosiusBuilder<'a> {
    #[inline]
    pub(super) fn new(triangle: &'a Triangle, tail: f64, policy: MonotonicityPolicy) -> Self {
        Self {
            triangle,
            tail,
            policy,
        }
    }

    /// Set a fixed multiplicative tail factor (`>= 1.0`).
    #[inline]
    pub fn tail(mut self, tail: f64) -> Self {
        self.tail = tail;
        self
    }

    /// Override the [`MonotonicityPolicy`] for this run.
    #[inline]
    pub fn monotonicity(mut self, policy: MonotonicityPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Allow downward cumulative movements.
    #[inline]
    pub fn allow_negative_increments(mut self) -> Self {
        self.policy = MonotonicityPolicy::AllowNegativeIncrements;
        self
    }

    /// Enforce strict non-decreasing cumulative rows.
    #[inline]
    pub fn strict(mut self) -> Self {
        self.policy = MonotonicityPolicy::Strict;
        self
    }

    /// Execute the Brosius projection.
    pub fn run(self) -> Result<Brosius, ReservingError> {
        let view = self.triangle.view();
        if self.triangle.is_ragged() {
            brosius::project_observed_counts_with_policy(
                &view,
                self.triangle.observed_counts(),
                self.tail,
                self.policy,
            )
        } else {
            brosius::project_with_policy(&view, self.tail, self.policy)
        }
    }
}

/// Builder for configuring England–Verrall / Shapland ODP residual bootstrapping.
#[derive(Debug, Clone, Copy)]
pub struct OdpBootstrapBuilder<'a> {
    triangle: &'a Triangle,
    tail: f64,
    options: OdpBootstrapOptions,
}

impl<'a> OdpBootstrapBuilder<'a> {
    #[inline]
    pub(super) fn new(triangle: &'a Triangle, tail: f64, options: OdpBootstrapOptions) -> Self {
        Self {
            triangle,
            tail,
            options,
        }
    }

    /// Use the England & Verrall (1999, 2002) preset (`DegreesOfFreedom`, `Gamma`, uncentered).
    #[inline]
    pub fn england_verrall(mut self) -> Self {
        let policy = self.options.monotonicity_policy;
        self.options =
            OdpBootstrapOptions::england_verrall(self.options.iterations, self.options.seed);
        self.options.monotonicity_policy = policy;
        self
    }

    /// Use the Shapland (2016, CAS Monograph 4) preset (`HatMatrixLeverage`, `Gamma`, centered).
    #[inline]
    pub fn shapland(mut self) -> Self {
        let policy = self.options.monotonicity_policy;
        self.options = OdpBootstrapOptions::shapland(self.options.iterations, self.options.seed);
        self.options.monotonicity_policy = policy;
        self
    }

    /// Number of bootstrap simulation iterations.
    #[inline]
    pub fn iterations(mut self, iterations: usize) -> Self {
        self.options.iterations = iterations;
        self
    }

    /// Deterministic PRNG seed.
    #[inline]
    pub fn seed(mut self, seed: u64) -> Self {
        self.options.seed = seed;
        self
    }

    /// Fixed multiplicative tail factor (`>= 1.0`).
    #[inline]
    pub fn tail(mut self, tail: f64) -> Self {
        self.tail = tail;
        self
    }

    /// Residual scaling convention (`DegreesOfFreedom` | `HatMatrixLeverage`).
    #[inline]
    pub fn residual_adjustment(mut self, adjustment: ResidualAdjustment) -> Self {
        self.options.residual_adjustment = adjustment;
        self
    }

    /// Process-variance distribution (`Gamma` | `ScaledOdp` | `None`).
    #[inline]
    pub fn process(mut self, distribution: ProcessDistribution) -> Self {
        self.options.process_distribution = distribution;
        self
    }

    /// Whether to center the eligible adjusted residual pool to zero mean before resampling.
    #[inline]
    pub fn center_residuals(mut self, center: bool) -> Self {
        self.options.center_residuals = center;
        self
    }

    /// Override the [`MonotonicityPolicy`] for this run.
    #[inline]
    pub fn monotonicity(mut self, policy: MonotonicityPolicy) -> Self {
        self.options.monotonicity_policy = policy;
        self
    }

    /// Allow downward cumulative movements.
    #[inline]
    pub fn allow_negative_increments(mut self) -> Self {
        self.options.monotonicity_policy = MonotonicityPolicy::AllowNegativeIncrements;
        self
    }

    /// Enforce strict non-decreasing cumulative rows.
    #[inline]
    pub fn strict(mut self) -> Self {
        self.options.monotonicity_policy = MonotonicityPolicy::Strict;
        self
    }

    /// Execute the ODP residual bootstrap simulation (full ultimate run-off).
    pub fn run(self) -> Result<OdpBootstrapResult, ReservingError> {
        bootstrap_odp(&self.triangle.staircase_view()?, self.tail, self.options)
    }

    /// Execute the 1-year Solvency II Claims Development Result (CDR) re-reserving ODP bootstrap.
    pub fn run_cdr(self) -> Result<OdpCdrBootstrapResult, ReservingError> {
        bootstrap_odp_cdr(&self.triangle.staircase_view()?, self.tail, self.options)
    }

    /// Execute the 1-year ODP re-reserving runoff simulation (`payments + closing reserve - opening reserve`).
    pub fn run_one_year_runoff(self) -> Result<OneYearRunoffResult, ReservingError> {
        reserve_runoff::odp_one_year_runoff(
            &self.triangle.staircase_view()?,
            self.tail,
            self.options,
        )
    }
}

/// Builder for configuring Quarg & Mack (2004 / 2008) bivariate Munich Chain Ladder.
#[derive(Debug, Clone, Copy)]
pub struct MunichChainLadderBuilder<'a> {
    paid: &'a Triangle,
    incurred: &'a Triangle,
    paid_tail: f64,
    incurred_tail: f64,
    sigma_extrapolation: munich_chain_ladder::SigmaExtrapolation,
}

impl MunichChainLadder {
    /// Start configuring a bivariate Munich Chain Ladder run on paired `paid` and `incurred` triangles.
    #[inline]
    #[allow(clippy::new_ret_no_self)]
    pub fn new<'a>(paid: &'a Triangle, incurred: &'a Triangle) -> MunichChainLadderBuilder<'a> {
        MunichChainLadderBuilder {
            paid,
            incurred,
            paid_tail: 1.0,
            incurred_tail: 1.0,
            sigma_extrapolation: munich_chain_ladder::SigmaExtrapolation::default(),
        }
    }
}

impl MunichChainLadderBuilder<'_> {
    /// Set the paid tail factor (`>= 1.0`).
    #[inline]
    pub fn paid_tail(mut self, tail: f64) -> Self {
        self.paid_tail = tail;
        self
    }

    /// Set the incurred tail factor (`>= 1.0`).
    #[inline]
    pub fn incurred_tail(mut self, tail: f64) -> Self {
        self.incurred_tail = tail;
        self
    }

    /// Set both paid and incurred tail factors (`>= 1.0`).
    #[inline]
    pub fn tails(mut self, paid_tail: f64, incurred_tail: f64) -> Self {
        self.paid_tail = paid_tail;
        self.incurred_tail = incurred_tail;
        self
    }

    /// Rule for filling undefined `σ` / `τ` variances (default
    /// [`SigmaExtrapolation::LogLinear`](munich_chain_ladder::SigmaExtrapolation::LogLinear),
    /// matching chainladder-python and R ChainLadder).
    #[inline]
    pub fn sigma_extrapolation(mut self, rule: munich_chain_ladder::SigmaExtrapolation) -> Self {
        self.sigma_extrapolation = rule;
        self
    }

    /// Execute the Munich Chain Ladder projection.
    pub fn run(self) -> Result<MunichChainLadder, ReservingError> {
        munich_chain_ladder::project_with_sigma_extrapolation(
            &self.paid.staircase_view()?,
            &self.incurred.staircase_view()?,
            self.paid_tail,
            self.incurred_tail,
            self.sigma_extrapolation,
        )
    }
}
