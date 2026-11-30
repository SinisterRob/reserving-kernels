//! [`ReserveResult`] trait implementations across deterministic, stochastic, and
//! sub-annual projection structs.

use crate::deterministic::benktander::BenktanderProjection;
use crate::deterministic::bf::BornhuetterFergusonProjection;
use crate::deterministic::brosius::Brosius;
use crate::deterministic::cape_cod::CapeCodProjection;
use crate::deterministic::case_outstanding::CaseOutstandingProjection;
use crate::deterministic::chain_ladder::ChainLadderProjection;
use crate::deterministic::credibility_cl::CredibilityClResult;
use crate::deterministic::generalized_cape_cod::GeneralizedCapeCodProjection;
use crate::deterministic::incremental_additive::IncrementalAdditiveProjection;
use crate::deterministic::murphy::MurphyResult;
use crate::deterministic::separation::SeparationResult;
use crate::stochastic::clark_mle::ClarkMleResult;
use crate::stochastic::glm_reserving::GlmReservingResult;
use crate::stochastic::hertig::HertigResult;
use crate::stochastic::kalman_reserving::KalmanReservingResult;
use crate::stochastic::mack::Mack;
use crate::stochastic::mack_bf::MackBfResult;
use crate::stochastic::merz_wuthrich::MerzWuthrichResult;
use crate::stochastic::paid_incurred_chain::PaidIncurredChainResult;
use crate::stochastic::ptf_regression::PtfResult;
use crate::subannual::{
    AsymmetricChainLadderProjection, InterimBfProjection, InterimCapeCodProjection,
};
use crate::types::ReserveResult;

macro_rules! impl_reserve_result {
    // Stored ultimates, reserves, total_ultimate, and total_reserve fields.
    (stored $ty:ty => $ult:ident, $res:ident, $tult:ident, $tres:ident) => {
        impl ReserveResult for $ty {
            #[inline]
            fn ultimates(&self) -> &[f64] {
                &self.$ult
            }
            #[inline]
            fn reserves(&self) -> &[f64] {
                &self.$res
            }
            #[inline]
            fn total_ultimate(&self) -> f64 {
                self.$tult
            }
            #[inline]
            fn total_reserve(&self) -> f64 {
                self.$tres
            }
        }
    };
    // Computed total_ultimate via sum, stored total_reserve field.
    (sum_ult $ty:ty => $ult:ident, $res:ident, $tres:ident) => {
        impl ReserveResult for $ty {
            #[inline]
            fn ultimates(&self) -> &[f64] {
                &self.$ult
            }
            #[inline]
            fn reserves(&self) -> &[f64] {
                &self.$res
            }
            #[inline]
            fn total_ultimate(&self) -> f64 {
                self.$ult.iter().sum()
            }
            #[inline]
            fn total_reserve(&self) -> f64 {
                self.$tres
            }
        }
    };
    // Both totals computed via sum.
    (sum_both $ty:ty => $ult:ident, $res:ident) => {
        impl ReserveResult for $ty {
            #[inline]
            fn ultimates(&self) -> &[f64] {
                &self.$ult
            }
            #[inline]
            fn reserves(&self) -> &[f64] {
                &self.$res
            }
            #[inline]
            fn total_ultimate(&self) -> f64 {
                self.$ult.iter().sum()
            }
            #[inline]
            fn total_reserve(&self) -> f64 {
                self.$res.iter().sum()
            }
        }
    };
    // Delegate through an embedded `bf_projection` field.
    (delegate_bf $ty:ty) => {
        impl ReserveResult for $ty {
            #[inline]
            fn ultimates(&self) -> &[f64] {
                &self.bf_projection.ultimates
            }
            #[inline]
            fn reserves(&self) -> &[f64] {
                &self.bf_projection.reserves
            }
            #[inline]
            fn total_ultimate(&self) -> f64 {
                self.bf_projection.total_ultimate
            }
            #[inline]
            fn total_reserve(&self) -> f64 {
                self.bf_projection.total_reserve
            }
        }
    };
}

impl_reserve_result!(stored ChainLadderProjection => ultimates, reserves, total_ultimate, total_reserve);
impl_reserve_result!(stored BornhuetterFergusonProjection => ultimates, reserves, total_ultimate, total_reserve);
impl_reserve_result!(stored BenktanderProjection => ultimates, reserves, total_ultimate, total_reserve);
impl_reserve_result!(stored PaidIncurredChainResult => ultimates, reserves, total_ultimate, total_reserve);
impl_reserve_result!(stored AsymmetricChainLadderProjection => ultimates, ibnr, total_ultimate, total_ibnr);
impl_reserve_result!(stored InterimBfProjection => ultimates, ibnr, total_ultimate, total_ibnr);
impl_reserve_result!(stored InterimCapeCodProjection => ultimates, ibnr, total_ultimate, total_ibnr);

impl_reserve_result!(delegate_bf CapeCodProjection);
impl_reserve_result!(delegate_bf GeneralizedCapeCodProjection);

impl_reserve_result!(sum_both Brosius => ultimate, reserve);

impl_reserve_result!(sum_ult Mack => ultimate, reserve, total_reserve);
impl_reserve_result!(sum_ult IncrementalAdditiveProjection => ultimate, reserve, total_reserve);
impl_reserve_result!(sum_ult CaseOutstandingProjection => ultimate, reserve, total_reserve);
impl_reserve_result!(sum_ult CredibilityClResult => ultimate, reserve, total_reserve);
impl_reserve_result!(sum_ult MurphyResult => ultimate, reserve, total_reserve);
impl_reserve_result!(sum_ult SeparationResult => ultimate, reserve, total_reserve);
impl_reserve_result!(sum_ult MerzWuthrichResult => ultimate, reserve, total_reserve);
impl_reserve_result!(sum_ult ClarkMleResult => ultimates, reserves, total_reserve);
impl_reserve_result!(sum_ult GlmReservingResult => ultimates, reserves, total_reserve);
impl_reserve_result!(sum_ult PtfResult => ultimates, reserves, total_reserve);
impl_reserve_result!(sum_ult HertigResult => ultimate, reserve, total_reserve);
impl_reserve_result!(sum_ult KalmanReservingResult => ultimate, reserve, total_reserve);
impl_reserve_result!(sum_ult MackBfResult => ultimates, reserves, total_reserve);
