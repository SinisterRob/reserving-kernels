//! Low-level L0 columnar slice kernels and L1 unchecked view entry points.
//!
//! These functions skip boundary validation and operate directly on flat `f64`
//! slices or [`crate::TriangleView`] buffers for zero-allocation hot paths,
//! benchmarks, and WASM exports. For everyday reserving workflows, prefer the
//! validated methods on [`crate::Triangle`] via [`crate::prelude`].

/// L0/L1 unchecked age-to-age development factor and CDF kernels.
pub mod ldf {
    pub use crate::deterministic::ldf::{
        cdf_from_ldf, cdfs_from_ldfs, ex_hi_lo, geometric_average, latest_maturity_percentages,
        median, pct_reported, simple_average, simple_average_last_n, volume_weighted,
        volume_weighted_last_n, volume_weighted_ldf, volume_weighted_ldf_observed_counts,
        volume_weighted_ldfs, volume_weighted_ldfs_observed_counts,
        volume_weighted_link_diagnostic, volume_weighted_link_diagnostic_observed_counts,
    };
}

/// L0/L1 unchecked Chain Ladder kernels.
pub mod chain_ladder {
    pub use crate::deterministic::chain_ladder::{
        latest_observed_by_origin, latest_observed_by_origin_observed_counts, project_ultimates,
        project_unchecked, reserves,
    };
}

/// L0/L1 unchecked Bornhuetter–Ferguson kernels.
pub mod bf {
    pub use crate::deterministic::bf::{
        bf_reserves, bf_ultimates, expected_from_premium, expected_ultimate_from_elr,
        project_unchecked,
    };
}

/// L1 unchecked Cape Cod kernels.
pub mod cape_cod {
    pub use crate::deterministic::cape_cod::{elr, project_unchecked};
}

/// L1 unchecked Brosius kernels.
pub mod brosius {
    pub use crate::deterministic::brosius::project_unchecked;
}

/// L1 unchecked Mack kernels.
pub mod mack {
    pub use crate::stochastic::mack::{analyze_unchecked, analyze_with_tail_spec_unchecked};
}

/// L0 ragged / observed-count LDF kernels.
pub mod ragged {
    pub use crate::preprocessing::ragged::{
        ex_hi_lo_observed_counts, geometric_average_observed_counts, median_observed_counts,
        simple_average_observed_counts, volume_weighted_last_n_observed_counts,
    };
}

/// L0 triangle geometry and cumulative/incremental transform kernels.
pub mod triangle {
    pub use crate::preprocessing::triangle::{
        age_to_age, cumulative_to_incremental, incremental_to_cumulative, latest_diagonal,
        link_count,
    };
}
