//! Multivariate Chain Ladder (Zhang 2010 / Pröhl & Schmidt 2005).
//!
//! Models $K$ correlated cumulative loss triangles simultaneously:
//! $$Y_{i,k+1} = B_k Y_{i,k} + \varepsilon_{i,k+1}, \qquad
//!   \text{Cov}(\varepsilon_{i,k+1} \mid Y_{i,k}) = D(Y_{i,k})^{1/2} \, \Sigma_k \, D(Y_{i,k})^{1/2},$$
//! where $Y_{i,k} \in \mathbb{R}^K$ is the vector of cumulative losses across
//! the $K$ lines of business at origin $i$ and development age $k$.
//!
//! Two structural variants are supported (mirroring `mages/ChainLadder`'s
//! `MultiChainLadder`):
//! - [`MultivariateModel::DiagonalMcl`]: diagonal development matrices
//!   $B_k = \text{diag}(f_{k,1}, \dots, f_{k,K})$ with full cross-line
//!   residual covariance $\Sigma_k$ (Pröhl & Schmidt 2005; Braun 2004).
//!   Matches univariate Mack reserves line-by-line while capturing exact
//!   cross-line process and parameter covariance for portfolio MSEP.
//! - [`MultivariateModel::GeneralGmcl`]: full $K \times K$ development matrices
//!   $B_k$ estimated via weighted multivariate regression, allowing cross-line
//!   development spillovers (Zhang 2010).

use serde::{Deserialize, Serialize};

use crate::{
    ReservingError,
    linalg::{invert_spd, solve_general},
    preprocessing::triangle::latest_diagonal,
    stochastic::{mack, multivariate_mack::braun_link_covariance},
    types::TriangleView,
    validate::{MonotonicityPolicy, validate_monotone_cumulative, validate_triangle},
};

/// Structural specification for [`analyze_multivariate_cl`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MultivariateModel {
    /// Diagonal development matrices with full $K \times K$ residual covariance
    /// (Braun 2004 / Pröhl & Schmidt 2005 / `MultiChainLadder(..., model="MCL")`).
    DiagonalMcl,
    /// Full $K \times K$ development matrices with cross-line regression
    /// (Zhang 2010 / `MultiChainLadder(..., model="GMCL")`).
    GeneralGmcl,
}

/// Options for [`analyze_multivariate_cl`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultivariateClOptions {
    /// Diagonal MCL vs. General GMCL.
    pub model: MultivariateModel,
    /// Monotonicity policy applied to each input triangle.
    pub policy: MonotonicityPolicy,
}

impl Default for MultivariateClOptions {
    fn default() -> Self {
        Self {
            model: MultivariateModel::DiagonalMcl,
            policy: MonotonicityPolicy::AllowNegativeIncrements,
        }
    }
}

/// Largest admissible 1-norm condition number of the column-scaled GMCL Gram
/// matrix `D^{-1/2} X_kᵀ W_{k,a} X_k D^{-1/2}` (unit diagonal) for any target
/// line `a`. Links above it are treated as collinear and fall back to the
/// diagonal MCL fit (reported in [`MultivariateClResult::fallback_links`]).
///
/// For `K = 2` the condition number is `(1 + ρ)/(1 − ρ)` with `ρ` the weighted
/// correlation of the two lines' starting values, so `1e5` corresponds to
/// `ρ > 1 − 2·10⁻⁵`: the lines are proportional up to noise of well under 1%,
/// and a relative data perturbation `δ` can move the cross-line coefficients
/// by up to `1e5 · δ` (e.g. GenIns against `1.5 × GenIns` with 1% noise gives
/// `B_0 ≈ [[45, −28], [65, −40]]` instead of `≈ diag(3.5, 3.5)`). Distinct
/// real lines (paid vs. incurred, different portfolios) are typically `10²–10⁴`.
pub const GMCL_MAX_CONDITION: f64 = 1e5;

/// Result of a $K$-line Multivariate Chain Ladder analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct MultivariateClResult {
    /// Number of lines of business $K$.
    pub n_lines: usize,
    /// Number of origin / development periods $n$.
    pub n_origins: usize,
    /// Estimated $K \times K$ development matrices $B_k$ (each row-major `K × K`) for `k = 0..n-1`.
    pub development_matrices: Vec<Vec<f64>>,
    /// Estimated $K \times K$ residual covariance matrices $\Sigma_k$ (row-major `K × K`) for `k = 0..n-1`.
    pub sigma_matrices: Vec<Vec<f64>>,
    /// Projected ultimates per line (`n_lines` vectors of length `n_origins`).
    pub ultimates: Vec<Vec<f64>>,
    /// Projected reserves per line (`n_lines` vectors of length `n_origins`).
    pub reserves: Vec<Vec<f64>>,
    /// Total reserve per line.
    pub total_reserves_by_line: Vec<f64>,
    /// Portfolio total reserve summed across all $K$ lines.
    pub portfolio_total_reserve: f64,
    /// Full $K \times K$ total-reserve MSEP covariance matrix (row-major `K × K`).
    /// Diagonal entry `(a, a)` is the MSEP of line `a`; off-diagonal `(a, b)` is
    /// the cross-line reserve covariance.
    pub total_msep_matrix: Vec<f64>,
    /// Portfolio total reserve standard error $\sqrt{\mathbf{1}^\top \text{MSEP} \, \mathbf{1}}$.
    pub portfolio_standard_error: f64,
    /// Per-line reserve standard errors $\sqrt{\text{MSEP}_{a,a}}$.
    pub line_standard_errors: Vec<f64>,
    /// Development links `k` at which [`MultivariateModel::GeneralGmcl`] fell
    /// back to the diagonal MCL fit: too few pairs (`n_k ≤ K`), a zero starting
    /// cell, or a collinear design (condition number above
    /// [`GMCL_MAX_CONDITION`]). Always empty for [`MultivariateModel::DiagonalMcl`].
    pub fallback_links: Vec<usize>,
}

/// Analyze $K$ aligned square $n \times n$ cumulative triangles jointly under
/// the Multivariate Chain Ladder framework.
///
/// Diagonal links (all of [`MultivariateModel::DiagonalMcl`] and every GMCL
/// fallback link) take each line's LDF and $\sigma_k^2$ from the univariate
/// [`mack::analyze_with_policy`] fit, so zero cells follow Mack exactly:
/// a `0 → positive` pair is rejected with
/// [`ReservingError::ZeroToPositiveDevelopment`], zero → zero pairs do not
/// count towards the degrees of freedom, and thin links use Mack's
/// extrapolation. Cross-line covariances use Braun (2004, Eq. 3.4) on pairs
/// positive in both lines; where fewer than two such pairs exist the previous
/// link's correlation is carried forward. Off-diagonal $\Sigma_k$ entries are
/// clamped to the Cauchy–Schwarz bound $\sqrt{\Sigma_{k,aa}\Sigma_{k,bb}}$.
///
/// GMCL links are fitted only with `n_k > K` pairs, all starting cells
/// positive and a well-conditioned design; their $\Sigma_k$ uses `n_k − K`
/// degrees of freedom. Returns [`ReservingError::NotFinite`] if any output is
/// non-finite.
pub fn analyze_multivariate_cl(
    triangles: &[TriangleView<'_>],
    options: &MultivariateClOptions,
) -> Result<MultivariateClResult, ReservingError> {
    let k_lines = triangles.len();
    if k_lines == 0 {
        return Err(ReservingError::ShapeMismatch);
    }
    let n = triangles[0].n_origins;
    if n < 3 || triangles[0].n_devs != n {
        return Err(ReservingError::ShapeMismatch);
    }
    for tri in triangles {
        validate_triangle(tri)?;
        if options.policy == MonotonicityPolicy::Strict {
            validate_monotone_cumulative(tri)?;
        }
        if tri.n_origins != n || tri.n_devs != n {
            return Err(ReservingError::ShapeMismatch);
        }
    }

    // Univariate Mack fits: diagonal LDFs and σ² with Mack's zero-cell rules.
    let marginals = triangles
        .iter()
        .map(|tri| mack::analyze_with_policy(tri, 1.0, options.policy))
        .collect::<Result<Vec<_>, _>>()?;

    let n_steps = n - 1;
    let mut b_mats: Vec<Vec<f64>> = Vec::with_capacity(n_steps);
    let mut sigma_mats: Vec<Vec<f64>> = Vec::with_capacity(n_steps);
    let mut s_col: Vec<Vec<f64>> = vec![vec![0.0; k_lines]; n_steps];
    // Per-step, per-line WLS Gram matrices X_k^T W_{k,a} X_k for exact GMCL
    // parameter covariance (`Some` only on links fitted by GMCL).
    let mut gmcl_xtx: Vec<Option<Vec<Vec<f64>>>> = vec![None; n_steps];
    let mut fallback_links = Vec::new();

    // 1. Estimate development matrices B_k and residual covariance Sigma_k.
    for k in 0..n_steps {
        let nk = n - 1 - k;
        for a in 0..k_lines {
            let mut sum = 0.0;
            for i in 0..nk {
                sum += triangles[a].get(i, k);
            }
            s_col[k][a] = sum;
        }

        let gmcl = match options.model {
            MultivariateModel::GeneralGmcl => {
                let fit = fit_gmcl_link(triangles, k, nk);
                if fit.is_none() {
                    fallback_links.push(k);
                }
                fit
            }
            MultivariateModel::DiagonalMcl => None,
        };

        let (bk, mut sig) = if let Some(fit) = gmcl {
            gmcl_xtx[k] = Some(fit.xtx);
            (fit.b, fit.sigma)
        } else {
            let mut bk = vec![0.0; k_lines * k_lines];
            let mut sig = vec![0.0; k_lines * k_lines];
            for (a, mk) in marginals.iter().enumerate() {
                bk[a * k_lines + a] = mk.ldf[k];
                sig[a * k_lines + a] = mk.sigma_sq[k];
            }
            for a in 0..k_lines {
                for b in (a + 1)..k_lines {
                    // Braun (2004, Eq. 3.4) on pairs positive in both lines,
                    // shared with `multivariate_mack`; otherwise carry the
                    // previous link's correlation forward.
                    let cov = braun_link_covariance(
                        &triangles[a],
                        &triangles[b],
                        k,
                        nk,
                        marginals[a].ldf[k],
                        marginals[b].ldf[k],
                    )
                    .unwrap_or_else(|| {
                        sigma_mats.last().map_or(0.0, |prev: &Vec<f64>| {
                            correlation(prev, k_lines, a, b)
                                * (sig[a * k_lines + a].max(0.0) * sig[b * k_lines + b].max(0.0))
                                    .sqrt()
                        })
                    });
                    sig[a * k_lines + b] = cov;
                    sig[b * k_lines + a] = cov;
                }
            }
            (bk, sig)
        };
        clamp_cauchy_schwarz(&mut sig, k_lines);
        b_mats.push(bk);
        sigma_mats.push(sig);
    }

    // 2. Project cumulative triangles jointly into a flat n × n × K buffer.
    let latest_by_line: Vec<Vec<f64>> = triangles.iter().map(latest_diagonal).collect();
    let mut proj = vec![0.0; n * n * k_lines];
    let proj_idx = |i: usize, k: usize, a: usize| (i * n + k) * k_lines + a;
    for i in 0..n {
        let start = n - 1 - i;
        for a in 0..k_lines {
            proj[proj_idx(i, start, a)] = latest_by_line[a][i];
        }
        for k in start..n_steps {
            let src_base = (i * n + k) * k_lines;
            let dst_base = (i * n + k + 1) * k_lines;
            let bk = &b_mats[k];
            for a in 0..k_lines {
                let mut acc = 0.0;
                for b in 0..k_lines {
                    acc += bk[a * k_lines + b] * proj[src_base + b];
                }
                proj[dst_base + a] = acc;
            }
        }
    }

    let mut ultimates = vec![vec![0.0; n]; k_lines];
    let mut reserves = vec![vec![0.0; n]; k_lines];
    for a in 0..k_lines {
        for i in 0..n {
            let ult = proj[proj_idx(i, n - 1, a)];
            ultimates[a][i] = ult;
            reserves[a][i] = ult - latest_by_line[a][i];
        }
    }
    let total_reserves_by_line: Vec<f64> = reserves.iter().map(|r| r.iter().sum()).collect();
    let portfolio_total_reserve: f64 = total_reserves_by_line.iter().sum();

    // 3. Portfolio K × K MSEP covariance matrix via Braun (2004) / Pröhl–Schmidt (2005)
    //    recursive propagation of process and parameter covariance matrices.
    let kk = k_lines * k_lines;
    let mut total_msep = vec![0.0; kk];

    // Precompute parameter-estimation covariance scale per step k:
    // Exact Braun (2004) Eq. (3.5) for cross-line parameter covariance:
    //   Cov(f_{k,a}, f_{k,b}) = (sum_{i=0}^{nk-1} sqrt(C_{i,k,a} C_{i,k,b})) / (S_{k,a} S_{k,b}) * Sigma_{k,ab}.
    let mut param_scale = vec![0.0; n_steps * kk];
    for k in 0..n_steps {
        let nk = n - 1 - k;
        let ps_base = k * kk;
        for a in 0..k_lines {
            let sa = s_col[k][a];
            if sa <= 0.0 {
                continue;
            }
            for b in a..k_lines {
                let sb = s_col[k][b];
                if sb > 0.0 {
                    let mut cross_sqrt = 0.0;
                    for i in 0..nk {
                        let ca = triangles[a].get(i, k).max(0.0);
                        let cb = triangles[b].get(i, k).max(0.0);
                        cross_sqrt += (ca * cb).sqrt();
                    }
                    let val = (cross_sqrt / (sa * sb)) * sigma_mats[k][a * k_lines + b];
                    param_scale[ps_base + a * k_lines + b] = val;
                    param_scale[ps_base + b * k_lines + a] = val;
                }
            }
        }
    }

    // Precompute cumulative transition products P_{k -> n-1} = B_{n-2} ... B_k (K × K).
    let mut trans_to_ult = vec![vec![0.0; kk]; n];
    for a in 0..k_lines {
        trans_to_ult[n - 1][a * k_lines + a] = 1.0;
    }
    for k in (0..n_steps).rev() {
        trans_to_ult[k] = mat_mul(&trans_to_ult[k + 1], &b_mats[k], k_lines);
    }

    // Hoisted scratch buffers for zero-allocation MSEP accumulation.
    let mut step_mat = vec![0.0; kk];
    let mut pm_scratch = vec![0.0; kk];
    let mut sqrt_c = vec![0.0; k_lines];
    let mut z_k = vec![0.0; k_lines];

    // Per-origin process variance:
    // sum_{k=start}^{n-2} P_{k+1->ult} D(C_{i,k})^{1/2} Sigma_k D(C_{i,k})^{1/2} P_{k+1->ult}^T
    for i in 1..n {
        let start = n - 1 - i;
        for k in start..n_steps {
            let p_next = &trans_to_ult[k + 1];
            let base = (i * n + k) * k_lines;
            for a in 0..k_lines {
                sqrt_c[a] = proj[base + a].max(0.0).sqrt();
            }
            let sig_k = &sigma_mats[k];
            for a in 0..k_lines {
                let sa = sqrt_c[a];
                for b in 0..k_lines {
                    step_mat[a * k_lines + b] = sa * sqrt_c[b] * sig_k[a * k_lines + b];
                }
            }
            add_mat_mul_ab_at(p_next, &step_mat, k_lines, &mut pm_scratch, &mut total_msep);
        }
    }

    // Parameter covariance summed across all origins (including cross-origin pairs i, j):
    // - DiagonalMcl: P_{k+1->ult} [ (Z_k Z_k^T) ∘ Cov(f_k) ] P_{k+1->ult}^T (Braun 2004).
    // - GeneralGmcl: exact Zhang (2010) sandwich covariance using (X_k^T W_{k,a} X_k)^{-1}:
    //     Cov((B_k Z_k)_a, (B_k Z_k)_b) = Sigma_{k,ab} * sum_i s_{i,a} s_{i,b}
    //   where u_a = (X_k^T W_{k,a} X_k)^{-1} Z_k and s_{i,a} = (u_a^T x_i) / sqrt(C_{i,k,a}).
    let mut u_vecs: Vec<Vec<f64>> = vec![vec![0.0; k_lines]; k_lines];
    let mut s_weights: Vec<f64> = Vec::new();
    for k in 0..n_steps {
        let first_origin = n - 1 - k;
        let nk = n - 1 - k;
        z_k.fill(0.0);
        for i in first_origin..n {
            let base = (i * n + k) * k_lines;
            for a in 0..k_lines {
                z_k[a] += proj[base + a];
            }
        }
        if let Some(ref xtx_k) = gmcl_xtx[k] {
            for a in 0..k_lines {
                u_vecs[a].fill(0.0);
                if let Some(xtx_a) = xtx_k.get(a)
                    && let Ok(sol) = solve_general(xtx_a, k_lines, &z_k)
                {
                    u_vecs[a].copy_from_slice(&sol);
                } else if s_col[k][a] > 0.0 {
                    u_vecs[a][a] = z_k[a] / s_col[k][a];
                }
            }
            s_weights.resize(nk * k_lines, 0.0);
            for i in 0..nk {
                for a in 0..k_lines {
                    let y_a = triangles[a].get(i, k);
                    if y_a > 0.0 {
                        let mut dot = 0.0;
                        for b in 0..k_lines {
                            dot += u_vecs[a][b] * triangles[b].get(i, k);
                        }
                        s_weights[i * k_lines + a] = dot / y_a.sqrt();
                    } else {
                        s_weights[i * k_lines + a] = 0.0;
                    }
                }
            }
            let sig_k = &sigma_mats[k];
            for a in 0..k_lines {
                for b in a..k_lines {
                    let mut inner = 0.0;
                    for i in 0..nk {
                        inner += s_weights[i * k_lines + a] * s_weights[i * k_lines + b];
                    }
                    let val = sig_k[a * k_lines + b] * inner;
                    step_mat[a * k_lines + b] = val;
                    step_mat[b * k_lines + a] = val;
                }
            }
        } else {
            let ps_base = k * kk;
            for a in 0..k_lines {
                let za = z_k[a];
                for b in 0..k_lines {
                    step_mat[a * k_lines + b] =
                        za * z_k[b] * param_scale[ps_base + a * k_lines + b];
                }
            }
        }
        add_mat_mul_ab_at(
            &trans_to_ult[k + 1],
            &step_mat,
            k_lines,
            &mut pm_scratch,
            &mut total_msep,
        );
    }

    // Symmetrize numerically.
    for a in 0..k_lines {
        for b in (a + 1)..k_lines {
            let avg = f64::midpoint(total_msep[a * k_lines + b], total_msep[b * k_lines + a]);
            total_msep[a * k_lines + b] = avg;
            total_msep[b * k_lines + a] = avg;
        }
    }

    let portfolio_var: f64 = total_msep.iter().sum();
    let portfolio_standard_error = portfolio_var.max(0.0).sqrt();
    let line_standard_errors: Vec<f64> = (0..k_lines)
        .map(|a| total_msep[a * k_lines + a].max(0.0).sqrt())
        .collect();

    let all_finite = portfolio_var.is_finite()
        && portfolio_total_reserve.is_finite()
        && total_msep.iter().all(|v| v.is_finite())
        && ultimates.iter().flatten().all(|v| v.is_finite())
        && reserves.iter().flatten().all(|v| v.is_finite())
        && b_mats.iter().flatten().all(|v| v.is_finite())
        && sigma_mats.iter().flatten().all(|v| v.is_finite());
    if !all_finite {
        return Err(ReservingError::NotFinite);
    }

    Ok(MultivariateClResult {
        n_lines: k_lines,
        n_origins: n,
        development_matrices: b_mats,
        sigma_matrices: sigma_mats,
        ultimates,
        reserves,
        total_reserves_by_line,
        portfolio_total_reserve,
        total_msep_matrix: total_msep,
        portfolio_standard_error,
        line_standard_errors,
        fallback_links,
    })
}

/// A GMCL link fit: development matrix, residual covariance and per-line Gram
/// matrices.
struct GmclLink {
    b: Vec<f64>,
    sigma: Vec<f64>,
    xtx: Vec<Vec<f64>>,
}

/// Fit link `k` by Zhang (2010) weighted multivariate regression, or `None` if
/// it must fall back to diagonal MCL (`n_k ≤ K`, a non-positive starting cell,
/// an ill-conditioned design, or a non-finite estimate).
fn fit_gmcl_link(triangles: &[TriangleView<'_>], k: usize, nk: usize) -> Option<GmclLink> {
    let k_lines = triangles.len();
    if nk <= k_lines {
        return None;
    }
    if (0..nk).any(|i| triangles.iter().any(|t| !(t.get(i, k) > 0.0))) {
        return None;
    }
    // Weighted multivariate regression for each target line a:
    // minimize sum_i w_i * (Y_{i,k+1,a} - sum_b B_{a,b} Y_{i,k,b})^2
    // with w_i = 1 / Y_{i,k,a} (matching Mack's alpha = 1 weighting).
    let mut b = vec![0.0; k_lines * k_lines];
    let mut xtx_all = Vec::with_capacity(k_lines);
    for a in 0..k_lines {
        let mut xtx = vec![0.0; k_lines * k_lines];
        let mut xty = vec![0.0; k_lines];
        for i in 0..nk {
            let w = 1.0 / triangles[a].get(i, k);
            let target = triangles[a].get(i, k + 1);
            for b1 in 0..k_lines {
                let x1 = triangles[b1].get(i, k);
                xty[b1] += w * x1 * target;
                for b2 in 0..k_lines {
                    xtx[b1 * k_lines + b2] += w * x1 * triangles[b2].get(i, k);
                }
            }
        }
        if !(scaled_condition_number(&xtx, k_lines) <= GMCL_MAX_CONDITION) {
            return None;
        }
        let beta = solve_general(&xtx, k_lines, &xty).ok()?;
        if beta.iter().any(|v| !v.is_finite()) {
            return None;
        }
        b[a * k_lines..(a + 1) * k_lines].copy_from_slice(&beta);
        xtx_all.push(xtx);
    }

    // Residual covariance e_{i,a} = (Y_{i,k+1,a} - (B_k Y_{i,k})_a) / sqrt(Y_{i,k,a})
    // with n_k - K degrees of freedom (K coefficients per target line).
    let dof = (nk - k_lines) as f64;
    let mut sigma = vec![0.0; k_lines * k_lines];
    let mut resid = vec![0.0; k_lines];
    for i in 0..nk {
        for a in 0..k_lines {
            let pred: f64 = (0..k_lines)
                .map(|c| b[a * k_lines + c] * triangles[c].get(i, k))
                .sum();
            resid[a] = (triangles[a].get(i, k + 1) - pred) / triangles[a].get(i, k).sqrt();
        }
        for a in 0..k_lines {
            for c in 0..k_lines {
                sigma[a * k_lines + c] += resid[a] * resid[c] / dof;
            }
        }
    }
    if sigma.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some(GmclLink {
        b,
        sigma,
        xtx: xtx_all,
    })
}

/// 1-norm condition number `‖S‖₁ ‖S⁻¹‖₁` of the unit-diagonal scaling
/// `S = D^{-1/2} G D^{-1/2}` of a symmetric Gram matrix `G`; `+∞` if `S` is not
/// numerically positive definite.
fn scaled_condition_number(gram: &[f64], k: usize) -> f64 {
    let mut scaled = vec![0.0; k * k];
    for r in 0..k {
        for c in 0..k {
            let d = (gram[r * k + r] * gram[c * k + c]).sqrt();
            if !(d > 0.0) || !d.is_finite() {
                return f64::INFINITY;
            }
            scaled[r * k + c] = gram[r * k + c] / d;
        }
    }
    let Ok(inv) = invert_spd(&scaled, k) else {
        return f64::INFINITY;
    };
    let norm1 = |m: &[f64]| {
        (0..k)
            .map(|c| (0..k).map(|r| m[r * k + c].abs()).sum::<f64>())
            .fold(0.0_f64, f64::max)
    };
    let cond = norm1(&scaled) * norm1(&inv);
    if cond.is_finite() {
        cond
    } else {
        f64::INFINITY
    }
}

/// Correlation `Σ_ab / sqrt(Σ_aa Σ_bb)` clamped to `[-1, 1]` (`0` if degenerate).
fn correlation(sig: &[f64], k: usize, a: usize, b: usize) -> f64 {
    let va = sig[a * k + a];
    let vb = sig[b * k + b];
    if va > 0.0 && vb > 0.0 {
        let rho = sig[a * k + b] / (va * vb).sqrt();
        if rho.is_finite() {
            return rho.clamp(-1.0, 1.0);
        }
    }
    0.0
}

/// Clamp off-diagonals to `|Σ_ab| ≤ sqrt(Σ_aa Σ_bb)` (Cauchy–Schwarz).
fn clamp_cauchy_schwarz(sig: &mut [f64], k: usize) {
    for a in 0..k {
        for b in (a + 1)..k {
            let bound = (sig[a * k + a].max(0.0) * sig[b * k + b].max(0.0)).sqrt();
            let v = sig[a * k + b].clamp(-bound, bound);
            sig[a * k + b] = v;
            sig[b * k + a] = v;
        }
    }
}

fn mat_mul(a: &[f64], b: &[f64], k: usize) -> Vec<f64> {
    let mut out = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            let mut acc = 0.0;
            for m in 0..k {
                acc += a[i * k + m] * b[m * k + j];
            }
            out[i * k + j] = acc;
        }
    }
    out
}

fn add_mat_mul_ab_at(p: &[f64], m: &[f64], k: usize, pm: &mut [f64], out: &mut [f64]) {
    for i in 0..k {
        for j in 0..k {
            let mut acc = 0.0;
            for r in 0..k {
                acc += p[i * k + r] * m[r * k + j];
            }
            pm[i * k + j] = acc;
        }
    }
    for i in 0..k {
        for j in 0..k {
            let mut acc = 0.0;
            for r in 0..k {
                acc += pm[i * k + r] * p[j * k + r];
            }
            out[i * k + j] += acc;
        }
    }
}
