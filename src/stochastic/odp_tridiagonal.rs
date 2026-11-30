//! Shared `O(n)` tridiagonal rank-1 Schur-complement factor for the
//! cross-classified log-link GLM `log μ_{i,j} = u_i + v_j` on an `n × n`
//! upper triangle with rank-1 IRLS weights `W_{i,j} = a_i · b_j`.
//!
//! Used by the ODP fit in [`crate::stochastic::bootstrap_odp`] (weights
//! `μ_{i,j} = α_i β_j`) and by the ODP / Tweedie / log-normal fast paths of
//! [`crate::stochastic::glm_reserving`], so both produce identical Green's
//! functions, hat-matrix leverages and parameter quadratic forms.

/// Stack-backed `f64` scratch buffer avoiding heap allocations for small/medium
/// triangles (`len <= CAP`) while transparently falling back to `Vec<f64>` for
/// larger sizes. Uses zero `unsafe` code.
pub(crate) enum SmallBuf<const CAP: usize> {
    Stack { len: usize, data: [f64; CAP] },
    Heap(Vec<f64>),
}

impl<const CAP: usize> SmallBuf<CAP> {
    #[inline]
    pub(crate) fn zeroed(len: usize) -> Self {
        if len <= CAP {
            Self::Stack {
                len,
                data: [0.0; CAP],
            }
        } else {
            Self::Heap(vec![0.0; len])
        }
    }

    #[inline]
    pub(crate) fn filled(len: usize, value: f64) -> Self {
        if len <= CAP {
            Self::Stack {
                len,
                data: [value; CAP],
            }
        } else {
            Self::Heap(vec![value; len])
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[f64] {
        match self {
            Self::Stack { len, data } => &data[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [f64] {
        match self {
            Self::Stack { len, data } => &mut data[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

// ===========================================================================
// Universal O(n) Tridiagonal Rank-1 Schur-Complement Factor for Cross-Classified
// GLMs (exact for any positive rank-1 weight matrix W_{i,j} = a_i * b_j).
// ===========================================================================

/// Compact single-slab `L D L^T` factorization of the `(n - 1) × (n - 1)`
/// tridiagonal Schur complement `K` of `X^T W X` for any strictly positive
/// rank-1 weight matrix `W_{i,j} = a_i * b_j` on an `n × n` upper triangle.
///
/// Stack-allocated for `n <= 19` (`6 * 19 - 3 = 111 <= 112` f64s), with automatic
/// heap fallback for larger triangles.
pub(crate) struct TridiagonalRank1Factor {
    n: usize,
    slab: SmallBuf<112>,
}

impl TridiagonalRank1Factor {
    pub(crate) fn new(n: usize) -> Self {
        debug_assert!(n >= 3);
        Self {
            n,
            slab: SmallBuf::<112>::zeroed(6 * n - 3),
        }
    }

    #[inline]
    fn offsets(n: usize) -> (usize, usize, usize, usize, usize) {
        let m = n - 1;
        let off_inv_b = n;
        let off_inv_beta = 2 * n;
        let off_inv_dt = 3 * n;
        let off_gamma = 3 * n + m;
        let off_work = 3 * n + 2 * m - 1;
        (off_inv_b, off_inv_beta, off_inv_dt, off_gamma, off_work)
    }

    /// Factor `K = L D L^T` in `O(n)` time and zero allocations. Returns `false`
    /// if any weight is non-positive/non-finite or any pivot is ill-conditioned.
    pub(crate) fn refactor(&mut self, a: &[f64], b: &[f64]) -> bool {
        let n = self.n;
        let m = n - 1;
        let (off_inv_b, off_inv_beta, off_inv_dt, off_gamma, off_work) = Self::offsets(n);
        let slab = self.slab.as_mut_slice();

        // Cumulative sums of b and reciprocals.
        let mut b_acc = 0.0;
        for j in 0..n {
            let bj = b[j];
            if !(bj > 0.0) || !bj.is_finite() {
                return false;
            }
            b_acc += bj;
            if !(b_acc > 0.0) || !b_acc.is_finite() {
                return false;
            }
            let inv_b_acc = 1.0 / b_acc;
            let inv_bj = 1.0 / bj;
            if !inv_b_acc.is_finite() || !inv_bj.is_finite() {
                return false;
            }
            slab[j] = b_acc;
            slab[off_inv_b + j] = inv_b_acc;
            slab[off_inv_beta + j] = inv_bj;
        }

        // Prefix/reverse sums A[k] = sum_{i=0}^{m-k} a_i stored in `work[0..n]`.
        let mut a_acc = 0.0;
        for k in (0..n).rev() {
            let ai = a[m - k];
            if !(ai > 0.0) || !ai.is_finite() {
                return false;
            }
            a_acc += ai;
            slab[off_work + k] = a_acc;
        }

        // Fused tridiagonal assembly and L D L^T sweep.
        let mut prev_off = 0.0;
        let mut prev_gamma = 0.0;
        for k in 1..n {
            let idx = k - 1;
            let off = if k < m {
                slab[off_work + k + 1] * slab[off_inv_beta + k + 1]
            } else {
                0.0
            };
            let d_idx =
                slab[off_work + k] * slab[off_inv_beta + k] + off - a[m - k] * slab[off_inv_b + k];
            let dt = if idx == 0 {
                d_idx
            } else {
                d_idx - prev_off * prev_gamma
            };
            if !dt.is_finite() || dt <= 1e-14 * d_idx.abs().max(1e-30) {
                return false;
            }
            let inv_dt = 1.0 / dt;
            if !inv_dt.is_finite() {
                return false;
            }
            slab[off_inv_dt + idx] = inv_dt;
            if k < m {
                let g = off * inv_dt;
                if !g.is_finite() {
                    return false;
                }
                slab[off_gamma + idx] = g;
                prev_off = off;
                prev_gamma = g;
            }
        }
        true
    }

    /// Solve `(X_{uv}^T W X_{uv}) (u, v) = (ru, rv)` in `O(n)` time and zero allocations.
    pub(crate) fn solve_uv(
        &mut self,
        a: &[f64],
        ru: &[f64],
        rv: &[f64],
        u_out: &mut [f64],
        v_out: &mut [f64],
    ) {
        let n = self.n;
        let m = n - 1;
        let (off_inv_b, off_inv_beta, off_inv_dt, off_gamma, off_work) = Self::offsets(n);
        let slab = self.slab.as_mut_slice();

        // Forward solve L y = r_tilde into `work[1..n]`.
        let mut y_prev = 0.0;
        for idx in 0..m {
            let k = idx + 1;
            let rt = if k < m {
                rv[k] * slab[off_inv_beta + k]
                    - rv[k + 1] * slab[off_inv_beta + k + 1]
                    - ru[m - k] * slab[off_inv_b + k]
            } else {
                rv[m] * slab[off_inv_beta + m] - ru[0] * slab[off_inv_b + m]
            };
            let yk = if idx == 0 {
                rt
            } else {
                rt + slab[off_gamma + idx - 1] * y_prev
            };
            slab[off_work + k] = yk;
            y_prev = yk;
        }

        // Backward solve L^T T = D^{-1} y in-place in `work[0..n]` (`T[0] = 0`).
        slab[off_work] = 0.0;
        let mut t_next = slab[off_work + m] * slab[off_inv_dt + m - 1];
        slab[off_work + m] = t_next;
        for idx in (0..(m - 1)).rev() {
            let tk =
                slab[off_work + idx + 1] * slab[off_inv_dt + idx] + slab[off_gamma + idx] * t_next;
            slab[off_work + idx + 1] = tk;
            t_next = tk;
        }

        // Recover v and u.
        v_out[0] = 0.0;
        for j in 1..n {
            v_out[j] = (slab[off_work + j] - slab[off_work + j - 1]) * slab[off_inv_beta + j];
        }
        for i in 0..n {
            let ki = m - i;
            u_out[i] = (ru[i] / a[i] - slab[off_work + ki]) * slab[off_inv_b + ki];
        }
    }

    /// Fill the symmetric `n × n` zero-bordered Green's function matrix `G = K^{-1}`
    /// (`g_mat[a * n + b] = G_{a,b}` for `a, b in 1..n`, and `0.0` when `a == 0 || b == 0`)
    /// in-place in `O(n^2)` time (`m(m-1)/2` multiplications, zero return-value copy).
    pub(crate) fn compute_g_mat_into(&self, g_mat: &mut [f64]) {
        let n = self.n;
        let m = n - 1;
        let (_, _, off_inv_dt, off_gamma, _) = Self::offsets(n);
        let slab = self.slab.as_slice();

        // Enforce the zero border so callers can safely reuse `g_mat`.
        g_mat[..n].fill(0.0);
        for row in 1..n {
            g_mat[row * n] = 0.0;
        }

        g_mat[m * n + m] = slab[off_inv_dt + m - 1];
        for idx in (0..(m - 1)).rev() {
            let b = idx + 1;
            let g = slab[off_gamma + idx];
            g_mat[b * n + b] = slab[off_inv_dt + idx] + g * g * g_mat[(b + 1) * n + (b + 1)];
        }

        for b in 2..n {
            let mut val = g_mat[b * n + b];
            for a in (1..b).rev() {
                val *= slab[off_gamma + a - 1];
                g_mat[a * n + b] = val;
                g_mat[b * n + a] = val;
            }
        }
    }

    /// Compute all `N = n(n+1)/2` exact hat-matrix leverages in `O(n^2)` time.
    pub(crate) fn compute_leverages(&mut self, a: &[f64], b: &[f64], g_mat: &[f64]) -> Vec<f64> {
        let n = self.n;
        let m = n - 1;
        let (off_inv_b, off_inv_beta, _, _, off_work) = Self::offsets(n);
        let slab = self.slab.as_mut_slice();

        // Precompute w_j^T G w_j into `work[1..n]`.
        for j in 1..n {
            let ib = slab[off_inv_beta + j];
            slab[off_work + j] = (g_mat[j * n + j] - 2.0 * g_mat[j * n + (j - 1)]
                + g_mat[(j - 1) * n + (j - 1)])
                * ib
                * ib;
        }

        let n_obs = n * (n + 1) / 2;
        let mut leverages = Vec::with_capacity(n_obs);
        for origin in 0..n {
            let ki = m - origin;
            let inv_b_ki = slab[off_inv_b + ki];
            let base_phi = inv_b_ki / a[origin];
            let g_row = &g_mat[ki * n..ki * n + n];
            let z_g_z = g_row[ki] * inv_b_ki * inv_b_ki;
            let ai = a[origin];

            leverages.push((ai * b[0] * (base_phi + z_g_z)).clamp(0.0, 1.0));
            for dev in 1..=ki {
                let w_g_z = -(g_row[dev] - g_row[dev - 1]) * inv_b_ki * slab[off_inv_beta + dev];
                let y_g_y = slab[off_work + dev] + 2.0 * w_g_z + z_g_z;
                leverages.push((ai * b[dev] * (base_phi + y_g_y)).clamp(0.0, 1.0));
            }
        }
        leverages
    }

    /// Compute the full `(2n - 1) × (2n - 1)` symmetric covariance matrix
    /// `scale * (X^T W X)^{-1}` in corner coding `(intercept, origin_1.., dev_1..)`
    /// in exact `O(n^2)` time.
    pub(crate) fn compute_cov_scaled(
        &mut self,
        inv_a: &[f64],
        g_mat: &[f64],
        scale: f64,
    ) -> Vec<f64> {
        let n = self.n;
        let m = n - 1;
        let q = 2 * n - 1;
        let (off_inv_b, off_inv_beta, _, _, off_work) = Self::offsets(n);
        let slab = self.slab.as_mut_slice();

        let inv_bm = slab[off_inv_b + m];
        let g_mm = g_mat[m * n + m];
        let c_u00 = inv_bm * inv_a[0] + g_mm * inv_bm * inv_bm;

        // Store `c_u0[i] = Cov_unscaled(u_i, u_0)` in `work[0..n]`.
        slab[off_work] = c_u00;
        for i in 1..n {
            let ki = m - i;
            slab[off_work + i] = g_mat[ki * n + m] * slab[off_inv_b + ki] * inv_bm;
        }

        let mut cov = vec![0.0; q * q];
        cov[0] = scale * c_u00;

        // Intercept / origin block.
        for i in 1..n {
            let c_ui0 = slab[off_work + i];
            let v0i = scale * (c_ui0 - c_u00);
            cov[i * q] = v0i;
            cov[i] = v0i;

            let ki = m - i;
            let inv_b_ki = slab[off_inv_b + ki];
            let diag_i = inv_b_ki * inv_a[i];
            for r in i..n {
                let kr = m - r;
                let diag = if i == r { diag_i } else { 0.0 };
                let c_uir = diag + g_mat[ki * n + kr] * inv_b_ki * slab[off_inv_b + kr];
                let val = scale * (c_uir - c_ui0 - slab[off_work + r] + c_u00);
                cov[i * q + r] = val;
                cov[r * q + i] = val;
            }
        }

        // Cross block between (intercept, origin_1..) and dev_1..
        for j in 1..n {
            let col = n + j - 1;
            let inv_bj = slab[off_inv_beta + j];
            let c_u0vj = -(g_mat[m * n + j] - g_mat[m * n + (j - 1)]) * inv_bm * inv_bj;
            let val0 = scale * c_u0vj;
            cov[col] = val0;
            cov[col * q] = val0;

            for i in 1..n {
                let ki = m - i;
                let c_uivj =
                    -(g_mat[ki * n + j] - g_mat[ki * n + (j - 1)]) * slab[off_inv_b + ki] * inv_bj;
                let val = scale * (c_uivj - c_u0vj);
                cov[i * q + col] = val;
                cov[col * q + i] = val;
            }
        }

        // Development block dev_1.. × dev_1..
        for a_idx in 1..n {
            let row = n + a_idx - 1;
            let inv_ba = slab[off_inv_beta + a_idx];
            for b_idx in a_idx..n {
                let col = n + b_idx - 1;
                let c_vab = (g_mat[a_idx * n + b_idx]
                    - g_mat[(a_idx - 1) * n + b_idx]
                    - g_mat[a_idx * n + (b_idx - 1)]
                    + g_mat[(a_idx - 1) * n + (b_idx - 1)])
                    * inv_ba
                    * slab[off_inv_beta + b_idx];
                let val = scale * c_vab;
                cov[row * q + col] = val;
                cov[col * q + row] = val;
            }
        }

        cov
    }

    /// Exact unscaled parameter estimation quadratic form `g_i^T (X^T W X)^{-1} g_i`
    /// for origin `i` under arbitrary rank-1 future expectations `mu_{i,j} = au_i * bv_j`
    /// in `O(n)` time and zero allocations.
    pub(crate) fn origin_param_quad_general(
        &self,
        inv_a: &[f64],
        origin: usize,
        r_i: f64,
        au_i: f64,
        bv: &[f64],
    ) -> f64 {
        if origin == 0 {
            return 0.0;
        }
        let n = self.n;
        let m = n - 1;
        let ki = m - origin;
        let (off_inv_b, off_inv_beta, off_inv_dt, off_gamma, _) = Self::offsets(n);
        let slab = self.slab.as_slice();

        let mut quad = (r_i * r_i) * slab[off_inv_b + ki] * inv_a[origin];
        let mut z_prev = 0.0;
        let start_idx = ki.saturating_sub(1);
        for idx in start_idx..m {
            let k = idx + 1;
            let gv_k = if k > ki {
                au_i * bv[k] * slab[off_inv_beta + k]
            } else {
                0.0
            };
            let gv_next = if k < m && k + 1 > ki {
                au_i * bv[k + 1] * slab[off_inv_beta + k + 1]
            } else {
                0.0
            };
            let gu_term = if m - k == origin {
                r_i * slab[off_inv_b + k]
            } else {
                0.0
            };
            let qt = gv_k - gv_next - gu_term;
            let z = if idx == start_idx {
                qt
            } else {
                qt + slab[off_gamma + idx - 1] * z_prev
            };
            quad += (z * z) * slab[off_inv_dt + idx];
            z_prev = z;
        }
        quad
    }

    /// Exact unscaled aggregate parameter estimation quadratic form
    /// `g_total^T (X^T W X)^{-1} g_total` in `O(n)` time and zero allocations.
    pub(crate) fn total_param_quad_general(
        &self,
        inv_a: &[f64],
        reserves: &[f64],
        au: &[f64],
        bv: &[f64],
    ) -> f64 {
        let n = self.n;
        let m = n - 1;
        let (off_inv_b, off_inv_beta, off_inv_dt, off_gamma, _) = Self::offsets(n);
        let slab = self.slab.as_slice();

        let mut quad = 0.0;
        for i in 1..n {
            let ki = m - i;
            quad += (reserves[i] * reserves[i]) * slab[off_inv_b + ki] * inv_a[i];
        }

        // `s_au_k = sum_{i = n - k}^{n - 1} au[i]` increases by `au[n - k]` each step.
        let mut s_au_k = 0.0;
        let mut z_prev = 0.0;
        for idx in 0..m {
            let k = idx + 1;
            s_au_k += au[n - k];
            let gv_k = s_au_k * bv[k] * slab[off_inv_beta + k];
            let gv_next = if k < m {
                let s_au_next = s_au_k + au[n - k - 1];
                s_au_next * bv[k + 1] * slab[off_inv_beta + k + 1]
            } else {
                0.0
            };
            let gu_term = reserves[m - k] * slab[off_inv_b + k];
            let qt = gv_k - gv_next - gu_term;
            let z = if idx == 0 {
                qt
            } else {
                qt + slab[off_gamma + idx - 1] * z_prev
            };
            quad += (z * z) * slab[off_inv_dt + idx];
            z_prev = z;
        }
        quad
    }

    #[inline]
    pub(crate) fn b_cum(&self, k: usize) -> f64 {
        self.slab.as_slice()[k]
    }

    #[inline]
    pub(crate) fn inv_b(&self, k: usize) -> f64 {
        self.slab.as_slice()[self.n + k]
    }

    #[inline]
    pub(crate) fn inv_beta(&self, j: usize) -> f64 {
        self.slab.as_slice()[2 * self.n + j]
    }

    #[inline]
    pub(crate) fn inv_d_tilde(&self, idx: usize) -> f64 {
        self.slab.as_slice()[3 * self.n + idx]
    }

    #[inline]
    pub(crate) fn gamma(&self, idx: usize) -> f64 {
        self.slab.as_slice()[3 * self.n + (self.n - 1) + idx]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dense Gauss-Jordan inverse for small SPD test matrices.
    fn invert_dense(mat: &[f64], dim: usize) -> Vec<f64> {
        let mut aug = vec![0.0; dim * 2 * dim];
        for r in 0..dim {
            for c in 0..dim {
                aug[r * 2 * dim + c] = mat[r * dim + c];
            }
            aug[r * 2 * dim + dim + r] = 1.0;
        }
        for col in 0..dim {
            let mut piv = col;
            for r in (col + 1)..dim {
                if aug[r * 2 * dim + col].abs() > aug[piv * 2 * dim + col].abs() {
                    piv = r;
                }
            }
            if piv != col {
                for c in 0..(2 * dim) {
                    aug.swap(col * 2 * dim + c, piv * 2 * dim + c);
                }
            }
            let diag = aug[col * 2 * dim + col];
            for c in 0..(2 * dim) {
                aug[col * 2 * dim + c] /= diag;
            }
            for r in 0..dim {
                if r == col {
                    continue;
                }
                let f = aug[r * 2 * dim + col];
                for c in 0..(2 * dim) {
                    aug[r * 2 * dim + c] -= f * aug[col * 2 * dim + c];
                }
            }
        }
        let mut inv = vec![0.0; dim * dim];
        for r in 0..dim {
            for c in 0..dim {
                inv[r * dim + c] = aug[r * 2 * dim + dim + c];
            }
        }
        inv
    }

    #[test]
    fn tridiagonal_matches_dense_normal_equations() {
        let n = 5;
        let q = 2 * n - 1;
        let a = [1.2, 2.5, 0.8, 3.1, 1.7];
        let b = [0.9, 1.4, 2.1, 0.6, 1.3];
        let inv_a: Vec<f64> = a.iter().map(|&v| 1.0 / v).collect();

        // Assemble dense corner-coded X^T W X.
        let mut xtwx = vec![0.0; q * q];
        for i in 0..n {
            for j in 0..(n - i) {
                let w = a[i] * b[j];
                let mut x = vec![0.0; q];
                x[0] = 1.0;
                if i > 0 {
                    x[i] = 1.0;
                }
                if j > 0 {
                    x[n + j - 1] = 1.0;
                }
                for r in 0..q {
                    for c in 0..q {
                        xtwx[r * q + c] += w * x[r] * x[c];
                    }
                }
            }
        }
        let inv = invert_dense(&xtwx, q);

        let mut fac = TridiagonalRank1Factor::new(n);
        assert!(fac.refactor(&a, &b));

        // 1. solve_uv reproduces (u, v) from known RHS.
        let u_true = [0.3, -0.5, 0.8, -0.2, 1.1];
        let v_true = [0.0, 0.4, -0.7, 0.2, -0.9];
        let mut ru = vec![0.0; n];
        let mut rv = vec![0.0; n];
        for i in 0..n {
            for j in 0..(n - i) {
                let w = a[i] * b[j];
                let eta = u_true[i] + v_true[j];
                ru[i] += w * eta;
                rv[j] += w * eta;
            }
        }
        let mut u_out = vec![0.0; n];
        let mut v_out = vec![0.0; n];
        fac.solve_uv(&a, &ru, &rv, &mut u_out, &mut v_out);
        for i in 0..n {
            assert!((u_out[i] - u_true[i]).abs() < 1e-12);
            assert!((v_out[i] - v_true[i]).abs() < 1e-12);
        }

        // 2. Green's function clears dirty border, and leverages match dense X (X^T W X)^{-1} X^T W.
        let mut g_mat = vec![999.0; n * n];
        fac.compute_g_mat_into(&mut g_mat);
        for k in 0..n {
            assert_eq!(g_mat[k], 0.0);
            assert_eq!(g_mat[k * n], 0.0);
        }
        let leverages = fac.compute_leverages(&a, &b, &g_mat);
        assert!((leverages.iter().sum::<f64>() - q as f64).abs() < 1e-11);
        let mut idx = 0;
        for i in 0..n {
            for j in 0..(n - i) {
                let mut x = vec![0.0; q];
                x[0] = 1.0;
                if i > 0 {
                    x[i] = 1.0;
                }
                if j > 0 {
                    x[n + j - 1] = 1.0;
                }
                let mut quad = 0.0;
                for r in 0..q {
                    for c in 0..q {
                        quad += x[r] * inv[r * q + c] * x[c];
                    }
                }
                let h_dense = a[i] * b[j] * quad;
                assert!((leverages[idx] - h_dense).abs() < 1e-11);
                idx += 1;
            }
        }

        // 3. Scaled covariance matches scale * (X^T W X)^{-1}.
        let scale = 2.75;
        let cov = fac.compute_cov_scaled(&inv_a, &g_mat, scale);
        for k in 0..(q * q) {
            assert!((cov[k] - scale * inv[k]).abs() < 1e-11);
        }

        // 4. Origin and aggregate parameter quadratic forms match g^T (X^T W X)^{-1} g.
        let au = [10.0, 12.0, 15.0, 11.0, 14.0];
        let bv = [1.0, 0.8, 0.5, 0.3, 0.2];
        let mut reserves = vec![0.0; n];
        let mut g_total = vec![0.0; q];
        for i in 1..n {
            let mut g_i = vec![0.0; q];
            for j in (n - i)..n {
                let mu = au[i] * bv[j];
                reserves[i] += mu;
                g_i[0] += mu;
                g_i[i] += mu;
                g_i[n + j - 1] += mu;
                g_total[0] += mu;
                g_total[i] += mu;
                g_total[n + j - 1] += mu;
            }
            let mut dense_q = 0.0;
            for r in 0..q {
                for c in 0..q {
                    dense_q += g_i[r] * inv[r * q + c] * g_i[c];
                }
            }
            let fast_q = fac.origin_param_quad_general(&inv_a, i, reserves[i], au[i], &bv);
            assert!((fast_q - dense_q).abs() < 1e-10);
        }
        let mut dense_total = 0.0;
        for r in 0..q {
            for c in 0..q {
                dense_total += g_total[r] * inv[r * q + c] * g_total[c];
            }
        }
        let fast_total = fac.total_param_quad_general(&inv_a, &reserves, &au, &bv);
        assert!((fast_total - dense_total).abs() < 1e-10);
    }

    #[test]
    fn refactor_rejects_subnormal_b0_and_invalid_weights() {
        let mut fac = TridiagonalRank1Factor::new(4);
        let a = [1.0, 1.0, 1.0, 1.0];
        assert!(!fac.refactor(&a, &[1e-320, 1.0, 1.0, 1.0]));
        assert!(!fac.refactor(&a, &[0.0, 1.0, 1.0, 1.0]));
        assert!(!fac.refactor(&a, &[f64::NAN, 1.0, 1.0, 1.0]));
        assert!(!fac.refactor(&[-1.0, 1.0, 1.0, 1.0], &[1.0, 1.0, 1.0, 1.0]));
    }
}
