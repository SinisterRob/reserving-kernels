# Actuarial sources

Choose a topic. Method links open full references. **View** opens the Rust file.

[README](../README.md) · [Worked example](examples/mack-chain-ladder-raa.md) · [Benchmark tests](../tests/source_benchmarks.rs) · [Rust modules](../src/lib.rs)

<a name="primary-actuarial-source-documents--traceability"></a><a name="contents"></a>

<details>
<summary><a name="1-loss-development--deterministic-point-estimators"></a><strong>Deterministic reserves</strong> · Chain ladder, BF, Benktander, Cape Cod</summary>

| Method | Source | Rust |
| --- | --- | --- |
| [Born&shy;huetter–Fer&shy;guson](#user-content-ref-bornhuetter-ferguson) | BF (1972) | [View](../src/deterministic/bf.rs "src/deterministic/bf.rs") |
| [Benk&shy;tander](#user-content-ref-benktander) | Mack (2000) | [View](../src/deterministic/benktander.rs "src/deterministic/benktander.rs") |
| [Cape Cod](#user-content-ref-cape-cod) | Stanard (1985) | [View](../src/deterministic/cape_cod.rs "src/deterministic/cape_cod.rs") |
| [Least squares](#user-content-ref-least-squares-development) | Brosius (1993) | [View](../src/deterministic/brosius.rs "src/deterministic/brosius.rs") |
| [Munich chain ladder](#user-content-ref-munich-chain-ladder) | Quarg & Mack (2004) | [View](../src/deterministic/munich_chain_ladder.rs "src/deterministic/munich_chain_ladder.rs") |
| [US Industry Auto](#user-content-ref-us-industry-auto-examples) | Friedland (2010) | [View](../src/deterministic/chain_ladder.rs "src/deterministic/chain_ladder.rs") |

<details>
<summary>Browse all 6 references</summary>

<blockquote>

<details>
<summary><a name="bornhuetter--ferguson-1972"></a><strong>Bornhuetter–Ferguson</strong> · Bornhuetter &amp; Ferguson (1972)</summary>

<a name="ref-bornhuetter-ferguson"></a>

R. L. Bornhuetter & R. E. Ferguson, *"The Actuary and IBNR"*, *Proceedings of the Casualty Actuarial Society (PCAS)*, Vol. LIX (1972), pp. 181–195.

**Implementation** · [`src/deterministic/bf.rs`](../src/deterministic/bf.rs)

**Formulation** · $`R_i = (1 - \text{CDF}_{d_i}^{-1}) E_i`$, $`U_i = C_{i,d_i} + R_i`$

**Verification**

- Friedland (2010) US Industry Auto 10×10
- Exact reduction to Chain Ladder when $`E_i = U_i^{\text{CL}}`$

</details>

<details>
<summary><a name="benktander-1976--hovinen-1981--mack-2000"></a><strong>Benktander</strong> · Benktander (1976) / Hovinen (1981) / Mack (2000)</summary>

<a name="ref-benktander"></a>

- G. Benktander, *"An Approach to Credibility in Calculating IBNR for Casualty Excess Reinsurance"*, *Actuarial Review* (1976).
- E. Hovinen, *"Additive and Continuous IBNR"*, *ASTIN Colloquium* (1981).
- T. Mack, *"Credible Claims Reserve: The Benktander Method"*, *ASTIN Bulletin*, Vol. 30, No. 2 (2000), pp. 333–347.

**Implementation** · [`src/deterministic/benktander.rs`](../src/deterministic/benktander.rs)

**Formulation** · Theorem 1 closed-form $`m`$-iteration recursion $`U_i^{(m)} = (1 - q_i^m) U_i^{\text{CL}} + q_i^m E_i`$; Theorem 3 CL/BF reserve credibility weight $`c_i^* = p_i / (p_i + t_i)`$ (`mack_optimal_credibility`) and equivalent CL/a priori ultimate weight $`Z_i^* = p_i + (1 - p_i) c_i^*`$ (`mack_optimal_ultimate_credibility`)

**Verification**

- *Analytical identity* (`benktander::tests`): BF ($`m = 1`$), Benktander ($`m = 2`$), CL ($`m \to \infty`$), and CL/BF vs. CL/a priori blend equivalence
- *Published reproduction* (`source_benchmarks::friedland_2010_*`): Friedland (2010) US Industry Auto 10×10

</details>

<details>
<summary><a name="bühlmann-1983--stanard-1985"></a><strong>Cape Cod</strong> · Bühlmann (1983) / Stanard (1985)</summary>

<a name="ref-cape-cod"></a>

J. N. Stanard, *"A Simulation Test of Prediction Errors of Loss Reserve Estimation Techniques"*, *PCAS*, Vol. LXXII (1985), pp. 124–148.

**Implementation** · [`src/deterministic/cape_cod.rs`](../src/deterministic/cape_cod.rs), [`src/diagnostics/cape_cod_diagnostics.rs`](../src/diagnostics/cape_cod_diagnostics.rs)

**Formulation** · Used-up premium $`P_i \cdot p_{d_i}`$, $`\text{ELR} = \sum C_{i,d_i} / \sum (P_i p_{d_i})`$, leave-one-out leverage & Herfindahl concentration

**Verification** · *Published reproduction*: Friedland (2010) US Industry Auto 10×10

</details>

<details>
<summary><a name="brosius-1993"></a><strong>Least-squares development</strong> · Brosius (1993)</summary>

<a name="ref-least-squares-development"></a>

E. Brosius, *"Loss Development Using Credibility"*, Casualty Actuarial Society Study Note (1993).

**Implementation** · [`src/deterministic/brosius.rs`](../src/deterministic/brosius.rs)

**Formulation** · Two-pass centered OLS $`C_{i,j+1} = a_j + b_j C_{i,j}`$ and credibility weight $`Z_j = b_j \bar{x}_j / \bar{y}_j`$

**Verification** · *Analytical identity*: Exact OLS & column-sum reproduction tests

</details>

<details>
<summary><a name="quarg--mack-2004--2008"></a><strong>Munich chain ladder</strong> · Quarg &amp; Mack (2004 / 2008)</summary>

<a name="ref-munich-chain-ladder"></a>

G. Quarg & T. Mack, *"Munich Chain Ladder: A Reserving Method that Reduces the Gap between IBNR Projections Based on Paid Losses and IBNR Projections Based on Incurred Losses"*, *Blätter der DGVFM*, Vol. 26, No. 4 (2004), pp. 597–630; English reprint in *Variance*, Vol. 2, No. 2 (2008), pp. 266–299.

**Implementation** · [`src/deterministic/munich_chain_ladder.rs`](../src/deterministic/munich_chain_ladder.rs)

**Formulation** · Paid/Incurred ratios $`q_k, q_k^{-1}`$, conditional scales $`\tau_k^P, \tau_k^I`$, residual slopes $`\lambda^P, \lambda^I`$, bivariate recursive projection

**Verification**

- *Published reproduction* (`source_benchmarks::quarg_mack_2004_and_sherman_1984_tail_benchmarks`, `munich_chain_ladder::tests`): Quarg & Mack (2004) 7×7 ($`\lambda^P = 0.6360`$, $`\lambda^I = 0.4362`$, >90% gap reduction on youngest origin)
- *Smoke check*: Friedland US Industry Auto positivity

</details>

<details>
<summary><a name="friedland-2010"></a><strong>US Industry Auto examples</strong> · Friedland (2010)</summary>

<a name="ref-us-industry-auto-examples"></a>

J. Friedland, *Estimating Unpaid Claims Using Basic Techniques*, Casualty Actuarial Society (2010), Ch. 7–10, 12–13.

**Implementation** · [`src/deterministic/ldf.rs`](../src/deterministic/ldf.rs), [`src/deterministic/chain_ladder.rs`](../src/deterministic/chain_ladder.rs), [`src/deterministic/bf.rs`](../src/deterministic/bf.rs), [`src/deterministic/cape_cod.rs`](../src/deterministic/cape_cod.rs), [`src/deterministic/benktander.rs`](../src/deterministic/benktander.rs), [`src/deterministic/case_outstanding.rs`](../src/deterministic/case_outstanding.rs), [`src/deterministic/incremental_additive.rs`](../src/deterministic/incremental_additive.rs), [`src/diagnostics/paid_incurred_reconciliation.rs`](../src/diagnostics/paid_incurred_reconciliation.rs)

**Verification** · *Published reproduction*: US Industry Auto 10×10 Paid, Reported, and Earned Premium triangles

</details>

</blockquote>

</details>

</details>

<details>
<summary><a name="2-stochastic-reserving-diagnostics--tail-extrapolation"></a><strong>Stochastic reserves</strong> · Mack, diagnostics, bootstrap and tails</summary>

| Method | Source | Rust |
| --- | --- | --- |
| [Mack stand&shy;ard errors](#user-content-ref-chain-ladder-standard-errors) | Mack (1993) | [View](../src/stochastic/mack.rs "src/stochastic/mack.rs") |
| [Mack diag&shy;nostics](#user-content-ref-correlation-and-calendar-tests) | Mack (1994) | [View](../src/diagnostics/mack_tests.rs "src/diagnostics/mack_tests.rs") |
| [Tail un&shy;cer&shy;tainty](#user-content-ref-tail-uncertainty) | Mack (1999) | [View](../src/stochastic/mack.rs "src/stochastic/mack.rs") |
| [ODP boot&shy;strap](#user-content-ref-odp-bootstrap) | England & Verrall (1999) | [View](../src/stochastic/bootstrap_odp.rs "src/stochastic/bootstrap_odp.rs") |
| [Lev&shy;erage and re&shy;siduals](#user-content-ref-leverage-and-residual-adjustments) | Shapland (2016) | [View](../src/stochastic/bootstrap_odp.rs "src/stochastic/bootstrap_odp.rs") |
| [Tail factors](#user-content-ref-tail-factors) | Sherman (1984) | [View](../src/deterministic/tail.rs "src/deterministic/tail.rs") |

<details>
<summary>Browse all 6 references</summary>

<blockquote>

<details>
<summary><a name="mack-1993"></a><strong>Chain-ladder standard errors</strong> · Mack (1993)</summary>

<a name="ref-chain-ladder-standard-errors"></a>

T. Mack, *"Distribution-Free Calculation of the Standard Error of Chain Ladder Reserve Estimates"*, *ASTIN Bulletin*, Vol. 23, No. 2 (1993), pp. 213–225.

**Implementation** · [`src/stochastic/mack.rs`](../src/stochastic/mack.rs), [`src/diagnostics/mack_diagnostics.rs`](../src/diagnostics/mack_diagnostics.rs)

**Formulation** · $`\hat{\sigma}_k^2`$, min-rule tail link extrapolation, Theorem 3 / Eq. 7 (origin MSE) & Eq. 15 (aggregate MSE with shared-link covariance starting at older origin $`n - 1 - i`$)

**Verification**

- `RAA` 10×10 (`R = 52,135.23`, `SE = 26,909.01`)
- `GenIns` 10×10 (`R = 18,680,855.61`, `SE = 2,447,094.86`)

</details>

<details>
<summary><a name="mack-1994"></a><strong>Correlation and calendar tests</strong> · Mack (1994)</summary>

<a name="ref-correlation-and-calendar-tests"></a>

T. Mack, *"Measuring the Variability of Chain Ladder Reserve Estimates"*, *CAS Spring Forum* (1994), pp. 101–182.

**Implementation** · [`src/diagnostics/mack_tests.rs`](../src/diagnostics/mack_tests.rs)

**Formulation** · Appendix G weighted Spearman adjacent-factor correlation test ($`T_k, T, \text{Var}(T)`$) and Appendix H calendar-year Small/Large exact binomial test ($`Z_d, \mathbb{E}[Z_d], \text{Var}(Z_d)`$)

**Verification** · Exact binomial moment tables ($`n = 1\text{–}4`$), calendar-shock detection, `RAA` diagnostics

</details>

<details>
<summary><a name="mack-1999"></a><strong>Tail uncertainty</strong> · Mack (1999)</summary>

<a name="ref-tail-uncertainty"></a>

T. Mack, *"The Standard Error of Chain Ladder Reserve Estimates: Recursive Calculation and Inclusion of a Tail Factor"*, *ASTIN Bulletin*, Vol. 29, No. 2 (1999), pp. 361–366.

**Implementation** · [`src/stochastic/mack.rs`](../src/stochastic/mack.rs) (`MackTailSpec`, `analyze_with_tail_uncertainty`), [`src/deterministic/tail.rs`](../src/deterministic/tail.rs) (`estimate_mack_tail_spec`)

**Formulation** · Eq. 4 recursive tail variance and cross-origin tail estimation covariance

**Verification** · `RAA` 10×10 with fixed vs. stochastic tail factor (including origin-0 tail uncertainty)

</details>

<details>
<summary><a name="renshaw--verrall-1998--england--verrall-1999-2002"></a><strong>ODP bootstrap</strong> · Renshaw &amp; Verrall (1998) / England &amp; Verrall (1999, 2002)</summary>

<a name="ref-odp-bootstrap"></a>

- A. E. Renshaw & R. J. Verrall, *"A Stochastic Model Underlying the Chain-Ladder Technique"*, *British Actuarial Journal*, Vol. 4, No. 4 (1998), pp. 903–923.
- P. D. England & R. J. Verrall, *"Analytic and Bootstrap Estimates of Prediction Errors in Claims Reserving"*, *Insurance: Mathematics and Economics*, Vol. 25, No. 3 (1999), pp. 281–293.
- P. D. England & R. J. Verrall, *"Stochastic Claims Reserving in General Insurance"*, *British Actuarial Journal*, Vol. 8, No. 3 (2002), pp. 443–518.

**Implementation** · [`src/stochastic/bootstrap_odp.rs`](../src/stochastic/bootstrap_odp.rs)

**Formulation** · Exact ODP GLM MLE via backward chain-ladder recursion (Renshaw & Verrall 1998 equivalence), Pearson dispersion $`\hat{\phi}`$, analytic GLM covariance prediction error, degrees-of-freedom residual scaling $`\sqrt{N / (N - p)}`$, Gamma & scaled-ODP process variance

**Verification**

- *Published reproduction*: Taylor & Ashe (1983) `GenIns` 10×10 (`R = 18,680,856`, $`\hat{\phi} = 52{,}601.36`$, analytic PE `2,945,646` = `15.8%` CoV, bootstrap CoV ≈ `15.8%–16.5%`)
- *Analytical identity*: Deterministic 12×12 ODP golden fixture (`R = 2,912,230.61`, $`\hat{\phi} = 0`$)

</details>

<details>
<summary><a name="shapland-2016"></a><strong>Leverage and residual adjustments</strong> · Shapland (2016)</summary>

<a name="ref-leverage-and-residual-adjustments"></a>

M. R. Shapland, *Using the ODP Bootstrap Model: A Practitioner's Guide*, Casualty Actuarial Society Monograph No. 4 (2016).

**Implementation** · [`src/stochastic/bootstrap_odp.rs`](../src/stochastic/bootstrap_odp.rs)

**Formulation** · Exact GLM hat-matrix diagonal leverages $`h_{ii}`$ ($`O(n^2)`$ tridiagonal Green's-function Schur complement of $`X^\top W X`$ on full triangles; $`O(n^3)`$ SPD-inverse fallback), mutually exclusive leverage adjustment $`r_H = r / \sqrt{1 - h_{ii}}`$, exclusion of structurally saturated corners ($`1 - h_{ii} \approx 0`$), optional centering, exact additive origin-level process sampling with reflection, explicit failed-iteration tracking

**Verification** · *Analytical identity & published reproduction*: `GenIns` 10×10 ($`\sum h_{ii} = 19.0`$, corners `(0, 9)` and `(9, 0)` saturated at `1.0`, Shapland bootstrap convergence)

</details>

<details>
<summary><a name="sherman-1984--cas-tfwp-2013"></a><strong>Tail factors</strong> · Sherman (1984) &amp; CAS TFWP (2013)</summary>

<a name="ref-tail-factors"></a>

- R. E. Sherman, *"Extrapolating, Smoothing, and Interpolating Development Factors"*, *PCAS*, Vol. LXXI (1984), pp. 122–155.
- CAS Tail Factor Working Party, *"The Estimation of Loss Development Tail Factors: A Summary Report"*, *CAS E-Forum*, Fall 2013.

**Implementation** · [`src/deterministic/tail.rs`](../src/deterministic/tail.rs)

**Formulation** · Bondy, Generalized Bondy (exact profile least squares), Exponential Decay, Inverse Power Curve, and Weibull tail curves

**Verification**

- *Published reproduction*: `RAA` Bondy (`1.0092`) & Generalized Bondy (`b = 0.4845`, `tail = 1.0031`)
- `tail_sample` Paid Exponential (`1.0324`) & Inverse Power (`1.3615`)

</details>

</blockquote>

</details>

</details>

<details>
<summary><a name="3-dependence-severity-layering--risk-measures"></a><strong>Dependence and risk</strong> · Copulas, severity layers, VaR and TVaR</summary>

| Method | Source | Rust |
| --- | --- | --- |
| [Rank corre&shy;lation](#user-content-ref-rank-correlation) | Iman & Conover (1982) | [View](../src/capital/dependence.rs "src/capital/dependence.rs") |
| [Joint boot&shy;strap](#user-content-ref-synchronized-bootstrap) | Kirschner et al. (2002) | [View](../src/capital/dependence.rs "src/capital/dependence.rs") |
| [Severity and excess layers](#user-content-ref-severity-and-excess-layers) | Klugman et al. (5th ed.) | [View](../src/excess/severity.rs "src/excess/severity.rs") |
| [VaR, TVaR and RVaR](#user-content-ref-var-tvar-and-rvar) | CAS Mon&shy;ograph 15 | [View](../src/capital/reserve_distribution.rs "src/capital/reserve_distribution.rs") |
| [Copula simu&shy;lation](#user-content-ref-copula-simulation) | McNeil (2008) | [View](../src/capital/copulas.rs "src/capital/copulas.rs") |

<details>
<summary>Browse all 5 references</summary>

<blockquote>

<details>
<summary><a name="iman--conover-1982--mildenhall-2006"></a><strong>Rank correlation</strong> · Iman &amp; Conover (1982) / Mildenhall (2006)</summary>

<a name="ref-rank-correlation"></a>

- R. L. Iman & W. J. Conover, *"A Distribution-Free Approach to Inducing Rank Correlation Among Input Variables"*, *Comm. Stat. — Sim. Comp.*, Vol. 11, No. 3 (1982), pp. 311–334.
- S. J. Mildenhall, *"Correlation and Aggregate Loss Distributions With an Emphasis on the Iman–Conover Method"*, *CAS Winter Forum* (2006), pp. 43–82.

**Implementation** · [`src/capital/dependence.rs`](../src/capital/dependence.rs) (`iman_conover`)

**Formulation** · Van der Waerden normal scores, Cholesky factorization $`E = F^\top F,\; S = C^\top C`$, triangular solve $`F A = C`$, whole-scenario permutations preserving exact empirical marginals, Spearman/Kendall copula conversions

**Verification** · *Analytical identity*: Exact marginal multiset preservation, permutation coherence, achieved Spearman correlation within Monte Carlo tolerance, non-PD matrix rejection

</details>

<details>
<summary><a name="kirschner-kerley--isaacs-2002"></a><strong>Synchronized bootstrap</strong> · Kirschner, Kerley &amp; Isaacs (2002)</summary>

<a name="ref-synchronized-bootstrap"></a>

G. S. Kirschner, C. Kerley & B. Isaacs, *"Two Approaches to Calculating Correlated Reserve Indications Across Multiple Lines of Business"*, *CAS Forum* (2002), pp. 211–246.

**Implementation** · [`src/capital/dependence.rs`](../src/capital/dependence.rs) (`synchronized_odp_bootstrap`)

**Formulation** · Joint coordinate residual resampling across aligned multi-line triangles with diversification and empirical correlation reporting

**Verification** · *Analytical identity & smoke check*: Comonotonic line dependence test and Friedland Paid/Reported synchronized bootstrap

</details>

<details>
<summary><a name="klugman-panjer--willmot--miccolis-1977--lee-1988--keatinge-1999"></a><strong>Severity and excess layers</strong> · Klugman, Panjer &amp; Willmot / Miccolis (1977) / Lee (1988) / Keatinge (1999)</summary>

<a name="ref-severity-and-excess-layers"></a>

- S. A. Klugman, H. H. Panjer & G. E. Willmot, *Loss Models: From Data to Decisions* (5th ed.), Appendix A.
- R. S. Miccolis, *"On the Theory of Increased Limits and Excess of Loss Pricing"*, *PCAS*, Vol. LXIV (1977), pp. 27–59.
- Y.-S. Lee, *"The Mathematics of Excess of Loss Coverages and Retrospective Rating — A Graphical Approach"*, *PCAS*, Vol. LXXV (1988), pp. 49–77.
- C. L. Keatinge, *"Modeling Losses with the Mixed Exponential Distribution"*, *PCAS*, Vol. LXXXVI (1999), pp. 654–698.

**Implementation** · [`src/excess/severity.rs`](../src/excess/severity.rs), [`src/excess/excess_layers.rs`](../src/excess/excess_layers.rs)

**Formulation** · Exact closed-form LEV $`\mathbb{E}[X \wedge L]`$, survival, PDF, layer expected loss, and excess ratios for Lognormal, Pareto Type II (Lomax), Single-Parameter Pareto, Exponential, Mixed Exponential, and GPD

**Verification** · *Analytical identity*: Numerical survival-integral verification $`\int_0^L S(x)\,dx`$ across all 6 parametric families and layer sum conservation identities

</details>

<details>
<summary><a name="cas-monograph-no-15-mildenhall--major"></a><strong>VaR, TVaR and RVaR</strong> · CAS Monograph No. 15 (Mildenhall &amp; Major)</summary>

<a name="ref-var-tvar-and-rvar"></a>

S. J. Mildenhall & J. A. Major, *Introduction to Capital Modeling and Portfolio Management*, Casualty Actuarial Society Monograph No. 15, §§3.2–3.4.

**Implementation** · [`src/capital/reserve_distribution.rs`](../src/capital/reserve_distribution.rs)

**Formulation** · Algorithm 3.4.2 (`var_least`), coherent Algorithm 3.4.3 (`tvar_coherent`), and Range VaR (`rvar`, Cont et al. 2010; general RVaR is not subadditive)

**Verification**

- *Published reproduction & analytical identity*: CAS Monograph No. 15 §3.2 discrete subadditivity example ($`\text{TVaR}_{0.90} = 5 + 5 = 10`$ vs. non-subadditive $`\text{VaR}_{0.90} = 0 + 0 < 10`$)
- Portfolio bootstrap TVaR subadditivity check

</details>

<details>
<summary><a name="chambers-mallows--stuck-1976--mcneil-2008"></a><strong>Copula simulation</strong> · Chambers, Mallows &amp; Stuck (1976) / McNeil (2008)</summary>

<a name="ref-copula-simulation"></a>

- J. M. Chambers, C. L. Mallows & B. W. Stuck, *"A Method for Simulating Stable Random Variables"*, *JASA*, Vol. 71, No. 354 (1976), pp. 340–344.
- A. J. McNeil, *"Sampling Nested Archimedean Copulas"*, *Journal of Statistical Computation and Simulation*, Vol. 78, No. 6 (2008), pp. 567–581.

**Implementation** · [`src/capital/copulas.rs`](../src/capital/copulas.rs)

**Formulation** · Multivariate Student-$`t`$ copula with Jacobi spectral non-PSD repair and Lentz incomplete-beta CDF; $`d`$-dimensional Clayton (Gamma frailty) and Gumbel (log-domain CMS positive $`\alpha`$-stable frailty) Marshall–Olkin copulas; two-level Gumbel HAC enforcing $`\theta_{\text{parent}} \le \theta_{\text{child}}`$

**Verification** · *Analytical identity* (`copulas::tests`): Exact tail-dependence coefficients ($`\lambda_U^{\text{Gumbel}}(2) = 2 - \sqrt{2}`$, $`\lambda^{\text{t}}(4, 0.5) = 0.25317`$), KS uniform marginal tests, non-PSD SPD repair, and HAC nesting/cluster ordering

</details>

</blockquote>

</details>

</details>

<details>
<summary><a name="4-operational-adjustments--generalized-deterministic-methods"></a><strong>Operational adjustments</strong> · Settlement patterns, expenses, frequency and severity</summary>

| Method | Source | Rust |
| --- | --- | --- |
| [Case and paid losses](#user-content-ref-case-reserves-and-settlement-rates) | Berquist & Sherman (1977) | [View](../src/deterministic/berquist_sherman.rs "src/deterministic/berquist_sherman.rs") |
| [Gener&shy;alized Cape Cod](#user-content-ref-generalized-cape-cod) | Gluck (1997) | [View](../src/deterministic/generalized_cape_cod.rs "src/deterministic/generalized_cape_cod.rs") |
| [Loss adjust&shy;ment ex&shy;penses](#user-content-ref-loss-adjustment-expenses) | Kittel (1981) | [View](../src/deterministic/lae.rs "src/deterministic/lae.rs") |
| [Fre&shy;quency and severity](#user-content-ref-frequency-and-severity) | Adler & Kline (1988) | [View](../src/deterministic/freq_sev.rs "src/deterministic/freq_sev.rs") |

<details>
<summary>Browse all 4 references</summary>

<blockquote>

<details>
<summary><a name="berquist--sherman-1977"></a><strong>Case reserves and settlement rates</strong> · Berquist &amp; Sherman (1977)</summary>

<a name="ref-case-reserves-and-settlement-rates"></a>

J. R. Berquist & R. E. Sherman, *"Loss Reserve Adequacy Testing: A Comprehensive, Systematic Approach"*, *PCAS*, Vol. LXIV (1977), pp. 123–184.

**Implementation** · [`src/deterministic/berquist_sherman.rs`](../src/deterministic/berquist_sherman.rs)

**Formulation** · Case reserve adequacy adjustment via exponential severity trend $`S_{i,j} = S_{i_{\max},j}\, e^{-r(i_{\max}-i)}`$ and paid disposal-rate adjustment via piecewise-linear or exponential interpolation of closed-claim ratios

**Verification**

- Friedland (2010) Ch. 13 Berquist–Sherman paid/case-adjusted triangles
- Synthetic case-strengthening and settlement-speedup bias removal

</details>

<details>
<summary><a name="gluck-1997"></a><strong>Generalized Cape Cod</strong> · Gluck (1997)</summary>

<a name="ref-generalized-cape-cod"></a>

S. M. Gluck, *"Balancing Development and Trend in Loss Reserve Analysis"*, *PCAS*, Vol. LXXXIV (1997), pp. 482–532.

**Implementation** · [`src/deterministic/generalized_cape_cod.rs`](../src/deterministic/generalized_cape_cod.rs)

**Formulation** · Decay-weighted Cape Cod $`\text{ELR}_i = \frac{\sum_k w_{i,k} C_{k,d_k}}{\sum_k w_{i,k} P_k p_{d_k}}`$ with geometric decay $`w_{i,k} = \delta^{\lvert i - k\rvert}`$ ($`\delta \in (0, 1]`$) and optional loss-trend factors

**Verification**

- Exact reduction to standard Cape Cod ($`\delta = 1`$) and Chain Ladder ($`\delta \to 0^+`$)
- Friedland (2010) Ch. 10 US Industry Auto 10×10

</details>

<details>
<summary><a name="kittel-1981--johnson-1989--mango--allen-1995"></a><strong>Loss adjustment expenses</strong> · Kittel (1981) / Johnson (1989) / Mango &amp; Allen (1995)</summary>

<a name="ref-loss-adjustment-expenses"></a>

- J. Kittel, *"Unallocated Loss Adjustment Expense Reserves in an Inflationary Economic Environment"*, *CAS Discussion Paper Program* (1981).
- W. A. Johnson, *"Determination of Outstanding Liabilities for Unallocated Loss Adjustment Expenses"*, *PCAS*, Vol. LXXVI (1989).
- D. F. Mango & C. M. Allen, *"Smoothing the Paid-to-Paid ULAE Method"*, *CAS Forum* (1995).

**Implementation** · [`src/deterministic/lae.rs`](../src/deterministic/lae.rs)

**Formulation** · Classical paid-to-paid ULAE, Kittel incurred/paid effort-weighted denominator, Mango–Allen expected-emergence smoothing, Johnson claim-count ULAE with inflation, paid-to-paid ALAE ratio triangles, and Clark (2003) ALAE ODP-MLE

**Verification** · *Published reproduction & synthetic recovery* (`lae::tests`): Exact Kittel (1981) 50/50 vs. growth-adjusted reserve (`71.50` vs. `65.00`), Johnson (1989) 2-yr count runoff (`170.10`), and synthetic Clark ALAE Loglogistic MLE recovery

</details>

<details>
<summary><a name="adler--kline-1988--wright-1990"></a><strong>Frequency and severity</strong> · Adler &amp; Kline (1988) / Wright (1990)</summary>

<a name="ref-frequency-and-severity"></a>

- M. Adler & C. D. Kline, *"Evaluating Bodily Injury Liabilities Using a Claims Closure Model"*, *CAS Discussion Paper Program* (1988); Friedland (2010) Ch. 11.
- T. S. Wright, *"A Stochastic Method for Claims Reserving in General Insurance"*, *JIA*, Vol. 117, No. 3 (1990), pp. 677–731.

**Implementation** · [`src/deterministic/freq_sev.rs`](../src/deterministic/freq_sev.rs)

**Formulation** · Adler–Kline / Friedland Method 2 monotone disposal rates × trended incremental paid-per-closed-claim severity with exact count conservation; Wright operational-time Gamma log-link Hoerl GLM via pure-Rust IRLS

**Verification** · *Published reproduction & synthetic recovery* (`freq_sev::tests`): Exact Adler–Kline 3×3 benchmark (`R = 203,280.00`) and exact synthetic Wright operational-time parameter recovery under varying settlement speeds

</details>

</blockquote>

</details>

</details>

<details>
<summary><a name="5-advanced-stochastic-reserving--1-year-solvency-horizon"></a><strong>Advanced reserving</strong> · One-year risk, growth curves, GLMs and Bayesian models</summary>

| Method | Source | Rust |
| --- | --- | --- |
| [Growth curve fitting](#user-content-ref-growth-curve-fitting) | Clark (2003) | [View](../src/stochastic/clark_mle.rs "src/stochastic/clark_mle.rs") |
| [BF pre&shy;diction error](#user-content-ref-bornhuetter-ferguson-prediction-error) | Mack (2008) | [View](../src/stochastic/mack_bf.rs "src/stochastic/mack_bf.rs") |
| [One-year CDR](#user-content-ref-claims-development-result) | Merz & Wüthrich (2008) | [View](../src/stochastic/merz_wuthrich.rs "src/stochastic/merz_wuthrich.rs") |
| [Paid-incurred chain](#user-content-ref-paid-incurred-chain) | Merz & Wüthrich (2010) | [View](../src/stochastic/paid_incurred_chain.rs "src/stochastic/paid_incurred_chain.rs") |
| [Prob&shy;abilistic trend family](#user-content-ref-probabilistic-trend-family) | Barnett & Zehn&shy;wirth (2000) | [View](../src/stochastic/ptf_regression.rs "src/stochastic/ptf_regression.rs") |
| [Gener&shy;alized linear models](#user-content-ref-generalized-linear-models) | Taylor & McGuire (2016) | [View](../src/stochastic/glm_reserving.rs "src/stochastic/glm_reserving.rs") |
| [Bayesian chain ladder](#user-content-ref-bayesian-chain-ladder) | Meyers (2015) | [View](../src/stochastic/bayesian_reserving.rs "src/stochastic/bayesian_reserving.rs") |

<details>
<summary>Browse all 7 references</summary>

<blockquote>

<details>
<summary><a name="clark-2003"></a><strong>Growth curve fitting</strong> · Clark (2003)</summary>

<a name="ref-growth-curve-fitting"></a>

D. R. Clark, *"LDF Curve-Fitting and Stochastic Reserving: A Maximum Likelihood Approach"*, *CAS Fall Forum* (2003), pp. 41–92.

**Implementation** · [`src/stochastic/clark_mle.rs`](../src/stochastic/clark_mle.rs)

**Formulation** · Parametric growth curves $`G(x) = \frac{x^\omega}{x^\omega + \theta^\omega}`$ (Loglogistic) and $`G(x) = 1 - e^{-(x/\theta)^\omega}`$ (Weibull); ODP profile MLE via damped Newton–Raphson; parameter variance via inverse Fisher information $`\sigma^2 \mathbf{I}(\hat{\theta})^{-1}`$

**Verification** · Clark (2003) `GenIns` 10×10 LDF & Cape Cod benchmarks (Loglogistic & Weibull reserves, SEs, scale invariance, synthetic recovery)

</details>

<details>
<summary><a name="mack-2008--erratum"></a><strong>Bornhuetter–Ferguson prediction error</strong> · Mack (2008 &amp; Erratum)</summary>

<a name="ref-bornhuetter-ferguson-prediction-error"></a>

T. Mack, *"The Prediction Error of Bornhuetter/Ferguson"*, *ASTIN Bulletin*, Vol. 38, No. 1 (2008), pp. 87–109; Erratum, *ASTIN Bulletin*, Vol. 38, No. 2 (2008), p. 605.

**Implementation** · [`src/stochastic/mack_bf.rs`](../src/stochastic/mack_bf.rs)

**Formulation** · Distribution-free analytical MSEP for BF: $`\text{msep}(\hat{R}_i^{\text{BF}}) = \text{Var}(R_i) + \text{Var}(\hat{R}_i^{\text{BF}})`$ decomposing process variance, prior ultimate uncertainty $`s(E_i)`$, payout-pattern uncertainty $`s(z_k)`$, Goodman product interaction, and cross-origin covariances

**Verification** · *Published reproduction & analytical identity*: Mack (2008) Tables 1–3 component decomposition & correlated-prior checks; variance dominance vs. Mack (1993) CL on `RAA` and `GenIns`

</details>

<details>
<summary><a name="merz--wüthrich-2008-2014"></a><strong>Claims development result</strong> · Merz &amp; Wüthrich (2008, 2014)</summary>

<a name="ref-claims-development-result"></a>

- M. Merz & M. V. Wüthrich, *"Modelling the Claims Development Result for Solvency Purposes"*, *CAS E-Forum*, Fall 2008, pp. 542–568.
- M. Merz & M. V. Wüthrich, *"Claims Run-Off Uncertainty: The Full Picture"*, *Swiss Finance Institute Research Paper*, No. 14-69 (2014).

**Implementation** · [`src/stochastic/merz_wuthrich.rs`](../src/stochastic/merz_wuthrich.rs)

**Formulation** · 1-year Claims Development Result ($`\text{CDR}_{i, I+1}`$) analytical MSEP under Mack's assumptions for Solvency II / 1-year capital horizons with cross-origin covariance (2008), and multi-year conditional-variance MSEP run-off decomposition across future calendar years (2014)

**Verification**

- `GenIns` & `RAA` 10×10 1-year CDR benchmarks (`1,778,968` on `GenIns`)
- Exact conditional-variance partition $`\sum_{t=1}^{n-1} \text{msep}(\text{CDR}_t) = \text{msep}^{\text{Mack}}(\text{Ultimate})`$

</details>

<details>
<summary><a name="merz--wüthrich-2010"></a><strong>Paid-incurred chain</strong> · Merz &amp; Wüthrich (2010)</summary>

<a name="ref-paid-incurred-chain"></a>

M. Merz & M. V. Wüthrich, *"Paid-Incurred Chain Claims Reserving Method"*, *Insurance: Mathematics and Economics*, Vol. 46, No. 3 (2010), pp. 568–579.

**Implementation** · [`src/stochastic/paid_incurred_chain.rs`](../src/stochastic/paid_incurred_chain.rs)

**Formulation** · Bayesian log-normal joint paid/incurred model with exact conjugate Gaussian posterior, precision-weighted mean $`\mathbb{E}[P_{i,J} \mid \mathcal{D}_I]`$, and analytical log-normal MSEP with cross-origin covariance

**Verification**

- Friedland US Industry Auto 10×10 paid/reported joint benchmark
- Noiseless closed-chain exact ultimate recovery

</details>

<details>
<summary><a name="barnett--zehnwirth-2000"></a><strong>Probabilistic trend family</strong> · Barnett &amp; Zehnwirth (2000)</summary>

<a name="ref-probabilistic-trend-family"></a>

G. Barnett & B. Zehnwirth, *"Best Estimates for Reserves"*, *PCAS*, Vol. LXXXVII (2000), pp. 245–321.

**Implementation** · [`src/stochastic/ptf_regression.rs`](../src/stochastic/ptf_regression.rs)

**Formulation** · Probabilistic Trend Family (PTF) log-linear model $`\ln Y_{i,j} = \alpha_i + \sum_{k=1}^j \gamma_k + \sum_{t=1}^{i+j} \iota_t + \varepsilon_{i,j}`$ isolating accident, development, and calendar-year inflation trends via Householder QR weighted OLS and exact log-normal analytical MSEP

**Verification** · Barnett & Zehnwirth (2000) synthetic inflation-shock triangles (exact regime recovery) and Taylor & Ashe `GenIns`

</details>

<details>
<summary><a name="taylor--mcguire-2016"></a><strong>Generalized linear models</strong> · Taylor &amp; McGuire (2016)</summary>

<a name="ref-generalized-linear-models"></a>

G. Taylor & G. McGuire, *Stochastic Loss Reserving Using Generalized Linear Models*, Casualty Actuarial Society Monograph No. 3 (2016).

**Implementation** · [`src/stochastic/glm_reserving.rs`](../src/stochastic/glm_reserving.rs)

**Formulation** · Householder QR Iteratively Reweighted Least Squares (IRLS) engine supporting ODP, Gamma, Tweedie ($`p \in [1, 2]`$), and Log-normal families with Cross-Classified, Hoerl curve $`\beta_1 \ln(j) + \beta_2 j`$, and calendar-year spline covariates

**Verification** · CAS Monograph No. 3 Ch. 3–5 ODP/Gamma/Tweedie/Hoerl GLM parameter, deviance, leverage, and exact `GenIns` `fit_odp` equivalence benchmarks

</details>

<details>
<summary><a name="meyers-2015"></a><strong>Bayesian chain ladder</strong> · Meyers (2015)</summary>

<a name="ref-bayesian-chain-ladder"></a>

G. G. Meyers, *Stochastic Loss Reserving Using Bayesian MCMC Models*, Casualty Actuarial Society Monograph No. 1 (2015).

**Implementation** · [`src/stochastic/bayesian_reserving.rs`](../src/stochastic/bayesian_reserving.rs)

**Formulation** · Empirical Bayes / Laplace-approximated Bayesian ODP Chain Ladder (damped Newton–Raphson MAP, exact Hessian, analytical MSEP) and Laplace-SNIS Meyers LCL, CCL (calendar correlation $`\rho`$), and Bivariate CCL (cross-line $`\rho_{12}`$) with monotonic $`\sigma_1 \ge \dots \ge \sigma_J > 0`$ and spectral Hessian guard

**Verification** · *Analytical identity & convergence* (`bayesian_reserving::tests`): Flat-prior ODP recovery of exact `GenIns` Chain Ladder reserve (`< 1e-8` rel. error) and England–Verrall analytical PE; zero-$`\rho`$ CCL/LCL equivalence; monotonic $`\sigma`$ and Bivariate CCL cross-line correlation checks

</details>

</blockquote>

</details>

</details>

<details>
<summary><a name="6-aggregate-loss-convolution--capital-allocation"></a><strong>Aggregate losses and capital</strong> · Panjer recursion, FFT and allocation</summary>

| Method | Source | Rust |
| --- | --- | --- |
| [Aggregate losses](#user-content-ref-aggregate-loss-distributions) | Panjer (1981) | [View](../src/capital/aggregate_loss.rs "src/capital/aggregate_loss.rs") |
| [Normal prob&shy;abilities](#user-content-ref-normal-probabilities) | Cody (1969) | [View](../src/excess/severity.rs "src/excess/severity.rs") |
| [Capital allocation](#user-content-ref-capital-allocation) | Tasche (2008) | [View](../src/capital/capital_allocation.rs "src/capital/capital_allocation.rs") |

<details>
<summary>Browse all 3 references</summary>

<blockquote>

<details>
<summary><a name="panjer-1981--panjer--wang-1993--robertson-1992"></a><strong>Aggregate loss distributions</strong> · Panjer (1981) / Panjer &amp; Wang (1993) / Robertson (1992)</summary>

<a name="ref-aggregate-loss-distributions"></a>

- H. H. Panjer, *"Recursive Evaluation of a Family of Compound Distributions"*, *ASTIN Bulletin*, Vol. 12, No. 1 (1981), pp. 22–26.
- H. H. Panjer & S. Wang, *"On the Stability of Recursive Formulas"*, *ASTIN Bulletin*, Vol. 23, No. 2 (1993), pp. 227–258.
- J. P. Robertson, *"The Computation of Aggregate Loss Distributions"*, *PCAS*, Vol. LXXIX (1992), pp. 57–133.

**Implementation** · [`src/capital/aggregate_loss.rs`](../src/capital/aggregate_loss.rs)

**Formulation** · Panjer $`(a, b, 0)`$ recursion $`g_x = \frac{1}{1 - a f_0} \sum_{y=1}^x \left(a + \frac{b y}{x}\right) f_y g_{x-y}`$ with instability & subnormal $`g_0`$ guards; pure-Rust drift-free radix-2 Cooley–Tukey FFT characteristic-function inversion $`\phi_S(t) = P_N(\phi_X(t))`$ with exponential tilting; rounding & mean-preserving LEV discretization

**Verification**

- Klugman, Panjer & Willmot Ch. 9 exact discrete Compound Poisson/NegBin/Binomial moments ($`\mathbb{E}[S] = \mathbb{E}[N]\mathbb{E}[X]`$)
- Panjer vs. FFT $`L_\infty`$ agreement ($`< 10^{-10}`$) and $`N = 2^{13}`$ continuous Lognormal convolution

</details>

<details>
<summary><a name="cody-1969"></a><strong>Normal probabilities</strong> · Cody (1969)</summary>

<a name="ref-normal-probabilities"></a>

W. J. Cody, *"Rational Chebyshev Approximations for the Error Function"*, *Mathematics of Computation*, Vol. 23, No. 107 (1969), pp. 631–637.

**Implementation** · [`src/excess/severity.rs`](../src/excess/severity.rs), [`src/excess/excess_layers.rs`](../src/excess/excess_layers.rs)

**Formulation** · Full-precision `erfc` and standard normal CDF ($`< 10^{-15}`$ max absolute error) with NaN propagation

**Verification** · Lognormal LEV and survival-integral verification across extreme limits

</details>

<details>
<summary><a name="tasche-2008--myers--read-2001"></a><strong>Capital allocation</strong> · Tasche (2008) / Myers &amp; Read (2001)</summary>

<a name="ref-capital-allocation"></a>

- D. Tasche, *"Capital Allocation to Business Units and Sub-Portfolios: the Euler Principle"*, in *Pillar II in the New Basel Accord* (2008), pp. 423–453.
- S. C. Myers & J. A. Read, *"Capital Allocation for Insurance Companies"*, *Journal of Risk and Insurance (JRI)*, Vol. 68, No. 4 (2001), pp. 545–580.

**Implementation** · [`src/capital/capital_allocation.rs`](../src/capital/capital_allocation.rs)

**Formulation** · Tie-symmetric Euler allocation for coherent $`\text{TVaR}_\alpha`$, $`\text{RVaR}`$, and Standard Deviation principles ($`\sum_i \text{AC}_i = \rho(S)`$), plus marginal Myers–Read default-put allocation ($`\sum_i Q_i = Q`$) and default-ratio solver

**Verification** · CAS Monograph No. 15 §5 multi-line correlated portfolio allocation checks, exact Euler & Myers–Read conservation identities, and discrete-tie invariance

</details>

</blockquote>

</details>

</details>

<details>
<summary><a name="7-credibility-multi-triangle-structural-rbnsibnr-dynamic--micro-level-reserving"></a><strong>Multivariate and claim models</strong> · Credibility, IBNR and individual claims</summary>

| Method | Source | Rust |
| --- | --- | --- |
| [Weight&shy;ed regres&shy;sion](#user-content-ref-weighted-regression) | Murphy (1994) | [View](../src/deterministic/murphy.rs "src/deterministic/murphy.rs") |
| [Inflation and delay](#user-content-ref-inflation-and-delay) | Taylor (1977) | [View](../src/deterministic/separation.rs "src/deterministic/separation.rs") |
| [Cred&shy;ibility chain ladder](#user-content-ref-credibility-chain-ladder) | Gisler & Wüthrich (2008) | [View](../src/deterministic/credibility_cl.rs "src/deterministic/credibility_cl.rs") |
| [Multi&shy;variate Mack](#user-content-ref-multivariate-mack) | Braun (2004) | [View](../src/stochastic/multivariate_mack.rs "src/stochastic/multivariate_mack.rs") |
| [Multi&shy;variate CL](#user-content-ref-multivariate-chain-ladder) | Zhang (2010) | [View](../src/stochastic/multivariate_cl.rs "src/stochastic/multivariate_cl.rs") |
| [IBNR and IBNER](#user-content-ref-ibnr-and-ibner) | Schnie&shy;per (1991) | [View](../src/deterministic/schnieper.rs "src/deterministic/schnieper.rs") |
| [Double chain ladder](#user-content-ref-double-chain-ladder) | Martínez-Miranda et al. (2012) | [View](../src/deterministic/double_chain_ladder.rs "src/deterministic/double_chain_ladder.rs") |
| [Kalman filtering](#user-content-ref-kalman-filtering) | Verrall (1989) | [View](../src/stochastic/kalman_reserving.rs "src/stochastic/kalman_reserving.rs") |
| [Log&shy;normal link ratios](#user-content-ref-lognormal-link-ratios) | Hertig (1985) | [View](../src/stochastic/hertig.rs "src/stochastic/hertig.rs") |
| [Excess loss devel&shy;opment](#user-content-ref-excess-loss-development) | Pinto & Gogol (1987) | [View](../src/excess/excess_development.rs "src/excess/excess_development.rs") |
| [Indi&shy;vidual claims](#user-content-ref-individual-claims) | Antonio & Plat (2014) | [View](../src/stochastic/micro_reserving.rs "src/stochastic/micro_reserving.rs") |

<details>
<summary>Browse all 11 references</summary>

<blockquote>

<details>
<summary><a name="murphy-1994"></a><strong>Weighted regression</strong> · Murphy (1994)</summary>

<a name="ref-weighted-regression"></a>

D. M. Murphy, *"Unbiased Loss Development Factors"*, *PCAS*, Vol. LXXXI (1994), pp. 154–222.

**Implementation** · [`src/deterministic/murphy.rs`](../src/deterministic/murphy.rs)

**Formulation** · Generalized weighted OLS $`C_{i,j+1} = \alpha_j + \beta_j C_{i,j} + \varepsilon_{i,j}`$ with variance weights $`C_{i,j}^\delta`$ ($`\delta \in \{0, 1, 2\}`$) and exact recursive analytical process + parameter MSE

**Verification** · Exact equivalence to Mack (1993) at $`\delta = 1,\; \alpha_j = 0`$ on `GenIns`, Brosius (1993) at $`\delta = 0`$ with intercept, and simple-average recovery at $`\delta = 2`$

</details>

<details>
<summary><a name="taylor-1977"></a><strong>Inflation and delay</strong> · Taylor (1977)</summary>

<a name="ref-inflation-and-delay"></a>

G. C. Taylor, *"Separation of Inflation and Other Effects from the Distribution of Non-Life Insurance Claim Delays"*, *ASTIN Bulletin*, Vol. 9, No. 1–2 (1977), pp. 219–230.

**Implementation** · [`src/deterministic/separation.rs`](../src/deterministic/separation.rs)

**Formulation** · Non-parametric Arithmetic backward recursion and Geometric log-linear QR Separation factoring incremental costs per exposure into delay proportions $`r_j`$ ($`\sum r_j = 1`$) and calendar inflation indices $`\lambda_{i+j}`$

**Verification** · Exact recovery on synthetic constant-delay / stepped-inflation triangles for both Arithmetic and Geometric variants

</details>

<details>
<summary><a name="gisler--wüthrich-2008"></a><strong>Credibility chain ladder</strong> · Gisler &amp; Wüthrich (2008)</summary>

<a name="ref-credibility-chain-ladder"></a>

A. Gisler & M. V. Wüthrich, *"Credibility for the Chain Ladder Reserving Method"*, *ASTIN Bulletin*, Vol. 38, No. 2 (2008), pp. 565–600.

**Implementation** · [`src/deterministic/credibility_cl.rs`](../src/deterministic/credibility_cl.rs)

**Formulation** · Bühlmann–Straub credibility shrinkage $`\hat{f}_k^{\text{cred}} = \alpha_k \hat{f}_k^{\text{CL}} + (1 - \alpha_k) f_k^{(0)}`$, collective empirical Bayes parameter estimation, and exact analytical MSEP

**Verification** · Exact reduction to Mack (1993) as $`\tau_k^2 \to \infty`$ ($`\alpha_k \to 1`$) and pure prior as $`\tau_k^2 \to 0`$ ($`\alpha_k \to 0`$)

</details>

<details>
<summary><a name="braun-2004--merz--wüthrich-2008"></a><strong>Multivariate Mack</strong> · Braun (2004) / Merz &amp; Wüthrich (2008)</summary>

<a name="ref-multivariate-mack"></a>

- C. Braun, *"The Prediction Error of the Chain Ladder Method Applied to Correlated Run-Off Triangles"*, *ASTIN Bulletin*, Vol. 34, No. 2 (2004), pp. 399–423.
- M. Merz & M. V. Wüthrich, *"Prediction Error of the Multivariate Chain Ladder Reserving Method"*, *North American Actuarial Journal (NAAJ)*, Vol. 12, No. 2 (2008), pp. 175–197.

**Implementation** · [`src/stochastic/multivariate_mack.rs`](../src/stochastic/multivariate_mack.rs)

**Formulation** · Distribution-free analytical MSEP across $`N`$ correlated run-off triangles using unbiased cross-triangle covariance $`\hat{\sigma}_k^{(r,s)}`$ and full reserve covariance/correlation matrices

**Verification** · Exact reduction to `stochastic::mack` when $`N = 1`$, unit-correlation zero-diversification check, and `GenIns` + Friedland Auto multi-line benchmark

</details>

<details>
<summary><a name="pröhl--schmidt-2005--zhang-2010"></a><strong>Multivariate chain ladder</strong> · Pröhl &amp; Schmidt (2005) / Zhang (2010)</summary>

<a name="ref-multivariate-chain-ladder"></a>

- C. Pröhl & K. D. Schmidt, *"Multivariate Chain-Ladder"*, *Dresdner Schriften zu Versicherungsmathematik* (2005).
- Y. Zhang, *"A General Multivariate Chain Ladder Model"*, *Insurance: Mathematics and Economics*, Vol. 46, No. 3 (2010), pp. 588–599.

**Implementation** · [`src/stochastic/multivariate_cl.rs`](../src/stochastic/multivariate_cl.rs)

**Formulation** · Joint $`K`$-line Diagonal MCL and General GMCL ($`Y_{i,k+1} = B_k Y_{i,k} + \varepsilon_{i,k+1}`$) with full $`K \times K`$ residual and reserve MSEP covariance matrices

**Verification** · Exact diagonal-MCL parity with univariate Mack and cross-line GMCL spillover recovery

</details>

<details>
<summary><a name="schnieper-1991--liu--verrall-2009"></a><strong>IBNR and IBNER</strong> · Schnieper (1991) / Liu &amp; Verrall (2009)</summary>

<a name="ref-ibnr-and-ibner"></a>

- R. Schnieper, *"Separating True IBNR and IBNER Claims"*, *ASTIN Bulletin*, Vol. 21, No. 1 (1991), pp. 111–127.
- H. Liu & R. Verrall, *"A Stochastic Model for Separating True IBNR and IBNER Claims"*, *ASTIN Bulletin*, Vol. 39, No. 1 (2009), pp. 199–225.

**Implementation** · [`src/deterministic/schnieper.rs`](../src/deterministic/schnieper.rs)

**Formulation** · Two-triangle decomposition into newly reported claims $`N_{i,j}`$ (True IBNR) and signed development on prior known claims $`D_{i,j}`$ (IBNER) with Mack-style analytical MSEP

**Verification** · Exact additive identity $`\text{IBNR} + \text{IBNER} = \text{Total Reserve}`$ and exact reduction to Mack (1993) when $`N_{i,j} = 0`$ for $`j \ge 1`$

</details>

<details>
<summary><a name="martínez-miranda-nielsen--verrall-2012"></a><strong>Double chain ladder</strong> · Martínez-Miranda, Nielsen &amp; Verrall (2012)</summary>

<a name="ref-double-chain-ladder"></a>

M. D. Martínez-Miranda, J. P. Nielsen & R. J. Verrall, *"Double Chain Ladder"*, *ASTIN Bulletin*, Vol. 42, No. 1 (2012), pp. 59–76.

**Implementation** · [`src/deterministic/double_chain_ladder.rs`](../src/deterministic/double_chain_ladder.rs)

**Formulation** · Paid-loss + reported-count deconvolution into reporting delay $`\hat{\beta}_j`$, payment delay $`\hat{\pi}_l`$, underwriting severity inflation $`\hat{\gamma}_i`$, and RBNS vs. IBNR reserves (in-triangle and tail)

**Verification** · Exact deconvolution recovery and exact reproduction of standard paid CL total reserve on noiseless portfolios

</details>

<details>
<summary><a name="de-jong--zehnwirth-1983--verrall-1989"></a><strong>Kalman filtering</strong> · De Jong &amp; Zehnwirth (1983) / Verrall (1989)</summary>

<a name="ref-kalman-filtering"></a>

- P. de Jong & B. Zehnwirth, *"Claims Reserving, State-Space Models and the Kalman Filter"*, *Journal of the Institute of Actuaries (JIA)*, Vol. 110, No. 1 (1983), pp. 157–181.
- R. J. Verrall, *"A State Space Representation of the Chain Ladder Linear Model"*, *JIA*, Vol. 116, No. 3 (1989), pp. 589–609.

**Implementation** · [`src/stochastic/kalman_reserving.rs`](../src/stochastic/kalman_reserving.rs)

**Formulation** · Recursive sequential Joseph-form Kalman filter over calendar diagonals tracking dynamic calendar-year inflation shifts with exact log-normal predictive MSEP

**Verification** · Equivalence to static log-linear CL (`ptf_regression`) when $`Q = 0`$ and synthetic inflation regime-shift tracking

</details>

<details>
<summary><a name="hertig-1985"></a><strong>Lognormal link ratios</strong> · Hertig (1985)</summary>

<a name="ref-lognormal-link-ratios"></a>

J. Hertig, *"A Statistical Approach to IBNR-Reserves in Marine Reinsurance"*, *ASTIN Bulletin*, Vol. 15, No. 2 (1985), pp. 171–183.

**Implementation** · [`src/stochastic/hertig.rs`](../src/stochastic/hertig.rs)

**Formulation** · Exact closed-form log-normal link-ratio model $`\ln(C_{i,k+1} / C_{i,k}) \sim \mathcal{N}(\mu_k, \sigma_k^2)`$ with analytical mean, variance, skewness, cross-origin covariance, and exact / Fenton–Wilkinson quantiles

**Verification** · Exact analytical moment & quantile agreement vs. Monte Carlo log-normal link simulation; `RAA` 10×10 benchmark

</details>

<details>
<summary><a name="pinto--gogol-1987--siewert-1996"></a><strong>Excess loss development</strong> · Pinto &amp; Gogol (1987) / Siewert (1996)</summary>

<a name="ref-excess-loss-development"></a>

- J. Pinto & D. F. Gogol, *"An Analysis of Excess Loss Development"*, *PCAS*, Vol. LXXIV (1987), pp. 227–255.
- J. P. Siewert, *"A Model for Reserving Workers Compensation High Deductibles"*, *CAS Forum* (1996), pp. 217–244.

**Implementation** · [`src/excess/excess_development.rs`](../src/excess/excess_development.rs)

**Formulation** · Derives excess-of-$`L`$, limited-to-$`L`$, and bounded-layer CDFs/LDFs via $`\text{CDF}_j^{\text{xs}}(L) = \text{CDF}_j^{\text{GU}} \cdot R_\infty(L) / R_j(L)`$ from empirical ratios or `SeverityDistribution` schedules

**Verification** · Exact conservation identity $`\text{Limited Ultimate}(L) + \text{Excess Ultimate}(L) = \text{Ground-Up Ultimate}`$ across all maturities on `GenIns`

</details>

<details>
<summary><a name="antonio--plat-2014"></a><strong>Individual claims</strong> · Antonio &amp; Plat (2014)</summary>

<a name="ref-individual-claims"></a>

K. Antonio & R. Plat, *"Micro-Level Stochastic Loss Reserving for General Insurance"*, *Scandinavian Actuarial Journal*, Vol. 2014, No. 7 (2014), pp. 649–669.

**Implementation** · [`src/stochastic/micro_reserving.rs`](../src/stochastic/micro_reserving.rs)

**Formulation** · Individual-claim reserving: truncation-corrected NHPP occurrence intensity, right-truncated MLE reporting delay, multi-state payment/settlement hazards, and deterministic RBNS + IBNR Monte Carlo simulation

**Verification** · *Synthetic recovery* (`source_benchmarks` line ~1500, `micro_reserving::tests`): Synthetic total-reserve recovery within 20% tolerance on a seeded portfolio (`seed = 2026`, `1,500` draws) and parameter recovery

</details>

</blockquote>

</details>

</details>

<details>
<summary><a name="8-sub-annual-development-asymmetric-grids--pre-12-month-stub-periods"></a><strong>Interim valuations</strong> · Sub-annual development, interpolation and stub periods</summary>

| Method | Source | Rust |
| --- | --- | --- |
| [Interim es&shy;timates](#user-content-ref-interim-estimates) | Friedland (2010) | [View](../src/subannual/reserving.rs "src/subannual/reserving.rs") |
| [Expo&shy;nential curve](#user-content-ref-exponential-interpolation) | Bloom (2015) | [View](../src/subannual/interp.rs "src/subannual/interp.rs") |
| [Annual patterns](#user-content-ref-annual-pattern-interpolation) | Robbin (2018) | [View](../src/subannual/interp.rs "src/subannual/interp.rs") |
| [Inverse power curve](#user-content-ref-inverse-power-curve) | Sherman (1984) | [View](../src/subannual/interp.rs "src/subannual/interp.rs") |
| [Exact claim ages](#user-content-ref-exact-claim-ages) | Clark (2003) | [View](../src/subannual/clark_exact.rs "src/subannual/clark_exact.rs") |
| [Asym&shy;metric grids](#user-content-ref-asymmetric-grids) | Shapland (2016) | [View](../src/subannual/odp_asymmetric.rs "src/subannual/odp_asymmetric.rs") |

<details>
<summary>Browse all 6 references</summary>

<blockquote>

<details>
<summary><a name="friedland-2010--interim-estimates"></a><strong>Interim estimates</strong> · Friedland (2010)</summary>

<a name="ref-interim-estimates"></a>

J. Friedland, *Estimating Unpaid Claims Using Basic Techniques*, Casualty Actuarial Society (2010), Ch. 7–10.

**Implementation** · [`src/subannual/grid.rs`](../src/subannual/grid.rs) (`asymmetric_age_grid`), [`src/subannual/stub.rs`](../src/subannual/stub.rs) (`stub_exposure_scale`), [`src/subannual/reserving.rs`](../src/subannual/reserving.rs) (`asymmetric_chain_ladder`, `interim_bf`, `interim_cape_cod`)

**Verification**

- Exact reduction to square CL/BF/Cape Cod on `GenIns` and Friedland US Industry Auto
- 2:1, 4:1, and 12:1 asymmetric grids with interim stub pro-rating

</details>

<details>
<summary><a name="bloom-2015--exponential-interpolation"></a><strong>Exponential interpolation</strong> · Bloom (2015)</summary>

<a name="ref-exponential-interpolation"></a>

A. Bloom, *"Interpolation and Extrapolation of Loss Development Factors for Interim Valuations"*, Casualty Actuarial Society (2015).

**Implementation** · [`src/subannual/interp.rs`](../src/subannual/interp.rs) (`interp_exponential`), [`src/subannual/stub.rs`](../src/subannual/stub.rs) (`stub_plus12`, `stub_power_ratio`, `stub_natural_log`, `stub_exposure_scale`), [`src/subannual/grid.rs`](../src/subannual/grid.rs) (`stub_average_age`)

**Verification** · Exact knot agreement at 12m, conservative ordering `stub_natural_log > stub_plus12`, exact geometric product parity

</details>

<details>
<summary><a name="robbin-2018--annual-pattern-interpolation"></a><strong>Annual pattern interpolation</strong> · Robbin (2018)</summary>

<a name="ref-annual-pattern-interpolation"></a>

I. Robbin, *"Interpolation of Annual Development Patterns"* (SWIMON, Spliced Weibull, IVF12, Equilibrium IBNR test), Casualty Actuarial Society (2018).

**Implementation** · [`src/subannual/interp.rs`](../src/subannual/interp.rs) (`interp_swimon`, `interp_spliced_weibull`, `interp_ivf12`), [`src/subannual/diagnostics.rs`](../src/subannual/diagnostics.rs) (`equilibrium_ibnr_check`, `subannual_product_parity`)

**Verification** · SWIMON zero-oscillation equilibrium IBNR pass (vs. sawtooth oscillation in linear/exponential CDF), exact Weibull curve recovery, PCHIP 12-month-factor IVF12 (knot/identity goldens, distinct from exponential), quarterly/monthly product parity on Friedland Auto

</details>

<details>
<summary><a name="sherman-1984--inverse-power-curve"></a><strong>Inverse power curve</strong> · Sherman (1984)</summary>

<a name="ref-inverse-power-curve"></a>

R. E. Sherman, *"Extrapolating, Smoothing, and Interpolating Development Factors"*, *PCAS*, Vol. LXXI (1984), pp. 122–155.

**Implementation** · [`src/subannual/interp.rs`](../src/subannual/interp.rs) (`interp_inverse_power`)

**Formulation** · Fits $`f(t) - 1 = a t^{-b}`$ and integrates continuous log-rate via Gauss–Legendre quadrature

**Verification** · Exact parameter recovery ($`a,\; b,\; R^2 = 1.0`$) on synthetic inverse-power patterns and exact sub-annual product parity

</details>

<details>
<summary><a name="clark-2003--exact-claim-ages"></a><strong>Exact claim ages</strong> · Clark (2003)</summary>

<a name="ref-exact-claim-ages"></a>

D. R. Clark, *"LDF Curve-Fitting and Stochastic Reserving: A Maximum Likelihood Approach"*, *CAS Fall Forum* (2003), pp. 41–92.

**Implementation** · [`src/subannual/clark_exact.rs`](../src/subannual/clark_exact.rs) (`clark_mle_exact_age`, `fit_clark_ldf_exact_age`, `fit_clark_cape_cod_exact_age`)

**Formulation** · Loglogistic/Weibull ODP MLE with per-cell exact average claim ages and stub exposure weights

**Verification** · Exact reduction to `clark_mle` on `GenIns` and exact parameter/reserve recovery on annual × quarterly asymmetric triangles with a 6-month stub

</details>

<details>
<summary><a name="shapland-2016--asymmetric-grids"></a><strong>Asymmetric grids</strong> · Shapland (2016)</summary>

<a name="ref-asymmetric-grids"></a>

M. R. Shapland, *Using the ODP Bootstrap Model: A Practitioner's Guide*, Casualty Actuarial Society Monograph No. 4 (2016).

**Implementation** · [`src/subannual/grid.rs`](../src/subannual/grid.rs) (`calendar_diagonal_index`), [`src/subannual/odp_asymmetric.rs`](../src/subannual/odp_asymmetric.rs) (`fit_asymmetric_odp`, `asymmetric_odp_bootstrap`)

**Verification** · Exact reduction to `fit_odp` on `GenIns`, exact $`\sum h_{ii} = p`$ and saturated-corner exclusion on asymmetric 2:1 / 4:1 grids, calendar-shock localization

</details>

</blockquote>

</details>

</details>

<details>
<summary><a name="9-reserve-risk-forecast-identification--validation"></a><strong>Forecast validation</strong> · Reserve runoff, calendar effects and scoring rules</summary>

| Method | Source | Rust |
| --- | --- | --- |
| [Reserve runoff](#user-content-ref-one-year-and-lifetime-reserve-risk) | England et al. (2019) | [View](../src/stochastic/reserve_runoff.rs "src/stochastic/reserve_runoff.rs") |
| [Calendar effects](#user-content-ref-calendar-effects) | Kuang et al. (2008) | [View](../src/stochastic/ptf_regression.rs "src/stochastic/ptf_regression.rs") |
| [Forecast scoring](#user-content-ref-forecast-scoring) | Gneiting & Raftery (2007) | [View](../src/capital/reserve_distribution.rs "src/capital/reserve_distribution.rs") |

<details>
<summary>Browse all 3 references</summary>

<blockquote>

<details>
<summary><a name="england-verrall--wüthrich-2019"></a><strong>One-year and lifetime reserve risk</strong> · England, Verrall &amp; Wüthrich (2019)</summary>

<a name="ref-one-year-and-lifetime-reserve-risk"></a>

P. D. England, R. J. Verrall & M. V. Wüthrich, *"On the Lifetime and One-Year Views of Reserve Risk, with Application to IFRS 17 and Solvency II Risk Margins"*, *Insurance: Mathematics and Economics*, Vol. 85 (2019), pp. 74–88, §§3–4.

**Implementation** · [`src/stochastic/reserve_runoff.rs`](../src/stochastic/reserve_runoff.rs) (`ChainLadderRollForward`, `mack_one_year_runoff`, `mack_one_year_runoff_with_options`, `odp_one_year_runoff`)

**Formulation** · Fixed-history one-year re-reserving simulation emitting opening reserve $`R_t`$, next-year payments $`P_{t+1}`$, closing reserve $`R_{t+1}`$, adverse development $`L_{t+1} = P_{t+1} + R_{t+1} - R_t`$, and lifetime reserve $`R_{\text{life}}`$ on the same origin cohort, with VaR / TVaR and emergence ratio

**Verification**

- *Published numerical reproduction (simulation vs. analytical target)* (`source_benchmarks::england_verrall_wuthrich_2019_*`): `GenIns` Table 2 (`20,000` draws, seed `20_190_111`) — opening reserve `18,680,856`, simulated 1-yr CDR SD vs. analytical `1,778,968` and lifetime SD vs. `2,447,095` within `3%` (Normal) / `8%` (residual bootstrap), with `|mean bias| / R_t < 0.5%`
- *Analytical identity*: Exact pathwise $`L_{t+1} = P_{t+1} + R_{t+1} - R_t`$ and ODP roll-forward parity with `bootstrap_odp_cdr`

</details>

<details>
<summary><a name="kuang-nielsen--nielsen-2008a-2008b"></a><strong>Calendar effects</strong> · Kuang, Nielsen &amp; Nielsen (2008a, 2008b)</summary>

<a name="ref-calendar-effects"></a>

D. Kuang, B. Nielsen & J. P. Nielsen, *"Identification of the Age-Period-Cohort Model and the Extended Chain-Ladder Model"*, *Biometrika*, Vol. 95, No. 4 (2008), pp. 979–984; *"Forecasting with the Age-Period-Cohort Model and the Extended Chain-Ladder Model"*, *Biometrika*, Vol. 95, No. 4 (2008), pp. 985–991.

**Implementation** · [`src/stochastic/ptf_regression.rs`](../src/stochastic/ptf_regression.rs) (`CalendarSpec::ChangePointsOnly`, `PtfOptions::future_calendar_rate`)

**Formulation** · Identifiable calendar acceleration under APC drift transformation $`(a_i, b_j, c_t) \mapsto (a_i + di, b_j + dj, c_t - dt)`$ and explicit future-calendar extrapolation policy

**Verification** · *Analytical identity* (`ptf_regression::tests::ptf_apc_reparameterization_invariance_on_future_cell_means`): Identical fitted values, calendar regime shifts, and future cell means under equivalent APC drift parameterizations

</details>

<details>
<summary><a name="gneiting--raftery-2007"></a><strong>Forecast scoring</strong> · Gneiting &amp; Raftery (2007)</summary>

<a name="ref-forecast-scoring"></a>

T. Gneiting & A. E. Raftery, *"Strictly Proper Scoring Rules, Prediction, and Estimation"*, *Journal of the American Statistical Association*, Vol. 102, No. 477 (2007), pp. 359–378.

**Implementation** · [`src/capital/reserve_distribution.rs`](../src/capital/reserve_distribution.rs) (`crps_empirical`, `pit_empirical`, `interval_score`)

**Formulation** · Stateless $`O(N \log N)`$ empirical CRPS, Probability Integral Transform, and central Winkler interval score for out-of-sample predictive validation harnesses

**Verification** · *Analytical identity* (`reserve_distribution::tests::empirical_scoring_rules_satisfy_exact_identities`): Exact parity against $`O(N^2)`$ pairwise CRPS definition, point-forecast MAE reduction, PIT counts, and Winkler penalty

</details>

</blockquote>

</details>

</details>

<details>
<summary><a name="benchmark-fixture-provenance"></a><strong>Benchmark datasets</strong> · RAA, GenIns, Quarg &amp; Mack, Friedland</summary>

All built-in fixtures live in [`src/datasets.rs`](../src/datasets.rs) as static `f64` arrays with zero external I/O.


<blockquote>

<details>
<summary><a name="raa"></a><strong>RAA</strong> · <code>raa()</code></summary>

Reinsurance Association of America (1991), Automatic Facultative General Liability; Mack (1993), *ASTIN Bulletin* 23(2), Table 1

**Data** · 10×10 Incurred · Cumulative, thousands of USD (verbatim)

**Published results** · Mack (1993): `R = 52,135.23`, `SE = 26,909.01`; Sherman Bondy tail `1.0092`

</details>

<details>
<summary><a name="genins"></a><strong>GenIns</strong> · <code>genins()</code></summary>

Taylor & Ashe (1983), *"Second Moments of Estimates of Outstanding Claims"*, *Journal of Econometrics* 23(1), pp. 37–61; England & Verrall (1999, 2002); England, Verrall & Wüthrich (2019), Table 2

**Data** · 10×10 Paid · Cumulative, unscaled currency units (verbatim)

**Published results** · Mack (1993): `R = 18,680,855.61`, `SE = 2,447,094.86`; Merz–Wüthrich 1-yr CDR `1,778,968`; ODP $\hat{\phi} = 52{,}601.36$, analytic PE `2,945,646`

</details>

<details>
<summary><a name="quarg_mack_2004"></a><strong>Quarg &amp; Mack</strong> · <code>quarg_mack_2004()</code></summary>

Quarg & Mack (2004), *Blätter der DGVFM* 26(4) / *Variance* 2(2) (2008)

**Data** · 7×7 Paid & Incurred · Cumulative, unscaled currency units (verbatim)

**Published results** · $\lambda^P = 0.6360$, $\lambda^I = 0.4362$, >90% youngest-origin paid/incurred gap reduction

</details>

<details>
<summary><a name="friedland_us_industry_auto"></a><strong>Friedland US Industry Auto</strong> · <code>friedland_us_industry_auto()</code></summary>

Friedland (2010), *Estimating Unpaid Claims Using Basic Techniques* (CAS), US Industry Auto exhibits

**Data** · 10×10 Paid, Reported & Earned Premium · Cumulative claims & annual earned premium, thousands of USD (verbatim)

**Published results** · Paid/Reported CL, BF, Benktander, Cape Cod, and Paid/Incurred reconciliation benchmarks

</details>

</blockquote>

</details>

<details>
<summary><a name="abbreviations--verification"></a><strong>Verification guide</strong> · Test command, evidence types and abbreviations</summary>

From the repository root, run the unit tests, [source benchmarks](../tests/source_benchmarks.rs) and [sub-annual tests](../tests/subannual.rs) with the following command.

```bash
cargo nextest run --all-features
```

The 51 entries cover nine domains and 53 Rust source files. Verification includes published reproductions, analytical identities, cross-implementation parity, synthetic recovery and smoke checks.

| Term | Publication or organization |
| :--- | :--- |
| **ASTIN** | Actuarial Studies in Non-Life Insurance (International Actuarial Association) |
| **CAS** | Casualty Actuarial Society |
| **DGVFM** | Deutsche Gesellschaft für Versicherungs- und Finanzmathematik |
| **JIA** | *Journal of the Institute of Actuaries* |
| **JRI** | *Journal of Risk and Insurance* |
| **NAAJ** | *North American Actuarial Journal* |
| **PCAS** | *Proceedings of the Casualty Actuarial Society* |

</details>
