# Roadmap: deterministic $N^{3/10+o(1)}$ divisor-sum algorithm

**Status & architecture update (2026-12-16).** This roadmap supersedes the earlier lens-transfer (`hMid` / `R2`) and quartic-dual-table (`N^{5/14}`) plans. Those routes are retired: the lens identity `hMid` and `R2` cut-to-dual identification are mathematically false (`R2_high_cut_to_dual_audit.md`), the dual support cap is refuted, and the high-side Farey subtree count is $\Omega(N^{1/3})$.

**Lean module organization:** the active direct-frequency components are grouped under `DirichletDivisor/FrequencyLocalized/`; see its `README.md` for the exact module inventory and compatibility-import policy. The older `ThreeTen/` and root-level module paths now remain only for shared prerequisites and legacy analytic material.

The active $N^{3/10+o(1)}$ architecture operates directly on the column-harmonic expansion and splits harmonics $h$ into **three regimes**—**low**, **middle**, and **high**—paired with a direct evaluation for small columns and the low-side Sladkey forest for large columns (`3-10_cubic_balance.md`).

**High-band cutoff, kernel, lattice, and finite assembly (2026-12-16).** The active cutoff is `Φ(v)=Θ(v/2)-Θ(v)`, where `Θ(v)=thetaCut(3v-1)` and the support is `[2/3,2]`; the exact dyadic telescoping identity is proved. `BandWeight` proves the active Poisson identity, the exact `Fs (-1) (1/5)` transform-average identity, and `|κ(ξ)|≤(3/5)·2²⁰·exp(-(2/√6)√|ξ|)`. `BandTail` connects the actual Poisson series to the full integer lattice, specializes to column fractions `{N/a}`, identifies both rays with `κ((T/a)(N-ab))`, and translates the tail cutoff to `aU/T≤|N-ab|`. `HighBandTailRate` and `HighBandWindowCost.highBand_arithmetic_actual_columns_tail_le_inv` bound the sum of absolute omitted arithmetic tails, including the exact `a/T` prefactors, by `1/N` for all sufficiently large `N`. `HighBandWindowCost` now also proves the exact finite interior-to-ray correspondence, one-band and all-band product-fiber identities, and the full finite harmonic-side decomposition into the shared once-per-product interior sum plus signed arithmetic tails. The user has locally build-validated these additions.

---

## 1. Operating Parameters & Exponent Balance

Set the target complexity exponent $\theta = 3/10$ and choose parameters:
* **Harmonic cutoff:** $H = N^{\eta}$ with $\eta = 1/15$.
* **Block-count parameter:** $R = N^{r}$ with $r = 7/30$, giving dyadic-shell block length $K_X = \lfloor X / R \rfloor$ for $X \le a < 2X$.
* **Small-column cutoff:** $X_0 = N^{x}$ with $x = 3/10$.
* **Column / forest cutoff:** $Y = N^{y}$ with $y = 11/30$.

Every component balances at $N^{3/10+o(1)}$:

| Component | Regime / Domain | Evaluation Method | Complexity |
| :--- | :--- | :--- | :--- |
| **Low-side forest** | Columns $a > Y = N^{11/30}$ | Sladkey / Farey recursion ($m_{\text{tree}} \le P \asymp N/Y^2 = N^{4/15}$) | $N^{2/3 - y + o(1)} = N^{3/10+o(1)}$ |
| **Small columns** | $1 \le a < X_0 = N^{3/10}$ | Exact $B_2(\{N/a\})$ evaluation in $O(\log N)$ per column | $X_0 N^{o(1)} = N^{3/10+o(1)}$ |
| **Low harmonics** | $1 \le h \le (\log N)^C$, $X_0 \le a \le Y$ | Direct frequency-space summation (or quadratic polynomial absorption on length-$K_X$ blocks) | $R \cdot N^{o(1)} = N^{7/30+o(1)}$ |
| **Middle harmonics** | $(\log N)^C < h \le H = N^{1/15}$, $X_0 \le a \le Y$ | Cubic Taylor split + Hiary cubic exponential-sum evaluator | $H R \cdot N^{o(1)} = N^{3/10+o(1)}$ |
| **High harmonics** | $h > H = N^{1/15}$, $X_0 \le a \le Y$ | Smooth dyadic Poisson summation + spatial geometric series around $ab \approx N$ | $(Y/H) N^{o(1)} = N^{3/10+o(1)}$ |

---

## 2. Mathematical Specification of the Three Regimes

To prevent boundary discontinuities in Poisson summation (`3-10_band_identity_plan.md`), partition the harmonic axis $(0, \infty)$ using a smooth Gevrey partition of unity:
$$
1 = \psi_{\text{low}}(h) + \psi_{\text{mid}}(h) + \sum_{j \ge 1} \phi_j(h),
$$
where:
1. $\psi_{\text{low}}$ is supported on $[1, 2(\log N)^C]$;
2. $\psi_{\text{mid}}$ is supported on $[(\log N)^C, 2H]$;
3. Let $\Theta(v)=\texttt{thetaCut}(3v-1)$, which is $1$ for $v\le 2/3$ and $0$ for $v\ge1$, and set $\Phi(v)=\Theta(v/2)-\Theta(v)$. Then $\Phi$ is supported on $[2/3,2]$ and, for $J$ with $h\le H2^J$, $\sum_{j=1}^{J}\Phi(h/(H2^j))=1-\Theta(h/(2H))$. The residual cutoff $\Theta(h/(2H))$ is divided into the low and middle pieces.

### A. Low Modes (\(h \le L\), with \(L=(\log N)^C\)): Table-free Taylor absorption
The low-mode route is now formalized through the per-sample and per-block layer in `LowMode.lean`, `LowModeEnvelope.lean`, and `LowModeBlockLedger.lean`. For a shell block with \(K\le X/R\), \(X\ge N^{3/10}\), and \(X\le B\), the source proves
\[
\frac{hNK^3}{B^4}\le L,\qquad
\frac{hNK^4}{B^5}\le L N^{-7/30}.
\]
The cubic phase is therefore absorbed directly into a Taylor polynomial of order
\[
D_{\rm low}=56L+2(\lfloor\log_2 N\rfloor+1)=O(L+\log N),
\]
with phase-factor error at most \(2/N^2\). Crucially, the cubic table key is fixed at \(q_3=0\): the raw cubic coefficient is part of the smooth residual, so there is **no cubic rounding table and no external Hiary-style evaluator in the low regime**.

`LowModeEnvelope` extends the weighted Taylor-envelope estimate to the raw bound \(|\delta_3|\le L\). `LowModeBlockLedger` then proves the same pointwise transfer bound as the middle-band prototype,
\[
\|S_{h,B,k}-\widetilde S_{h,B,k}\|
\le \frac{4\pi+2}{N^2}(B+k),
\]
and sums it over any block prefix. The call-count estimate `low_mode_calls_le` gives
\(L\cdot\#\text{blocks}\le 3L(\log_2Y+1)N^{7/30}\), hence \(N^{7/30+o(1)}\) for polylogarithmic \(L\). This is below the target exponent.

**Low regime status (2026-12-15).** The aggregate summed-over-calls ledger (`LowModeAggregateLedger`) and its integration into the call count (`LowModeTotalCalls`) are in source. `LowModeMomentBlock` adds the exact moment expansion `lowShellTaylorBlock = e(hN/B)·∑_{m≤D} c_m μ_m(K,s;q₁,q₂,0)` with `D+1 = 672L+24\log_2N+6734`, the oracle transfer (extra error `ε·∑‖c_m‖`), and the weighted aggregate `2·#blocks·ε·Cc ≤ 1/N` under the precision budget `ε·Cc·6(\log_2Y+1)R ≤ 1/N`.

**Low regime, updated status (2026-12-16).** Item (ii) of the earlier open list is **closed in source**: `ExpTaylorMass` and `CoeffMass` prove `∑‖c_m‖ ≤ (B+K_X)·exp(2π(L+2))`, `OraclePrecision.lowShell_oracle_error_le_inv_closed` closes the `≤ 1/N` ledger, and the evaluator precision is `ε ≤ 1/(N·Cc·6(log₂Y+1)N^{7/30})`, i.e. `2^{-O(L+log N)}`. What remains is only item (i): the low band is table-free and cubic-primitive-free, but not evaluator-free; each block needs the quadratic prefix moments `μ_m`, `m≤D`, in polylog time. The literature input is Hiary's truncated-theta theorem (Annals 174 (2011), arXiv 0711.5002, Thm 1.1: real `a,b∈[0,1)`, weights `(k/K)^j`, error `Aν^κε'`, `Aν^κ` operations on `Aν²`-bit numbers, **no precomputation**). It enters Lean as the single hypothesis `QuadMomentSpec eval ε` (`OracleContract.lean`, awaiting build), consumed by `lowShell_oracle_error_le_inv_of_spec`. The exact dictionary (periodic reduction, endpoint term, conjugation for negative keys) is in [3-10_low_mid_evaluator_contract.md](3-10_low_mid_evaluator_contract.md). I read the theorem statements but not the proofs.
### B. Middle Modes ($(\log N)^C < h \le 2H$): Cubic Phase Split & Hiary Evaluator
On each dyadic column shell $X \le a < 2X$ ($X_0 \le X \le Y$), partition columns into blocks $a = B + k$ of length $K_X = \lfloor X/R \rfloor$. Expand the reciprocal phase around $B$:
$$
\frac{hN}{B+k} = \frac{hN}{B} - \frac{hNK_X}{B^2} t + \frac{hNK_X^2}{B^3} t^2 - \frac{hNK_X^3}{B^4} t^3 + \mathcal{R}_4(t), \qquad t = \frac{k}{K_X} \in [0, 1).
$$
1. **Quartic remainder bound:** Since $X \ge X_0 = N^{3/10}$ and $R = N^{7/30}$, the quartic tail satisfies
   $$
   |\mathcal{R}_4(t)| \le \frac{h N K_X^4}{B^4(B + K_X t)} \ll \frac{H N}{X R^4} \le \frac{N^{1/15} \cdot N}{N^{3/10} \cdot N^{14/15}} = N^{-1/6}.
   $$
   On the Bernstein ellipse $\mathcal{E}_2$, the residual envelope $(B + K_X t) e(\mathcal{R}_4(t))$ is approximated to error $O(N^{-2})$ by a polynomial of degree $D = O(\log N)$ (`ReciprocalTaylorTail` methodology, upgraded from quadratic to cubic split).
2. **Cubic coefficient range & query budget:** Rounding the cubic coefficient $q_3 = \left\lfloor -\frac{hNK_X^3}{B^4} + \frac{1}{2} \right\rfloor$ leaves an $O(1/B)$ fractional error absorbed into the smooth weight. The magnitude of $q_3$ satisfies
   $$
   |q_3| \ll \frac{H N}{X_0 R^3} = \frac{N^{1/15} \cdot N}{N^{3/10} \cdot N^{7/10}} = N^{1/15} = H,
   $$
   and at $X = X_0$ the block length is $K_{X_0} = \lfloor N^{3/10}/N^{7/30} \rfloor = N^{1/15} = H$, so $|q_3| \lesssim K_X$ throughout the middle regime.
3. **Hiary cubic evaluation (external analytic input):** `CubicShellMomentBlock` now proves the exact prefix-moment expansion of each middle Taylor block, with `D+1 = 24 log₂ N + 7694` moment queries, and proves the oracle-accuracy transfer plus its `≤ 1/N` weighted precision ledger under explicit hypotheses `eval` and `Cc`. These are interface results, not an implementation of the evaluator. The intended external primitive is Hiary's cubic exponential-sum algorithm (Theorem 2.2): an incomplete cubic sum $\sum_{k=0}^{K-1} t^r e(q_1 t + q_2 t^2 + q_3 t^3)$ with $|q_3| \lesssim K$ is evaluated to precision $2^{-p}$ in $(p + \log K)^{O(1)}$ time after an optional precomputation of size $O((1 + |q_3|)^4) = O(H^4) = O(N^{4/15}) \ll N^{3/10}$ (or directly in polylog time per query without a global table).
   **Contract check (2026-12-16, see [3-10_low_mid_evaluator_contract.md](3-10_low_mid_evaluator_contract.md)).** Two points about this step were not previously recorded. **(R1)** `cubic_Q3_le` proves `|q₃| ≤ 2K`, whereas Theorem 2.2 with `μ ≤ 1` (the zeta paper, arXiv 0711.5005) literally covers `c ≤ K^{-2}`, i.e. `|q₃| ≤ K`. The repo's sub-blocking lemma `cubic_Q3_subblock_le` closes the constant, but the exact re-centering and recombination of the moments is not yet formalized (the note gives the computation: two pieces, real shifted `a', b'`, binomial weight mass 1, error factor 2). `OracleContract.CubicMomentSpec` is stated on the provable range `|q₃| ≤ 2K`. **(R3)** The theorem charges a precomputation of `K^{4μ}`. With the forced `μ = 1` this is `K⁴`, which reaches `N^{8/15}` at `X = Y`. The `N^{4/15}` quoted above requires choosing `μ` from the actual range `max|q₃| ≍ HN/(R³X)` (at most `N^{1/15}`, falling to about 1 at `X = Y`). This is allowed by "any `μ ≤ 1`" as stated, but I have not verified that the table depends only on `(K, μ)`. This is the most consequential unchecked claim in the middle band.
4. **Total middle-mode cost:** There are $\le 2H$ harmonics and $\sum_{\text{shells}} \lceil X / K_X \rceil = O(R \log N)$ blocks. At polylog time per block, the query cost is
   $$
   O\bigl(H R (\log N)^{O(1)}\bigr) = O\bigl(N^{1/15 + 7/30} (\log N)^{O(1)}\bigr) = N^{3/10 + o(1)}.
   $$

### C. High Modes ($h > H$): Smooth Poisson Summation & Spatial Geometric Series
For each dyadic band $T = H \cdot 2^j$ ($j \ge 1$) with smooth Gevrey weight $w_T(t) = \Phi(t/T) t^{-2}$, Poisson summation in the harmonic variable $h$ gives (`3-10_band_identity_plan.md` §2 & §5):
$$
a \sum_{h \ge 1} w_T(h) \cos\!\left(\frac{2\pi h N}{a}\right)
= \sum_{b \in \mathbb{Z}} \frac{a}{T} \kappa\!\left(\frac{T(N - ab)}{a}\right),
\qquad \kappa(\xi) = \int \Phi(v) v^{-2} \cos(2\pi \xi v)\,dv.
$$
The active kernel decay is now proved in `BandWeight`: the exact average transform through \(F_{-1,1/5}\) gives
\[
|\kappa(\xi)|\le \frac35 2^{20}\exp\!\left(-\frac{2}{\sqrt6}\sqrt{|\xi|}\right).
\]
This removes the former kernel-decay bottleneck. `BandTail` proves the actual `poisson_highBandWeight`-to-full-integer-lattice identity, including the zero-argument translate exactly once, and the floor-centered two-ray tail decomposition in arithmetic `N-ab` coordinates. `HighBandWindowCost` carries this decomposition through the finite interior product fibers and signed tails across all columns and finite dyadic bands; these identities have passed the user's local build.

**Filling the spatial window and tail (with two corrections).**
1. **Central diagonal ($ab=N$):** The user has build-validated `poisson_highBandWeight_integer_lattice`, which recovers the entire integer lattice and includes the zero-argument translate exactly once. The finite interior-to-ray image and product-fiber identities preserve the central point in the ordinary product `m=N` fiber: each eligible divisor pair contributes `(a/T)κ(0)` once per band. Do not add a separately computed primal diagonal sum.
2. **Interior (including the central point $m=N$):** For each band $T\ge H$, a pair with $|N-ab|<aU/T$ has $m=ab$ in the common integer window $|N-m|\le YU/H$. There are $O(YU/H)=N^{3/10}(\log N)^2$ such integers. Factor each $m$ once, enumerate its divisors, and retain only $X_0\le a\le Y$ and the band condition $|N-ab|<aU/T$. This gives all retained $(a,b,T)$ in $N^{3/10+o(1)}$ deterministic time **provided the October 29, 2026 Lean-verified $N^{o(1)}$ factoring theorem is accepted**: [Isaac Rudich and Louis-Martin Rousseau, formalization](https://github.com/IsaacRudich/SubexponentialDeterministicFactoring) and [preprint](https://hexagonmath.org/2610.00600v1). The theorem proves one deterministic machine for `Nat.minFac`; its README explicitly says that the complete-factorization wrapper is not formalized. In this repository, The user build-validated the arithmetic repeated-extraction layer (commits `bcc328b`, `34bf939`, `9bcf5be`, `a7908a7`, and `1d3d4dc`): the call count is $\sum_p v_p(m)$, with one setup/termination unit bounded by $\tau(m)$, hence $m^{o(1)}$ using the proved divisor envelope. Each recursive cofactor inherits the original-input $m^\varepsilon$ envelope, and the repeated-call cost proxy is fed into the once-per-product high-band ledger. Commits `b1b37f7` and `32dd0bc` now expose Mathlib's exact `Nat.primeFactorsList` recurrence as the high-band factorization output, with prime-entry, product, sortedness, output-length, and divisor-cardinality contracts. Commits `d79ef1d` adds a divisor-expansion operation-count proxy bounded by $\tau(m)(\Omega(m)+1)$ and proves its $m^{o(1)}$ envelope, then integrates extraction, divisor expansion, and band filtering into one per-product high-band work theorem. These new output and divisor-generation additions await a fresh local build; the latter is a unit-cost arithmetic model and does not yet charge bit complexity of multiplication. The remaining machine gap is still the Turing-machine composition proof and bit-cost analysis of divisor-list generation. The repository says its roughly 36,000-line proof was AI-generated and the authors audited the statement, not the proof. Treat this as a machine-checked but not human-audited external dependency, not as an established consensus result. The prior deterministic $N^{1/5+o(1)}$ bounds of Harvey and Harvey–Hittmeir are superseded *if this formalization is sound*.
3. **Tail ($|N-ab|\ge aU/T$):** The omitted rays are expressed in exact arithmetic coordinates, and `highBandColumnBandArithmeticTail` includes the Poisson prefactor `a/T`. `HighBandWindowCost.highBand_arithmetic_actual_columns_tail_le_inv` proves that, for `U=9(log N)^2`, the sum over all columns `a≤Y` and any finite number of active dyadic bands of the *absolute values of the omitted terms* is `≤1/N` once `N≥N₀`, under `Y^30≤N^11` and `H≥N^(1/15)`. The proof uses the conservative `U/2` loss in the square-root exponent, giving the decay exponent `N^(2/3-√3+o(1))=o(N^-1)`. A sharper monotone-integral bound is optional, not a blocker. This absolute majorant is now transferred to the absolute value of the aggregate signed tail by `highBand_all_columns_arithmetic_tail_abs_le_inv`; `highBand_all_columns_harmonic_eq_product_fibers_error_le_inv` consequently gives the finite high-mode harmonic sum as the shared product-fiber sum plus an error of magnitude `≤1/N` for sufficiently large `N`.
4. **Total high-mode interior cost:** The common window count is $O(YU/H)=N^{11/30-1/15+o(1)}=N^{3/10+o(1)}$. Each integer is factored once; its $N^{o(1)}$ divisors and the $O(\log N)$ active bands per divisor leave the same exponent.
3. **Total high-mode cost:** Summing the interior windows across all dyadic scales $T_j = H \cdot 2^j$ gives a geometric series in $2^{-j}$:
   $$
   \sum_{j \ge 1} 2 L_{T_j} = \frac{Y (c' \ln N)^2}{2H} \sum_{j \ge 1} 2^{-j} = \frac{Y (c' \ln N)^2}{2H} = O\bigl(N^{11/30 - 1/15} (\log N)^2\bigr) = N^{3/10 + o(1)}.
   $$

---

## 3. Lean Formalization Status: What Carries Over vs. What Changes

### Build-Validated Core (Keep & Reuse Directly)
* **Arithmetic, $B_2$ Fourier, & Smoothing Core (`Hyperbola.lean`, `FourierB2.lean`, `BoxSplineFourier.lean`):** Exact first-Riesz-mean reduction, $B_2$ expansion for $a < X_0$, and frequency-space grouping (`OscRegroup.oscTrunc_regroup`) are green and unchanged.
* **Low-Side Forest (`Sladkey/*`, 217 modules):** Validated for $m_{\text{tree}} \le P$. With $P = \lfloor N / Y^2 \rfloor = N^{4/15}$, the low-side forest runs in $N^{1/6}\sqrt{P} N^{o(1)} = N^{3/10+o(1)}$ and requires **no** `R2` cut-cell transfer.
* **Position-Window & Cost Accounting (`CorrWindow.lean`, `CostPlan.lean`, `Exponents.lean`):** `CorrWindow` already formalizes divisor summation over $|N - m| < L$ with cardinality $\le 2L + 1$. `CubicBalance.lean` (`cubic_balance_exponents`) already verifies the $(1/15, 7/30, 3/10, 11/30)$ exponent arithmetic.
* **Global Stationary Symbol (`GlobalSymbol*.lean`, `EndpointAlgebra/*`):** Validated through `5b871c8` (with `fc9cfaa` awaiting build); remains available for smooth remainder/tail bounds where needed, though no longer bottlenecked by the quartic dual table.

### Retired / Superseded Modules (Do Not Extend)
* `3-10_lens_partition.md`, `3-10_lens_cap_attack.md`, `3-10_lens_direct_poisson.md`, and the `R2` cut-cell transfer (`R2_high_cut_to_dual_audit.md`).
* Quartic dual table key-counting at $M = N^{5/14}$.

### Active Formalization Queue (Ordered by Dependency)

1. **High-band kernel: complete.** `BandPartition.highThetaBand_partition` proves the finite dyadic identity; the transition-plus-bands and weighted finite-harmonic partition theorems make the frequency split explicit. `BandWeight` proves support, C² regularity, scaling, per-band Poisson summation, the exact F_{-1,1/5} transform-average identity, and the stretched-exponential bound for kappa.

2. **High-band interior/tail split and finite assembly.**
   * The user has build-validated the actual Poisson-to-full-lattice `HasSum` bridge (`highBand_kernel_poisson_pair_hasSum`, `poisson_highBandWeight_integer_lattice`). The zero-argument translate is included exactly once.
   * The actual column fraction is `alpha_a={N/a}`. For `T_j=H*2^(j+1)`, the floor-centered rays are exactly the arithmetic kernel values `kappa((T/a)(N-a*b))`, and the omitted-tail cutoff is exactly `a*U/T <= |N-a*b|`. The common interior radius is `Y*U/H`; every interior translate has `b>0` whenever `Y*U/H<N`.
   * `highBand_column_arithmetic_lattice_tail_le` rewrites both rays and their cutoff in `N-a*b` coordinates. `highBand_arithmetic_actual_columns_dyadic_tail_le` sums the actual arithmetic tails over all columns and finite active dyadic bands, with envelope `(Y^2/H)*K(U)`. `HighBandWindowCost.highBand_arithmetic_actual_columns_tail_le_inv` composes this with `HighBandTailRate` and proves `<=1/N` beyond its explicit large-N threshold.
   * `CorrWindow.windowPairSet` / `windowProductSet` group finite divisor pairs by their product with exact fiber size `dYX(Y,X,m)`. Every positive interior translate and every central divisor pair `a*b=N`, `a<=Y`, is in this finite pair set. The central integer `N` lies in the common factorization call window.
   * `HighBandWindowCost.highBand_factorization_calls_le_balanced` proves `#calls<=N^(3/10)*(18(log N)^2+1)` from `Y^30<=N^11` and `H>=N^(1/15)`. Thus factorization calls are once per product, not once per divisor pair or dyadic band; the exact `dYX` fibers recover the pairs afterwards.
   * `BandPartition.highBand_transition_plus_bands_eq_one` and `HighBandWindowCost.highBand_weight_partition` / `highBand_finite_harmonic_weight_partition` prove that the middle-transition weight plus the finite high-band weights is exactly `h^-2` on every finite harmonic interval covered by the last dyadic scale.
   * `highBand_column_poisson_identity_on_support` uses canonical support endpoints `floor(2T/3)` and `ceil(2T)`. `highBand_column_finite_dyadic_poisson_identity` and `highBand_all_columns_finite_dyadic_poisson_identity` package all active bandwise Poisson identities into one exact finite multi-column identity.
   * **Build-validated finite assembly (2026-12-16):** `highBand_band_interior_pairSet_eq_ray_image` is the exact bijection between the two finite ray prefixes and the band-specific positive divisor-pair set. `highBand_band_interior_weighted_sum_eq_ray_prefixes` gives the weighted one-band identity; `highBand_band_ray_prefixes_eq_product_fibers` and `highBand_all_bands_ray_prefixes_eq_product_fibers` regroup it by the same `highBandFactorizationCalls` window for every band. Finally, `highBand_all_columns_lattice_eq_product_fibers_add_arithmetic_tails` and `highBand_all_columns_harmonic_eq_product_fibers_add_arithmetic_tails` give the exact signed interior-plus-tail decomposition, with the central `m=N` fiber included normally.
   * **Build-validated signed-tail transfer (2026-12-16):** `highBand_column_band_arithmetic_tail_abs_le` transfers the raywise absolute majorant to each signed column/band tail; `highBand_all_columns_arithmetic_tail_abs_le_inv` gives the aggregate signed tail bound `≤1/N`; and `highBand_all_columns_harmonic_eq_product_fibers_error_le_inv` packages the finite harmonic sum as the once-per-product fiber sum plus an error of magnitude `≤1/N`.
   * **Build-validated product-window input interface (2026-12-16):** `highBand_factorization_call_mem_interval` proves `0<m<2N` for every common-window input once the radius is below N. `highBand_factorization_call_tau_eq_prime_product` records Mathlib's exact formula `τ(m)=∏_{p∈m.primeFactors}(m.factorization p+1)`. `highBand_factorization_call_rpow_envelope` transports a pointwise `C m^ε` bound to the uniform `C(2N)^ε` bound needed by the balanced ledger. The user has now build-validated commit `cdc7073`.
   * **Next cost refinement (commit `e4f2076`, awaiting local build):** `highBand_factorization_work_le_sum_package_cost` and `highBand_factorization_work_le_package_bound` charge the whole per-product package—factorization, outputting all divisors, and testing the `J+1` band conditions—as one output-sensitive primitive. This removes the need to prove a separate uniform `τ(m)≤D` estimate if the deterministic per-product routine itself is specified to include divisor enumeration. `highBand_factorization_work_le_balanced_log_count_of_package_rpow_envelope` then gives the balanced `N^(3/10+ε)` ledger from a single pointwise `C m^ε` package-cost bound. This is a better interface for the external deterministic factorization result: its cost must include the divisor-list output, not just the prime factorization. The follow-on window-radius lemma (commits `ff39e99` and `1da9f96`, awaiting local build) derives `YU/H<N` for all sufficiently large balanced inputs from `log N=o(N^(1/4))`; this removes the separate radius hypothesis from the main subpower-envelope application. The namespace correction is in `bd58b59`; commit `7b4adf4` strengthens the threshold to `N₀≥2` and packages the result as `highBand_factorization_work_eventually_balanced_log_count_of_package_rpow_envelope`, with no explicit radius or `N≥2` side conditions beyond `N≥N₀`. Commit `3b2a77d` further fixes the real-power radius proof: norm positivity now uses an explicit nonzero witness, norm inequalities are converted with `Real.norm_of_nonneg`, natural outer powers use `Real.rpow_mul_natCast`, and the rational-exponent products are combined in a separate identity. The user build-validated commits `dbff951` and `3b2a77d` on 2026-12-16: the corrected asymptotic radius proof, output-sensitive package-cost inequalities, and eventual balanced ledger all compile. Thus the complete high-band once-per-product bookkeeping is now build-validated.
   * **Elementary divisor-bound formalization (commits `9db1b30`, `ae74e2f`, `0862d96`, `238bb31`, `1e0f33e`, `3bad8bb`, `8ed522f`; awaiting local build):** `highBand_nat_succ_le_two_pow` and the two prime-power lemmas bound each Euler factor `e+1`; `highBand_divisor_card_le_rpow_of_cutoff` splits prime factors at a cutoff `P` with `P^ε≥2`, absorbs the finitely many small primes into `(2^ε/(2^ε−1))^P`, and obtains `τ(n)≤C_ε n^ε`. `highBand_divisor_card_rpow_envelope` chooses one cutoff and one constant uniformly for all nonzero `n`. `highBand_factorization_work_eventually_balanced_log_count_of_factor_rpow_envelope` plugs this estimate into the balanced high-band ledger. This removes the divisor-function subpower estimate as a separate external input; the remaining high-band per-product subpower input is deterministic factorization cost. Commit `2f935fe` repairs the reported elaboration errors in the prime-power estimates, finite-product bound, and cutoff choice; the corrected divisor-bound layer awaits a fresh `lake build`. Commits `b93c4a8` and `4072343` make the prime-power product's exponent coercions explicit and bridge the real-exponent product back to the natural-factorization product via `Real.rpow_natCast`; this follow-up awaits local build.
   * **Still-open algorithmic input:** prove or cite a deterministic per-integer factorization routine with cost `m^{o(1)}`. The middle/low cubic and quadratic evaluator primitives also remain external.

5. **End-to-end error and scale ledger.** Once the product-fiber cost is closed, combine high-mode interior and tail, middle-mode, low-mode, small-column (\(a<X_0\)), and Sladkey low-forest contributions into one error bound \(\le 1/N\) and total deterministic runtime \(N^{3/10+o(1)}\). The low/middle evaluator primitives and external deterministic factoring theorem remain separate assumptions, not completed internal implementations.
