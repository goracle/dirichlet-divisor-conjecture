# Roadmap: deterministic $N^{3/10+o(1)}$ divisor-sum algorithm

**Status & architecture update (2026-12-15).** This roadmap supersedes the earlier lens-transfer (`hMid` / `R2`) and quartic-dual-table (`N^{5/14}`) plans. Those routes are retired: the lens identity `hMid` and `R2` cut-to-dual identification are mathematically false (`R2_high_cut_to_dual_audit.md`), the dual support cap is refuted, and the high-side Farey subtree count is $\Omega(N^{1/3})$.

**Lean module organization:** the active direct-frequency components are grouped under `DirichletDivisor/FrequencyLocalized/`; see its `README.md` for the exact module inventory and compatibility-import policy. The older `ThreeTen/` and root-level module paths now remain only for shared prerequisites and legacy analytic material.

The active $N^{3/10+o(1)}$ architecture operates directly on the column-harmonic expansion and splits harmonics $h$ into **three regimes**—**low**, **middle**, and **high**—paired with a direct evaluation for small columns and the low-side Sladkey forest for large columns (`3-10_cubic_balance.md`).

**High-band cutoff and kernel completion (2026-12-15).** The compact raw `η` bump used by the first one-band prototype does not telescope under dyadic dilation. The active cutoff is `Φ(v)=Θ(v/2)-Θ(v)`, with `Θ(v)=thetaCut(3v-1)` and support `[2/3,2]`. `BandPartition.highThetaBand_partition` proves the finite telescoping identity; `highBandWeight` has proved support, `C²` regularity, scaling, and per-band Poisson summation. In `BandWeight`, the active kernel has the exact `Fs (-1) (1/5)` transform-average identity and decay `|κ(ξ)| ≤ (3/5)·2²⁰·exp(-(2/√6)√|ξ|)`. `BandTail` now contains the full-lattice Poisson bridge, actual-column fractional parts, the corrected dyadic sequence `Tⱼ=H·2^(j+1)`, arithmetic displacement identities for both floor-centered rays, and the equivalence between the kernel cutoff and `aU/T≤|N-ab|`; the latest arithmetic-tail additions are pending local build.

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

**Still open in the low regime:** (i) the low band is table-free and cubic-primitive-free, but it is *not* evaluator-free: each block still needs the quadratic prefix moments `μ_m`, `m≤D`, in polylog time (the `q₃=0` case of the middle-band cubic contract, or a classical quadratic Gauss-sum evaluator), supplied here only as the hypothesis `eval`; (ii) a proof that `∑‖c_m‖ ≤ Cc` with `\log Cc = O(L+\log N)` (an `ℓ¹`/majorant bound on the weighted exponential-Taylor polynomial, expected `≲ (B+K)e^{2π(L+10)}`), which fixes the evaluator precision at `O(L+\log N)` bits.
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
This removes the former kernel-decay bottleneck. `BandTail` has formalized the two-sided floor-centered lattice tail and finite column/dyadic prefactor bounds; the exact bridge from `poisson_highBandWeight` to the full integer-lattice sum is now in source but awaits the next local build.

**Filling the spatial window and tail (with two corrections).**
Let $U=9(\ln N)^2$ and $L_T=YU/T$. The kernel estimate used below is proved; the current Lean model-series comparison loses a factor `√2` in its initial exponent, yielding the conservative power `N^{2/3-√3+o(1)}`.
$|\kappa(\xi)|\le C\exp(-c_0\sqrt{|\xi|})$ with $C=(3/5)2^{20}$ and $c_0=2/\sqrt 6$. The decay is proved in `BandWeight`; the Lean tail-series estimate below uses the conservative $U/2$ exponent.

1. **Central diagonal ($ab=N$):** The full integer-lattice identity now includes every `b ∈ ℤ` exactly once, including the zero-argument translate when `N/a` is an integer. `poisson_highBandWeight_integer_lattice` is intended to recover the entire lattice from the Poisson presentation after adding back its singled-out `T⁻¹κ(TN/a)` term; this theorem is pending local build. In the algorithmic split, include `m=N` in the common interior window: factor `N` once, enumerate `a∣N` with `X₀≤a≤Y`, and retain `(a/T)κ(0)` once per band. Do not add a separately computed primal diagonal sum.
2. **Interior (including the central point $m=N$):** For each band $T\ge H$, a pair with $|N-ab|<aU/T$ has $m=ab$ in the common integer window $|N-m|\le YU/H$. There are $O(YU/H)=N^{3/10}(\log N)^2$ such integers. Factor each $m$ once, enumerate its divisors, and retain only $X_0\le a\le Y$ and the band condition $|N-ab|<aU/T$. This gives all retained $(a,b,T)$ in $N^{3/10+o(1)}$ deterministic time **provided the October 29, 2026 Lean-verified $N^{o(1)}$ factoring theorem is accepted**: [Isaac Rudich and Louis-Martin Rousseau, formalization](https://github.com/IsaacRudich/SubexponentialDeterministicFactoring) and [preprint](https://hexagonmath.org/2610.00600v1). The theorem proves one deterministic machine for `Nat.minFac`; iterating it after division gives full factorization, while $\tau(m)=N^{o(1)}$ bounds divisor enumeration. The repository says its roughly 36,000-line proof was AI-generated and the authors audited the statement, not the proof. Treat this as a machine-checked but not human-audited external dependency, not as an established consensus result. The prior deterministic $N^{1/5+o(1)}$ bounds of Harvey and Harvey–Hittmeir are superseded *if this formalization is sound*.
3. **Tail ($|N-ab|\ge aU/T$):** For fixed $a,T$, the terms on either side have spacing one in $b$. Monotone integral comparison gives
$$
\sum_{b:\,|N-ab|\ge aU/T}e^{-c_0\sqrt{T|N-ab|/a}}
\le 2e^{-c_0\sqrt U}\left(1+\frac{2}{T}\left(\frac{\sqrt U}{c_0}+\frac{1}{c_0^2}\right)\right).
$$
This replaces the earlier invalid attempt to split \(\sqrt{A+B}\) into an additive lower bound. The current Lean model-series argument loses a factor \(\sqrt2\) in the initial exponent, hence the conservative \(\sqrt3\) power above; the sharper monotone integral comparison can be pursued later, but is not needed for \(o(N^{-1})\). Crucially include the Poisson prefactor $a/T$: summing over $a\le Y$ and dyadic $T_j\ge H$ gives
$$
\text{tail}\ll \frac{Y^2}{H}e^{-c_0\sqrt{U/2}}
=N^{2/3-\sqrt3+o(1)}=o(N^{-1}),\qquad c_0=2/\sqrt6.
$$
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

1. **High-band kernel: complete.** `BandPartition.highThetaBand_partition` proves the finite dyadic partition. `BandWeight` proves support, \(C^2\) regularity, scaling, per-band Poisson summation, the exact \(F_{-1,1/5}\) transform-average identity, and the bound \(|\kappa(\xi)|\le(3/5)2^{20}e^{-(2/\sqrt6)\sqrt{|\xi|}}\).

2. **High-band spatial lattice tail and central mode: in progress.**
   * The user has build-validated the shifted model and weighted active-kernel tail through fixed-band column aggregation, including `highBand_model_tail_le`, `highBand_model_tail_shift_le`, `highBand_lattice_ray_tail_le`, `highBand_kernel_lattice_ray_tail_le`, the two-sided and `a/T`-weighted estimates, and `highBand_kernel_column_sum_tail_le`.
   * Commits `7ce7d4d` and `341def3` add active-kernel evenness, centered-left / centered-right argument identities, and the finite column-prefactor bound `∑_{a≤Y} a/T ≤ Y²/T`; the user confirmed this layer builds.
   * Commits `a42d0f6` and `4634e84` add `highBandKernelTailFactor`, `highBand_kernel_column_sum_tail_prefactor_le`, and `highBand_kernel_dyadic_column_sum_tail_le`. This combines the active-kernel tail, finite `Y²/T` column prefactor, and dyadic reciprocal sum into the envelope `2Y²/H · K(U)` for the conservative range `0 ≤ j < J`; these aggregate lemmas were added after the last reported local build.
   * Commits `fbf1fa7`, `e436541`, `aa90951`, and `2034f2e` formalize the floor fractional part `α=x-⌊x⌋`, its `[0,1)` bounds, absolute summability of the two centered rays, the unconditional full-lattice `HasSum`, and the indexing/equivalence corrections. The user has confirmed this layer builds.
   * Commits `283491f` and `4ab195f` add `highBand_kernel_poisson_pair_hasSum` and `poisson_highBandWeight_integer_lattice`. The user has now confirmed these Poisson-to-full-lattice identities build.
   * Commits `db8be07` / `616f70c` add `highBandColumnFraction N a = {N/a}`, the correct dyadic scales `Tⱼ=H·2^(j+1)` with the sharper finite envelope `Y²/H · K(U)`, the exact column Poisson identity in `(N-ab)/a` coordinates, and the cutoff equivalence `U≤T|N/a-b| ↔ aU/T≤|N-ab|`. Commits `87b438c` / `e0b6210` identify each left/right floor-centered ray's distance and kernel value with its exact arithmetic integer translate. These newest column-specialization and ray-identification proofs are pending local `lake build` validation.
   * Still to prove: turn the divisor-space interior condition into membership in the common `|N-m|≤YU/H` window; make the positivity / natural-number indexing of interior products explicit; factor each positive `m=ab` once; and combine the resulting interior count with the `Y²/H · K(U)` tail envelope. With `U=9(log N)²`, the tail power remains `N^(2/3-√3+o(1))=o(N^(-1))`.
3. **Middle-mode cubic block and evaluator interface.
   * The per-block Taylor error and quartic-tail groundwork are in `CubicBlockLedger` / `CubicEnvelope`.
   * Commit `d9c7d40` adds `MomentOracle` and `CubicShellMomentBlock`. The middle Taylor block has an exact prefix-moment expansion with `D+1=24 log₂N+7694` cubic moments, plus the oracle-accuracy transfer and weighted `≤1/N` precision ledger under explicit hypotheses `eval` and `Cc`.
   * Concurrent commit `49c14fe` / `d3e767d` adds `ExpTaylorMass`. Its structural coefficient-majorant argument proves, under the explicit shell hypotheses `|δ₁|,|δ₂|≤1/2`, `|δ₃|≤Λ`, `0≤λ≤1`, and `|β|(J+1)≤1`, the generic bound `∑‖cₘ‖≤(|B|+|K|)exp(2π(Λ+2))`. The latest `ExpTaylorMass` source has not yet been build-validated in this chat, and the remaining step is to discharge these hypotheses uniformly for the actual dyadic blocks and promote the bound to one uniform `Cc`.
   * Still open: instantiate `eval` with a certified Hiary-style cubic evaluator (`|q₃|≲K`, polynomial weights, accuracy, and polylogarithmic per-query cost), and verify that the coefficient-mass constant is compatible with the precision budget.

4. **Low-mode aggregate and moment-evaluator interface.**
   * `LowModeAggregateLedger` proves `lowBlockSamples_weighted_error_le_inv`; `LowModeTotalCalls` isolates the cheaper low-band call charge via `cubic_total_calls_low_separated_le`.
   * Commit `d9c7d40` adds `LowModeMomentBlock`: the low Taylor block expands exactly into `D+1=672L+24 log₂N+6734` quadratic prefix moments (`q₃=0`); the oracle-accuracy transfer and weighted `≤1/N` aggregate are formalized under explicit hypotheses `eval` and `Cc`.
   * `ExpTaylorMass` provides the generic coefficient-mass envelope `(|B|+|K|)exp(2π(L+2))` once the low-shell residual hypotheses are supplied. The source is pending local build, and these hypotheses still need to be verified uniformly on the actual low-mode blocks.
   * The low band remains cubic-primitive-free, but not evaluator-free: a polylog-time quadratic prefix-moment evaluator is still required. It only needs the `q₃=0` specialization of the middle evaluator contract.

4. **Low-mode aggregate and moment-evaluator interface.**
   * `LowModeAggregateLedger` sums the `q₃=0` per-sample error over harmonics and admissible samples, proving `lowBlockSamples_weighted_error_le_inv`; `LowModeTotalCalls` isolates the cheaper low-band call charge via `cubic_total_calls_low_separated_le`.
   * Commit `d9c7d40` adds `LowModeMomentBlock`: the low Taylor block expands exactly into `D+1=672L+24 log₂N+6734` quadratic prefix moments (`q₃=0`); the oracle-accuracy transfer and weighted `≤1/N` aggregate are formalized under explicit hypotheses `eval` and `Cc`. This source is pending local build validation.
   * The low band is table-free and cubic-primitive-free, but not evaluator-free: a polylog-time quadratic prefix-moment evaluator and a coefficient-mass bound `∑‖cₘ‖≤Cc` with `log Cc=O(L+log N)` remain open. The low band only needs the `q₃=0` specialization of the middle evaluator contract.

5. **End-to-end error and scale ledger.** Combine high-mode interior and tail, middle-mode, low-mode, small-column (\(a<X_0\)), and Sladkey low-forest contributions into one error bound \(\le 1/N\) and total deterministic runtime \(N^{3/10+o(1)}\).
