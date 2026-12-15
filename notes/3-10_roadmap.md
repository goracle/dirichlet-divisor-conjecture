# Roadmap: deterministic $N^{3/10+o(1)}$ divisor-sum algorithm

**Status & architecture update (2026-12-15).** This roadmap supersedes the earlier lens-transfer (`hMid` / `R2`) and quartic-dual-table (`N^{5/14}`) plans. Those routes are retired: the lens identity `hMid` and `R2` cut-to-dual identification are mathematically false (`R2_high_cut_to_dual_audit.md`), the dual support cap is refuted, and the high-side Farey subtree count is $\Omega(N^{1/3})$.

**Lean module organization:** the active direct-frequency components are grouped under `DirichletDivisor/FrequencyLocalized/`; see its `README.md` for the exact module inventory and compatibility-import policy. The older `ThreeTen/` and root-level module paths now remain only for shared prerequisites and legacy analytic material.

The active $N^{3/10+o(1)}$ architecture operates directly on the column-harmonic expansion and splits harmonics $h$ into **three regimes**—**low**, **middle**, and **high**—paired with a direct evaluation for small columns and the low-side Sladkey forest for large columns (`3-10_cubic_balance.md`).

**High-band partition correction (2026-12-15).** The compact raw $\eta$ bump used by the first one-band kernel prototype does not telescope under dyadic dilation. The active cutoff is instead $\Phi(v)=\Theta(v/2)-\Theta(v)$ with $\Theta(v)=\texttt{thetaCut}(3v-1)$; its support is $[2/3,2]$. `FrequencyLocalized.BandPartition.highThetaBand_partition` now proves the finite telescoping identity. The active scaled weight `highBandWeight` has proved `C²` regularity, scaling, and a per-band Poisson identity via `poisson_highBandWeight`. Its cutoff derivative is explicitly `-3η(3v−5)+6η(6v−5)`, reducing the remaining high-band analysis to a weighted Gevrey/Fourier estimate for `v⁻² highThetaBand(v)`.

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

### A. Low Modes ($h \le 2(\log N)^C$): Frequency-Space Summation
For each fixed $h$ in the low band, the phase $\frac{hN}{B+k}$ on a block of length $K_X = \lfloor X/R \rfloor$ has cubic term
$$
\left|\frac{h N K_X^3}{X^4}\right| \asymp \frac{h N}{X R^3} \le \frac{(\log N)^C N}{N^{3/10} N^{7/10}} = (\log N)^C.
$$
Because the cubic variation across an entire block is $O((\log N)^C)$, $\exp\!\left(-2\pi i \frac{hNK_X^3 t^3}{B^3(B+K_X t)}\right)$ is analytic on a fixed Bernstein ellipse $\mathcal{E}_2$ with uniform bound $\exp(O((\log N)^C))$.
* **Mathematical bridge:** Expanding the cubic-and-higher phase residual into a Chebyshev/Taylor polynomial of degree $D = O((\log N)^{C+1})$ reduces every block to a weighted *quadratic* (or even linear, if $K_X$ is shortened by $(\log N)^{C/3}$) exponential sum, evaluated directly in polylogarithmic time.
* **Cost:** Across $O((\log N)^C)$ harmonics and $O(R \log N)$ blocks, total cost is $O(R (\log N)^{O(1)}) = N^{7/30 + o(1)} \ll N^{3/10}$.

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
3. **Hiary cubic evaluation (external analytic input):** By Hiary's cubic exponential-sum algorithm (Theorem 2.2), an incomplete cubic sum $\sum_{k=0}^{K-1} t^r e(q_1 t + q_2 t^2 + q_3 t^3)$ with $|q_3| \lesssim K$ is evaluated to precision $2^{-p}$ in $(p + \log K)^{O(1)}$ time after an optional precomputation of size $O((1 + |q_3|)^4) = O(H^4) = O(N^{4/15}) \ll N^{3/10}$ (or directly in polylog time per query without a global table).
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
The cutoff $\Phi$ is an integrated-then-differenced Gevrey-2 step, so the same stretched-exponential decay is expected for this compactly supported kernel. The existing `FsDecayNeg` theorem proves the bound for the raw $\eta(v)$-bump kernel, not yet for this active $\Phi$-kernel; proving the quantitative derivative/Fourier bound for $\Phi(v)v^{-2}$ is part of the next formalization step.

**Filling the spatial window and tail (with two corrections).**
Let $U=9(\ln N)^2$ and $L_T=YU/T$. The active-kernel decay expected from the integral/Fourier representation below is
$|\kappa(\xi)|\le C\exp(-c_0\sqrt{|\xi|})$ with $c_0=2/\sqrt 6$. The following tail calculation is conditional on that kernel bound.

1. **Central diagonal ($ab=N$):** For $a\mid N$, the diagonal is the bilateral Poisson translate whose integer shift cancels $N/a$; it is not generally the distinguished $k=0$ term $T^{-1}\kappa(TN/a)$ in the one-sided `HasSum` presentation. The cleanest exact bookkeeping is to include $m=N$ in the common interior window: factor $N$ once, enumerate $a\mid N$ with $X_0\le a\le Y$, and for each band retain the contribution $(a/T)\kappa(0)$. Do not also add a separately computed primal diagonal sum. Alternatively, if a whole divisor-column contribution is evaluated directly as $a\sum_h w_T(h)$, omit that *entire column* from the Poisson-transformed sum; omitting only the zero-argument translate would double count its nonzero translates. The dyadic partition identity $\sum_j\Phi(N/(aT_j))=1-\Theta(N/(2aH))$ is the corresponding frequency-side consistency check, with the finite endpoint condition checked.
2. **Interior (including the central point $m=N$):** For each band $T\ge H$, a pair with $|N-ab|<aU/T$ has $m=ab$ in the common integer window $|N-m|\le YU/H$. There are $O(YU/H)=N^{3/10}(\log N)^2$ such integers. Factor each $m$ once, enumerate its divisors, and retain only $X_0\le a\le Y$ and the band condition $|N-ab|<aU/T$. This gives all retained $(a,b,T)$ in $N^{3/10+o(1)}$ deterministic time **provided the October 29, 2026 Lean-verified $N^{o(1)}$ factoring theorem is accepted**: [Isaac Rudich and Louis-Martin Rousseau, formalization](https://github.com/IsaacRudich/SubexponentialDeterministicFactoring) and [preprint](https://hexagonmath.org/2610.00600v1). The theorem proves one deterministic machine for `Nat.minFac`; iterating it after division gives full factorization, while $\tau(m)=N^{o(1)}$ bounds divisor enumeration. The repository says its roughly 36,000-line proof was AI-generated and the authors audited the statement, not the proof. Treat this as a machine-checked but not human-audited external dependency, not as an established consensus result. The prior deterministic $N^{1/5+o(1)}$ bounds of Harvey and Harvey–Hittmeir are superseded *if this formalization is sound*.
3. **Tail ($|N-ab|\ge aU/T$):** For fixed $a,T$, the terms on either side have spacing one in $b$. Monotone integral comparison gives
$$
\sum_{b:\,|N-ab|\ge aU/T}e^{-c_0\sqrt{T|N-ab|/a}}
\le 2e^{-c_0\sqrt U}\left(1+\frac{2}{T}\left(\frac{\sqrt U}{c_0}+\frac{1}{c_0^2}\right)\right).
$$
This replaces the earlier invalid attempt to split $\sqrt{A+B}$ into an additive lower bound. Crucially include the Poisson prefactor $a/T$: summing over $a\le Y$ and dyadic $T_j\ge H$ gives
$$
\text{tail}\ll \frac{Y^2}{H}e^{-c_0\sqrt U}\left(1+O\left(\frac{\sqrt U}{H}\right)\right)
=N^{2/3-\sqrt6+o(1)}=o(N^{-1}).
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
1. **Finish the active high-band kernel:** `BandPartition.highThetaBand_partition` proves the finite telescoping identity. `BandWeight.highBandWeight` has proved support, $C^2$ regularity, scaling, and per-band Poisson summation. The exact derivative `highThetaBand' = -3η(3v−5)+6η(6v−5)` and positive-parameter identity `Φ(v)=3v∫₀¹η(3v(1+t)−5)dt` are proved. Swapping the compact $(v,t)$ integrals and substituting $u=3(1+t)v-5$ gives the exact average of $F_{-1,1/5}(\xi/[3(1+t)])$ and predicts $|\kappa(\xi)|\le(3/5)2^{20}e^{-(2/\sqrt6)\sqrt{|\xi|}}$. The derivation, endpoint identities, support trimming, and Lean lemma decomposition are in [`3-10_high_band_kernel_transform.md`](3-10_high_band_kernel_transform.md); formalize this identity and then its norm bound.
2. **High-band spatial geometric series and central mode:**
   * Use `poisson_highBandWeight` for the active periodized identity on each scale $T_j=H2^j$.
   * Formalize the spatial tail bound $\sum_{|N-ab|\ge L_T}\exp(-c\sqrt{T|N-ab|/a})\ll N^{-c'}$ with the correct spacing and prefactors, not just convergence of the $k$-series.
   * Isolate the $ab=N$ contribution once across all high bands, then reconcile it with the exact $B_2(0)$ / divisor-count contribution.

3. **Cubic Block Factorization & Quartic Taylor Tail (Middle Modes):**
   * Upgrade `ReciprocalPhaseSplit` / `ReciprocalTaylorTail` from degree 2 to degree 3 (`reciprocalPhase_cubic_split`), exposing the quartic remainder $\mathcal{R}_4(t) = O(h N K_X^4 / B^5)$.
   * Prove the Chebyshev/Taylor envelope bound on $\mathcal{E}_2$ at $R = N^{7/30}$, $X_0 = N^{3/10}$, $H = N^{1/15}$, showing degree $D = O(\log N)$ gives error $\le N^{-2}$.
4. **Low-Mode Frequency Evaluator & Hiary Cubic Interface:**
   * Formalize the low-mode ($h \le (\log N)^C$) block polynomial absorption and direct evaluation in $O(R (\log N)^{O(1)})$ operations.
   * Specify the certified interface for the cubic exponential-sum evaluator (`cubicMoment K r q1 q2 q3` for $r \le D$, $|q_3| \lesssim K$) matching Hiary's Theorem 2.2, and wire its query count $O(H R \log N)$ into `CostPlan`.
5. **End-to-End Error & Scale Ledger:**
   * Combine low, middle, high, small-column ($a < X_0$), and Sladkey low-forest ($a > Y$) components at $N$ into a single error bound $\le 1/N$ and total deterministic runtime $N^{3/10+o(1)}$.