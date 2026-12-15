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

**Filling the spatial geometric-series gap:**
1. **Central diagonal ($ab = N$, i.e., $\xi = 0$):** Pairs $(a,b)$ with $ab = N$ and $X_0 \le a \le Y$ have $N/a \in \mathbb{Z}$, so $\cos(2\pi h N/a) = 1$ for every $h$. Summing $\sum_{j \ge 1} w_{T_j}(h) = (1 - \psi_{\text{low}}(h) - \psi_{\text{mid}}(h)) h^{-2}$ *before* applying Poisson summation evaluates the entire $ab = N$ contribution across all high bands **once**, via a single Euler–Maclaurin tail of $\zeta(2)$ and divisor enumeration of $N$ (at most $d(N) = N^{o(1)}$ terms).
2. **Spatial window & geometric tail ($ab \ne N$):** Group off-diagonal terms by the integer $m = ab \ne N$. For a fixed column $a \le Y$, the points $N - ab$ are spaced by $a$, so $|\xi_{a,b}| = T |N - ab|/a$ increases linearly with $|b - N/a|$. Define the spatial cutoff
   $$
   L_T := \frac{Y (c' \ln N)^2}{4T}.
   $$
   * **Interior ($0 < |N - m| < L_T$):** There are at most $2 L_T$ integers $m \ne N$ in this window. Factoring each integer $m$ (via deterministic trial division / Pollard–Strassen or sieve on $[N - L_H, N + L_H]$ of length $2L_H = O(N^{3/10}(\log N)^2)$) yields all divisors $a \mid m$ with $X_0 \le a \le Y$ in $N^{o(1)}$ time per $m$.
   * **Tail ($|N - m| \ge L_T$): Spatial geometric series.** For any fixed $a \le Y$, let $k \ge 1$ index the integer multiples $ab$ outside $(N - L_T, N + L_T)$ on either side, so $|N - ab| \ge L_T + (k-1)a$. Using $\sqrt{A + B} \ge \sqrt{A} + \frac{B}{2\sqrt{A + B}}$ (or bounding $\sqrt{TL_T/a + Tk} \ge \sqrt{TL_T/a} + c\sqrt{Tk}$), each step in $k$ decays faster than a geometric progression:
     $$
     \sum_{k \ge 1} \exp\!\left(-2\sqrt{\frac{T L_T}{a} + T(k-1)}\right)
     \le \exp\!\left(-2\sqrt{\frac{T L_T}{a}}\right) \sum_{k \ge 1} e^{-2\sqrt{T(k-1)}}
     \ll \left(1 + \frac{1}{T}\right) N^{-c' \sqrt{Y/a}} \le 2 N^{-c'}.
     $$
     Choosing $c' \ge 4$ makes the entire spatial tail across all $a \le Y$ and all bands $T_j \le N^2$ strictly $O(N^{-2}) \ll 1/N$. (For $T_j > N^2$, even $k=1$ has $|N - ab| \ge 1 \ge L_{T_j}$, so the interior window is empty and the geometric tail vanishes exponentially in $\sqrt{T_j/Y}$.)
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
1. **Finish the active high-band kernel:** `BandPartition.highThetaBand_partition` proves the finite telescoping identity. `BandWeight.highBandWeight` has proved support, $C^2$ regularity, scaling, and per-band Poisson summation. The exact derivative `highThetaBand' = -3η(3v−5)+6η(6v−5)` is now proved; derive quantitative stretched-exponential Fourier decay for the weighted kernel $\kappa(\xi)=\int_{2/3}^{2}\Phi(v)v^{-2}\cos(2\pi\xi v)\,dv$.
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