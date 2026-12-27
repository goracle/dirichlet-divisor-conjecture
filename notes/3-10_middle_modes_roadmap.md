# Roadmap: middle modes ($(\log N)^C<h\le 2H$)

Current-state document, not a log (history is in git). Overall 3/10 context: `3-10_roadmap.md`.
Details of the Hiary plan: `3-10_hiary_formalization_plan.md`, `3-10_lemma55_evaluation_plan.md`.
Modules live in `DirichletDivisor/FrequencyLocalized/`. Effort estimate: **~55% by effort, ~70% by statement count**
(the notes' estimate, not recomputed). Verify with a full `lake build` before trusting any "done".

## 1. What the band must deliver

On each dyadic shell $X_0\le X\le Y$, columns split into blocks $a=B+k$ of length $K_X=\lfloor X/R\rfloor$.
For each of $\le 2H$ harmonics and $O(R\log N)$ blocks, evaluate $D+1=24\log_2N+7694$ prefix moments
$$\mu_m=\sum_{k<K}(k/K)^m\,e\big(q_1k/K+q_2k^2/K^2+q_3k^3/K^3\big),\qquad |q_3|\le 2K,$$
to accuracy $\varepsilon=\texttt{midEvalEps}$ in polylog time. That gives $2HR\cdot N^{o(1)}=N^{3/10+o(1)}$.
Error ledger, call count, coefficient mass, key range, and the ceil/floor half split are done.

**Target statement** (the only consumer interface, do not change it):
`midEvaluatorFamily_of_paper` (`MidEvaluatorOfPaper`) needs a concrete $G$ with
`∀ N ≥ 2^36, PaperCubicAccuracy (G N) (midEvalEps N N / 2)` (def in `CubicHalfRecombine`), plus polylog cost.
$$\texttt{paperCubicSum}\to\int_x \texttt{quadSumF}(a,b,x)\cdot\texttt{cubicSumW}(j,x,c)\,dx\to\texttt{cubicEMMain}$$
via frequency decoupling (`CubicDecouple`, `CubicXSplit`), where the main term is an Airy-type integral
(5.27) (`CubicEMAiryBridge`), the $x$-integral is assembled by `CubicIntervalAssembly`, and `quadSumF` is handled by the quadratic ($q_3=0$) route.

## 2. Done (not tracked further)

Lemmas 5.1–5.4; Lemma 5.3 explicit in both regimes (`CubicLemma53Closed`); the Airy (5.27) evaluator in the paper's regime
(`AiryBoundedSel`, no dispatcher, ledger in `AiryLedgerPolylog`); Lemma 5.5 reductions for $\beta\le L$ (`QuadI1*`, `QuadI2*`,
`Lemma55SmallBeta`) and $\beta\ge L$ (`QuadWindow*`, `Lemma55LargeBand`) and `Lemma55FamilySum`; cubic saddle total error;
table size, off-grid Taylor interpolation, query cost, radix-two FFT row; Phase 1 (4.5)–(4.9) chain through `CubicPhase1Bridge` / `CubicPhase1Stop2`;
Phase 2 via the exact theta reduction (`TruncatedThetaReduction`, `QuadSumFTheta`) and the Mordell Chebyshev value-only oracle chain
through `MordellPhase2Pieces` / `QuadOuterPolyGlue` (middle of the fractional range only).

## 3. Open work packages (in dependency order)

**WP1. Reciprocity iteration (4.13)–(4.16) → Lemma 5.5 inputs. Main missing glue.**
Done (`ThetaReciprocityIter`, all axiom-clean): exact signed level with $x$ symbolic (`recipLevel2`: $A=\mathrm{round}(2\tau)$, $J$ rounds $z$, so $|\tau'|\le1/4$, $|z'|\le1/2$; $\tau'<0$ via conjugation); state-driven schedule (`schedLevel`, `schedStates`, lengths $n_{l+1}=\lfloor2n_l|\tau'_l|\rfloor$, so $2^l n_l\le n_0$); the telescoped identity (`schedIter`) and its terminal form (`schedIter_full`: after $\log_2n_0+1$ levels the top sum is the boundary terms alone); $\|\mathrm{coeff2}\|=1/\sqrt{2|\tau'|}$. A single schedule serves all $x$: $A_l,J_l,n_l$ do not depend on $x$ (only $z+\alpha x$ does), so no breakpoints in $x$ arise inside the iteration.
Also done: slope doubling ($|\alpha_{l+1}|\ge2|\alpha_l|$, `sched_slope_pow`), the window exit bound (`sched_window_exit`: if $2^L|\alpha_0|W>\delta$ then $|\alpha_L|W>\delta$), the kernel arguments of all boundary terms lie in $[-\tfrac12-\delta,\,2+\delta]$ while $|\alpha_lx|\le\delta$ (`sched_boundary_arg`), and the boundary error of replacing the exact kernel by an $\varepsilon$-approximation is $\le\varepsilon$ per level (`bd2_sub_le`).
Open:
- kernel range (done, `ThetaIterKernel`): `kernelKtAll p τ` is $2^{-p}$-accurate at *every* real $u$ for $0<\tau\le1/4$ (upward shift was already valid for all $u\ge-\tfrac12$; a downward shift $K(u)=G(u)-K(u+1)$ covers $u<-\tfrac12$), so no window $\delta$ is needed for the kernel; `schedRem_sub_le`: with $K_l=$`mordellK`$|\tau'_l|$ and its evaluator, $\|\mathrm{rem}_{\rm approx}-\mathrm{rem}\|\le L\sqrt{n_0}\,2^{-p}$ for each $x$ (all levels $\tau'_l\ne0$), and `schedKExact_diff` supplies the difference equations for `phase1_pointwise` / `phase1_piece_integral`. The window $\delta$ and `sched_boundary_arg` are therefore no longer on the critical path.
- degenerate levels: when $n_l>0$ and $\tau'_l=0$ the sum is a geometric series; done (`ThetaDegenerateLevel`: closed form `thetaSum_zero_tau_closed`, modulus $\le1/(2|z'|)$ for $0<|z'|\le\tfrac12$). Still open: wiring it into the schedule as a stop (pole case $z'=0$ gives modulus $n$). The $(M,n_L)$ conditions are done (`sched_beta_le_of_cond`: $M^2\le3\Lambda n_L^2\Rightarrow|\beta|\le\Lambda$; `sched_four_sqrt_beta_le`: $16M^2\le3K^2n_L^2\Rightarrow4\sqrt{|\beta|}\le K$). Tiny $|\tau'_l|$ is *not* a problem: $n_{l+1}=0$ and the product bound below still holds;
- `sched_prod_le` ($\prod_{j<l}\|\mathrm{coeff2}_j\|\le\sqrt{n_0/n_l}$, floors go the right way) and `sched_total_error` (accumulated boundary error $\le L\sqrt{n_0}\,\varepsilon$ given $\varepsilon$-accuracy at the boundary arguments of levels with $n_l>0$) are done; $\varepsilon$ must then be $2^{-b}/(L\sqrt{n_0})$;
- Lemma 5.5 match is done (`ThetaIterLemma55Match`): `coeff2_affine` (signed $a_1=z'\alpha/(2\tau')$, $a_2=\alpha^2/(4\tau')$, same formula for both signs of $\tau'$), `sched_coeff_prod`, and `sched_integrand_eq`: $e(-xy)\cdot\prod\mathrm{coeff2}\cdot e((z_L+\alpha_Lx)k+\tau_Lk^2)=\mathrm{schedD}\cdot e(z_Lk+\tau_Lk^2)\cdot\mathrm{quadPhase}\,((\alpha_Lk-\mathrm{schedA1})-1\cdot y)\,\mathrm{schedB}\,x$, i.e. $\theta=1$, $\beta=$ `schedB` $=\sum_{l<L}\alpha_l^2/(4\tau'_l)$ (signed), $\alpha=\alpha_Lk-$`schedA1`; `quadOuterTermLin_conj` reduces $\beta<0$ to $\beta>0$ with all signs flipped. The family sum is then `lemma55_large_band_family` (or the small-$\beta$ lemma) with weights $\mathrm{schedD}\,e(z_Lk+\tau_Lk^2)$, $k<n_L$.
- Size of $\beta$ (done, `sched_beta_abs_le`): with $M=|\alpha_0|n_0$ and $n_L>0$, $|\beta|=|\sum_{l<L}\alpha_l^2/(4\tau'_l)|\le M^2/(3n_L^2)$. Proof: $|\alpha_l|n_l\le M$ (`sched_alpha_len`; $n_{l+1}>0$ forces $\tau'_l\ne0$, `sched_tau_ne`), $|a_{2,l}|\le M^2/(4n_{l+1}^2)$, and $\sum_{l<L}n_{l+1}^{-2}\le\tfrac43n_L^{-2}$ since lengths at least halve. So the large-band hypothesis $4\sqrt\beta\le K|\theta|$ ($\theta=1$) holds if $4M/(\sqrt3\,n_L)\le K$, and the small-$\beta$ lemma applies if $M^2/(3n_L^2)\le\Lambda$: both are conditions on the Phase 1 data $(\alpha_0,n_0)$ and the stop length $n_L$.
- Phase 1 wrapper (done, `ThetaPhase1Wrapper`): `phase1State a0 αG b0 i = (a0, αG/2^i, b0)` is the iteration's start state for `phase1G (thetaG0 n0 a0 αG b0) i` (`n0 = K`); `phase1_pointwise` expands the Phase 1 factor, and `phase1_piece_integral` gives, for any $u,v,y$ and any number $L$ of levels with $\tau'_l\ne0$ and Mordell kernels,
  $\int_u^v G_i(x)e(xy)\,dx=\sum_{k<n_L}\mathrm{wt}_k\int_u^v\mathrm{quadPhase}\,(\alpha_k+y)\,\beta\,x\,dx+\int_u^v\mathrm{rem}(x)e(xy)\,dx$
  with $\theta=-1$ (outer phase $e(+xy)$), $\beta=$`schedB`, $\alpha_k=\alpha_Lk-$`schedA1`, $\mathrm{wt}_k=$`schedD`$\cdot e(z_Lk+\tau_Lk^2)$, `rem` $=$ `schedRem`.
- Remaining to feed Lemma 5.5: (i) recentre the edge intervals $[1/4,1/2]$, $[-1/2,-1/4]$, $[1/4,3/4]$ to $[0,w]$ and put the outer $y$-integral $\int_0^K y^je(cy^3+\eta y)\cdots$ around `phase1_piece_integral` (`QuadI1Recentre*`, `CubicPhase1Piece`, `CubicPhase1Lead` do the Fubini and recentring); (ii) the exact `rem` is **not small** and must be evaluated, not discarded: numerically (exact schedule, $x\in[-\tfrac14,\tfrac14]$, 522 random $(n_0,a_0,b_0,\alpha_G/2^i)$ samples) $\max_x|\mathrm{rem}|/\sqrt{n_0/n_L}$ has median 2, maximum 11.5 (spikes where some $\tau'_l$ is small), versus $|G_i|\approx2\sqrt{n_0}$, so $\mathrm{rem}/\mathrm{main}\sim C/\sqrt{n_L}$; at full depth $\mathrm{rem}=G_i$ exactly. Paper bound: $|\mathrm{rem}|\le\sum_{l<L}\sqrt{n_0/n_l}\,|bd_l|$ with $|bd_l|\lesssim\sqrt{n_l/n_{l+1}}$ (from $|K(v+b)|\le|K(v)|+b\sqrt2/\sqrt\tau$ and $\tau'_l\ge n_{l+1}/(2n_l)$), giving $|\mathrm{rem}|\lesssim\sqrt{n_0/n_L}$ (geometric in $l$); done (`MordellKernelBase`: $\|K_\tau(u)\|\le3/\sqrt{2\tau}$ for $|u|\le\tfrac12$, so `Bhalf` is now provable; `ThetaRemBound`: $\|K_\tau(v)\|\le(4+2|v|)/\sqrt{2\tau}$ for all $v$, and `sched_rem_norm_le`: $\|\mathrm{rem}\|\le35\sqrt{n_0/n_L}$ for exact kernels whenever $n_L>0$ and $|\alpha_lx|\le\tfrac12$ at all levels). Evaluation is WP2 (Taylor on subintervals in $x$, $K(u_0+\alpha_lx)$ with $|\alpha_l|\cdot$subinterval small);
(iii) conditions on $(M,n_L)$ for the large-band / small-$\beta$ hypotheses, the signed/zero $\beta$ cases (conjugate or closed form), and the choice of $L$ vs the window $\delta$; (iv) $\tau'_l=0$ levels and tiny $\beta$ (paper's $1/K^3\le|\alpha_2|$ caveat); (v) Phase 1's stop at level $m$ with $\alpha_G=\pm1$, $K\mapsto N_m=K/2^m$ and the count of levels matching `phase1_level_len_cond`.

**WP2. $x$-side remainder shapes and the edge bands.** Depends on WP1.
- Split $[-1/4,1/4)$ into $\le4$ pieces where floor/ceil are constant; write the remainder as $O(\Lambda)$ terms of shapes (4.20) $x^r$, $x^re(\alpha xK)$, Gaussians, (4.21) boundary integrals, (4.22) explicit exponentials in $\omega$. Plain $x^r$ weights ($r=O(\log K)$) go straight to Lemma 5.5; (4.21) needs the dyadic Taylor (4.23) (`DyadicTaylor`, $1/(A+x)$).
- Central Taylor (done, `MordellKernelTaylorX`): `mordellK_taylor_x` / `mordellMoment_taylor_x` give, on a subinterval $|x-x_c|\le h$, $\|K(\tau,u_0+\beta x)-\overline{\theta\sum_{k<n}(\beta(x-x_c))^kD_k/k!}\|\le(\cdots)(|\beta|h/r)^n/(1-|\beta|h/r)+$ quadrature error, uniformly in $\sigma=2\tau$, where $D_k=$ `iteratedDeriv k (mordellRiemannSum σ Y N)` at $a=u_0+\beta x_c$, valid when $2(|a|+r)<\sqrt2/2$ and $|\beta|h<r$ (a thin wrapper over `mordell_quadTaylor_unif`; the Chebyshev chain `mordell_outer_pieces_middle` covers the same range). Pieces needed: $\lceil 2|\beta|W/r\rceil$ for an $x$-range of half-width $W$.
- **Edge $|u|\ge\sqrt2/4-r\approx0.35-r$ (genuinely open, not started).** The central range only reaches $|u|\lesssim0.35$, so about 30% of the fractional range (up to $|u|=1/2$, where the kernel is queried after normalisation to $|z'|\le1/2$) is uncovered, not just a thin boundary layer. The Chebyshev/Taylor chain needs the Mordell moment bounded on a complex disc, and $K(u)$ has a near-pole $1/(2\pi\theta(u+1/2))$ at each half-integer for small $\sigma$, so no $\sigma$-uniform polynomial bound exists there (this is real: $|K(u)|+|K(u+1)|\ge2/\sqrt{2\tau}$ by the step-1 relation). Plan: peel the $l=0$ Watson term and its mirror analytically (`halfApprox`, `MordellSeries`, `MordellHalfFixedPoint`), Taylor/Chebyshev the smooth remainder (its next singularities are at distance $\sim1$, so radius $r\sim0.9$ is plausible), keep the singular piece $E(\sigma,u+\tfrac12)$ as an explicit weight in $x$. Numerics (σ from 1e-1 to 1e-6, peeled integrand $S=M_0-2E(\sigma,u+\tfrac12)$, exact quadrature): $\max|S|\approx0.19$ for real $u\in[-\tfrac12,-0.2]$ and $\le0.38,\,0.65,\,0.80$ on complex discs of radius $0.3,\,0.5,\,0.7$ about $-\tfrac12$, flat in σ (while $|M_0|\approx1/\sqrt\sigma$ there), so the σ-uniform bound is true with room. First lemma (done, `MordellPeeledBound`): `norm_mordellPeeledC_le`: for $\sigma>0$, $\|u+\tfrac12\|\le r<\sqrt2/4$, $\|\int(\text{peeled integrand})\|\le8/(\pi(\sqrt2/2-2r))$, uniform in $\sigma$; peeled integrand $=\mathrm{num}\cdot(1/\cosh z-2e^{-z}\mathbf 1_{y>0})$, using $1/\cosh z-2e^{-z}=-e^{-2z}/\cosh z$. Proved radius is $0.35$ (crude norm bounds; numerics allow $0.7$). Done (`MordellPeeledTaylorX`): `differentiable_mordellPeeledC` (entire in $u$: weight $\le3$, Gaussian domination) and `mordellPeeled_taylor_x`: on $|x-x_c|\le h$, $\|P(u_0+\beta x)-\sum_{k<n}(\beta(x-x_c))^kP^{(k)}(a)/k!\|\le C(|\beta|h/\rho)^n/(1-|\beta|h/\rho)$, $C=8/(\pi(\sqrt2/2-2r))$, whenever $|a+\tfrac12|+\rho\le r<\sqrt2/4$, $a=u_0+\beta x_c$ (exact derivatives, no quadrature). Still to do: (a) $\mathrm{peeled}=M_0-2E(\sigma,u+\tfrac12)$ (split the integral; $E$ is a Gaussian-type integral in affine $u$); (b) done (`MordellPeeledQuad`): $e^{-2\pi\theta y}$ is the shift $u\mapsto u+1$ of the numerator, so $P(u)=\int_{y\le0}g(u,y)-\int_{y>0}g(u+1,y)$ with $g=$ `mordellIntegrandC` (`mordellPeeledC_split`); on each half $\|\mathrm{num}\|\le1$ gives a σ-uniform Lipschitz constant, hence `mordellPeeled_quadrature_error` ($8e^{-cY}/c+L\,Y^2/N$, $L=2\pi\sigma Y+2\pi(\tfrac12+r)+\pi\sqrt2$) for the two-half Riemann sum `mordellPeeledRiemann` (a finite sum of `mordellIntegrandC` at $u$ and $u+1$), and `mordellPeeled_taylorR` (Taylor of $P$ with the *Riemann-sum* coefficients, error $(C(s/\rho)^n+E)/(1-s/\rho)$). Open: the cost/size of the coefficients $\partial_u^kR(a)=\sum c_y^kg$ (explicit, each $c_y^k g$ is a closed form) and the choice $Y,N,n$ for accuracy $2^{-p}$; (c) the mirror edge $u\to+\tfrac12$ (conjugation/reflection); (d) the explicit $E$ weight. Then the complex-slope $\mathrm{quadPhase}$ (check `QuadOuter*` generality).
- `ThetaNormalize` integer-shift breakpoints for $z=a+\alpha x$ do not arise inside the scheduled iteration ($A_l,J_l$ are $x$-independent); only the floor/ceil pieces of the *kernel argument* remain.

**WP3. Lemma 5.5 as one packaged, polylog statement.** Mostly parallel to WP1.
Both branches exist; missing: one explicit `lemma55_explicit` that instantiates the Airy/saddle regime hypotheses with the paper's ranges
($\Delta\ge\Lambda$, $\eta_4=O(1)$, $\eta_3=O(K_1^3)$), shows masses/orders are polylog (`R, m', T, N`), and states the output cut points. Check what `Lemma55FamilySum` already delivers before writing.
Include: the $\beta\ge L$ window tiling (which $(a,d)$ tile $[0,K]$, the gaps), and that Lemma 5.5's cut points never fall inside an Airy window (otherwise only the trivial window bound applies).

**WP4. Phase 1 evaluator data and parameters.** Depends on WP1.
Done (`CubicNearPieces.near_partition_pieces`): the Lemma 5.3 near evaluation with explicit $N=\lceil\pi|t|(z-w)\rceil+\lceil2A/\eta\rceil+1$ pieces and any $(K,D,e)$ meeting `ExplicitParams` per piece (no $s\le l$ restriction); also done: `ExplicitParams.mono`, `explicitParams_exists` (explicit sums over pole orders), `lemma53_near_explicit` (all of $N,K,D,e$ explicit with halving time $m=s+1$ (`pole_ratio_halving`) and $(1-\rho)\|\tau-k_0\|=1$ (`pole_gap_one`), so $D_j=(s+1)\,\mathrm{clog}_2\lceil1/\delta\rceil$ is polylog, any $s\ge1,l$, target $\eta/(2N(1+c_0))$, $c_0=\sum_i\|\mathrm{farCoeff}\|\,2R^i$). Also done: `explicit_K_le` ($K\le s+1+(l+1)(\lceil12\pi s^2(s+1)/\eta'\rceil+1)$, $W=1$), `polePolyL1_le` ($L\le((D+1)(K+s)^D)^r$, hence $e=O(r(D\log K+\log D)+\log1/\eta')$). Operation count: `lemma53_near_explicit_ops` ($N$ pieces, order $l+1$, `nearCostEnvelope`). Also `explicit_D_le`: $D\le(l+1)(s+1)\,\mathrm{clog}_2\lceil1+3(1+s(l+1)2^l)/\eta'\rceil$. Also `explicit_e_le` ($e\le(l+1)((l+1)\mathrm{clog}_2\lceil(D+1)(K+s)^D\rceil+\mathrm{clog}_2\lceil3/\eta'\rceil)$) and `clog_ceil_mul_pow_le`. One cost theorem done: `lemma53_near_explicit_cost` (accuracy $\eta$, explicit $N$, polylog bounds on $K,D,e$, ledger $\le$ `nearCostEnvelope`). The moment-call cost $c$ is the low-mode evaluator's (a parameter of the ledger, owned by the low-modes WP). Per-level Phase 1 parameters: `CubicPhase1Params` (`phase1_M_choice`: $M=\lceil8\log(K/\varepsilon)\rceil+1$ when $32\log(K/\varepsilon)+8+j\le K/4$; `phase1_eta_delta_choice`: $\eta w+\delta\le\xi/2$). `phase1_level_four_explicit`: one level with explicit $M,\eta,\delta$ gives error $\le B\varepsilon/2+\xi/2$ (edge pieces: `phase1_level_edge_explicit`, error $\le2(B\varepsilon/4)+\xi$). Remaining: the sum over $O(\log K)$ levels against `phase1_total_normalized`, and the evaluator data per level (table via `lemma53_near_explicit_cost`, lead from Lemma 5.5); then the `zfEval` costs over $N$ pieces; wire into per-level Phase 1 parameters. Earlier plan: cost endpoint tables $T$ through `QuadraticPrefixMoment` + the quadratic evaluator with explicit counts. `CubicLemma53Cost` does **not** apply (`lemma53_closed` needs $s\le l$; Phase 1 pieces have $K_i$ terms with $l=O(\log K)$); accuracy of $T$ is fine (`CubicPhase1Table`, `lemma53_near_accuracy`).
Also: per-level $\varepsilon,M,\eta,\delta$; the $\Lambda$ condition $4M+j\le K/4$; $O(\log K)$ levels × $O(\nu)$ terms; instantiate $V_k$ in the boundary stop with the real `nearEval` sums.

**WP5. Assemble $G$ and prove `PaperCubicAccuracy`.** Depends on WP1–4.
State of play: `paperCubicSum` $=K^{-j}\cdot$`cubicSumW (K+1)` via `cubic_decouple` (`CubicXSplit`); Phase 1 telescopes it (`phase1_unroll`) into per-level `phase1Four`/`phase1Edge` terms plus the stop term `phase1Main r`; `phase1_total_theta_near` gives the per-level terms with near-evaluator tables and lead values. The stop term `phase1Main r` is again a lead-plus-rem integral (`phase1_lead_eval_any`, $u=-1/4,v=1/4$). Missing for WP5 proper: (a) parameter dispatch (arbitrary $L$ and $c\le L^{-2}$ versus $K=2^Rs$, `phase1_level_len_cond`, `hlarge`, `hmin`); (b) the stop-level value; (c) combining everything into one $G(L,j,a,b,c)$. All of it is only meaningful once the lead/stop values are computable (see the open WP4 gap), so that is the next piece of work.
The EM main term (via `CubicEMAiryBridge`), the two endpoint terms and $2M$ Bernoulli terms of `cubicEMMain` (closed-form derivatives of $(y/K)^je(cy^3+xy)$ at $0,K$; needs an operation count and rounding only), the $x$-integral assembly over $[u,v]$, and the Theorem 2.2 statement as one evaluator with error $2^{-p}$.

**WP6. Bit-cost model (risk R5).** Can start now on finished pieces.
- Real-arithmetic operation counts → certified bit operations for the Airy/saddle ingredients (rounding propagation `saddleApprox_rounding_err` exists; `airyLinApprox` rounding does not).
- Precision: per-integral accuracy must be $\varepsilon\sim e^{-c\nu}$ in the $\beta\le L$ branch ($I_2$ weight mass reaches $e^{2\pi|\beta|}$); budget $O(\nu)$ extra bits per word. The $\beta\ge L$ branch is the cheap one ($\|F_\infty\|\sim\beta^{-1/2}$).
- Extra working precision $O(n\log K)$ from the Phase 2 size recurrence (benign: polylog bits, not a quasi-polynomial operation count).
- Mordell evaluator costs: the Chebyshev route needs $n,p=O(\log 1/\varepsilon)$; carry the node-evaluation cost.
- Closed already: query-coefficient widths (`CubicQueryCoeffWidth`, $e+3$ bits).

**WP7. Precomputation table (risk R3).** Independent of WP1–5.
Shell bookkeeping is done (`CubicTableBudget`, `MidHiaryTableBudget`: $\sum_X K_X^{4\mu_X}\le J+18N^{4/15}$, six-grid counts under Hiary's three table-dimension inequalities). Unproved:
FFT fill operation count and its width contract (`CubicTableFillBitCost` still carries entries up to $2^TK^l$ as a hypothesis), interpolation runtime, certified bit operations.

**WP8. Close the contract.** Apply `midEvaluatorFamily_of_paper` to the concrete $G$; discharge its polylog `cost` hypothesis from WP4–7.

## OPEN WP4 GAP (must be discharged, not left as a hypothesis)
The Phase 1 lead values `L i, Le₁, Le₃` (integral of `phase1G · cubicIntegrand` over each piece) exist at every accuracy (`phase1_data_exists`, via `phase1_lead_eval_any`) but only as existentials. There is no computable evaluator with a cost bound. WP5 therefore carries "lead values computable at cost ≤ polylog" as an explicit, named hypothesis. To discharge it: an explicit evaluator for the Mordell kernel integrals (polynomial coefficients of `mordellK_poly_exists` made explicit via the Chebyshev/Taylor route, edge peel `E`, step relation), with operation counts; this is the WP2 edge/Chebyshev work plus WP3.

## Explicit evaluators (current)

Explicit means: closed-form parameters, an explicit finite-sum value, and a stated error bound; cost is the
hand-synchronised ledger style of `AiryBoundedSelOps` (value and ops are not tied in one formal object yet; WP6).
- Mordell kernel: `mordellMoment_all_fixed` / `mordellK_all_fixed` (`MordellAllFixed`): degree `mordellAllN`, coefficients
  `mordellAllCoeff` / `mordellKCoeff` on any window `|u0+βx|≤1/2`, `|β|w≤1/20` (central, left edge, right edge by evenness;
  `MordellCentralExplicit`, `MordellEdgeExplicit`, `MordellEdgeFixed`, `ExpTailExplicit`). `mordellK_window_explicit`: integer-shift
  window cutting with the explicit alternating sum of quadratic phases.
- Airy: `airyEvalSel` (`AiryBoundedSelExplicit`) is the explicit value of `airyApprox_bounded_sel` with closed-form `P, n, nm`.
- Lemma 5.5, β≥L: `lemma55_large_value_pos/neg` (`Lemma55LargeValue`), closed-form cut `quadCut`, `lemma55_band_value`, `lemma55_family_value`
  (`Lemma55FamilyValue`), and `phase1_lead_value` (`QuadPhaseLeadValue`): Phase 1 lead = rem integral + `phase1LeadVal` up to the
  Lemma 5.5 ledger, with all Airy windows by `airyEvalSel`.
- Lemma 5.5, β≤L: `lemma55_small_beta_explicit` (`Lemma55SmallBetaExplicit`): closed-form split `sLo`/`sHi`, value `smallBetaVal` built from
  `i1RegionVal` (`QuadI1RegionValue`: windows `quadI1WinVal` with explicit Taylor coefficients `invPowC` (`QuadI1CoefChain`) and Airy windows
  `airyWinGen` (`AiryWinGen`, any interval)) and `i2AiryPV` (`AiryI2Value`), error ledger `smallBetaErr`.
- Rem integral, explicit (done): `bandValAll` (`Lemma55BandAll`, Lemma 5.5 for every beta>0 by dispatch), `xmomentVal`/`xmomentShiftVal`/`xmomentReflVal`
  (x-moments, both signs of the slope), `outer_weight_value(_refl)`, `rem_term_value_neg/pos/zero` (outer integral against a polynomially approximable weight, all signs of q2),
  `remI` calculus (`RemIFun`: add, smul, sum, error), pure quadratic-phase weights (`qampVal/qampErr`, `QuadQAmpValue`), single Mordell-kernel terms
  (`kterm_rem_value_*`, `kterm_conj_rem_value_*`, `QuadKTermValue`), the full `mordellK_window_explicit` approximant incl. boundary phases
  (`kwinValAll`/`kwinErrAll`, `QuadKWindowValue{,D,Z,P,All}`; zero case needs a caller-supplied bound B and eta>0), window gluing (`RemIGlue`: split, partition, value-error composition).
- Remaining WP4: conjugate-kernel form of the full window value, per-level window choice (window length with |beta|w<=1/20 and the segment condition, i.e. the
  `schedRem` per-level `bd2` terms and their KTerm decomposition), summing over levels, the small-`n_L` rem integral inside `phase1_total_theta_near`,
  replacing the existential lead values, then the hand-synchronised operation-count ledger.
- (superseded list) Still existential: the small-β branch (`lemma55_small_beta*`, `QuadI1*`/`QuadI2*`), the rem integral when `n_L` is small (`RemEv`), and
  the hand-synchronised op counts. The explicit Phase 1 lead for the large-β regime is the remaining WP4 closure to wire into WP5.

## WP4: explicit rem integral done; lead is the remaining existential (current)

Done and building: `KTermDispatch.kterm_value` (explicit value `ktVal` and error ledger `ktErr` of the rem integral of any kernel term `KTd`, slope sign β>0 / β<0 (mirror) / β=0, plain and conjugate; per-window zero-case bound chosen automatically by `lvB`/`zeroBnd`), `SchedRemData` (`schedRem` as an explicit sum of `KTd` terms, `schedRem_explicit`), `schedRem_value` (`schedRemVal`, `schedRemErr`), and `Phase1LeadExplicit.phase1_lead_explicit` (lead = `Kn^{-j}·schedRemVal` + `phase1LeadVal` up to the Lemma 5.5 ledger plus `Kn^{-j}·schedRemErr`).

Caveat: `phase1_lead_explicit` inherits the first-order Lemma 5.5 ledger of `phase1_lead_value`, which has the precision floor (see the barrier section above), so it only reaches coarse accuracy. The route-B lead (`phase1_lead_eval_hp`, `lb_large_beta_exists2`) reaches any δ but its value `V` is existential: the ray sweeps (`sweep_far_airy`, `regionA2/E2`, `lb_pieceA2/E2`), the Gaussian-peak piece and the central strips are built from `AiryApprox` oracles with existential dyadic counts `n, n'`.

Finding while scoping (1): the sweep value `V` of `far_window_approx` is `Σ_k c_k v_k` with `c_k = (-i)(-2π)^k/k! · rayMoment β m0 k`, and `rayMoment β m0 k = ∫_{(0,∞)} t^k e^{-2π m0 t} e^{2πiβt²} dt` is itself an improper integral. So an explicit sweep needs an explicit evaluator for `rayMoment` first: truncate at `T` (tail `≤ e^{-2π m0 T} k!/…`), Taylor-expand `e^{2πiβt²}` with remainder, and use the finite closed form of `∫_0^T t^n e^{-2π m0 t} dt` (incomplete-gamma finite sum). (The full series diverges, so truncation at `T` is required.) The Airy oracle values `v_k` are already explicit by `airyEvalSel`.

Done (route-B explicit lead, building, no sorry): `RayMomentValue` (`rayVal`, `rayMoment_value`), `RayMomentExists` (`ray_exists`, chosen evaluator `rmfC`, `rmfC_spec`), `QuadFarAiryValue`/`QuadDyadicFarValue`/`QuadSweepValue` (explicit far-window, dyadic and sweep values `fawVal`, `sweepVal`, closed-form count `sweepN`, ledger `sweepErr + sweepRhoErr`), `QuadRegionValue` (regions A, E, C with explicit values), `QuadLbValue` (partition `lbQ1..lbQ4`, `lb_value_explicit`), `QuadLbBound` (`sweepN_bound`, `sweepRho_le`/`cRho`, per-piece ledgers, `lb_value_bound`), `QuadLbParams` (`lbVal`, `lb_value_exists`, `lb_value_final`: for any δ>0 there are N, g, w', εG, εo, ρ0 such that `lbVal` (built from oracle evaluators `ovf1 ovf2 vG` of accuracy εo, εG and `rmfC β ρ0`) is within δ of the lead integral over [0,K]).

Done: `QuadPhaseLeadTotal.phase1_lead_total_value` ($\int\!\int\approx K^{-j}\,$`schedRemVal` $+$ `phase1LeadValHP`, error $K^{-j}\sqrt{n_0n_L}\,\delta+K^{-j}\,$`schedRemErr`; no smallness hypotheses beyond $\beta>0$, $K>0$, $n_L>0$, $\tau'_l\ne0$). (`QuadPhaseLeadHPValue.phase1_lead_value_hp` with the trivial rem bound needs $\varepsilon_0\gtrsim35wK\sqrt{n_0/n_L}$, so it is not usable at small accuracy.) Done: the whole rem ledger now rests on `lb55Val`: `xmomentShiftVal/Err`, `xmomentReflVal/Err` use it with the single accuracy $\varepsilon$ (error linear in $\varepsilon,\varepsilon_A$; $R,m$ are now unused dummies), so `schedRemErr` has no precision floor. Done: `QuadErrCont.schedRemErr_exists` (any target $T$: $\delta,\eta$ from the accuracy-free floor `schedRemErr_floor`, then $\varepsilon,\varepsilon_A$ by continuity `schedRemErr_continuous`); `QuadPhaseLTotal.phase1_L_total_edge`: explicit value $K^{-j}\,$`schedRemVal`$+$`phase1LeadValHP` within any $T$ of the Phase 1 integral on $[u,v]$ when $\beta=$`schedB`$>0$, $L\ge1$-type conditions ($n_L>0$, $\tau'_l\ne0$). Done: `QuadPhaseAnyValue.phase1_L_total_any` / `phase1_L_total_mid` (any sign of $\beta$, any $L$ with $n_L>0$, via `qampVal`; explicit value $K^{-j}$`schedRemVal`$+\sum_k C_k\,$`qampVal`, parameters existential). Done: `QuadPhaseAnyValue` (any sign of $\beta$, any $L$ with $n_L>0$): `phase1_L_total_explicit` / `phase1_L_explicit_mid`, the Phase 1 window integral is within any $T$ of the explicit value `phase1LValAny`, whose parameters `phase1LPar` are explicit formulas (`QuadErrAff`: the rem ledger and the lead's `qampErr` sum are exactly affine in $(\varepsilon,\varepsilon_A)$; `schedRemErr_param`, `qampSum_param`). Cost ledger: (i) `lbPar` is now explicit (`lbParE`, `lbN0` closed form) and (ii) the ray-moment evaluator `rmfC` now uses explicit cutoff `rayT` and order `rayP` (`RayMomentExplicit`, `ray_explicit`), so `lb55Val`, `qampVal`, `schedRemVal` and `phase1LValAny` contain no choice. Remaining: (iii) define call counts of these values and bound them with `airySelCost_polylog`. Call counts: `QuadCallCounts` (`phase1Calls_poly`: polynomial in the size $S$ of term, level, window, Mordell-degree and band counts); `MordellSizes.centralN_le` ($\log(1/\delta)$). The remaining quantitative core is a lower bound $\delta\ge N^{-O(1)}$ for `remParDelta`/`remParEps`/`qsParEps` (they are defined by affine coefficients of the ledgers: needs coefficient-size bounds of `schedFloorA/B`), which turns $S$ into a polylog in $N$. Size bounds done: $|\prod\lambda|\le\sqrt{n_0}$ (`QuadPrefixBound`), `schedFloorA_le_sqrt` (floor coefficient independent of window count, telescoping), `lvFloorB_le` (η-floor of a level, given uniform band weight $W$; `QuadFloorBSize`). Separate big pieces left for $\delta,\eta,\varepsilon\ge N^{-O(1)}$: (a) a bound on $W$, which needs $\|\texttt{mordellKCoeff}\|$ (Taylor coefficients of the Riemann-sum approximants `mordellRiemannSum`/`mordellPeeledRiemann`; a Cauchy estimate on a complex disc, none in the library yet), the band count $b$ (window index, $\le$ poly in state sizes) and $2/\sqrt{2\tau}\le 2\sqrt{n_0}$ from $|\tau'_l|\ge 1/(2n_0)$ (length rule); (b) size of the affine coefficients $F(1,0)-F(0,0)$, $F(0,1)-F(0,0)$ of the ledgers at $\varepsilon=1$, same ingredients. **Risk R6 (found while sizing the ledger).** The explicit edge Mordell cutoff is $Y=\max(1,(\mathrm{edgeL}(\delta)+1)/(\pi\sigma))$ with $\sigma=2|\tau'_l|\ge 1/n_0$ (the length rule only gives $|\tau'_l|\ge 1/(2n_0)$). So the edge degree `edgeDeg` and the coefficient amplitude $e^{\pi Y_{\max}/10}$ scale like $n_0$, i.e. polynomial, not polylog, in $N$; the central windows are fine ($Y\sim\log(1/\delta)$). Consequences: bit precision $\sim\log$ of the amplitude is $O(n_0)=O(N^{3/10})$ and the number of Mordell terms per edge window is $O(n_0)$, which would exceed the $N^{3/10+o(1)}$ budget when multiplied by the window count. Either (a) a sharper cutoff $Y\sim\sqrt{\log(1/\delta)/\sigma}$ plus a better coefficient bound, or (b) the paper's level analysis shows small $|\tau'_l|$ levels have small $n_l$ (sum of costs telescopes $\prod n_l/n_{l+1}$), or (c) a different expansion for small $\sigma$. Assessment: (b) does not follow from the length rule alone ($n_l$ can be large with $n_{l+1}=1$; only the *product* $\prod n_l/n_{l+1}=n_0/n_L$ telescopes, not the sum), so the cost of one tiny-$\tau'_l$ level can be $\asymp n_l/n_{l+1}$; (a) improves $Y\propto\sigma^{-1}$ to $\sigma^{-1/2}$ (degree $\asymp Y$ since $|\beta|w\le 1/20$ and $|\beta|wY$ governs the Taylor degree), still polynomial in $n_0$, not polylog; the true cure must either shorten windows ($|\beta|w\lesssim 1/Y$) at the price of a $Y$-fold window count, or use a different expansion for small $\sigma$ (c), or stop the reciprocity iteration before such a level and sum the remaining $n_l$ terms directly. The ledger below is therefore stated parametrically in $1/\tau_{\min}$. To be settled before closing the ledger. Still to do for the cost ledger: bound the sizes (bit lengths, term counts $n_L$, `mordellAllN`, window counts $20N$, band orders) of these explicit parameters, then #terms $\times$ `airyBoundedSelOps`. Correctness-wise `phase1_data_exists` already supplies $L,L_{e1},L_{e3}$ (existential); the explicit values matter for the operation count. Previously: Remaining for WP4: (4) an existence-of-parameters theorem making `schedRemErr` $\le$ any target: choose $\delta$ (truncation, floor term $K^{j+1}(x_b-x_a)\|\gamma\|\delta$ summed over windows) and $\eta$ first, then $\varepsilon,\varepsilon_A$ (affine in them for fixed $\delta,\eta$, coefficients from `mordellAllN`/`mordellKCoeff`/`bdLam` sums and `xmomentErr` coefficient norms), $\delta$ for the lead, then wire into `phase1_total_explicit` / `phase1_total_theta_near` for L, Le₁, Le₃ (also the small-β branch `lemma55_small_beta_explicit`); (5) operation-count ledger (#terms × `airyBoundedSelOps`, polylog bounds, sizes of N, T, P in `rmfC`, which are only existential so far and need explicit formulas for the cost bound).

## 4. Open question to settle first

The notes disagree on Lemma 5.6: one says the $x\to\infty$ incomplete-Gamma step and its reduction to $O(\nu)$ quadratic sums are unformalized; a later note says only the uniform/tail bounds (`quad_uniform_interval_le`, `quad_tail_converges`) exist and are already what the $\beta\ge L$ windows use. Decide whether the sum extension (5.34) is needed in the final assembly. If so, add it as a work package under WP3.

## 5. Order of attack

1. WP1 and WP2's edge-band lemma first: they are the only real research risk, and WP4/WP5 wait on them.
2. WP3, WP6 and WP7 in parallel; they touch separate files.
3. WP4 → WP5 → WP8.

**Fallback (unverified):** an elementary route (finer subblock splitting of the low-band absorption, no Hiary) costs $H^{4/3}(N/X_0)^{1/3}$ in this band and
re-balances to exponent $11/36\approx0.3056$ ($H=N^{1/18}$, $X_0=N^{11/36}$, $Y=N^{13/36}$). It misses 3/10; keep only if WP1–2 stall.

## Lead y-integral status (current)

- `QuadPhaseRecentre`: recentring `[u,v] → [0,v-u]` and `phase1_lead_outer_decomp` (lead = Σ_k C_k ∫ quadOuterTermLin u … + rem integral).
- Lemma 5.5 large-β band and `lemma55_large_band_family` are now η-general (linear phase η, was η=0).
- `QuadPhaseLead55.phase1_lead_family_approx`: lead − rem integral − w is within Σ‖C_k‖·lemma55LargeErrAbs, under the large-β hypotheses (4√β ≤ K, 64K^{2j+6} ≤ ε²K√β).
- `QuadPhaseRemInt.phase1_rem_integral_le`: rem y-integral ≤ 35√(n0/n_L)(v-u)Kn (trivial bound; needs |α_l x|≤1/2 on [u,v]).
- `Lemma55SmallFamily.lemma55_small_beta_family`: weighted family of small-β integrals (airyPhase form; bridging airyPhase c 0 η 0 to quadOuterTermLin is still to do). rem ≤ ε once n0(35(v-u)K)²≤ε² n_L (`phase1_rem_integral_le_eps`).
- `CubicPhase1Total.phase1_total_explicit`: all-level Phase 1 total error with explicit K_i, M, η, δ per level; evaluator families (tables T, leads L) need only meet accuracy η_i, δ_i. Remaining WP4: supply L via phase1_lead_family_approx + rem, T via lemma53_near_explicit_cost.
- Open: sharpening rem if the trivial bound is too weak (x-subinterval Taylor), β<L small-β branch of the family, and WP2 edge bands.

## WP4 status (current) and the large-β precision barrier

Done and building: lead decomposition (`QuadPhaseRecentre`), η-general Lemma 5.5 chain, single outer term
for θ<0 over [0,K] for ANY α with no 2βw term (`QuadOuterTermNeg.lemma55_large_beta_neg_all`: error
2ε/K²+4‖F‖εA), rem integral bound (`QuadPhaseRemInt`), ‖schedD‖²n_L ≤ n0 (`ThetaSchedDNorm`),
`QuadPhaseLeadFinal.phase1_lead_eval_final`: lead value within
K^{-j}√(n0 n_L)(2ε/K²+4‖F‖εA)+ε₀ of a computable value, and `CubicPhase1Total.phase1_total_explicit`.

BARRIER (precision floor): `hcond : 64K^{2j+6} ≤ ε²K√β|θ|` forces ε ≥ 8K^{j+5/2}β^{-1/4}, and `h4`
gives β ≤ K²/16. So the error K^{-j}√(n0 n_L)·2ε/K² ≳ 16√(2 n0 n_L) ≥ 22 — the first-order
(single integration by parts, `quadOuterSideRate ~ 1/g`) far/beneath bounds cannot reach any δ<1.
The paper's β ≥ L branch (Lemma 5.5, I4–I7) avoids this by x-contour deformation (rays {ix},{w+ix},
(5.29)–(5.33)) which gives exponentially small remainders, not 1/g. To close WP4 one of:
 (A) higher-order (M-fold) integration-by-parts bounds for the far/beneath regions of
     V(p)=∫₀^∞e(px−βx²)dx and for the resulting y-integrals, giving error ~ g^{-M}; or
 (B) formalise the paper's I6/I4 contour treatment (GaussianContourShift exists for the x-integral).
Decision needed on (A) vs (B); (A) stays within existing real-variable machinery.

### Design after re-assessing (A) vs (B) — fall back to (B)

(A) turns out NOT to be small: the 1/p boundary term of V(p)=∫₀^∞e(px−βx²)dx is a genuine part of
the answer (not just error), so M-fold IBP gives an asymptotic series Σ a_m/p^{m+1} whose y-integrals
∫ y^j e(cy³+ηy)/(α−θy)^{m+1} would each need a new evaluator. (B) is the paper's route:
 1. exact rotated-ray formula: for q<0, V(q) = −i ∫₀^∞ e^{2πqt} e^{2πiβt²} dt
    (Cauchy on {0→K→K−iR→−iR→0}; closing sides bounded by 1/(2π(|q|+2βK)) and e^{2πqR}→0);
    for q>0 use V(q)=G(q)−V(−q) with G the full Gaussian;
 2. swap the t- and y-integrals: the inner y-integral is ∫ y^j e(cy³ + η3 y) with COMPLEX
    η3 = η + iθt-term, i.e. an Airy-type (5.27) integral with complex linear coefficient;
 3. evaluate that integral to high precision as in Sec 4.3 (saddle / contour shift / incomplete Γ),
    and the t-integral by truncation at O(ν) plus Taylor on unit pieces.
Bricks: (1) exact ray formula; (2) swap; (3) complex-slope Airy evaluator; (4) t-quadrature.

### Route (B) concrete decomposition (large β), bricks status

Done: (1) `QuadRayExact` (ray identity, closing bound, `quad_ray_exact_trunc`); (2) `QuadRaySwap`
(`interval_swap_continuous`, `ray_y_swap`).

Write V(q)=∫₀^∞e(qx−βx²)dx, R(m)=∫₀^∞e(−mx−βx²)dx (m>0) = −i∫₀^∞e^{−2πmt}e^{2πiβt²}dt, and
G(q)=e(q²/4β)e^{−iπ/4}/√(2β).  Then V(q)=R(−q) for q<0 and V(q)=G(q)−R(q) for q>0 (V(q)+V(−q)=G(q)).
Window: ∫₀^w = V(p) − E(p)V(p−2βw), E(p)=e(pw−βw²) (linear phase in y, absorbed into η).
Each V(q(y)), q linear in y, splits at y₀ (q(y₀)=0):
  * |q| ≥ g (far, m=|q|≥g≥C√β·ν): ray integral truncated at T~ν/g, so βT² = O(1): e^{2πiβt²} Taylor
    with O(ν) terms; after `ray_y_swap` the inner y-integral is Airy with COMPLEX linear coeff η+iμt.
  * |q| < g (central, scaled length ~ν): V smooth on scale √β: Taylor in q on unit scaled pieces (Mordell-kernel
    style), polynomial-weighted Airy y-integrals; G-part is a real quadratic-phase Airy (AiryApprox).
Remaining bricks: (3) complex-linear-coefficient Airy evaluator (analytic in t; `CubicSaddle*` only real);
(4) t-quadrature by Taylor of e^{2πiβt²} (+ error); (5) central-zone Taylor in q; (6) assemble into
`lemma55_large_beta_*` at the precision phase1_total_explicit needs.

### KEY SIMPLIFICATION (route B, far regions): Taylor in the ray variable, no complex Airy
Because |e^{-x}-Σ_{k<N}(-x)^k/k!| ≤ x^N/N! for x≥0, for u≥0:
 |R(m0+u) - Σ_{k<N} c_k u^k| ≤ (1/(2π m0))(u/m0)^N,   c_k = -i (-2π)^k/k! ∫_{(0,∞)} t^k rayInt β m0 t dt
(R(m)=V(-m)), uniformly in β.  With m(y) linear in y and dyadic pieces (u ≤ m0/2) the far-region contribution is a
finite sum of polynomial-weighted REAL Airy integrals y^j (y-y_i)^k e(cy³+ηy) plus an error (1/2)^N-small.  This replaces
the 1/g first-order bounds (the precision floor) and needs NO complex-linear-coefficient Airy evaluator and no swap.
Bricks: Taylor lemma for R (next), dyadic piecing over [g, K], assemble with G(q) (real quadratic Airy) near/past p=0.

### Route (B) status after bricks 1-6 (all building, on main)
QuadRayExact, QuadRaySwap, QuadRayInfty, QuadRayTaylor, QuadPolyWeightApprox (far_window_approx),
QuadFarAiry (far_airy_window), QuadDyadicFar (dyadic_far_airy[_clip]).  The Taylor-in-m approach needs no
complex-slope Airy evaluator; Airy facts enter only as real `AiryApprox` hypotheses (oracle) on arbitrary
subintervals with polynomial weights.
Assembly plan for θ<0, p(y)=α+s y (s=|θ|), window w, g = central half-width:
  A: p ≤ -g      W = ∫₀^w e(px-βx²)       -> window form m=-p (dyadic, decreasing m)      [done modulo assembly]
  E: p ≥ 2βw+g   W = E(p)·W₀(2βw-p)       -> reflection x↦w-x, then A-type with E absorbed in η
  C: g≤p≤2βw-g   W = G(p) - V(-p) - E(p)V(p-2βw), G Gaussian (real quadratic Airy), V(-m) rays
  B,D: |p|≤g or |p-2βw|≤g: trivial bound |W|≤4/√β, length 2g/s (g≈ε s√β/(8K^j) so error ≤ε).
Needed identities: tail  W₀(p)=V(p)-E(p)V(p-2βw);  V(q)+V(-q)=G(q);  reflection.
Regime needed for finite-window term B·len·W/(2βw+m): βw ≳ K^{j+1}/ε.

## Route (B) status: assembly done (QuadLargeBetaHP)

`lb_large_beta_hp` assembles the θ<0 integral over [0,K] from five clipped pieces
(A ray sweep, central strip, C Gaussian peak with two ray sweeps, central strip, E reflected sweep)
into a single `∃ V` with an explicit sum of `sweepErr` terms, central strip terms B·len·4/√β,
the Gaussian oracle term √(1/2β)·εG, and the finite-window remainder 2B·len/(2βw').
Open: the regime choice (g, w', N, εo) making the total ≤ target, then a θ<0 wrapper
replacing `lemma55_large_beta_neg_all` where the precision is needed, then WP4 closure.

## Route (B) status: precision floor removed (current)

`QuadOuterTermHP.lemma55_large_beta_neg_hp`: for every β>0, every α, window w≥0, θ<0, K≥0 and every δ>0 there is a value v with
‖∫₀^K quadOuterTermLin − v‖ ≤ δ (Airy oracles at any accuracy via `airyContract_of_bounded`). No `h4`, no `hcond`.
`QuadPhaseLeadHP.phase1_lead_eval_hp`: the Phase 1 lead x-integral over [u,v] is within K^{-j}√(n0 n_L)·δ + ε₀ of a value,
for any δ, ε₀>0 (remaining hypotheses: hτ, 0<β, |a_l x|≤1/2 on [u,v], n0(35(v−u)K)² ≤ ε₀² n_L).
Chain: window_far_decomp + regionA2/regionE2/regionC (ray sweeps with free auxiliary window w') → `lb_large_beta_hp2`
→ `lb_large_beta_final2` (explicit budget) → `lb_large_beta_exists2` (existence for any δ).
(The earlier A/E lemmas carried B·K/(2βw); they are superseded and unused downstream of `QuadLargeBetaFinal`.)

Open for WP4: instantiate `phase1_lead_eval_hp` with the schedule data (u,v)=(1/4,3/4)−shift etc. to produce the L_i that
`phase1_total_explicit` consumes (δ_i from `phase1_eta_delta_choice`), discharging hx and the rem condition `hn`;
tables T_i from `lemma53_near_explicit_cost`. Then WP2 x-subinterval Taylor / edge bands.

## WP4/WP2 junction: what `rem` really is (current)

`schedRem = Σ_l (∏_{j<l} coeff2_j(x)) · bd2_l(x)`, with `bd2 = thetaBoundary K z τ m n − thetaBoundary K z τ 0 0`
(conjugated for τ'<0): per level two endpoint terms, each = (smooth Mordell kernel K at z+αx) × (exp of a quadratic in x).
Pointwise ‖rem‖ ≤ 35√(n0/n_L) ≥ 35 since n_L ≤ n0/2^L, so `phase1_rem_integral_le_eps` can only certify
ε₀ ≥ 35·K(v−u): the trivial bound is useless at the accuracy Phase 1 needs. The x-integral of
rem(x)·e(xy) must be evaluated, not bounded: each term is a quadratic-phase x-integral (Fresnel/ray machinery again,
now in x with the Mordell kernel frozen by Taylor on x-subintervals of length ~1/(poly K) — this is WP2's
"x-subinterval Taylor and edge bands"). Plan: (i) `bd2` endpoint term as kernel·exp(quad in x);
(ii) Taylor-freeze the kernel on subintervals with explicit remainder; (iii) Fresnel evaluation of
∫ coeff-product·e(quad(x)+xy)dx via `quad_half_line`/ray sweeps; (iv) sum over levels, subintervals; (v) feed
phase1_total_explicit.

### bd2 term shape and existing WP2 pieces

`thetaBoundaryR K z τ m n = (i/2)·e(m/2 + (n−½)(z+τ(n−½)))·K(z+(2n−1)τ−m+½)`, z = z'_l + α_l x affine in x.
So each `bd2` term in `schedRem` is: (product of `coeff2` prefactors, Gaussian phases quadratic in x) × (phase linear in x) ×
K(affine in x). `MordellKernelTaylorX.mordellK_taylor_x` already gives a polynomial-in-(x−x_c) Taylor expansion of K on an
x-subinterval with explicit error in the CENTRAL range 2(|a|+r)<√2/2 (edges |u|→1/2 not covered: that is the open
"edge band" of WP2). Remaining for evaluation of ∫∫ y^j e(cy³)·rem(x)·e(xy): after freezing K by its Taylor polynomial the
x-integrand is poly(x−x_c)·e(quadratic(x)+xy): a polynomial-weighted quadratic-phase x-window integral,
which is exactly `lbTerm`-shaped with the roles of (x,y) exchanged only if the y-integral is done first; the clean route is
to keep y outer and use the poly-weighted window lemma (`window_ray_taylor`/`airy_poly_weight_approx` already carry
polynomial weights in the OUTER variable only), so an x-polynomial weight needs a moment version of the ray formula
(∫₀^w x^k quadPhase) — to be built next (`rayMoment`-style, k-th moment of the half-line value).
Already built (do not redo): `QuadXPowRecurrence.quadPhase_xpow_succ` (the x^r-moment recurrence of the window integral in terms of lower moments plus
boundary term) and `QuadOuterXPowStep`; the polynomial-in-x weighted window therefore reduces to W_w and edge terms with 1/β factors.
`ThetaRemBound.bd2_norm_le` bounds each `bd2` pointwise; `CubicPhase1Boundary.boundary_near_accuracy` is the cubic-side boundary evaluator.

## WP2 edge band: current state (peeled split done)
Built: `MordellPeelSplit.mordellMomentC_eq_peeled_add` (M0 = peeled + 2E for u within r<√2/4 of -1/2), `mordellMomentC_neg` (M0 even in u, so the +1/2 edge is the mirror), `mordellPeeled_taylor_x` (smooth part Taylor in x), `QuadXMomentOuter.xmoment_outer_approx` (polynomial-in-x weights against the window, any accuracy).
Open: the singular piece E(σ,u)=∫_{y>0}exp(-πσy²-πθ(2u+1)y)dy with u=u0+βx. As a function of x it is a Laplace transform in an auxiliary y' of exp(-2πθβ y' x), i.e. a COMPLEX slope on the x-quadratic phase. Evaluating ∫ dx exp(2πi(quad(x)+x·y_outer))·E(u0+βx) therefore needs the window integral ∫_0^w exp(2πi(a x - b x²))dx for complex a (entire in a; the real-a closed form via `quadHalfLineValue` does not directly cover it). Plan: (1) Gaussian-completion form of the window integral valid for complex a via `GaussianContourShift` (quadPhase already takes complex argument but real α,β); (2) Fubini in y'; (3) Gaussian damping in y' (σ>0) gives absolute convergence; (4) outer integral in y again reduces to `lemma55_large_beta_neg_hp` with a Gaussian weight in y'. This is the one research step left in WP2.

### Edge band: better route for E (replaces the complex-Fresnel plan)
Complex slope a = a_r + i a_i gives exp(2πi a x) = exp(2πi a_r x)·exp(-2π a_i x). Taylor-expand the REAL factor exp(-2π a_i x) in x to a finite degree n (Mathlib `Complex.norm_exp_sub_sum_le_norm_mul_exp`: error ≤ |z|^n e^{|z|}/n!, with |z| ≤ 2π|a_i| w): the x-weight becomes polynomial in x, and `QuadXMomentOuter.xmoment_outer_approx` already evaluates every x^r-weighted window at any accuracy. For E the complex part is a_i = θβY' (Y' the Laplace variable of E), Gaussian damping e^{-πσY'^2} gives a finite cutoff Y_max, then n is chosen large; n may grow like 1/σ, which is fine for existence of an evaluator. Remaining layers: Fubini in (y,Y'); Riemann-sum (or Lipschitz) approximation of the Y' integral using that the y-integral is continuous with polynomially bounded derivative in Y'. No complex Fresnel needed.

### Edge band: E done at the polynomial-approximation level (current)
`MordellHalfEPoly.mordellHalfE_poly_exists`: for real u = u0+βx, 2u0+1 ≥ 0, x in [0,w], σ>0, β≥0 and any δ>0 there are Y≥0, n and CONSTANT coefficients `edgeCoef σ u0 β Y k` with ‖E(σ,u0+βx) − Σ_{k<n} coef_k x^k‖ ≤ δ uniformly. (Cut the Laplace variable at Y by the Gaussian tail `gaussTail_small`, Taylor the exponential e^{-2πθβxy} to degree n, |z| ≤ 2πβwY; `expTail_small`.) So the earlier Y'-discretisation plan is not needed (`ApproxIntegralLipschitz` stays as a generic tool). With `mordellMomentC_eq_peeled_add`, `mordellPeeled_taylor_x` (smooth part) and `mordellMomentC_neg` (mirror edge) the kernel K(u0+βx) is now uniformly polynomial-approximable in x on the whole |u|≤1/2, and `xmoment_outer_approx` evaluates each x^r weight at any accuracy. Remaining for WP4/WP2: package this as one `kernel_poly_exists` statement (central range via `mordellK_taylor_x`, edge via peeled+E, mirror via evenness), recenter polynomial bases ((x−xc)^k to x^i), then the sum over levels/subintervals of `schedRem` and the hand-off to `phase1_total_explicit`.

## WP4 rem/lead closure (current)
`schedRem` is now evaluated, not bounded: `QuadRemAssemble.phase1_rem_integral_eval` gives the double integral of `schedRem` against `(y/Kn)^j e(cy^3) e(xy)` within any δ>0 of a value (exact kernels `schedKExact`, hypothesis only `τ'_l ≠ 0`). Chain:
- `coeff2` = real amplitude · e(quadratic in x) (`QuadRemSched.coeff2_qamp`, products `qamp_prod`); `bd2` = two `KTerm`s (e(linear)·K or conj K at an affine argument, `bd2_kterms`).
- `KerP`/`GoodW`: K and conj K at `u0+βx` on any window are evaluable against every outer cubic and every quadratic phase (`MordellKerGoodAll.kerP_all`): window 0 from `mordellK_poly_exists`, other unit windows by `K(u)+K(u+1)=A(u)` (A a quadratic unit phase), long windows by cutting; `rem_ev_of_poly_any` handles every sign of the x² coefficient (q2=0 by perturbation).
- `QuadPhaseLeadExact.phase1_lead_eval_exact`: lead + exact rem within `K^{-j}√(n0 n_L)δ + δ'` for any δ,δ'>0; no smallness of rem.
- `QuadPhase1Hand.phase1_L_exists_mid/_edge`: the `L_i`, `Le₁`, `Le₃` of `phase1_total_explicit` exist at every accuracy, given a depth L with `τ'_l ≠ 0`, `schedB L > 0`, `n_L > 0`.
- `QuadPhase1Tables.phase1_total_theta`: for the theta sum, with no hypothesis on the schedule or on `schedB`, the total Phase 1 error bound of `phase1_total_explicit` holds for some evaluator data. Caveat: in this statement the tables `T` are the exact moment functions and the lead values come from existence at depth 0, so it proves accuracy only. It carries no cost.
Open for WP4: replace the exact tables by `lemma53_near_explicit_cost` tables (polylog ledger), and give the lead values a computable form with a cost (depth L, `schedB`, `τ'_l ≠ 0` for the real schedule); then the sum over levels.

**Risk R7 (ε-coefficient sizes).** The ε- and εA-coefficients of the ledger are $\sum_i\|\mathrm{momAP}\ \text{coeff}_i\|$ (and the C, D analogues) of `xmomentErr`, with $\kappa=1/(4\pi i\beta_q)$ and $u=\alpha/(2\beta_q)$, where $\beta_q=q_2+b_2$ is the *effective quadratic coefficient* of each window term (kernel term: $q_2+b_2$; band terms: $q_2-\beta^2/(4\tau)$). The dispatcher only separates $\beta_q=0$ exactly (the `Z` branch with the η shift); for $\beta_q\ne0$ but tiny the coefficients scale like $|\beta_q|^{-r}$ and the ledger has no a-priori $N^{O(1)}$ bound. So a quantitative ε bound needs a **separation hypothesis** $|q_2+b_2|\ge\sigma_0$ or $=0$ for every window term (and likewise $|q_2-\beta^2/(4\tau)|$), or a threshold: treat $|\beta_q|<\sigma_0$ via the Z branch with error $\lesssim\sigma_0\cdot$size. Needs the paper's treatment of the near-resonant windows (should come from the choice of $q_2$ relative to the dyadic $\beta$ range). To settle together with R6.

**R7 plan (threshold branch).** In the paper's table the outer quadratic coefficient $q_2$ is an arbitrary residue (`q2 mod K^2`), so no structural separation from $\beta^2/(4\tau)$ exists; the separation must be enforced by the evaluator. Principled route: add a threshold $\sigma_0=N^{-c}$ and dispatch on $|\beta_q|<\sigma_0$ instead of $\beta_q=0$. The change is local: in `kterm_window_value_zero`, `qamp_rem_value_zero` and `rem_term_value_zero` the step `hz : remI … (q2+b2) P = remI … 0 P` (currently `rw [hq2]`) is replaced by a perturbation bound $\le K^{j}K(x_b-x_a)\,B\,2\pi\sigma_0(|x_a|+|x_b|)^2$ (same shape as the existing $|0-(-\eta)|$ term, with $|s|\le\sigma_0$ added). The $D/P$ branches then see $|\beta_q|\ge\sigma_0$, so momAP/momCP/momDP coefficients are $\lesssim(\sigma_0^{-1})^{O(r)}\cdot$ (size), $r\le j$. This gives a clean $N^{O(1)}$ ε-coefficient bound and a floor term $\propto\sigma_0$ that joins the A-floor; nothing already proven changes, only the dispatcher's guard and the zero-branch error.

**R7 resolution (better than the threshold dispatch).** Every effective quadratic coefficient is $q_2+c_l$ with $c_l$ depending only on the *level* ($b_2$ of the kernel term, $-\beta^2/(4\tau)$ of the band terms; neither depends on the window index), so there are $m\le 4L$ resonances. `exists_separated` (QuadSeparation) gives $q_2'\in[q_2,q_2+\sigma_0]$ with $|q_2'+c|\ge\sigma_0/(2m+2)$ for all of them, so the exact-zero branch is never used and the dispatcher is unchanged. The price is one global perturbation of $q_2$ (`rem_perturb_of`, error $\lesssim K^{j+1}(x_b-x_a)B\,2\pi\sigma_0(|x_a|+|x_b|)^2$) added to the A-floor in WP5. The ε-coefficient bounds are then proved under the separation hypothesis $|q_2'+c_l|\ge\sigma_{\min}$.

**R6 research (option C: a new small-$\sigma$ expansion), diagnosis and plan.** Where $1/\sigma$ enters. For $|u_0|>1/4$ the explicit edge branch truncates the (rotated) Mordell integral at $Y=\max(1,(L+1)/(\pi\sigma))$ because there the integrand has *no* exponential decay left, only the Gaussian $e^{-\pi\sigma y^2}$ (the factor $e^{-\pi s' y}$, $s'=1-2|u|$, is small near the pole). Then (i) the Taylor degree in the window variable is $\asymp 2\pi|\beta|wY$ and, since windows have the fixed length $w=1/(20|\beta|)$, equals $\asymp Y$; (ii) the amplitude is bounded by $e^{2\pi|\beta|wY}=e^{\pi Y/10}$; (iii) the quadrature node count `edgeNE` scales like $Y^3$. All three are polynomial (not polylog) in $n_0$ for $\sigma\gtrsim 1/n_0$.

Heuristic truth: $K_\sigma(u)$ near the edge is the $\sigma=0$ pole $\sec(\pi u)$ smeared at scale $\sqrt\sigma$; derivatives satisfy $|K^{(k)}(u)|\lesssim k!\,(\pi s')^{-k-1}$ for $s'\ge\sqrt\sigma$ and $\lesssim k!\,\sigma^{-(k+1)/2}$ below. So a window of relative length $\lesssim s'$ (not $1/(20|\beta|)$) has a polylog-degree Taylor expansion with $e^{O(L)}$ amplitude.

Plan: (P1) **adaptive refinement**: replace the uniform 20 windows per unit of $u$ by dyadic windows toward each pole, widths $\asymp\max(s',\sqrt\sigma)$, i.e. $O(\log(1/\sigma))$ extra windows per crossing; the partition `rSub` and the window count `20N` become `20N + O(N log n0)`. (P2) A derivative bound $|\partial_u^kK_\sigma|\le A\,k!\,(c\max(s',\sqrt\sigma))^{-k-1}$ replacing the cutoff-$Y$ bound `norm_mordellAllCoeff_le` on edge windows. (P3) Cost of the edge coefficients: `edgeNE` nodes $\sim Y^3$ with $Y\sim L/\max(s',\sqrt\sigma)$ is $\lesssim n_0^{3/2}$ at the worst scale; with $\approx N_{cross}$ crossings this exceeds the budget, so (P3) needs either a closed form of the coefficients near the pole (K minus an explicit pole part has smooth remainder with $Y=O(L)$) or sharing the coefficient tables across crossings. **Open:** (P3) is the real obstruction; nothing is proven yet. I expect (P1),(P2) to be doable and (P3) to need either the paper's treatment of $\theta$ near the edge or a pole-subtraction identity for $K_\sigma$. Flag to the user if (P3) does not close.

**R6 research, result 1: exact pole/remainder decomposition (checked numerically to $10^{-25}$).** Write $u=-\tfrac12+s$, $|s|\le\tfrac14$ (the mirror edge by $h(-u)=h(u)$), $h(u,\sigma)=\theta\int e^{-\pi\sigma y^2-2\pi u\theta y}/\cosh(\pi\theta y)\,dy$. On $y>0$ use $1/\cosh w=2e^{-w}/(1+e^{-2w})$, so the integrand equals $2e^{-\pi\sigma y^2-2\pi s\theta y}$ plus terms with an extra factor $e^{-\pi\sqrt2\,y}$; on $y<0$ it decays like $e^{-\pi\sqrt2(1-s)|y|}$. Hence
$$h(-\tfrac12+s,\sigma)=E_\sigma(s)+R_\sigma(s),\quad E_\sigma(s)=2\theta\int_0^\infty e^{-\pi\sigma y^2-2\pi s\theta y}dy\ (\text{an erfc, chirp}\times\text{Faddeeva}),$$
and $R_\sigma$ is an integral with **uniform** exponential decay $e^{-c|y|}$, $c=\pi\sqrt2(1-|s|)\ge 3$: its Taylor/derivative coefficients need cutoff $Y=O(L)$ independent of $\sigma$ (so the central-branch estimates apply verbatim, amplitude $O(1)$). Numerics: $|R|\approx 0.11, 0.026, 0.005$ at $s=0.2, 0.05, 0.01$ for both $\sigma=10^{-2},4\cdot10^{-4}$, while $|E|$ grows to $\sim\sigma^{-1/2}$ at $s\to0$. $E_\sigma$ is the whole singular part. This resolves (P3) in principle: only $E_\sigma$ (a one-variable special function, evaluable to accuracy $\delta$ in $\mathrm{polylog}(1/\delta)$ by the three-term recurrence $2\pi\sigma E_{k+1}=-2\pi s\theta E_k+kE_{k-1}-[k{=}0]$ for $E_k=\int_0^\infty y^ke^{-\pi\sigma y^2-2\pi s\theta y}dy$) needs the dyadic windows of (P1); no $Y^3$ quadrature remains. Remaining formalization: (a) the exact split with the decay estimate for $R$; (b) derivative bounds $|E^{(k)}|\le k!\,(c\max(|s|,\sqrt\sigma))^{-k-1}$ from the recurrence; (c) dyadic window partition near the poles in `rSub`/`lvB` and its window count; (d) the cost/error ledger for $E$ coefficients.

**R6 piece (a) done**: `MordellEdgeSplit`: `mordellInt_edge_split` ($h(-\tfrac12+s,\sigma)=E_\sigma(s)+R_\sigma(s)$ for $\sigma>0$ with `edgeE`, `edgeR`), `edgeRint_pos` (the exact identity $-N_se^{-w}/\cosh w$ on $y>0$) and `norm_edgeRint_le`. Next: (b) derivative bounds for $E_\sigma$ and the Taylor expansion of $R$ in the window variable with cutoff $Y=O(L)$.

**R6 piece (b1) done**: `edgeRcoef` (Taylor coefficient of $R_\sigma$ in $s$ at $s_0$) and `norm_edgeRcoef_le`: $\|c_k\|\le 6(2\pi)^k/(\pi\sqrt2/2)^{k+1}=(6/c)(2\sqrt2)^k$ for all $\sigma\ge0$, $|s_0|\le1/4$ ($c=\pi\sqrt2/2$). With the window rule $|\beta|w\le1/20$ the series in $t=\beta x$ has ratio $\le 2\sqrt2/20\approx0.14$, so degree $n\approx\log(1/\delta)/1.96$ and amplitude $O(1)$, independent of $\sigma$. Remaining for (b): (b2) the Taylor remainder statement for $R_\sigma$ (differentiation under the integral, as done for `mordellRiemannSum` in `MordellCoeffQuadrature`); (b3) the E-part: window moments of $E_\sigma$ via the x–y swap and the recurrence; then (c), (d).

**R6 piece (b2) done**: `edgeR_taylor`: for $\sigma>0$, $|s_0|\le1/4$, $2\pi|t|<c$: $\|R_\sigma(s_0+t)-\sum_{k<n}c_k t^k\|\le 6(2\pi|t|)^n/(c-2\pi|t|)^{n+1}$ (no differentiation under the integral: the pointwise exponential tail `expTail_le` integrated against the decay bound). Also `edgeRint_shift`, `integrable_edgeRint`, `expTail_le`. For $|t|\le1/20$: $c-2\pi|t|\ge1.9$ and ratio $\le0.17$, so degree $n\approx\log(6/\delta)/1.8$ suffices, independent of $\sigma$. Next: (b3) the $E_\sigma$ part.

**R6 piece (b3) started**: `edgeEcoef` (Taylor coefficients of $E_\sigma$ at $s_0>0$) with `norm_edgeEcoef_le`: $\|e_k\|\le 2(2\pi)^k/(\pi\sqrt2 s_0)^{k+1}$, uniformly in $\sigma\ge0$. Radius of convergence $\sim s_0/\sqrt2$, so the E-windows must shrink with $s_0$ (dyadic windows toward the pole, piece (c)). Still to do: the Taylor tail for $E_\sigma$ and the evaluation of $e_k$ (recurrence).

**R6 piece (b3) tail done**: `edgeE_taylor`: for $\sigma>0$, $s_0>0$, $2\pi|t|<\pi\sqrt2 s_0$: $\|E_\sigma(s_0+t)-\sum_{k<n}e_kt^k\|\le 2(2\pi|t|)^n/(\pi\sqrt2 s_0-2\pi|t|)^{n+1}$. With the relative window $|t|\le s_0/4$ the ratio is $\le (2\pi/4)/(\pi\sqrt2-\pi/2)\approx0.54$, so degree $O(\log 1/\delta)$ with dyadic windows $|t|\le s_0/4$ toward the pole (piece (c)). Remaining: evaluating $e_k$ cheaply (recurrence) and the window-moment/ledger assembly (d).

**R6 piece (c) cover done**: `exists_dyadic_window`: every $s\in[a,b]$, $a>0$, lies in a window $|s-c_j|\le c_j/4$ with $c_j=\tfrac54a(3/2)^j$, $j\le\lfloor\log_{3/2}(b/a)\rfloor$. Window count $O(\log(b/a))$; with $a\sim\delta$-scale cutoff near the pole this is $O(\log n_0)$, matching the $O(N\log n_0)$ budget. Remaining: (c') the near-pole strip $|s|<a$ (handle by the Gaussian-smeared bound $|E|\le\ldots$ or direct moment bound), (d) ledger.

**R6 piece (c') done (near-pole strip)**: `edgeE0_taylor`: Taylor expansion of $E_\sigma$ at $s_0=0$ (the pole), degree $2m$, any $t$: tail $\le 2\,\frac{(2\pi|t|)^{2m}}{(2m)!}\,e^{2\pi t^2/\sigma}\,m!\,(4/(\pi\sigma))^m/\sqrt\sigma$. For $|t|\le\sqrt\sigma/8$ the $m$-dependent part is $\le(\pi/4)^m/m!$ (superexponential decay), amplitude $\sim\sigma^{-1/2}$, $e^{2\pi t^2/\sigma}\le e^{\pi/32}$. So the strip $|s|\le\sqrt\sigma/8$ costs one window of degree $O(\log(1/\delta))$, and the dyadic windows (c) cover $[\sqrt\sigma/8,1/4]$ with $O(\log(1/\sqrt\sigma))=O(\log n_0)$ windows. Together with (b1)-(b3) the edge kernel is now fully covered with degree $O(\log 1/\delta)$, amplitude $\mathrm{poly}(n_0)$, window count $O(\log n_0)$: R6's expansion exists on paper and in Lean up to assembly (d): a statement that the sum of these windows reproduces `mordellInt` at the edge, with the evaluation cost of the $e_k$ (recurrence) and $c_k$ (quadrature/Taylor) coefficients.

**R6 piece (d1) done (assembly)**: `edge_window_taylor` (windows $|t|\le s_0/4$, $0<s_0\le1/4$, any degree $n$) and `edge_pole_taylor` (pole window $|t|\le1/16$, degree $2m$): the *whole* edge Mordell integral $h(-1/2+s_0+t)$ equals $\sum_{k<n}(e_k+c_k)t^k$ up to the sum of the E-tail and R-tail bounds above, with coefficients `edgeEcoef + edgeRcoef`. Remaining for R6: (d2) evaluate $e_k$ (recurrence, stable) and $c_k$ (needs a cheap evaluator: quadrature on $\mathrm{Re}$-decaying integrand with cutoff $O(\log 1/\delta)$, $\sigma$-independent), (d3) plug the window family into the `mordellAllCoeff` edge branch so the ledger's degree/amplitude/window count become the new parametric $\log$ quantities.

**R6 piece (d2, E-part) done**: exact recurrence for the E coefficients, proved by integration by parts on the half-line (`mordell_ibp`, `edgeEcoef_eq_moment`, `edgeEcoef_rec0`, `edgeEcoef_rec`): with $r=-2\pi\theta$, $A=2\pi\sigma$, $B=2\pi s\theta$ (valid $\sigma>0$, $s\ge0$): $A e_1+B r\,e_0=2\theta r$ and $A(k+2)e_{k+2}=r^2e_k-Br\,e_{k+1}$. $e_0=2\theta\int_0^\infty N_s$ is an erfc/Faddeeva-type value (closed form needed, or a Gaussian-quadrature evaluation with $O(\log 1/\delta)$ nodes). The R coefficients $c_k$ remain integrals of the exponentially decaying $\mathrm{edgeRint}$ (cutoff $O(\log 1/\delta)$, $\sigma$-independent): a quadrature statement is the last piece (d2'), then (d3).

**R6 piece (d3) analysis and first lemma**: the existing edge branch (`mordellMoment_edge_explicit`) already has the shape $h=\text{peeled}+2\,\mathrm{HalfE}$, where *peeled* is exactly our $R_\sigma$ (cutoff `edgeYp`, depends on $\delta$ only) and HalfE is our $E_\sigma$ (the only part whose cutoff $Y\sim1/\sigma$ and node count $\sim e^{\pi Y/10}Y^3/\delta$ depend on $\sigma$). So (d3) replaces only the HalfE polynomial: Taylor coefficients $e_k$ (exact recurrence, no cutoff) in place of `edgeCoefQ`. The Taylor centre must be a dyadic centre $c_j$ (resp. the pole), not the window start $u_0$; hence (i) recentering the polynomial from $c_j$ to $x$ (`recenter_poly`, exact, done), (ii) windows must lie in one dyadic cell, so windows straddling a cell boundary are split (window count $\times O(1)$ per level, total $O(\log n_0)$ extra levels near the pole), (iii) a new `mordellMoment_edge_E_explicit` with hypotheses `|β|w ≤ c_j/4` or the pole window. The ledger parameters then become degree $O(\log1/\delta)$, amplitude $\mathrm{poly}(n_0)$ (from $e_k\sim\sigma^{-1/2}$ and $c_k$), window count $+O(N\log n_0)$.

**R6 piece (d3) done (Lean)**: `MordellEdgeSplit.mordellMoment_edge_dyadic` (windows in a dyadic cell: $|u_0+\tfrac12-c|+|\beta|w\le c/4$, $E$-error $2(\pi c/2)^n/(\pi c(\sqrt2-\tfrac12))^{n+1}\approx\mathrm{amp}\cdot0.547^n$) and `mordellMoment_edge_pole` (pole cell: $|u_0+\tfrac12|+|\beta|w\le\sqrt\sigma/8$, degree $2m$, $E$-error $6(\pi/4)^m/(m!\sqrt\sigma)$): the edge moment $M_0(\sigma,u_0+\beta x)$ is within $\delta$ of $\sum_k$ `mordellEdgeCoeffD` $x^k$ = peeled Taylor coefficients (as in the old edge branch, $\delta$-only cutoff) + $\theta^{-1}\cdot$`edgeEwinCoef` (recentered exact $e_k$, no quadrature, no $\sigma$-dependent cutoff). Bridge lemmas: `edgeE_eq_halfE`, `mordellInt_eq_theta_momentC`. **R6 status: the analytic content closes** (degree $O(\log1/\delta)$, amplitude $\mathrm{poly}(n_0)$ via $c^{-1}\le n_0^{O(1)}$ and $\sigma^{-1/2}$). What remains is bookkeeping: (e1) a splitting lemma showing every Hiary window (any $u_0$, $\beta$, $w$ with $|\beta|w\le1/20$) is covered by $O(\log n_0)$ sub-windows each inside one cell (dyadic cell $c_j$ or pole cell), (e2) a new dispatcher `mordellAllCoeff'` using `mordellEdgeCoeffD` and its fixed-parameter theorem replacing `mordellMoment_all_fixed`, (e3) re-run the leaf/ledger sizes (`mordell_leaf_le`: $\mathrm{mordellAllN}$ now $O(\log1/\delta)$ at the edge too), (e4) $e_0$ closed form or evaluator (erfc-type). The old degree/amplitude blow-up of R6 no longer appears.

**R6 (e1) piece**: `exists_split_pieces`: $[p,q]\subset(0,\infty)$ with $q\le p(5/4)^N$ splits into $N+1$ pieces $[f_i,f_{i+1}]$ with length $\le f_i/4$ and $f_i\ge p$; each piece satisfies the dyadic-cell hypothesis of `mordellMoment_edge_dyadic` with centre $c=f_i$ (so the centre need not lie on a fixed grid: $e_0$ at each centre, then the recurrence). Piece count $\le\log_{5/4}(q/p)+1$. Remaining for (e1): the pole strip piece $[0,a]$ with $a=\sqrt\sigma/16$ (one pole window after cutting at $a$), and the combined statement for a Hiary window (cut points in $x$, $u_0'=u_0+\beta x_i$, $w'=x_{i+1}-x_i$, mirrored branch for $u_0>1/4$).

**R6 (e1) cover done**: `exists_edge_cover`: for $a>0$, $0\le p\le q$ the interval $[p,q]$ is cut into $M+1\le\lceil\log_{5/4}(q/a)\rceil+2$ pieces $[f_i,f_{i+1}]$, each *either* in the pole cell ($f_{i+1}\le a$; with $a=\sqrt\sigma/16$ this is the hypothesis of `mordellMoment_edge_pole` since $|u_0+\tfrac12|+|\beta|w'=f_{i+1}$) *or* dyadic ($a\le f_i$, length $\le f_i/4$, centre $c=f_i$). With $q\le1/4$, $a\sim\sqrt\sigma/16\gtrsim n_0^{-1/2}/32$: $M=O(\log n_0)$. Remaining (e2): turn a Hiary window (cut points in $x$, mirrored branch) into this via an `mordellAllCoeff'`/fixed theorem, and the ledger sizes (e3).

