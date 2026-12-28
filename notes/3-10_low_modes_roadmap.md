# Roadmap: low modes ($1\le h\le L=(\log N)^C$)

Current-state document, not a log (history is in git). Overall 3/10 context: `3-10_roadmap.md`.
Background: `3-10_low_bit_cost_scoping.md`, `3-10_theta_reduction_blueprint.md`.
Modules live in `DirichletDivisor/FrequencyLocalized/`. Effort estimate: **~65-70%** (the notes' estimate, not recomputed).
Verify with a full `lake build` before trusting any "done"; several recent modules were source-added with their builds unconfirmed.

## 0. Open items, ranked (audit 2026-12-28)

Audit facts: no `sorry` in any low-band file (only `GlobalAssemblySkeleton`/`HighBandBinaryQuotientProgram` carry them). `LowEvaluatorFamily` is used only in
`LowEvaluatorContract`/`LowEvaluatorInstance`, and the instance uses the analytic `lowQuadEval`, so the contract is not discharged by any concrete bit-level evaluator.
`mordellRemainderFullWorkspaceBitBudget ≤ mordellRemainderFullRdivParameterWorkspaceBitBudget` is proved (`MordellRemainderFullRdivParameterEnvelope`), and every
piece of that parameter envelope is already a closed form (no finite maxima left), so WP1 reduces to leaf-by-leaf polynomial bounds.

1. **WP1: closed** (`MordellRemainderWorkspacePolynomial`): `Wrem ≤ 4000 T^3` and the remainder schoolbook bit cost `≤ 3.2e9 Cword T^10`, with `T = p+P+Q+Jr+w(sn)+w(sd)+w(vn)+w(vd)+1`. Constants are loose; tighten only if the final schedule needs it.
2. **WP2 precision/parameter schedule (term lemmas done, assembly open):** done: table error `MordellCoefTableErrorClosed`, pi inputs `MordellInputScheduleP`, weight stream `MordellWeightScheduleP`, entire arithmetic `MordellEntireScheduleP`, Watson `MordellWatsonScheduleP`, theta level unroll `ThetaRecursionErrorUnroll` (A = sqrt D + prefactor bound; small-tau needs no separate case since tau >= 1/(2D)); analytic `RerrBd_le/EerrBd_le/mordellK_params` pre-existing. Open: one theorem choosing p,P,Q,m,N,Jr,K from the target bits and bounding the full half-line error `mordellHalfPositiveConcreteErrorBound` (incl. selector case split and 4^N, (pi+1)^N norms), then the per-level charge c. Original description: nothing in Lean ties `p,q,P,Q,N_E,m,Jr,K` to `N`; the table error recurrence, theta per-level amplification and rational-witness growth are unproved. Largest remaining item.
3. **WP4 small-tau branch:** the concrete recursion shortens only for `2 n tau >= 1`; `ThetaEvalNoDirect*` exist but no leaf/application bound for `2 n tau < 1`.
4. **WP3 whole-recursion bit cost:** per-level sum times `floor(log2 n)+1` levels, plus uncharged integer pieces (rational phase angle, prefactor amplitude/phase words, integer division/sqrt, signed-shift words).
5. **WP5 moment-level accuracy** (theta evaluator error + `QuadraticPrefixMoment` identity + key reduction, against `cubicPrefixMoment`), then **WP6** instantiate `LowEvaluatorFamily` and replace `lowQuadEval`.
6. Cross-band: the R5 op-model ties (operation counts to certified bit operations) are shared with the mid band and not owned here; end-to-end glue is `GlobalAssemblySkeleton` (all sorry).

## 1. What the band must deliver

Table-free Taylor absorption of the cubic phase ($q_3=0$, order $D_{\rm low}=O(L+\log N)$, error $2/N^2$ per sample): each block needs the
quadratic prefix moments $\mu_m$, $m\le D+1=672L+24\log_2N+6734$, i.e. weighted sums $\sum_{k<K}(k/K)^m e(q_1k/K+q_2k^2/K^2)$,
to accuracy `lowEvalEps C N Y` $\approx 1/(N\,C_c\,S)$ (so $\log(1/\varepsilon)=O(L+\log N)$), at polylog cost per query.
Call count $\le 3L(\log_2Y+1)N^{7/30}$ is done, so total cost is $N^{7/30+o(1)}$.

**Target statement:** `LowEvaluatorFamily C` (`LowEvaluatorContract`): `eval`, `cost`, `K0`, `j`, with
`hcost : cost N ≤ K0 (log N)^j` and `hacc` (accuracy `lowEvalEps` on the dyadic block family).
Given an instance, the oracle ledger (`≤ 1/N`) and the query cost $300000K_0N^{3/10}(\log N)^{C+2+j}$ follow.
Today `LowEvaluatorInstance` meets `hacc` with the *analytic* evaluator `lowQuadEval` (`lowMomentEval`); its bit-cost side is explicitly unaddressed.

## 2. Done (not tracked further)

- Analytic layer: Taylor absorption (`LowMode*`), coefficient mass, aggregate error and call ledgers, oracle accuracy at `lowQuadEval`.
- Quadratic shortening identity (`TruncatedThetaReduction`) and the weighted quadratic prefix moments from the theta evaluator (`QuadraticPrefixMoment`).
- Fixed-point primitives: rounded complex arithmetic, Horner/exp, Machin $\pi$, $\sqrt2$, reciprocal/division, rational unit phase (`FixedPoint*`), theta prefactor and boundary words (`ThetaRationalPhase`).
- Mordell kernel pieces: recursive coefficients (`MordellCoefRecursive`), persistent triangular table and its error budget (`MordellCoefFixedPointTable`, `...Inputs`), entire/Watson branches and selector (`MordellWatsonRationalSelector`), centered signed-shift kernel words, reverse shifts.
- Concrete recursive theta evaluator with an explicit error recurrence: `ThetaEvalFixedPointConcreteRecursion` (fuel $\lfloor\log_2n\rfloor+1$), division-free binary geometric leaf (`ThetaGeometricPairFixedPoint`, `ThetaZeroLeaf`), centered half-line magnitude oracle discharged (`MordellCenteredHalflineMagnitude`: `thetaEvalFixedPointConcreteClosed_error`), normalized boundary/operation caps.
- Cost layers: structural `mulR` counts (`ThetaEvalFixedPointConcreteCost`: $\le 3(\log_2n+1)$ per geometric leaf, 5 per shortening level), E-core primitive count $\le 30000\,T^2$ with $T=N+m+P+p+Q+1$, linear E workspace, samplewise schoolbook cost over the actual $2K$ half-line samples (`MordellHalflineSampleBitCost`), remainder-table product counts, and most operand-width envelopes for the E core and the remainder (`MordellRemainder*Reduction`, `MordellHalflineE*`).

## 3. Open work packages (in dependency order)

**WP1. Collapse the remainder workspace envelope.** Independent; unblocks WP3.
The `mordellRemainder*WorkspaceBitBudget` chain has removed most finite maxima one at a time. Stop peeling maxima. The notes still list as retained exactly: the rate-input rational numerator/denominator and rounded-division budgets,
the chain/factorial range maxima in the weight stream, and the remaining rational-product leaves. Prove one closed polynomial bound in the scheduled parameters for the full source-derived remainder workspace `mordellRemainderFullWorkspaceBitBudget`
(the Machin-$\pi$ and $\sqrt2$ constructor widths are already linear/parameterized). Done when: `Wrem ≤ poly(p,P,Q,J_r)` with the E-side analogue already at `30000 T²` operations.

**WP2. Precision and parameter schedule.** Needs the error recurrences; can start now.
Choose $p,q,P,Q,N_E,m,J_r,$ cutoff as functions of $N$ ($O(L+\log N)$ each) and show:
- the persistent-table error recurrence $E_{n+1}=E_n+\delta_g+(n+1)(2^{-p}+\delta_hB_c+(B_h+\delta_h)E_n)$ stays $\le 2^{-\Omega(p)}$ over $J_r=O(p)$ rows. My reading: the $(n+1)(B_h+\delta_h)E_n$ term compounds factorially, costing $O(p\log p)$ extra bits, which is still polylog but must be proved;
- the theta recursion's per-level amplification $\sqrt D+\texttt{thetaPrefactorFxTotalErrorBound}$ over $\le\lfloor\log_2n\rfloor+1$ levels, plus the two boundary budgets per level, is absorbed (extra $O(\log n\cdot\log D)$ bits);
- the rational witnesses `ThetaZRat (S·D)` stay $O(\log^2N)$ bits across levels (denominators multiply by $D$ each level);
- the half-line sample count $K$, shift caps, selector and fallback cutoff are polylog (selector-failure linear cutoff is proved).
Done when: one theorem gives a single precision schedule with total fixed-point error $\le$ `lowEvalEps C N N / 2`.

**WP3. One level, then the whole recursion, in bit operations.** Needs WP1–2.
Sum the per-level charge: half-line E streams (2K samples) + remainder table and weighted sum + prefactor (amplitude $\sqrt{v/u}$ and phase) + two boundary words + five top-level products; plus the geometric leaf ($4(q+6)+3+3(\log_2n+1)$ products and its rational phase). Multiply by $\le\lfloor\log_2n\rfloor+1$ levels.
Not yet charged (listed in the notes as outside the `mulR` counts): integer arithmetic for the rational phase angle and $\pi_F$, the prefactor amplitude/phase words, exact integer division and square-root costs, signed-shift kernel words, the retained-table execution matching the triangular ledger.
Done when: a closed `thetaEvalFixedPointConcreteBitCost ≤ C (log N)^k`.

**WP4. The small-$\tau$ branch.** Independent of WP1–3 until WP5.
The concrete recursion shortens only when $2n\tau\ge1$; no direct-sum leaf has been inserted. Determine which block inputs ($\tau_0=q_2/K^2$, $K\le N^{2/15}$, $z=q_1/K$) reach the case $2n\tau<1$ and either
(a) show it is covered by the geometric/perturbative leaf with polylog cost, or (b) add a direct-sum leaf and prove it is never expensive on the actual block family. This is what the notes call the "small-$\tau$ application bound".

**WP5. Moment-level accuracy.** Needs WP2, WP4.
Compose: concrete theta evaluator error (WP2) + the exact identity from `QuadraticPrefixMoment` (weighted prefix moments $m\le D$ from the theta evaluator) + key reduction mod $K,K^2$ and the endpoint term. Show it meets `hacc` against `cubicPrefixMoment … 0` for every $h\le L$, every block, every $m\le$ `lowShellMomentDegree`.

**WP6. Close the contract.** Needs WP3, WP5.
Instantiate `LowEvaluatorFamily C` with the concrete evaluator, its `hcost` from WP3 (state `cost N` as the bit-cost bound times the $D+1$ moments per query, if the family prices one moment per call, otherwise per block), and `hacc` from WP5. No hypothesis beyond arithmetic should remain; replace `lowQuadEval` in `LowEvaluatorInstance`.
Done when: `LowEvaluatorFamily.oracle_error_le_inv` and the $N^{3/10}(\log N)^{C+2+j}$ cost theorem hold unconditionally for the concrete family.

## 4. Slack worth knowing (unverified)

The low band costs $N^{7/30+o(1)}$ against the target $N^{3/10}$, so per-query cost is only constrained to $N^{1/15-o(1)}$, not polylog. With $K\le Y/R=N^{2/15}$ a direct sum per block is too slow by exactly $N^{1/15}$,
but any $O(\sqrt K)$ per-block method for quadratic prefix sums would suffice. I know of no such method that is simpler than the existing polylog route, which is ~70% done, so do not switch; use the slack only to loosen constants (for example polynomial rather than sharp width bounds in WP1).

## 5. Order of attack

1. WP1, WP2 and WP4 in parallel (separate files).
2. WP3, then WP5.
3. WP6.
