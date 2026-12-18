# Hiary cubic evaluator: feasibility assessment (2026-12-17, night)

**Scope and honesty note.** The paper is G. A. Hiary, "Fast Methods to Compute the Riemann Zeta Function"
(arXiv 0711.5005; based on his PhD thesis; the cubic method has exponent 4/13). I could not download the PDF into the
workspace; everything below comes from the fetched text of the arXiv PDF, read through a summarizing fetch tool in
several targeted passes (Theorems 2.1/2.2, Section 4 outline, Section 4.4, Lemmas 5.1-5.6). The fetched text is partly
garbled (some formulas in Lemmas 5.4-5.6 are corrupted) and I did **not** see the title-page/journal data or anything after
Section 5. Treat statements about lemma *hypotheses* as reliable where they were consistent across passes and statements about
proof *details* as a reading aid, not an audit. A human read of Section 5 is still advisable before any formalization starts.

## 1. The |q3| <= K issue: resolved (and my earlier status report was wrong to call it open)

Hiary's Theorem 2.2 (cubic sums): for any mu <= 1, integer K > 0, j >= 0, eps < e^-1, a,b in [0,1) and **c in [0, K^(mu-3)]**,
H(K,j;a,b,c) = K^-j sum_{k=0}^{K} k^j e(ak+bk^2+ck^3) is computed to within +-A nu^kappa eps with polynomially many (in
nu = (j+1) log(K/eps)) operations on O(nu^2)-bit numbers, after a precomputation of cost and storage <= nu^O(1) K^(4 mu).
At mu = 1 this is c <= K^-2, i.e. |q3| = c K^3 <= K for the repo's normalization.

Our proved parent-block estimate is |q3| <= 2K. Splitting the block into ceil(K/2) and floor(K/2) halves gives subblocks of
length K_i with 2 K_i^2 <= K^2 for K >= 3, so the *unchanged* cubic coefficient c = hN/B^4 <= 2/K^2 <= 1/K_i^2.
That is exactly Hiary's mu = 1 range on each half. This is already in the repo (commit de4decf, `cubic_Q3_half_subblocks_le`;
`CubicHalfRecombine` for the recombination identity with total error 2 eps; `LowMidEvaluatorBridge` for the end-to-end
ledger; all user-build-green). The paper also needs c >= 0 and a,b in [0,1): the repo has the conjugation and periodic-reduction
adapters. **So the q3 range is not a risk.** I re-derived the inequality independently above, matching the repo's own note.

Precomputation: with per-shell mu_X chosen so Q_X <= K_X^mu_X (`CubicTableBudget`), the table cost is ~ max(1,Q_X)^4 <= H^4
= N^(4/15) < N^(3/10), matching the paper's N^(4+o(1)) = K^(4mu+o(1)) where the paper's N is a table-size parameter
(N <= Lambda K^mu), not our N. Consistent.

## 2. What a faithful formalization of Sections 4-5 would require

Structure (as read): decoupling (3.16) into a quadratic sum F against a cubic sum Q, split in x into S1, S2, S3.
S1, S3 (|x| >= 1/4, no saddle points): Euler-Maclaurin (Lemmas 5.1-5.4) -> O(nu) quadratic sums with O(1) coefficients (Theorem 2.1 of
[Hi]). S2 (|x| <= 1/4) is hard: even/odd recursion (N_m = K/2^m, c_m = 8^m c0), then a phase-2 loop that repeatedly applies the
quadratic algorithm with stopping conditions C1-C3, leaving remainder terms (4.19)-(4.23) that use **lemmas 6.6-6.7 of [Hi]** (another
paper); then saddle-point sums with degree S <= 3 + log N / log M; then Section 4.4: sums are tabulated by FFT on a grid
(for the small-M case a six-variable function W with grid steps 1/(16 pi M) etc., about (32 pi)^9 N^3 M points) with Taylor-in-six-variables
interpolation controlled by Cauchy estimates.

Status of what we have (all green): Lemma 5.1/5.2 analogues (EM with Bernoulli remainder, derivative bounds, size theorem
`cubic_em_numeric`), the decoupling identity, the pointwise EM approximation, even/odd split, table-budget bookkeeping.
That is roughly the *easy* part of Section 5.

What is missing, with my assessment of how hard each is:
- Lemma 5.3 (smooth-weight integrals of Bernoulli-corrected derivatives against a quadratic sum): needs Taylor expansion of
  integrals on unit subintervals plus Theorem 2.1 of [Hi] on the resulting quadratic sums. Our Mordell-based evaluator can
  stand in for Theorem 2.1 only if it handles the needed weighted sums (j >= 1) with arbitrary real a,b; `lowMomentEval` is a
  start. Medium-hard.
- Lemma 5.4 (Cauchy shift of the y-contour to a ray at angle -pi/6 plus a vertical segment, truncation at L ~ 6 nu, Taylor on
  pieces): complex-analytic, mostly "routine calculation" in the paper (decay e^(-y/6) is asserted). Hard.
- Lemma 5.5 (nested integral with Gaussian in x, Airy-type integrals (5.27), rotated rays, saddle-point method): the most heavily
  sketched lemma ("standard argument", "as in 4.3"); statement is garbled in the text I saw. Tau Ceti has stationary phase and
  Gaussian Fourier/Poisson but no Airy theory. Very hard.
- Lemma 5.6 (quadratic sums against the double integral: x-contour rotated to +-pi/4, incomplete Gamma functions, sums with a2,
  b1 = O(K^4) handled "as in [Hi] section 5"): hard and depends on [Hi].
- Section 4.2 remainder terms via [Hi] lemmas 6.6-6.7; Section 4.3 saddle-point sums of higher degree; Section 4.4 six-variable
  FFT table with Cauchy/Taylor interpolation, including an unreconciled exponent (the large-n case gives 16 Lambda^9 K^(4mu) while the
  stated total is Lambda^5 K^(4mu)); derivative recursions called "quite laborious" and not written out.
- Then R5 (certified bit-cost arithmetic: exp, sqrt, complex Gaussian/incomplete-Gamma evaluations, FFT with explicit bit growth).

**Verdict on the faithful route.** Not "a few modules": this is a research-paper-sized formalization of an analytic argument
whose proof is partly sketched, with garbled displayed statements in my copy, and with dependencies on a second paper's lemmas.
My honest estimate is that it is several times the size of everything now in `Cubic*` plus the whole low-band evaluator, and carries a real risk of
hitting gaps where "routine" steps need genuine new mathematics. Revised mid-band completion on this route: ~10% (the green
`Cubic*` work covers the easy first third of Section 5 and the contract layer, not the saddle-point/Airy/table core).
I would not schedule it as incremental work.

## 3. An elementary fallback that avoids Hiary entirely (new; needs verification)

Idea: the low band already absorbs the cubic term when |q3| <= polylog (Taylor polynomial of degree O(log N), table-free,
polylog cost per block from the quadratic evaluator). For mid harmonics with larger q3, cut each block of length K into
subblocks of length L_h ~ K (Lambda/q3_h)^(1/3), Lambda = polylog, so that the cubic coefficient *inside each subblock*
q3 (L_h/K)^3 <= Lambda is again absorbable. Each subblock needs only the same quadratic prefix-moment oracle as the low band.
Cost per (block, harmonic) is ~ (q3_h/Lambda)^(1/3) + 1 oracle calls.

Cost of the mid band: sum over shells of  R * H * Q_X^(1/3) * polylog, with Q_X = H N / (X R^3):
  R * H * (H N/(X R^3))^(1/3) = H^(4/3) (N/X)^(1/3),   **independent of R**, worst at X = X0.
With the current exponents (H = N^(1/15), X0 = N^(3/10)) this is N^(4/45 + 7/30) = N^(29/90) ~ N^0.3222 > N^0.3. So with the *current*
parameters the elementary route is too slow (by N^(1/45)), which is why Hiary's polylog-per-query evaluator is needed for 3/10.

But all five regimes can be re-balanced for this cost. Let theta be the target, x = log_N X0, y = log_N Y, eta = log_N H:
small columns x <= theta; forest 2/3 - y <= theta; high band y - eta <= theta; mid (4/3) eta + (1-x)/3 <= theta;
quartic remainder needs r >= (eta + 1 - x)/4 for the block count R = N^r, and low band r <= theta.
Taking x = theta, y = 2/3 - theta, eta = 2/3 - 2 theta, the mid constraint is 11/9 - 3 theta <= theta, i.e. theta >= 11/36.

  **Elementary route target: theta = 11/36 ~ 0.3056** (x = 11/36, y = 13/36, eta = 1/18, r ~ 0.19 ok), versus Hiary's 3/10 = 0.3.
It is still below the classical 1/3, and every ingredient would be tools already in the repo (low-band-style block Taylor absorption + the
Mordell quadratic evaluator), with no saddle points, no Airy, no six-variable tables.

Caveats (this is a back-of-envelope derivation; none of it is checked in Lean):
1. The high-band, forest and small-column ledgers currently bake in specific exponents (e.g. `Y^30 <= N^11`, `H >= N^(1/15)`, forest
   `P = N/Y^2`). Moving to eta = 1/18 breaks `H >= N^(1/15)`; the tail-decay estimate would have to be re-derived for the new exponents.
2. The subblock quadratic coefficients can be tiny; the low evaluator's direct-sum branch then costs up to n (see status report).
3. Polylog factors (Lambda, Taylor degrees, number of dyadic shells and harmonics) are ignored in the exponent count.
4. A smarter hybrid (Hiary-free for large X, something cleverer near X0) might do better than 11/36; I did not look.
5. This changes the headline exponent. Whether 11/36 is a satisfactory target is a project decision.

## 4. Decision (project owner, 2026-12-17): keep the 3/10 target and push on with Hiary

The earlier draft of this section recommended parking the cubic evaluator and treating 3/10 as negotiable. That was the wrong call for
this project: the goal is 3/10 and the risk analysis above is for scheduling, not for abandoning it. Section 3 (the 11/36 elementary route) stays
in this note only as insurance if a specific lemma turns out to be unprovable; it is **not** being pursued.

Proposed order of attack on the faithful route (each item a separable module group, building on green `Cubic*` work):
1. Lemma 5.3 first. It needs only Euler-Maclaurin pieces we already have, unit-subinterval Taylor, and a quadratic-sum oracle.
   Check whether `lowMomentEval` / `thetaEval` can serve as the Theorem 2.1 [Hi] oracle for *weighted* sums with real a, b
   (the low band needs exactly this; the extra work is the k^j weights and the shifts).
2. S1/S3 assembly (Lemma 5.4's contour shift is the new content: Cauchy on a ray at -pi/6 plus a vertical segment, truncation, Taylor).
3. Phase-2 quadratic shortening loop (4.10-4.16) and its stopping conditions; identify exactly which statements of [Hi] (lemmas 6.6-6.7,
   section 5) are needed and whether our Mordell machinery covers them.
4. S2 saddle-point / Airy-type integrals (Lemma 5.5) and Lemma 5.6 (incomplete Gamma, rotated contours). Use Tau Ceti stationary phase
   where it fits; this is the hardest block and where I expect any unprovable "routine" steps to surface, so it should be
   attacked early enough to learn that, possibly before 2-3.
5. Section 4.4 table: grid, FFT, Cauchy/Taylor interpolation; reconcile the Lambda^5 vs Lambda^9 exponents; certified bit arithmetic (R5).
First concrete task before any Lean: a line-by-line human read of Section 5 against the PDF (my copy of the text is partly garbled).

## 5. Effect on the progress estimate

- Faithful (Hiary) route: overall about 48% after today's work (see the status report, section 0); the Hiary block is ~10% and has the largest weight.
- Elementary route (target 11/36): roughly 50% of a smaller project, because the mid-band weight drops sharply and the
  contract-layer plus cubic-moment ledgers remain reusable, partly offset by re-deriving exponent-specific high-band/forest ledgers.
