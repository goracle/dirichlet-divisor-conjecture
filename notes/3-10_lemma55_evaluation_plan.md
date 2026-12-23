# Hiary Lemma 5.5 as an evaluation lemma: case map and what exists (2026-12-21)

Source: arXiv 0711.5005v4, Lemma 5.5 (p. 42-46) and section 4.3 (p. 29-32), read from the PDF.

**Statement.** For `|beta|,|alpha|,|eta| <= 100 K1^3`, `w in [0,1]`, `theta = +-1`, `|c K1^2| < 1/Lambda`, the double integral
`(1/K1^j) int_0^K1 y^j e(c y^3 + eta y) int_0^w e((alpha - theta y) x - beta x^2) dx dy`
can be *computed* to `+- A nu^k K^-2 eps` with `nu^O(1)` operations on `O(nu^2)`-bit numbers.
Every case reduces to the Airy-type integral (5.27): `(1/Delta^u) int_0^Delta y^u e(c y^3 + eta4 y^2 + eta3 y) dy`,
`|c Delta^2| < 1/Lambda`, `eta4 = O(1)`, `eta3 = O(K1^3)`, `u = O(nu)`.

## Case map

| Paper case | Reduction | Repo status |
|---|---|---|
| (5.27) with saddle in `[0,Delta]` | recentre at the saddle, `y^i e(c y^3 - beta y^2)` on `[-L,M]` | `saddle_total_error`, `saddle_total_error'`, `saddle_reflect_pt` (two-sided). Hypothesis shape `|c| R <= beta/3`, `2 pi |c| T^3 <= 1`. **Not yet checked** that these cover (5.27)'s ranges after the recentering substitution. |
| (5.27) without saddle | Cauchy shift to the stationary-phase ray, truncate at `O(nu)`, split into unit pieces | Ray/closing-segment machinery exists for Lemma 5.4 (`CubicContourShift`); a version for general `eta4, eta3` is **not** in the repo. |
| `beta <= L`, `y in I1` (5.23), `|alpha1 - theta y| >= 2(s+1)L` | integrate in `x` exactly, get `(alpha1 - theta y)^-r` factors (5.26), reduce to (5.27) by Taylor | `linMom` recursion (`LinearPhaseMoments`) gives the exact `x`-moments; the `(alpha1 - theta y)^-r` Taylor reduction is **not** formalized. |
| `beta <= L`, `y in I2` | change of variable `y <- alpha1 - theta y`, cross-term Taylor, direct `x` integration | not formalized. `QuadSmallBeta.quad_small_beta` is the Taylor-in-`x^2` step. |
| `beta >= L`, `I6`/`I7` (stationary point outside `[0,w]`) | rotate the `x`-contour by `pi/4` (`tau_1`, `tau_2` of (5.30)), truncate, Taylor to (5.27) | `GaussianContourShift` has the rotation as *bounds* (`quad_rotation`, `quad_ray_integral_le`, `quad_vertical_le`); the exact identity form and the Taylor reduction are not formalized. |
| `beta >= L`, `I4` (stationary point inside `[0,w]`), `sqrt(beta) w <= 1` | direct Taylor in `tau_1(y), x` | not formalized. |
| `beta >= L`, `I4`, `sqrt(beta) w > 1` | two complementary rays + the Gaussian identity (5.33): `int e(...) = e(pi tau_1^2) / sqrt(2 beta)` giving an (5.27) with a quadratic phase | not formalized. |

## Consequences

* The `Quad*` bound files are only the negligible-region tools (e.g. `tau_2(y) >= L` with exponential decay). They do not prove Lemma 5.5.
* The three genuinely new analytic pieces are: (a) the no-saddle (5.27) evaluator for general `eta4, eta3`; (b) the exact (not bound) `x`-contour rotation identity; (c) the Taylor-in-`(alpha1 - theta y)^-r` reductions to (5.27).
* Suggested first target: (b), since `GaussianContourShift` already contains the geometry (`quad_ray_decomposition`, `ray_param_gen`) and only the norm estimates have to be replaced by the identity.

## Progress log (2026-12-21, later)

New files (source-complete, pending user build): `QuadFresnelExact` (exact half-line Fresnel limit, alpha = 0), `QuadFresnelLinear` (completing the square; `quad_half_line_tendsto`, `quadHalfLineValue`, `quad_finite_interval_error`), `QuadOuterEval` (`quadOuter_replace_inner'`: outer y-piece with inner integral replaced by the exact half-line value, error `K^j (C/g0)(b-a)` when `alpha - theta y <= 2 beta w - g0`; continuity of `quadHalfLineValue`; uniform and `1/|alpha|` bounds on the value).

This covers the case-map row "stationary point left of the window end by at least g0" as an *evaluation* (the inner integral is replaced by a closed form `e(alpha'^2/4beta) (F_inf + F(alpha'/2beta))`). Still open: the `y`-integral of that closed form (Taylor in `(alpha1 - theta y)` to (5.27)), the window-end regime `|2 beta w - (alpha - theta y)| < g0`, and the `beta <= L` regime.

## Progress log (2026-12-21, QuadFresnelTail)

New file (source-complete, pending user build): `QuadFresnelTail`. With `phi(u)=e(-beta u^2)`, `K=4 pi i beta`, the antiderivative `Psi(u)=phi(u)(-1/(K u) + 1/(K^2 u^3))` has `Psi' = phi (1 - 3/(K^2 u^4))`, so `int_s^t phi = Psi(t)-Psi(s) + (3/K^2) int_s^t phi u^-4` (`fresnel_tail_identity`), remainder `<= 1/(3 s^3)` (`fresnel_tail_remainder_le`). Limit `t -> infinity` gives the exact first-order expansion `fresnelInf_sub_prim_first_order`: `||(F_inf - F(s)) - phi(s)/(K s)|| <= 2/((4 pi beta)^2 s^3)`. This is the first step of the `(alpha1 - theta y)^-r` Taylor reduction: for `tau=(alpha-theta y)/(2 beta) < 0` the Fresnel factor is `phi(tau)/(K|tau|)`-type with an `O(|tau|^-3)` error, and `phi(tau) * e(a^2/4beta)` recombines into the pure Airy phase. Next: iterate to order `r` and integrate the main term against `y^j e(c y^3 + ...)` on the `y`-pieces.

## Progress log (2026-12-21, QuadHalfLineAsymp)

New file (source-complete, pending user build): `QuadHalfLineAsymp`. For `a < 0`, `e(a^2/4beta) * e(-beta s^2) = 1` at `s = -a/(2 beta)` (`quadHalfLine_phase_cancel`), so the first-order Fresnel tail gives `||V(a,beta) - 1/(2 pi i (-a))|| <= 2 (4 pi beta)^-2 / s^3` (`quadHalfLineValue_neg_first_order`). This is the explicit `(alpha1 - theta y)^-1` leading term of the `beta <= L`, `y in I1` case; iterating the same antiderivative trick gives the higher `(alpha1-theta y)^-r` terms.

## Progress log (2026-12-21, QuadOuterLeading)

New file (source-complete, pending user build): `QuadOuterLeading`. `quadOuter_leading_replace`: on an outer `y`-piece `[a,b]` inside `[0,K]` where `alpha - theta y <= -g < 0`, replacing `V(alpha - theta y, beta)` by the leading term `quadLeadingTerm = 1/(2 pi i (theta y - alpha))` costs at most `K^j (b-a) 2 (4 pi beta)^-2 / (g/(2 beta))^3`. Remaining for this branch: the window-end regime `|2 beta w - (alpha - theta y)| < g0`, the positive-`a` side, and integrating `y^j e(c y^3) / (alpha - theta y)` against the Airy phase.

`QuadHalfLineAsymp` also has the `a > 0` side (`quadHalfLineValue_pos_first_order`): `V(a,beta) = 2 e(a^2/4beta) F_inf - 1/(2 pi i a) + O(beta/a^3)` (full Gaussian value plus the endpoint term). Both signs now have explicit first-order forms.

`QuadOuterLeadingPos` (pending build): `quadOuter_leadingPos_replace` is the `alpha - theta y >= g > 0` twin of `QuadOuterLeading`: `V` is replaced by `quadLeadingTermPos = 2 e(a^2/4beta) F_inf - 1/(2 pi i a)` at the same cost. After multiplying by `y^j e(c y^3)` the first summand is `2 F_inf` times the Airy-type phase `airyPhaseTerm` (5.27); the second is the `1/a` term. So both signs of `alpha - theta y` outside the window-end regime now reduce to (5.27) plus a smooth `1/(alpha - theta y)` integral.

`QuadOuterSmoothBound` (pending build): `quadOuter_smooth_integral_le` bounds `∫ F(y)/(2πi(α-θy))` by `M (b-a)/(2π g)` when `‖F‖ ≤ M` and `|α-θy| ≥ g`. Together with `QuadOuterLeading`/`QuadOuterLeadingPos`, the outer pieces are now fully reduced to the Airy-type integral (5.27) plus this trivial bound. Still open: window-end regime `|2βw-(α-θy)| < g0`, and the `β ≤ L` regime.

`QuadOuterPosAssemble` (pending build): `quadOuter_pos_reduce_to_airy` combines `QuadOuterLeadingPos` and `QuadOuterSmoothBound`: on an outer `y`-piece with `α-θy ≥ g > 0`, `∫ y^j e(cy^3) V(α-θy,β) dy` equals `2 F_inf ∫ y^j e(cy^3) e((α-θy)^2/4β) dy` up to `K^j (b-a)(2(4πβ)^-2/(g/2β)^3 + 1/(2πg))`. The remaining main term is the Airy-type integral (5.27) with its quadratic phase `c y^3 + (θ²/4β) y² - (αθ/2β) y`. Negative-side twin (leading term only, no Airy part) is already `quadOuter_leading_replace`.

`QuadOuterNegAssemble` (pending build): `quadOuter_neg_piece_small` — on an outer `y`-piece with `α-θy ≤ -g < 0` the whole integral `∫ y^j e(cy^3) V(α-θy,β) dy` has norm at most `K^j (b-a)(2(4πβ)^-2/(g/2β)^3 + 1/(2πg))`. With `QuadOuterPosAssemble` this closes the outer-piece analysis away from the window-end regime; the only non-small contribution is the Airy-type main term on `α-θy ≥ g` pieces.

`QuadOuterTrivialBound` (pending build): `quadOuter_trivial_piece_le` — on any outer piece `[a,b] ⊂ [0,K]`, `‖∫ y^j e(cy^3) V(α-θy,β)‖ ≤ K^j (4/√β)(b-a)`. Used for the window-end / near-stationary pieces (length `~ g0/θ`) where neither leading-term replacement applies. Remaining mid-band: choose the piece decomposition (window-end width vs `g`), assemble the total outer error, and evaluate (5.27).

`QuadOuterThreePiece` (pending build): `quadOuter_three_piece` — for `[a,b]` with `α-θy ≤ -g₁`, a middle piece `[b,b']`, and `[b',d]` with `α-θy ≥ g₂`, the full outer integral `∫_a^d y^j e(cy^3) V(α-θy,β)` equals `2F∞ ∫_{b'}^d y^j e(cy^3) e((α-θy)^2/4β)` (the (5.27) Airy-type integral) up to the sum of the neg/trivial/pos piece errors. Next: choose `g₁,g₂`, `b'-b` so the total is `≤ ε K^-2`-style, and evaluate the (5.27) integral.

`QuadOuterThreePiece` also has the `θ > 0` mirror `quadOuter_three_piece_rev` (pos piece first on `[a,b]`, trivial middle `[b,b']`, neg piece last on `[b',d]`), main term `∫_a^b`. Both orientations of the outer integral now reduce to the (5.27) Airy integral on one sub-interval plus explicit errors.

`QuadOuterLinearSplit` (pending build): `quadOuter_linear_split_posθ` / `_negθ` pick the split points `(α∓g)/θ` for `θ>0` / `θ<0` (`g₁=g₂=g`), so the middle piece is exactly `|α-θy| ≤ g` of length `2g/|θ|`. The outer integral over `[a,d]` equals `2F∞ ∫ y^j e(cy^3) e((α-θy)^2/4β)` over the pos-side sub-interval (`[a,(α-g)/θ]` resp. `[(α-g)/θ,d]`) up to explicit errors in `g`, `β`, `K`.

`QuadAiryRecentre` (pending build): `airyPhaseTerm_integral_recentre` — exact change of variable `y = y0 + u` for the (5.27) integral, with `η4' = 3c y0 + η4`, `η3' = 3c y0² + 2η4 y0 + η3`, `η0' = c y0³ + η4 y0² + η3 y0 + η0`. At the stationary point (`η3' = 0`) the phase is `c u³ + η4' u²`, the shape of `saddleIntegrand` up to the `x`-contour sign/rotation (`-β u²` with `β>0` vs `+η4' u²`): that rotation step, and expanding `(y0+u)^j` binomially into the `u^i` moments, are the next items for the with-saddle branch of (5.27).

### QuadOuterSplitBudget (mid band)
`quadOuter_linear_split_{pos,neg}θ_budget`: with split points `(α∓g)/θ`, total error of replacing the
exact outer integral by the main-term integral on one side is at most
`2·K^j·rate(β,g)·K + K^j·(4/√β)·(2g/|θ|)`, `rate(β,g)=2(4πβ)⁻²/(g/2β)³ + 1/(2πg)`
(`quadOuterSideRate`). Next: choose `g` (balance `1/g` vs `g/|θ|`) to land under `ε K⁻²`.
`quadOuterSideRate_le_inv`: for `g² ≥ β`, `rate ≤ 1/g` (rate = `β/(π²g³) + 1/(2πg)`).
`quadOuter_budget_le_simple`: then total ≤ `2K^{j+1}/g + 8K^j g/(√β|θ|)`; balancing at
`g² = K√β|θ|/4` gives `4K^{j+1}/g`. Next: instantiate `g`, check `g² ≥ β`, compare with `ε K⁻²`.
`quadOuter_budget_balanced`: if `4√β ≤ K|θ|`, `g = √(K√β|θ|/4)` satisfies `g² ≥ β` and the two
budget terms are equal, total `4K^{j+1}/g`. Next: turn `4K^{j+1}/g ≤ ε K⁻²` into a condition on `K|θ|`, `β`.
`quadOuter_budget_final`: hypotheses `4√β ≤ K|θ|` and `64 K^{2j+6} ≤ ε² K √β |θ|` give an admissible `g`
(`g² ≥ β`) with two-term budget `≤ ε/K²`. This closes the outer-split error accounting; what remains for
the outer piece is the (5.27) Airy evaluation of the main-term integral on `[(α+g)/θ, d]` (resp. `[a, (α-g)/θ]`).

### QuadOuterMainTerm (mid band)
`quadOuter_mainTerm_pt/_integral`: the main-term integrand of the outer split equals
`2·F∞·airyPhaseTerm c (θ²/4β) (−αθ/2β) (α²/4β) j y`, so the main term is `2 F∞ ∫ airyPhaseTerm` — the (5.27)
integral. Combined with `QuadAiryRecentre` (shift to the stationary-point-free base `y0`) this reduces the outer
piece to evaluating `∫ u^i e(c u³ + η4' u² + η3' u + η0')`. Next: that evaluation (binomial expansion in `u`, then
`saddle_total_error` / no-saddle bound).

### QuadAirySaddleBridge (mid band)
`airy_saddle_bridge_pt/_integral`: when the recentred quadratic coefficient is `p = -β` (β>0) and linear coefficient
`q = 0` (i.e. `y0` is a real saddle of `c y³ + η4 y² + η3 y`), the recentred integral equals
`e(η0') Σ_{i≤j} C(j,i) y0^{j-i} ∫ saddleIntegrand i c β`, exactly the shape of `saddle_two_sided_error`
(two-sided `[−K2, K]`). Remaining for the mid band: existence of `y0` (discriminant `η4² ≥ 3 c η3`, root choice with
`3 c y0 + η4 < 0`), the `|c|R ≤ β/3`-type side conditions, and the no-saddle regime.
`airy_saddle_exists`: `c≠0`, `η4²−3cη3>0` ⇒ real `y0`, `β=√(η4²−3cη3)>0` with `3c y0+η4=−β`, `η3'=0`.
`airy_integral_saddle_form`: (5.27) integral over `[a,b]` = `e(η0')·Σ_i C(j,i) y0^{j−i} ∫_{a−y0}^{b−y0} saddleIntegrand i c β`.
Next: feed this to `saddle_two_sided_error` (side conditions) and handle disc ≤ 0 (no real saddle).
`airy_saddle_total`: the (5.27) integral over `[y0−K2, y0+K]` at a real saddle equals
`e(η0')·Σ_i C(j,i) y0^{j−i}·[(−1)^i approx_i(−c,K2) + approx_i(c,K)]` up to `Σ_i |C(j,i) y0^{j−i}|·(err_i(−c,K2)+err_i(c,K))`
(same hypotheses as `saddle_two_sided_error`, shared across `i`). Remaining: instantiate `R,K,T,T',n,nE` from the
Lemma 5.5 parameters, the no-saddle regime, and translating the sum of explicit errors into `ε K⁻²`.

### QuadAiryNoSaddle (mid band)
`airy_no_saddle_bound`: if `3c y²+2η4 y+η3 ≥ λ > 0` and `6c y+2η4 ≥ 0` on `[a,b] ⊂ [0,∞)`, then
`‖∫_a^b airyPhaseTerm‖ ≤ 2 b^j · 3/(2πλ)` (from `cubic_vdc_weighted`, `K1 = 1`). This covers the
phase-derivative-bounded-below regime of (5.27) (including no real saddle); the mirror `φ' ≤ −λ` case and the
sub-interval near a saddle remain to be assembled with `airy_saddle_total`.
`airy_no_saddle_bound_two`: both signs (`φ' ≥ λ` or `φ' ≤ −λ`) and either sign of `φ''` (monotone `φ'`), same bound
`2 b^j · 3/(2πλ)`. Interval pieces where `|φ'| ≥ λ` away from the saddle now close; next is splitting `[a,b]` at the saddle
(`y0 ± δ`) into saddle part (`airy_saddle_total`) and two no-saddle tails.

### QuadAiryTails (mid band)
At a real saddle `y0` (`3c y0+η4=−s`, `s>0`): `φ'(y)=(y−y0)(3c(y−y0)−2s)`, `φ''(y)=6c(y−y0)−2s`
(`airy_phase_deriv_factor/curv_factor`). `airy_tail_right/left`: for `δ ≤ |y−y0| ≤ U` with `3|c|U ≤ s` the tail integral over
`[y0+δ, y0+U]` (resp. `[y0−U, y0−δ]`) has norm `≤ 2 b^j · 3/(2π s δ)` (`b` = far endpoint resp. near-saddle endpoint
`y0−δ` for the left tail, which is the right monotone-weight bound). Next: assemble
`[y0−U, y0+U] = left tail + saddle part `[y0−δ, y0+δ]` + right tail`.
`airy_three_piece`: on `[y0−U, y0+U]` with `5|c|U ≤ s`: integral = explicit saddle approximation on `[y0−δ,y0+δ]`
(`K=K2=δ`, `R=R2=δ√2`) up to two first-derivative tails (`≤ 2 b^j·3/(2π s δ)` each) plus the saddle error budget.
This is the full (5.27) evaluator when a real saddle exists; `U` must cover the integration range of the Lemma 5.5 `y`-integral.
Remaining: parameter instantiation (`δ, U, T, T', n, nE`) to meet `ε K⁻²`; no-real-saddle regime; `β ≤ L` branch;
Lemma 5.6 tail; end-to-end Theorem 2.2.
`airy_no_real_saddle_bound` (QuadAiryNoRealSaddle): disc<0 (`η4² < 3cη3`) ⇒ |φ'| ≥ (3cη3−η4²)/(3|c|) globally, so on any interval with φ'' of constant sign (cut at the inflection −η4/(3c)) ‖∫‖ ≤ 2 b^j·3/(2π lam). Covers the no-saddle regime; disc=0 (double root) still open.
`airy_no_real_saddle_bound_cut`: disc<0 whole-interval bound, cut at inflection m=−η4/(3c): sum of the two half bounds (b=m and b).
QuadAiryDoubleRoot (disc=0, φ'=3c(y−m)², φ''=6c(y−m)): `airyPhaseTerm_norm` (=|y|^j), `airy_trivial_bound` (≤ b^j(b−a)), `airy_dr_tail_right/left` (≤ 2 b^j·3/(2π·3|c|δ²) away from m by δ). Middle piece [m−δ,m+δ] by the trivial bound; optimise δ later.
`airy_dr_three_piece`: disc=0 whole interval [a,b] ∋ m±δ: ≤ 2(m−δ)^j T + (m+δ)^j·2δ + 2 b^j T, T=3/(2π·3|c|δ²). All three discriminant regimes now have whole-interval evaluators.
`QuadOuterReflect`: `outer_reflect_pos/neg`, the substitution y ↦ α1 − θy (θ=±1) for the I2 branch. Next for I2: cross-term Taylor after the substitution.
`airy_three_piece_asym`: as `airy_three_piece` but with independent reaches `U1` (left, `5|c|U1 ≤ s`, `0 ≤ y0−U1`) and `U2` (right, `3|c|U2 ≤ s`), so an off-centre saddle in `[0,D]` is covered with `y0−U1=0`, `y0+U2=D`.
`airy_tail_budget` (3 b^j ≤ π s δ ε ⇒ real-saddle tail ≤ ε) and `airy_dr_tail_budget` (b^j ≤ π|c|δ²ε ⇒ double-root tail ≤ ε) in QuadAiryTails: the conditions used to choose δ.
`SaddleErrBudget`: `saddleTotalErr_le_of_pieces` (six pieces ≤ a1..a6, Σ ≤ ε ⇒ saddleTotalErr ≤ ε) and `exp_neg_le_of_neg_log_le`. Next: bound each piece (Gaussian tails by `T ≥ sqrt(log(..)/(πβ))`, factorial tails by `n` large) under the Lemma 5.5 ranges.
`const_mul_exp_neg_le`, `saddle_piece1_le`, `saddle_piece4_le` (SaddleErrBudget): the two Gaussian-decay pieces ≤ a once the exponent ≥ −log(a/C). Pieces 2,3,5,6 (factorial / moment tails) still open.
`factorial_tail_le` (SaddleErrBudget): `(n+1)/(n! n) ≤ 2(n+1)/2^n` for n ≥ 1, via `2^n ≤ (n+1)!`. Gives pieces 2 and 5 an exponentially small bound; need then `n ≥ log2(…)`.
`saddle_piece3_le` / `saddle_piece6_le` (SaddleErrBudget): the moment-tail sums reduce, via `saddle_tail_sum_le`/`end_tail_sum_le` (CubicSaddleTailClosed), to `S·exp(−x) ≤ a` once `x ≥ −log(a/S)`. All six pieces of `saddleTotalErr` now have an explicit sufficient condition; pieces 2,5 via `factorial_tail_le` (still need `T^(i+1)`, `(2K)^i`, `Q^nE` factors).
`saddle_piece2_le`, `saddle_piece5_le`, `saddleTotalErr_le_sixth` (SaddleErrBudget): each of the six pieces ≤ ε/6 ⇒ `saddleTotalErr ≤ ε`. Pieces 1,3,4,6 via the exp(−x) lemmas; 2,5 via `factorial_tail_le` (5 also needs Q ≤ 1).
`airy_eval_real_saddle` (QuadAiryTails): `airy_three_piece_asym` with explicit `ε`: tails ≤ ε/4 each (use `airy_tail_budget`) and saddle error sum ≤ ε/2 (use `saddleTotalErr_le_sixth` per i) ⇒ ‖∫ − explicit saddle approximation‖ ≤ ε.
`QuadAiryPolyWeight`: `airyPhase`, `airy_poly_weight_integral` (∫ (Σ_{u<m} coef_u y^u)·e(φ) = Σ coef_u ∫ airyPhaseTerm u), `airy_weight_remainder_bound` (‖∫ R·e(φ)‖ ≤ B(b−a)). Generic Taylor-reduction step for the I1 branch; still need the Taylor polynomial/remainder of (α1−θy)^{-r} itself.
`inv_sub_geom_remainder`, `inv_sub_theta_poly_remainder` (QuadAiryPolyWeight): exact Taylor of 1/(α−θy) in y with remainder (θy)^m/(α^m(α−θy)); coefficients θ^u/α^(u+1) feed `airy_poly_weight_integral`, the remainder feeds `airy_weight_remainder_bound` (needs |θy/α| ≤ 1/2 so ‖rem‖ ≤ 2·(|y|/|α|)^m/|α|). Powers r>1 still to do (derivative or Cauchy product).
`inv_sub_theta_remainder_norm` (QuadAiryPolyWeight): |θ|=1, |y| ≤ |α|/2 ⇒ ‖(θy)^m/(α^m(α−θy))‖ ≤ 2(|y|/|α|)^m/|α|. With `airy_weight_remainder_bound` the r=1 Taylor reduction is complete.
`airy_taylor_weight_eval` (QuadAiryPolyWeight): for ANY continuous weight g within B of a degree-<m polynomial on [a,b], ‖∫ g·e(φ) − Σ coef_u ∫ airyPhaseTerm u‖ ≤ B(b−a). Replaces the need for an r-fold geometric product: higher powers (α−θy)^{-r} just need a Taylor polynomial + remainder bound (Mathlib `taylor_mean_remainder_lagrange`) for g.
`norm_pow_sub_pow_le'` (‖x^r−y^r‖ ≤ r M^(r−1)‖x−y‖) and `poly_weight_pow` (a power of a polynomial weight is a polynomial weight, via `Polynomial`) in QuadAiryPolyWeight. Plan for (α−θy)^{-r}: take the r=1 geometric Taylor polynomial P and remainder ρ, then ‖g^r − P^r‖ ≤ r M^(r−1) ρ, and feed P^r (coefficients from `poly_weight_pow`) to `airy_taylor_weight_eval`.
`airy_inv_power_eval` (QuadAiryPolyWeight): the I1-branch Taylor reduction. For |y| <= Y <= |alpha|/2 on [a,b], the integral of (alpha - theta y)^(-r) e(phi) equals a finite combination of (5.27) integrals, with error at most r (4/|alpha|)^(r-1) * 2 (Y/|alpha|)^m / |alpha| * (b-a). Built from the r=1 geometric Taylor, norm_pow_sub_pow_le', poly_weight_pow and airy_taylor_weight_eval. Error is geometric in m since Y/|alpha| <= 1/2.
Gap found 2026-12-22: `QuadHalfLineAsymp` only has the FIRST-order behaviour of V(a,beta)=int_0^inf e(ax-beta x^2)dx (neg: ~1/(2 pi i (-a)); pos: 2e(a^2/4beta)F_inf - 1/(2 pi i a)). The I1 branch (5.26) needs the expansion to order O(nu) in powers of 1/(a)^r with remainder (repeated integration by parts: V = sum_{r<R} c_r(beta)/a^{r+1} + rem). That is the next missing analytic lemma; only after it can `airy_inv_power_eval` (which handles the y-integral of the resulting (alpha1 - theta y)^(-r) weights) be applied.
`QuadIbp`: `quadPhase_real_hasDerivAt` (psi' = 2 pi i (alpha - 2 beta x) psi) and `quad_ibp`: int_0^w (2 pi i D k) psi = k(w)psi(w) - k(0)psi(0) - int_0^w k' psi, D = alpha - 2 beta x. Iterating with k = h/D gives the 1/D^r expansion of int h psi (the (5.26) structure); next: the recursion with explicit remainder and D bounded below.
`quad_ibp` now needs differentiability/continuity of k, k' only on [0,w] (and 0<=w), so k = h/D is allowed when D != 0 on [0,w].
`quad_ibp_step` / `quad_ibp_iter` (QuadIbp): with k_r = h_r/(2 pi i D), h_{r+1} = k_r', D != 0 on [0,w]: int h_0 psi = sum_{r<R} (-1)^r [k_r psi]_0^w + (-1)^R int h_R psi. Next: instantiate h_0 = 1 (the inner x-integral), bound the boundary terms and the remainder |int h_R psi| <= w sup|h_R|, giving the (5.26) expansion in 1/D^(r+1) with D bounded below.
`quadIbpC`, `quadIbpH` (h_r = c_r / D^(2r), h_0 = 1), `quadIbpH_zero`, `quadIbpK_hasDerivAt` (k_r' = h_{r+1} where D != 0) in QuadIbp: the explicit weight sequence feeding `quad_ibp_iter` for the inner x-integral. Next: `quad_halfline_expansion` = quad_ibp_iter instantiated, with bounds |c_r| and 1/|D|^(2r+1).
`quad_halfline_expansion` (QuadIbp): if |D| >= delta > 0 on [0,w], int_0^w psi = sum_{r<R} (-1)^r [k_r psi]_0^w up to ||c_R|| w / delta^(2R). This is the higher-order expansion of the finite half-line integral (the (5.26) structure) with explicit remainder; next: bound the boundary terms |k_r| <= ||c_r||/(2 pi delta^(2r+1)) and handle the infinite upper end w -> infinity (or w large) via the Fresnel closed form.
`quadIbpK_norm_le` (||k_r|| <= ||c_r||/(2 pi delta^(2r+1)) when |D| >= delta) and `quad_halfline_boundary_le` (each boundary bracket <= 2 of that) in QuadIbp. Together with `quad_halfline_expansion` this gives the explicit finite expansion of int_0^w psi in odd powers of 1/D with all terms bounded.
`airyPhase_mul_linear` (QuadAiryPolyWeight): airyPhase c eta4 eta3 eta0 * e(lam y + mu) = airyPhase c eta4 (eta3+lam) (eta0+mu). Needed to push the boundary phase e((alpha1 - theta y) w - beta w^2) of the finite x-expansion into the (5.27) phase. I1 plan: inner x-integral over [0,w] uses `quad_halfline_expansion` directly with alpha := alpha1 - theta y (no infinite tail needed since w <= 1); boundary terms are (alpha1 - theta y - 2 beta w)^(-(2r+1)) and (alpha1 - theta y)^(-(2r+1)) times a linear phase in y, i.e. `airy_inv_power_eval` after `airyPhase_mul_linear`.
`quad_D_lower_box` (QuadIbp): uniform |D| >= delta on the I1 box when |alpha1| >= delta + Y + 2|beta| w, giving the hypothesis of `quad_halfline_expansion` for alpha := alpha1 - theta y.
`quad_halfline_expansion_box` (QuadIbp): finite x-expansion at alpha := alpha1 - theta y, uniform over y in [0,Y] (specialization of quad_halfline_expansion via quad_D_lower_box). Next: integrate over y, swap order, boundary terms via airy_inv_power_eval.
`norm_integral_sub_le_of_pointwise` (QuadAiryPolyWeight): uniform pointwise error E on [a,b] gives ||int f - int g|| <= E (b-a); used to integrate quad_halfline_expansion_box over y (E = ||c_R|| w / delta^(2R) times the y-weight bound).
`quad_I1_expansion` (QuadIbp): weighted y-integral of the inner x-integral equals the weighted y-integral of the finite expansion S_R up to B (||c_R|| w/delta^(2R)) (b-a), for ||wt|| <= B; integrability of the two y-integrands is a hypothesis (to be discharged: continuity in y of the parametric x-integral and of S_R). Remaining: apply airy_inv_power_eval termwise to S_R, with wt = y^j e(c y^3).
`quad_boundary_term_eq` (QuadIbp): k_r(x0) psi(x0) at alpha := alpha1 - theta y equals (c_r/2 pi i) (1/((alpha1-2 beta x0) - theta y))^(2r+1) e(-(theta x0) y + (alpha1 x0 - beta x0^2)). Direct input shape for airy_inv_power_eval (alpha := alpha1 - 2 beta x0, x0 in {0,w}) combined with airyPhase_mul_linear.
QuadAiryPolyWeight refactor: `inv_power_poly_approx` (pointwise Taylor polynomial of (1/(alpha - theta y))^r) split out of `airy_inv_power_eval`; new `airy_pow_inv_power_eval` adds the y^j weight (result is a combination of int airyPhaseTerm (u+j)). Needed because Lemma 5.5 weights are y^u e(c y^3).
`airy_boundary_y_eval` (QuadAiryPolyWeight): y-integral of one boundary term y^j e(phi) * C0 (1/(alpha - theta y))^r e(lam y + mu) = C0 * sum coef_u int airyPhaseTerm (u+j) with phase (eta3+lam, eta0+mu), error ||C0|| Y^j (Taylor err)(b-a). Instantiate with C0 = c_r/(2 pi i), r := 2r+1, alpha := alpha1 - 2 beta x0, lam = -(theta x0), mu = alpha1 x0 - beta x0^2 (quad_boundary_term_eq), x0 in {0,w}.
`quadBdy` and `quad_S_integral_split` (QuadIbp): defines the boundary term k_r(x0) psi(x0) at alpha := alpha1 - theta y and splits the weighted y-integral of S_R into sum_r (-1)^r (int wt*bdy_w - int wt*bdy_0) given per-term integrability. Each term then goes through quad_boundary_term_eq + airy_boundary_y_eval.
`QuadI1Assemble` (new): `quad_bdy_y_eval` -- one I1 boundary term (y^j e(phi) * k_r(x0) psi(x0)) integrated in y equals (c_r/2 pi i) sum coef_u int airyPhaseTerm (u+j) at shifted phase (eta3 - theta x0, eta0 + alpha1 x0 - beta x0^2), explicit Taylor error. Combines quad_boundary_term_eq and airy_boundary_y_eval. Next: sum over r<R and x0 in {0,w} with quad_S_integral_split and quad_I1_expansion.
`quad_I1_full` (QuadI1Assemble): the full I1 reduction. Weighted integral of the inner x-integral equals sum_{r<R} (-1)^r (Approx_w - Approx_0), each a finite combination of (5.27) Airy integrals, up to Y^j ||c_R|| w/delta^(2R) (b-a) + sum_r (err_w + err_0)(b-a). Integrability of the y-integrands is still a hypothesis. Remaining for the I1 branch: pick R, m, delta, Y to make the error <= eps, discharge integrability, evaluate each (5.27) with airy_eval_real_saddle / no-saddle / double-root.
`quad_bdy_integrable` (QuadI1Assemble): discharges hiw/hi0 of quad_I1_full (continuity of the weighted boundary term once (alpha1 - 2 beta x0) - theta y != 0 on [a,b]). Remaining integrability: hi1, hi2 (parametric x-integral / S_R).
`quad_bdy_continuousOn` and `quad_S_integrable` (QuadI1Assemble): discharge hi2 of quad_I1_full. Only hi1 (parametric x-integral y |-> int_0^w psi(alpha1 - theta y) dx, continuity via intervalIntegral.continuous_parametric_intervalIntegral_of_continuous) remains.
`quad_inner_integrable` (QuadI1Assemble): discharges hi1 of quad_I1_full via intervalIntegral.continuous_parametric_intervalIntegral_of_continuous. All four integrability hypotheses of quad_I1_full are now discharged by quad_bdy_integrable / quad_S_integrable / quad_inner_integrable.
`quad_denom_ne_zero` and `quad_I1_full'` (QuadI1Assemble): the I1 reduction with all integrability hypotheses discharged; only the geometric hypotheses (box bound, |alpha1 - 2 beta x0| >= 2Y) remain. Next: choose R, m, delta, Y, and bound the (5.27) pieces.
`quadI1TermK`, `quadI1TermErr_le`, `exists_taylor_order` (QuadI1Assemble): the Taylor part of the I1 error is K 2^-m; for any eps>0 there is m making the total Taylor error of the 2R boundary terms <= eps. Remaining parameter choice: R and delta so Y^j ||c_R|| w/delta^(2R) (b-a) <= eps (needs delta ~ sqrt(beta R)-scale vs ||c_R|| growth).
`quadIbpC_norm_succ`, `quadIbpC_norm_le` (QuadIbp): ||c_{r+1}|| = ||c_r|| (2r+1)|beta|/pi, hence ||c_R|| <= (2 R |beta|/pi)^R. So the x-expansion remainder is <= (2R|beta|/(pi delta^2))^R w: geometric once delta^2 >= 4 R |beta|/pi (e.g. delta >= sqrt(2 beta R)); picking R ~ log(1/eps) gives eps.
`quadIbpC_div_le`, `exists_expansion_order` (QuadIbp): if 4 R |beta| <= pi delta^2 then ||c_R||/delta^(2R) <= (1/2)^R; for eps>0 there is R such that every delta with 4R|beta| <= pi delta^2 makes the x-expansion remainder Y^j(||c_R||/delta^(2R) w)(b-a) <= eps. Combined with exists_taylor_order (m after R) this fixes all parameters of quad_I1_full': R from eps, delta from R (delta^2 >= 4R|beta|/pi), then m, with alpha1 large enough (|alpha1| >= delta + Y + 2|beta|w, and Y <= |alpha1-2 beta x0|/2).
`quad_I1_eps` (QuadI1Assemble): I1 branch reduced to a finite combination of (5.27) integrals up to 2 eps, with R (from eps) and m (from R, alpha1, Y) chosen and any delta with 4R|beta| <= pi delta^2 and delta + Y + 2|beta| w <= |alpha1|. The (5.27) pieces are the int airyPhaseTerm c eta4 (eta3 - theta x0) (eta0 + alpha1 x0 - beta x0^2) (u+j) for x0 in {0,w}; they are evaluated by airy_eval_real_saddle / airy_no_real_saddle_bound_cut / airy_dr_three_piece. Open: the beta<=L / y in I1 side conditions (alpha1 size vs Y), I2/I4-I7 branches, Lemma 5.6 tail, end-to-end Theorem 2.2.
`QuadI2Cross` (new): `cexp_taylor_tail` -- ||exp x - sum_{m<n} x^m/m!|| <= 2 r^n/n! for ||x|| <= r, n+1 >= 2r (via Complex.exp_bound'). This is the cross-term elimination of the I2 branch (5.25): e(y x/(2(s+1)L)) with |y/(2(s+1)L)| < 1 is a polynomial in x y plus an error 2 (2 pi)^n/n!. Paper structure (read from PDF p.42-43): after y <- alpha1 - theta y the inner integral is int_0^1 x^s e(y x/(2(s+1)L)) dx; Taylor in the exponent, integrate x^(s+m) exactly (polynomial in y), leaving (5.27) in y over I3. Next: apply it inside the x-integral and bound the resulting y-integral error.
`cross_term_poly` and `integral_cpow_unit` (QuadI2Cross): for |kappa| <= rho and N+1 >= 4 pi rho, int_0^1 x^s e(kappa x) dx = sum_{m<N} (2 pi i kappa)^m/m! * 1/(s+m+1) up to 2 (2 pi rho)^N/N!. This is the exact x-integration of the I2 cross term; the y-polynomial it produces feeds airy_poly_weight_integral.
`quad_I2_y_eval` (QuadI2Cross): the I2 y-integral. weight y^j e(phi) times int_0^1 x^s e(lam y x) dx on [a,b] with |lam y| <= rho equals sum_{m<N} (2 pi i lam)^m/m! 1/(s+m+1) int airyPhaseTerm (j+m) up to Y^j 2(2 pi rho)^N/N! (b-a). Together with cross_term_poly this is the I2 branch reduced to (5.27). Remaining for I2: the substitution bookkeeping (y <- alpha1 - theta y via outer_reflect, subdividing x into [n,n+1) and the binomial expansion of (x+n)^s), which only reshuffles coefficients.

### 2026-12-22 (I2 bookkeeping)
`QuadI2Split.integral_pow_exp_split`: `∫₀^N x^s e(κx) dx = Σ_{n<N} Σ_{k≤s} C(s,k) n^{s-k} e(κn) ∫₀¹ x^k e(κx) dx`
(unit-cell split + binomial expansion). Combined with `cross_term_poly` and `quad_I2_y_eval` this
leaves for I2 only the substitution `y ← α1−θy` (`QuadOuterReflect`) and the fractional last cell. Unbuilt.
`QuadI2Split.integral_pow_exp_split_real`: real upper limit W≥0 = whole cells + one fractional cell ∫₀^{W−⌊W⌋}, binomially expanded (`pow_exp_shift_expand`). Unbuilt.
`QuadI2Split.integral_pow_exp_scale`, `frac_cell_poly`: fractional cell [0,t] moment = t^{s+1}·(cross_term_poly with κ→κt), error t^{s+1}·2(2πρ)^N/N!. Unbuilt.
`QuadI2Split.moment_poly_W` (+ `momentPoly`, `binom_sum_eq`): ∫₀^W x^s e(κx) dx = explicit polynomial in κ up to (⌊W⌋+1)(W+1)^s·2(2πρ)^N/N!. Closes the x-side of I2 modulo the substitution y ← α1−θy. Unbuilt.
`QuadI2Split.quad_inner_taylor`: ∫₀^w quadPhase κ β = Σ_{t<T} (−2πiβ)^t/t! ∫₀^w x^{2t} e(κx) up to w·2(2π|β|w²)^T/T! (needs 4π|β|w² ≤ T+1). With `moment_poly_W` gives the κ-polynomial for the I2 inner integral; remaining: rewrite κ=α1−θy as the new variable (airyPhase affine change) and feed `quad_I2_y_eval`. Unbuilt.
`QuadI2Split.airyPhase_affine`: airyPhase c η4 η3 η0 (p+qv) = airyPhase (cq³) (3cpq²+η4q²) (3cp²q+2η4pq+η3q) (cp³+η4p²+η3p+η0) v. Used for y ← α1−θy (p=α1/θ, q=−1/θ). Unbuilt.
`QuadI2Split.airy_reflect_integral`: ∫_{α−b}^{α−a} (α−v)^j airyPhase' v dv = ∫_a^b y^j airyPhase y dy (θ=1 reflection with affine-transformed cubic coefficients). Unbuilt.
`QuadI2Split.airy_shift_integral`: θ=−1 twin of `airy_reflect_integral` (v=α+y, p=−α, q=1). Unbuilt.
`QuadI2Split.airy_affine_weight_expand`: ∫(p+qv)^j airyPhase = Σ_i C(j,i) q^i p^{j−i} ∫ airyPhaseTerm i. With `airy_reflect_integral`/`airy_shift_integral` turns the I2 y-weight into the airyPhaseTerm sums that `quad_I2_y_eval` expects. Unbuilt.
Design note (2026-12-22): the I2 y-substitution is NOT needed. After the x-side (`quad_inner_taylor` + `moment_poly_W`) the inner integral is Σ coef·e(κ n)·κ^m with κ=α1−θy; e(κn) is a linear phase absorbed into η3,η0 (`airyPhase_mul_linear`) and κ^m=(α1−θy)^m is the polynomial weight. `QuadI2Split.airy_shifted_poly_integral` does exactly this term (weight y^j (p+qy)^m, p=α1, q=−θ). `airy_reflect_integral`/`airy_shift_integral` remain as optional alternatives. Unbuilt.

### 2026-12-22 (I2 assembly, part 1: QuadI2Assemble)
`QuadI2Assemble` (new): linear functional `i2Lam g = ∫ y^j airyPhase · g` with `i2Lam_sum/const_mul/add`; basic term `i2TermFn r p q m = e(r(p+qy))(p+qy)^m` with `i2Ay_eval` (= Σ_i C(m,i) q^i p^{m-i} ∫ airyPhaseTerm (η3+rq, η0+rp) (j+i), from `airy_shifted_poly_integral`); `momentCoef`, `momentPoly_scaled/plain` (momentPoly as a κ-polynomial); cell/fractional-cell term functions `i2CellFn/i2FracFn` with continuity and `i2Lam_cell/i2Lam_frac`. Next (part 2): `i2Mom`, the t,n,k nesting, x-side error `i2XErr`, and the final `quad_I2_assemble`. Unbuilt.
`QuadI2Final` (new, part 2): `i2MomFn`/`i2AiryMom` (moment polynomial and its Airy-side value), `i2PFn`/`i2AiryP` (Taylor sum over t), `i2Lam_momFn`, `i2Lam_PFn`, `i2XErr`, `i2MomFn_approx` (= `moment_poly_W`), `i2_inner_approx` (pointwise: inner integral within `i2XErr` of `i2PFn`), and **`quad_I2_assemble`**: for |p+qy| <= rho on [a,b], the weighted integral of the inner quadratic-phase integral equals the explicit finite Airy combination `i2AiryP` (each `i2Ay` evaluated by `i2Ay_eval` as a combination of `∫ airyPhaseTerm`) up to `Y^j * i2XErr * (b-a)`. This closes the I2 branch modulo choosing T, N, rho (4π|β|w² ≤ T+1, 4πρ ≤ N+1, error → eps). Unbuilt.
`QuadI2Eps` (new): `exists_pow_fact_small` (C·2·x^N/N! eventually < ε via `tendsto_pow_div_factorial_atTop`), `i2CT_norm`, `i2XErr_sum_le` (sum part ≤ (⌊w⌋+1)·exp(2π|β|(w+1)²)·G, uniform in T) and **`i2XErr_eps`**: for ε>0, 0≤w, 0≤ρ there are T, N with 4π|β|w² ≤ T+1, 4πρ ≤ N+1 and `i2XErr β w ρ T N ≤ ε`. With `quad_I2_assemble` this finishes the I2 branch (error ≤ Y^j ε (b-a)). Next: I4–I7 (β ≥ L, contour rotation), Lemma 5.6, Theorem 2.2. Unbuilt.

### 2026-12-22 (beta >= L without contour rotation)
`QuadWindowExact` (new): `quad_window_exact`: `∫₀^w e(αx−βx²) dx = V(α,β) − e(αw−βw²)·V(α−2βw,β)` (exact, from `quad_half_line_tendsto'` + the shift x = w + s, `quad_integral_shift`). Consequence: for β ≥ L the inner integral is a difference of two half-line values and the paper's I4–I7 split (stationary point inside/outside [0,w], π/4 rotation, Gaussian identity (5.33)) is NOT needed: each half-line value is handled by the existing QuadOuter* pipeline (`quadOuter_linear_split_*_budget`, `quadOuter_mainTerm_integral`), the second one with α' = α − 2βw and the extra *linear-in-y* phase e(−θ w y) (constant e(αw−βw²) factored out). Obstacle: the QuadOuter* lemmas fix the weight `y^j e(c y^3)`; they must be generalized to `y^j e(c y^3 + η y)` (only used through continuity and ‖weight‖ ≤ K^j), or the linear phase absorbed. Unbuilt.

`QuadOuterLin` (generated by script from the QuadOuter* chain; every declaration gains suffix `Lin` and a leading `(η : ℝ)`): same pipeline with weight `y^j e(c y³ + η y)`; main term is `airyPhaseTerm c (θ²/4β) (η − αθ/2β) (α²/4β) j`. Needed for the second half-line term of `quad_window_exact`, whose phase `e((α−θy)w − βw²)` is linear in y. Unbuilt; errors expected to be mechanical (η threading).

`QuadWindowReduce`: `quadWindow_integrand` (exact: inner window integral = wt₀·V(α−θy) − C·wt_η·V(α'−θy), α' = α−2βw, η = −θw, C = e(αw−βw²)), `quadWindow_integral_split`, and `quadWindow_pos_reduce` (θ>0): outer integral over [a,d] equals 2F∞·(airy integral on [a,(α−g₁)/θ]) − C·2F∞·(airy integral on [a,(α'−g₂)/θ]) up to two `quadOuterSideRate` budgets. This is the β ≥ L reduction with no contour rotation. θ<0 analogue and the choice of g₁,g₂ (via quadOuter_budget_final) still to do.
`quadWindow_neg_reduce` (θ<0) added to QuadWindowReduce (mirror of the θ>0 form; main integrals run over [(α−g)/θ, d]).
`quadWindow_pos_eps` / `quadWindow_neg_eps`: g chosen via quadOuter_budget_final (same g for both half-line terms); outer integral = two Airy integrals up to 2ε/K². Conditions: K|θ| ≥ 4√β, 64K^(2j+6) ≤ ε²K√β|θ|.

### 2026-12-23 status map (middle band, Lemma 5.5)
Reduction layer DONE (all green): I1 `quad_I1_eps`; I2 `quad_I2_eps`; β≥L `quadWindow_pos_eps`/`quadWindow_neg_eps` (two half-line terms through `QuadOuterLin`).
Airy-evaluation layer: `airy_saddle_total`, `airy_eval_real_saddle` (three-piece asym, takes ε-explicit parameters T,T',n,nE,δ,U1,U2), `airy_no_real_saddle_bound_cut`, `airy_dr_three_piece`, and the CubicSaddle* parameter-choice stack (`saddleTotalErr_le_closed_final`, `…Polylog`) exist.
OPEN: (1) one dispatcher `airy_interval_eval` for ∫_a^b airyPhaseTerm c η4 η3 η0 j on arbitrary [a,b] by cases on the discriminant η4²−3cη3 (<0: no real saddle → bound; =0: double root; >0: two saddles y±, each windowed, middle/outer pieces by first-derivative tails), instantiating the parameters from ε via the CubicSaddle choice lemmas; (2) matching the reduction outputs' cut points ((α−g)/θ, a, d) to those windows; (3) Lemma 5.6 tail assembly and Theorem 2.2.
`AiryIntervalEval` (new): `airy_no_saddle_any` — dispatcher case η4² < 3cη3: for any 0 ≤ a ≤ b, ‖∫_a^b airyPhaseTerm‖ ≤ 4·max(−η4/(3c), b)^j·3/(2π λ), λ=(3cη3−η4²)/(3|c|) (cases b ≤ m, a ≥ m, straddle via the cut lemma). Next: double-root and two-saddle cases.
`airy_dr_left_of_window` / `airy_dr_right_of_window` (AiryIntervalEval): double-root cases for an interval entirely left (b ≤ m−δ) / right (m+δ ≤ a) of the window; window-containing case is `airy_dr_three_piece`; remaining: window straddling an endpoint.
`airy_dr_meets_window` (AiryIntervalEval): double-root bound for ANY 0≤a≤b meeting the window [m−δ,m+δ] (clamped three-piece: left tail + trivial middle + right tail). With `airy_dr_left_of_window`/`airy_dr_right_of_window` the double-root case is complete. Next: two real saddles.
`AiryConvexSaddle` (new): `airyPhaseTerm_neg_conj`, `airy_integral_neg_conj` — negating (c,η4,η3,η0) conjugates the Airy integral; reduces the convex root (3cy0+η4 = +s>0) to the concave-root evaluator `airy_eval_real_saddle`. Next: the convex-saddle evaluator itself and the two-saddle dispatcher.
`airy_eval_convex_saddle` (AiryConvexSaddle): evaluator at the convex root (3cy0+η4 = s>0) as the conjugate of `airy_eval_real_saddle` for (−c,−η4,−η3,−η0); same ε-explicit parameter hypotheses.
`AiryTwoRootStretch`: with η4=-(3c(r1+r2)/2), η3=3c r1 r2, van der Corput stretch bounds: `airy_stretch_left/right` (2b^j K), `airy_stretch_mid` (4b^j K, cut at inflection), K=3/(2π·3|c|d²), d = distance to roots. Next: window+stretch assembly (concave/convex by sign of c).
`airy_two_saddle_assemble` (AiryTwoRootStretch): ‖∫_A^B − (E1+E2)‖ ≤ ε1+ε2+2(r1−U1)^jK+4(r2−V1)^jK+2B^jK given two window evaluations (any of concave/convex evaluators) and radii ≥ d.
`airy_two_saddle_eval_pos/neg` (AiryTwoRootStretch): full two-saddle evaluation on [A,B] (c>0: r1 concave/r2 convex; c<0 reversed); main terms are defs `airyConcaveMain`/`airyConvexMain`.
`airy_one_window_left/right` (AiryTwoRootStretch): interval containing exactly one window (other root's window not reached): ‖∫_A^B − E‖ ≤ ε + stretch terms. With the two-window assemble and the pure stretch lemmas this covers every interval that either fully contains or is disjoint from each window; intervals cutting a window mid-way still need the trivial window bound.
### 2026-12-23 two-root configuration map (AiryTwoRootStretch)
Roots r1<r2 of φ', windows [r_i−U_i, r_i+U_i'] with all radii ≥ d. Interval [A,B]⊂[0,∞) cases covered:
left of both (`airy_stretch_left`), right of both (`airy_stretch_right`), strictly between (`airy_stretch_mid`), contains window 1 only (`airy_one_window_left`), window 2 only (`airy_one_window_right`), both (`airy_two_saddle_assemble`, concrete evaluators `airy_two_saddle_eval_pos/neg`). Not covered: an endpoint inside a window (partial Fresnel piece; only the trivial bound ≤ (window width)·B^j applies). To finish: (i) show Lemma 5.5's cut points (α−g)/θ, a, d never fall inside a window (or accept the trivial bound), (ii) supply the regime hypotheses for `saddleTotalErr_le_closed_final`: with L = πβ (β = s, K = δ) the conditions reduce to πβ ≳ log(1/ε)·n log n, |c|δ ≤ s/3, πsδ ≳ log(1/ε), plus n,nE from `exists_trunc_order`.
`AiryAsymSaddle`: `airy_eval_real_saddle_asym` — real-saddle evaluator with independent saddle radii δ1 (left) and δ2 (right) and outer reaches U1,U2; endpoints may sit at distance δ_i ≥ Gaussian width from the saddle (answers the "endpoint near window" gap, except for distances below the Gaussian width 1/√(8πs)). Extra hypotheses 5|c|δ_i ≤ s. Next: convex twin by conjugation, and the asym versions of the two-root assembly.
`airy_eval_convex_saddle_asym` (AiryAsymSaddle): convex twin with asymmetric radii. The two-root assembly lemmas need no change: the asym evaluators plug in as the window hypotheses h1/h2 (window = [r−U1, r+U2], stretch distance d ≤ min δ).
`SaddleRegime.saddleTotalErr_le_regime`: closed_final at the maximal cutoff L=πβ (T=1); one regime condition on πβ replaces the L-bookkeeping (hA: log(R^{i+1}/(ε/6)) ≤ πβ, hC ≤ 2πβ, hD/hE/hG on K,β). Use with T=T2=1, T=T2=1/√(8πs) in airy_eval_real_saddle(_asym) (side conditions hz,hQ,hTR still to verify).
`AiryRegimeEval`: `SaddleRegimeOK j c β K R ε n nE` (all regime conditions of saddleTotalErr_le_regime for i ≤ j), `.err`, and `airy_eval_real_saddle_regime` (airy_eval_real_saddle with T=T2=1, T'=T2'=1/√(8πs); hypotheses: regime for c and −c at per-i budget ε', (Σ|C(j,i)y0^{j−i}|)·2ε' ≤ ε/2, δ ≥ 1, 2π|c| ≤ 1). Convex/asym twins mechanical.
