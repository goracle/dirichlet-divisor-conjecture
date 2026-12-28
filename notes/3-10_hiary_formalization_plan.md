# 3/10 roadmap: formalizing the Hiary low/middle evaluators

**Status (2026-12-16).** The Lean development currently formalizes the low/middle Taylor blocks, coefficient-mass bounds, precision/error ledgers, paper-form accuracy interfaces, and the exact ceil/floor real-coefficient recombination adapter. It does **not** implement either numerical evaluator. This note records an audit of the actual algorithms in Hiary's papers and a plan for replacing the oracle hypotheses by verified executable evaluators.

Primary references:

- G. A. Hiary, *A nearly-optimal method to compute the truncated theta function, its derivatives, and integrals*, arXiv:0711.5002, especially Theorem 1.1 and Sections 2–4.
- G. A. Hiary, *Fast methods to compute the Riemann zeta function*, arXiv:0711.5005, especially Theorems 2.1–2.2 and Section 4.4.

The current contracts and dictionary from the repo's sums to the paper's sums are in 3-10_low_mid_evaluator_contract.md. This note concerns the implementation and its bit-time proof.

## 1. What the present Lean contracts already do

MomentOracle, LowModeMomentBlock, CubicShellMomentBlock, CubicHalfRecombine, OracleContract, and LowMidEvaluatorBridge already establish the formal side of the following reduction:

- each low or middle Taylor block is an explicit linear combination of normalized polynomially weighted quadratic/cubic exponential moments;
- the number of required moments is polylogarithmic in N;
- the sum of absolute Taylor coefficients has an explicit bound;
- an evaluator meeting the paper-form accuracy hypothesis transfers to the final block with the required weighted error;
- the integer-key periodic reductions, endpoint subtraction, real-coefficient shift/recombination, and negative-cubic-key conjugation are handled in Lean;
- the low band is the q₃ = 0 specialization of the same cubic evaluator contract. A separate quadratic implementation is not logically required if the cubic implementation handles that degenerate case.

Consequently, the remaining gap is not another Taylor identity. It is a constructive evaluator, its certified numerical arithmetic, and a bit-operation/TM2 cost theorem.

## 2. Quadratic evaluator: actual algorithmic ingredients

The quadratic theorem is Theorem 1.1 of arXiv:0711.5002 (also Theorem 2.1 of arXiv:0711.5005). In the paper's notation it evaluates
\[
F(K,j;a,b)=K^{-j}\sum_{k=0}^{K} k^j e^{2\pi i(ak+bk^2)}
\]
to prescribed absolute accuracy using a number of arithmetic operations polynomial in
\[
\nu=(j+1)\log(K/\epsilon),
\]
with no global precomputation. The paper states that the operation operands have polynomially bounded bit length; the routine is intended to be polylogarithmic in K and inverse precision when j and log(1/epsilon) are polylogarithmic.

A Lean implementation would need to formalize, in the exact branches and parameter ranges used by the proof:

1. Periodic normalization, symmetry/conjugation, and the small/large quadratic-coefficient cases.
2. The Poisson / van-der-Corput transformation which replaces a quadratic sum by a shorter transformed sum plus finitely many saddle and non-saddle integrals.
3. The saddle-point extraction: contour deformation, the complete Gaussian contribution, and bounds for the truncated contour tails.
4. The remainder integrals: contour shifts to regions of exponential decay, Taylor expansion of the smooth factor, closed-form or certified interval evaluation of the resulting integrals, and a total error estimate.
5. The small-curvature / no-shortening branch, including the Euler–Maclaurin approximation.
6. The weighted moment parameter j, including derivative/binomial recurrences and the precision propagation through the recursive calls.
7. A termination measure and a recurrence for operation count, precision, and intermediate bit lengths.

The most substantial imported analysis is not the final complexity recurrence; it is proving the transformation identities and uniform integral remainder bounds. The existing repo has Gevrey, Fourier, Taylor, and complex-analysis infrastructure, but these are not a ready-made formalization of Hiary's saddle transform.

## 3. Cubic evaluator: what makes it substantially larger

The cubic theorem is Theorem 2.2 of arXiv:0711.5005. It evaluates
\[
H(K,j;a,b,c)=K^{-j}\sum_{k=0}^{K}
 k^j e^{2\pi i(ak+bk^2+ck^3)}
\]
under the paper's range restriction on c. Query cost is polynomial in the precision parameter, but the theorem also charges a precomputation of order
\[
\operatorname{poly}(\nu)\,K^{4\mu}
\]
and corresponding storage. The low quadratic theorem has no analogous precomputation.

The cubic construction has two phases.

**Phase I: shorten the cubic sum.** It uses a cubic van-der-Corput transformation, saddle-point analysis, and a Taylor expansion of the transformed phase. The transformed phase is not simply cubic: the saddle location introduces square-root expressions. One iterates until a stopping threshold, then uses an Euler–Maclaurin/integral representation. This stage needs uniform derivative and remainder bounds and a decreasing length/parameter invariant.

**Phase II: evaluate the resulting integral of quadratic sums.** The quadratic evaluator is applied inside an integral, with a controlled sequence of transformations. Saddle extraction then creates a family of higher-degree polynomial exponential sums. The degree is bounded in terms of the logarithmic number of transformation levels. Dyadic subdivision reduces the remaining lengths to powers of two.

**Universal precomputation.** Section 4.4 constructs a table for a whole admissible family of auxiliary polynomial sums. Its parameters are discretized on a multidimensional grid; Taylor/Cauchy bounds control interpolation between grid points, and FFT machinery builds the table. The table is not meant to be rebuilt for every individual input triple (a,b,c). It is shared across the admissible coefficient family for fixed scale/precision parameters. Thus the repo's per-dyadic-shell strategy is compatible with the paper's architecture, subject to proving the exact uniform parameter ranges and table reuse in Lean.

The key formal components are therefore:

1. A finite family of higher-degree phase types and a recursive transformation on their coefficient vectors.
2. Exact algebra for phase recentering, scaling, and dyadic splitting.
3. Uniform derivative bounds for the parameterized saddle integrals.
4. The finite multidimensional interpolation grid, Taylor remainder bounds, and table lookup correctness.
5. A verified FFT (or an equivalent exact/interval-arithmetic construction) with its error and operation count.
6. A global precomputation/query cost recurrence, including storage and bit lengths.

This is a separate algorithmic development, not a small extension of CubicHalfRecombine. That module closes the repo's block recombination problem; it does not implement the cubic evaluator's internal saddle/precomputation machinery.

## 4. The shell-dependent precomputation budget for this application

The potentially fatal-looking K^(4μ) term can be matched to the actual cubic coefficient range rather than pessimistically fixing μ=1 on every shell.

For a dyadic column shell X≤a<2X, the current parameter balance gives
\[
R=N^{7/30},\quad H=N^{1/15},\quad X_0=N^{3/10},\quad
Y=N^{11/30},\quad K_X\asymp X/R,
\]
and the rounded cubic coefficient has a shellwise bound of the shape
\[
|q_3|\le Q_X,\qquad Q_X\ll \frac{HN}{XR^3}.
\]
At the bottom shell X=X₀, this gives Q_X≪H=N^(1/15); at the top X=Y, it is O(1). Across dyadic shells, Q_X decreases geometrically.

For a parent block of length K_X split into its two halves, write K_h≈K_X/2 for the actual Hiary query length and q₃,h=q₃(K_h/K_X)^3 for the rescaled cubic key. The normalized cubic coefficient is c=q₃/K_X³=q₃,h/K_h³. The paper's cubic range is therefore |q₃,h|≤K_h^μ_X, since c≤K_h^(μ_X−3). The half-block coefficient remains within a constant factor of the shell bound HN/(XR³), and K_h≈X/R. Choose a shell-specific μ_X∈[0,1] with
\[
K_X^{\mu_X}\ge \max(1,Q_X).
\]
Then the leading precomputation factor for each half-block satisfies
\[
K_X^{4\mu_X}\le O(\max(1,Q_X)^4).
\]
Since Q_X decreases geometrically from H to O(1), the sum over dyadic shells is controlled by the bottom-shell scale
\[
H^4=N^{4/15}<N^{3/10}.
\]
The constant rescaling from the parent to a half-block changes only the multiplicative constant in Q_X, not its exponent. The remaining factors are polylogarithmic provided the paper's precision parameter and degree bounds are instantiated with the repo's j,D=O(log N) and log(1/epsilon)=O(log N) budgets.

**Status of this argument:** this resolves the conceptual per-query-versus-per-shell issue in the paper's architecture. The Lean proof still needs an exact shellwise integer bound Q_X, a lawful choice of μ_X (including the Q_X≤1 case), the theorem's exact table parameter dependence, and the dyadic geometric sum with all constants. In particular, do not claim the precomputation ledger is closed until those details are formalized.

## 5. Certified bit arithmetic and the “three axioms” goal

A paper-level arithmetic-operation bound is not yet a deterministic bit-machine theorem. We need a concrete numeric representation and a proof that every operation in the evaluator can be carried out with controlled error and bit cost.

A practical formalization strategy is:

- represent real and complex quantities by rational intervals or fixed-point dyadic intervals;
- prove rounding lemmas for addition, multiplication, division on separated denominators, and absolute-value/norm bounds;
- implement exp, log, square root, and the required trigonometric/Gaussian functions by explicit rational series/range reduction with certified truncation errors;
- reuse Tau Ceti `main`'s radix-two Fourier-matrix factorization (`TauCeti.Analysis.Fourier.ZMod.RadixTwo`, Cooley–Tukey/Sande–Tukey with bit reversal) as the algebraic FFT skeleton after a controlled move from Lean `v4.37.0-rc1` to `v4.37.0`; then specialize it to the Hiary table layout and implement the numerical butterflies/twiddles over certified root-of-unity or interval representations, tracking accumulated error and bit growth;
- show that all operands have O(ν^C) bits and that each primitive operation has polynomial bit cost. Schoolbook integer arithmetic suffices for the asymptotic N^(o(1))/polylog claims; fast multiplication is not needed merely to retain the exponent;
- compile the resulting finite arithmetic program into a fixed TM2 table and prove its transition count.

The proof should separate mathematical correctness from executable cost. Classical complex analysis may be used to prove a rational interval enclosure is valid, but the returned approximation itself must be computed by the explicit finite rational program. A noncomputable existence choice cannot serve as the evaluator implementation.

A completed local proof can aim to depend only on Lean's standard three axioms (propext, Classical.choice, Quot.sound), but that requires eliminating the paper-form evaluator hypotheses from LowMidEvaluatorBridge and supplying the evaluator programs and time theorems. The current HighBandMinFacMachine is also an abstract parameter: the separate subexponential Nat.minFac formalization must be imported/ported into this project (or made a pinned compatible dependency) to produce the machine object and its time theorem locally. A structure that assumes such a machine is not, by itself, a proof that the machine exists.

The external minimum-factor project reports a Lean-checked one-call Nat.minFac theorem, not a full factorization machine. It can potentially be reused, but the present repo pins Mathlib 4.37.0-rc1 while that project advertises a Mathlib/Lean 4.35.0 toolchain. Integration therefore requires version reconciliation or a controlled port, followed by checking the imported proof's axiom list in the combined project.

## 6. Scope estimate and recommended order

These are planning estimates, not measured counts. They assume a specialized implementation for the exact rational coefficient families, moment degrees, precision budgets, and shell ranges used here, rather than a general-purpose formalization of every theorem in both papers.

| Component | Rough additional Lean source |
|---|---:|
| Rational interval/fixed-point complex arithmetic, certified transcendental approximations, operation-cost lemmas | 8k–15k lines |
| Specialized quadratic evaluator, transformation proofs, saddle/remainder integrals, Euler–Maclaurin branch, recursive cost | 8k–15k lines |
| Cubic Phase I/II, higher-degree coefficient recursion, universal table/interpolation, certified numerical FFT specialization and precomputation proof (reusing Tau Ceti's main-branch matrix factorization) | 20k–40k lines |
| TM2 compilation, bit-time interface, evaluator integration and final low/middle ledgers | 5k–10k lines |
| **Total new evaluator and integration code** | **41k–80k lines** |

Potentially add another substantial port/integration cost for the existing roughly 36k-line Nat.minFac formalization if it cannot be consumed as a compatible Lake dependency. The repeated-call wrapper itself is additional to the evaluator estimate; HighBandMinFacLift is only the first structural piece.

**Feasibility assessment:** yes, it is mathematically and technically doable in principle, and the exact rational/shell specialization makes it much more plausible than formalizing both papers in full generality. It is nevertheless a major second formalization project, not a short final patch. The quadratic evaluator is the sensible first milestone: it closes the low band and supplies a major subroutine for the cubic evaluator. The cubic universal precomputation should then be tackled as its own project; the radix-two Fourier-matrix factorization can be reused from Tau Ceti after the toolchain upgrade, but the certified numerical FFT and its cost/error proof remain evaluator work. In parallel, the high-band TM2 wrapper and the local integration of the minFac proof can proceed independently.

**Proof-completion checklist:**

1. No PaperQuadAccuracy or PaperCubicAccuracy assumptions remain in the final theorem.
2. Each evaluator is an explicit deterministic finite program over rational/interval data.
3. The program's approximation error and bit-operation count are proved.
4. The evaluator is compiled to a finite-alphabet TM2 machine with a proved time bound.
5. The minFac machine existence/subexponential theorem is available inside this Lean project.
6. The repeated-minFac wrapper is one fixed TM2 machine, not merely a trace of separate runs.
7. The final 3/10 decomposition and total error/runtime theorem are assembled.
8. #print axioms on the final theorem reports only propext, Classical.choice, and Quot.sound.


## 7. Tau Ceti-main reuse plan

**Assumed dependency plan (audited 2026-12-16):** upgrade this project from
Lean `v4.37.0-rc1` to `leanprover/lean4:v4.37.0`, pin
`TauCetiProject/TauCeti` at commit
`5eceea9073037a033fd61c84f586d182422eb7f2`, and align Mathlib to
`b19a33db3379b26e9dd8e640ee93c4f0548fca0a`. The current project has not
yet been upgraded; this is the assumed route for implementing Hiary.

In addition to the compatible-tag Gaussian/Poisson, nonstationary-phase,
imaginary-Taylor and Euler–Maclaurin foundations, the selected main
snapshot contains:

- `TauCeti.Analysis.Fourier.StationaryPhase.*`: holomorphic stationary
  phase, a quadratic Gaussian integral model, and nonstationary decay away
  from critical points. These should be matched against Hiary's saddle and
  remainder integrals rather than reproved wholesale.
- `TauCeti.Numerics.Interval.Expression`,
  `TauCeti.Numerics.Interval.OutwardRounding`, and
  `TauCeti.Numerics.Interval.RoundedEnclosure`: semantic interval
  evaluation, floating-point outward-rounding theory, and an inclusion
  theorem for rounded enclosures.
- `TauCeti.Analysis.Fourier.ZMod.RadixTwo` and its bit-reversal
  dependencies: proved Cooley–Tukey/Sande–Tukey radix-two Fourier-matrix
  factorizations with butterfly and twiddle matrices.

These are significant reusable foundations and should reduce the
greenfield formalization burden. They do **not** finish the Hiary evaluator:
the project still needs Hiary's exact discrete finite-sum transformations,
uniform estimates in its particular parameter ranges, cubic universal
table/interpolation bounds, concrete transcendental and twiddle enclosures,
accumulated numerical error, deterministic digit-level bit costs, and
TM2 compilation. The interval enclosure/rounding theorems are soundness
mathematics; they are not automatically a concrete program with a proved
runtime.

The old 41k–80k line estimate above is therefore a greenfield upper-scope
planning estimate, not a forecast after reuse. Do not replace it with a
new line estimate until the selected Tau Ceti APIs compile in this project
and the Hiary normalizations/hypotheses have been matched. See
`notes/3-10_tauceti_reuse_audit.md` for the module-by-module audit.


## 8. Work packages for the cubic (middle-band) evaluator (2026-12-17, Claude; low/mid assignment)

**Provenance caveat.** Section 8.1 below is a *paraphrase of a tool-generated summary* of
arXiv 0711.5005 §§2, 4, 5 (Theorem 2.2, Phase I/II, §4.4, Lemmas 5.1-5.6). It has not been checked
against the proofs line by line. Every work package must begin by reading the actual lemma
statements and proofs; do not treat the structure below as verified.

### 8.1 Shape of Hiary's cubic algorithm (as summarized)

* **Phase I (§4.1).** Write the cubic sum as an integral over `x` of the quadratic sum
  `F(K; a0 - x, b0)` against a cubic sum `Q(K, j; x, c0)` with tiny `c0`. The `x`-range is split in
  three; the outer two pieces have no saddle point and reduce to quadratic sums. Then iterate
  *even/odd splitting* of the cubic sum: length `N_m = K/2^m`, cubic coefficient `c_m = 8^m c_0`,
  scale `alpha_{0,m} = 2^{-m}`, at most `log2 K` steps, stopping when `c_m N_m^2 ~ 1/Lambda`
  (`Lambda = 50^4 nu^6`) or `N_m < Lambda`. Output: a double integral with parameters in the
  box (4.9). Each Euler-Maclaurin step costs `O(eps/K^2)`.
* **Phase II (§4.2-4.3).** Apply the *quadratic* algorithm inside the integral: normalize `b` into
  `[0,1/4]` by periodicity; each application halves the sum length and at least doubles `alpha`;
  at most `log2 K` rounds; stopping conditions (C1) alpha too small (main case), (C2) length too
  small, (C3) b too small. Then dyadic splitting (bulk plus two tails of length ~`Lambda^2`),
  extension of the `x`-range to infinity, a Gaussian integral and one saddle point per term.
  Output: `O(nu)` sums `sum k^l e(beta_1 k + ... + beta_S k^S)` with degree
  `S <= 3 + log N / log M`, `M = 2^n` dyadic.
* **Analytic lemmas (§5).** 5.1 Euler-Maclaurin for `y^j e(c y^3 + x y)/K^j`; 5.2 derivative bounds
  for that `f` (with `M = ceil(8 log(K/eps))` correction terms); 5.3 `x`-integrals of the Bernoulli
  boundary terms against `F` reduce to quadratic sums; 5.4 double integral with cubic phase in `y`
  and linear phase in `x` against `F`, via Cauchy contour deformation; 5.5 double integral with a
  cubic phase in `y` and a Gaussian `e(-beta x^2)` in `x`, split by size of `beta`, reduced to
  **Airy-type integrals**; 5.6 sums of quadratic-phase exponentials times a Lemma-5.4 integral.
* **Table (§4.4).** The tabulated object is `W(M, l, S; beta_1, beta_2, beta_3, tau, rho, gamma)`
  (higher coefficients `beta_4..beta_S` are parametrized by `tau, rho, gamma`), on a **six-variable
  grid** with spacings `1/(16 pi M)`, `1/(16 pi M^2)`, `1/(16 pi M^3)` for `beta_1..beta_3` and
  `1/(16 pi M^2)`, `1/(16 pi N M)`, `M/(16 pi N)` for `tau, rho, gamma`; at most
  `(32 pi)^9 N^3 M` grid points, filled by FFT for each `(l, S, M)`; values between grid points by a
  six-variable Taylor expansion whose derivatives come from Cauchy estimates and `O(Lambda^3)`
  recursions. Using `N <= Lambda K^mu` the total is `O(Lambda^5 K^{4 mu})`.

### 8.2 Work packages (dependency order)

| WP | Content | Kind | Tau Ceti / repo reuse | Size |
|---|---|---|---|---|
| C0 | Contracts, half-block recombination, paper-form bridges | done | `CubicHalfRecombine`, `LowMidEvaluatorBridge` | - |
| C1 | R3 ledger: shellwise `Q_X`, lawful `mu_X`, dyadic sum `<= J + 18 N^{4/15}` | arithmetic | `CubicTableBudget.lean` (awaiting build) | done |
| C2 (`CubicParitySplit.lean`, built green) | Phase I discrete skeleton: even/odd split identity for `sum k^j e(a k + b k^2 + c k^3)`, coefficient maps (`c -> 8c`, length halving), iteration count `<= log2 K`, stopping-rule bookkeeping | exact algebra | none needed; `thetaSum_add_half_int` pattern | small |
| C3 (part 1: `CubicEulerMaclaurin.lean`, built green; parts 2-3 `CubicDerivativeBound.lean`, `CubicEMRemainder.lean` built green; part 4 `CubicEMSize.lean` (remainder < eps for M >= 8 log(K/eps)) awaiting build; C3 core done except Lemma 5.1-style Bernoulli range reindexing; proves the bound with base 2pi(|x|+3|c|K^2)+(2m+j)/K: EM identity + remainder norm lemma; part 2, the derivative bound `(6 pi c K^2 + 3 pi/2 + (2m+j)/K)^m` via the recursion `P_{m+1} = 2 pi i (x+3c y^2) P_m + P_m'`, is open; source of the bound is a tool-generated summary of Hiary, unverified) | Lemmas 5.1-5.2: Euler-Maclaurin for the cubic phase with derivative bounds | analytic | `TauCeti.Analysis.Asymptotics.Sum.EulerMaclaurin`, `ImaginaryTaylor` | medium |
| C4 (`CubicDecouple.lean`, exact identity (3.16) via orthogonality, awaiting build; the I1/I2/I3 split and S3 Euler-Maclaurin step (4.4) remain) | Phase I decoupling identity (cubic sum as `x`-integral of quadratic sums) and the three-way `x`-split | analytic (Fourier) | Tau Ceti Gaussian Fourier / Poisson; `thetaEval` for `F` | medium |
| C5 | Lemmas 5.3, 5.6: boundary-term integrals and `k`-sums reduce to weighted quadratic sums | reduction | `QuadraticPrefixMoment` (weighted moments), Mordell evaluator | medium |
| C6 | Lemmas 5.4-5.5: contour-deformation double integrals; Airy-type integrals with certified error | analytic + numeric | `StationaryPhase.*`, `NonstationaryPhase`; **no Airy function in Tau Ceti** | heavy |
| C7 | Phase II saddle extraction, higher-degree sums `S <= 3 + log N / log M` | analytic | `StationaryPhase.LeadingTerm`, `QuadraticIntegral` | heavy |
| C8 | §4.4 six-variable table: FFT fill, Cauchy-derivative bounds, six-variable Taylor interpolation, cost `O(Lambda^5 K^{4 mu})` | numeric + cost | `ZMod.RadixTwo`, `BitReversal`; C1 | heavy |
| C9 | Certified arithmetic and bit cost for all of the above | numeric | `FixedPointArith`, `FixedPointHorner`, `Numerics.Interval.*` | heavy |

Recommended order: C2, then C3 (both are self-contained and low-risk), then read §4.1-4.3 and the
proofs of 5.3-5.6 closely before committing to C4-C7; C6 (Airy) and C8 are the two places where a
formalization-friendly *replacement* of Hiary's step (an exact identity, as Kuznetsov's Mordell
kernel was for the quadratic case) should be sought before paying the greenfield cost.

### 8.3 Remark: the bottom shells admit a plain table (back-of-envelope)

For the bottom shells the cubic key triple `(q1 mod K, q2 mod K^2, q3)` ranges over only
`K^3 Q_X` values (`Q_X <= 2 N^{11/30}/X`), and for fixed `(q2, q3, m)` the vector over `q1` is a
length-`K` DFT. So a full moment table costs `K^3 Q_X (log K) D`, which is `<= N^{3/10}` only while
`K^2 N^{2/15} <~ N^{3/10}`, i.e. `K <~ N^{1/12}`, `X <~ N^{19/60}`. This is the first `1/60` of the
shell range `[N^{18/60}, N^{22/60}]`. It does **not** remove the need for Hiary on the remaining
shells; it is recorded only as a sanity bound on what a table-only evaluator can reach.

### 8.4 Status of R3 in Lean (2026-12-17)

`FrequencyLocalized/CubicTableBudget.lean` (awaiting first build) proves: the shellwise bound
`h N K^3/B^4 <= 2 N^{11/30}/X` (`cubic_Q3_shell_le`); existence of `mu in [0,1]` with
`Q <= K^mu` and `K^{4 mu} = (max 1 Q)^4` (`cubic_shell_mu_exists`, `cubic_shell_mu_budget`); the
dyadic sum `sum_{j<J} (max 1 (2 N^{11/30}/X_j))^4 <= J + 18 N^{4/15}` (`cubic_table_budget_sum_le`);
and `P (J + 18 N^{4/15}) <= N^{3/10}` when `19 P <= N^{1/30}`, `J <= N^{4/15}`
(`cubic_table_budget_balanced`). This closes the *shell bookkeeping* of R3 relative to a table-cost
model `P K^{4 mu}`; the table-cost theorem itself (WP C8) is open.


## 9. Status after C3/C4 (2026-12-17)

Built green: C3 (`CubicEulerMaclaurin`, `CubicDerivativeBound`, `CubicEMRemainder`, `CubicEMSize`),
C4 exact part (`CubicDecouple`: identity (3.16) by character orthogonality) and `CubicSumEM`
(pointwise EM approximation of `K^{-j} sum k^j e(xk+ck^3)` to error < eps).

What the remaining S3/S1 step (4.4) actually is in Hiary (tool-generated summary, unverified):
the Bernoulli boundary terms are handled by Lemma 5.3 *algorithmically* (integrals
`int_w^z x^l e(K_1 x) F dx` and `int_w^z x^l F dx`, reduced to quadratic exponential sums via an
explicit antiderivative (5.12) for the far part and unit-subinterval Taylor expansion (5.11) for the
near part, then Theorem 2.1 of [Hi], the quadratic algorithm). Lemma 5.4 (main double integral)
uses contour shifts in y and Airy-type integrals (5.27) plus saddle points (4.3). So C4-remainder,
C5, C6, C7 all lean on the quadratic-sum algorithm of [Hi] and on Airy/saddle machinery, none of
which exists in Lean or Tau Ceti. Pure identities are exhausted; next steps are cost/accuracy
theorems, not algebra.

Open design decision (for Claire): either (a) follow Hiary literally (needs formalized quadratic
algorithm Thm 2.1 of [Hi] + Airy/saddle), or (b) look for a Kuznetsov/Mordell-style exact
replacement for the cubic step as was done for the quadratic/theta case in the low band.

### 9.1 Option (b) check: exact Mordell-type replacement for the cubic step

Search result (2026-12-17): no exact transformation analogous to Kuznetsov/Mordell exists for
`sum e(alpha n + beta n^2 + mu n^3)`.  Hiary's later paper "Asymptotics and formulas for cubic
exponential sums" (arXiv 1707.03448, Proc. Steklov 299, 2017) gives transformation formulas of
the form H_N = sum_l D_l(a,b,q) int_0^N e(eps t + eta t^2 + mu t^3 - l t/(2q)) dt + O(sqrt(q) log 2q),
i.e. with an `O(sqrt q log q)` error term and Gauss-sum arithmetic factors D_l, so they are
asymptotic, not exact, and still need Airy-type integral evaluation.  Conclusion: option (b) is
not available; the cubic step cannot be made algebraic the way the quadratic/theta case was.
Remaining choices: (a) literal Hiary (Thm 2.1 of [Hi] + Airy/saddle) or put effort into the
low-band cost model (certified arithmetic, R5) which has no such obstruction.

## 9.2 C4 remainder, x-split and integrated EM (2026-12-18; awaiting first build)

New module `FrequencyLocalized/CubicXSplit.lean` (added to `FrequencyLocalized.lean`):
`cubic_decouple_split` (exact `I1 + I2 + I3` split of the decoupled integrand over
`[-1/2,-1/4]`, `[-1/4,1/4]`, `[1/4,1/2]`), `quadSumF_norm_le` (`‖F‖ <= n`),
`cubic_integral_EM_error` (on `[u,v]` with `|u|,|v| <= 3/4`, the `F`-weighted integral of
`K^{-j} Q - cubicEMMain` is `<= (K+1) eps |v-u|`; needs no integrability), and
`cubic_integral_EM_split` (same as a comparison of two integrals; integrability of
`F * cubicEMMain` is an explicit hypothesis `hEMint`).

Not done, and the real content of C5: the integrals of the Bernoulli boundary terms against `F`
(Hiary Lemma 5.3), which must also discharge `hEMint`. Applying the integrated EM step to
`I1`, `I3` needs `eps' = eps/(K+1)`, which only changes `M >= 8 log(K/eps')` by `O(log K)`.


## 9.3 C5 status (2026-12-19)

Built green: `CubicBoundaryIntegral` (exact weighted quadratic-sum form of `int F x^l e(tx)`),
`CubicWeightPoly`/`CubicWeightedPhaseRecursion`/`CubicPolyPowCoeff`/`CubicPolePowEval` (pole-power
sums evaluated by `lowMomentEval`), `CubicFarPart` (closed form (5.12) as pole sums), `CubicFarEval`
(far evaluator with explicit budget `poleBound`), `CubicEMMainContinuous` (discharges `hEMint`),
`CubicZeroFreq` (zero-frequency moment as `t = -1` far integral), `CubicNearTaylor` (Taylor error for
the near part (5.11) and its expansion into centred moments).

Awaiting first build: `CubicMomentExpand` (binomial expansion of centred moments into plain
`x`-power moments) and `CubicZeroFreqEval` (zero-frequency moment evaluator with the same budget as
the far evaluator).

Added (awaiting build): `CubicIntervalAssembly` (partition of `[w,z]` into near pieces, far piece from
distances; built green), `CubicParamChoice` (far budget eventually small, common `(K,D,e)` for a family,
`near_partition_accuracy` with Taylor degree 1), `CubicLemma53` (accuracy-only Lemma 5.3 in the far and
near regimes). Cost bounds and the `nu`, `Lambda` ranges of the paper are not formalized.

Still missing for Lemma 5.3 (beyond the above): the combined near+far theorem (split `[w,z]` into subintervals,
choose `D` from the Taylor error, sum the error budgets) and a pole-distance coefficient bound
(`hk`, `hW` hypotheses in terms of the distance of `t` to `{0..s-1}`). Lemmas 5.4-5.6, the six-variable
FFT table and the global assembly are not started.

Separately (TM2 wrapper): `HighBandBinaryQuotientTM2RestartIteration` (round-to-round reset
invariant, built green) and `HighBandBinaryQuotientTM2Halting` (the repeated minFac wrapper halts on
every positive input, built green). Not yet proved: the final factor-accumulator contents and a step
count.

## 9.4 Lemmas 5.4-5.6 scoping (2026-12-19; paraphrased from arXiv 0711.5005 §5)

Lemma 5.3 accuracy is done (`CubicLemma53`); cost bounds and the `nu`, `Lambda` ranges remain unformalized.

- **Lemma 5.4** (`|x| >= 1/4` part): double integral over `y in [0,K1]`, `x in [w,z]` of
  `y^j e(c y^3 - x y) F(K; a + alpha x, b)`, `|c K1^2| < 1/48`. Proof: Cauchy shift of the `y`-contour to a
  ray at angle `-pi/6` plus a vertical segment at `y = K1`; the ray part decays like `e^{-y/6}`; truncate,
  split into unit pieces, Taylor-expand to polynomials; the remaining `x`-integrals are of the
  quadratic-sum type already handled by the C5 far/near evaluators.
- **Lemma 5.5**: double integral with inner `x in [0,w]` carrying `e((alpha - theta y) x - beta x^2)`; two
  cases (`beta` small: Taylor in `x`, Airy-type pieces; `beta` large: stationary point `(alpha - theta y)/(2 beta)`,
  rotate the `x`-contour by `pi/4`, Gaussian in closed form). Needs Airy-type integral evaluators.
- **Lemma 5.6**: tail `x in (1/4, infinity)` (or mirror), summed against `e(a k + b k^2)`; same `y`-contour shift,
  then `x`-contour rotated to `+-pi/4`, incomplete-Gamma pieces, Fresnel factor, reduce to `O(nu)` quadratic sums.

Suggested order: (1) exact Cauchy contour-shift lemma for `y -> y^j e(c y^3 - x y)` on the triangle
`0, K1, ray`; (2) decay/truncation bound for the ray; (3) polynomial (Taylor) reduction to quadratic sums.
Airy-type evaluators and the rotated Gaussian are the main new analysis (no Airy function in Tau Ceti).

## 9.5 Status of Lemmas 5.4-5.6 building blocks (2026-12-20; Lean modules, owner builds)

- **Lemma 5.4: done end-to-end** (`CubicContourShift`, `cubic_lemma54_final`): ray at `-pi/6`, truncation,
  Taylor, exponential moments, vertical closing segment; the final bound has truncation + Taylor +
  `R^{j+1}` + the finite moment sum `sum_{m<n} (2 pi |c|)^m/m! (2/(pi x))^{j+3m+1} (j+3m)!`.
- **Lemma 5.5 (x-integral of `e(alpha x - beta x^2)` over `[0,w]`)**:
  - large `beta`: `GaussianContourShift` (`quad_integral_le`, rotation by `-pi/4`, completing the square,
    vertical segment at `K = R sqrt2/2`); `QuadAssemble.quad_zero_le` restates it with endpoint `a`.
  - small `beta` (`2 pi beta w^2 <= 1`): `QuadSmallBeta.quad_small_beta` (Taylor in the Gaussian factor) with
    main terms the linear-phase moments `linMom alpha p w = int_0^w x^p e(alpha x)`; `LinearPhaseMoments`
    gives the exact recursion (`linMom_zero`, `linMom_succ`) and the bound
    `|linMom alpha p w| <= 2 (p+1)! c max(w,c)^p`, `c = 1/(2 pi |alpha|)`; `quad_small_beta_explicit` is the
    fully explicit bound. These replace "Airy-type pieces" by elementary closed forms (no Airy function needed
    at this order).
- **Lemma 5.6 (first-derivative tail)**: `GaussianContourShift.quad_tail_le`, `quad_interval_le`
  (`alpha < 2 beta a` gives `|int_a^b| <= 1/(sqrt2 pi g) + 1/(2 pi g)`, `g = 2 beta a - alpha`).
- **Assembly of the x-integral** (`QuadAssemble`): `quad_split_le`, `quad_large_beta_assembled`,
  `quad_small_beta_assembled`, plus `quad_real_norm`, `quad_trivial_le` (`<= b`), `quad_neg_alpha_le`
  (no stationary point, `alpha < 0`).
- **Quadratic Fresnel / uniform-in-`alpha` bound (new source, not build-confirmed):**
  `QuadFresnel.lean` now contains `fresnel_pos_le` and `fresnel_le`, bounding the centered
  Fresnel integral on a positive or arbitrary real endpoint by `2/sqrt(beta)`. Completing the
  square gives `quad_uniform_le`:
  `|int_0^b e(alpha*x-beta*x^2) dx| <= 4/sqrt(beta)`, uniformly in `alpha` and `b >= 0`.
  The new `lemma55_uniform` then bounds the outer-`y) integral, uniformly in `alpha) and
  `theta), by `K^(j+1) * 4/sqrt(beta)`. This gives a clean absolute-value fallback for all
  `alpha), but does not exploit cancellation in `y) and may be too crude for the final parameter
  balance. The same file adds `quad_uniform_interval_le` for arbitrary finite intervals, with the
  same `4/sqrt(beta)` bound.
- **Additional endpoint regimes in `QuadAssemble` (new source, not build-confirmed):**
  `quad_far_alpha_le` handles `alpha > 2*beta*b) by reflecting `x -> b-x) and reducing to the
  already-proved negative-linear-phase regime. `quad_gauss_exponent` and
  `quad_zero_le_simple` put the Gaussian head bound into the simpler exponent
  `pi*alpha^2/(4*beta)`. Together with `lemma55_neg_alpha`, this provides source-level bounds
  at both far ends and a uniform-in-`alpha) global fallback.
- **Also added (not build-confirmed):** `QuadFresnel.lemma55_far` (`theta >= 0`, `alpha - theta*K > 2*beta*w`: the
  outer-`y` double integral is at most `K^(j+1)*(1/(sqrt2*pi*g)+1/(2*pi*g))`, `g = alpha - theta*K - 2*beta*w`)
  and `quad_tail_converges` (`int_a^n e(alpha x - beta x^2) dx` converges along `n : N` and the limit has norm
  at most `4/sqrt(beta)`; Cauchy via `quad_interval_le`). Remaining regime for the `y`-integral: the
  stationary point `(alpha - theta*y)/(2*beta)` crossing `[0,w]` as `y` varies.
  **Correction (2026-12-21, after reading the paper):** the next paragraph's "done" claim is about *bounds*. Hiary's Lemma 5.5 is an evaluation statement (compute (5.21) to `+-nu^k K^-2 eps`), proved by reducing each regime to the Airy-type integral (5.27) of section 4.3. The `Quad*` bounds are only the negligible-region tools; the regime reductions `I1/I2` (beta <= L) and `I4/I5=I6+I7` (beta >= L) are still to be formalized.
  **Update (2026-12-21 audit):** this regime is now covered by `QuadCentral.lean`
  (`lemma55_central`, `lemma55_central_auto`, `lemma55_central_simple`, 0 `sorry`): split `[0,K]` at the
  cut points `t1 <= t2` (far above the window on `[0,t1]`, far below on `[t2,K]`, uniform `4/sqrt(beta)` bound
  on the crossing slab of length `<= (2 beta w + 2 g0)/theta`), giving
  `K^j (K F + (2 beta w + 2 g0)/theta * 4/sqrt(beta))`, `F = 1/(sqrt2 pi g0) + 1/(2 pi g0)`.
  What this does NOT do: it is an absolute-value bound with no cancellation in `y`, so it is the same
  crude style as `lemma55_uniform`. Still open for the mid band: whether this crude bound meets Hiary's
  parameter balance (needs the `g0`, `beta`, `theta`, `w`, `K` ranges from `CubicParamChoice`/`CubicBalance`
  plugged in), the Lemma 5.6 tail, and the certified-arithmetic/bit-cost layer. Also present and
  not described above: `CubicSaddle*` (saddle total error), `CubicTable*` (six-variable grid, interpolation,
  query cost, FFT row), `QuadraticPrefixMoment` (weighted prefix moments from the theta evaluator).

- **Not done:** a parameter-sharp treatment of the central/stationary regime and the actual
  outer-`y) contour shift or cancellation; selection of split point `a) against Hiary's exact
  parameter ranges; the optimized `x -> infinity` Fresnel/incomplete-Gamma tail (the current
  arbitrary-interval bound is only `O(beta^{-1/2}))); the six-variable FFT table and its certified
  interpolation/error/cost proof; and the global assembly.


TM2 wrapper: the full timed public-input factorization (`InitialFactorizationTime`,
`RestartFactorizationTime`) is now user-build-confirmed as `exists final, exists steps, Nonempty (EvalsToInTime ...) /\ final.l = none`.
The newly added `ProgStackBounds` source lemma and its follow-up correction (`da388b2`) are
present but not yet build-confirmed. `HighBandBinaryQuotientTM2CleanupLengthBound.lean` packages
the five terminal/nonterminal cleanup stack estimates into
`B(w)=14w^2+29w+7`; the concrete source-to-wrapper stack identity and preservation through
dispatcher writes, output streaming, and cofactor restoration are also proved at source level.
The extension of `HighBandBinaryQuotientTM2RestartFactorRoundDispatchTime.lean` now gives
an explicit dispatcher-suffix overhead
`2L+5B(L+1)+10 = 70L^2+287L+260`, where `L=(encodeNat q).length`.
These additions are source-added but not yet build-confirmed. The clean-restart sum is now source-added in `HighBandBinaryQuotientTM2TotalTime.lean`:
under `HighBandSubexponentialBitTime M.machine.time`, the recurrence for
`highBandRepeatedMinFacCount` and the per-round quadratic estimate yield a
conditional `C*q^(2*epsilon)` real-power bound from a clean restart state.
This new module has not been build-confirmed. The initial-public-round estimate and full public-input composition are now
source-added in `HighBandBinaryQuotientTM2TotalTime.lean`:
under `HighBandSubexponentialBitTime M.machine.time`, the whole timed trace is
bounded by `C*n^(2*epsilon)`. The latest
`HighBandBinaryQuotientTM2TimedCorrectness.lean` also carries the exact
halt-list stack invariant and exposes a genuine Mathlib
`TM2OutputsInTime` witness; its output accumulator decodes to the canonical
minFac factor sequence and has product n. The final-stack lemmas,
quantitative endpoint strengthening, and this output packaging are all
source-added but not yet locally build-confirmed. The next task after the
build is to connect the minFac machine's subexponential bit-time premise to
the explicit factoring-machine assumptions in the main analytic theorem.


## 2026-12-22: middle-band six-grid table prefactor and shell budget (initial result user-build-green)

New module **FrequencyLocalized/MidHiaryTableBudget.lean** composes the existing
CubicTableSixGrid and CubicTableBudget results without modifying Claude's
Quad*, QuadI2*, or Cubic* evaluator files.

The six-dimensional grid theorem contributes the factor
\[
  105^6 \Lambda^5 K^{4\mu},
  \qquad \Lambda=50^4\nu^6.
\]
For the middle-band parameter envelope
\[
  \nu_j\le C_\nu(\log N+1)^2,
\]
the prefactor is at most
\[
  P_N=105^6\,50^{20}C_\nu^{30}(\log N+1)^{60}.
\]
The module proves an explicit logarithmic envelope
\[
  (\log N+1)^{60}\le 3601^{60}N^{1/60}
\]
and chooses an eventual threshold so that \(19P_N\le N^{1/30}\).
Combining this with the existing shell estimate
\[
  \sum_{j<J}\left(\max\left(1,\frac{2N^{11/30}}{X_j}\right)\right)^4
  \le J+18N^{4/15},
  \qquad J\le N^{4/15},
\]
gives a single theorem bounding the aggregate six-grid cardinality over
dyadic shells by \(N^{3/10}\).

**Scope:** this closes the polylogarithmic-prefactor absorption and the
shellwise *grid-cardinality* ledger conditional on the displayed
\(\nu_j\) envelope and the table-parameter hypotheses already exposed by
CubicTableSixGrid. It is not the full Hiary table implementation or a
certified storage-in-bits / FFT runtime theorem. In particular, FFT fill,
six-variable interpolation/query operation counts, and R5 certified
bit arithmetic remain open. The source and umbrella import are committed. The user subsequently
reported a green full-repository build, validating this initial
prefactor/shell-budget result. The follow-up actual-count theorem below is a
separate source addition and still needs its own local build validation.


## 2026-12-22 follow-up: sum the actual six-grid cardinalities

The user reported a full green repository build after the initial
`MidHiaryTableBudget` prefactor/shell-budget module was integrated. That
validates the original `mid_hiary_table_shell_sum_le` result.

A follow-up theorem, `mid_hiary_actual_six_grid_shell_sum_le`, has now been
added to the same module (commit `09e596f0`). Unlike the proxy theorem, it
takes the actual per-shell table dimensions `M_j,N_{t,j}), block length
`K_j), and cubic-key cap `Q_j). It assumes the three dimension relations
used by `six_grid_count_budget`,
[
 M_j^3\le N_{t,j},\qquad
 M_j\le\Lambda_jN_{t,j},\qquad
 N_{t,j}\le\Lambda_jK_j^{\mu_j},
]
and the shellwise coefficient cap
[
 0\le Q_j\le K_j,\qquad
 Q_j\le 2N^{11/30}/X_j.
]
The proof uses the existing logarithmic choice
[
 \mu_j=\log_{K_j}(\max(1,Q_j)),
 \qquad K_j^{\mu_j}=\max(1,Q_j),
]
then bounds the actual count
[
 105^6N_{t,j}^3M_j
 \le 105^6\Lambda_j^5
      \left(\max\left(1,2N^{11/30}/X_j\right)\right)^4
]
and sums it with the already established prefactor and geometric-shell
ledger. This makes the table-cardinality statement refer to the actual
six-grid counts rather than only a shellwise proxy.

**Status:** the original module is user-build-green; this follow-up
actual-count theorem is source-added but not yet validated by a local
`lake build`. It still counts grid points/storage slots, not the arithmetic
operations required to fill the grid. FFT construction, six-variable
interpolation/query operation counts, and the certified bit-cost/TM2 layer
remain open. Claude's `Quad*`, `QuadI2*`, and `Cubic*` evaluator files
were not modified.


## 2026-12-23: file-based audit of the middle band, and the table-evaluator chain (Claude)

**Audit.** The 2026-12-17 status report (mid band ~15%) is stale.  Reading the module docstrings and
headline statements of the Cubic*/Quad*/Airy*/Saddle* families (about 22.6k lines, 803 theorems, 0
`sorry`) gives, per Hiary component:

| Component | Lean | State |
|---|---|---|
| Phase I: parity split, EM, decoupling (3.16), x-split | `CubicParitySplit`, `CubicEuler*`, `CubicDecouple`, `CubicXSplit` | ~95% |
| Lemma 5.2 | `CubicDerivativeBound` | done |
| Lemma 5.3 | `CubicFarPart/FarEval`, `CubicNear*`, `CubicParamChoice`, `CubicLemma53` | accuracy done, parameters existential, no cost/range |
| Lemma 5.4 | `CubicContourShift` (`cubic_lemma54_final`) | accuracy done |
| Lemma 5.5 inner x-integral | `GaussianContourShift`, `QuadSmallBeta`, `QuadAssemble`, `QuadFresnel`, `QuadCentral` | done |
| Lemma 5.5 reduction to (5.27) | `QuadOuterAiry`, `QuadOuterPos/NegAssemble`, `QuadOuterThreePiece`, `QuadOuterSplitBudget`, `QuadOuterLin`, `quad_I1_eps`, `quad_I2_assemble` | ~80% |
| Lemma 5.5 (5.27) evaluation | `CubicSaddle*` (total error, parameter selection, polylog sizes), `Airy*` dispatchers, `CubicAiryScaled` | ~80% |
| Lemma 5.6 tail | `QuadFresnel` tail/convergence bounds | ~40% (rotated-contour/incomplete-Gamma evaluation to O(nu) quadratic sums missing) |
| Section 4.4 table | see below | cubic case ~90% |
| Global assembly into `PaperCubicAccuracy` / `MidEvaluatorFamily` | contracts and bridges only | ~10% |

Estimate: mid band about 60-65%.  Key structural finding: the 5.3/5.4 accuracy lemmas are
`forall eta, exists K D e`-shaped, and `PaperCubicAccuracy G eps` is trivially satisfiable (G = the
exact sum).  The content of the mid-band contract is therefore the *cost* field, which needs
explicit parameter functions (K, D, e as functions of eta, nu, N) and op counts for 5.3-5.6.

**Table evaluator (degree 3), all source-added 2026-12-23; user builds were green through
`CubicTableEvaluator`:**
`CubicTableFFTCost` (exact row = Cooley-Tukey, sparse op count), `CubicTableInputFx`,
`CubicTableFFTError`, `CubicTableFFTMachine`, `CubicTableRowFx` (fixed-point row error),
`CubicTableFillBitCost` (word-op/bit ledger, conditional on the integer-width contract),
`MidHiaryFillBudget` (fill summed over shells <= N^{3/10}),
`CubicTableQueryError` (stored-entry error costs a factor 2 in the query),
`CubicTableEntryError` (W discharged, closed-form row error `N^l (n 3^n/2^(q+2) + (2n+1) 6^n E)`),
`CubicTablePrecision` (E(q,q) <= 100(q+1)/2^q; precision schedule q0 = 2 clog + 11 = O(log N + log 1/tau)),
`CubicTableEvaluator` (rational grid s = 1/20, so the pi in the paper's spacings is immaterial;
`cubicTable_evaluator_accuracy`), `CubicQueryCoeffError` (approximate Taylor coefficients cost
`3 D^2 eps_c Mx`).

**Open on the table side:** fixed-point computation of the Taylor coefficients with its word-op
count; query bit cost; the integer-width contract (an assumed hypothesis, as in the high band);
degree S > 3 (rows and interpolation are degree-generic; the (tau, rho, gamma) parametrization of
beta_4..beta_S is not formalized).

**Open on the analytic side (C7 and assembly):** explicit-parameter, cost-bearing statements of
Lemmas 5.3-5.6; the Lemma 5.5 regime stitching (beta <= L versus beta >= L); the Lemma 5.6 tail;
the Phase II output stage producing O(nu) degree-S sums; the final `PaperCubicAccuracy` assembly.

## 2026-12-23 note: ranges of t in Lemma 5.3 (checked against arXiv 0711.5005)
Lemma 5.3 allows |τ| ≤ K but splits the k-sum at |τ+αk| ≤ 2l+2: only the near part (|t| ≤ 2l+2, [w,z] ⊂ [-1,1]) is Taylor-partitioned, with N = O(ν) unit pieces and Taylor degree O(ν).
So |t|·R, |t|·(z-w) = O(l) = O(ν): polylog. `CubicNearRange.lean` proves hT and exp(2π|t|(R+1)) ≤ exp(26(l+1)) for N = 4l+4.
CORRECTION: the far regime (|t| ≥ 2s) is the closed-form pole evaluation (`lemma53_far_accuracy`, `far_budget_explicit`); `CubicFarRange.lean` (`far_regime_data`, `far_regime_explicit`) shows ρ ≤ 1/3, m = 1, W = 1, so its parameters do not grow with |t|. Threshold for the dichotomy: Θ = 2(s+l)+2, near partition N = 4(s+l)+4.
Remaining for Lemma 5.3: a single packaged `lemma53_explicit` with ledger. Lemma 5.4/5.5/5.6 explicit parameters and the Phase II output stage still open.

## 2026-12-23 assembly status
- `MidEvaluatorContract.lean`: family accuracy now only for Y ≤ N (a fixed approximate evaluator cannot meet midEvalEps N Y for all Y).
- `MidEvaluatorOfPaper.lean`: `midEvaluatorFamily_of_paper` closes the contract from `PaperCubicAccuracy (G N) (midEvalEps N N / 2)` + polylog cost. Only the construction of G N (Lemmas 5.4–5.6, Phase II) remains.
- Re-estimate: mid band about 65–70% done.

## 2026-12-23 Lemma 5.5 / 5.6 structure (from arXiv 0711.5005) vs repo
Lemma 5.5 target: (1/K1^j) ∫_0^{K1} y^j e(c y^3+η y) ∫_0^w e((α-θy)x - βx^2) dx dy to ±ν^κ K^-2 ε with poly(ν) ops, L = ⌈ν⌉.
* β ≥ L (Gaussian-dominated): contour shifts x → ix, w+ix, rescale by sqrt(2β); O(ν^3) Airy-type integrals ∫ y^u e(cy^3+η4 y^2+η3 y) dy, saddle points as in §4.3.  Repo: CubicSaddle* (saddleTotalErr_le_closed_final: explicit conditions; CubicSaddleParamsPolylog: orders n,nE = O(log)). Not yet checked: the I_4/I_5/I_6/I_7 split of the y-range.
* β ≤ L: x ← Lx, O(ν) unit pieces, Taylor degree O(ν) for e(-βx^2/L^2) (this is the near_partition_explicit_T machinery), then split y by |α1-θy| ≥ 2(s+1)L: direct x-integration (s+1 terms, O(ν^3) Airy integrals) vs change of variables.  Repo: near/far Lemma 5.3 explicit parameters; the y-split bookkeeping is open.
Lemma 5.6 (incomplete Gamma tail): Cauchy shift of y-contour to rays e^{-πi/6}, K1 - iy truncated at L=⌈16ν⌉; x-contour rotated to e^{πi/4}; reduces to O(ν) quadratic exponential sums (Hiary §5 quadratic algorithm). Repo: not mapped; treat as open.
Paper does not give an explicit Phase II output stage in the section read; the final assembly is our own (MidEvaluatorOfPaper).

## 2026-12-23 integer widths
* Query coefficient table (CubicQueryCoeffRecurrence/WordOps): `CubicQueryCoeffWidth.lean` proves exact entries ≤ (1/2)^n ≤ 1 and computed entries ≤ 2 on a grid cell, so words need e + O(1) bits. The generic W·S width hypothesis in `cubicQueryBitCost_le` can be instantiated with W·S = e + 3.
* The FFT table fill (`CubicTableFillBitCost`) is a different table: its width contract (entries up to 2^T·K^l scale) is still a hypothesis.
* Saddle regime: `CubicSaddleParamsExist.lean` gives n, nE, L and the geometric hypotheses (β ≥ max 1 (L/π), K ≥ 1); still open: hcK, hD, hG against the paper's β, K, c ranges.

## 2026-12-23 (late): Lemma 5.3 closed; paper ranges for 5.4-5.6 (arXiv 0711.5005, extracted; 5.5 statement partly corrupted)
**Done in Lean (user-build-green unless noted):** `CubicNearTChoice` (Taylor degree T >= 23, 8(s+1) <= eta 2^T), `CubicLemma53Explicit`
(`near_explicit_range`, `explicitParams_common`, `near_explicit_exists`), `CubicNearParamBounds` (`near_explicit_exists_bounded`,
closed `nearKb/nearDb/nearEb`), `CubicFarParamBounds` (`far_explicit_exists_bounded`), `CubicWeightBounds` (`||farCoeff l i|| <= l!`,
`farWeightSum <= 2 (l+1)! M^l`, `nearLam`, `farLam`), `CubicLemma53Closed` (`lemma53_closed`: near/far dichotomy, no existential parameters),
`CubicSaddleBudget` (hD, hG of `saddleTotalErr_le_closed_final` as sums of logs; awaiting build).
Lemma 5.3 is now explicit in both regimes; sizes are `K = poly(s)Lambda`, `D = O(s log(...))`, `e = O(r_max D log K)`, all polylog bits.

**Paper ranges (as read):**
* Theorem 2.2: c in [0, K^{mu-3}], a in [0,1), b in [0,1/4]; precomputation nu^kappa K^{4 mu}; Lambda(K,j,eps) = 50^4 nu^6, nu = (j+1) log(K/eps).
* Lemma 5.4: Lambda <= K1 <= K, |c K1^2| < 1/48, interval (w,z) with |w| >= 1/4; output O(nu^2) integrals (5.20) + O(eps/K^2); truncation L = ceil(6 nu).
* Lemma 5.5: Lambda < K1 < K, |beta| <= 100 K1^3, |alpha| <= 100 K1^3; beta <= L (L = ceil nu): x <- Lx, O(nu) pieces, Taylor degree O(nu), eta1, alpha1 = O(K1^3), y-split I1 = {|alpha1 - theta y| >= 2(s+1)L} (direct x-integration -> Airy (5.26)/(5.27)) vs I2 (change of variables).
  beta >= L: I4 = {y : (alpha - theta y)/(2 beta) in [0,w]}, I5 = complement = I6 u I7 (alpha - theta y > 2 beta w, resp. < 0): contour shift, x <- sqrt(2 beta) x, Gaussian-type; on I4 split sqrt(beta) w <= 1 vs > 1; remaining piece (5.33) Airy-type.
* Lemma 5.6: 1/K^2 <= |alpha2| <= alpha, alpha2/alpha^2 <= 10, alpha in [1/Lambda, K1], alpha1 in [0,4 alpha], |c1 K1^2| < 1/Lambda, K2 <= K1/alpha; sum (5.34) over k in [floor(Lambda^2), K2 - floor(Lambda^2)]; output within nu^kappa K^-2 eps in nu^kappa ops on nu^2 bits.
* Output of the cubic algorithm: linear combinations (O(1) coefficients) of quadratic exponential sums sum e(a2 k + b1 k^2) with a2, b1 = O(K^4), handled by Theorem 2.1 / the quadratic algorithm; no separate Phase II assembly stage in the section read.

**Mapping caveat for the saddle files.** In the repo's `CubicSaddle*` the parameters (c, beta, K) are those of the section 4.3 Airy-type integral after rescaling (y^2 coefficient, y interval length), not Lemma 5.5's beta. `saddleTotalErr_le_budget` needs K sqrt(pi beta / 2) >= i log K + n_E log n_E + 15 beta + log(6/eps)-type budget, i.e. K >~ sqrt(beta) + polylog/sqrt(beta); whether this holds for the section 4.3 parameters of Lemma 5.5's beta >= L branch (beta up to 100 K1^3 before rescaling) must be checked against the rescaling x <- sqrt(2 beta) x.

## 2026-12-23 (afternoon): Lemma 5.5 re-read from ar5iv (arxiv.org/html/0711.5005 via ar5iv.arxiv.org; text offsets ~1.15M-1.35M)
* Statement (clean): eps in (0,e^-1), j >= 0, integers Lambda(K,j,eps) < K1 < K, real alpha, beta, eta with |.| <= 100 K1^3, w in [0,1], theta in {-1,1}, real c with |c K1^2| < 1/Lambda.  Integral (1/K1^j) int_0^{K1} y^j e(c y^3 + eta y) int_0^w e((alpha - theta y)x - beta x^2) dx dy computed to +-A21 nu^k15 K^-2 eps with A22 nu^k16 ops on A23 nu^2 bits.  Proof assumes beta >= 0 by conjugation.
* beta <= L (L = ceil nu): x <- Lx, unit subintervals, Taylor; y split into I1, I2, change of variables y <- alpha1 - theta y on I2.   (CubicYSplit covers the I1/I2 split.)
* beta >= L: I4 = {y : (alpha - theta y)/(2 beta) in [0,w]}, I5 = complement = I6 u I7 (alpha - theta y > 2 beta w, resp. < 0).  tau1(y) = (alpha - theta y)/sqrt(2 beta), tau2(y) = (alpha - theta y - 2 beta w)/sqrt(2 beta).  On I6: x-contour to rays {ix}, {w + ix}, x <- sqrt(2 beta) x (5.29), second integral rotated by pi/4 (5.31) since tau2 >= 0.  On I4: contours {w - ix} and {x e^{-i pi/4}}, 0 <= x <= sqrt2 w (5.32), tau2 <= 0.  For sqrt(beta) w > 1 the tail [2 sqrt(beta) w, inf) x I4 handled by exponential decay.  (5.33): Gaussian in x gives exp(pi i tau1(y)^2) in the y-integrand.
* The y-integrals reduce to the Airy-type family (5.27): (1/Delta^u) int_0^Delta y^u e(c y^3 + eta4 y^2 + eta3 y) dy with u = O(nu), Delta = O(K1), |c Delta^2| < 1/Lambda, eta3 = O(K1^3), eta4 = O(1); evaluated as in Sec 4.3 (saddle in [0,Delta] or no saddle: contour shift, truncation O(nu), incomplete Gamma (3.4)).
* Consequence for the repo mapping: the paper's Airy y^2 coefficient is eta4 = O(1) (not the Gaussian beta), and Delta = O(K1) >= Lambda.  So the requirement K >~ sqrt(beta) + polylog/sqrt(beta) of saddleTotalErr_le_budget should be matched with (beta := |eta4|-scale or its rescaling, K := Delta), where it is plausible (K >= Lambda = 50^4 nu^6).  NOT yet verified: how the repo's beta in `CubicSaddle*` (assumed >= max 1 (L/pi)) corresponds to eta4 = O(1); the mismatch (beta >= L/pi vs eta4 = O(1)) needs a look at how CubicSaddle* define the integrand.

## 2026-12-23 (afternoon): saddle parameter mapping resolved (qualitatively)
`saddleIntegrand i c beta y = y^i e(c y^3 - beta y^2)` is the *recentred* integrand of `cubicSaddleInt_center_saddle`: after centring at a zero y0 of 3c y^2 + 2 eta4 y + eta3 (the Airy (5.27) data), the quadratic coefficient is q = eta4 + 3 c y0 = ±sqrt(eta4^2 - 3 c eta3), and beta = -q (conjugate if needed).  Paper ranges: eta4 = O(1), eta3 = O(K1^3), |c| Delta^2 < 1/Lambda, Delta = O(K1) >= Lambda.  Hence beta <= sqrt(eta4^2 + 3|c eta3|) = O(1 + sqrt(K1/Lambda)), far below K = Delta.
* hcK (|c| K <= beta/3): |c| Delta <= 1/(Lambda Delta) <= beta/3 whenever beta >= 1.
* hD, hG (K sqrt(pi beta/8) >= i log 2K + log(6/eps), etc.): K >= Lambda = 50^4 nu^6 while i = O(nu), log K <= nu, 15 beta = O(K1^{1/2}) << K sqrt(beta): satisfied with room.
* So the Gaussian regime beta >= max 1 (L/pi) closes.  The complementary small-beta regime (beta < L/pi, i.e. near-degenerate saddle, discriminant eta4^2 - 3 c eta3 small) is NOT covered by saddleTotalErr; it is the double-root/Airy regime (QuadAiryDoubleRoot, AiryTwoRootStretch, AiryRegimeEval) — check those cover |q| < L/pi with the same endpoint ranges.
* Still to formalize: the explicit bound beta^2 = eta4^2 - 3 c eta3 <= O(1 + K1/Lambda) and the instantiation of saddleTotalErr_le_budget with (K := Delta).

## 2026-12-23 (afternoon): CORRECTION on the near-degenerate Airy regime
`AiryCloseRoots.airy_close_roots_bound` (trivial window [r1-d, r2+d] + van der Corput stretches) is correct but does NOT close the beta < L/pi regime of Lemma 5.5.  The stretches cost K = 3/(2 pi 3|c| d^2) times B^j and the window costs (r2+d)^j (2d + r2-r1); for the error to be <= eps/K^2 one needs |c| d^2 >~ B^j/eps and d <~ eps/B^j simultaneously, i.e. |c| >~ B^{3j}/eps^3, while the paper's regime has |c| Delta^2 < 1/Lambda (c tiny).  So with c this small the window must be evaluated, not bounded: the genuine near-degenerate tool is the saddle/incomplete-Gamma evaluation with small beta (paper: contour shift, truncation O(nu), (3.4)), or a Taylor expansion of e(c y^3) on |c| y^3 <= Delta/Lambda ... not yet formalized.  The files `AiryCloseRoots`/`AiryDiscRoots` are still useful for the root parametrization and for large |c|; the open item is an evaluator for 0 <= disc small, c tiny (the beta < L/pi branch of saddleTotalErr).

## 2026-12-23 (evening): saddle regime now covers every beta >= 1 (awaiting build)
New files: `CubicSaddleClosedGeneral` (general cutoffs T, T'), `CubicSaddleParamsSized` (log-size orders n, nE), `CubicSaddleParamsCap` (cap T <= U; explicit `satCapL`), `CubicSaddleParamsKBudget` (single K-side budget `hB` implies hDb, hGB0, cap K <= V), `CubicSaddleParamsAuto` (`satCapL <= C0 U`, so U = max 1 (C0/(pi beta)) works; `saddleTotalErr_exists_cap`).
Final statement: for beta >= 1, 1 <= K <= V, |c|K <= beta/3, 1/sqrt(8 pi beta) <= K and `hB`, there are U, n, nE with saddleTotalErr <= eps at T = sqrt(satCapL/(pi beta)), T' = 1/sqrt(8 pi beta).  No relation beta >= L/pi is needed: for small beta the cutoff T just becomes large (T ~ polylog/sqrt(beta)).  The earlier "cubic-dominated" worry does not arise in saddleTotalErr (the cubic enters only via (2 pi |c|)^n in hC, absorbed in satCapL).
Still open on the saddle side: beta < 1 (near-degenerate; needs hb, hbT, hpbK relaxed with beta >= 1/(16 pi) and K >= 1/(pi beta)); instantiating hB with the paper's (K := Delta >= Lambda, beta = O(1 + sqrt(K1/Lambda)), V = K); then the Airy (5.27) dispatcher and ledger.

## 2026-12-23 (late evening): real-saddle Airy evaluator with automatic parameters (awaiting build for the newest files)
Chain: `CubicSaddleClosedGeneral` -> `CubicSaddleParamsSized` -> `CubicSaddleParamsCap` (`satCapL`, cap T <= U) -> `CubicSaddleParamsKBudget` (`hB`) -> `CubicSaddleParamsAuto` (`satCapL <= C0 U`, `saddleTotalErr_exists_cap_simple`) -> `CubicSaddleParamsInst` (`saddle_hB_of_poly`: 90 beta1 + 150000 w^2 <= K suffices, w = (i+1) log(K/eps)) -> `CubicSaddleUniform` / `CubicSaddleUniformCap` (one (n,nE) for all i <= j, with n <= satNBound(24 U^(j+1)) eps, nE <= satNV j V eps) -> `AiryRealSaddleAuto` (`airy_eval_real_saddle_auto`).
Hypotheses of the auto evaluator are exactly paper-range conditions: 4 pi s >= 1, pi s delta >= 1, 1 <= U <= delta sqrt 2, 2 pi |c| U^3 <= 1, satCapL <= pi s U^2 (take U = max 1 (C0/(pi s))), hB, tails ht1/ht2, weighted-error sum hw.
Open next (ledger): (1) operation count of `saddleTotalApprox` (n Gamma-moment terms with the coefficient recurrence + endPolyP of degree <= 3 nE + incomplete-Gamma moments), polylog by n <= N_U, nE <= N_V and the explicit linear bounds `satNBound_le_lin(_k)`; (2) top-level dispatcher over disc < 0 / close roots (large |c| only) / real saddle, with the small-beta evaluator still missing; (3) 5.5 I4-I7 and 5.6 tail; (4) final G with ledger via `midEvaluatorFamily_of_ledger`.

## 2026-12-23 (afternoon): status of the Airy (5.27) dispatcher; what the paper says about the degenerate case
New files (awaiting build unless noted): `AiryDispatch` (AiryApprox; noSaddle/closeRoots/saddle packagers; `airy_saddle_data_of_roots`; `airySaddleThreshold`; `airy_dispatch`, `airy_dispatch_pos`), `AiryRealSaddleOps` (operation ledger, `airyRealSaddleOps_le_real`), `SaddleApproxRounding` (`saddleApprox_rounding_err`), `SaddleApproxMagnitudes` (C1,B1,C2,B2; `saddleApprox_rounded_close`: error <= tau*Q; `round_tol_choice`).
Paper (arXiv 0711.5005, Lemma 5.5 / (5.27)), as read from the PDF text: (5.27) is `integral of y^u e(c y^3 + eta4 y^2 + eta3 y + eta0)` over [0,Delta], hypotheses u = O(nu), Delta = O(K1), |c Delta^2| < 1/Lambda, eta3 = O(K1^3), eta4 = O(1). It is NOT split by a double-root case. Only: (a) if phi' has a zero in [0,Delta], extract the saddle as in the (4.39)/Section 4.3 evaluation, leaving a no-saddle (5.27) integral; (b) no saddle: Cauchy shift to the stationary-phase path, truncate at distance O(nu), split into O(nu) unit pieces, Taylor-expand each, reduce to incomplete Gamma functions. So the "near-degenerate" regime is covered in the paper by the Taylor-expansion-in-c route of Section 4.3 (power series in c with coefficients d_s), valid because |c| Delta^2 < 1/Lambda -- not by a separate Airy-function evaluation.
Consequence for the formalization: the below-threshold branch of `airy_dispatch_pos` should be discharged by a "perturbative in c" evaluator: expand e(c y^3) in powers of c (n terms, n ~ log(1/eps)) around the quadratic phase, integrate y^(u+3k) e(eta4 y^2 + eta3 y) over [0,Delta] via incomplete Gamma / erf moments (existing quad machinery `QuadAiry*`, `saddleFullMoment`-type recurrences with a shifted center). This is a different route from the cubic-rotated-ray ("Airy") machinery and much smaller. Needs: Taylor remainder with |c y^3| <= |c| Delta^3 <= Delta/Lambda (note: needs Delta/Lambda small too, else use unit pieces as in the paper), then quadratic-phase incomplete-Gamma evaluators (existing).

## 2026-12-23 (late afternoon): Airy (5.27) evaluator closed in the paper's regime, without a dispatcher (awaiting build for the newest files)
**Design change.** The `airy_dispatch*` route (case split on roots, saddle threshold) is not needed in Hiary's regime. In (5.27) the data are
`|c| Delta^2 < 1/Lambda`, `Delta = O(K1)`, `eta4 = O(1)`; after recentring a piece at `t0`, the quadratic coefficient is `eta4' = 3 c t0 + eta4`
with `|eta4'| <= 3|c| Delta + H` whatever the critical points are. So uniform pieces handle everything, and `AiryDegenerate`/`AiryDispatchDeg` become optional (kept; they cover other regimes).
**New files (all awaiting build unless noted; Namespace `DirichletDivisor.ThreeTen`):**
* `AiryWindowTaylor`: `window_taylor` (generic small-phase Taylor expansion on a window, error `F (n+1)/(n! n) |b-a|`, hypothesis `2 pi |g| <= 1`).
* `AiryLinearMoments`: `linMomZ` / `airyLinMom` (`int t^k e^{zt}` by IBP recursion; `eta3 = 0` handled), `airy_moment_integral` (binomial expansion), `airyLinApprox`, `airy_unit_piece`.
* `AiryPieces`: `airy_recentre`, `airyPieceApprox`, `airy_piece_approx`, `airy_pieces_approx` (any partition).
* `AiryDegenerate`: `pieceDeg` (log-size Taylor degree, `pieceDeg_spec`), `pieceCount`; `airyApprox_degenerate` (root-bounded version).
* `AiryDispatchDeg`: `airyApprox_of_neg` (conjugation transfer), `airy_dispatch_pos_deg/neg_deg`.
* `AiryBounded`: **`airyApprox_bounded`**: any real `c`, `|eta4| <= H`, `0 <= A <= B <= Delta`: `AiryApprox c eta4 eta3 eta0 j A B eps` using `pieceCountW W A B` pieces, `W = |c|(1+3Delta)+H`, and `pieceDeg` Taylor terms. No root hypotheses, no sign case on c.
* `AiryBoundedOps`: operation model `airyBoundedOps j n P` and `airyBoundedOps_le` (`O(P j n^2 (j+n))`); `pieceCountW_le`, `pieceDeg_le`.
**Cost in the paper's regime:** `W = O(1)`, `P = O(Delta) = O(K1)`, `n = O(log(1/eps))`, `j = O(nu)`: polynomial in `nu` as required.
**Still open on the Airy side:** bit cost of the dyadic words (`exp(2 pi i eta)`, `linMomZ`'s `1/z` division when `|eta3|` is tiny: the `1/z` is a conditioning issue; `eta3` near 0 should use the `eta3 = 0` formula on a short piece or a 2nd-order Taylor in `eta3`), rounding propagation analogous to `saddleApprox_rounding_err`.
**Conditioning caveat (new):** `linMomZ` divides by `z = 2 pi i eta3'`; for `|eta3'|` small the recursion loses precision (cancellation ~ `1/|z|^k`). Fix options: on pieces of length `h`, if `|z| h < 1` expand `e(eta3' u)` by Taylor as well (all moments become polynomial `airyLinMom 0`-type), else the recursion is stable (`|z| h >= 1`). This is a second Taylor level, same `window_taylor` machinery.
**Next:** (1) Lemma 5.5 I1/I2/I4-I7 y-split bookkeeping mapping each y-integral to `airyApprox_bounded` data (`c`, `eta4`, `eta3`, `eta0`, `Delta`); (2) rounding/conditioning for `airyLinApprox`; (3) Lemma 5.6 tail; (4) final `G` with ledger via `midEvaluatorFamily_of_ledger`. Re-estimate: mid band about 75%.

## 2026-12-23 (evening): the beta <= L side of Lemma 5.5 is reduced to (5.27) integrals; assembly lemmas written
**File-based audit result (important).** `QuadI1Assemble` and `QuadI2Final` already take BOTH `beta <= L` regions down to finite weighted combinations of (5.27) integrals:
* `quad_I1_eps`: `int_a^b y^j e(phi) int_0^w e((alpha1 - theta y)x - beta x^2) dx dy` = `sum_{r<R} (-1)^r (quadI1Approx at x0=w - at x0=0)` within `2 eps`, where
  `quadI1Approx c eta4 eta3 eta0 alpha1 theta beta x0 a b j r m' coef' = (quadIbpC beta r/(2 pi i)) * sum_{u<m'} coef' u * int_a^b airyPhaseTerm c eta4 (eta3 - theta x0) (eta0 + alpha1 x0 - beta x0^2) (u+j) y`.
* `quad_I2_assemble`: the `I2` weighted integral equals `i2AiryP` within `(Y^j * i2XErr beta w rho T N)(b-a)`; `i2AiryP` is a sum over `t<T` of `i2CT beta t * i2AiryMom`, and `i2Ay_eval` shows each basic term is `sum_{i<=m} C(m,i) q^i p^{m-i} * int_a^b airyPhaseTerm c eta4 (eta3 + r q) (eta0 + r p) (j+i) y`.
So the only gap was evaluating those (5.27) integrals; `airyApprox_bounded_sel` does that, and the new assembly lemmas connect them.
**New files (awaiting build unless noted):**
* `AiryLinSmall`: `powMom`, `linMomTaylor`, `linMomTaylor_err` (Taylor in `z`, no division), `linMomSel` + `linMomSel_err` (pick by `2 pi |eta3| M <= 1`; well conditioned on every piece).
* `AiryLinApproxSel`, `AiryPiecesSel`, `AiryBoundedSel`: the whole piece chain rebuilt on `linMomSel`. `airyApprox_bounded_sel` has the same statement as `airyApprox_bounded` (any real `c`, `|eta4| <= H`, `0 <= A <= B <= Delta`), with two independently chosen Taylor degrees `n` (phase) and `nm` (moments), each `O(log(1/eps))`.
* `AiryBoundedSelOps`: `linMomSelOps k nm = max (20(k+1)) (20 nm)`; ledger `airyBoundedSelOps`; `airyBoundedSelOps_le_pow`: `<= 110 S^5`, `S = j+n+nm+P+1`.
* `AiryLedgerPolylog`: generic `natCost_polylog` (cost `<= c0 (S N)^d` with `S N <= K1 (log N)^a` gives `c0 K1^d (log N)^(a d)` -- the `hcost` shape); `airySelCost_polylog`.
* `AiryApproxAlgebra`: `airyApprox_mono`, `airyApprox_add_adjacent`, `airyApprox_three` (matches `ysplit_integral`'s three windows), `airyApprox_weighted_sum(_uniform)`.
* `AiryFamilySum`: `airyApprox_family_sum` (universal: c, eta4, eta3, eta0, order, window, weight, eps all vary with the index); corollaries `i2Ay_approx` (mass `(|q|+|p|)^m`) and `quadI1Approx_approx` (mass `||quadIbpC beta r/(2 pi i)|| * sum_u ||coef' u||`).
**Remaining for Lemma 5.5 `beta <= L`:** bound the weight masses and orders in the paper's ranges (`R`, `m'`, `coef'` from `exists_expansion_order`/`exists_taylor_order`; `T`, `N`, `i2CT`, `momentCoef` for I2) and check they are polylog; then one packaged `lemma55_small_beta_explicit`.
**Remaining elsewhere:** `beta >= L` (`I4`-`I7`: rotated Gaussian, `QuadOuter*`/`QuadFresnel*`, not yet mapped to the y-side), Lemma 5.6 tail, bit/rounding cost of the Airy ingredients, final `G` via `midEvaluatorFamily_of_ledger`.
**Re-estimate: mid band about 80%.** The jump is from finding I1/I2 already reduced; the arithmetic-cost and `beta >= L` sides are the bulk of what is left.

## 2026-12-23 (evening): I1/I2 weight masses; the one real gap on the beta <= L side
**Done (awaiting build unless noted):**
* `AiryI2Mass`: generic composition (`approx_weighted_sum`, `approx_sum`, `approx_add`) + `i2AiryMom_approx`, `i2AiryP_approx` (mass functions `i2MomMass`, `i2AiryMass`). Hypothesis is universally quantified over the shift `r` and order offset `i`, so one application of `airyApprox_bounded_sel` discharges it.
* `AiryI2MassBound`: closed form. `||i2CT beta t|| = (2 pi |beta|)^t/t!` (exact), `||momentCoef k m|| <= (2 pi)^m/m!`, and
  `i2AiryMass beta w p q T N eps <= (floor w + 1) * exp(2 pi |beta| (1+w)^2) * exp(2 pi (|p|+|q|)) * eps`.
  **Consequence (precision, not cost):** since `hT` forces `T >~ 4 pi |beta| w^2`, the partial sum really does reach `e^{2 pi |beta|}`; in the `beta <= L` regime that is `e^{O(nu)}`. So the per-integral accuracy must be `eps ~ e^{-c nu}`, i.e. `O(nu)` extra bits per word. That is inside the paper's `O(nu^2)` bit budget, but the bit ledger must carry `eps` exponentially small, not `1/poly`.
* `AiryI1Mass`: `approx_sub`, `approx_mono`, `quadI1Sum_approx` (the full `sum_{r<R} (-1)^r (Approx_w - Approx_0)` within `sum_r 2 ||quadIbpC beta r/(2 pi i)|| Cmass eps`). NOTE: `QuadIbp` already had `quadIbpC_norm_succ`, `quadIbpC_norm_le` (`<= (2R|beta|/pi)^R`) and `quadIbpC_div_le` (geometric under `4R|beta| <= pi delta^2`) -- I duplicated these and removed mine. **Grep before writing norm/growth lemmas for existing Quad* definitions.**
* `PolyWeightDegree`: `poly_weight_pow_deg` adds `m' <= r m + 1` to `poly_weight_pow` (the coefficient count, needed for the I1 operation count).

**THE GAP (I1 accuracy mass).** `quadI1Sum_approx` takes `Cmass` as a hypothesis: a bound on `sum_{u<m'} ||coef' u||` for the Taylor weights of `(1/(alpha - theta y))^r`. Those come from
`inv_power_poly_approx` -> `poly_weight_pow m (fun u => theta^u/alpha^(u+1)) r`, i.e. the coefficients of `p^r` where `p = sum_{u<m} (theta^u/alpha^(u+1)) X^u`. The true bound is the l^1-submultiplicativity one:
`mass(p^r) <= mass(p)^r = (sum_{u<m} 1/|alpha|^{u+1})^r <= (1/(|alpha|-1))^r` for `|alpha| >= 2`, which is the same size as the sup-norm bound `(2/|alpha|)^r`, so nothing is lost by it.
Two routes, neither attempted yet:
 (a) **l^1 submultiplicativity for `Polynomial C`**: `polyMass q D := sum_{u<=D} ||q.coeff u||`, then `polyMass (p*q) <= polyMass p * polyMass q` from `Polynomial.coeff_mul` + an antidiagonal/triangle-into-square rearrangement, then induct on `r`. Main cost is the double-sum reindexing (`Finset.sum_nbij'` or `sum_sigma`), ~60 lines, some Mathlib-name risk.
 (b) **Cauchy estimate**: `||coeff u|| <= sup_{|y|=1} |p^r(y)| <= (1/(|alpha|-1))^r`, so `mass <= (r(m-1)+1)(1/(|alpha|-1))^r`. Cheaper if Mathlib has a polynomial Cauchy-coefficient bound; I did not find one.
Route (a) is the principled one and gives the better constant. **This is the only non-bookkeeping item left on the `beta <= L` side.**

**Still open elsewhere:** `beta >= L` (`I4`-`I7`, rotated Gaussian; `QuadOuter*`/`QuadFresnel*` not yet mapped to the y-side), Lemma 5.6 tail, the bit/rounding ledger for the Airy ingredients (now known to need `eps ~ e^{-c nu}`), final `G` via `midEvaluatorFamily_of_ledger`.

## 2026-12-23 (late): I1 mass closed; and a structural mismatch found in the I1 region
**Closed the `Cmass` gap** (all awaiting build):
* `PolyCoeffMass`: `coeff_mul_norm_le` (`||(pq).coeff n|| <= (n+1) ||p||_inf ||q||_inf`), `coeff_pow_norm_le` (`<= ((r d + 1) M)^r` given `deg p <= d`), `poly_weight_pow_mass` (`m' <= r m + 1` and `sum_u ||coef' u|| <= (r m + 1)((r m + 1) Mc)^r`). Route chosen: sup-norm with the `(n+1)` product factor, NOT l^1-submultiplicativity -- one uncertain Mathlib name instead of a multi-step antidiagonal reindexing. The l^1 route would give the sharper `(1/(|alpha|-1))^r`; the sup route gives `((rm+1)/|alpha|)^r`, which is fine because `alpha1 = O(K1^3)` and `r, m = O(nu)`.
* `InvPowerMass`: `inv_power_poly_pointwise` (the body of `inv_power_poly_approx` with the coefficient family as a hypothesis -- this refactor is what lets the mass version reuse the remainder analysis), `invPowCoef_norm_le`, `inv_power_poly_approx_mass`.
* `QuadI1MassChain`: `airy_pow_inv_power_eval_mass`, `airy_boundary_y_eval_mass`, `quad_bdy_y_eval_mass` -- the three wrapper layers with the mass carried through. Extra hypothesis `1 <= |alpha1 - 2 beta x0|` (implied by `delta + Y + 2|beta|w <= |alpha1|`).
* `QuadI1FullMass`: `quad_I1_full_mass` -- `quad_I1_full` returning the per-`r` masses. The error half of the proof is unchanged (`quad_I1_expansion`/`quad_S_integral_split` do not involve the weights); only the `choose` and the two per-term calls differ.

**STRUCTURAL MISMATCH (new, important).** While drafting the packaged `lemma55_small_beta` I found that the repo's I1 machinery cannot be applied directly on the paper's I1 region. `inv_power_poly_approx` expands `(1/(alpha1 - theta y))^r` in powers of `y`, so it needs `|y| <= |alpha1 - 2 beta x0|/2`, and `quad_I1_full`'s `hα : delta + Y + 2|beta| w <= |alpha1|` is the same condition in crude form: the window must be near the origin relative to the pole. But the paper's I1 region is `{y : |alpha1 - theta y| >= 2(s+1)L}`, which for small `alpha1` includes `y` near `K1` -- there `|alpha1 - theta y| ~ |y|` is large (so the region is right) while `|y| <= |alpha1|/2` fails (so the expansion is wrong). The two conditions are not the same thing.
**Fix (started):** recentre before expanding, exactly as on the Airy side. `alpha - theta y = alpha' - theta (y - t0)` with `alpha' = alpha - theta t0`, so the expansion in powers of `y - t0` needs only `|y - t0| <= |alpha'|/2` -- a window short compared with *its own* distance to the pole. Cutting an I1 window into pieces of length `<~ D` then always qualifies, since `|alpha1 - theta y| >= D` there. `InvPowerRecentre.inv_power_poly_approx_mass_centre` does this step (proved from `inv_power_poly_approx_mass` on the shifted interval plus the algebraic identity).
**Remaining for the packaged lemma:** recentred versions of the three wrapper layers (the boundary term carries `(y-t0)^u`, so the Airy side must use `airy_recentre`/`airyPieceApprox`, which already exist), then the window partition of each I1 piece, then assembly over the `ysplit` windows with `airyApprox_three`. This is the next concrete block, and it is bookkeeping of a kind already done once (the Airy pieces), not new analysis.

## Audit of the `β ≥ L` range (2026-12-23)

My earlier "~40%, these are bounds not evaluations" reading of the `β ≥ L` files was wrong on the
most important file.  `QuadWindowReduce.quadWindow_pos_eps` / `_neg_eps` are **evaluation
reductions**, not bounds: they replace the inner Fresnel integral by its half-line value and leave

    2 F∞ ∫ airyPhaseTerm c (θ²/4β) η₃ η₀ j  −  e(αw − βw²) · 2 F∞ ∫ airyPhaseTerm c (θ²/4β) η₃' η₀' j

with error `2(ε/K²)`, where `F∞ = fresnelInf β`.  Both remaining integrals are exactly the
`airyPhaseTerm` shape that `AiryApprox` / `airyApprox_bounded_sel` evaluates.  So the large-`β`
range was never short of analysis — it was short of the *composition* with the Airy evaluator.

`QuadWindowEvaluate.lean` supplies that composition (`quadWindow_pos_approx`,
`quadWindow_neg_approx`): error `2(ε/K²) + 4‖F∞‖·εA`, with `‖F∞‖ = √(π/(2πβ))/2` via
`fresnelInf_norm`.  Note `‖F∞‖ ~ β^{-1/2}`, so in this range the Airy accuracy `εA` is *amplified*
by only `β^{-1/2} ≤ 1` — the opposite of the `I₂` situation in `β ≤ L`, where the weight mass
reaches `e^{2π|β|}` and forces `ε ∼ e^{−cν}`.  The large-`β` range is therefore the cheap one in
bits, which is worth remembering when the ledger is assembled.

The Airy contract has to be quantified over the *endpoints* (the cut `g` is produced by the
reduction, so it cannot appear in a hypothesis) and instantiated at the two fixed `(η₃, η₀)` pairs.

Revised estimate for `β ≥ L`: the window reduction plus this composition covers the body of
`I₄`–`I₇`; what remains there is the range bookkeeping (which `(a, d)` windows tile `[0, K]`, and
the `g`-gap between them), not new analysis.

## What stands between the Airy evaluator and `PaperCubicAccuracy` (2026-12-23, later)

Traced the consumer side to its root.  `midEvaluatorFamily_of_paper` needs exactly one thing from
me: `∀ N ≥ 2^36, PaperCubicAccuracy (G N) (midEvalEps N N / 2)`, where

    PaperCubicAccuracy G ε := ∀ L j a b c, 0 < L → 0 ≤ a < 1 → 0 ≤ b < 1 → 0 ≤ c ≤ 1/L² →
      ‖G L j a b c - paperCubicSum L j a b c‖ ≤ ε

and `paperCubicSum L j a b c = ∑_{k≤L} (k/L)^j e(ak + bk² + ck³)`.  Nothing outside
`CubicHalfRecombine` mentions `paperCubicSum`, so the sum-to-integral reduction is the gap — but it
is *not* missing, it is the `CubicXSplit` route:

    paperCubicSum  →  ∫_x quadSumF(a,b,x) · cubicSumW(j,x,c) dx     (frequency decoupling)
                   →  ∫_x quadSumF(a,b,x) · cubicEMMain(K,j,M,x,c)  (`cubic_integral_EM_split'`)

and `cubicEMMain K j M x c = ∫₀^K (y/K)^j e(cy³+xy) dy + endpoints + Bernoulli terms`.

**That main integral is my `(5.27)` integral.**  `(y/K)^j e(cy³+xy) = airyPhaseTerm c 0 x 0 j y / K^j`,
so the parameters are `η₄ = 0`, `η₃ = x`, `η₀ = 0` on `[0, K]`, and since `airyApprox_bounded_sel`
takes `H` and `Δ` as free arguments (`H := 0`, `Δ := K`), the main term is computable to any `ε > 0`.
`CubicEMAiryBridge.lean` makes that join: `cubicIntegrand_eq_airy`,
`cubicIntegrand_integral_eq_airy`, `cubicIntegrand_integral_approx`.

So the mid band's remaining work is three pieces, none of them new analysis:

1. the two endpoint terms and `2M` Bernoulli derivative terms of `cubicEMMain` — closed-form
   derivatives of `(y/K)^j e(cy³+xy)` at `0` and `K`, needing an ops count and rounding only;
2. `quadSumF`, which belongs to the quadratic band (`PaperQuadAccuracy`), not to me;
3. the `x`-integral assembly over `[u, v]`, for which `CubicIntervalAssembly`
   (`integral_partition_eval_error`, `near/far_partition_eval_error`) already has the partition
   machinery.

Correction to the earlier estimate: "Lemma 5.6 tail, unmapped" was wrong as a description of what is
left.  Lemma 5.6 appears in the repo only as the uniform/tail bounds in `QuadFresnel`
(`quad_uniform_interval_le`, `quad_tail_converges`), both of which are done and are what the
`β ≥ L` windows already use.

## 2026-12-24: correction to the 12-23 "remaining" lists; Phase 2 of the main term (read against arXiv 0711.5005 and 0711.5002)

**Stale items.** The "Remaining for Lemma 5.5 `beta <= L`" and "THE GAP / STRUCTURAL MISMATCH" lists above are out of date.
Done and committed since: `QuadI1Recentre`, `QuadI1RecentreBdy`, `QuadI1Region`, `YSplitClosed`, `Lemma55SmallBeta`
(`lemma55_small_beta_abs`, both slopes), the `QuadWindow*` range analysis, `Lemma55LargeBand`, `Lemma55FamilySum`.
Grep for an existing file before writing one (a rewrite of `QuadI1Recentre` was nearly done from the stale note).

**How the paper gets from `∫_x F·Q` to Lemma 5.5 (0711.5005 §4, pp. 22-31).**
1. Phase 1, (4.5)-(4.9): halve `N`, double `alpha_0 = 2^-m`; reach `(1/N^j) ∬ y^j e(cy^3 - xy) F(K; a0 + alpha0 x, b0)`.
   `quadSumF` is hard-wired to `alpha0 = 1`; the scaled iteration is not formalized.
2. Phase 2, (4.10)-(4.24): quadratic van der Corput on `F(K; a0 + alpha0 x, b0)` with `x` continuous.  Output (4.14):
   Gaussian `D e(-alpha1 x - alpha2 x^2)`, shorter sum `F(K_m; a_m + alpha_m x, b_m)`, remainders `R_l`.  Stopping rule C1-C3.
   Remainder forms (4.20)-(4.22), treated in (4.23) via Taylor on dyadic subintervals.  Source of (4.13): Lemma 6.6/6.7 of
   0711.5002 (the theta paper), whose proof is a one-line pointer to its section 3.
3. Section 4.3, (4.26)-(4.39): per-`k` Lemma 5.5 for tail terms; Lemma 5.6 extends bulk terms to `(-inf, inf)`; (4.29) Gaussian;
   saddle `y_k`; this is `CubicSaddle*` / Airy in the repo.

**What the repo already has for Phase 2.**  `TruncatedThetaReduction.thetaSum_reduction` is the *exact* (Kuznetsov) form of (4.13):
for all real `z`, `tau > 0`, all lengths `n, m`:
`thetaSum n z tau = P(z,tau) thetaSum m (z/2tau) (-1/4tau) + B(m,n) - B(0,0)`, `B = (i/2) e(m/2+(n-1/2)(z+tau(n-1/2))) K(z+(2n-1)tau-m+1/2)`.
No `eps` loss and no floor condition (C3 is a Hiary artifact).  `mordellKApprox` + `mordellK_approx_err` evaluate `K(u)` for real `u`.
`QuadSumFTheta` (new): `quadSumF n a b x = thetaSum n (a-x) b`; `quadSumF_reduction` (every `x`); `thetaPrefactor_affine`
(the `e(-alpha1 x - alpha2 x^2)` of (4.14)); `thetaBoundaryR_affine` (`const * e((n-1/2) alpha x) * K(u0 + alpha x)`).

**Still open for Phase 2.**
(a) `x`-side of the remainder: `K(u0 + alpha x)` must become Hiary's (4.20)-(4.22) shapes (`x^m`, `x^m e(alpha x K)`, Gaussians, (4.21)
integrals) on subintervals, so that Lemma 5.5 (which currently has only a pure `quadPhase` inner integral, no `x^r` weight) applies.
The Watson series is rational in `u`, not polynomial in `x`; a Taylor-on-subintervals step like (4.23) is needed.
(b) `ThetaNormalize` shifts `z` by integers; with `z = a + alpha x` the shifts change at breakpoints in `x`.
(c) Phase 1 `alpha0`-scaling iteration (4.5)-(4.9); glue of (4.24) to the per-`k` Lemma 5.5 family sums.
Mid band estimate after this audit: about 65-70% (Phase 2 was missing from every earlier table, but its core identity is proved).

## 2026-12-24 (later): Mordell Taylor pipeline; coefficient gap

Proved (all in `FrequencyLocalized/`, 0 sorry, umbrella green):
- `MordellKernelDeriv`: `∂_u` of the k-th moment `∫ mordellMomentG k` is `∫ mordellMomentG (k+1)`
  on `|u| < U`; dominating function `mordellDom k` (Gaussian times `|y|^k`).
- `MordellMomentBound`: `∫ mordellDom k` in closed Gamma form.
- `TaylorChainRemainder`: remainder bound from a chain of `HasDerivAt`, by induction on order.
- `MordellTaylorBound` / `MordellKernelLink`: Taylor remainder for `M_0` and for the kernel
  `mordellK τ` itself, with remainder `C_n (x-a)^n / n!`.
- `MordellQuadApprox`: `M_0(u₀+αx)` as a degree-n polynomial in x on `[0,w]`, integrated against
  `quadPhase` (ContinuousOn version of `quadPoly_approx_err`).
- `MordellTermDecay`: `T_n = C_n c^n/n!` has ratio `K/(n+2)`, so `T_n ≤ η` for some n.

Open gap (found while checking the coefficients): the Taylor coefficients are the u-derivatives
`M_k(a)`, not the values. `mordellKApprox` (Watson / entire series, `MordellKernelEval`) is
only controlled in value (`mordellK_approx_err`); a value bound does NOT bound u-derivatives of the
approximant, so it cannot be used as the coefficient source as it stands.

Planned route: Cauchy estimates. `K(u)` extends analytically in `u` to a complex disc around `a`
(the integrand `e^{-πσy²-2πuθy}/cosh(πθy)` is entire in u for each y, dominated for |Im u| small).
Cauchy: `|K^{(k)}(a)| ≤ k! · sup_{disc} |K| / r^k`, and the same bound transfers to a uniform
approximant error on the disc. Needed: (i) a complex-u version of `hasDerivAt_mordellMomentG`
(holomorphy in u), (ii) a sup bound on the disc, (iii) an approximant with value error on the
disc (the Watson/entire evaluators are already analytic in v, so they are candidates), (iv) the
Cauchy-estimate lemma in Mathlib form (`Complex.norm_iteratedDeriv_le` or the circle-integral
bound).

## 2026-12-24 (evening): coefficient gap CLOSED; Mordell boundary term done end to end

Supersedes the "Open gap" paragraph above. Chain (all in `FrequencyLocalized/`, 0 sorry, umbrella green):
- `MordellComplexDisc`, `MordellComplexCauchy`: complex-u moment `mordellMomentC` is entire; Cauchy bound `n!·C/rⁿ`
  on `iteratedDeriv n`.
- `MordellTruncTail`, `MordellTailChoice`, `MordellTailTaylor`: tail `{|y|>Y}` entire; `Y = O(√log(1/η))`.
- `MordellYLipschitz`, `MordellYDeriv`, `RiemannSumError`, `MordellQuadrature`: y-Lipschitz constant
  `L=(2πσY+2πU+π√2)e^{(πU)²/(πσ/2)}`, Riemann sum error `L(b-a)²/(2N)`, moment = Riemann sum + tail + quadrature.
- `MordellCoeffQuadrature`: Taylor coefficient `n` of the Riemann sum at `a` is `h Σ_i (-2πθ y_i)^n g(a,y_i)`
  (explicit); `M₀` vs sum: `‖·‖ ≤ n!E/rⁿ`.
- `MordellPolyApprox`: uniform `‖M₀(z) - T_n[P](z)‖ ≤ (C_M qⁿ + E)/(1-q)` on `‖z-a‖ ≤ s<r`, `q=s/r`.
- `MordellAssembly`: `∫₀^w M₀(a+αx)·quadPhase` vs `quadPolyInner` of the explicit polynomial, error `B·w`.
- `MordellParams`: for every `η>0` explicit `Y, n, N` give error `≤ η·w` (existence; sizes: `Y~√log(1/η)`,
  `n~log(1/η)/log(1/q)`, `N ≥ L(Y)(2Y)²/(2ε)`, `ε=η(1-q)/3`).
Remaining in Phase 2: bit-cost model for these sums (L carries `e^{(π(|a|+r))²/(πσ/2)}`, so the regime of `a, r`
matters); Phase 1 `α₀`-scaling iteration (4.5)–(4.9); glue of (4.24) to the per-`k` Lemma 5.5 family sums.

## 2026-12-24 (night): sigma-uniform Mordell pipeline; evaluator decision pending

New files: `MordellUniform` (‖cosh(πθy)‖ ≥ e^{π|y|√2/2}/4; ‖g‖ ≤ 4e^{-c|y|}, c=π(√2/2-2U); ‖g'‖ ≤ 4(2πσY+2πU+π√2)),
`MordellUniformQuad` (tail 8e^{-cY}/c, Lipschitz, quadrature error), `MordellPolyApproxUnif`, `MordellAssemblyUnif`
(`mordellMomentC_quadPoly_eta_unif`: explicit Y,n,N for any η, error ≤ ηw, no e^{2πR²/σ} factor).
Requires working radius |a|+r < √2/4 (≈0.354).
Cost (evaluations of g): n = O(log(1/η)/log(1/q)), Y = O(log(1/η)), N = O(Y²(σY+1)/η).
**Problem:** left Riemann sum gives N ~ 1/η; target needs η polynomially small in the sum length, so N would be
polynomial in it. Need a geometrically convergent rule. Options: (1) trapezoid on the line (error ~ e^{-2πd/h}, strip
half-width d ≈ √2/4 from poles of 1/cosh(πθy)); Lean proof via Mathlib Poisson summation or contour shift, heavy;
(2) Gauss/Clenshaw-Curtis on [-Y,Y] with Bernstein-ellipse bound; (3) closed forms for the u-Taylor coefficients at a=0
(Euler-number type) and perturb in σ. Decide before building the bit-cost model.

## 2026-12-24 (late): evaluator decision RESOLVED — Chebyshev value-only route

Supersedes the "evaluator decision pending" section and the Riemann-sum/Taylor chain
(MordellQuadrature, MordellCoeffQuadrature, MordellPolyApprox*, MordellAssembly*), which stay
as unused fallback.

Chain (all 0 sorry, on main):
- `ChebInterp` (root): Chebyshev-node interpolation, `chebInterp_error` ≤ 12·M·2^{-n} on [0,1].
- `MordellChebApprox` / `MordellChebSample`: M₀(a+αx) analytic on a Bernstein ellipse
  (needs 2(|a|+9/8·αw) < √2/2) ⇒ node-sample polynomial Q within 12(8/c)2^{-n}.
- `MordellChebOracle`: node values only need accuracy δ; error grows by 2nδ.
- `MordellKLink`: M₀(2τ,u) = conj θ · conj K(τ,u); `mordellK_phase2_poly_params` plugs in
  `mordellKApprox` with `mordellK_params` (K,m,N,Jr linear in p+L). Final error
  (12(8/c)2^{-n} + 2n·2^{-p})·w, so n,p = O(log 1/ε).

Remaining: bit-cost model; Phase 1 α₀-scaling (4.5)–(4.9); glue of (4.24) to Lemma 5.5
`quadPowInt` per-k sums (needs monomial coefficient size, i.e. ℓ¹ bound for the sample-based
polynomial, not yet proven); ThetaNormalize integer-shift breakpoints for z=a+αx.

## 2026-12-24 (night): Phase 2 glue chain done; the |u| -> 1/2 edge problem

Done (0 sorry, on main): ChebSampleL1 (l1 bound of sampled poly), QuadOuterPolyGlue
(`quadOuter_poly_glue`: weight within eps of poly on [0,w] => double integral within eps*w*K^(j+1)
of sum p_r quadPowInt), MordellPhase2Outer/Final (+ `Re` strip-radius versions):
`mordell_outer_evaluator_glue(_re)` with the concrete `mordellKApprox` oracle, node error 2^-p.
MordellReStrip: only Re(u*theta) matters, so the sigma-uniform bound holds for |Re(u theta)| <= R,
2R < sqrt2/2, i.e. real centres |a| < 1/2 (not sqrt2/4).

OPEN DESIGN ISSUE (found while planning the breakpoint partition, item (b)):
the uniform bound on M0(u) = conj(theta) conj K needs |Re(u theta)| < sqrt2/4, i.e. REAL |u| < 1/2
strictly, and it genuinely degrades as |u| -> 1/2 (sigma-uniformly).  A piece [u_l,u_r] inside
[m-1/2, m+1/2] whose Bernstein ellipse sticks out past the half-integer has no uniform bound.
Splitting at half-integer breakpoints does not help: near a breakpoint the ellipse leaves the strip.
Options: (1) use two overlapping m choices per piece (the reduction `thetaSum_reduction` is exact for
ALL m, so m is free; but a piece with u within ~margin of a half-integer is handled by neither
choice -- the real gap); (2) use the diff2 recurrence mordellK_diff2 / MordellShift to move u by
sigma=2*tau steps, which has no integer jump; (3) check Hiary's actual stopping rule (C1-C3 in
0711.5005 4.2): the floor condition C3 may be exactly what keeps u away from half-integers.
Resolve before building the partition lemma.

### Resolution attempt for the |u|->1/2 edge (read 0711.5005 §4.2, (4.13)-(4.23))
Hiary never polynomial-approximates K near the ends of the fractional range.  He splits [-1/4,1/4)
into <= 4 pieces [w,z) on which floor(a+alpha x+2bK) and ceil(a+alpha x) are constant, writes
omega = {a+alpha x+2bK} = lambda + alpha x (and omega_1 = lambda' - alpha x), and expands R as an
O(Lambda)-term combination of (4.20) x^r, x^r e(alpha x K), Gaussians; (4.21) boundary integrals;
(4.22) omega^r exp(2 pi i omega L - 2 pi omega R) -- EXPLICIT exponentials in omega, hence in x, with
omega in [0,1] and the 1-omega / omega_1 variants covering both ends.  (4.21) is handled by Taylor
on dyadic subintervals (4.23) with 2b/(w1 (x+An)) -- that is where polynomial weights x^r enter.
So: polynomial (Chebyshev) approximation of K is only justified for omega bounded away from 0 and 1
(|u| <= 1/2 - margin).  Near the ends the right object is the explicit Mordell/Watson series
`halfApprox` (MordellSeries/MordellHalfFixedPoint): each term is exp(linear/quadratic in u), i.e. in x,
which is a (complex-slope) quadPhase integrand, not a polynomial weight.
Plan: (A) middle band omega in [margin, 1-margin]: current Chebyshev chain (done);
(B) end bands: expand `halfApprox` terms as x-exponentials and feed Lemma 5.5 with complex linear
phase (needs quadPhase with complex alpha: check QuadOuter* generality) -- NOT started.

### Why the edge is genuinely singular (checked in the repo)
halfApprox = 2 sum_{l<K} (-1)^l E(sigma, u+(2l+1)/2) + R, with E(sigma,v) = int_0^inf exp(-pi sigma y^2 -
2 pi v theta y) dy ~ 1/rate(v) = 1/(2 pi v theta) (Watson series in `watsonApprox`, leading term 1/rate).
So K(u) has a near-pole 1/(2 pi theta (u+1/2)) at the l=0 term (and the mirror one at u->+1/2) for small sigma:
this is why no sigma-uniform polynomial bound exists as |u| -> 1/2.  The fix is to peel the l=0 (and
mirror) Watson terms analytically, i.e. approximate the SMOOTH remainder K(u) - 2 (E(u+1/2)+..) by
Chebyshev (analytic in a wider strip, to be proven) and keep the explicit 1/rate-type singular piece as a
rational weight in x (Hiary's (4.21)/(4.23) Taylor on dyadic subintervals handles exactly 1/(x+An)).
Next concrete lemma to prove: sigma-uniform bound for M0(u) - 2 conj-theta-weighted E(sigma,u+1/2) on a
strip reaching past u=-1/2.

## 2026-12-24 (night 2): middle-band chain complete; size accounting caveat
Done: QuadPieceSplit (recentre + equal pieces), QuadOuterPieces (`outer_pieces_glue`),
MordellPhase2Pieces (`mordell_outer_pieces_middle`: error N(12(8/c0)2^-n + 2n 2^-p) h K^(j+1)),
MordellPhase2Size (`piece_combination_size`: |sum_r Q.coeff r/h^r quadPowInt r j| <= S(15M(L/2)^n+3 d L^n)
given quadPowInt r j <= B_r <= S h^r).
CAVEAT (checked against (4.16),(4.24)-(4.25) of 0711.5005): beta = alpha_2 only satisfies 1/K^3 <= |alpha_2|,
so T = theta/(2 beta) can be ~K^3, and the powBound recursion has growth factor (A+T rho)/h per degree.
Over n = O(log 1/eps) = O(log K) degrees this gives S ~ (K^3 rho/h)^n = K^{O(log K)}, i.e. QUASI-polynomial,
not polylog.  So the crude `powBound` size route cannot be the final accounting; Hiary avoids it by Taylor
on dyadic subintervals (4.23), where the 1/(An)^r factors make successive terms decay.  The error theorems
above are unaffected (they do not use S); only the COST/size bound needs the dyadic refinement.

### Correction to the size caveat (re-read (4.19)-(4.23))
Hiary DOES use plain x^r weights with r <= 1000 nu(K,eps) = O(log K) on pieces [w,z) (4.20),(4.22), "by a
direct application of lemma 5.5"; only (4.21) needs the dyadic Taylor (4.23).  So the middle-band route is
Hiary's route.  The size bound S ~ (K^3 rho/h)^n = K^{O(log K)} = 2^{O(log^2 K)} costs only O(log^2 K) EXTRA
BITS of working precision (recurrence amplification), i.e. polylog bit cost, not a quasi-polynomial
operation count.  So the caveat is benign for the bit-cost model: carry a precision term
p_extra = O(n log K) in the cost accounting.  `DyadicTaylor` (1/(A+x) Taylor) is then only needed for
the (4.21) boundary terms.

## 2026-12-24: Phase 1 (4.5)-(4.9) closed chain (Claude)

New files (all built clean, 0 sorry, in the umbrella): `CubicPhase1Step` (halving identity (4.6)),
`CubicPhase1Integral`, `CubicPhase1Recursion` (S2 recursion (4.7) with S1/S3/S4 pieces),
`CubicPhase1Iterate` (unroll r levels), `CubicPhase1Stop` (N_m, c_m, alpha_m bookkeeping),
`CubicPhase1Exists` (stop exists within log2 K steps, cN^2 <= 2/Lambda), `CubicPhase1Ranges` ((4.9)
ranges, non-boundary stop), `CubicPhase1Boundary` (N_m < Lambda via Lemma 5.3 near regime),
`CubicPhase1EM` + `CubicPhase1Levels` (EM step for general continuous G; integrability discharged;
per-level EM hypotheses for Lambda >= 48), `CubicPhase1Rescale` (slope-alpha -> l53Obj),
`CubicPhase1EMEndpoints` / `CubicPhase1EMApprox` (endpoint decomposition and error propagation for
arbitrary continuous G, generated from the slope-one files), `CubicPhase1Piece`, `CubicPhase1Level`,
`CubicPhase1Bridge` (level theorems with all side conditions discharged; `phase1_total_normalized`),
`CubicPhase1Stop2` (boundary stop: main m = sum of boundary integrals).

Still open for Phase 1: (a) evaluator data per piece (T from lemma53_closed via weighted_rescale; Lead
from the Lemma 5.5 Airy/Mordell chain), (b) parameter choices eps, M, eta, delta per level and the
hLambda condition 4M+j <= K/4, (c) cost accounting (O(log K) levels x O(nu) terms), (d) instantiating
V k in the boundary stop with the real nearEval sums.  Audit estimate for the middle modes overall:
~55% by effort / ~70% by statement count; the remaining weight is the cost field of
MidEvaluatorFamily, the edge bands, Lemma 5.6 and global assembly.

### Lemma 5.3 as formalized covers only short sums in its closed-parameter form (2026-12-24)

`lemma53_closed` (explicit `nearKb/nearDb/nearEb` sizes, hence the cost ledger `CubicLemma53Cost`)
needs `s + 1 <= l + 1` where `F = quadSumF (s+1) ..`, i.e. the quadratic sum length `s+1` is at most the
weight degree `l + 1`.  The Phase 1 pieces integrate `F(K_i; a, b; alpha_i x)` with `K_i` up to `K`
terms and weights `l <= 2M = O(log K)`, so that closed form does NOT apply there.  What does apply is
the existential `lemma53_near_accuracy` / `boundary_near_accuracy` (no `s <= l`; `K >= s` only), which is
what `phase1_main_boundary_nearEval` uses.  Consequently the cost field for the Phase 1 endpoint tables
`T` is genuinely open: Hiary's "O(nu) weighted quadratic sums evaluated by Theorem 2.1" has to be
expressed through `QuadraticPrefixMoment` + the quadratic evaluator with explicit counts, not through
`CubicLemma53Cost`.  Accuracy of `T` is fine (`CubicPhase1Table` + `lemma53_near_accuracy`).

### Where the Phase 1 Lead really meets Lemma 5.5 (paper check, 2026-12-24)

Paper 0711.5005 §4.3 (4.15)-(4.18) and Lemma 5.5 (5.21): the integral handled by Lemma 5.5 is
`(1/K1^j) ∫_0^K1 y^j e(c y^3 + eta y) ∫_0^w e((alpha - theta y) x - beta x^2) dx dy`, i.e. the x-integral
carries a *Gaussian* factor `e(-beta x^2)`.  It arises only AFTER the second phase has applied the
quadratic-reciprocity step (4.13) m0 times to `F(K; a0 + alpha0 x, b0)`, producing terms
`D_l e(-alpha_{1,l} x - alpha_{2,l} x^2) R(K_l, a_l + alpha_l x, b_l)`.  The linear-phase expansion
`l53G_quadSumF_expand` (CubicPhase1Expand) matches (4.17) only at m0 = 0 (alpha_2 = 0, short sum,
boundary C2), where Lemma 5.5 is used term by term; the formalization instead uses Lemma 5.3 near
accuracy there, which is fine.  For the main loop (C1 fails, K_m0 > Lambda) the Lead must be produced by
iterating the reciprocity step on G0 = F(K; a + alpha x, b) BEFORE any x-expansion; the resulting
Lemma 5.5 integrals have beta = alpha_{2,m0}.  The existing Phase 2 files (`quadOuterTermLin`,
`Lemma55*`) are the right target; the missing glue is the (4.13)-(4.16) iteration with its D_l,
alpha_{1,l}, alpha_{2,l} bookkeeping and stopping rule C1-C3 (not yet formalized), plus the remainders R_m.


## 4/15 material and this plan

No work package in this plan uses the 4/15 files. The only contact is a cross-check: `old_notes/4-15_proof_ledger.md` §10.29 shows a direct Hiary Theorem 2.2 call needs the raw cubic coefficient $c\le K^{-2}$; confirm `PaperCubicAccuracy` and the mid-band parameters encode that condition. The reuse plan for the forest, column split and exact identities is in `3-10_4-15_reuse_plan.md`.
