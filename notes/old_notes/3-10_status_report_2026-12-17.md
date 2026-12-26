# Status report: deterministic N^{3/10+o(1)} divisor-sum formalization (2026-12-17, evening)

Written after a full green build. It is an independent re-assessment, not a copy of the roadmap, which is partly stale
(for example it still lists `SetupSourceInput` and the prepared-word lemmas as "awaiting build"; they are green).

## 0. Measured progress over the last 12 hours (added after review; supersedes the "45% -> 45%" impression)

Measured from git (2026-12-17 08:00 to 20:50 local): ~395 commits, 71 new Lean files, ~18.7k lines added.
- Factoring machine (`HighBand*`): 36 new files, ~11.2k lines. From a controller skeleton to: quotient source program with exact
  semantics and cost, syntax-tree compiler, complete source-execution simulation into the combined table, base-preserving lift,
  post-division terminal/even/odd compositions, arithmetic dispatch, dividend preparation, factor-save, alignment, width
  restoration, divisor transfer, and the live setup-snapshot theorem.
- Low-band evaluator (`Mordell*`, `Theta*`, `TruncatedThetaReduction`, `QuadraticPrefixMoment`, `FixedPoint*`, `Low*Instance`):
  ~27 new files, ~5.4k lines. Before today the quadratic prefix moments were only a *hypothesis* (`eval`); now there is an explicit
  real-valued evaluator (exact Kuznetsov/Mordell shortening recursion + explicit Mordell kernel with proved error) and
  `LowEvaluatorInstance` proves the low-band oracle error <= 1/N. This is a genuine replacement of Hiary's quadratic algorithm
  for the low band, not an adapter.
- Cubic (`Cubic*`): 8 new files, ~1.2k lines (EM, derivative/remainder bounds, decoupling, pointwise approximation).

Why the headline moved less than the volume of work suggests: the roadmap's table was **not** crediting the low-band evaluator
(its "Hiary evaluator" row stayed at 10-20% all day) and the biggest block by effort, the Hiary cubic evaluator, was barely
touched. Re-scoring each block with start-of-day vs now values (my weights, judgment calls):

| Block (weight) | start of day | now |
|---|---:|---:|
| Analytic reduction / forest / high-band identities (25) | ~88% | ~88% |
| High-band arithmetic ledger (6) | ~93% | ~93% |
| Factoring TM2 machine (14) | ~35% | ~65% |
| Low-band evaluator, accuracy + cost (12) | ~15% | ~62% |
| Hiary cubic evaluator (30) | ~7% | ~10% |
| Global assembly / axiom audit (15) | ~10% | ~10% |
| **Overall** | **~38%** | **~48% (range 45-52%)** |

So the day was worth about **+10 points**, mostly from the machine (+~5) and the low band (+~4.5). Sensitivity: the single biggest lever is
the weight of the Hiary block; at weight 20 instead of 30 the overall figure is ~52%, at 40 it is ~44%. The roadmap's 47% (written at
18:00) was roughly right for its time; there is no morning baseline in the roadmap to compare against, so the start-of-day figure above
is my reconstruction from the dated roadmap tables (machine 30-40%, evaluator 10-20%).

(The section 1 table below is the earlier, coarser version of this estimate and is superseded by this one.)

## 1. Bottom line

**Best-guess overall completion: about 45% (plausible range 38-50%)** of a complete, self-contained, end-to-end
deterministic N^{3/10+o(1)} formalization. The roadmap's own figure is 47% (45-50%); I land slightly lower because I weight
the Hiary cubic evaluator as the largest unfinished block and it has barely started on the executable side.

This is an effort-weighted estimate, not a file or declaration count. The mathematical reduction and cost accounting
are far ahead (80-90%); the executable proof is far behind.

| Block | My effort weight | My completion | Contribution |
|---|---:|---:|---:|
| Analytic reduction, frequency split, low-side Sladkey forest, small columns, high-band kernel and finite identities | 25 | ~88% | 22.0 |
| High-band arithmetic ledger + factoring TM2 machine | 20 | ~55% | 11.0 |
| Low-band evaluator (accuracy + cost) | 10 | ~60% | 6.0 |
| Mid-band (Hiary cubic) evaluator | 30 | ~15% | 4.5 |
| Global error/runtime assembly across five regimes, axiom audit | 15 | ~10% | 1.5 |
| **Total** | **100** | | **~45%** |

The weights are judgment calls. If Hiary's saddle-point / Airy machinery has to be built from scratch (section 4), the mid-band weight
should be higher and the total drops to ~38-40%. If the quadratic evaluator we already have can be reused for Hiary's
boundary integrals (section 4), the total moves toward 50%.

## 2. What the Lean code is (and is not)

About 625 Lean files, roughly 150k lines. Only part of this serves the 3/10 goal:

| Directory | Files | Lines | Role |
|---|---:|---:|---|
| `FrequencyLocalized/` | 142 | ~39.7k | **Active 3/10 work.** High band + factoring machine (`HighBand*`: 59 files, ~21k lines), band kernel/Poisson (`Band*`), low band (`Low*`, `Mordell*`, `Theta*`, `FixedPoint*`), mid band (`Cubic*`, `Mid*`), shared adapters. |
| `Sladkey/` | 217 | ~63k | Low-side forest / cube-root-type recursion. Used by the 3/10 plan for columns a > Y (roadmap: "validated for m_tree <= P"). |
| `ThreeTen/` | 88 | ~17k | Earlier 3/10 analytic material; shared prerequisites and legacy parts. |
| `Paired/`, `EndpointAlgebra/`, root modules | ~180 | ~31k | Earlier attempts and shared infrastructure (4/15 program, stationary-phase symbols, hyperbola/Fourier/B2 core). Some routes are retired and must not be extended: the lens (`hMid`/`R2`) route and the quartic dual-table (N^{5/14}) route are false or refuted. |

So a large share of the repository is either shared infrastructure, finished sub-results, or retired routes; it should not be read
as "% done = lines written". The active, goal-relevant frontier is `FrequencyLocalized/`.

## 3. Component by component

### 3.1 Analytic reduction, split, small columns, forest, high-band identities - ~88%
Done and green: the exact first-Riesz-mean reduction, B_2 expansion for small columns, the three-regime harmonic partition,
the high-band dyadic cutoff and Poisson identity, the kernel decay bound, the Poisson-to-integer-lattice identity,
interior/tail split, product-fiber identities, the tail bound <= 1/N, the factorization call count N^{3/10}(18 log^2 N+1),
the exponent arithmetic (1/15, 7/30, 3/10, 11/30). Open: final global assembly (section 3.5) and any small-column interface left over.

### 3.2 High-band arithmetic ledger + factoring machine - ~55%
- Ledger (divisor generation, quotient updates, schoolbook bit costs, band filters, one eventual balanced work theorem):
  ~90-95%. It is conditional on a per-call `Nat.minFac` time envelope.
- External input: the single-call `Nat.minFac` machine (Rudich-Rousseau) is machine-checked but AI-generated and not human-audited.
  It is a conditional hypothesis, not something we can eliminate. The repeated-call wrapper is ours to build.
- Machine (the large piece of recent effort): green are the combined finite TM2 table, restart controller, quotient source
  program with exact restoring-division semantics and cost bound, syntax-tree compiler, complete source-execution simulation,
  base-preserving lift, post-division terminal/even/odd branch compositions, arithmetic dispatch from `encodeNat`,
  factor-fit bound, dividend preparation, factor-save, alignment, width restoration, divisor transfer, and now the
  **setup snapshot theorem** (`SetupSourceInput`: the live stacks after the four setup phases satisfy the quotient program's
  source-input contract).
- Still missing for the machine: (a) compose the four setup *reachability traces* with the snapshot theorem and then
  with the post-division theorem into a single factor-round theorem; (b) derive the snapshot's boundary hypotheses from an
  actual minFac execution; (c) the factor-list / cofactor invariant across rounds tying output to `Nat.primeFactorsList`;
  (d) a timed (transition-count) bound; everything so far is untimed `Reaches`; (e) wrapper overhead.
  These are all substantial but are now "assembly" rather than "new idea" work.

### 3.3 Low band - ~60%
- Accuracy side is **closed with an explicit evaluator** (real-valued, noncomputable): Kuznetsov/Mordell exact shortening
  recursion (`thetaEval`), explicit Mordell-kernel approximation with parameters linear in p+L and proven error
  (`kernelApprox`, `thetaEval_kernelApprox_error`), the moment evaluator and the final oracle contract
  `LowEvaluatorFamily` with `oracle_error_le_inv`, `low_cost_le`.
- Cost side is **open**: `LowEvaluatorFamily.cost` is still an abstract hypothesis. Progress made today (all green):
  - Found and fixed a real gap: `thetaEvalAux` called the Mordell kernel even when the dual length was 0, so
    `kernelLog tau ~ log(1/tau)` could be unbounded. It now has a direct-sum branch when `2 n tau < 1`
    (error proof adapted, still green). With this, every kernel call has `kernelLog <= log2 n + 1`.
  - `LowEvaluatorTerms`: a series-term ledger and a cost recursion `thetaEvalCostAux` that mirrors `thetaEvalAux`
    branch-by-branch with the bound `thetaEvalCost <= n + (log2 n + 1) * levelTerms`; polylog form
    `4720 (2A+7)^2 (log2 N + 1)^3` terms when p <= A log N.
  - Caveats: it counts **series terms, not bit operations**; the per-level constants (4720, 2356) are my own hand
    bookkeeping of the parameter sizes, not derived from the definitions of `mordellKApprox`; and the direct-sum branch
    costs up to n at the top level if the normalised tau is below 1/(2n). **Whether that case occurs in the application
    (tau values come from the Taylor-block coefficients) is unchecked**; if it can, we need a lower bound on distance of tau from
    half-integers, or a separate small-tau method.
- Remaining: turn each term into certified fixed-point operations (`GFx`, `expI` exist and are green; need range reduction
  for arbitrary reals, Watson/entire series, sqrt/division), choose working precision, prove the bit bound, instantiate
  `hcost`. Substantial (several modules) but straightforward in kind.

### 3.4 Mid band (Hiary cubic) - ~15%
Contract layer is 100% (block expansions, coefficient/phase/endpoint adapters, accuracy ledgers). The evaluator itself:
- Done this week (all green, Cubic* modules): R3 table-budget bookkeeping; exact even/odd split; Euler-Maclaurin for the
  cubic phase on [0,K] with explicit derivative bounds, Bernoulli remainder bound (from Mathlib's Fourier expansion),
  numeric size theorem (`cubic_em_numeric`); the exact decoupling identity (3.16 of Hiary's paper); and the pointwise
  EM approximation `cubicSumW_eulerMaclaurin_approx`.
- Not done: boundary-term integrals via Hiary's quadratic algorithm (Lemma 5.3), the S2 saddle-point region with Airy integrals
  (Lemma 5.4), the six-variable table with FFT/interpolation, the full error analysis, and the cost proof.
- No exact Mordell-type cubic analogue exists (checked against Hiary 2017, arXiv 1707.03448: only asymptotic formulas with
  O(sqrt q log q) error), so the cubic step cannot be made algebraic like the quadratic one.
- Honest cautions:
  - Everything I know about Hiary's paper (arXiv 0711.5005) comes from tool-generated summaries of the PDF. I have not
    verified lemma statements line by line. A human read of Section 5 is needed before trusting the plan.
  - Roadmap item R1 (|q3| <= 2K vs Hiary's |q3| <= K): **resolved**; the half-split already in the repo repairs it. An earlier
    version of this report wrongly called it open. See `3-10_hiary_feasibility_assessment.md`.
  - Possible shortcut worth examining: the *quadratic* evaluator we built for the low band might serve as Hiary's Theorem 2.1 [Hi]
    ingredient for the boundary terms. Unchecked.
  - Tau Ceti has stationary-phase, interval arithmetic, radix-2 FFT algebra and Euler-Maclaurin, but no Airy function theory
    and no executable FFT layout; those would be new.

### 3.5 Global assembly and axiom audit - ~10%
Nothing yet combines all five regimes (small columns, low, mid, high, forest) into one theorem with one error budget and one
runtime bound, and the final `#print axioms` audit (including the external minFac hypothesis and paper-form hypotheses
currently carried as explicit assumptions) is not done. This is mostly bookkeeping but will surface mismatches in the interfaces
that individual modules cannot see, so I would not treat it as free.

## 4. Biggest risks, ranked

1. **Hiary cubic evaluator** - largest, least understood, and the plan rests on summaries of the paper (see the feasibility assessment).
2. **External single-call minFac theorem** - AI-generated, not human-audited; the whole 3/10 claim is conditional on it.
3. **Tiny-tau case in the low evaluator** - cost can degrade to n unless tau is separated from half-integers.
4. **Interface mismatches at assembly time** - many "paper-form" hypotheses are still hypotheses.
5. **Machine timing** - all trace results are untimed; the per-call time bound and wrapper overhead could be fiddly.

## 5. Suggested order after the flight

1. Low-band bit-cost: certified range reduction for `expI`, then Watson/Taylor series evaluators, then discharge `hcost`.
   Also settle the tiny-tau question from the application's actual tau values.
2. Factoring machine: compose setup traces + snapshot + post-division into one factor-round theorem; then the round invariant.
3. Decide the headline exponent (3/10 via Hiary vs ~11/36 via an elementary route); see `3-10_hiary_feasibility_assessment.md`.
4. Start a skeleton for global assembly early (statement with sorries for the pieces) so interface mismatches show up sooner.

## 6. Housekeeping notes

- The roadmap's live-checkpoint section is stale in small ways (see top of this note); the 47% there predates the green
  `SetupSourceInput` and the low-band cost work, and neither moves the total much.
- `LowEvaluatorTerms` and the `thetaEvalAux` change are listed in `FrequencyLocalized/README.md`; the plan note
  `notes/3-10_hiary_formalization_plan.md` has the cubic work-package status (sections 8-9.1).
