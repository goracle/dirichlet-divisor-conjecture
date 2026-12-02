# Roadmap: Sladkey vs Polymath for the plain divisor sum D(x) = Σ_{k≤x} τ(k)

Scope: the **unweighted** problem both papers address. The weighted (A078567) work is a
separate track and is not part of this comparison. Everything marked **[unverified]** is a
back-of-envelope derivation from reading the papers and the repo, not a checked fact.

## 0. Goal and what "equivalent" can mean

Sources:
- Sladkey, arXiv 1206.3369, successive approximation by Farey/Stern–Brocot cells. Claimed O(n^(1/3)).
- Polymath (Tao–Croot–Helfgott), arXiv 1009.3956, §2.1 "A refinement". Claimed O(x^(1/3+o(1))), and the paper only sketches it.
- Owner's result: Sladkey's control flow costs exactly Θ(n^(1/3) log n).

Three tiers, in increasing strength. Aim for T1 and T2; do not promise T3.

| Tier | Statement | Verdict |
|---|---|---|
| T0 | Both compute Σ⌊n/k⌋ | True but vacuous. Only a sanity corollary. |
| T1 | **Dictionary.** Polymath's per-block Dirichlet approximant (a, q) at column n₀ is the Farey pair of a Sladkey ancestor at the depth where the mediant product D crosses about n^(1/3). | Plausible. Needs numerics first. |
| T2 | **Cost.** Under one shared cost model, Polymath-§2.1 cost is Θ(x^(1/3) log x), same as Sladkey. | Plausible, needs an amortization lemma (see §3). |
| T3 | Block ↔ leaf bijection | Unlikely. Polymath blocks have width about Q per dyadic scale. Sladkey leaves have varying width and terminal/fallback kinds. |

Honest framing for any write-up: the theorem is about **our formalization of §2.1**, because the
paper leaves the per-block step at x^(o(1)). It is not about "Tao's method" in the abstract.

## 1. Facts about the two methods

**Polymath §2.1** (columns n ≤ √x, after the hyperbola identity D(x) = 2Σ_{n≤√x}⌊x/n⌋ − ⌊√x⌋²):
1. Split into dyadic ranges [A, 2A). Terms with A ≤ 100·x^(1/3) are summed one at a time (cost O(x^(1/3))).
2. Set Q = A·x^(-1/3). At a block start n₀ take Dirichlet's approximation x/n₀² = a/q + θ/(qQ), 1 ≤ q ≤ Q, gcd(a,q) = 1.
3. For n = n₀ + r, 0 ≤ r < q: ⌊x/n⌋ = ⌊x/n₀ − ar/q⌋ except for O(1) values of r, which are computed directly.
4. Because gcd(a,q) = 1, ar mod q permutes the residues, so Σ_r ⌊x/n₀ − ar/q⌋ = Σ_{i<q} ⌊x/n₀ − i/q⌋, which is closed form (Hermite's identity).
5. Blocks of total width about Q: about A/Q = x^(1/3) blocks per dyadic range.

**Sladkey** (Lean model in `Sladkey/Recursion.lean`, `Basic.lean`): Node = region w×h, offsets c₁, c₂, Farey pair F with a₁b₂ − a₂b₁ = 1. `step` strips, then ends in a terminal leaf, a fallback leaf, or a branch into `leftChild`/`rightChild` (mediant). `run` sums a `Tally`.

## 2. What is already proved in Lean (reuse, do not redo)

- `rootLoopSum_theta` (`SurvHexLoopTheta.lean`): unconditional Θ(n^(1/3) log n) for n ≥ (1.5625·10¹²)³. No `sorry`, no `axiom`.
- `rootLoopWeightedOperationSum_eq_rootLoopFullSum` (per `cuberoot/ROADMAP_weighted_correctness.md`): the cost model is the control flow of `run`, independent of the weights. So the Θ result is about the same recursion that plain Sladkey uses on each region.
- `hDL_of_roots_wide` (`SurvFinal.lean`): the node-product bound D > c·t at fallback nodes.

**Caveat to resolve in Stage 0.** The *root loop* in Lean (`rootLoopW/H/C1/C2`, `weighted_half_region`) is the weighted code's top-level decomposition. The plain-τ Sladkey top level may use a different set of root regions. The comparison needs the plain-τ top level pinned down. I have not read the algorithm section of Sladkey's paper closely, only the abstract and introduction.

## 3. Two derivations to test first **[unverified]**

**(a) Dictionary.** At column position about A the hyperbola slope is about n/A². For a node with mediant a₃/b₃ ≈ n/A², D = a₃b₃ ≈ (n/A²)·b₃². Then D ≳ n^(1/3) ⇔ b₃ ≳ A·n^(-1/3) = Q. So Sladkey's fallback threshold would coincide with Polymath's Q (up to constants and the axis convention).

**(b) Block count.** Σ over dyadic A from about 100x^(1/3) to √x of (A/Q) = x^(1/3) · (about (log₂ x)/6) = Θ(x^(1/3) log x). A naive per-block continued fraction adds another log (Helfgott's blog comment says log³). Matching Sladkey's exact bound needs **amortization**: consecutive blocks' approximants share a long Stern–Brocot prefix, which is what the tree traversal reuses. This lemma is the real content of T2. Note a curvature-optimal cover would give a geometric sum with no log, so the log comes from Polymath's choice Q ∝ A. Explaining why Sladkey's tree has the same log is part of the work, not an assumption.

## 4. Stages

### Stage 0. Pin the objects (no Lean)
- Read Sladkey §§2–4: the plain-τ top level and the exact termination rules.
- Write plain-τ Sladkey in Python next to `cuberoot/weighted_sladkey.py`, reusing its `_sr_local` control flow, with unit weights. Check against Σ⌊n/k⌋ for small n.
- Deliverable: `cuberoot/plain_sladkey.py` plus a one-page note stating the root regions.

### Stage 1. Numerical experiment (Python)
- `polymath_blocks.py`: implement §2.1 exactly (dyadic ranges, Q, continued-fraction approximant, block width, exceptional r). Verify the sum against Σ⌊x/n⌋.
- Measure: block count vs x^(1/3) log x; per-block Euclid steps (to see whether amortization is real).
- Measure the dictionary: for each Sladkey fallback leaf, compare its Farey denominator with A·n^(-1/3) at its column range. Report the ratio's spread.
- **Decision gate:** if (a) or (b) fails numerically, stop and report. Do not start Lean.

### Stage 2. Lean: Polymath block arithmetic (pure integer arithmetic)
File `Sladkey/PolymathBlocks.lean` (or a new `Polymath/` folder).
- Define dyadic ranges, Q, block list as a function of x. Natural numbers and integer floors only, no reals.
- Block count Θ(x^(1/3) log x) (this is Stage B of the earlier plan; easiest).
- Hermite identity for Σ_{i<q} ⌊y − i/q⌋ in integer form. Check whether Mathlib already has a form before proving it.

### Stage 3. Lean: Polymath correctness
- Dirichlet approximation in integers (Mathlib has real-valued versions; the Euclid/continued-fraction route may be easier to make computable and cost-countable).
- The "all but O(1) values of r" lemma with an explicit tolerance.
- Theorem: block sums add up to Σ_{A≤n<2A} ⌊x/n⌋.
- Difficulty: medium–high. The exceptional-r argument is where bookkeeping gets heavy.

### Stage 4. Lean: dictionary (T1)
- Relate the node column range (`c₁ + u`) to the slope n/u² in the `Farey` conventions of `Basic.lean`.
- State: fallback node with D > c·t ⇒ denominator b₃ ≥ c'·A·n^(-1/3), and the converse at the first depth where D crosses n^(1/3).
- Reuse `hDL_of_roots_wide`. Expect surprises in the axis swap (left vs right chain).

### Stage 5. Lean: cost comparison (T2)
- Shared cost model: ticks for Euclid steps plus closed-form evaluations, one per block.
- Prove the amortized prefix-sharing lemma, or state it as an explicit hypothesis and say so in the docstring.
- Theorem: Polymath cost = Θ(x^(1/3) log x), and = Θ(rootLoopSum) via the dictionary. Lower bound needs a modeling choice for per-block cost; state it.

## 5. Non-goals and things not to claim
- No claim that Polymath's x^(o(1)) is a log. The paper does not prove that.
- No claim of an exact leaf/block bijection.
- Do not use the weighted track's root loop as the Polymath comparison target unless Stage 0 shows it coincides with the plain-τ top level.

## 6. Lean conventions for this track
Plain header (imports, then `set_option linter.style.whitespace false`). Whole theorems, not snippets. `push Not at h`, never `push_neg`. Never name anything `H`. If `nlinarith` times out, isolate the inequality as a standalone lemma before raising heartbeats. No Lean in the assistant's container, so every file is unbuilt until the owner runs `lake build`.

## 7. Assumptions made (change any of these)
- The target is plain D(x), with the plain-τ top level to be pinned in Stage 0.
- Stages 0–1 come before any Lean.
- Success means T1 + T2 under an explicit, stated formalization of §2.1.
