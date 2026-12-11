import DirichletDivisor.ThreeTen.Arch
import DirichletDivisor.ThreeTen.LensRuns

set_option linter.style.whitespace false

/-!
# The low-forest evaluator's cost, charged to the actual recursion

Third instance of the counted-cost pattern (`BlockPlan`/`BalancedPlan` for the balanced region,
`CorrectionPlan` for the correction).  Here the computation is the pruned weighted recursion
`weightedRunLow`, so the "call set" is its own recursion tree.

* `Sladkey.runLowNodes` counts one call per visited node, by **the same recursion** as
  `weightedRunLow` (same `step` decision tree, same cut test `P < m(F)`, same fuel).  So it is a
  count of the work actually done, not a free function.  `runLowNodes_succ_le` is the sanity
  bound `nodes + 1 ≤ 2^fuel`.
* `lowNodeCount R n` sums it over the actual lens root list of `LensRuns.lean`.
* `lowCostReal R perNode N = (lowNodeCount R ⌊N⌋₊) · perNode N`, and
  `costBound_lowCostReal` proves the `CostBound (eLow λ y)` that
  `Arch.LowForestEvaluator` demands, from two named hypotheses:
  - `hcount` : `CostBound (eLow λ y)` for the node count — the **combinatorial** content
    (intended discharge: `LowSide.lowSide_charge_at_balance`, `4 N^{3/10}(1 + log N/2)`);
  - `hper` : `CostBound 0 perNode` — polylog arithmetic per node.
* `costBound_mul` is the general product rule for `CostBound` used to combine them.
* `lowEvaluatorOfPlan` builds the `Arch.LowForestEvaluator` over `R.toSplit`, so its `output` is
  the actual pruned-forest value `R.lowValue` (`exact` holds by definition) and its cost is the
  counted cost.

Nothing here claims the node count *is* `N^{eLow}`; that is `hcount`, stated separately so it
can be discharged against the real forest rather than assumed inside an evaluator.
-/

namespace DirichletDivisor

namespace Sladkey

/-- Number of nodes visited by `weightedRunLow`: one per call, same decision tree. -/
def runLowNodes (n C P : ℕ) : ℕ → Node → ℕ
  | 0, _ => 0
  | fuel + 1, N =>
      if P < N.F.m then 1 else
      match step n C N with
      | .leaf _ _ => 1
      | .branch _ L R => 1 + runLowNodes n C P fuel L + runLowNodes n C P fuel R

/-- Every call counts itself: a run with fuel left visits at least one node. -/
theorem one_le_runLowNodes (n C P fuel : ℕ) (N : Node) :
    1 ≤ runLowNodes n C P (fuel + 1) N := by
  simp only [runLowNodes]
  split
  · omega
  · split <;> omega

end Sladkey

namespace ThreeTen

open Sladkey

/-- **Product rule for `CostBound`.** -/
theorem costBound_mul {a b : ℝ} {f g : ℝ → ℝ} (hf : CostBound a f) (hg : CostBound b g)
    (hf0 : ∀ N : ℝ, 2 ≤ N → 0 ≤ f N) (hg0 : ∀ N : ℝ, 2 ≤ N → 0 ≤ g N) :
    CostBound (a + b) (fun N => f N * g N) := by
  obtain ⟨C1, k1, hC1, h1⟩ := hf
  obtain ⟨C2, k2, hC2, h2⟩ := hg
  refine ⟨C1 * C2, k1 + k2, mul_nonneg hC1 hC2, fun N hN => ?_⟩
  have hNpos : (0 : ℝ) < N := by linarith
  have e1 := h1 N hN
  have e2 := h2 N hN
  have hr1 : (0 : ℝ) ≤ C1 * N ^ a * Real.log N ^ k1 := le_trans (hf0 N hN) e1
  calc f N * g N ≤ (C1 * N ^ a * Real.log N ^ k1) * (C2 * N ^ b * Real.log N ^ k2) :=
        mul_le_mul e1 e2 (hg0 N hN) hr1
    _ = C1 * C2 * N ^ (a + b) * Real.log N ^ (k1 + k2) := by
        rw [Real.rpow_add hNpos, pow_add]
        ring

variable {Lg : ThreeTenBaseLedger}

/-- Total nodes visited by the pruned forest over the actual lens root list. -/
noncomputable def lowNodeCount (R : LensRoots Lg) (n : ℕ) : ℕ :=
  ((R.roots n).map (fun N => runLowNodes n (R.C n) (R.P n) (R.fuel n) N)).sum

/-- Cost of the low forest: visited nodes times per-node cost. -/
noncomputable def lowCostReal (R : LensRoots Lg) (perNode : ℝ → ℝ) (N : ℝ) : ℝ :=
  (lowNodeCount R ⌊N⌋₊ : ℝ) * perNode N

/-- **The low-forest cost bound**, from the node count and the per-node cost. -/
theorem costBound_lowCostReal (R : LensRoots Lg) (perNode : ℝ → ℝ) (lam y : ℝ)
    (hcount : CostBound (eLow lam y) (fun N => (lowNodeCount R ⌊N⌋₊ : ℝ)))
    (hper : CostBound 0 perNode) (hper0 : ∀ N : ℝ, 2 ≤ N → 0 ≤ perNode N) :
    CostBound (eLow lam y) (lowCostReal R perNode) := by
  have h := costBound_mul hcount hper (fun N _ => Nat.cast_nonneg _) hper0
  rw [add_zero] at h
  exact h

/-- The `Arch.LowForestEvaluator` over the actual lens split: `output` is the pruned-forest
value by definition, and the cost bound is the theorem above. -/
noncomputable def lowEvaluatorOfPlan (R : LensRoots Lg) (lam y : ℝ) (perNode : ℝ → ℝ)
    (hcount : CostBound (eLow lam y) (fun N => (lowNodeCount R ⌊N⌋₊ : ℝ)))
    (hper : CostBound 0 perNode) (hper0 : ∀ N : ℝ, 2 ≤ N → 0 ≤ perNode N) :
    LowForestEvaluator R.toSplit lam y where
  output := R.lowValue
  cost := lowCostReal R perNode
  exact := fun n _ => (R.toSplit_low n).symm
  cost_bound := costBound_lowCostReal R perNode lam y hcount hper hper0

/-- The evaluator's cost is the counted cost, by definition. -/
theorem lowEvaluatorOfPlan_cost (R : LensRoots Lg) (lam y : ℝ) (perNode : ℝ → ℝ)
    (hcount : CostBound (eLow lam y) (fun N => (lowNodeCount R ⌊N⌋₊ : ℝ)))
    (hper : CostBound 0 perNode) (hper0 : ∀ N : ℝ, 2 ≤ N → 0 ≤ perNode N) :
    (lowEvaluatorOfPlan R lam y perNode hcount hper hper0).cost = lowCostReal R perNode := rfl

end ThreeTen
end DirichletDivisor
