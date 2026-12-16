import DirichletDivisor.FrequencyLocalized.Costs

set_option linter.style.whitespace false

/-!
# Counted plans: output and cost over one explicit call set

`CostBound a f` says only that the real function `f` is `O(N^a log^k N)`; attached to an
evaluator as a field it is satisfied by `f = 0`, so it charges nothing.  This file gives the
general repair used by `BlockPlan`/`BalancedPlan` (balanced region), `CorrectionPlan`
(correction) and `LowForestPlan` (low forest), in reusable form.

A `CountedPlan ι a` is an algorithm presented as

* `calls N` — an explicit `Finset ι` of primitive calls at scale `N`;
* `value N c` — what one call returns, and `callCost N c` — what one call costs;
* `perCall` — a per-call cost envelope, with `hcall` saying every call of the plan respects it;
* `hcount : CostBound a (card ∘ calls)` — how many calls there are, the combinatorial content;
* `hper : CostBound 0 perCall` — polylog per call.

Then `output` and `cost` are sums over **the same** call set (`output` at scale `n + 1`, `cost`
at scale `N`), and `cost_bound : CostBound a cost` is a *theorem* (`costBound_mul` here plus
`Costs.costBound_of_le`), not a field.  What an instantiation must supply is a concrete `calls` with a
proved cardinality bound and a named per-call primitive — never a cost function of its choosing.
-/

namespace DirichletDivisor
namespace ThreeTen

/-- **Product rule for `CostBound`**: exponents add, polylog powers add. -/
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

/-- An algorithm as an explicit set of primitive calls: its output and its cost are sums over
the same call set, and its cost exponent is `a`. -/
structure CountedPlan (ι : Type*) (a : ℝ) where
  /-- The primitive calls made at scale `N`. -/
  calls : ℝ → Finset ι
  /-- What one call returns. -/
  value : ℝ → ι → ℝ
  /-- What one call costs. -/
  callCost : ℝ → ι → ℝ
  /-- Per-call cost envelope. -/
  perCall : ℝ → ℝ
  hcall : ∀ N : ℝ, 2 ≤ N → ∀ c ∈ calls N, callCost N c ≤ perCall N
  hperNonneg : ∀ N : ℝ, 2 ≤ N → 0 ≤ perCall N
  /-- The call count — the combinatorial content of the plan. -/
  hcount : CostBound a (fun N => ((calls N).card : ℝ))
  /-- Polylog work per call. -/
  hper : CostBound 0 perCall

namespace CountedPlan

variable {ι : Type*} {a : ℝ} (P : CountedPlan ι a)

/-- The assembled output at `N = n + 1`: one term per call. -/
noncomputable def output (n : ℕ) : ℝ :=
  ∑ c ∈ P.calls ((n : ℝ) + 1), P.value ((n : ℝ) + 1) c

/-- The plan's cost: the same call set as `output`. -/
noncomputable def cost (N : ℝ) : ℝ :=
  ∑ c ∈ P.calls N, P.callCost N c

theorem cost_le_card (N : ℝ) (hN : 2 ≤ N) :
    P.cost N ≤ ((P.calls N).card : ℝ) * P.perCall N := by
  unfold cost
  calc ∑ c ∈ P.calls N, P.callCost N c ≤ ∑ _c ∈ P.calls N, P.perCall N :=
        Finset.sum_le_sum (P.hcall N hN)
    _ = ((P.calls N).card : ℝ) * P.perCall N := by
        rw [Finset.sum_const, nsmul_eq_mul]

/-- **The plan's cost bound is a theorem**, from the call count and the per-call envelope. -/
theorem cost_bound : CostBound a P.cost := by
  have hmul := costBound_mul P.hcount P.hper (fun _ _ => Nat.cast_nonneg _) P.hperNonneg
  rw [add_zero] at hmul
  exact costBound_of_le hmul (fun N hN => P.cost_le_card N hN)

end CountedPlan


/-- A counted plan with a general per-call exponent. This is the right
interface when the primitive costs N^(b) times a polylogarithm rather than
being polylogarithmic itself. The total exponent is the sum of the call-count
exponent and the per-call exponent. -/
structure ExponentCountedPlan (ι : Type*) (a b : ℝ) where
  /-- The primitive calls made at scale N. -/
  calls : ℝ → Finset ι
  /-- What one call returns. -/
  value : ℝ → ι → ℝ
  /-- What one call costs. -/
  callCost : ℝ → ι → ℝ
  /-- Per-call cost envelope. -/
  perCall : ℝ → ℝ
  hcall : ∀ N : ℝ, 2 ≤ N → ∀ c ∈ calls N, callCost N c ≤ perCall N
  hperNonneg : ∀ N : ℝ, 2 ≤ N → 0 ≤ perCall N
  /-- The number of calls. -/
  hcount : CostBound a (fun N => ((calls N).card : ℝ))
  /-- The per-call cost, with no assumption that it is polylogarithmic. -/
  hper : CostBound b perCall

namespace ExponentCountedPlan

variable {ι : Type*} {a b : ℝ} (P : ExponentCountedPlan ι a b)

/-- The assembled output at N = n + 1: one term per call. -/
noncomputable def output (n : ℕ) : ℝ :=
  ∑ c ∈ P.calls ((n : ℝ) + 1), P.value ((n : ℝ) + 1) c

/-- The plan's cost: the same call set as its output. -/
noncomputable def cost (N : ℝ) : ℝ :=
  ∑ c ∈ P.calls N, P.callCost N c

theorem cost_le_card (N : ℝ) (hN : 2 ≤ N) :
    P.cost N ≤ ((P.calls N).card : ℝ) * P.perCall N := by
  unfold cost
  calc
    ∑ c ∈ P.calls N, P.callCost N c ≤ ∑ _c ∈ P.calls N, P.perCall N :=
      Finset.sum_le_sum (P.hcall N hN)
    _ = ((P.calls N).card : ℝ) * P.perCall N := by
      rw [Finset.sum_const, nsmul_eq_mul]

/-- The total plan cost has exponent a+b, proved from its call count and
per-call envelope rather than asserted as a structure field. -/
theorem cost_bound : CostBound (a + b) P.cost := by
  have hmul := costBound_mul P.hcount P.hper
    (fun _ _ => Nat.cast_nonneg _) P.hperNonneg
  exact costBound_of_le hmul (fun N hN => P.cost_le_card N hN)

end ExponentCountedPlan

end ThreeTen
end DirichletDivisor
