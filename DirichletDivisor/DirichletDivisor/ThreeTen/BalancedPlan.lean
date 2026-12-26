import DirichletDivisor.ThreeTen.Arch
import DirichletDivisor.ThreeTen.BlockPlan

set_option linter.style.whitespace false

/-!
# The balanced evaluator's cost field, derived instead of assumed

`Arch.lean`'s `BalancedEvaluator` carries `cost_bound : CostBound (eBal β γ lam) cost` as a
*field*: an instantiation may pick `cost := fun _ => 0` and satisfy it, so the exponent theorem
does not actually charge the balanced work.  This file closes that hole for the balanced region.

The cost function is no longer free: it is `planCostReal`, the total cost of the explicit call
set `BlockPlan.blockIndex` (one degree-6 block sum per call).  Its `CostBound` is **proved**
(`costBound_planCostReal`) from

* `BlockPlan.card_blockIndex_general` — the call count `≤ 3 N^{1/14} M^{4/7}(log₂ M + 1)`,
  itself proved from `Finset.card`; and
* `BlockPlan.FastBlocks` — the one named per-call hypothesis (an open research primitive,
  `notes/old_notes/3-10_balanced_1d.md` §G–§I), quantified over the cost function rather than supplied
  with the data.

`balancedEvaluatorOfPlan` then builds a `BalancedEvaluator` at `(β, γ) = (1/14, 4/7)` whose cost
is this counted cost.  At `lam = 3/10` that is exactly the `3/10` balanced exponent
(`BalancedExponents.blockPlan_exponent`), so `threeTen_of_plan` records the overall `eArch` value.

**Still a field, deliberately:** `accuracy`.  That the block outputs sum to
`BalancedTransfer.target` within the stated error is the analytic obligation (Taylor remainder at
these block lengths, plus the region boundary); it is not proved here.  So this file makes the
*speed* half of the balanced region honest, not the correctness half.
-/

namespace DirichletDivisor
namespace ThreeTen

open BlockPlan

/-- Five nonnegative factors, each increased. -/
private theorem five_mul_le {a b c d e a' b' c' d' e' : ℝ}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hd : 0 ≤ d) (he : 0 ≤ e)
    (ha' : a ≤ a') (hb' : b ≤ b') (hc' : c ≤ c') (hd' : d ≤ d') (he' : e ≤ e') :
    a * b * c * d * e ≤ a' * b' * c' * d' * e' := by
  have ha0 : 0 ≤ a' := le_trans ha ha'
  have hb0 : 0 ≤ b' := le_trans hb hb'
  have hc0 : 0 ≤ c' := le_trans hc hc'
  have hd0 : 0 ≤ d' := le_trans hd hd'
  have hab : a * b ≤ a' * b' := mul_le_mul ha' hb' hb ha0
  have habc : a * b * c ≤ a' * b' * c' := mul_le_mul hab hc' hc (mul_nonneg ha0 hb0)
  have habcd : a * b * c * d ≤ a' * b' * c' * d' :=
    mul_le_mul habc hd' hd (mul_nonneg (mul_nonneg ha0 hb0) hc0)
  exact mul_le_mul habcd he' he (mul_nonneg (mul_nonneg (mul_nonneg ha0 hb0) hc0) hd0)

/-- `log₂ M + 1 ≤ 3 log N` whenever `M ≤ N` and `N ≥ 2` (real `N`). -/
theorem natLog_add_one_le_log (M : ℕ) (N : ℝ) (hN : 2 ≤ N) (hM : (M : ℝ) ≤ N) :
    (Nat.log 2 M : ℝ) + 1 ≤ 3 * Real.log N := by
  have hgt := Real.log_two_gt_d9
  have hs0 : (0 : ℝ) < Real.log 2 := by linarith
  have hlogN : Real.log 2 ≤ Real.log N := Real.log_le_log (by norm_num) hN
  have hlogM : Real.log M ≤ Real.log N := by
    rcases Nat.eq_zero_or_pos M with h0 | hpos
    · subst h0
      simp only [Nat.cast_zero, Real.log_zero]
      linarith
    · exact Real.log_le_log (by exact_mod_cast hpos) hM
  have hnl : (Nat.log 2 M : ℝ) ≤ Real.logb 2 M := by
    exact_mod_cast Real.natLog_le_logb M 2
  have hdiv : Real.logb 2 M ≤ Real.log N / Real.log 2 := by
    unfold Real.logb
    exact div_le_div_of_nonneg_right hlogM hs0.le
  have hmul : Real.log N ≤ (3 * Real.log N - 1) * Real.log 2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hlogN) (by linarith : (0 : ℝ) ≤ 3 * Real.log 2 - 1),
      mul_nonneg hs0.le (by linarith : (0 : ℝ) ≤ Real.log 2 - 2 / 3)]
  have hkey : Real.log N / Real.log 2 ≤ 3 * Real.log N - 1 := (div_le_iff₀ hs0).mpr hmul
  linarith

/-- Cost of the block plan as a function of the real parameter `N`: the dual length in use at
`N` is `dual ⌊N⌋₊`. -/
noncomputable def planCostReal (blockCost : ℕ → ℕ → ℕ × ℕ × ℕ → ℝ) (dual : ℕ → ℕ) (N : ℝ) : ℝ :=
  planCost ⌊N⌋₊ (dual ⌊N⌋₊) (blockCost ⌊N⌋₊ (dual ⌊N⌋₊))

/-- The counted plan cost at one pair `(n, M)`, bounded by `N^{1/14} M^{4/7}` with
`M ≤ N^{1-2λ}`, i.e. by the balanced exponent `eBal (1/14) (4/7) λ`. -/
private theorem planCost_bound_aux (blockCost : ℕ → ℕ → ℕ × ℕ × ℕ → ℝ) (C₀ : ℝ) (k : ℕ)
    (hfast : FastBlocks blockCost C₀ k) (hC₀ : 0 ≤ C₀) (lam N : ℝ) (hlam : 0 ≤ lam)
    (n M : ℕ) (hN : 2 ≤ N) (hn2 : 2 ≤ n) (hnN : (n : ℝ) ≤ N) (hM1 : 1 ≤ M)
    (hMN : (M : ℝ) ≤ N ^ (1 - 2 * lam)) :
    planCost n M (blockCost n M) ≤
      9 * C₀ * N ^ (eBal (1 / 14) (4 / 7) lam) * Real.log N ^ (k + 1) := by
  have hNpos : (0 : ℝ) < N := by linarith
  have hN1 : (1 : ℝ) ≤ N := by linarith
  have hn1 : (1 : ℝ) ≤ (n : ℝ) := by
    have : (1 : ℕ) ≤ n := le_trans (by norm_num) hn2
    exact_mod_cast this
  have hn0 : (0 : ℝ) < (n : ℝ) := by linarith
  have hLN0 : (0 : ℝ) ≤ Real.log N := Real.log_nonneg hN1
  have hLn0 : (0 : ℝ) ≤ Real.log (n : ℝ) := Real.log_nonneg hn1
  have hMNle : (M : ℝ) ≤ N := by
    refine le_trans hMN ?_
    calc N ^ (1 - 2 * lam) ≤ N ^ (1 : ℝ) :=
          Real.rpow_le_rpow_of_exponent_le hN1 (by linarith)
      _ = N := Real.rpow_one N
  have h2 : ((n : ℝ)) ^ (1 / 14 : ℝ) ≤ N ^ (1 / 14 : ℝ) :=
    Real.rpow_le_rpow (Nat.cast_nonneg n) hnN (by norm_num)
  have h3 : ((M : ℝ)) ^ (4 / 7 : ℝ) ≤ N ^ ((4 / 7) * (1 - 2 * lam)) := by
    calc ((M : ℝ)) ^ (4 / 7 : ℝ) ≤ (N ^ (1 - 2 * lam)) ^ (4 / 7 : ℝ) :=
          Real.rpow_le_rpow (Nat.cast_nonneg M) hMN (by norm_num)
      _ = N ^ ((1 - 2 * lam) * (4 / 7)) := (Real.rpow_mul hNpos.le _ _).symm
      _ = N ^ ((4 / 7) * (1 - 2 * lam)) := by rw [mul_comm]
  have h4 : ((Nat.log 2 M : ℝ)) + 1 ≤ 3 * Real.log N := natLog_add_one_le_log M N hN hMNle
  have h5 : Real.log (n : ℝ) ^ k ≤ Real.log N ^ k :=
    pow_le_pow_left₀ hLn0 (Real.log_le_log hn0 hnN) k
  calc planCost n M (blockCost n M)
      ≤ 3 * C₀ * (n : ℝ) ^ (1 / 14 : ℝ) * (M : ℝ) ^ (4 / 7 : ℝ) * ((Nat.log 2 M : ℝ) + 1) *
          Real.log (n : ℝ) ^ k := planCost_general blockCost C₀ k hfast hC₀ n M hn2 hM1
    _ ≤ 3 * C₀ * N ^ (1 / 14 : ℝ) * N ^ ((4 / 7) * (1 - 2 * lam)) * (3 * Real.log N) *
          Real.log N ^ k :=
        five_mul_le (by linarith) (Real.rpow_nonneg (Nat.cast_nonneg n) _)
          (Real.rpow_nonneg (Nat.cast_nonneg M) _) (by positivity) (pow_nonneg hLn0 k)
          le_rfl h2 h3 h4 h5
    _ = 9 * C₀ * N ^ (eBal (1 / 14) (4 / 7) lam) * Real.log N ^ (k + 1) := by
        unfold eBal
        rw [Real.rpow_add hNpos]
        ring

/-- **The balanced cost bound, proved.**  The plan's cost satisfies the `CostBound` required by
`Arch.BalancedEvaluator` at `(β, γ) = (1/14, 4/7)` — from the proved call count and the named
per-call hypothesis `FastBlocks` alone. -/
theorem costBound_planCostReal (blockCost : ℕ → ℕ → ℕ × ℕ × ℕ → ℝ) (C₀ : ℝ) (k : ℕ)
    (hfast : FastBlocks blockCost C₀ k) (hC₀ : 0 ≤ C₀) (lam : ℝ) (hlam : 0 ≤ lam)
    (dual : ℕ → ℕ) (hdual1 : ∀ n : ℕ, 1 ≤ dual n)
    (hdual : ∀ N : ℝ, 2 ≤ N → (dual ⌊N⌋₊ : ℝ) ≤ N ^ (1 - 2 * lam)) :
    CostBound (eBal (1 / 14) (4 / 7) lam) (planCostReal blockCost dual) := by
  refine ⟨9 * C₀, k + 1, by linarith, fun N hN => ?_⟩
  have hNpos : (0 : ℝ) < N := by linarith
  have hn2 : 2 ≤ ⌊N⌋₊ := (Nat.le_floor_iff' (by norm_num)).mpr (by exact_mod_cast hN)
  have hnN : ((⌊N⌋₊ : ℝ)) ≤ N := Nat.floor_le hNpos.le
  unfold planCostReal
  exact planCost_bound_aux blockCost C₀ k hfast hC₀ lam N hlam ⌊N⌋₊ (dual ⌊N⌋₊) hN hn2 hnN
    (hdual1 ⌊N⌋₊) (hdual N hN)

/-- **A balanced evaluator whose cost is the counted block plan.**  Only `accuracy` is supplied as
data; the cost bound is the theorem above. -/
noncomputable def balancedEvaluatorOfPlan {Lg : ThreeTenBaseLedger} {S : LensSplit Lg}
    (T : BalancedTransfer S) (lam : ℝ) (hlam : 0 ≤ lam)
    (blockCost : ℕ → ℕ → ℕ × ℕ × ℕ → ℝ) (C₀ : ℝ) (k : ℕ)
    (hfast : FastBlocks blockCost C₀ k) (hC₀ : 0 ≤ C₀)
    (dual : ℕ → ℕ) (hdual1 : ∀ n : ℕ, 1 ≤ dual n)
    (hdual : ∀ N : ℝ, 2 ≤ N → (dual ⌊N⌋₊ : ℝ) ≤ N ^ (1 - 2 * lam))
    (out err : ℕ → ℝ)
    (hacc : ∀ n : ℕ, Lg.N0 ≤ (n : ℝ) + 1 → |out n - T.target n| ≤ err n) :
    BalancedEvaluator T lam (1 / 14) (4 / 7) where
  output := out
  error := err
  cost := planCostReal blockCost dual
  accuracy := hacc
  cost_bound := costBound_planCostReal blockCost C₀ k hfast hC₀ lam hlam dual hdual1 hdual

/-- The cost of such an evaluator is the plan cost, by definition — not a free field. -/
theorem balancedEvaluatorOfPlan_cost {Lg : ThreeTenBaseLedger} {S : LensSplit Lg}
    (T : BalancedTransfer S) (lam : ℝ) (hlam : 0 ≤ lam)
    (blockCost : ℕ → ℕ → ℕ × ℕ × ℕ → ℝ) (C₀ : ℝ) (k : ℕ)
    (hfast : FastBlocks blockCost C₀ k) (hC₀ : 0 ≤ C₀)
    (dual : ℕ → ℕ) (hdual1 : ∀ n : ℕ, 1 ≤ dual n)
    (hdual : ∀ N : ℝ, 2 ≤ N → (dual ⌊N⌋₊ : ℝ) ≤ N ^ (1 - 2 * lam))
    (out err : ℕ → ℝ)
    (hacc : ∀ n : ℕ, Lg.N0 ≤ (n : ℝ) + 1 → |out n - T.target n| ≤ err n) :
    (balancedEvaluatorOfPlan T lam hlam blockCost C₀ k hfast hC₀ dual hdual1 hdual
      out err hacc).cost = planCostReal blockCost dual := rfl

/-- **The architecture exponent with the counted balanced plan.**  At `λ = 3/10`, `y = 11/30`,
the plan's `(β, γ) = (1/14, 4/7)` gives overall exponent exactly `3/10`. -/
theorem threeTen_of_plan : eArch (3 / 10) (11 / 30) (1 / 14) (4 / 7) = 3 / 10 :=
  research_arch_exponent (1 / 14) (4 / 7) (by norm_num)

end ThreeTen
end DirichletDivisor
