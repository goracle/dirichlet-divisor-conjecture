import DirichletDivisor.Sladkey.WeightedHstep

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- The first Riesz mean is the partial sum of the divisor summatory function:
`W(n) - W(n-1) = ∑_{m ≤ n} d(m)` for `n ≥ 1`, where
`W(n) = ∑_{m ≤ n} d(m) (n+1-m)`. -/
theorem weightedDivisorTarget_sub (n : ℕ) (hn : 1 ≤ n) :
    weightedDivisorTarget n - weightedDivisorTarget (n - 1) =
      ∑ m ∈ Finset.Icc 1 n, (d m : ℝ) := by
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  unfold weightedDivisorTarget
  simp only [Nat.add_sub_cancel]
  rw [Finset.sum_Icc_succ_top (by omega : 1 ≤ k + 1)]
  have : ∀ m ∈ Finset.Icc 1 k,
      (d m : ℝ) * (((k + 1 : ℕ) : ℝ) + 1 - m) =
        (d m : ℝ) * (((k : ℕ) : ℝ) + 1 - m) + (d m : ℝ) := by
    intro m _; push_cast; ring
  rw [Finset.sum_congr rfl this, Finset.sum_add_distrib,
    Finset.sum_Icc_succ_top (by omega : 1 ≤ k + 1)]
  push_cast
  ring

/-- The divisor summatory function `D(n) = ∑_{m ≤ n} d(m)` is the difference of two
default weighted evaluations, each correct and of `Θ(n^(1/3) log n)` cost (for `n - 1`
beyond the explicit threshold). -/
theorem divisorSummatory_correct_and_theta (n : ℕ) (hn : (13704804 : ℕ) ^ 3 + 1 ≤ n) :
    ((weightedEvaluateDefault n : ℝ) - (weightedEvaluateDefault (n - 1) : ℝ) =
        ∑ m ∈ Finset.Icc 1 n, (d m : ℝ)) ∧
      ((6 / 25 : ℝ) * Real.sqrt (1 / 3702 : ℝ) / 96) * (n - 1 : ℕ) ^ (1 / 3 : ℝ) *
          Real.log (n - 1 : ℕ) ≤ weightedEvaluateDefaultOperationCount (n - 1) ∧
      weightedEvaluateDefaultOperationCount n +
          weightedEvaluateDefaultOperationCount (n - 1) ≤
        2 * (((77 / 3 : ℝ) +
          (7 / 6 * (4.8 / ((1 / 3700 : ℝ) * Real.sqrt 7))) + 8) *
          (n : ℝ) ^ (1 / 3 : ℝ) * Real.log n) := by
  have h1 : (13704804 : ℕ) ^ 3 ≤ n := by omega
  have h2 : (13704804 : ℕ) ^ 3 ≤ n - 1 := by omega
  have hc1 := weightedEvaluateDefault_correct_and_theta n h1
  have hc2 := weightedEvaluateDefault_correct_and_theta (n - 1) h2
  refine ⟨?_, hc2.2.1, ?_⟩
  · rw [hc1.1, hc2.1]
    exact weightedDivisorTarget_sub n (by omega)
  · have hmono : ((77 / 3 : ℝ) +
          (7 / 6 * (4.8 / ((1 / 3700 : ℝ) * Real.sqrt 7))) + 8) *
          ((n - 1 : ℕ) : ℝ) ^ (1 / 3 : ℝ) * Real.log (n - 1 : ℕ) ≤
        ((77 / 3 : ℝ) +
          (7 / 6 * (4.8 / ((1 / 3700 : ℝ) * Real.sqrt 7))) + 8) *
          (n : ℝ) ^ (1 / 3 : ℝ) * Real.log n := by
      have hpos : (0 : ℝ) < ((n - 1 : ℕ) : ℝ) := by
        have : 0 < n - 1 := by omega
        exact_mod_cast this
      have hle : ((n - 1 : ℕ) : ℝ) ≤ (n : ℝ) := by exact_mod_cast Nat.sub_le n 1
      have hK : (0 : ℝ) ≤ (77 / 3 : ℝ) +
          (7 / 6 * (4.8 / ((1 / 3700 : ℝ) * Real.sqrt 7))) + 8 := by positivity
      have hr := Real.rpow_le_rpow hpos.le hle (by norm_num : (0 : ℝ) ≤ 1 / 3)
      have hl := Real.log_le_log hpos hle
      have hrn : 0 ≤ ((n - 1 : ℕ) : ℝ) ^ (1 / 3 : ℝ) := by positivity
      have hln : 0 ≤ Real.log ((n - 1 : ℕ) : ℝ) := Real.log_nonneg (by
        have : 1 ≤ n - 1 := by omega
        exact_mod_cast this)
      calc _ = _ * ((n - 1 : ℕ) : ℝ) ^ (1 / 3 : ℝ) * Real.log ((n - 1 : ℕ) : ℝ) := rfl
        _ ≤ _ := by gcongr
    linarith [hc1.2.2, hc2.2.2]

end Sladkey
end DirichletDivisor
