import DirichletDivisor.Sladkey.SurvHexLoopFullLower

set_option linter.style.whitespace false

namespace DirichletDivisor
namespace Sladkey

/-- Total work over every root emitted by the modeled top-level loop. -/
noncomputable def rootLoopFullSum (n : ℕ) : ℝ :=
  ∑ s ∈ Finset.Icc 1 (rootLoopLastRoot n (rootLoopXMin n)),
    ((run n 10 (Nat.sqrt n)
      (mkRoot s (rootLoopW n s) (rootLoopH n s)
        (rootLoopC1 n s) (rootLoopC2 n s))).work : ℝ)

/-- `Ω(n^(1/3) · log n)` for the full root loop, for all `n ≥ (1.5625·10^12)^3`. -/
theorem rootLoopFullSum_lower :
    ∃ c : ℝ, 0 < c ∧ ∃ N0 : ℕ, ∀ n : ℕ, N0 ≤ n →
      c * (n : ℝ) ^ ((1 : ℝ) / 3) * Real.log n ≤ rootLoopFullSum n := by
  refine ⟨(3 / 10 : ℝ) * Real.sqrt (1 / 1250000 : ℝ) / 96,
    by positivity, 1562500000000 ^ 3, ?_⟩
  intro n hnN
  have hnR : ((1562500000000 : ℝ)) ^ 3 ≤ (n : ℝ) := by exact_mod_cast hnN
  have hn0 : (0 : ℝ) ≤ n := by
    have : (0 : ℝ) ≤ (1562500000000 : ℝ) ^ 3 := by positivity
    linarith
  set t : ℝ := (n : ℝ) ^ ((1 : ℝ) / 3) with htdef
  have ht0 : 0 ≤ t := by rw [htdef]; positivity
  have hcube : t ^ 3 = (n : ℝ) := by
    rw [htdef, ← Real.rpow_natCast, ← Real.rpow_mul hn0]
    norm_num
  have htLarge : (1562500000000 : ℝ) ≤ t := by
    by_contra hlt
    push Not at hlt
    have := pow_lt_pow_left₀ hlt ht0 (by norm_num : (3 : ℕ) ≠ 0)
    linarith
  unfold rootLoopFullSum
  exact sladkey_total_theta_root_surv_hex_loop_full_lower n t hcube.symm htLarge

end Sladkey
end DirichletDivisor
