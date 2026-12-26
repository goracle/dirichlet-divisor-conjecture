module

public import DirichletDivisor.FrequencyLocalized.ThetaIterLemma55Match
public import DirichletDivisor.FrequencyLocalized.ThetaRemBound

@[expose] public section

set_option linter.style.whitespace false

/-!
# The norm of the schedule constant

`‖D_l‖ = (2|τ'_l|)^{-1/2}` and `n_{l+1} = ⌊2 n_l |τ'_l|⌋ ≤ 2 n_l |τ'_l|`, so
`‖schedD‖² · n_L ≤ n₀`.
-/

namespace DirichletDivisor
namespace ThreeTen

open Finset

theorem norm_recipLevel_D (d : RecipLevel) (s : RecipState) :
    ‖d.D s‖ = 1 / Real.sqrt (2 * |d.τ' s|) := by
  unfold RecipLevel.D
  rw [norm_div, unitPhase_norm, Complex.norm_real, Real.norm_eq_abs,
    abs_of_nonneg (Real.sqrt_nonneg _)]

theorem sched_D_norm_sq_mul_len_le (s0 : RecipState) (n0 : ℕ) (L : ℕ) :
    ‖schedD s0 L‖ ^ 2 * (schedLens s0 n0 L : ℝ) ≤ n0 := by
  induction L with
  | zero => simp [schedD, schedLens]
  | succ L ih =>
    set t : ℝ := |(schedLevel (schedStates s0 L)).τ' (schedStates s0 L)| with ht
    have hD : schedD s0 (L + 1) = schedD s0 L * (schedLevel (schedStates s0 L)).D (schedStates s0 L) := by
      unfold schedD; rw [Finset.prod_range_succ]
    have hlen : (schedLens s0 n0 (L + 1) : ℝ) ≤ 2 * (schedLens s0 n0 L : ℝ) * t := by
      show (schedLen (schedStates s0 L) (schedLens s0 n0 L) : ℝ) ≤ _
      exact Nat.floor_le (by positivity)
    rw [hD, norm_mul, norm_recipLevel_D, mul_pow]
    by_cases ht0 : t = 0
    · have : (schedLens s0 n0 (L + 1) : ℝ) ≤ 0 := by rw [ht0] at hlen; simpa using hlen
      have hn : (schedLens s0 n0 (L + 1) : ℝ) = 0 := le_antisymm this (Nat.cast_nonneg _)
      rw [hn]; simp
    · have htp : 0 < t := lt_of_le_of_ne (abs_nonneg _) (Ne.symm ht0)
      have hs : (1 / Real.sqrt (2 * t)) ^ 2 = 1 / (2 * t) := by
        rw [div_pow, Real.sq_sqrt (by positivity)]; simp
      rw [hs]
      calc ‖schedD s0 L‖ ^ 2 * (1 / (2 * t)) * (schedLens s0 n0 (L + 1) : ℝ)
          ≤ ‖schedD s0 L‖ ^ 2 * (1 / (2 * t)) * (2 * (schedLens s0 n0 L : ℝ) * t) := by
            gcongr
        _ = ‖schedD s0 L‖ ^ 2 * (schedLens s0 n0 L : ℝ) := by field_simp
        _ ≤ n0 := ih

end ThreeTen
end DirichletDivisor
